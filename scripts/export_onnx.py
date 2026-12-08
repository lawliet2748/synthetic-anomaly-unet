"""Export a trained run to ONNX for integration into other programs (deploy/).

  python scripts/export_onnx.py [--run runs/exp_C2_color] [--ckpt last.pt]

Writes deploy/models/<run>.onnx and deploy/models/<run>.json (model card: source run, step,
git commit, data digest, input/output spec, preprocessing and decision rule), then checks the
ONNX output against PyTorch on validation backgrounds (never the test set).
The ONNX graph contains the input normalisation and the sigmoid:
  input  "image": float32 [N, 3, H, W], RGB, values 0..1, H = W = working size (640)
  output "prob":  float32 [N, 1, H, W], defect probability per pixel
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import load_checkpoint  # noqa: E402
from src.preprocess import ROOT, load_and_preprocess, load_config  # noqa: E402
from src.scoring import image_scores  # noqa: E402


class ProbModel(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        return torch.sigmoid(self.net(image))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/exp_C2_color")
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    run = ROOT / args.run
    common = load_config()
    ev = load_config("configs/eval.yaml")
    model, ck = load_checkpoint(run / args.ckpt, device="cpu")
    if (ck["experiment"].get("input") or {}).get("gray"):
        raise SystemExit("grayscale runs are not supported by deploy/ (colour model chosen, docs/DESIGN.md)")
    w, h = common["preprocess"]["size"]
    out_dir = ROOT / "deploy/models"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{run.name}.onnx"

    pm = ProbModel(model).eval()
    dummy = torch.zeros(1, 3, h, w)
    torch.onnx.export(pm, dummy, str(onnx_path), input_names=["image"], output_names=["prob"],
                      dynamic_axes={"image": {0: "batch"}, "prob": {0: "batch"}}, opset_version=args.opset,
                      dynamo=False)

    # ---- check against PyTorch on validation backgrounds (val_bg + val_bg_extra), not the test set
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    files = []
    for lst in ("splits/val_bg.txt", "splits/val_bg_extra.txt"):
        files += [ROOT / ln for ln in (ROOT / lst).read_text(encoding="utf-8").splitlines() if ln.strip()][:10]
    max_diff, same = 0.0, 0
    for p in files:
        img = load_and_preprocess(p, common, source="light1_clean")
        x = img.transpose(2, 0, 1)[None].astype(np.float32) / 255
        with torch.no_grad():
            pt = pm(torch.from_numpy(x)).numpy()
        on = sess.run(["prob"], {"image": x})[0]
        max_diff = max(max_diff, float(np.abs(pt - on).max()))
        a, b = image_scores(pt[0, 0], ev["prob_threshold"]), image_scores(on[0, 0], ev["prob_threshold"])
        same += a["max_cc_area"] == b["max_cc_area"]
    t = time.time()
    for _ in range(5):
        sess.run(["prob"], {"image": x})
    cpu_ms = (time.time() - t) / 5 * 1000

    summ = json.loads((run / "summary.json").read_text(encoding="utf-8")) if (run / "summary.json").exists() else {}
    card = dict(
        model=onnx_path.name, source_run=run.name, checkpoint=args.ckpt, step=ck.get("step"),
        git_commit=summ.get("git_commit"), data_manifest_digest=summ.get("data_manifest_digest"),
        exported=time.strftime("%Y-%m-%d %H:%M:%S"), opset=args.opset,
        input=dict(name="image", dtype="float32", shape=["N", 3, h, w], layout="NCHW", channel_order="RGB",
                   value_range=[0.0, 1.0], note="normalisation is inside the model"),
        output=dict(name="prob", dtype="float32", shape=["N", 1, h, w], meaning="defect probability per pixel"),
        preprocess=dict(steps=["decode image as 8-bit colour, convert BGR->RGB if the decoder gives BGR",
                               f"resize the WHOLE socket crop to {w}x{h} (non-uniform, no padding, no crop)",
                               f"interpolation {common['preprocess']['interp']} (OpenCV INTER_AREA)",
                               "HWC uint8 -> CHW float32 / 255"],
                        working_size=[w, h]),
        decision=dict(prob_threshold=ev["prob_threshold"], connectivity=8, ng_area_px=ev["ng_area_px"],
                      rule=f"NG if the largest 8-connected region of prob >= {ev['prob_threshold']} has "
                           f">= {ev['ng_area_px']} pixels (working scale)",
                      reference_score="max prob (report only)"),
        validation=dict(images=len(files), max_abs_diff_vs_pytorch=max_diff,
                        same_largest_region=f"{same}/{len(files)}", cpu_ms_per_image=round(cpu_ms, 1)),
    )
    (out_dir / f"{run.name}.json").write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")
    print(f"ONNX vs PyTorch on {len(files)} validation images: max |diff| {max_diff:.2e}, "
          f"same largest region {same}/{len(files)}; CPU {cpu_ms:.0f} ms/image")


if __name__ == "__main__":
    main()
