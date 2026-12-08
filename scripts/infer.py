"""Whole-image inference: raw image -> the shared preprocessing -> model -> outputs.

  python scripts/infer.py --run runs/exp_B --images <file | dir | list.txt> [...] --out outputs/infer/exp_B

Per image (working scale): <stem>_prob.png (heatmap), <stem>_mask.png (binary 0/255),
<stem>_overlay.png, and one row in scores.csv with both image-level NG scores:
max_prob and max_cc_area (largest connected component of prob >= threshold, working-scale px).
Images listed in splits/test.txt are refused unless --allow-test (only eval/ may pass it).
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_real_assets import write_png  # noqa: E402
from src.model import load_checkpoint  # noqa: E402
from src.preprocess import ROOT, load_and_preprocess, load_config, to_model_input  # noqa: E402
from src.scoring import heatmap, image_scores, overlay  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect(inputs):
    out = []
    for s in inputs:
        p = Path(s)
        if not p.is_absolute():
            p = ROOT / p
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXT)
        elif p.suffix.lower() == ".txt":
            out += [ROOT / ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            out.append(p)
    return out


def source_of(path, common):
    """Per-source preprocessing override key from the data folder the image lives in."""
    for key, rel in common["paths"].items():
        try:
            path.resolve().relative_to((ROOT / rel).resolve())
            return key
        except (ValueError, TypeError):
            continue
    return None


def check_test_access(files, allow_test):
    """docs/DESIGN.md rule 1: images in splits/test.txt only via eval/ (which passes allow_test=True)."""
    test = {(ROOT / ln).resolve() for ln in (ROOT / "splits/test.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()}
    hit = [f for f in files if Path(f).resolve() in test]
    if hit and not allow_test:
        raise SystemExit(f"{len(hit)} image(s) are in splits/test.txt; only eval/ may run on the test set "
                         f"(docs/DESIGN.md rule 1), e.g. {Path(hit[0]).name}")
    return hit


@torch.no_grad()
def predict(model, img, dtype=torch.bfloat16):
    x = torch.from_numpy(img).permute(2, 0, 1)[None].float().cuda() / 255
    with torch.autocast("cuda", dtype=dtype):
        return torch.sigmoid(model(x).float())[0, 0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir (runs/<exp>) or a .pt checkpoint")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=None, help="default: the run's val threshold")
    ap.add_argument("--common", default="configs/common.yaml")
    ap.add_argument("--allow-test", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    common = load_config(args.common)
    files = collect(args.images)
    check_test_access(files, args.allow_test)

    run = Path(args.run)
    ckpt = run if run.suffix == ".pt" else run / args.ckpt
    model, ck = load_checkpoint(ckpt)
    thr = args.threshold if args.threshold is not None else ck["train_cfg"]["val"]["threshold"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in files:
        img = load_and_preprocess(f, common, source=source_of(f, common))
        prob = predict(model, to_model_input(img, ck["experiment"].get("input")))
        s = image_scores(prob, thr)
        mask = prob >= thr
        write_png(out / f"{f.stem}_prob.png", heatmap(prob))
        ok, buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
        buf.tofile(str(out / f"{f.stem}_mask.png"))
        write_png(out / f"{f.stem}_overlay.png", overlay(img, mask))
        rows.append(dict(file=str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f), **s))
        print(f"{f.name}: max_prob {s['max_prob']:.3f}  max_cc_area {s['max_cc_area']}px  n_cc {s['n_cc']}")
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "max_prob", "max_cc_area", "n_cc"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images -> {out} (threshold {thr}, checkpoint {ckpt}, step {ck.get('step')})")


if __name__ == "__main__":
    main()
