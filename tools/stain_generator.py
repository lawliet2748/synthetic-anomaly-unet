"""Stain generator tool (Gradio): load a normal socket image, paint a range, generate a stain, save.

  .venv/Scripts/python.exe tools/stain_generator.py [--run runs/stain_gen] [--port 7861]
  then open http://127.0.0.1:7861

Separate from the defect detector: the images saved to outputs/stain_generator/ must not be added to any
detector split. Generation runs at working scale (640x640, the shared preprocessing); outside the painted
range the image is copied unchanged. Same image + same range always gives the same result.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess import ROOT, load_config, read_rgb, to_working  # noqa: E402
from src.stain_model import crop_box, generate_full, load_stain_gen  # noqa: E402

OUT = ROOT / "outputs/stain_generator"


def range_mask(editor):
    """Union of everything painted on the editor layers (alpha > 0)."""
    layers = (editor or {}).get("layers") or []
    if not layers:
        return None
    m = np.zeros(layers[0].shape[:2], bool)
    for lay in layers:
        m |= lay[..., 3] > 0 if lay.ndim == 3 and lay.shape[2] == 4 else lay.max(-1) > 0
    return m if m.any() else None


def zoom_view(img, mask, size=96, f=4):
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    y0, x0 = int(np.clip(cy - size // 2, 0, H - size)), int(np.clip(cx - size // 2, 0, W - size))
    return cv2.resize(img[y0:y0 + size, x0:x0 + size], None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)


def outline(img, mask):
    out = np.ascontiguousarray(img.copy())
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (255, 0, 255), 1)
    return out


def png(path, arr):
    """cv2.imwrite cannot handle non-ASCII Windows paths; encode then write with numpy."""
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(arr))
    if not ok:
        raise IOError(f"cannot encode {path}")
    buf.tofile(str(path))


def build(run, port):
    cfg = load_config("configs/stain_gen.yaml")
    common = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_stain_gen(ROOT / run / "last.pt", device=dev)
    crop = ck["cfg"]["crop_px"]

    def load(file):
        if file is None:
            return None, None, "請選一張正常 socket 圖。"
        img = read_rgb(file)
        work = to_working(img, common, source="light1_clean")
        st = dict(image=work, name=Path(file).name, original_size=[img.shape[1], img.shape[0]])
        return dict(background=work, layers=[], composite=work), st, (
            f"已載入 {Path(file).name}（原圖 {img.shape[1]}×{img.shape[0]} → 工作尺度 {work.shape[1]}×{work.shape[0]}）。"
            "用筆刷畫出要放污漬的範圍，再按「生成」。")

    def generate(editor, st):
        if not st:
            return None, None, None, "請先載入正常圖。"
        m = range_mask(editor)
        if m is None:
            return None, None, None, "還沒有畫範圍。"
        if m.shape != st["image"].shape[:2]:
            m = cv2.resize(m.astype(np.uint8), st["image"].shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
        out, used = generate_full(model, st["image"], m, crop)
        st.update(result=out, mask=used)
        note = f"範圍 {int(used.sum())} px。"
        if used.sum() < m.sum():
            note += f" 範圍超出 {crop}×{crop} 生成區塊，超出的 {int(m.sum() - used.sum())} px 沒有生成（請畫小一點）。"
        x0, y0 = crop_box(used, crop)
        st["crop_xy"] = [x0, y0]
        side = np.concatenate([zoom_view(outline(st["image"], used), used), zoom_view(out, used)], 1)
        return out, side, st, note + " 左：原圖與範圍，右：生成結果（放大 4 倍）。按「存檔」保存。"

    def save(st):
        if not st or "result" not in st:
            return "還沒有生成結果。"
        OUT.mkdir(parents=True, exist_ok=True)
        stem = f"{time.strftime('%Y%m%d-%H%M%S')}_{Path(st['name']).stem}"
        png(OUT / f"{stem}_stain.png", st["result"][..., ::-1])
        png(OUT / f"{stem}_mask.png", st["mask"].astype(np.uint8) * 255)
        png(OUT / f"{stem}_input.png", st["image"][..., ::-1])
        meta = dict(source=st["name"], original_size=st["original_size"], working_size=list(st["image"].shape[1::-1]),
                    range_px=int(st["mask"].sum()), crop_xy=st["crop_xy"], model=str(run), model_step=ck.get("step"),
                    model_commit=ck.get("git_commit"), note="generated stain; never add to any detector split")
        (OUT / f"{stem}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        return f"已存到 outputs/stain_generator/{stem}_stain.png（另有 _mask、_input、.json）。"

    with gr.Blocks(title="污漬生成") as demo:
        gr.Markdown("## 污漬生成（與異物偵測模型分開，生成圖不可加入偵測模型的任何 split）\n"
                    "同一張圖、同一範圍每次結果相同；生成的都是同一種污漬（只有一塊真實樣本）。")
        st = gr.State(None)
        with gr.Row():
            file = gr.File(label="正常圖", file_types=["image"], type="filepath")
            msg = gr.Markdown()
        editor = gr.ImageEditor(label="畫範圍（筆刷）", type="numpy", image_mode="RGBA", sources=(), transforms=(),
                                canvas_size=(640, 640), fixed_canvas=True, layers=False,
                                brush=gr.Brush(default_size=8, colors=["#ff00ff"], color_mode="fixed"),
                                eraser=gr.Eraser(default_size=8), height=700)
        with gr.Row():
            btn = gr.Button("生成", variant="primary")
            sbtn = gr.Button("存檔")
        with gr.Row():
            full = gr.Image(label="生成結果（工作尺度）", type="numpy")
            side = gr.Image(label="放大比較", type="numpy")
        file.change(load, file, [editor, st, msg])
        btn.click(generate, [editor, st], [full, side, st, msg])
        sbtn.click(save, st, msg)
    return demo, dict(load=load, generate=generate, save=save)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/stain_gen")
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()
    demo, _ = build(args.run, args.port)
    demo.launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
