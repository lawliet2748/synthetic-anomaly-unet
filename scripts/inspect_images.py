"""Inference-only inspection of single images with the deployed model, plus old-vs-new region drawing.

  .venv/Scripts/python.exe scripts/inspect_images.py deploy/Socket_Damage.tiff
  .venv/Scripts/python.exe scripts/inspect_images.py --material          # the 10 material images (splits/material.txt)

Uses deploy/socket_inspector.py exactly as an integrator would (SocketInspector(<onnx>).inspect(path)).
Nothing is added to any split; images listed in splits/test.txt are refused (docs/DESIGN.md rule 1).
Per image, written to outputs/viz/inspect_images/<stem>/:
  file_info.txt       file format check: size, bit depth, channels, pages, compression (TIFF), colour stats
  result.json         ng, max_area, max_prob, regions (area, prob_max, bbox, centre, is_ng, contour)
  1_original.jpg      the image as decoded (RGB order checked against PIL for TIFF)
  2_heatmap.jpg       probability map (0..1, JET) blended on the image, plus the raw map side by side
  3_boxes_old.jpg     old drawing (bounding boxes, as before 2026-11-13)
  4_contours_new.jpg  new drawing (SocketInspector.draw: real extent, filled + outline)
  5_compare.jpg       old | new side by side
  region_<k>.jpg      every region >= --min-zoom-area px: crop of original | heatmap | new outline
and a summary.csv over all images.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))
from socket_inspector import SocketInspector  # noqa: E402


def refuse_test(paths):
    test = {(ROOT / ln.strip()).resolve() for ln in (ROOT / "splits/test.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()}
    bad = [p for p in paths if Path(p).resolve() in test]
    if bad:
        raise SystemExit(f"refused: {len(bad)} image(s) are in splits/test.txt (only eval/ may read them): {bad[:3]}")


def file_info(path, bgr):
    lines = [f"file: {path}", f"bytes: {Path(path).stat().st_size}"]
    raw = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    lines.append(f"decoded (IMREAD_UNCHANGED): shape {raw.shape}, dtype {raw.dtype}")
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        from PIL import Image
        im = Image.open(path)
        lines.append(f"TIFF (PIL): mode {im.mode}, size {im.size}, pages {getattr(im, 'n_frames', 1)}, "
                     f"compression {im.info.get('compression')}, icc_profile {'icc_profile' in im.info}")
        same = np.array_equal(np.asarray(im.convert("RGB")), bgr[..., ::-1])
        lines.append(f"OpenCV BGR->RGB identical to PIL RGB: {same}")
    rgb = bgr[..., ::-1]
    for i, c in enumerate("RGB"):
        ch = rgb[..., i]
        lines.append(f"{c}: mean {ch.mean():.1f}, p1 {np.percentile(ch, 1):.0f}, p99 {np.percentile(ch, 99):.0f}, "
                     f"=255 {np.mean(ch == 255):.4f}")
    small = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float64)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lines.append(f"at 640: Lab L {lab[..., 0].mean() * 100 / 255:.1f}, a {lab[..., 1].mean() - 128:.1f}, "
                 f"b {lab[..., 2].mean() - 128:.1f}; HSV saturation {hsv[..., 1].mean() / 255:.2f}")
    lines.append("reference (docs/DESIGN.md): light1_clean L ~40, saturation ~0.38, ~3657-3716 x 3148-3190, JPEG q95; "
                 "pass_extra L ~59, saturation ~0.11, ~546 x 509")
    return "\n".join(lines)


def draw_old(img, res, colour=(0, 0, 255)):
    out = img.copy()
    for r in res["regions"]:
        x, y, w, h = r["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), colour, 3 if r["is_ng"] else 1)
    text = f"{'NG' if res['ng'] else 'OK'}  largest {res['max_area']} px"
    cv2.putText(out, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255) if res["ng"] else (0, 160, 0), 3)
    return out


def heat(img, prob):
    cm = cv2.applyColorMap(np.clip(prob * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.5, cm, 0.5, 0), cm


def label(im, text):
    im = im.copy()
    cv2.putText(im, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
    cv2.putText(im, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
    return im


def fit(im, w):
    return cv2.resize(im, (w, int(round(im.shape[0] * w / im.shape[1]))), interpolation=cv2.INTER_AREA)


def save(path, im):
    cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--material", action="store_true", help="add the 10 material images (splits/material.txt)")
    ap.add_argument("--model", default="deploy/models/exp_C4_color.onnx")
    ap.add_argument("--out", default="outputs/viz/inspect_images")
    ap.add_argument("--min-zoom-area", type=int, default=1, help="zoom crops for regions with at least this area")
    ap.add_argument("--view-width", type=int, default=1600)
    args = ap.parse_args()
    paths = [Path(p) for p in args.images]
    if args.material:
        paths += [ROOT / ln.strip() for ln in (ROOT / "splits/material.txt").read_text(encoding="utf-8").splitlines()
                  if ln.strip()]
    if not paths:
        raise SystemExit("no images")
    refuse_test(paths)
    insp = SocketInspector(ROOT / args.model)
    print(f"model {args.model}, backend {insp.backend}")
    out_root = ROOT / args.out
    rows = []
    for p in paths:
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        res = insp.inspect(p, return_maps=True)
        prob = res.pop("maps")["prob"]
        d = out_root / p.stem
        d.mkdir(parents=True, exist_ok=True)
        (d / "file_info.txt").write_text(file_info(p, img), encoding="utf-8")
        (d / "result.json").write_text(json.dumps(dict(file=str(p), model=args.model, **res), ensure_ascii=False,
                                                  indent=1), encoding="utf-8")
        H, W = img.shape[:2]
        lw = max(1, round(W / 1000))
        old, new = draw_old(img, res), SocketInspector.draw(img, res)
        hb, hm = heat(img, prob)
        save(d / "1_original.jpg", img)
        save(d / "2_heatmap.jpg", np.hstack([fit(hb, args.view_width // 2), fit(hm, args.view_width // 2)]))
        save(d / "3_boxes_old.jpg", old)
        save(d / "4_contours_new.jpg", new)
        save(d / "5_compare.jpg", np.hstack([label(fit(old, args.view_width // 2), "old: bbox"),
                                             label(fit(new, args.view_width // 2), "new: contour")]))
        for k, r in enumerate(res["regions"]):
            if r["area"] < args.min_zoom_area:
                continue
            x, y, w, h = r["bbox"]
            m = max(w, h) // 2 + 60
            x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
            zn = img[y0:y1, x0:x1].copy()
            pts = [np.asarray(c, np.int32).reshape(-1, 1, 2) - (x0, y0)
                   for c in [r["contour"]["outer"]] + r["contour"]["holes"]]
            cv2.polylines(zn, pts, True, (0, 0, 255), lw, cv2.LINE_AA)
            tiles = [label(fit(t, 400), s) for t, s in
                     [(img[y0:y1, x0:x1], "original"), (hb[y0:y1, x0:x1], "prob"), (zn, "contour")]]
            hh = min(t.shape[0] for t in tiles)
            strip = np.hstack([t[:hh] for t in tiles])
            cv2.putText(strip, f"#{k} area {r['area']} px  prob_max {r['prob_max']:.3f}  "
                               f"centre {r['centre']}  {'NG' if r['is_ng'] else 'below 300'}",
                        (8, hh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            save(d / f"region_{k:02d}.jpg", strip)
        rows.append(dict(file=str(p), ng=res["ng"], max_area=res["max_area"], max_prob=round(res["max_prob"], 4),
                         n_regions=len(res["regions"]),
                         regions="; ".join(f"{r['area']}px@{r['centre']}" for r in res["regions"][:10])))
        print(json.dumps(rows[-1], ensure_ascii=False))
    with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"written to {out_root}")


if __name__ == "__main__":
    main()
