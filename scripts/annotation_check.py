"""Check SAM annotations and measure material object sizes.

- All 19 defect images: integrity only (files exist, working-scale shape, binary, object /
  hole / fragment counts) + overlay visualisation for human review.
- Size statistics (used later for synthesis scale ranges) come from material images ONLY
  (splits/material.txt); test-image masks are never measured here (docs/DESIGN.md rule 1).

Outputs to outputs/viz/annotations/:
  <id>.png                      full image overlay (outer contour = object colour, holes = cyan)
  <id>_obj<k>_zoom.png          enlarged crop around each object
  _grid.png                     all 19 overlays
  material_object_sizes.csv     per-object sizes (material only)
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess import ROOT, load_and_preprocess, load_config  # noqa: E402

PALETTE = [(255, 60, 60), (60, 160, 255), (255, 200, 0), (200, 80, 255), (0, 220, 120)]
HOLE = (0, 255, 255)


def read_mask(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)


def save_png(path, rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    buf.tofile(str(path))


def topology(m):
    """(#holes, #connected fragments) of a boolean mask."""
    u8 = m.astype(np.uint8)
    cs, hier = cv2.findContours(u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    holes = sum(1 for i in range(len(cs)) if hier[0][i][3] != -1) if cs else 0
    n_cc = cv2.connectedComponents(u8, connectivity=8)[0] - 1
    return holes, n_cc


def sizes(m):
    ys, xs = np.nonzero(m)
    area = int(m.sum())
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack(cs)
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    filled = np.zeros(m.shape, np.uint8)
    cv2.drawContours(filled, cs, -1, 1, -1)
    return dict(area=area, filled_area=int(filled.sum()),
                bbox_w=int(xs.max() - xs.min() + 1), bbox_h=int(ys.max() - ys.min() + 1),
                long_side=round(max(rw, rh), 1), short_side=round(min(rw, rh), 1),
                eq_diam_filled=round(2 * np.sqrt(filled.sum() / np.pi), 1))


def overlay(img, masks):
    out = img.copy()
    for k, m in enumerate(masks):
        col = PALETTE[k % len(PALETTE)]
        a = m[..., None] * 0.35
        out = (out * (1 - a) + np.array(col) * a).astype(np.uint8)
        cs, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for i in range(len(cs)):
            cv2.drawContours(out, cs, i, HOLE if hier[0][i][3] != -1 else col, 1)
    return out


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/common.yaml")
    ap.add_argument("--assignment", default="configs/defect_assignment.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    assign = load_config(args.assignment)
    ann_dir = ROOT / cfg["annotate"]["out_dir"]
    out_dir = ROOT / cfg["paths"]["viz"] / "annotations"
    out_dir.mkdir(parents=True, exist_ok=True)
    material = set((ROOT / "splits/material.txt").read_text(encoding="utf-8").split("\n")) - {""}

    problems, rows, thumbs = [], [], []
    print(f"{'id':<6} {'role':<9} {'category':<16} objs  holes/obj  fragments/obj  pixels")
    for source in ("light2_defect", "light1_defect"):
        folder = ROOT / cfg["paths"][source]
        for tag, e in sorted(assign[source].items()):
            path = folder / e["file"]
            is_material = path.resolve().relative_to(ROOT).as_posix() in material
            img = load_and_preprocess(path, cfg, source=source)
            files = sorted(ann_dir.glob(f"{path.stem}_obj*.png"),
                           key=lambda p: int(p.stem.rsplit("_obj", 1)[1]))
            masks = []
            for f in files:
                m = read_mask(f)
                if m.ndim != 2 or m.shape != img.shape[:2]:
                    problems.append(f"{tag} {f.name}: shape {m.shape} != {img.shape[:2]}")
                    continue
                vals = set(np.unique(m).tolist())
                if not vals <= {0, 255}:
                    problems.append(f"{tag} {f.name}: non-binary values {sorted(vals)[:6]}")
                masks.append(m > 127)
            if not masks:
                problems.append(f"{tag}: no annotation")
            topo = [topology(m) for m in masks]
            info = " ".join(f"{h}" for h, _ in topo)
            frag = " ".join(f"{c}" for _, c in topo)
            if is_material:
                px = " ".join(str(int(m.sum())) for m in masks)
            else:
                px = "(test: not measured)"
            print(f"{tag:<6} {e['role']:<9} {e['category']:<16} {len(masks):>4}  {info:<9}  {frag:<13}  {px}")
            for k, (h, c) in enumerate(topo, 1):
                if c > 1:
                    problems.append(f"{tag} obj{k}: {c} disconnected fragments")
            if is_material:
                for k, m in enumerate(masks, 1):
                    rows.append(dict(id=tag, category=e["category"], obj=k, holes=topo[k - 1][0], **sizes(m)))

            ov = overlay(img, masks)
            save_png(out_dir / f"{tag}.png", label(ov, f"{tag} {e['role']} {e['category']}"))
            thumbs.append(label(ov, f"{tag} {e['role'][:4]} {e['category']}"))
            for k, m in enumerate(masks, 1):
                ys, xs = np.nonzero(m)
                pad = 12
                y0, y1 = max(0, ys.min() - pad), min(m.shape[0], ys.max() + pad + 1)
                x0, x1 = max(0, xs.min() - pad), min(m.shape[1], xs.max() + pad + 1)
                crop_img, crop_ov = img[y0:y1, x0:x1], ov[y0:y1, x0:x1]
                f = max(1, int(360 / max(crop_img.shape[:2])))
                big = [cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST) for c in (crop_img, crop_ov)]
                binm = cv2.cvtColor((m[y0:y1, x0:x1] * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
                big.append(cv2.resize(binm, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST))
                sep = np.full((big[0].shape[0], 6, 3), 255, np.uint8)
                save_png(out_dir / f"{tag}_obj{k}_zoom.png",
                         np.hstack([big[0], sep, big[1], sep, big[2]]))

    cols = 5
    thumbs = [cv2.resize(t, (384, 384), interpolation=cv2.INTER_AREA) for t in thumbs]
    while len(thumbs) % cols:
        thumbs.append(np.full_like(thumbs[0], 255))
    save_png(out_dir / "_grid.png", np.vstack([np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)]))

    if rows:
        with open(out_dir / "material_object_sizes.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nmaterial object sizes (working-scale px), n={len(rows)}:")
        print(f"{'id':<6} {'category':<14} obj holes {'area':>6} {'bbox':>9} {'long':>6} {'short':>6} {'eqD':>6}")
        for r in rows:
            print(f"{r['id']:<6} {r['category']:<14} {r['obj']:>3} {r['holes']:>5} {r['area']:>6} "
                  f"{r['bbox_w']:>4}x{r['bbox_h']:<4} {r['long_side']:>6} {r['short_side']:>6} {r['eq_diam_filled']:>6}")
        ls = np.array([r["long_side"] for r in rows])
        print(f"long side: min {ls.min():.1f}  median {np.median(ls):.1f}  max {ls.max():.1f}")

    print("\nproblems:" if problems else "\nproblems: none")
    for p in problems:
        print("  -", p)
    print(f"viz -> {out_dir}")


if __name__ == "__main__":
    main()
