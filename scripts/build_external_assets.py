"""External asset library for experiments A / C: COCO object cut-outs and DTD texture polygons.

COCO 2017 val: instance masks, dropping iscrowd, small, border-truncated, fragmented and
near-rectangular objects; balanced over categories. DTD: random texture crops with a random
star-shaped polygon (optionally rounded) as alpha. Every asset is a silhouette, never a full
rectangle. Stored at long side <= store_long_side (synthesis only scales down).

Outputs:
  data/assets/coco/*.png, index.csv      RGBA
  data/assets/dtd/*.png, index.csv       RGBA
  outputs/viz/assets_external/coco_sheet.png, dtd_sheet.png (64 each)
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_real_assets import caption, feather_alpha, fit_cell, on_checker, write_png  # noqa: E402
from src.preprocess import ROOT, load_config, read_rgb  # noqa: E402
from src.procedural import random_polygon_mask, rect_fill  # noqa: E402


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def to_rgba(rgb, mask, long_side, feather, upscale=False):
    """Resize so the long side <= long_side (== long_side when upscale), then feathered alpha."""
    h, w = mask.shape
    s = long_side / max(h, w)
    if not upscale:
        s = min(1.0, s)
    if s != 1.0:
        size = (max(1, round(w * s)), max(1, round(h * s)))
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
        rgb = np.clip(cv2.resize(rgb, size, interpolation=interp), 0, 255).astype(np.uint8)
        mask = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA) >= 0.5
    alpha = (feather_alpha(mask, feather) * 255).round().astype(np.uint8)
    rgb = rgb.copy()
    rgb[alpha == 0] = 0
    return np.dstack([rgb, alpha])


# --------------------------------------------------------------------------- COCO
def build_coco(cfg, rng):
    from pycocotools.coco import COCO
    c = cfg["coco"]
    out_dir = ROOT / c["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    coco = COCO(str(ROOT / c["annotations"]))
    cats = {k: v["name"] for k, v in coco.cats.items()}
    m = c["border_margin_px"]

    # cheap filters first (metadata only)
    by_cat = defaultdict(list)
    stats = defaultdict(int)
    for ann in coco.dataset["annotations"]:
        stats["total"] += 1
        if ann["iscrowd"]:
            stats["iscrowd"] += 1
            continue
        if ann["area"] < c["min_area"]:
            stats["small_area"] += 1
            continue
        x, y, w, h = ann["bbox"]
        if max(w, h) < c["min_long_side"]:
            stats["short"] += 1
            continue
        img = coco.imgs[ann["image_id"]]
        if x <= m or y <= m or x + w >= img["width"] - m or y + h >= img["height"] - m:
            stats["truncated"] += 1
            continue
        by_cat[ann["category_id"]].append(ann)
    for v in by_cat.values():
        rng.shuffle(v)

    # round-robin over categories, applying the mask-based filters lazily
    quota = defaultdict(int)
    rows, order = [], sorted(by_cat)
    cursor = {k: 0 for k in order}
    while len(rows) < c["n_target"] and any(cursor[k] < len(by_cat[k]) for k in order):
        for cat in order:
            if len(rows) >= c["n_target"]:
                break
            if quota[cat] >= c["per_category_cap"]:
                continue
            while cursor[cat] < len(by_cat[cat]):
                ann = by_cat[cat][cursor[cat]]
                cursor[cat] += 1
                mask = coco.annToMask(ann).astype(bool)
                n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
                if n <= 1:
                    continue
                big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                if st[big, cv2.CC_STAT_AREA] / mask.sum() < c["min_main_component"]:
                    stats["fragmented"] += 1
                    continue
                mask = lab == big
                if rect_fill(mask) > c["max_rect_fill"]:
                    stats["rectangular"] += 1
                    continue
                img_info = coco.imgs[ann["image_id"]]
                rgb = read_rgb(ROOT / c["images"] / img_info["file_name"])
                ys, xs = np.nonzero(mask)
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                rgba = to_rgba(rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1], cfg["store_long_side"], cfg["feather_px"])
                name = f"coco_{ann['id']}_{slug(cats[cat])}.png"
                write_png(out_dir / name, rgba)
                rows.append(dict(file=name, category=cats[cat], image=img_info["file_name"], ann_id=ann["id"],
                                 w=rgba.shape[1], h=rgba.shape[0]))
                quota[cat] += 1
                break
        if all(quota[k] >= c["per_category_cap"] or cursor[k] >= len(by_cat[k]) for k in order):
            break
    with open(out_dir / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"COCO: {len(rows)} assets from {len(quota)} categories "
          f"(per-category min {min(quota.values())} max {max(quota.values())})")
    print("  filtered:", dict(stats))
    return rows


# --------------------------------------------------------------------------- DTD
def build_dtd(cfg, rng):
    d = cfg["dtd"]
    out_dir = ROOT / d["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / d["images"]).glob("*/*.jpg"))
    rows = []
    for i in range(d["n_target"]):
        p = files[int(rng.integers(len(files)))]
        img = read_rgb(p)
        H, W = img.shape[:2]
        long_ = float(np.exp(rng.uniform(*np.log(d["src_crop_range"]))))
        aspect = rng.uniform(*d["aspect_range"])
        cw, ch = long_, long_ / aspect
        if rng.random() < 0.5:
            cw, ch = ch, cw
        s = min(1.0, W / cw, H / ch)
        cw, ch = max(8, int(cw * s)), max(8, int(ch * s))
        x0, y0 = int(rng.integers(0, W - cw + 1)), int(rng.integers(0, H - ch + 1))
        crop = img[y0:y0 + ch, x0:x0 + cw]
        # always stored at long side == store_long_side: small source crops are magnified
        # (coarse texture), large ones reduced. Polygon drawn at the stored resolution.
        sc = cfg["store_long_side"] / max(cw, ch)
        tw, th = max(8, round(cw * sc)), max(8, round(ch * sc))
        crop = np.clip(cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC),
                       0, 255).astype(np.uint8)
        mask = random_polygon_mask(th, tw, d["polygon"], rng)
        ys, xs = np.nonzero(mask)
        mask, crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1], crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        rgba = to_rgba(crop, mask, cfg["store_long_side"], cfg["feather_px"], upscale=True)
        cat = p.parent.name
        name = f"dtd_{i:04d}_{cat}.png"
        write_png(out_dir / name, rgba)
        rows.append(dict(file=name, category=cat, image=p.name, w=rgba.shape[1], h=rgba.shape[0],
                         fill=round(float(mask.mean()), 3)))
    with open(out_dir / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = {r["category"] for r in rows}
    fills = np.array([r["fill"] for r in rows])
    print(f"DTD: {len(rows)} assets from {len(cats)} categories, "
          f"bbox fill min {fills.min():.2f} median {np.median(fills):.2f} max {fills.max():.2f}")
    return rows


# --------------------------------------------------------------------------- viz
def sheet(rows, asset_dir, out_path, n, cell, rng, title):
    pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    cells = []
    for i in pick:
        r = rows[i]
        arr = cv2.imdecode(np.fromfile(str(asset_dir / r["file"]), np.uint8), cv2.IMREAD_UNCHANGED)
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
        img = on_checker(arr[..., :3], arr[..., 3])
        cells.append(caption(fit_cell(img, cell), f"{r['category'][:14]} {r['w']}x{r['h']}", h=16))
    cols = 8
    while len(cells) % cols:
        cells.append(np.full_like(cells[0], 255))
    pad = lambda c: np.pad(c, ((2, 2), (2, 2), (0, 0)), constant_values=255)  # noqa: E731
    grid = np.vstack([np.hstack([pad(c) for c in cells[r:r + cols]]) for r in range(0, len(cells), cols)])
    write_png(out_path, caption(grid, title, h=24))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/assets_external.yaml")
    ap.add_argument("--only", choices=["coco", "dtd"], default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    viz = ROOT / cfg["viz"]["out_dir"]
    viz.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "coco"):
        rows = build_coco(cfg, np.random.default_rng(cfg["seed"]))
        sheet(rows, ROOT / cfg["coco"]["out_dir"], viz / "coco_sheet.png", cfg["viz"]["n_show"],
              cfg["viz"]["cell_px"], np.random.default_rng(cfg["seed"] + 1),
              f"COCO val2017 cut-outs: 64 of {len(rows)} (checkerboard = transparent)")
    if args.only in (None, "dtd"):
        rows = build_dtd(cfg, np.random.default_rng(cfg["seed"] + 2))
        sheet(rows, ROOT / cfg["dtd"]["out_dir"], viz / "dtd_sheet.png", cfg["viz"]["n_show"],
              cfg["viz"]["cell_px"], np.random.default_rng(cfg["seed"] + 3),
              f"DTD texture polygons: 64 of {len(rows)} (checkerboard = transparent)")
    print(f"viz -> {viz}")


if __name__ == "__main__":
    main()
