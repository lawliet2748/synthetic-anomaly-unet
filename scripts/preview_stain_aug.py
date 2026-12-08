"""Preview of the stain generator's paired data (configs/stain_gen.yaml) -> outputs/viz/stain_aug/.

  python scripts/preview_stain_aug.py

extraction.png  stained crop / clean estimate / lightness ratio / db / pin-contrast k / support, and the
                fields re-applied to the clean estimate (should look like the stained crop)
pairs_32.png    32 pairs: clean input / drawn range / target, zoomed around the range
mask_shapes.png one augmented stain with each range type
lightings.png   one augmented stain on each background source
stats.txt       extraction diagnostics and distributions over n samples
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess import ROOT, load_config  # noqa: E402
from src.stain import StainPairs, apply_change, augment_fields, extract_stain, to_lab  # noqa: E402

OUT = ROOT / "outputs/viz/stain_aug"


def zoom(a, f):
    return cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)


def cmap(x, lim):
    return cv2.applyColorMap(np.clip((x / lim + 1) * 127.5, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]


def label(img, text, h=18):
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (3, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([bar, img], 0)


def outline(img, mask, colour=(255, 0, 255)):
    out = np.ascontiguousarray(img.copy())
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, colour, 1)
    return out


def window(mask, size):
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    H, W = mask.shape
    y0, x0 = int(np.clip(cy - size // 2, 0, H - size)), int(np.clip(cx - size // 2, 0, W - size))
    return slice(y0, y0 + size), slice(x0, x0 + size)


def write(path, rgb):
    cv2.imwrite(str(path), np.ascontiguousarray(rgb[..., ::-1]))


def hp_ncc(a, b, m, sigma):
    """NCC of the high-pass lightness of two images inside m (same pin positions -> close to 1)."""
    def f(x):
        L = to_lab(x)[..., 0]
        return (L - cv2.GaussianBlur(L, (0, 0), sigma))[m]
    u, v = f(a), f(b)
    u, v = u - u.mean(), v - v.mean()
    return float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-9))


def src_name(lst):
    return Path(lst).stem.replace("train_bg_", "").replace("train_bg", "light1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stain_gen.yaml")
    ap.add_argument("--n-stats", type=int, default=2000)
    args = ap.parse_args()
    cfg = load_config(args.config)
    OUT.mkdir(parents=True, exist_ok=True)
    stain = extract_stain(cfg)
    f, sup, d = stain["fields"], stain["support"], stain["diag"]
    sig = cfg["source"]["lowpass_sigma"]

    # ---- extraction + reconstruction check
    recon = apply_change(stain["clean"], f, (0, 0), sig)
    lp = lambda x: cv2.GaussianBlur(to_lab(x)[..., 0], (0, 0), sig)
    err_before = float(np.abs(lp(stain["crop"]) - lp(stain["clean"]))[sup].mean())
    err_after = float(np.abs(lp(stain["crop"]) - lp(recon))[sup].mean())
    z = 5
    tiles = [label(zoom(stain["crop"], z), "stained crop (real)"),
             label(zoom(stain["clean"], z), "clean estimate"),
             label(zoom(cmap(np.log(f["r"]) * 100, 12), z), "lightness ratio (blue darker)"),
             label(zoom(cmap(f["db"], 8), z), "db (red yellower)"),
             label(zoom(cmap(f["k"] - 1, 0.8), z), "pin contrast k (blue weaker)"),
             label(zoom(outline(stain["crop"], sup), z), "support"),
             label(zoom(recon, z), "fields applied to clean est.")]
    write(OUT / "extraction.png", np.concatenate(tiles, 1))

    pairs = StainPairs(cfg)
    rng = np.random.default_rng([cfg["seed"], 7])
    # ---- 32 pairs
    rows, cells, pin_ncc = [], [], []
    for i in range(32):
        bg, mask, tgt, meta = pairs.full_pair(rng)
        sl = window(mask, 64)
        changed = (np.abs(tgt.astype(int) - bg.astype(int)).sum(-1) > 0) & mask
        if changed.sum() > 10:
            pin_ncc.append(hp_ncc(bg, tgt, changed, sig))
        a, b = bg[sl], tgt[sl]
        cell = np.concatenate([zoom(a, 3), zoom(outline(a, mask[sl]), 3), zoom(b, 3)], 1)
        cells.append(label(cell, f"{i} {src_name(pairs.bg_lists[meta['bg'][0]])} {meta['mask']['kind']} "
                                 f"scale {meta['aug']['scale']} str {meta['aug']['strength']}"))
        if len(cells) == 4:
            rows.append(np.concatenate([np.pad(c, ((3, 3), (3, 3), (0, 0)), constant_values=255) for c in cells], 1))
            cells = []
    write(OUT / "pairs_32.png",
          label(np.concatenate(rows, 0), "each: clean input | drawn range (magenta) | target, 64x64 px x3"))

    # ---- range shapes for one stain
    bg, _ = pairs.background(rng)
    fa, _ = augment_fields(f, cfg["augment"], rng)
    xy = (300, 300)
    row = []
    for kind in ["exact", "dilated", "dilated", "irregular", "irregular", "irregular"]:
        _, mask, tgt, meta = pairs.full_pair(rng, bg=bg, mask_kind=kind, fields=fa, xy=xy)
        sl = window(mask, 64)
        row.append(label(zoom(outline(tgt[sl], mask[sl]), 4), f"{kind} d={meta['mask']['dilate_px']}"))
    write(OUT / "mask_shapes.png", np.concatenate(row, 1))

    # ---- one stain on every lighting
    row = []
    for s, arr in enumerate(pairs.arrays):
        b = np.asarray(arr[len(arr) // 2])
        _, mask, tgt, _ = pairs.full_pair(rng, bg=b, mask_kind="dilated", fields=fa, xy=xy)
        sl = window(mask, 64)
        row.append(label(np.concatenate([zoom(b[sl], 3), zoom(tgt[sl], 3)], 0), src_name(pairs.bg_lists[s])))
    write(OUT / "lightings.png", np.concatenate(row, 1))

    # ---- stats
    t0 = time.time()
    diam, rng_area, kinds = [], [], Counter()
    for _ in range(args.n_stats):
        c_in, c_m, c_t, meta = pairs.crop_pair(rng)
        diam.append(2 * np.sqrt(meta["stain_area"] / np.pi))
        rng_area.append(meta["range_area"])
        kinds[meta["mask"]["kind"]] += 1
        assert c_in.shape[:2] == (cfg["crop_px"],) * 2 and np.array_equal(c_in[~c_m], c_t[~c_m])
    dt = (time.time() - t0) / args.n_stats
    q = lambda x: np.percentile(x, [0, 5, 50, 95, 100]).round(1).tolist()
    stats = dict(extraction=d,
                 reconstruction_check=dict(lowpass_L_abs_err_in_support_clean_vs_real=round(err_before, 2),
                                           after_reapplying_fields=round(err_after, 2)),
                 pin_alignment_highpass_ncc_target_vs_input=dict(n=len(pin_ncc), min=round(min(pin_ncc), 4),
                                                                 median=round(float(np.median(pin_ncc)), 4)),
                 samples=args.n_stats, stain_equivalent_diameter_px_q0_5_50_95_100=q(diam),
                 range_area_px_q0_5_50_95_100=q(rng_area), range_kinds=dict(kinds),
                 outside_range_unchanged="asserted for every sample", ms_per_crop_pair=round(dt * 1000, 1))
    (OUT / "stats.txt").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
