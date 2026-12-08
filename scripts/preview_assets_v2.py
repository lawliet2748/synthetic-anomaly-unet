"""Contact sheet for the relative colour mode (+ meanstd) of the real assets.

Each row: light1 background crop | relative at each lum_mult in viz_v2 | meanstd, all pasted
on the same light1 train_bg image at the object's original position. Left column: L1-01
(TEST image) crop at a fixed box, display only.
Output: outputs/viz/assets_real_v2/contact_sheet_v2.png
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_real_assets import caption, fit_cell, hsep, read_list, read_mask, write_png  # noqa: E402
from src.asset_color import (RelativeAsset, alpha_paste, load_rgba, load_transfer,  # noqa: E402
                             local_bg_lightness, render_relative)
from src.preprocess import ROOT, load_and_preprocess, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/assets_real.yaml")
    ap.add_argument("--common", default="configs/common.yaml")
    ap.add_argument("--assignment", default="configs/defect_assignment.yaml")
    args = ap.parse_args()
    cfg = load_config(args.common)
    acfg = load_config(args.config)
    assign = load_config(args.assignment)
    v2 = acfg["viz_v2"]
    cell, ctx = acfg["viz"]["cell_px"], acfg["viz"]["context_px"]
    asset_dir = ROOT / acfg["out_dir"]
    out_dir = ROOT / v2["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = load_transfer(asset_dir / "color_transfer.json")

    # same background choice as build_real_assets.py (same seed, same list)
    rng = np.random.default_rng(acfg["seed"])
    l1_files = read_list(acfg["color_transfer"]["light1_source"])
    bg = load_and_preprocess(l1_files[int(rng.integers(len(l1_files)))], cfg, source="light1_clean")
    H, W = bg.shape[:2]

    # original paste positions: recompute from the material masks' bounding boxes
    ann_dir = ROOT / cfg["annotate"]["out_dir"]
    pad = acfg["extract"]["pad_px"]
    with open(asset_dir / "index.csv", encoding="utf-8") as f:
        index = list(csv.DictReader(f))
    rows = []
    for e in index:
        stem = Path(assign["light2_defect"][e["id"]]["file"]).stem
        m = read_mask(ann_dir / f"{stem}_obj{e['obj']}.png")
        ys, xs = np.nonzero(m)
        x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)

        rel = RelativeAsset.from_file(asset_dir / e["file_orig"])
        ms_rgb, ms_a = load_rgba(asset_dir / e["file_meanstd"])
        h, w = rel.alpha.shape
        x0, y0 = min(x0, W - w), min(y0, H - h)
        patch = bg[y0:y0 + h, x0:x0 + w]
        l_loc = local_bg_lightness(patch, rel.alpha)
        cx0, cy0, cx1, cy1 = max(0, x0 - ctx), max(0, y0 - ctx), min(W, x0 + w + ctx), min(H, y0 + h + ctx)

        panels = [caption(fit_cell(bg[cy0:cy1, cx0:cx1], cell), f"{e['id']} {e['category']} bg L={l_loc:.0f}")]
        for mult in v2["lum_mults"]:
            rgb = render_relative(rel, patch, tr["lab_bg_mean"], mult, v2["tex_gain"], v2["saturation"],
                                  acfg["relative"])
            out = alpha_paste(bg, rgb, rel.alpha, (x0, y0))
            panels.append(caption(fit_cell(out[cy0:cy1, cx0:cx1], cell), f"relative x{mult} (L~{l_loc * mult:.0f})"))
        out = alpha_paste(bg, ms_rgb, ms_a, (x0, y0))
        panels.append(caption(fit_cell(out[cy0:cy1, cx0:cx1], cell), "meanstd"))
        rows.append(np.hstack(sum([[p, hsep(p.shape[0])] for p in panels], [])[:-1]))

    right = np.vstack(sum([[r, np.full((6, rows[0].shape[1], 3), 255, np.uint8)] for r in rows], [])[:-1])

    # L1-01 reference (TEST image): fixed box, display only
    ref = acfg["viz"]["reference"]
    ref_img = load_and_preprocess(ROOT / cfg["paths"]["light1_defect"] / assign["light1_defect"][ref["id"]]["file"],
                                  cfg, source="light1_defect")
    bx0, by0, bx1, by1 = ref["box"]
    ref_crop = caption(fit_cell(ref_img[by0:by1, bx0:bx1], cell * 2), f"{ref['id']} real light1 (TEST, display only)")
    left = np.full((right.shape[0], ref_crop.shape[1], 3), 255, np.uint8)
    left[:ref_crop.shape[0]] = ref_crop
    write_png(out_dir / "contact_sheet_v2.png", np.hstack([left, hsep(right.shape[0], 12), right]))
    print(f"relative: tex_gain={v2['tex_gain']} saturation={v2['saturation']}  "
          f"white point shift (a, b): {np.round(tr['lab_bg_mean']['light1'][1:] - tr['lab_bg_mean']['light2'][1:], 2)}")
    print(f"viz -> {out_dir}")


if __name__ == "__main__":
    main()
