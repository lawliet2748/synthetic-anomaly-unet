"""Build the real defect asset library from material images (splits/material.txt only).

1. Cut each annotated object into an RGBA PNG (inward 1-2 px feather, holes alpha 0).
2. light2 -> light1 colour transfer per RGB channel, from background statistics:
     light2: material images outside the dilated object masks
     light1: all train_bg images at working scale
   Two versions: mean/std matching and histogram matching. Parameters saved to
   data/assets/real/color_transfer.json so synthesis can reuse them.
3. Contact sheet (orig / meanstd / histmatch, each also pasted on a light1 background).
4. Reference: L1-01 (test image) crop at a fixed box, display only.

Outputs:
  data/assets/real/<id>_obj<k>_<variant>.png   RGBA assets
  data/assets/real/index.csv                   id, obj, category, size, files
  data/assets/real/color_transfer.json
  outputs/viz/assets_real/contact_sheet.png, reference_L1-01.png, bg_histograms.png
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.asset_color import alpha_paste as paste, apply_meanstd, rgb_to_lab  # noqa: E402
from src.preprocess import ROOT, load_and_preprocess, load_config  # noqa: E402


# --------------------------------------------------------------------------- io helpers
def read_list(p):
    return [ROOT / ln for ln in (ROOT / p).read_text(encoding="utf-8").splitlines() if ln.strip()]


def read_mask(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE) > 127


def write_png(path, arr):
    if arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    else:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", arr)
    buf.tofile(str(path))


# --------------------------------------------------------------------------- colour transfer
class ChannelStats:
    """Pooled per-channel histogram (uint8), from which mean/std/CDF are derived.
    Also accumulates Lab channel sums for the relative colour mode."""

    def __init__(self):
        self.hist = np.zeros((3, 256), np.float64)
        self.lab_sum = np.zeros(3, np.float64)
        self.n = 0

    def add(self, pixels):  # (N, 3) uint8
        for c in range(3):
            self.hist[c] += np.bincount(pixels[:, c], minlength=256)
        self.lab_sum += rgb_to_lab(pixels[None])[0].astype(np.float64).sum(0)
        self.n += len(pixels)

    def lab_mean(self):
        return self.lab_sum / self.n

    def mean_std(self):
        v = np.arange(256)
        n = self.hist.sum(1)
        mu = (self.hist * v).sum(1) / n
        sd = np.sqrt((self.hist * (v - mu[:, None]) ** 2).sum(1) / n)
        return mu, sd

    def cdf(self):
        c = np.cumsum(self.hist, 1)
        return c / c[:, -1:]


def hist_match_lut(src, ref):
    """Per-channel uint8 LUT mapping src distribution onto ref."""
    # src CDF at bin midpoints: a large bin (e.g. clipped 255 in light2) maps to the middle of
    # its share of the ref distribution instead of the top
    s = src.cdf() - 0.5 * src.hist / src.hist.sum(1, keepdims=True)
    r = ref.cdf()
    lut = np.zeros((3, 256), np.uint8)
    for c in range(3):
        # smallest ref level whose CDF reaches the src CDF (np.interp is ill-defined on the
        # flat CDF tail of ref and sent the src top bin to 255)
        lut[c] = np.clip(np.searchsorted(r[c], s[c] - 1e-9, side="left"), 0, 255)
    return lut


def apply_lut(rgb, lut):
    out = np.empty_like(rgb)
    for c in range(3):
        out[..., c] = lut[c][rgb[..., c]]
    return out


# --------------------------------------------------------------------------- assets
def feather_alpha(mask, feather):
    """Inward ramp: boundary pixel ~1/feather, full opacity after `feather` px. Holes stay 0."""
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    return np.clip(d / feather, 0, 1)


def cut(img, mask, pad, feather):
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad + 1)
    a = feather_alpha(mask, feather)[y0:y1, x0:x1]
    rgb = img[y0:y1, x0:x1].copy()
    rgb[a == 0] = 0  # no background colour stored under transparent pixels
    return rgb, (a * 255).round().astype(np.uint8), (x0, y0)


# --------------------------------------------------------------------------- viz helpers
def fit_cell(img, cell):
    h, w = img.shape[:2]
    f = max(1, int(cell // max(h, w)))
    big = cv2.resize(img, (w * f, h * f), interpolation=cv2.INTER_NEAREST)
    if max(big.shape[:2]) > cell:
        s = cell / max(big.shape[:2])
        big = cv2.resize(big, (max(1, int(big.shape[1] * s)), max(1, int(big.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.full((cell, cell, 3), 255, np.uint8)
    y, x = (cell - big.shape[0]) // 2, (cell - big.shape[1]) // 2
    out[y:y + big.shape[0], x:x + big.shape[1]] = big
    return out


def on_checker(rgb, alpha, sq=4):
    h, w = alpha.shape
    yy, xx = np.mgrid[0:h, 0:w]
    chk = np.where(((yy // sq + xx // sq) % 2)[..., None] == 0, 150, 110).astype(np.float32)
    chk = np.repeat(chk, 3, 2)
    a = alpha[..., None] / 255
    return (chk * (1 - a) + rgb * a).astype(np.uint8)


def caption(img, text, h=22):
    bar = np.zeros((h, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (4, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def hsep(h, w=6):
    return np.full((h, w, 3), 255, np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/assets_real.yaml")
    ap.add_argument("--common", default="configs/common.yaml")
    ap.add_argument("--assignment", default="configs/defect_assignment.yaml")
    args = ap.parse_args()
    cfg = load_config(args.common)
    acfg = load_config(args.config)
    assign = load_config(args.assignment)
    rng = np.random.default_rng(acfg["seed"])
    out_dir = ROOT / acfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = ROOT / acfg["viz"]["out_dir"]
    viz_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = ROOT / cfg["annotate"]["out_dir"]
    ex, ct, vz = acfg["extract"], acfg["color_transfer"], acfg["viz"]

    # material images only
    by_file = {e["file"]: (tag, e) for tag, e in assign["light2_defect"].items()}
    material = read_list("splits/material.txt")
    items = []
    for p in material:
        tag, e = by_file[p.name]
        assert e["role"] == "material", f"{tag} is not material"
        img = load_and_preprocess(p, cfg, source="light2_defect")
        files = sorted(ann_dir.glob(f"{p.stem}_obj*.png"), key=lambda f: int(f.stem.rsplit("_obj", 1)[1]))
        masks = [read_mask(f) for f in files]
        items.append(dict(id=tag, category=e["category"], img=img, masks=masks))
    print(f"material images: {len(items)}, objects: {sum(len(i['masks']) for i in items)}")

    # ---- background statistics
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ct["bg_exclude_dilate_px"] + 1,) * 2)
    l2 = ChannelStats()
    for it in items:
        obj = np.zeros(it["img"].shape[:2], np.uint8)
        for m in it["masks"]:
            obj |= m.astype(np.uint8)
        bg = cv2.dilate(obj, k) == 0
        l2.add(it["img"][bg])
    l1 = ChannelStats()
    l1_files = read_list(ct["light1_source"])
    l1_imgs = []
    for p in l1_files:
        im = load_and_preprocess(p, cfg, source="light1_clean")
        l1.add(im.reshape(-1, 3))
        l1_imgs.append(im)
    mu2, sd2 = l2.mean_std()
    mu1, sd1 = l1.mean_std()
    params = dict(src_mean=mu2, src_std=sd2, dst_mean=mu1, dst_std=sd1)
    lut = hist_match_lut(l2, l1)
    print(f"light2 bg ({int(l2.hist[0].sum())} px): mean {np.round(mu2, 1)} std {np.round(sd2, 1)}")
    print(f"light1 bg ({len(l1_files)} imgs):     mean {np.round(mu1, 1)} std {np.round(sd1, 1)}")
    print(f"Lab bg mean  light2 {np.round(l2.lab_mean(), 2)}  light1 {np.round(l1.lab_mean(), 2)}")
    print(f"meanstd gain {np.round(sd1 / sd2, 3)}  offset {np.round(mu1 - mu2 * sd1 / sd2, 1)}")
    with open(out_dir / "color_transfer.json", "w", encoding="utf-8") as f:
        json.dump(dict(space="RGB", meanstd={k2: v.tolist() for k2, v in params.items()},
                       histmatch_lut=lut.tolist(),
                       lab_bg_mean=dict(light2=l2.lab_mean().tolist(), light1=l1.lab_mean().tolist()),
                       light2_bg_source="splits/material.txt (outside dilated masks)",
                       light1_bg_source=ct["light1_source"]), f, indent=1)

    # background histogram plot (light2 bg, light1 bg, light2 bg after each transfer)
    plot_h, plot_w = 160, 256 * 2
    rows = []
    l2_px = np.concatenate([it["img"][cv2.dilate(np.any(it["masks"], 0).astype(np.uint8), k) == 0] for it in items])
    for name, px in (("light2 bg", l2_px), ("light1 bg", np.concatenate([i.reshape(-1, 3) for i in l1_imgs[::10]])),
                     ("light2 bg meanstd", apply_meanstd(l2_px[None], params)[0]),
                     ("light2 bg histmatch", apply_lut(l2_px[None], lut)[0])):
        canvas = np.full((plot_h, plot_w, 3), 255, np.uint8)
        for c, col in enumerate([(220, 40, 40), (40, 160, 40), (40, 70, 220)]):
            h = np.bincount(px[:, c], minlength=256).astype(np.float64)
            h = h / h.max()
            pts = np.stack([np.arange(256) * 2, plot_h - 1 - h * (plot_h - 10)], 1).astype(np.int32)
            cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
        rows.append(caption(canvas, name))
    write_png(viz_dir / "bg_histograms.png", np.vstack(rows))

    # ---- cut + transfer + save
    variants = ct["variants"]
    index, entries = [], []
    for it in items:
        for k_obj, m in enumerate(it["masks"], 1):
            rgb, alpha, xy = cut(it["img"], m, ex["pad_px"], ex["feather_px"])
            out = {"orig": rgb, "meanstd": apply_meanstd(rgb, params), "histmatch": apply_lut(rgb, lut)}
            files = {}
            for v in variants:
                x = out[v].copy()
                x[alpha == 0] = 0
                name = f"{it['id']}_obj{k_obj}_{v}.png"
                write_png(out_dir / name, np.dstack([x, alpha]))
                files[v] = name
            ys, xs = np.nonzero(alpha)
            index.append(dict(id=it["id"], obj=k_obj, category=it["category"],
                              w=int(xs.max() - xs.min() + 1), h=int(ys.max() - ys.min() + 1),
                              area=int((alpha > 127).sum()), **{f"file_{v}": files[v] for v in variants}))
            entries.append(dict(id=it["id"], obj=k_obj, category=it["category"], out=out, alpha=alpha, xy=xy))
    with open(out_dir / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    print(f"assets: {len(index)} objects x {len(variants)} variants -> {out_dir}")

    # ---- contact sheet
    cell, ctx = vz["cell_px"], vz["context_px"]
    bg_img = l1_imgs[int(rng.integers(len(l1_imgs)))]
    H, W = bg_img.shape[:2]
    sheet_rows = []
    for e in entries:
        a = e["alpha"]
        x0, y0 = e["xy"]
        h, w = a.shape
        # paste at the original position (same socket structure under it); keep inside image
        x0, y0 = min(x0, W - w), min(y0, H - h)
        cx0, cy0 = max(0, x0 - ctx), max(0, y0 - ctx)
        cx1, cy1 = min(W, x0 + w + ctx), min(H, y0 + h + ctx)
        panels = [caption(fit_cell(bg_img[cy0:cy1, cx0:cx1], cell), f"{e['id']} {e['category']} (light1 bg)")]
        for v in variants:
            panels.append(caption(fit_cell(on_checker(e["out"][v], a), cell), f"{e['id']} {v}"))
        for v in variants:
            pasted = paste(bg_img, e["out"][v], a, (x0, y0))
            panels.append(caption(fit_cell(pasted[cy0:cy1, cx0:cx1], cell), f"{e['id']} {v} pasted"))
        sheet_rows.append(np.hstack(sum([[p, hsep(p.shape[0])] for p in panels], [])[:-1]))
    sheet = np.vstack(sum([[r, np.full((6, r.shape[1], 3), 255, np.uint8)] for r in sheet_rows], [])[:-1])
    write_png(viz_dir / "contact_sheet.png", sheet)

    # ---- reference: L1-01 crop (TEST image, display only; fixed box, no mask read)
    ref = vz["reference"]
    ref_file = assign["light1_defect"][ref["id"]]["file"]
    ref_img = load_and_preprocess(ROOT / cfg["paths"]["light1_defect"] / ref_file, cfg, source="light1_defect")
    bx0, by0, bx1, by1 = ref["box"]
    ref_crop = caption(fit_cell(ref_img[by0:by1, bx0:bx1], cell * 2),
                       f"{ref['id']} real light1 defect (TEST, display only)")
    # same zoom level: pasted versions of every asset, one row per variant
    ref_rows = []
    for v in variants:
        cells = []
        for e in entries:
            a = e["alpha"]
            x0, y0 = min(e["xy"][0], W - a.shape[1]), min(e["xy"][1], H - a.shape[0])
            pasted = paste(bg_img, e["out"][v], a, (x0, y0))
            cx0, cy0 = max(0, x0 - ctx), max(0, y0 - ctx)
            cells.append(caption(fit_cell(pasted[cy0:min(H, y0 + a.shape[0] + ctx), cx0:min(W, x0 + a.shape[1] + ctx)], cell),
                                 f"{e['id']} {v}"))
        half = (len(cells) + 1) // 2
        for part in (cells[:half], cells[half:]):
            while len(part) < half:
                part.append(np.full_like(cells[0], 255))
            ref_rows.append(np.hstack(sum([[c, hsep(c.shape[0])] for c in part], [])[:-1]))
    right = np.vstack(sum([[r, np.full((6, ref_rows[0].shape[1], 3), 255, np.uint8)] for r in ref_rows], [])[:-1])
    left = np.full((right.shape[0], ref_crop.shape[1], 3), 255, np.uint8)
    left[:ref_crop.shape[0]] = ref_crop[:right.shape[0]]
    write_png(viz_dir / f"reference_{ref['id']}.png", np.hstack([left, hsep(right.shape[0], 12), right]))
    print(f"viz -> {viz_dir}")


if __name__ == "__main__":
    main()
