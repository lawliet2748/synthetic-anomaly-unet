"""Estimate how much blurrier light2 is than light1 at working scale.

Sharpness metric (contrast invariant): band ratio  S = std(I - G_s1(I)) / std(G_s1(I) - G_s2(I))
computed on grey background pixels. light2 = material images outside dilated object masks
(splits/material.txt only); light1 = train_bg. light1 is then blurred with increasing Gaussian
sigma until its S matches light2; that sigma is the light2-equivalent blur used for
null pastes in synthesis. Prints the result; writes outputs/viz/light2_blur/blur_match.png.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_real_assets import caption, read_list, read_mask, write_png  # noqa: E402
from src.preprocess import ROOT, load_and_preprocess, load_config  # noqa: E402

S1, S2 = 1.0, 3.0


def band_ratio(gray, valid):
    g1 = cv2.GaussianBlur(gray, (0, 0), S1)
    g2 = cv2.GaussianBlur(gray, (0, 0), S2)
    return float((gray - g1)[valid].std() / (g1 - g2)[valid].std())


def main():
    cfg = load_config()
    assign = load_config("configs/defect_assignment.yaml")
    by_file = {e["file"]: e for e in assign["light2_defect"].values()}
    ann = ROOT / cfg["annotate"]["out_dir"]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    l2 = []
    for p in read_list("splits/material.txt"):
        assert by_file[p.name]["role"] == "material"
        img = load_and_preprocess(p, cfg, source="light2_defect")
        obj = np.zeros(img.shape[:2], np.uint8)
        for f in ann.glob(f"{p.stem}_obj*.png"):
            obj |= read_mask(f).astype(np.uint8)
        valid = cv2.dilate(obj, k) == 0
        valid[:12], valid[-12:], valid[:, :12], valid[:, -12:] = False, False, False, False
        l2.append(band_ratio(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), valid))
    rng = np.random.default_rng(0)
    bg_files = read_list("splits/train_bg.txt")
    l1_imgs = [load_and_preprocess(bg_files[i], cfg, source="light1_clean")
               for i in rng.choice(len(bg_files), 20, replace=False)]
    valid = np.ones(l1_imgs[0].shape[:2], bool)
    valid[:12], valid[-12:], valid[:, :12], valid[:, -12:] = False, False, False, False
    target = float(np.median(l2))
    sigmas = np.round(np.arange(0.0, 1.61, 0.1), 2)
    curve = []
    for s in sigmas:
        vals = []
        for im in l1_imgs:
            g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
            if s > 0:
                g = cv2.GaussianBlur(g, (0, 0), float(s))
            vals.append(band_ratio(g, valid))
        curve.append(float(np.median(vals)))
    curve = np.array(curve)
    print(f"light2 band ratio: median {target:.3f} (range {min(l2):.3f}-{max(l2):.3f}, n={len(l2)})")
    for s, c in zip(sigmas, curve):
        print(f"  light1 blurred sigma {s:.1f}: {c:.3f}")
    # curve decreases with sigma: interpolate the matching sigma
    match = float(np.interp(-target, -curve, sigmas))
    lo = float(np.interp(-max(l2), -curve, sigmas))
    hi = float(np.interp(-min(l2), -curve, sigmas))
    print(f"light2-equivalent blur sigma: {match:.2f} (per-image range {lo:.2f}-{hi:.2f})")

    # visual check: light1 crop at sigma 0 / match, and a light2 crop, same region
    out = ROOT / cfg["paths"]["viz"] / "light2_blur"
    out.mkdir(parents=True, exist_ok=True)
    l2_img = load_and_preprocess(read_list("splits/material.txt")[0], cfg, source="light2_defect")
    y0, x0, n = 360, 60, 64
    crops = [l1_imgs[0][y0:y0 + n, x0:x0 + n],
             (cv2.GaussianBlur(l1_imgs[0], (0, 0), match) if match > 0 else l1_imgs[0])[y0:y0 + n, x0:x0 + n],
             l2_img[y0:y0 + n, x0:x0 + n]]
    names = ["light1", f"light1 blur {match:.2f}", "light2"]
    cells = [caption(cv2.resize(c, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST), t) for c, t in zip(crops, names)]
    write_png(out / "blur_match.png", np.hstack(cells))


if __name__ == "__main__":
    main()
