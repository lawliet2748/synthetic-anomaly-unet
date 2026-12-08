"""Stain augmentation v2 for the defect detector: uniform stain inside the real stain's shape.

Settings: configs/stain_aug.yaml (the real stain and its clean estimate come from src/stain.extract_stain
with configs/stain_gen.yaml, unchanged). The stain generator (src/stain.py, src/stain_model.py) is not
changed by this module.

v1 (src/stain.py) transfers the measured change FIELDS, which are low-passed (sigma 2) and therefore a
centre-dark gradient with a soft edge. v2 uses ONE value per quantity inside the shape:
  r  lightness ratio      L' = lowpass(L) * r + k * highpass(L)   (pins from the target background)
  k  pin-contrast scale
  da, db colour shift
applied uniformly over the shape, with only a narrow feather at the edge (Gaussian, feather_sigma_px).
The values are the real stain's averages over its shape, calibrated so that the SAME measurement
(stain_metrics) of the v2 stain on the clean estimate returns the real stain's averages.
"""
import cv2
import numpy as np

from src.preprocess import load_config
from src.stain import apply_change, extract_stain, to_lab

QUANT = ("ratio", "da", "db", "pin")


# --------------------------------------------------------------------------- measurement
def stain_metrics(clean, stained, shape, sigma=2.0, ring=(4, 10)):
    """Change inside `shape` between two aligned RGB uint8 patches (same size).
    ratio   mean low-pass L ratio stained / clean
    dL, da, db  mean low-pass Lab change
    pin     pin-contrast ratio: high-pass L energy inside / on a ring outside, stained relative to clean
    edge    mean |dL| in the 2 px band inside the edge / mean |dL| deeper than 4 px (1 = uniform)
    """
    a, b = to_lab(clean), to_lab(stained)
    lp = lambda x: cv2.GaussianBlur(x, (0, 0), sigma)
    la, lb = lp(a), lp(b)
    d = lb - la
    m = shape.astype(bool)
    din = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    dout = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    rg = (dout > ring[0]) & (dout <= ring[1])
    hp = lambda L: L - cv2.GaussianBlur(L, (0, 0), sigma)
    e = lambda L, k: np.sqrt((hp(L)[k] ** 2).mean())
    pin = (e(b[..., 0], m) / e(b[..., 0], rg)) / (e(a[..., 0], m) / e(a[..., 0], rg))
    d1 = cv2.GaussianBlur(b, (0, 0), 1.0) - cv2.GaussianBlur(a, (0, 0), 1.0)
    band, core = m & (din <= 2), m & (din > 4)
    edge = float(np.abs(d1[..., 0][band]).mean() / max(np.abs(d1[..., 0][core]).mean(), 1e-6)) if core.any() else float("nan")
    return dict(ratio=float((lb[..., 0][m] / np.maximum(la[..., 0][m], 1)).mean()), dL=float(d[..., 0][m].mean()),
                da=float(d[..., 1][m].mean()), db=float(d[..., 2][m].mean()), pin=float(pin), edge=edge)


# --------------------------------------------------------------------------- fields
def uniform_fields(shape_f, values, feather_sigma):
    """shape_f: float/bool shape (>= 0.5 inside). Returns change fields for src.stain.apply_change."""
    s = (np.asarray(shape_f, np.float32) >= 0.5).astype(np.float32)
    w = cv2.GaussianBlur(s, (0, 0), feather_sigma) if feather_sigma > 0 else s
    w = np.where(w < 1e-3, 0, w).astype(np.float32)
    return dict(r=(1 + (values["r"] - 1) * w).astype(np.float32), k=(1 + (values["k"] - 1) * w).astype(np.float32),
                da=(values["da"] * w).astype(np.float32), db=(values["db"] * w).astype(np.float32), w=w)


def build_uniform_stain(cfg=None, stain=None):
    """The real stain as shape + uniform values (calibrated). Returns dict(shape, values, real, v2, stain)."""
    cfg = cfg or load_config("configs/stain_aug.yaml")
    src_cfg = load_config(cfg["source_config"])
    stain = stain or extract_stain(src_cfg)
    sig = src_cfg["source"]["lowpass_sigma"]
    shape = stain["support"]
    real = stain_metrics(stain["clean"], stain["crop"], shape, sig)
    vals = dict(r=real["ratio"], k=real["pin"], da=real["da"], db=real["db"])
    fs = cfg["feather_sigma_px"]
    for _ in range(cfg["calibration_iters"]):         # same measurement on the clean estimate -> real averages
        got = stain_metrics(stain["clean"], apply_change(stain["clean"], uniform_fields(shape, vals, fs), (0, 0), sig),
                            shape, sig)
        vals["r"] = 1 + (vals["r"] - 1) * (real["ratio"] - 1) / (got["ratio"] - 1)
        vals["k"] = 1 + (vals["k"] - 1) * (real["pin"] - 1) / (got["pin"] - 1)
        vals["da"] += real["da"] - got["da"]
        vals["db"] *= real["db"] / got["db"]
    v2 = stain_metrics(stain["clean"], apply_change(stain["clean"], uniform_fields(shape, vals, fs), (0, 0), sig),
                       shape, sig)
    return dict(shape=shape, values={k: float(v) for k, v in vals.items()}, real=real, v2_on_clean=v2,
                stain=stain, sigma=sig, feather_sigma=fs)


# --------------------------------------------------------------------------- augmentation
def augment_uniform(u, a, rng):
    """Shape: elastic -> flip -> rotate + scale (re-thresholded, re-feathered: the edge stays narrow).
    Values: strength (log-uniform, centred on the real stain = 1), hue, chroma. Returns (fields, params)."""
    s = u["shape"].astype(np.float32)
    h, w = s.shape
    p = {}
    if rng.random() < a["elastic"]["prob"]:
        amp = float(rng.uniform(*a["elastic"]["alpha_px"]))
        dx = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), a["elastic"]["sigma_px"])
        dy = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), a["elastic"]["sigma_px"])
        dx *= amp / (np.abs(dx).max() + 1e-6)
        dy *= amp / (np.abs(dy).max() + 1e-6)
        gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
        s = cv2.remap(s, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        p["elastic_px"] = round(amp, 2)
    fh, fv = rng.random() < a["flip_prob"], rng.random() < a["flip_prob"]
    s = s[:, ::-1] if fh else s
    s = s[::-1] if fv else s
    ang, sc = float(rng.uniform(*a["rotation_deg"])), float(rng.uniform(*a["scale"]))
    S = int(np.ceil(max(h, w) * sc * 1.42)) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += (S / 2 - w / 2, S / 2 - h / 2)
    s = cv2.warpAffine(np.ascontiguousarray(s), M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=0) >= 0.5
    n, cc, stt, _ = cv2.connectedComponentsWithStats(s.astype(np.uint8), connectivity=8)
    if n > 2:
        s = cc == 1 + int(np.argmax(stt[1:, cv2.CC_STAT_AREA]))
    lo, hi = a["strength"]
    st = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if a.get("strength_log", True) else float(rng.uniform(lo, hi))
    hue = np.deg2rad(float(rng.uniform(*a["hue_deg"])))
    ch = float(rng.uniform(*a["chroma"]))
    v = u["values"]
    c, sn = np.cos(hue) * ch * st, np.sin(hue) * ch * st
    vals = dict(r=1 + st * (v["r"] - 1), k=float(np.clip(1 + st * (v["k"] - 1), 0.05, 2.0)),
                da=c * v["da"] - sn * v["db"], db=sn * v["da"] + c * v["db"])
    f = uniform_fields(s, vals, u["feather_sigma"])
    ys, xs = np.nonzero(f["w"] > 0)
    y0, y1, x0, x1 = max(0, ys.min() - 1), ys.max() + 2, max(0, xs.min() - 1), xs.max() + 2
    f = {k: np.ascontiguousarray(x[y0:y1, x0:x1]) for k, x in f.items()}
    p.update(flip_h=bool(fh), flip_v=bool(fv), rotation=round(ang, 1), scale=round(sc, 3), strength=round(st, 3),
             hue_deg=round(float(np.rad2deg(hue)), 1), chroma=round(ch, 3), area=int(s.sum()))
    return f, p


def paste_random(bg, fields, rng, margin, sigma):
    """Paste at a random position (whole stain inside the image). Returns (image, xy)."""
    H, W = bg.shape[:2]
    fh, fw = fields["w"].shape
    x = int(rng.integers(margin, W - fw - margin + 1))
    y = int(rng.integers(margin, H - fh - margin + 1))
    return apply_change(bg, fields, (x, y), sigma), (x, y)
