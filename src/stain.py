"""Stain transfer and paired data for the stain generator (configs/stain_gen.yaml).

Separate from the defect detector: nothing here is used by detector synthesis, training or evaluation.

A stain is stored as CHANGE FIELDS on an 80x80 working-scale patch, measured against an estimate of
the same place without the stain (aligned kits7_arm2 backgrounds):
  r   low-pass lightness ratio   L_stain_lp / L_clean_lp
  dab low-pass colour shift      (a, b)_stain_lp - (a, b)_clean_lp
  k   pin-contrast scale         local high-pass energy stain / clean
  w   stain weight 0..1          1 inside the support, fading to 0 over falloff_px
Applying it to any background keeps that background's own pins (its high-pass part):
  L' = lowpass(L) * r + k * highpass(L),   (a, b)' = (a, b) + dab
so the pins can never be misaligned. This is still cut-and-paste of the one real stain; only the
change is pasted instead of the pixels.
"""
import cv2
import numpy as np

from src.preprocess import ROOT, load_config, read_rgb, to_working
from src.synth import load_backgrounds


def to_lab(rgb_u8):
    return cv2.cvtColor(np.asarray(rgb_u8, np.float32) / 255, cv2.COLOR_RGB2LAB)


def to_rgb_u8(lab):
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(rgb * 255, 0, 255).round().astype(np.uint8)


def _gray(a):
    return cv2.cvtColor(np.asarray(a), cv2.COLOR_RGB2GRAY).astype(np.float32)


def phase_shift(ga, gb, hann):
    """Global translation of b relative to a. cv2.phaseCorrelate (OpenCV 5.0.0) overwrites BOTH
    inputs in place when a window is given, so it only ever gets copies."""
    (sx, sy), _ = cv2.phaseCorrelate(ga.copy(), gb.copy(), hann)
    return int(round(sx)), int(round(sy))


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# --------------------------------------------------------------------------- extraction
def extract_stain(cfg, common=None):
    """Measure the change fields of the real stain. Returns dict of fields + diagnostics."""
    common = common or load_config()
    s = cfg["source"]
    raw = read_rgb(ROOT / s["image"])
    img = to_working(raw, common, source="light1_clean")
    H0, W0 = raw.shape[:2]
    H, W = img.shape[:2]
    cx = int(round(s["centre_original_px"][0] * W / W0))
    cy = int(round(s["centre_original_px"][1] * H / H0))
    T, r = s["half_px"], s["search_px"]
    refs_arr, _ = load_backgrounds(s["references"], common)
    ga = _gray(img)
    hann = cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F)
    tpl = ga[cy - T:cy + T, cx - T:cx + T]
    refs, scores = [], []
    for b in refs_arr:
        gb = _gray(b)
        gx, gy = phase_shift(ga, gb, hann)
        y0, x0 = cy - T + gy - r, cx - T + gx - r
        if y0 < 0 or x0 < 0 or y0 + 2 * (T + r) > H or x0 + 2 * (T + r) > W:
            continue
        res = cv2.matchTemplate(gb[y0:y0 + 2 * (T + r), x0:x0 + 2 * (T + r)], tpl, cv2.TM_CCOEFF_NORMED)
        iy, ix = np.unravel_index(np.argmax(res), res.shape)
        refs.append(np.asarray(b)[y0 + iy:y0 + iy + 2 * T, x0 + ix:x0 + ix + 2 * T])
        scores.append(float(res[iy, ix]))
    scores = np.array(scores)
    top = np.argsort(-scores)[:s["top_k"]]
    crop = img[cy - T:cy + T, cx - T:cx + T]
    lab_s = to_lab(crop)
    lab_r = np.median(np.stack([to_lab(refs[k]) for k in top]), 0)
    yy, xx = np.mgrid[-T:T, -T:T] + 0.5
    ring = np.hypot(xx, yy) > s["ring_inner_px"]
    lp = lambda x: cv2.GaussianBlur(x, (0, 0), s["lowpass_sigma"])
    ls, lr = lp(lab_s), lp(lab_r)
    off = np.array([np.median((ls - lr)[..., c][ring]) for c in range(3)], np.float32)
    lr = lr + off                                   # clean estimate, brightness/colour matched on the ring
    d = ls - lr
    hp = lambda L: L - cv2.GaussianBlur(L, (0, 0), s["lowpass_sigma"])
    en = lambda L: np.sqrt(cv2.GaussianBlur(hp(L) ** 2, (0, 0), s["contrast_sigma"]))
    kr = en(lab_s[..., 0]) / np.maximum(en(lab_r[..., 0]), 1e-3)
    kr = kr / np.median(kr[ring])                   # sharpness difference of the references
    sup = s["support"]
    strength = np.maximum(np.abs(d[..., 0]) / sup["dl_scale"], np.abs(d[..., 2]) / sup["db_scale"])
    m = (strength >= sup["threshold"]).astype(np.uint8)
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    c0 = lab_cc[T, T] if lab_cc[T, T] else 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    support = lab_cc == c0
    dist = cv2.distanceTransform((~support).astype(np.uint8), cv2.DIST_L2, 5)
    w = 1 - smoothstep(dist / sup["falloff_px"])
    fields = dict(
        r=np.where(w > 0, ls[..., 0] / np.maximum(lr[..., 0], 1.0), 1.0).astype(np.float32),
        da=(d[..., 1] * w).astype(np.float32), db=(d[..., 2] * w).astype(np.float32),
        k=np.clip(np.where(w > 0, kr, 1.0), *s["contrast_clip"]).astype(np.float32),
        w=w.astype(np.float32))
    fields["r"] = 1 + (fields["r"] - 1) * w
    fields["k"] = 1 + (fields["k"] - 1) * w
    area = int(support.sum())
    diag = dict(centre_work=(cx, cy), n_refs=len(refs), ncc_top=(float(scores[top].min()), float(scores[top].max())),
                ncc_all=np.percentile(scores, [0, 50, 100]).round(3).tolist(), ring_offset=off.round(2).tolist(),
                support_area_px=area, equivalent_diameter_px=float(2 * np.sqrt(area / np.pi)),
                centre_change=dict(dL=float(d[..., 0][support].mean()), da=float(d[..., 1][support].mean()),
                                   db=float(d[..., 2][support].mean()), k=float(kr[support].mean())),
                ring_noise_std=dict(dL=float(d[..., 0][ring].std()), db=float(d[..., 2][ring].std())))
    return dict(fields=fields, support=support, crop=crop, clean=to_rgb_u8(lab_r + off), diag=diag)


# --------------------------------------------------------------------------- transfer
def apply_change(bg_rgb, fields, xy, lowpass_sigma):
    """Apply change fields (patch at top-left xy, may be any size) to a working-scale RGB image.
    Pixels with w == 0 are copied exactly. Returns a new uint8 image."""
    out = bg_rgb.copy()
    h, w = fields["w"].shape
    x, y = xy
    H, W = bg_rgb.shape[:2]
    pad = int(np.ceil(3 * lowpass_sigma)) + 1
    X0, Y0, X1, Y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    lab = to_lab(bg_rgb[Y0:Y1, X0:X1])
    L = lab[..., 0]
    lpL = cv2.GaussianBlur(L, (0, 0), lowpass_sigma)
    sl = (slice(y - Y0, y - Y0 + h), slice(x - X0, x - X0 + w))
    new = lab[sl].copy()
    new[..., 0] = lpL[sl] * fields["r"] + fields["k"] * (L[sl] - lpL[sl])
    new[..., 1] += fields["da"]
    new[..., 2] += fields["db"]
    new[..., 0] = np.clip(new[..., 0], 0, 100)
    rgb = to_rgb_u8(new)
    keep = fields["w"] > 0
    region = out[y:y + h, x:x + w]
    region[keep] = rgb[keep]
    return out


# --------------------------------------------------------------------------- augmentation
def augment_fields(fields, a, rng):
    """Elastic -> flip -> rotate + scale -> strength / hue / chroma. Returns (fields, params)."""
    h, w = fields["w"].shape
    z = {"r": fields["r"] - 1, "k": fields["k"] - 1, "da": fields["da"], "db": fields["db"], "w": fields["w"]}
    p = {}
    if rng.random() < a["elastic"]["prob"]:
        amp = float(rng.uniform(*a["elastic"]["alpha_px"]))
        dx = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), a["elastic"]["sigma_px"])
        dy = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), a["elastic"]["sigma_px"])
        dx *= amp / (np.abs(dx).max() + 1e-6)
        dy *= amp / (np.abs(dy).max() + 1e-6)
        gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
        z = {n: cv2.remap(v, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
             for n, v in z.items()}
        p["elastic_px"] = round(amp, 2)
    fh, fv = rng.random() < a["flip_prob"], rng.random() < a["flip_prob"]
    if fh:
        z = {n: v[:, ::-1] for n, v in z.items()}
    if fv:
        z = {n: v[::-1] for n, v in z.items()}
    ang = float(rng.uniform(*a["rotation_deg"]))
    sc = float(rng.uniform(*a["scale"]))
    S = int(np.ceil(max(h, w) * sc * 1.42)) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += (S / 2 - w / 2, S / 2 - h / 2)
    z = {n: cv2.warpAffine(np.ascontiguousarray(v), M, (S, S), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0) for n, v in z.items()}
    st = float(rng.uniform(*a["strength"]))
    hue = np.deg2rad(float(rng.uniform(*a["hue_deg"])))
    ch = float(rng.uniform(*a["chroma"]))
    c, s_ = np.cos(hue) * ch * st, np.sin(hue) * ch * st
    da, db = c * z["da"] - s_ * z["db"], s_ * z["da"] + c * z["db"]
    out = dict(r=1 + st * z["r"], k=np.clip(1 + st * z["k"], 0.05, 2.0), da=da, db=db, w=np.clip(z["w"], 0, 1))
    # crop to the non-zero extent (+1 px)
    ys, xs = np.nonzero(out["w"] > 1e-3)
    y0, y1, x0, x1 = max(0, ys.min() - 1), ys.max() + 2, max(0, xs.min() - 1), xs.max() + 2
    out = {n: np.ascontiguousarray(v[y0:y1, x0:x1], dtype=np.float32) for n, v in out.items()}
    p.update(flip_h=bool(fh), flip_v=bool(fv), rotation=round(ang, 1), scale=round(sc, 3), strength=round(st, 3),
             hue_deg=round(float(np.rad2deg(hue)), 1), chroma=round(ch, 3))
    return out, p


def stain_support(fields, thr=0.5):
    return fields["w"] >= thr


def make_range_mask(support, mcfg, rng, kind=None):
    """The drawn range: the stain support itself, dilated, or dilated with an irregular boundary."""
    kinds = list(mcfg["probs"])
    kind = kind or kinds[int(rng.choice(len(kinds), p=np.array([mcfg["probs"][k] for k in kinds], float)))]
    pad = 16
    sp = np.pad(support, pad).astype(np.uint8)
    if kind == "exact":
        m = sp.astype(bool)
        d = 0
    elif kind == "dilated":
        d = int(rng.integers(mcfg["dilate_px"][0], mcfg["dilate_px"][1] + 1))
        dist = cv2.distanceTransform(1 - sp, cv2.DIST_L2, 5)
        m = dist <= d
    else:
        ic = mcfg["irregular"]
        d = int(rng.integers(ic["dilate_px"][0], ic["dilate_px"][1] + 1))
        dist = cv2.distanceTransform(1 - sp, cv2.DIST_L2, 5)
        noise = cv2.GaussianBlur(rng.standard_normal(sp.shape).astype(np.float32), (0, 0), ic["noise_sigma_px"])
        noise *= ic["noise_px"] / (noise.std() + 1e-6)
        m = dist <= d + noise
        if mcfg.get("keep_stain_core", True):
            m |= cv2.erode(sp, np.ones((3, 3), np.uint8)).astype(bool)
        n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        if n > 2:
            m = cc == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return m, pad, dict(kind=kind, dilate_px=d)


# --------------------------------------------------------------------------- pairs
class StainPairs:
    """Paired data: input = clean crop + range mask, target = crop with the transferred stain."""

    def __init__(self, cfg, bg_lists=None, common=None, stain=None):
        self.cfg = cfg
        self.common = common or load_config()
        self.stain = stain or extract_stain(cfg, self.common)
        self.bg_lists = bg_lists or cfg["backgrounds"]
        self._arrays = None

    @property
    def arrays(self):
        if self._arrays is None:
            self._arrays = [load_backgrounds(lst, self.common)[0] for lst in self.bg_lists]
        return self._arrays

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_arrays"] = None
        return d

    def background(self, rng):
        src = int(rng.integers(len(self.bg_lists)))
        arr = self.arrays[src]
        i = int(rng.integers(len(arr)))
        return np.asarray(arr[i]), (src, i)

    def full_pair(self, rng, bg=None, mask_kind=None, fields=None, xy=None):
        """Whole working-scale image pair. Returns (clean, mask, target, meta)."""
        cfg = self.cfg
        if bg is None:
            bg, bid = self.background(rng)
        else:
            bid = None
        if fields is None:
            fields, ap = augment_fields(self.stain["fields"], cfg["augment"], rng)
        else:
            ap = {}
        sup = stain_support(fields)
        m_pad, pad, mp = make_range_mask(sup, cfg["mask_shapes"], rng, mask_kind)
        H, W = bg.shape[:2]
        fh, fw = fields["w"].shape
        mg = cfg["placement_margin_px"] + pad
        if xy is None:
            x = int(rng.integers(mg, W - fw - mg + 1))
            y = int(rng.integers(mg, H - fh - mg + 1))
        else:
            x, y = xy
        target = apply_change(bg, fields, (x, y), cfg["source"]["lowpass_sigma"])
        mask = np.zeros((H, W), bool)
        mh, mw = m_pad.shape
        ys, xs = np.nonzero(m_pad)
        mask[np.clip(ys + y - pad, 0, H - 1), np.clip(xs + x - pad, 0, W - 1)] = True
        target = np.where(mask[..., None], target, bg)          # outside the range: unchanged
        meta = dict(bg=bid, xy=(x, y), stain_hw=(fh, fw), aug=ap, mask=mp,
                    stain_area=int(sup.sum()), range_area=int(mask.sum()))
        return bg, mask, target, meta

    def crop_box(self, mask):
        c = self.cfg["crop_px"]
        H, W = mask.shape
        ys, xs = np.nonzero(mask)
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        y0 = int(np.clip(cy - c // 2, 0, H - c))
        x0 = int(np.clip(cx - c // 2, 0, W - c))
        return x0, y0, c

    def crop_pair(self, rng, **kw):
        bg, mask, target, meta = self.full_pair(rng, **kw)
        x0, y0, c = self.crop_box(mask)
        sl = (slice(y0, y0 + c), slice(x0, x0 + c))
        meta["crop_xy"] = (x0, y0)
        return bg[sl], mask[sl], target[sl], meta
