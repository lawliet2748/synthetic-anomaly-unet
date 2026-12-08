"""Procedural defect shapes and irregular silhouettes.

generate(rng, long_side, pcfg) -> rgb uint8 (h, w, 3), coverage alpha uint8, opacity float, info
  shapes:    polygon, ellipse, line, fiber, ring, hollow (outline of a polygon)
  materials: metal, plastic, black
  translucent: opacity < 1 (low alpha) and low-contrast colouring
The label mask comes from the coverage alpha (geometry), not from opacity, so translucent
objects are still labelled as defects.
"""
import cv2
import numpy as np


# --------------------------------------------------------------------------- silhouettes
def rect_fill(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (_, _), (rw, rh), _ = cv2.minAreaRect(np.vstack(cs))
    return mask.sum() / max(rw * rh, 1.0)


def random_polygon_mask(h, w, pcfg, rng):
    """Star-shaped random polygon filling an h x w box (optionally rounded into a blob).
    pcfg: n_vertices, radius_jitter, smooth_prob, smooth_sigma_frac, max_fill."""
    for _ in range(100):
        n = int(rng.integers(pcfg["n_vertices"][0], pcfg["n_vertices"][1] + 1))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        jit = rng.uniform(*pcfg["radius_jitter"])
        r = np.clip(1 + rng.normal(0, jit, n), 0.25, 1.0)
        cx, cy = (w - 1) / 2, (h - 1) / 2
        pts = np.stack([cx + r * np.cos(ang) * (w / 2 - 1), cy + r * np.sin(ang) * (h / 2 - 1)], 1)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
        if rng.random() < pcfg["smooth_prob"]:
            sig = pcfg["smooth_sigma_frac"] * max(h, w)
            mask = (cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sig) >= 0.5).astype(np.uint8)
        if mask.sum() < 16:
            continue
        # judge rectangularity on the trimmed silhouette (axis-aligned and rotated boxes)
        ys, xs = np.nonzero(mask)
        trimmed = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(bool)
        fill = max(trimmed.mean(), rect_fill(trimmed))
        if 0.2 <= trimmed.mean() and fill <= pcfg["max_fill"]:
            return mask.astype(bool)
    raise RuntimeError("could not sample a polygon")


# --------------------------------------------------------------------------- materials
def _material(rng, h, w, kind):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, np.pi)
    t = (np.cos(ang) * xx + np.sin(ang) * yy) / max(h, w)  # 0..~1 along a random direction
    noise = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), rng.uniform(0.5, 1.5))
    if kind == "metal":
        base = rng.uniform(110, 225)
        grad = rng.uniform(-50, 50) * (t - 0.5)
        pos, width = rng.uniform(0.2, 0.8), rng.uniform(0.04, 0.15)
        spec = rng.uniform(20, 70) * np.exp(-((t - pos) / width) ** 2)
        v = base + grad + spec + noise * rng.uniform(3, 10)
        tint = np.array([1.0, 1.0, 1.0]) + rng.uniform(-0.04, 0.04, 3)
        rgb = v[..., None] * tint
    elif kind == "plastic":
        hsv = np.uint8([[[rng.integers(0, 180), rng.integers(70, 230), rng.integers(90, 240)]]])
        col = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)
        shade = 1 + rng.uniform(-0.25, 0.25) * (t - 0.5) * 2
        rgb = col * shade[..., None] + noise[..., None] * rng.uniform(2, 6)
    else:  # black
        base = rng.uniform(12, 55)
        pos, width = rng.uniform(0.2, 0.8), rng.uniform(0.05, 0.2)
        spec = rng.uniform(5, 30) * np.exp(-((t - pos) / width) ** 2)
        rgb = (base + spec + noise * rng.uniform(2, 6))[..., None].repeat(3, 2)
    return np.clip(rgb, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- shapes
def _curve(rng, h, w, n, wiggle):
    """Smooth random polyline across the box."""
    p0 = np.array([rng.uniform(0, w * 0.2), rng.uniform(0, h)])
    p1 = np.array([rng.uniform(w * 0.8, w), rng.uniform(0, h)])
    t = np.linspace(0, 1, n)[:, None]
    pts = p0 + (p1 - p0) * t
    normal = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / (np.linalg.norm(p1 - p0) + 1e-6)
    off = np.cumsum(rng.normal(0, wiggle, n))
    off -= np.linspace(off[0], off[-1], n)
    return pts + normal * off[:, None] * max(h, w)


def _shape_mask(rng, kind, long_side, pcfg):
    L = int(long_side)
    if kind in ("polygon", "hollow"):
        s = int(max(6, L / rng.uniform(1.0, 2.5)))
        h, w = (s, L) if rng.random() < 0.5 else (L, s)
        m = random_polygon_mask(h, w, pcfg["polygon"], rng).astype(np.uint8)
        if kind == "hollow":
            t = int(rng.integers(2, max(3, int(min(h, w) * 0.2)) + 1))
            inner = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 1, 2 * t + 1)))
            m = m & (1 - inner)
        return m
    if kind in ("ellipse", "ring"):
        ar = rng.uniform(1.0, 1.8)
        h, w = L, max(6, int(L / ar))
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, (w // 2, h // 2), (w // 2 - 1, h // 2 - 1), 0, 0, 360, 1, -1)
        if kind == "ring":
            k = rng.uniform(*pcfg["ring_inner_ratio"])
            cv2.ellipse(m, (w // 2, h // 2), (max(1, int((w // 2 - 1) * k)), max(1, int((h // 2 - 1) * k))),
                        0, 0, 360, 0, -1)
        return m
    if kind == "line":
        th = int(rng.integers(*pcfg["line_thickness"]))
        h, w = max(th + 4, int(L * rng.uniform(0.1, 0.5))), L
        pts = _curve(rng, h, w, int(rng.integers(2, 4)), 0.02)
        m = np.zeros((h, w), np.uint8)
        cv2.polylines(m, [np.round(pts).astype(np.int32)], False, 1, th, cv2.LINE_8)
        return m
    if kind == "fiber":
        th = int(rng.integers(*pcfg["fiber_thickness"]))
        h, w = max(th + 4, int(L * rng.uniform(0.15, 0.6))), L
        pts = _curve(rng, h, w, 40, 0.03)
        m = np.zeros((h, w), np.uint8)
        cv2.polylines(m, [np.round(pts).astype(np.int32)], False, 1, th, cv2.LINE_8)
        return m
    raise ValueError(kind)


def _choice(rng, weights):
    keys = list(weights)
    p = np.array([weights[k] for k in keys], float)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def generate(rng, long_side, pcfg):
    shape = _choice(rng, pcfg["shape_weights"])
    material = _choice(rng, pcfg["material_weights"])
    m = _shape_mask(rng, shape, long_side, pcfg)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return generate(rng, long_side, pcfg)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    m = np.pad(m, 2)
    h, w = m.shape
    rgb = _material(rng, h, w, material)
    # anti-aliased coverage
    cov = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.6)
    cov = np.clip(cov / max(cov.max(), 1e-6), 0, 1)
    translucent = rng.random() < pcfg["translucent_prob"]
    opacity = float(rng.uniform(*pcfg["translucent_opacity"])) if translucent else 1.0
    if translucent:  # low contrast: pull colour towards mid grey
        rgb = (rgb * 0.5 + 128 * 0.5).astype(np.uint8)
    info = dict(shape=shape, material=material, translucent=translucent, opacity=opacity)
    return rgb, (cov * 255).round().astype(np.uint8), opacity, info
