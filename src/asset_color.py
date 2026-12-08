"""Colour rendering of real defect assets (light2 -> light1), shared by viz and synthesis.

Modes (probabilities in configs/assets_real.yaml: variant_probs):
  meanstd   per-channel RGB mean/std matching of background statistics (precomputed file)
  relative  computed on the fly at paste time, in Lab:
              L = soft_clip(L_local_bg * lum_mult + g(p) * (L_obj - mean L_obj), 0, 100)
              (a, b) = light1 bg white point + saturation * ((a, b) - light2 bg white point)
            g(p) = 1 within `edge_px` of the alpha edge, rising smoothly to tex_gain over
            `ramp_px` (edge shading is not amplified: avoids a fixed dark rim as a shortcut and
            double darkening once harmonisation adds shadows).
            soft_clip approaches the limits smoothly within `knee` L units (no dead white /
            dead black blocks). lum_mult ~ log-uniform, tex_gain / saturation ~ uniform.
            light2 is over-exposed, so the true object/background brightness ratio is unknown;
            it is randomised instead of fixed.
"""
import json
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- basics
def load_rgba(path):
    arr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
    return arr[..., :3].copy(), arr[..., 3].copy()


def rgb_to_lab(rgb):
    """uint8 RGB (..., 3) -> float32 Lab (L 0..100, a/b roughly -128..127)."""
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def lab_to_rgb(lab):
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(rgb * 255.0, 0, 255).round().astype(np.uint8)


def load_transfer(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["meanstd"] = {k: np.asarray(v, np.float32) for k, v in d["meanstd"].items()}
    d["lab_bg_mean"] = {k: np.asarray(v, np.float32) for k, v in d["lab_bg_mean"].items()}
    return d


# --------------------------------------------------------------------------- meanstd
def apply_meanstd(rgb, p):
    x = rgb.astype(np.float32)
    x = (x - p["src_mean"]) / p["src_std"] * p["dst_std"] + p["dst_mean"]
    return np.clip(x, 0, 255).round().astype(np.uint8)


# --------------------------------------------------------------------------- relative
class RelativeAsset:
    """Asset stored as Lab lightness deviation from its own (alpha-weighted) mean plus a, b."""

    def __init__(self, rgb, alpha):
        self.alpha = alpha
        # distance (px) to the alpha edge, for the edge-protected texture gain
        self.edge_dist = cv2.distanceTransform((alpha > 0).astype(np.uint8), cv2.DIST_L2, 3)
        w = alpha.astype(np.float32) / 255.0
        lab = rgb_to_lab(rgb)
        self.l_mean = float((lab[..., 0] * w).sum() / max(w.sum(), 1e-6))
        self.l_dev = lab[..., 0] - self.l_mean
        self.ab = lab[..., 1:].copy()

    @classmethod
    def from_file(cls, path):
        return cls(*load_rgba(path))


def sample_relative_params(rng, rcfg):
    lo, hi = rcfg["lum_mult_range"]
    return dict(lum_mult=float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
                tex_gain=float(rng.uniform(*rcfg["texture_gain_range"])),
                saturation=float(rng.uniform(*rcfg["saturation_range"])))


def local_bg_lightness(bg_patch_rgb, alpha):
    """Alpha-weighted mean L of the background under the object's footprint."""
    w = alpha.astype(np.float32) / 255.0
    l_bg = rgb_to_lab(bg_patch_rgb)[..., 0]
    return float((l_bg * w).sum() / max(w.sum(), 1e-6))


def soft_clip(x, lo, hi, knee):
    """Identity in [lo + knee, hi - knee]; beyond, exponential approach to lo / hi (C1)."""
    x = np.asarray(x, np.float32)
    out = x.copy()
    top, bot = hi - knee, lo + knee
    m = x > top
    out[m] = hi - knee * np.exp(-(x[m] - top) / knee)
    m = x < bot
    out[m] = lo + knee * np.exp(-(bot - x[m]) / knee)
    return out


def texture_gain_map(edge_dist, tex_gain, edge_px, ramp_px):
    """1.0 within edge_px of the edge, smoothstep up to tex_gain over the next ramp_px."""
    t = np.clip((edge_dist - edge_px) / max(ramp_px, 1e-6), 0, 1)
    t = t * t * (3 - 2 * t)
    return 1.0 + (tex_gain - 1.0) * t


def render_relative(asset, bg_patch_rgb, lab_bg_mean, lum_mult, tex_gain, saturation, rcfg):
    """RGB (uint8) of the asset for pasting over `bg_patch_rgb` (same h, w as the asset).
    rcfg: the `relative` config block (texture_edge_px, texture_ramp_px, lightness_knee)."""
    l_loc = local_bg_lightness(bg_patch_rgb, asset.alpha)
    g = texture_gain_map(asset.edge_dist, tex_gain, rcfg["texture_edge_px"], rcfg["texture_ramp_px"])
    L = soft_clip(l_loc * lum_mult + g * asset.l_dev, 0.0, 100.0, rcfg["lightness_knee"])
    wp2, wp1 = lab_bg_mean["light2"][1:], lab_bg_mean["light1"][1:]
    ab = wp1 + saturation * (asset.ab - wp2)
    return lab_to_rgb(np.dstack([L, ab]))  # final RGB values clipped to 0..255


def alpha_paste(bg, rgb, alpha, xy):
    out = bg.astype(np.float32).copy()
    x0, y0 = xy
    h, w = alpha.shape
    a = alpha[..., None].astype(np.float32) / 255.0
    out[y0:y0 + h, x0:x0 + w] = out[y0:y0 + h, x0:x0 + w] * (1 - a) + rgb * a
    return out.round().astype(np.uint8)
