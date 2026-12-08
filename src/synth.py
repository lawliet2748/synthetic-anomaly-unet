"""On-the-fly defect synthesis on whole working-scale socket images (no tiles).

Order per image:
  1. random raw train_bg image A; decide pos (p_pos) / null (p_null of negatives) / neg
  2. null only: fake pastes FIRST, on raw A: irregular patch of another raw train_bg image B
     at the same position, globally (phase correlation) + locally (NCC) aligned so the pin grid
     continues, Lab-mean matched to the destination, no shadow; must be INVISIBLE by the
     defect visibility metric (change < invisible_ratio * threshold), else retried; mask zero.
     Principle: visible change = defect, invisible change = not a defect.
  3. synth_geom_aug on the whole image (background level; reflect border)
  4. pos only: 1-3 defects. real: category uniform -> asset -> long side log-uniform up to the
     asset's max_upscale limit; other sources: long side from the common size distribution
     (= marginal of the real sampling), asset among those that need <= max_upscale. Flip + rotation, anywhere incl. partly outside, overlaps allowed.
     harmonize: colour (real relative / meanstd; others relative lightness + saturation, no
     white-point shift), soft shadow, extra edge feather; harmonize=false: plain alpha paste.
     Visibility check (all experiments; thresholds depend on object thickness): redraw
     colour, then asset; drop if never visible.
  5. mask = union of pasted coverage alpha >= 0.5 (coverage, not opacity)
  6. training augmentation (all experiments): photometric (interface), noise, random JPEG
Resampling uses premultiplied alpha so transparent pixels never bleed a dark fringe.
"""
import copy
import csv
import hashlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from src.asset_color import (RelativeAsset, load_rgba, load_transfer, render_relative)
from src.preprocess import ROOT, load_and_preprocess, load_config, to_model_input
from src.procedural import generate as generate_procedural, random_polygon_mask

ALLOWED_OVERRIDES = {"base", "name", "sources", "harmonize", "input"}
NO_WB = {"light1": np.zeros(3, np.float32), "light2": np.zeros(3, np.float32)}


# --------------------------------------------------------------------------- config
def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_base_config(path):
    """A base config may `extends: <other base>`; it is deep-merged on top of that one."""
    cfg = load_config(path)
    parent = cfg.pop("extends", None)
    return deep_merge(load_base_config(parent), cfg) if parent else cfg


def load_exp_config(path):
    """Experiment config = base config + {name, sources, harmonize, input}. Anything else in the
    experiment file is an error, so experiments on the same base share every other parameter."""
    exp = load_config(path)
    extra = set(exp) - ALLOWED_OVERRIDES
    if extra:
        raise ValueError(f"{path}: only {sorted(ALLOWED_OVERRIDES)} may be set per experiment, got {sorted(extra)}")
    cfg = load_base_config(exp["base"])
    cfg.update({k: v for k, v in exp.items() if k != "base"})
    cfg["common_cfg"] = load_config(cfg["common"])
    cfg["assets_real_cfg"] = load_config("configs/assets_real.yaml")
    return cfg


# --------------------------------------------------------------------------- small helpers
def loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def pick(rng, d):
    keys = list(d)
    p = np.array([d[k] for k in keys], float)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def pick_count(rng, spec):
    return int(rng.choice(spec["values"], p=np.array(spec["probs"], float) / sum(spec["probs"])))


def feather_alpha(mask, feather):
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    return np.clip(d / feather, 0, 1).astype(np.float32)


def transform_rgba(rgb, cov, scale, angle, flip_h, flip_v):
    """Resize + flip + rotate (expanded canvas) with premultiplied alpha.
    rgb uint8 (h, w, 3), cov float 0..1 -> rgb float32, cov float32."""
    pm = np.dstack([rgb.astype(np.float32) * cov[..., None], cov]).astype(np.float32)
    h, w = cov.shape
    if scale != 1.0:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        pm = cv2.resize(pm, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
    if flip_h:
        pm = pm[:, ::-1]
    if flip_v:
        pm = pm[::-1]
    if angle % 360:
        h, w = pm.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        c, s = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(np.ceil(h * s + w * c)) + 2, int(np.ceil(h * c + w * s)) + 2
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        pm = cv2.warpAffine(np.ascontiguousarray(pm), M, (nw, nh), flags=cv2.INTER_LANCZOS4,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pm = np.ascontiguousarray(pm)
    cov = np.clip(pm[..., 3], 0, 1)  # Lanczos may ring slightly outside [0, 1]
    rgb = pm[..., :3] / np.maximum(cov[..., None], 1e-6)
    rgb[cov < 1e-4] = 0
    # trim empty border
    ys, xs = np.nonzero(cov > 1e-3)
    if len(ys):
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        rgb, cov = rgb[y0:y1, x0:x1], cov[y0:y1, x0:x1]
    return np.clip(rgb, 0, 255), cov


def bg_geom_aug(img, g, rng):
    h, w = img.shape[:2]
    sx, sy = rng.uniform(*g["scale_x"]), rng.uniform(*g["scale_y"])
    ang = np.deg2rad(rng.uniform(*g["rotate_deg"]))
    tx, ty = rng.uniform(*g["translate_px"]), rng.uniform(*g["translate_px"])
    c, s = np.cos(ang), np.sin(ang)
    A = np.array([[c * sx, -s * sy], [s * sx, c * sy]])
    ctr = np.array([w / 2, h / 2])
    t = ctr - A @ ctr + np.array([tx, ty])
    M = np.hstack([A, t[:, None]]).astype(np.float32)
    border = {"reflect": cv2.BORDER_REFLECT_101, "replicate": cv2.BORDER_REPLICATE}[g["border"]]
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border), M


# --------------------------------------------------------------------------- assets
def _long_side_from_index(row):
    return max(int(row["w"]), int(row["h"]))


@lru_cache(maxsize=512)
def _load_asset(path):
    rgb, a = load_rgba(path)
    return rgb, a


class AssetBank:
    def __init__(self, cfg, sources):
        self.lists = {}
        acfg = cfg["assets_real_cfg"]
        if "real" in sources:
            d = ROOT / acfg["out_dir"]
            with open(d / "index.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.lists["real"] = [dict(orig=str(d / r["file_orig"]), meanstd=str(d / r["file_meanstd"]),
                                       long=_long_side_from_index(r), id=r["id"], category=r["category"])
                                  for r in rows]
            self.transfer = load_transfer(d / "color_transfer.json")
        ext = load_config("configs/assets_external.yaml")
        for src in ("coco", "dtd"):
            if src in sources:
                d = ROOT / ext[src]["out_dir"]
                with open(d / "index.csv", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.lists[src] = [dict(orig=str(d / r["file"]), long=_long_side_from_index(r),
                                        id=r["file"], category=r["category"]) for r in rows]
        self.longs = {k: np.array([a["long"] for a in v]) for k, v in self.lists.items()}
        self.by_cat = {k: {} for k in self.lists}
        for k, v in self.lists.items():
            for i, a in enumerate(v):
                self.by_cat[k].setdefault(a["category"], []).append(i)

    def eligible(self, src, target, max_up):
        return np.nonzero(self.longs[src] * max_up >= target)[0]


# --------------------------------------------------------------------------- backgrounds
def background_cache(list_path, common):
    """Build (once) the working-scale background stack as one uint8 .npy (keyed by list +
    preprocess config). Returns (cache path, file list)."""
    files = [ln for ln in (ROOT / list_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    key = hashlib.md5((yaml.safe_dump(common["preprocess"]) + "\n".join(files)).encode()).hexdigest()[:12]
    cache = ROOT / "data/cache" / f"bg_{Path(list_path).stem}_{key}.npy"
    if not cache.exists():
        arr = np.stack([load_and_preprocess(ROOT / f, common, source="light1_clean") for f in files])
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.stem + "_tmp.npy")
        np.save(tmp, arr)
        tmp.replace(cache)
    return cache, files


def load_backgrounds(list_path, common):
    """Backgrounds as a read-only memory map of the cache (shared page cache across workers)."""
    cache, files = background_cache(list_path, common)
    return np.load(cache, mmap_mode="r"), files


def background_lab_means(cache):
    """Per-image Lab mean of a background cache (cached next to it); used as the per-background
    white point of the relative colour mode."""
    path = cache.with_name(cache.stem + "_labmean.npy")
    if not path.exists():
        arr = np.load(cache, mmap_mode="r")
        means = np.stack([cv2.cvtColor(np.asarray(im, np.float32) / 255, cv2.COLOR_RGB2LAB).reshape(-1, 3).mean(0)
                          for im in arr]).astype(np.float32)
        np.save(path, means)
    return np.load(path)


def background_specs(spec):
    """`backgrounds` may be a split list path (single source) or a list of {list, weight}."""
    if isinstance(spec, str):
        return [dict(list=spec, weight=1.0)]
    return [dict(list=s["list"], weight=float(s["weight"])) for s in spec]


# --------------------------------------------------------------------------- visibility
def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def visibility_scores(ctx_bg, rgb, cov, opacity, off, valid, vcfg):
    """Composite the object on its local background window and score how visible it is.
    ctx_bg: float (Hc, Wc, 3) background window; object placed at `off` (x, y) inside it;
    valid: bool (Hc, Wc) pixels inside the real image frame. Returns (scores, composite)."""
    comp = ctx_bg.copy()
    h, w = cov.shape
    ox, oy = off
    a = (cov * opacity)[..., None]
    comp[oy:oy + h, ox:ox + w] = comp[oy:oy + h, ox:ox + w] * (1 - a) + rgb * a
    obj = np.zeros(valid.shape, np.uint8)
    obj[oy:oy + h, ox:ox + w] = cov >= 0.5
    obj &= valid.astype(np.uint8)
    if obj.sum() < 4:
        return dict(change=0.0, low=0.0, tex=0.0, region=0.0, edge=0.0), comp
    L = cv2.cvtColor(np.clip(comp, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
    ring = (cv2.dilate(obj, _disk(vcfg["ring_outer_px"])) - cv2.dilate(obj, _disk(vcfg["ring_inner_px"]))).astype(bool)
    ring &= valid
    o = obj.astype(bool)
    if ring.sum() < 4:
        return dict(change=0.0, low=0.0, tex=0.0, region=0.0, edge=0.0), comp
    ring_std = L[ring].std() + 1.0
    region = abs(L[o].mean() - L[ring].mean()) / ring_std
    # change = max(low, tex): perceptual change of the image under the object.
    #   low: low-pass (pin texture removed) lightness change / (low-pass ring std + low_floor)
    #   tex: |log| ratio of high-pass (texture) energy after / before, / tex_norm
    # A same-kind texture swapped with a sub-pixel shift changes neither; covering, smoothing
    # or brightening the pins does.
    sig = vcfg["edge_sigma"]
    lab_a = cv2.cvtColor(np.clip(comp, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab_b = cv2.cvtColor(np.clip(ctx_bg, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    L_bg = lab_b[..., 0]
    GA, GB = cv2.GaussianBlur(lab_a, (0, 0), sig), cv2.GaussianBlur(lab_b, (0, 0), sig)
    Ga, Gb = GA[..., 0], GB[..., 0]
    # low-pass colour difference (Delta E in Lab, so chroma-only objects count too)
    low = np.linalg.norm(GA - GB, axis=2)[o].mean() / (Gb[ring].std() + vcfg["low_floor"])
    Ea = np.sqrt(((L - Ga)[o] ** 2).mean()) + 0.5
    Eb = np.sqrt(((L_bg - Gb)[o] ** 2).mean()) + 0.5
    tex = abs(np.log(Ea / Eb)) / vcfg["tex_norm"]
    change = max(low, tex)
    Ls = Ga
    g = np.hypot(cv2.Sobel(Ls, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3))
    band = (cv2.dilate(obj, _disk(1)) - cv2.erode(obj, _disk(1))).astype(bool) & valid
    edge = g[band].mean() / (g[ring].mean() + 1e-3) if band.any() else 0.0
    return dict(change=float(change), low=float(low), tex=float(tex), region=float(region), edge=float(edge)), comp


def equivalent_width(cov):
    """Object thickness: 2 x the largest distance from the mask to its outside."""
    m = (cov >= 0.5).astype(np.uint8)
    if not m.any():
        return 0.0
    return float(2 * cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 3).max())


def thresholds(width, vcfg):
    """(change_min, edge_min) for an object of this equivalent width: 'thin' values at or
    below width_px.thin, 'thick' at or above width_px.thick, smoothstep in log(width)."""
    wt, wk = vcfg["width_px"]["thin"], vcfg["width_px"]["thick"]
    t = float(np.clip((np.log(max(width, 1e-3)) - np.log(wt)) / (np.log(wk) - np.log(wt)), 0, 1))
    t = t * t * (3 - 2 * t)
    c, e = vcfg["change_min"], vcfg["edge_min"]
    return c["thin"] + (c["thick"] - c["thin"]) * t, e["thin"] + (e["thick"] - e["thin"]) * t


def sample_common_size(rng, sz):
    """Long side from the common size distribution (inverse CDF, log-linear between quantiles)."""
    q = sz["common_quantiles"]
    return float(np.exp(np.interp(rng.random(), q["p"], np.log(q["v"]))))


def match_lab_mean(rgb, target_rgb, w):
    """Shift the patch's weighted Lab mean onto the target's (same footprint weights)."""
    la = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lb = cv2.cvtColor(np.clip(target_rgb, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    ww = w[..., None].astype(np.float32)
    shift = ((lb - la) * ww).sum((0, 1)) / max(float(ww.sum()), 1e-6)
    out = cv2.cvtColor(la + shift.astype(np.float32), cv2.COLOR_LAB2RGB) * 255
    return np.clip(out, 0, 255), shift


# --------------------------------------------------------------------------- synthesizer
class Synthesizer:
    def __init__(self, cfg, bg_list=None):
        self.cfg = cfg
        self.sources = cfg["sources"]
        self.harmonize = bool(cfg["harmonize"])
        self.bank = AssetBank(cfg, self.sources)
        # one or several background sources, each a memory-mapped cache, drawn by weight
        self.bg_specs = background_specs(bg_list or cfg["backgrounds"])
        built = [background_cache(s["list"], cfg["common_cfg"]) for s in self.bg_specs]
        self.bg_caches = [c for c, _ in built]
        self.bg_files = [f for _, fs in built for f in fs]
        w = np.array([s["weight"] for s in self.bg_specs], float)
        self.bg_weights = w / w.sum()
        # relative colour mode: white point = light1 global mean (default) or each background's own Lab mean
        self.per_bg_wb = cfg.get("relative_wb", "global") == "per_background"
        self.bg_labmeans = [background_lab_means(c) for c in self.bg_caches] if self.per_bg_wb else None
        self._cur_bg_lab = None
        self._bgs = None
        self.real_cfg = cfg["assets_real_cfg"]
        self.vis_hook = None       # preview: callable(record) for every defect visibility check
        self.null_hook = None      # preview: callable(record) for every fake-paste visibility check

    @property
    def bg_arrays(self):
        if self._bgs is None:
            self._bgs = [np.load(c, mmap_mode="r") for c in self.bg_caches]
        return self._bgs

    @property
    def bgs(self):
        """First (or only) background source; kept for single-source callers."""
        return self.bg_arrays[0]

    def draw_background(self, rng):
        """(source index, image index). A single source draws no extra random number, so
        single-source experiments synthesise exactly as before multi-source support."""
        s = 0 if len(self.bg_caches) == 1 else int(rng.choice(len(self.bg_caches), p=self.bg_weights))
        return s, int(rng.integers(len(self.bg_arrays[s])))

    def __getstate__(self):
        # DataLoader workers (Windows spawn) re-open the memory map instead of receiving the
        # ~270 MB background stack through a pipe (large pipe writes failed intermittently)
        state = self.__dict__.copy()
        state["_bgs"] = None
        return state

    # ---- one defect (geometry only; colour is chosen at paste time)
    def sample_object(self, rng):
        sz = self.cfg["size"]
        lo, hi = sz["long_side_range"]
        for _ in range(sz["max_resample"]):
            src = pick(rng, self.sources)
            if src == "procedural":
                target = sample_common_size(rng, sz)
                rgb, cov8, opacity, info = generate_procedural(rng, target, self.cfg["procedural"])
                cov = cov8.astype(np.float32) / 255
                scale, variant = 1.0, "procedural"
                meta = {k: v for k, v in info.items() if k != "opacity"}
                break
            if src == "real" and sz.get("real_category_uniform", False):
                cats = sorted(self.bank.by_cat["real"])
                cat = cats[int(rng.integers(len(cats)))]
                members = self.bank.by_cat["real"][cat]
                a = self.bank.lists["real"][members[int(rng.integers(len(members)))]]
                a_hi = min(hi, a["long"] * sz["max_upscale"])
                if a_hi < lo:
                    continue
                target = loguniform(rng, lo, a_hi)
            else:
                target = sample_common_size(rng, sz)
                idx = self.bank.eligible(src, target, sz["max_upscale"])
                if len(idx) == 0:
                    continue
                a = self.bank.lists[src][int(rng.choice(idx))]
            variant, path = "orig", a["orig"]
            if src == "real" and self.harmonize:
                variant = pick(rng, self.real_cfg["variant_probs"])
                if variant == "meanstd":
                    path = a["meanstd"]
            rgb, a8 = _load_asset(path)
            cov = a8.astype(np.float32) / 255
            opacity = 1.0
            scale = target / a["long"]
            meta = dict(asset=a["id"], category=a["category"])
            break
        else:
            raise RuntimeError("no eligible asset; check size range / max_upscale")
        g = self.cfg["geometry"]
        rgb, cov = transform_rgba(rgb, cov, scale, rng.uniform(*g["rotate_deg"]),
                                  rng.random() < g["flip_prob"], rng.random() < g["flip_prob"])
        meta.setdefault("category", meta.get("shape"))
        return dict(rgb=rgb, cov=cov, opacity=opacity, source=src, variant=variant,
                    long_side=round(target, 1), scale=round(scale, 3), **meta)

    # ---- placement on the padded canvas
    def place(self, rng, obj_hw, img_hw, pad):
        pl = self.cfg["placement"]
        h, w = obj_hw
        H, W = img_hw
        o = pl["outside_frac"]
        cx = rng.uniform(-o * w, W + o * w)
        cy = rng.uniform(-o * h, H + o * h)
        return int(round(cx - w / 2)) + pad, int(round(cy - h / 2)) + pad

    @staticmethod
    def visible_frac(cov, xy, img_hw, pad):
        x0, y0 = xy[0] - pad, xy[1] - pad
        h, w = cov.shape
        H, W = img_hw
        vx0, vy0, vx1, vy1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if vx1 <= vx0 or vy1 <= vy0:
            return 0.0
        vis = cov[vy0 - y0:vy1 - y0, vx0 - x0:vx1 - x0].sum()
        return float(vis / max(cov.sum(), 1e-6))

    def _place_visible(self, rng, cov, img_hw, pad):
        pl = self.cfg["placement"]
        for _ in range(pl["max_tries"]):
            xy = self.place(rng, cov.shape, img_hw, pad)
            if self.visible_frac(cov, xy, img_hw, pad) >= pl["min_visible_frac"]:
                return xy
        return (img_hw[1] - cov.shape[1]) // 2 + pad, (img_hw[0] - cov.shape[0]) // 2 + pad

    # ---- paste (shared by defects and null patches); rgb is the final colour
    def paste(self, rng, canvas, mask, rgb, cov, opacity, xy, label=True, shadow=True, feather=None):
        """feather=None: sample the extra edge feather (harmonize only); a number: already applied."""
        hp = self.cfg["harmonize_params"]
        x0, y0 = xy
        h, w = cov.shape
        margin = 32  # shadow reach
        if x0 < margin or y0 < margin or x0 + w + margin > canvas.shape[1] or y0 + h + margin > canvas.shape[0]:
            raise ValueError("object leaves the padded canvas; increase placement.pad_px")
        region = canvas[y0:y0 + h, x0:x0 + w]
        info = {}
        if self.harmonize:
            s = hp["shadow"]
            if shadow and rng.random() < s["prob"]:
                off = rng.uniform(*s["offset_px"])
                th = rng.uniform(0, 2 * np.pi)
                dx, dy = off * np.cos(th), off * np.sin(th)
                sig = rng.uniform(*s["blur_sigma"])
                strength = rng.uniform(*s["strength"])
                m = int(np.ceil(off + 3 * sig)) + 1
                sh = np.zeros((h + 2 * m, w + 2 * m), np.float32)
                sh[m:m + h, m:m + w] = cov * opacity
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                sh = cv2.warpAffine(sh, M, sh.shape[::-1], flags=cv2.INTER_LINEAR)
                sh = cv2.GaussianBlur(sh, (0, 0), sig)
                sy0, sx0 = y0 - m, x0 - m
                canvas[sy0:sy0 + h + 2 * m, sx0:sx0 + w + 2 * m] *= (1 - strength * sh)[..., None]
                info["shadow"] = dict(offset=round(off, 1), sigma=round(sig, 1), strength=round(strength, 2))
            if feather is None:
                cov = cv2.GaussianBlur(cov, (0, 0), rng.uniform(*hp["edge_feather_sigma"]))
        a = (cov * opacity)[..., None]
        canvas[y0:y0 + h, x0:x0 + w] = region * (1 - a) + rgb * a
        if label:
            mask[y0:y0 + h, x0:x0 + w] |= (cov >= 0.5)
        return info

    def colour(self, rng, obj, region):
        """Final object colour for pasting over `region` (harmonize only)."""
        if obj["source"] == "real":
            if obj["variant"] == "meanstd":
                obj["color"] = dict(variant="meanstd")
                return obj["rgb"]
            rc = self.real_cfg["relative"]
            lum = loguniform(rng, *rc["lum_mult_range"])
            tex = rng.uniform(*rc["texture_gain_range"])
            sat = rng.uniform(*rc["saturation_range"])
            lab_mean, rcfg = self.bank.transfer["lab_bg_mean"], rc
            if self.per_bg_wb:   # white point of the background this image is built on
                lab_mean = dict(light2=lab_mean["light2"], light1=self._cur_bg_lab)
        else:
            nr = self.cfg["harmonize_params"]["nonreal_relative"]
            lum = loguniform(rng, *nr["lum_mult_range"])
            tex, sat = 1.0, rng.uniform(*nr["saturation_range"])
            lab_mean = NO_WB
            rcfg = dict(self.real_cfg["relative"], texture_edge_px=0, texture_ramp_px=1)
        obj["color"] = dict(lum_mult=round(lum, 2), tex_gain=round(tex, 2), saturation=round(sat, 2))
        if "_rel" not in obj:
            obj["_rel"] = RelativeAsset(np.clip(obj["rgb"], 0, 255).round().astype(np.uint8),
                                        (obj["cov"] * 255).round().astype(np.uint8))
        return render_relative(obj["_rel"], np.clip(region, 0, 255).astype(np.uint8), lab_mean,
                               lum, tex, sat, rcfg).astype(np.float32)

    def recolourable(self, obj):
        return self.harmonize and not (obj["source"] == "real" and obj["variant"] == "meanstd")

    # ---- one defect that passes the visibility check: (obj, rgb, xy, vis) or None
    def visible_object(self, rng, canvas, img_hw, pad):
        v = self.cfg["visibility"]
        H, W = img_hw
        ctx = v["ring_outer_px"] + 4
        for a_try in range(v["max_asset_tries"]):
            obj = self.sample_object(rng)
            xy = self._place_visible(rng, obj["cov"], img_hw, pad)
            h, w = obj["cov"].shape
            x0, y0 = xy
            region = canvas[y0:y0 + h, x0:x0 + w]
            win = canvas[y0 - ctx:y0 + h + ctx, x0 - ctx:x0 + w + ctx]
            yy, xx = np.mgrid[y0 - ctx:y0 + h + ctx, x0 - ctx:x0 + w + ctx]
            valid = (yy >= pad) & (yy < pad + H) & (xx >= pad) & (xx < pad + W)
            tries = v["max_colour_tries"] if self.recolourable(obj) else 1
            width = equivalent_width(obj["cov"])
            cmin, emin = thresholds(width, v)
            for c_try in range(tries):
                rgb = self.colour(rng, obj, region) if self.harmonize else obj["rgb"]
                if not v["enabled"]:
                    return obj, rgb, xy, dict(asset_try=a_try, colour_try=c_try)
                sc, comp = visibility_scores(win, rgb, obj["cov"], obj["opacity"], (ctx, ctx), valid, v)
                ok = sc["change"] >= cmin or sc["edge"] >= emin
                if self.vis_hook is not None:
                    big = 64  # wider context for human review only
                    bwin = canvas[y0 - big:y0 + h + big, x0 - big:x0 + w + big].copy()
                    a_ = (obj["cov"] * obj["opacity"])[..., None]
                    bwin[big:big + h, big:big + w] = bwin[big:big + h, big:big + w] * (1 - a_) + rgb * a_
                    byy, bxx = np.mgrid[y0 - big:y0 + h + big, x0 - big:x0 + w + big]
                    bvalid = (byy >= pad) & (byy < pad + H) & (bxx >= pad) & (bxx < pad + W)
                    self.vis_hook(dict(scores=sc, passed=ok, comp=bwin, valid=bvalid, ctx=big,
                                       obj_hw=(h, w), source=obj["source"], category=obj.get("category"),
                                       long_side=obj["long_side"], color=dict(obj.get("color") or {}),
                                       width=width, cmin=cmin, emin=emin, asset_try=a_try, colour_try=c_try))
                if ok:
                    return obj, rgb, xy, dict(asset_try=a_try, colour_try=c_try, width=round(width, 1),
                                              change_min=round(cmin, 3), edge_min=round(emin, 3), **sc)
        return None

    # ---- fake pastes on the RAW background (before geometric augmentation)
    def paste_nulls(self, rng, base, ia, n, meta, src=0):
        """Paste up to n INVISIBLE fake patches from other raw backgrounds onto raw image `ia`.
        Returns the new raw image, or None if no patch could be made invisible."""
        if len(self.bg_arrays[src]) < 2:        # one-image source: no other image to cut a patch from
            return None
        nc, v, sz = self.cfg["null_paste"], self.cfg["visibility"], self.cfg["size"]
        H, W = base.shape[:2]
        r, bm = nc["align_radius_px"], max(nc["border_margin_px"], nc["align_radius_px"])
        pad = self.cfg["placement"]["pad_px"]
        ctx = v["ring_outer_px"] + 4
        canvas = cv2.copyMakeBorder(base, pad, pad, pad, pad, cv2.BORDER_REFLECT_101).astype(np.float32)
        dummy = np.zeros(canvas.shape[:2], bool)
        ga = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hann = cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F)
        oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
        pen = nc["dist_penalty"] * np.hypot(ox, oy)
        placed = rejected = low_ncc = 0
        for _ in range(nc["max_sources"]):
            if placed == n:
                break
            arr = self.bg_arrays[src]           # fake-paste source: same background source as A
            ib = int(rng.integers(len(arr) - 1))
            ib += ib >= ia
            other = arr[ib]
            gb = cv2.cvtColor(other, cv2.COLOR_RGB2GRAY).astype(np.float32)
            # global translation of B relative to A (content at A(x, y) is at B(x + gx, y + gy))
            (sx, sy), _ = cv2.phaseCorrelate(ga, gb, hann)
            gx, gy = int(round(sx)), int(round(sy))
            for _ in range(nc["max_tries"]):
                if placed == n:
                    break
                L = int(round(np.clip(sample_common_size(rng, sz), *nc["long_side_range"])))
                S = max(8, int(L / rng.uniform(1.0, 2.5)))
                h, w = (S, L) if rng.random() < 0.5 else (L, S)
                h, w = min(h, H - 2 * bm), min(w, W - 2 * bm)
                m = random_polygon_mask(h, w, nc["polygon"], rng)
                cov = feather_alpha(m, nc["feather_px"])
                lo_x, hi_x = bm + max(0, -gx), W - w - bm - max(0, gx)
                lo_y, hi_y = bm + max(0, -gy), H - h - bm - max(0, gy)
                if hi_x < lo_x or hi_y < lo_y:
                    continue
                x = int(rng.integers(lo_x, hi_x + 1))
                y = int(rng.integers(lo_y, hi_y + 1))
                # local alignment around the global shift; the 4 px pin grid gives near-equal
                # periodic peaks, prefer the one nearest the global shift
                tpl = ga[y:y + h, x:x + w]
                search = gb[y + gy - r:y + gy + h + r, x + gx - r:x + gx + w + r]
                res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
                iy, ix = np.unravel_index(np.argmax(res - pen), res.shape)
                score = float(res[iy, ix])
                if score < nc["ncc_min"]:
                    low_ncc += 1
                    continue
                dx, dy = gx + int(ix) - r, gy + int(iy) - r
                rgb = other[y + dy:y + dy + h, x + dx:x + dx + w].astype(np.float32)
                X, Y = x + pad, y + pad
                shift = None
                if nc["colour_match"]:
                    rgb, shift = match_lab_mean(rgb, canvas[Y:Y + h, X:X + w], cov)
                blur = None
                if rng.random() < nc["blur_prob"]:
                    blur = float(rng.uniform(*nc["blur_sigma"]))
                    rgb = cv2.GaussianBlur(rgb, (0, 0), blur)
                fe = None
                cov_f = cov
                if self.harmonize:
                    fe = float(rng.uniform(*self.cfg["harmonize_params"]["edge_feather_sigma"]))
                    cov_f = cv2.GaussianBlur(cov, (0, 0), fe)
                # reverse visibility check: the fake paste must be INVISIBLE
                win = canvas[Y - ctx:Y + h + ctx, X - ctx:X + w + ctx]
                yy, xx = np.mgrid[Y - ctx:Y + h + ctx, X - ctx:X + w + ctx]
                valid = (yy >= pad) & (yy < pad + H) & (xx >= pad) & (xx < pad + W)
                sc, comp = visibility_scores(win, rgb, cov_f, 1.0, (ctx, ctx), valid, v)
                width = equivalent_width(cov_f)
                limit = nc["invisible_ratio"] * thresholds(width, v)[0]
                ok = sc["change"] < limit
                if self.null_hook is not None:
                    big = 64
                    bwin = canvas[Y - big:Y + h + big, X - big:X + w + big].copy()
                    a_ = cov_f[..., None]
                    bwin[big:big + h, big:big + w] = bwin[big:big + h, big:big + w] * (1 - a_) + rgb * a_
                    byy, bxx = np.mgrid[Y - big:Y + h + big, X - big:X + w + big]
                    bvalid = (byy >= pad) & (byy < pad + H) & (bxx >= pad) & (bxx < pad + W)
                    self.null_hook(dict(scores=sc, passed=ok, comp=bwin, valid=bvalid, ctx=big, obj_hw=(h, w),
                                        long_side=L, width=width, limit=limit, blur=blur))
                if not ok:
                    rejected += 1
                    continue
                self.paste(rng, canvas, dummy, rgb, cov_f, 1.0, (X, Y), label=False,
                           shadow=nc["shadow"], feather=fe if fe is not None else 0.0)
                meta["nulls"].append(dict(xy=(x, y), size_hw=(h, w), long_side=L, blur=blur, source=ib,
                                          global_shift=(gx, gy), align=(int(dx), int(dy)),
                                          local=(int(dx - gx), int(dy - gy)), ncc=round(score, 3),
                                          lab_shift=None if shift is None else [round(float(t), 2) for t in shift],
                                          change=round(sc["change"], 3), limit=round(limit, 3), width=round(width, 1)))
                placed += 1
        meta["null_rejected"] = rejected
        meta["null_low_ncc"] = low_ncc
        if placed == 0:
            return None
        return np.clip(canvas[pad:pad + H, pad:pad + W], 0, 255).round().astype(np.uint8)

    # ---- one image
    def sample(self, rng):
        cfg = self.cfg
        src, ia = self.draw_background(rng)
        base = self.bg_arrays[src][ia]
        if self.per_bg_wb:
            self._cur_bg_lab = self.bg_labmeans[src][ia]
        meta = dict(objects=[], nulls=[], dropped=0, bg_source=src, bg_index=ia)
        if rng.random() < cfg["p_pos"]:
            meta["kind"] = "pos"
        elif rng.random() < cfg["p_null"]:
            meta["kind"] = "null"
            out = self.paste_nulls(rng, base, ia, pick_count(rng, cfg["n_null"]), meta, src)
            if out is None:                     # no invisible fake paste found -> plain negative
                meta["kind"] = "neg"
                meta["null_failed"] = True
            else:
                base = out
        else:
            meta["kind"] = "neg"
        bg, M = bg_geom_aug(base, cfg["common_cfg"]["synth_geom_aug"], rng)
        meta["geom_M"] = M
        H, W = bg.shape[:2]
        pad = cfg["placement"]["pad_px"]
        canvas = cv2.copyMakeBorder(bg, pad, pad, pad, pad, cv2.BORDER_REFLECT_101).astype(np.float32)
        mask = np.zeros(canvas.shape[:2], bool)
        if meta["kind"] == "pos":
            n_obj = pick_count(rng, cfg["n_objects"])
            while not meta["objects"]:          # a positive image keeps at least one defect
                for _ in range(n_obj):
                    got = self.visible_object(rng, canvas, (H, W), pad)
                    if got is None:
                        meta["dropped"] += 1
                        continue
                    obj, rgb, xy, vis = got
                    info = self.paste(rng, canvas, mask, rgb, obj["cov"], obj["opacity"], xy)
                    keep = {k: v for k, v in obj.items() if k not in ("rgb", "cov", "_rel")}
                    meta["objects"].append(keep | dict(xy=(xy[0] - pad, xy[1] - pad),
                                                       size_hw=obj["cov"].shape, vis=vis, **info))
        img = np.clip(canvas[pad:pad + H, pad:pad + W], 0, 255).round().astype(np.uint8)
        return img, mask[pad:pad + H, pad:pad + W], meta


# --------------------------------------------------------------------------- training aug
def train_aug(img, acfg, rng):
    """Photometric (interface), gaussian noise, random JPEG. Image only; mask unchanged."""
    p = acfg["photometric"]
    if rng.random() < p["prob"]:
        # contrast / brightness / clip / gamma / channel gain are per-value maps: one 256-entry
        # float LUT per channel (same maths as applying them pixel by pixel, ~10x faster)
        m = float(img.mean())
        c, b, g = rng.uniform(*p["contrast"]), rng.uniform(*p["brightness"]) * 255, rng.uniform(*p["gamma"])
        gain = rng.uniform(*p["channel_gain"], size=3)
        v = np.clip((np.arange(256, dtype=np.float32) - m) * c + m + b, 0, 255)
        v = 255 * (v / 255) ** g
        x = np.empty(img.shape, np.float32)
        for ch in range(3):
            x[..., ch] = (v * gain[ch]).astype(np.float32)[img[..., ch]]
        grey = x.mean(2, keepdims=True)
        x = grey + (x - grey) * np.float32(rng.uniform(*p["saturation"]))
        if rng.random() < p["blur_prob"]:
            s = rng.uniform(*p["blur_sigma"])
            if s > 0:
                x = cv2.GaussianBlur(x, (0, 0), s)
    else:
        x = img.astype(np.float32)
    n = acfg["noise"]
    if rng.random() < n["prob"]:
        x += rng.standard_normal(x.shape, dtype=np.float32) * np.float32(rng.uniform(*n["sigma"]))
    x = np.clip(x, 0, 255).round().astype(np.uint8)
    j = acfg["jpeg"]
    if rng.random() < j["prob"]:
        q = int(rng.integers(j["quality"][0], j["quality"][1] + 1))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        x = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return x


# --------------------------------------------------------------------------- dataset
class SynthDataset(torch.utils.data.Dataset):
    """Infinite-style synthetic dataset. Item i is sample (offset + i), drawn with rng
    (seed, e, offset + i); with fixed=True the epoch e is ignored (fixed validation set).
    offset lets a resumed run continue with exactly the samples it would have seen.
    Returns uint8 tensors (image (3, H, W), mask (1, H, W)); the trainer converts on the GPU,
    which keeps DataLoader shared memory 4x smaller than float32."""

    def __init__(self, cfg, length, bg_list=None, seed=None, fixed=False, augment=True, return_meta=False,
                 offset=0):
        self.cfg = cfg
        self.length = length
        self.offset = offset
        self.seed = cfg["seed"] if seed is None else seed
        self.fixed = fixed
        self.augment = augment
        self.return_meta = return_meta
        self.epoch = 0
        self.synth = Synthesizer(cfg, bg_list)

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, 0 if self.fixed else self.epoch, self.offset + i])
        img, mask, meta = self.synth.sample(rng)
        if self.augment:
            img = train_aug(img, self.cfg["aug"], rng)
        img = to_model_input(img, self.cfg.get("input"))   # e.g. grayscale, same function as inference
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).contiguous()
        y = torch.from_numpy(mask.astype(np.uint8))[None]
        return (x, y, meta) if self.return_meta else (x, y)
