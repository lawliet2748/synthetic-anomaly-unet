"""Single preprocessing path shared by training, synthesis, inference and evaluation."""
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

_INTERP = {
    "area": cv2.INTER_AREA,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "nearest": cv2.INTER_NEAREST,
}


def load_config(path="configs/common.yaml"):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_rgb(path):
    """Read an image as RGB uint8; np.fromfile handles non-ASCII / spaced Windows paths."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot decode {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def working_size(src_hw, pp):
    """(width, height) of the working-scale image for a source of shape (h, w)."""
    h, w = src_hw
    if pp["mode"] == "size":
        return int(pp["size"][0]), int(pp["size"][1])
    if pp["mode"] == "scale":
        s = float(pp["scale"])
        return max(1, round(w * s)), max(1, round(h * s))
    raise ValueError(f"unknown preprocess mode {pp['mode']!r}")


def to_working(img, cfg, source=None, interp=None):
    """Resize an RGB (or mask) array to working scale.

    `source` selects per-source overrides from cfg['sources'] (e.g. light2 is already at
    working scale). `interp` overrides the configured interpolation (use 'nearest' for masks).
    """
    override = (cfg.get("sources") or {}).get(source or "", {})
    if override.get("preprocess") == "none":
        return img
    pp = cfg["preprocess"]
    w, h = working_size(img.shape[:2], pp)
    if (w, h) == (img.shape[1], img.shape[0]):
        return img
    return cv2.resize(img, (w, h), interpolation=_INTERP[interp or pp["interp"]])


def load_and_preprocess(path, cfg, source=None):
    return to_working(read_rgb(path), cfg, source=source)


def to_model_input(img, input_cfg=None):
    """Last step before the model, shared by training, validation, inference and evaluation.
    input_cfg (experiment config `input`): {gray: true} -> luminance replicated to 3 channels
    (keeps the ImageNet-pretrained 3-channel encoder). None / gray false -> unchanged RGB."""
    if input_cfg and input_cfg.get("gray"):
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return np.repeat(g[..., None], 3, axis=2)
    return img
