"""Image-level NG scores and visualisation shared by validation, inference and evaluation."""
import cv2
import numpy as np


def image_scores(prob, threshold):
    """prob: (H, W) float in [0, 1] at working scale.
    Returns max_prob and the largest connected component area (px) of prob >= threshold."""
    binm = (prob >= threshold).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA] if n > 1 else np.zeros(0, int)
    return dict(max_prob=float(prob.max()), max_cc_area=int(areas.max()) if len(areas) else 0, n_cc=int(len(areas)))


def heatmap(prob):
    return cv2.cvtColor(cv2.applyColorMap((np.clip(prob, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET),
                        cv2.COLOR_BGR2RGB)


def overlay(img, pred=None, gt=None, alpha=0.45):
    """img RGB uint8; pred / gt bool masks. Prediction red fill + outline, ground truth green outline."""
    out = np.ascontiguousarray(img).astype(np.float32)
    if pred is not None and pred.any():
        out[pred] = out[pred] * (1 - alpha) + np.array([255, 0, 0]) * alpha
    out = out.astype(np.uint8)
    for m, col in ((gt, (0, 255, 0)), (pred, (255, 0, 0))):
        if m is not None and m.any():
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cs, -1, col, 1)
    return out
