"""Position-prior check on the synthetic validation set, recomputed from saved checkpoints.

For each experiment and each checkpoint (step005000 ... step030000 + last), average the
probability maps of all negative / fake-paste validation images and show them on a LOG
colour scale (1e-6 .. 1), which reveals low-level structure that a linear map hides.
Output: outputs/viz/train/neg_prior_log.png and neg_prior_stats.csv
(fraction of pixels above 1e-3 / 1e-2, max, and the correlation of the map between
consecutive checkpoints: a persistent fixed shape shows up as high correlation).
Uses only val_bg synthetic data (never the test set).
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_real_assets import write_png  # noqa: E402
from scripts.train import build_val  # noqa: E402
from src.model import load_checkpoint  # noqa: E402
from src.preprocess import ROOT  # noqa: E402
from src.scoring import heatmap  # noqa: E402
from src.synth import load_exp_config  # noqa: E402

LOG_LO = -6.0


def mean_map(model, xs, idx):
    acc = None
    with torch.no_grad():
        for i in range(0, len(idx), 16):
            x = xs[idx[i:i + 16]].cuda().float() / 255
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = torch.sigmoid(model(x).float())[:, 0].double().sum(0).cpu().numpy()
            acc = p if acc is None else acc + p
    return acc / len(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["A", "B", "C"])
    args = ap.parse_args()
    out = ROOT / "outputs/viz/train"
    out.mkdir(parents=True, exist_ok=True)
    rows, stats = [], []
    for e in args.exps:
        run = ROOT / f"runs/exp_{e}"
        ck0 = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        tcfg = ck0["train_cfg"]
        cfg = load_exp_config(f"configs/exp_{e}.yaml")
        xs, ys, kinds = build_val(cfg, tcfg, tcfg["val"]["n_images"])
        idx = [i for i, k in enumerate(kinds) if k != "pos"]
        cells, prev = [], None
        for ck in sorted(run.glob("step*.pt")):
            model, meta = load_checkpoint(ck)
            m = mean_map(model, xs, idx)
            corr = float(np.corrcoef(prev.ravel(), m.ravel())[0, 1]) if prev is not None else float("nan")
            prev = m
            stats.append(dict(experiment=f"exp_{e}", step=meta["step"], max=f"{m.max():.3e}",
                              frac_gt_1e3=f"{(m > 1e-3).mean():.2e}", frac_gt_1e2=f"{(m > 1e-2).mean():.2e}",
                              corr_prev=f"{corr:.3f}"))
            lg = (np.log10(np.maximum(m, 10 ** LOG_LO)) - LOG_LO) / -LOG_LO
            img = cv2.resize(heatmap(lg.astype(np.float32)), (220, 220), interpolation=cv2.INTER_AREA)
            bar = np.zeros((18, 220, 3), np.uint8)
            cv2.putText(bar, f"exp_{e} {meta['step']} max {m.max():.1e}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(np.vstack([bar, img]))
            del model
            torch.cuda.empty_cache()
        rows.append(np.hstack(sum([[c, np.full((c.shape[0], 4, 3), 255, np.uint8)] for c in cells], [])[:-1]))
    w = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)]) for r in rows]
    legend = np.zeros((20, w, 3), np.uint8)
    cv2.putText(legend, "log10 colour scale: blue 1e-6 ... red 1 (mean prob. over negative + fake-paste val images)",
                (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    write_png(out / "neg_prior_log.png", np.vstack([legend] + sum([[r, np.full((4, w, 3), 255, np.uint8)] for r in rows], [])[:-1]))
    with open(out / "neg_prior_stats.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(stats[0]))
        wr.writeheader()
        wr.writerows(stats)
    for s in stats:
        print(s)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
