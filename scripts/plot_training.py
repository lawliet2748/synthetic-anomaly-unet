"""Training curves and position-prior maps for all experiments (synthetic validation only).

  python scripts/plot_training.py [--exps A B C]

outputs/viz/train/
  curves.png              small multiples: train loss (EMA, log), val pixel IoU, val recall,
                          val FP rate, negative mean-heatmap max (log) vs step
  neg_mean_heatmap.png    per experiment, the mean probability map of the negative / fake-paste
                          val images at selected steps (auto-scaled: shape of low values)
  final_metrics.csv       last validation record per experiment
Synthetic validation numbers are NOT comparable across experiments (each uses its own synthesis).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_real_assets import write_png  # noqa: E402
from src.preprocess import ROOT  # noqa: E402

# categorical slots 1-3 of the reference palette (validated: scripts/validate_palette.js, light)
COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "C2_color": "#eda100", "C2_gray": "#e87ba4"}   # slots 1-5
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load(e):
    """Train and val records keyed by step (last occurrence wins: resumed runs re-log steps)."""
    tr, va = {}, {}
    for ln in (ROOT / f"runs/exp_{e}/metrics.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(ln)
        (va if "val/pixel_iou" in d else tr)[d["step"]] = d
    return [tr[k] for k in sorted(tr)], [va[k] for k in sorted(va)]


def ema(x, a=0.02):
    out, m = [], x[0]
    for v in x:
        m = a * v + (1 - a) * m
        out.append(m)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["A", "B", "C", "C2_color", "C2_gray"])
    args = ap.parse_args()
    out = ROOT / "outputs/viz/train"
    out.mkdir(parents=True, exist_ok=True)
    data = {e: load(e) for e in args.exps if (ROOT / f"runs/exp_{e}/metrics.jsonl").exists()}

    panels = [("train loss (Dice + Focal, EMA)", "loss", "train", True),
              ("val pixel IoU (synthetic)", "val/pixel_iou", "val", False),
              ("val recall, image level (synthetic)", "val/recall", "val", False),
              ("val FP rate, image level (synthetic)", "val/fp_rate", "val", False),
              ("negative mean heatmap max (position prior)", "val/neg_mean_heatmap_max", "val", True)]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.3 * len(panels)), sharex=True, facecolor=SURFACE)
    for ax, (title, key, kind, logy) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ends = []
        for e, (tr, va) in data.items():
            recs = tr if kind == "train" else va
            xs = np.array([r["step"] for r in recs])
            ys = np.array([r[key] for r in recs], float)
            if kind == "train":
                ys = ema(ys)
            ax.plot(xs, ys, color=COLORS[e], linewidth=2, label=f"exp_{e}", solid_capstyle="round")
            ends.append((e, xs[-1], ys[-1]))
        if logy:
            ax.set_yscale("log")
        # direct end labels, nudged apart vertically so converging lines stay readable
        fig.canvas.draw()
        pix = [(e, x, y, ax.transData.transform((x, y))[1]) for e, x, y in ends]
        pix.sort(key=lambda t: t[3])
        placed = []
        for e, x, y, py in pix:
            if placed and py - placed[-1] < 11:
                py = placed[-1] + 11
            placed.append(py)
            dy = py - ax.transData.transform((x, y))[1]
            ax.annotate(f"exp_{e} {y:.3g}", (x, y), xytext=(4, dy * 72 / fig.dpi), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    axes[0].legend(loc="upper right", frameon=False, ncol=len(data))
    axes[-1].set_xlabel("step")
    fig.text(0.01, 0.003, "Synthetic validation: each experiment is validated on its own synthesis; "
             "not comparable across experiments.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.015, 0.93, 1))
    fig.savefig(out / "curves.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # position-prior maps at selected steps (the right, auto-scaled half of each saved map)
    steps = [1000, 5000, 15000, 30000]
    rows = []
    for e in data:
        cells = []
        for s in steps:
            f = ROOT / f"runs/exp_{e}/neg_mean_heatmap_{s:06d}.png"
            if not f.exists():
                cells.append(np.full((200, 200, 3), 255, np.uint8))
                continue
            img = cv2.cvtColor(cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            body = img[20:]
            auto = cv2.resize(body[:, body.shape[1] // 2:], (200, 200), interpolation=cv2.INTER_AREA)
            mx = next((r["val/neg_mean_heatmap_max"] for r in data[e][1] if r["step"] == s), float("nan"))
            bar = np.zeros((18, 200, 3), np.uint8)
            cv2.putText(bar, f"exp_{e} step {s} max {mx:.1e}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(np.vstack([bar, auto]))
        h = max(c.shape[0] for c in cells)
        cells = [np.vstack([c, np.full((h - c.shape[0], 200, 3), 255, np.uint8)]) for c in cells]
        rows.append(np.hstack(sum([[c, np.full((h, 4, 3), 255, np.uint8)] for c in cells], [])[:-1]))
    if rows:
        write_png(out / "neg_mean_heatmap.png", np.vstack(sum([[r, np.full((4, r.shape[1], 3), 255, np.uint8)] for r in rows], [])[:-1]))

    with open(out / "final_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        keys = ["val/pixel_iou", "val/recall", "val/fp_rate", "val/fp_rate_null", "val/neg_max_prob_mean",
                "val/neg_mean_heatmap_max"]
        w = csv.writer(fh)
        w.writerow(["experiment", "step"] + keys)
        for e, (_, va) in data.items():
            w.writerow([f"exp_{e}", va[-1]["step"]] + [f"{va[-1][k]:.6g}" for k in keys])
    print(f"-> {out}")


if __name__ == "__main__":
    main()
