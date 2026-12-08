"""Preview the synthetic training data of one experiment.

  python scripts/preview_synth.py --config configs/exp_B.yaml

outputs/viz/synth_<name>/
  grid_32.png    32 whole images: image | mask overlay (red); header colour = kind
                 (POS red / NEG grey / NULL cyan, fake-paste outlines drawn in cyan)
  crops_16.png   16 defect crops at native working scale (no resizing), centred on the object
  nulls_8.png    8 fake-paste crops at native scale (should look like clean socket)
  stats.txt      kinds, sources, real categories + per-category sizes, visibility retries,
                 fake-paste alignment, over --n-stats samples
outputs/viz/synth_visibility/
  <name>_lowest_passed_16.png        the 16 least visible defects that still passed
  <name>_rejected_16.png             the 16 rejected defect candidates closest to the threshold
  <name>_null_most_visible_16.png    the 16 most visible fake pastes that were still accepted
  <name>_null_rejected_16.png        the 16 rejected fake pastes closest to the limit
  (native scale; left = as pasted, right = same with the object box; w = equivalent width)
outputs/viz/synth_size_compare.txt   size quantiles of all experiments previewed so far
Images in grid/crops are shown after training augmentation (what the model sees); the
visibility crops are before shadow and augmentation (what the check scores).
"""
import argparse
import heapq
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_real_assets import write_png  # noqa: E402
from src.preprocess import ROOT  # noqa: E402
from src.synth import Synthesizer, load_exp_config, train_aug  # noqa: E402

KIND_COL = {"pos": (220, 40, 40), "neg": (120, 120, 120), "null": (0, 170, 200)}
SIZE_BINS = [22, 35, 55, 85, 135, 215]


def header(img, text, col, h=22):
    bar = np.full((h, img.shape[1], 3), col, np.uint8)
    cv2.putText(bar, text, (4, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def null_quad(n, M):
    """Fake-paste box corners mapped through the background geometric augmentation."""
    x, y = n["xy"]
    h, w = n["size_hw"]
    pts = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    return (pts @ M[:, :2].T + M[:, 2]).astype(np.int32)


def overlay(img, mask, meta):
    out = img.astype(np.float32)
    out[mask] = out[mask] * 0.45 + np.array([255, 0, 0]) * 0.55
    out = out.astype(np.uint8)
    for n in meta["nulls"]:
        cv2.polylines(out, [null_quad(n, meta["geom_M"])], True, (0, 220, 255), 2)
    return out


def crop_at(img, cx, cy, size):
    pad = size
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    x0, y0 = int(cx) - size // 2 + pad, int(cy) - size // 2 + pad
    return big[y0:y0 + size, x0:x0 + size].copy()


def tile(cells, cols, gap=6):
    cells = list(cells)
    while len(cells) % cols:
        cells.append(np.full_like(cells[0], 255))
    rows = []
    for r in range(0, len(cells), cols):
        row = []
        for c in cells[r:r + cols]:
            row += [c, np.full((c.shape[0], gap, 3), 255, np.uint8)]
        rows += [np.hstack(row[:-1]), np.full((gap, sum(x.shape[1] for x in row[:-1]), 3), 255, np.uint8)]
    return np.vstack(rows[:-1])


class VisCollector:
    """Defects: keeps the 16 lowest-scoring passes and the 16 highest-scoring rejects.
    Score = max(change / change_min(w), edge / edge_min(w)); pass <=> score >= 1."""

    kind = "defect"

    def __init__(self, crop):
        self.crop, self.k = crop, 16
        self.passed, self.rejected = [], []
        self.n_checks = self.n_fail = 0
        self.uid = 0

    def score(self, rec):
        sc = rec["scores"]
        return max(sc["change"] / rec["cmin"], sc["edge"] / rec["emin"])

    def keys(self, s, passed):
        # passed: keep the lowest scores; rejected: keep the highest (closest to the threshold)
        return (self.passed, -s) if passed else (self.rejected, s)

    def __call__(self, rec):
        self.n_checks += 1
        self.n_fail += not rec["passed"]
        s = self.score(rec)
        self.uid += 1
        heap, key = self.keys(s, rec["passed"])
        if len(heap) < self.k or key > heap[0][0]:
            item = (key, self.uid, self.render(rec, s))
            if len(heap) < self.k:
                heapq.heappush(heap, item)
            else:
                heapq.heapreplace(heap, item)

    def text(self, rec, s):
        sc, col = rec["scores"], rec["color"] or {}
        return (f"{rec['source']} {str(rec['category'])[:9]} {rec['long_side']:.0f}px w{rec['width']:.0f} "
                f"C{sc['change']:.2f}/{rec['cmin']:.2f} E{sc['edge']:.2f}/{rec['emin']:.2f}"
                + (f" x{col['lum_mult']}" if "lum_mult" in col else ""))

    def render(self, rec, s):
        comp = np.clip(rec["comp"], 0, 255).astype(np.uint8)
        comp[~rec["valid"]] = 255
        ctx = rec["ctx"]
        h, w = rec["obj_hw"]
        raw = crop_at(comp, ctx + w / 2, ctx + h / 2, self.crop)
        box = raw.copy()
        x0, y0 = int(self.crop / 2 - w / 2), int(self.crop / 2 - h / 2)
        cv2.rectangle(box, (x0 - 1, y0 - 1), (x0 + w, y0 + h), (255, 0, 255), 1)
        pair = np.hstack([raw, np.full((self.crop, 3, 3), 255, np.uint8), box])
        return header(pair, self.text(rec, s)[:62], (40, 120, 40) if rec["passed"] else (170, 40, 40), h=18)

    def images(self):
        passed = [it[2] for it in sorted(self.passed, key=lambda t: -t[0])]      # lowest score first
        rejected = [it[2] for it in sorted(self.rejected, key=lambda t: -t[0])]  # closest to threshold first
        return passed, rejected


class NullCollector(VisCollector):
    """Fake pastes: score = change / limit; accepted <=> score < 1. Keeps the 16 most visible
    accepted ones and the 16 rejected ones closest to the limit."""

    kind = "null"

    def score(self, rec):
        return rec["scores"]["change"] / rec["limit"]

    def keys(self, s, passed):
        return (self.passed, s) if passed else (self.rejected, -s)

    def text(self, rec, s):
        return (f"null {rec['long_side']}px w{rec['width']:.0f} C{rec['scores']['change']:.2f}/{rec['limit']:.2f}"
                f" blur {rec['blur'] or 0:.1f}")

    def images(self):
        passed = [it[2] for it in sorted(self.passed, key=lambda t: -t[0])]      # most visible first
        rejected = [it[2] for it in sorted(self.rejected, key=lambda t: -t[0])]  # closest to limit first
        return passed, rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-stats", type=int, default=1000)
    ap.add_argument("--crop", type=int, default=224, help="native-scale crop size")
    args = ap.parse_args()
    cfg = load_exp_config(args.config)
    name = cfg["name"]
    viz = ROOT / cfg["common_cfg"]["paths"]["viz"]
    out_dir = viz / f"synth_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = viz / "synth_visibility"
    vis_dir.mkdir(parents=True, exist_ok=True)
    synth = Synthesizer(cfg)

    def draw(i):
        rng = np.random.default_rng([cfg["seed"], 99, i])
        img, mask, meta = synth.sample(rng)
        return train_aug(img, cfg["aug"], rng), mask, meta

    # ---- 32 whole images (16 pos / 8 null / 8 neg) + native-scale crops
    want = {"pos": 16, "null": 8, "neg": 8}
    got, cells, crops, null_crops, i = Counter(), [], [], [], 0
    while sum(got.values()) < 32 or len(crops) < 16 or len(null_crops) < 8:
        img, mask, meta = draw(i)
        i += 1
        k = meta["kind"]
        if got[k] < want[k]:
            got[k] += 1
            desc = k.upper()
            if k == "pos":
                desc += " " + ", ".join(f"{o['source']}{'/' + o['variant'] if o['source'] == 'real' else ''} "
                                        f"{o['long_side']:.0f}px" for o in meta["objects"])
            elif k == "null":
                desc += " " + ", ".join(f"{n['long_side']}px" + (f" blur{n['blur']:.1f}" if n["blur"] else "")
                                        for n in meta["nulls"])
            pair = np.hstack([cv2.resize(img, (320, 320), interpolation=cv2.INTER_AREA),
                              np.full((320, 4, 3), 255, np.uint8),
                              cv2.resize(overlay(img, mask, meta), (320, 320), interpolation=cv2.INTER_AREA)])
            cells.append(header(pair, f"#{i - 1} {desc}"[:90], KIND_COL[k]))
        for o in meta["objects"]:
            if len(crops) < 16:
                h, w = o["size_hw"]
                c = crop_at(img, o["xy"][0] + w / 2, o["xy"][1] + h / 2, args.crop)
                txt = (f"{o['source']}{'/' + o['variant'] if o['source'] == 'real' else ''} "
                       f"{o.get('category')} {o['long_side']:.0f}px")
                crops.append(header(c, txt[:40], KIND_COL["pos"], h=18))
        for n in meta["nulls"]:
            if len(null_crops) < 8:
                q = null_quad(n, meta["geom_M"])
                cx, cy = q[:, 0].mean(), q[:, 1].mean()
                c = crop_at(img, cx, cy, args.crop)
                raw = c.copy()
                cv2.polylines(c, [q - np.int32([cx - args.crop // 2, cy - args.crop // 2])], True, (0, 220, 255), 1)
                pair = np.hstack([raw, np.full((args.crop, 3, 3), 255, np.uint8), c])
                null_crops.append(header(pair, f"null {n['long_side']}px blur {n['blur'] or 0:.1f} shift {n['align']} "
                                               f"ncc {n['ncc']:.2f} C{n['change']:.2f}/{n['limit']:.2f}",
                                         KIND_COL["null"], h=18))
    write_png(out_dir / "grid_32.png", tile(cells, 4))
    write_png(out_dir / "crops_16.png", tile(crops, 4))
    write_png(out_dir / "nulls_8.png", tile(null_crops, 2))

    # ---- statistics over n-stats samples (no augmentation needed) + visibility collection
    col, ncol = VisCollector(160), NullCollector(160)
    synth.vis_hook, synth.null_hook = col, ncol
    null_rej = null_failed = 0
    kinds, srcs, variants, cats, per_img = Counter(), Counter(), Counter(), Counter(), Counter()
    sizes, cat_sizes, a_tries, c_tries, dropped, nulls = [], defaultdict(list), Counter(), Counter(), 0, []
    for j in range(args.n_stats):
        _, _, meta = synth.sample(np.random.default_rng([cfg["seed"], 7, j]))
        kinds[meta["kind"]] += 1
        dropped += meta["dropped"]
        nulls += meta["nulls"]
        null_rej += meta.get("null_rejected", 0)
        null_failed += meta.get("null_failed", False)
        if meta["kind"] == "pos":
            per_img[len(meta["objects"])] += 1
        for o in meta["objects"]:
            srcs[o["source"]] += 1
            variants[f"{o['source']}/{o['variant']}"] += 1
            cats[f"{o['source']}:{o.get('category')}"] += 1
            sizes.append((o["source"], o["long_side"]))
            if o["source"] == "real":
                cat_sizes[o["category"]].append(o["long_side"])
            a_tries[o["vis"]["asset_try"]] += 1
            c_tries[o["vis"]["colour_try"]] += 1
    synth.vis_hook = synth.null_hook = None
    n_obj = sum(srcs.values())
    lines = [f"experiment {name}: harmonize={cfg['harmonize']} sources(config)={cfg['sources']}",
             f"samples: {args.n_stats}; kinds: " + ", ".join(f"{k} {v} ({v / args.n_stats:.0%})" for k, v in sorted(kinds.items())),
             "objects per positive image: " + ", ".join(f"{k}: {v}" for k, v in sorted(per_img.items())),
             f"objects: {n_obj}; source ratio: " + ", ".join(f"{k} {v / n_obj:.1%}" for k, v in srcs.most_common()),
             "variants: " + ", ".join(f"{k} {v}" for k, v in variants.most_common())]
    arr = np.array([s for _, s in sizes])
    qs = [5, 10, 25, 50, 75, 90, 95]
    qv = np.percentile(arr, qs)
    lines.append("long side quantiles (px): " + "  ".join(f"p{q} {v:.1f}" for q, v in zip(qs, qv)))
    lines.append("long side histogram " + " ".join(f"[{a},{b})" for a, b in zip(SIZE_BINS[:-1], SIZE_BINS[1:])))
    lines.append(f"  {'all':<14} n={len(arr):<5} " + " ".join(f"{n:>8}" for n in np.histogram(arr, bins=SIZE_BINS)[0]))
    for src in sorted({s for s, _ in sizes}):
        v = np.array([x for s, x in sizes if s == src])
        lines.append(f"  {src:<14} n={len(v):<5} " + " ".join(f"{n:>8}" for n in np.histogram(v, bins=SIZE_BINS)[0]))
    if cat_sizes:
        n_real = sum(len(v) for v in cat_sizes.values())
        lines.append("real categories (share, size min / median / max, histogram as above):")
        for c in sorted(cat_sizes):
            v = np.array(cat_sizes[c])
            lines.append(f"  {c:<14} {len(v) / n_real:6.1%}  {v.min():5.1f} / {np.median(v):5.1f} / {v.max():5.1f}  "
                         + " ".join(f"{n:>5}" for n in np.histogram(v, bins=SIZE_BINS)[0]))
    lines.append("top categories: " + ", ".join(f"{k} {v}" for k, v in cats.most_common(15)))
    v = cfg["visibility"]
    lines.append(f"visibility (width {v['width_px']}, change_min {v['change_min']}, edge_min {v['edge_min']}): "
                 f"{col.n_checks} checks, "
                 f"{col.n_fail} rejected ({col.n_fail / max(col.n_checks, 1):.1%}); pasted objects needing a colour "
                 f"redraw {sum(c for k, c in c_tries.items() if k > 0) / n_obj:.1%}, an asset redraw "
                 f"{sum(c for k, c in a_tries.items() if k > 0) / n_obj:.1%}; objects dropped {dropped} "
                 f"({dropped / (n_obj + dropped):.1%} of attempted)")
    if nulls:
        gs = np.array([n["global_shift"] for n in nulls])
        al = np.array([n["local"] for n in nulls])
        ncc = np.array([n["ncc"] for n in nulls])
        lines.append(f"fake pastes: {len(nulls)}; global shift |gx|,|gy| median {np.median(np.abs(gs), 0).tolist()} "
                     f"max {np.abs(gs).max(0).tolist()}; local refinement |dx|,|dy| median {np.median(np.abs(al), 0).tolist()}, "
                     f"at search limit {(np.abs(al) == cfg['null_paste']['align_radius_px']).any(1).mean():.1%}; "
                     f"NCC median {np.median(ncc):.3f} p10 {np.percentile(ncc, 10):.3f}; "
                     f"blurred {np.mean([n['blur'] is not None for n in nulls]):.0%}")
        ch = np.array([n["change"] / n["limit"] for n in nulls])
        n_try = len(nulls) + null_rej
        lines.append(f"fake-paste invisibility (change < {cfg['null_paste']['invisible_ratio']} x defect threshold): "
                     f"{null_rej} of {n_try} candidates rejected ({null_rej / max(n_try, 1):.1%}); "
                     f"accepted change/limit median {np.median(ch):.2f} p90 {np.percentile(ch, 90):.2f}; "
                     f"null samples turned into plain negatives: {null_failed}")
    text = "\n".join(lines)
    (out_dir / "stats.txt").write_text(text + "\n", encoding="utf-8")
    print(text)

    for c, a, b in ((col, "lowest_passed_16", "rejected_16"), (ncol, "null_most_visible_16", "null_rejected_16")):
        passed, rejected = c.images()
        for imgs, tag in ((passed, a), (rejected, b)):
            path = vis_dir / f"{name}_{tag}.png"
            if imgs:
                write_png(path, tile(imgs, 4))
            elif path.exists():
                path.unlink()

    # size quantiles of every experiment previewed so far
    size_json = viz / "synth_sizes.json"
    allq = json.loads(size_json.read_text(encoding="utf-8")) if size_json.exists() else {}
    allq[name] = dict(zip([f"p{q}" for q in qs], [round(float(x), 2) for x in qv]))
    size_json.write_text(json.dumps(allq, indent=1), encoding="utf-8")
    names = sorted(allq)
    ref = {k: np.mean([allq[n][k] for n in names]) for k in allq[name]}
    rows = [f"{'quantile':<9}" + "".join(f"{n:>10}" for n in names) + "   max rel. diff"]
    for k in allq[name]:
        vals = [allq[n][k] for n in names]
        rows.append(f"{k:<9}" + "".join(f"{x:>10.1f}" for x in vals) + f"   {(max(vals) - min(vals)) / ref[k]:>6.1%}")
    (viz / "synth_size_compare.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))
    print(f"viz -> {out_dir}, {vis_dir}")


if __name__ == "__main__":
    main()
