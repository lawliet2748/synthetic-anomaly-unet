"""PatchCore memory bank + validation thresholds (no test image is read here).

  python scripts/patchcore_build.py [--config configs/patchcore.yaml] [--skip-bank]

1. memory bank from train_bg + train_bg_extra (src/patchcore.py: per-image coreset pool ->
   global greedy k-center), saved to runs/patchcore/memory_bank.pt (not in git)
2. anomaly maps of val_bg + val_bg_extra (clean) ->
     pixel threshold  = max over the two sources of their own pixel-score quantile
     image threshold  = max of the anomaly-map maximum over all validation images (reference)
   plus the validation NG count under the primary rule (recorded, never used to adjust).
Outputs: runs/patchcore/{memory_bank.pt, build.json, thresholds.json, val_scores.csv},
         outputs/patchcore/thresholds.json (copy, in git), outputs/viz/patchcore/val/
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.infer import check_test_access, source_of  # noqa: E402
from src.patchcore import build_model, build_pool, kcenter_greedy, predict  # noqa: E402
from src.preprocess import ROOT, load_and_preprocess, load_config  # noqa: E402
from src.scoring import heatmap, image_scores, overlay  # noqa: E402


def read_list(rel):
    return [ROOT / ln for ln in (ROOT / rel).read_text(encoding="utf-8").splitlines() if ln.strip()]


def image_batches(files, common, bs, workers=8):
    """Yield lists of working-scale RGB images, decoded in a thread pool, in file order."""
    load = lambda p: load_and_preprocess(p, common, source=source_of(p, common))  # noqa: E731
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(files), bs):
            yield list(ex.map(load, files[i:i + bs]))


def load_bank(cfg, device="cuda"):
    """PatchCore model with the saved memory bank (used by eval/ as well)."""
    m = cfg["model"]
    model = build_model(m["backbone"], m["layers"], m["num_neighbors"], device)
    model.memory_bank = torch.load(ROOT / cfg["memory_bank"]["out_dir"] / "memory_bank.pt").to(device)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/patchcore.yaml")
    ap.add_argument("--skip-bank", action="store_true", help="reuse runs/patchcore/memory_bank.pt")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    common = load_config()
    mb, th = cfg["memory_bank"], cfg["threshold"]
    out = ROOT / mb["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(mb["seed"])

    # ------------------------------------------------------------------ memory bank
    if not args.skip_bank:
        files = [f for rel in mb["train_lists"] for f in read_list(rel)]
        check_test_access(files, allow_test=False)          # rule 1: refuses any test image
        print(f"memory bank from {len(files)} images", flush=True)
        model = build_model(cfg["model"]["backbone"], cfg["model"]["layers"], cfg["model"]["num_neighbors"])
        t0 = time.time()
        pool, st = build_pool(model, image_batches(files, common, 8), mb["pool_fraction"], seed=mb["seed"],
                              pool_mode=mb["pool_mode"], proj_dim=mb["proj_dim"],
                              store_dtype=getattr(torch, mb["pool_dtype"]))
        t_pool = time.time() - t0
        n_bank = int(round(mb["bank_fraction"] * st["patches_total"]))
        print(f"pool {st['pool']:,} of {st['patches_total']:,} patches ({t_pool:.0f}s); coreset -> {n_bank:,}", flush=True)
        t1 = time.time()
        sel = kcenter_greedy(pool, n_bank, proj_dim=mb["proj_dim"], seed=mb["seed"])
        bank = pool[sel].float().contiguous()
        del pool
        t_core = time.time() - t1
        torch.save(bank, out / "memory_bank.pt")
        build = dict(**st, bank=int(bank.shape[0]), bank_bytes_fp32=int(bank.numel() * 4),
                     file_mb=round((out / "memory_bank.pt").stat().st_size / 2 ** 20, 1),
                     pool_seconds=round(t_pool, 1), coreset_seconds=round(t_core, 1),
                     total_seconds=round(time.time() - t0, 1), train_images=len(files),
                     git_commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                               cwd=ROOT).stdout.strip(),
                     gpu=torch.cuda.get_device_name(0), config=cfg)
        (out / "build.json").write_text(json.dumps(build, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in build.items() if k != "config"}), flush=True)
        del model, bank
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ validation thresholds
    model = load_bank(cfg)
    rows, q = [], {}
    maps_by_src = {}
    for rel in th["val_lists"]:
        files = read_list(rel)
        check_test_access(files, allow_test=False)
        src = Path(rel).stem
        maps = []
        for batch, names in zip(image_batches(files, common, 4), (files[i:i + 4] for i in range(0, len(files), 4))):
            amap, _ = predict(model, batch)
            for a, p, img in zip(amap, names, batch):
                maps.append(a)
                rows.append(dict(source=src, path=str(p.relative_to(ROOT)).replace("\\", "/"),
                                 map_max=float(a.max()), img=img))
        stack = np.stack(maps)
        q[src] = float(np.quantile(stack, th["pixel_quantile"]))
        maps_by_src[src] = stack
        print(f"{src}: {len(files)} images, q{th['pixel_quantile']} = {q[src]:.4f}, "
              f"map max range {stack.max((1, 2)).min():.3f}-{stack.max((1, 2)).max():.3f}", flush=True)
    pix_thr = max(q.values())
    img_thr = max(r["map_max"] for r in rows)
    i = 0
    for src, stack in maps_by_src.items():
        for a in stack:
            s = image_scores(a, pix_thr)          # image_scores thresholds with >=; ties have measure zero
            rows[i].update(max_cc_area=s["max_cc_area"], ng=s["max_cc_area"] >= th["ng_area_px"])
            i += 1
    val_ng = {src: sum(r["ng"] for r in rows if r["source"] == src) for src in maps_by_src}
    res = dict(pixel_threshold=pix_thr, pixel_quantile=th["pixel_quantile"], per_source_quantile=q,
               pixel_threshold_source=max(q, key=q.get), image_threshold=img_thr,
               ng_area_px=th["ng_area_px"], connectivity=th["connectivity"],
               val_images={s: len(v) for s, v in maps_by_src.items()},
               val_ng_primary=val_ng,
               val_max_cc_area=max(r["max_cc_area"] for r in rows),
               decided=time.strftime("%Y-%m-%d %H:%M"), note="decided from validation only, before any test image")
    (out / "thresholds.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (ROOT / "outputs/patchcore").mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "thresholds.json", ROOT / "outputs/patchcore/thresholds.json")
    if (out / "build.json").exists():
        b = json.loads((out / "build.json").read_text(encoding="utf-8"))
        b.pop("config", None)
        (ROOT / "outputs/patchcore/build.json").write_text(json.dumps(b, indent=1), encoding="utf-8")
    with open(out / "val_scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["source", "path", "map_max", "max_cc_area", "ng"])
        w.writeheader()
        w.writerows({k: r[k] for k in w.fieldnames} for r in rows)
    print(json.dumps(res, indent=1))

    # visual check: the 8 validation images with the largest region (rule 3)
    viz = ROOT / "outputs/viz/patchcore/val"
    viz.mkdir(parents=True, exist_ok=True)
    flat = [(r, a) for r, a in zip(rows, (a for s in maps_by_src.values() for a in s))]
    for r, a in sorted(flat, key=lambda t: -t[0]["max_cc_area"])[:8]:
        norm = np.clip(a / (2 * pix_thr), 0, 1)                  # threshold maps to the middle of the colour scale
        panel = np.hstack([r["img"], overlay(r["img"], a > pix_thr), heatmap(norm)])
        cv2.putText(panel, f"{r['source']} max_cc {r['max_cc_area']}px map_max {r['map_max']:.2f}", (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(viz / (Path(r["path"]).stem + ".png")), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
