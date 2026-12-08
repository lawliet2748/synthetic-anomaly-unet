"""Train the UNet on on-the-fly synthetic data of one experiment.

  python scripts/train.py --config configs/exp_B.yaml                  # full run -> runs/exp_B/
  python scripts/train.py --config configs/exp_B.yaml --steps 300 --tag smoke --val-images 64 \
      --val-every 100 --viz-dir outputs/viz/train_smoke                  # smoke test -> runs/exp_B_smoke/

Training data: SynthDataset over train_bg (sample i = rng(seed, 0, i), each sample used once).
Validation: a fixed synthetic set built once from val_bg with the experiment's own synthesis
(no training augmentation). Its numbers are NOT comparable across experiments; cross-experiment
comparison uses only the real test set (eval/).
Logs: TensorBoard in runs/<name>/tb, metrics.jsonl, gpu_util.csv (nvidia-smi, 0.5 s), checkpoints
best.pt / last.pt, config snapshot.
"""
import argparse
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_real_assets import write_png  # noqa: E402
from scripts.data_manifest import manifest_digest  # noqa: E402
from src.model import SegNet  # noqa: E402
from src.preprocess import ROOT, load_config  # noqa: E402
from src.scoring import heatmap, image_scores, overlay  # noqa: E402
from src.synth import SynthDataset, load_exp_config  # noqa: E402


def provenance():
    """Code / data / machine identity recorded in summary.json."""
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""
    commit = git("rev-parse", "HEAD") or None
    dirty = bool(git("status", "--porcelain", "--untracked-files=no")) if commit else None
    return dict(git_commit=commit, git_dirty=dirty, data_manifest_digest=manifest_digest(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                torch=torch.__version__)


def lr_at(step, oc, total):
    if step < oc["warmup_steps"]:
        return oc["lr"] * (step + 1) / oc["warmup_steps"]
    t = (step - oc["warmup_steps"]) / max(1, total - oc["warmup_steps"])
    return oc["lr"] * (oc["min_lr_frac"] + (1 - oc["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def build_val(cfg, tcfg, n):
    """Fixed synthetic validation set (uint8 in memory) from val_bg."""
    v = tcfg["val"]
    # experiment may define its own validation backgrounds (e.g. val_bg + val_bg_extra)
    ds = SynthDataset(cfg, length=n, bg_list=cfg.get("val_backgrounds", v["bg_list"]),
                      seed=tcfg["seed"] + v["seed_offset"],
                      fixed=True, augment=False, return_meta=True)
    xs, ys, kinds = [], [], []
    for i in range(n):
        x, y, m = ds[i]
        xs.append(x)                     # uint8 (3, H, W)
        ys.append(y.bool())
        kinds.append(m["kind"])
    return torch.stack(xs), torch.stack(ys), kinds


@torch.no_grad()
def evaluate(model, val, tcfg, device, dtype, viz_dir=None, step=0, run=None):
    xs, ys, kinds = val
    v = tcfg["val"]
    model.eval()
    inter = union = 0
    rows = []
    neg_sum, n_neg = None, 0   # mean probability map over all non-defect images (position prior)
    for i in range(0, len(xs), 16):
        x = xs[i:i + 16].to(device).float() / 255
        with torch.autocast("cuda", dtype=dtype):
            p = torch.sigmoid(model(x).float())
        p = p[:, 0].cpu().numpy()
        for j in range(len(p)):
            gt = ys[i + j, 0].numpy()
            pr = p[j] >= v["threshold"]
            inter += int((pr & gt).sum())
            union += int((pr | gt).sum())
            rows.append(dict(kind=kinds[i + j], **image_scores(p[j], v["threshold"]), prob=p[j] if viz_dir else None))
            if kinds[i + j] != "pos":
                neg_sum = p[j].astype(np.float64) if neg_sum is None else neg_sum + p[j]
                n_neg += 1
    model.train()
    score = np.array([r[v["image_score"]] for r in rows], float)
    pos = np.array([r["kind"] == "pos" for r in rows])
    null = np.array([r["kind"] == "null" for r in rows])
    thr = v["image_threshold"]
    out = {"val/pixel_iou": inter / max(union, 1),
           "val/recall": float((score[pos] >= thr).mean()) if pos.any() else float("nan"),
           "val/fp_rate": float((score[~pos] >= thr).mean()) if (~pos).any() else float("nan"),
           "val/fp_rate_null": float((score[null] >= thr).mean()) if null.any() else float("nan"),
           "val/neg_max_prob_mean": float(score[~pos].mean()) if (~pos).any() else float("nan")}
    if n_neg:
        mean_map = (neg_sum / n_neg).astype(np.float32)
        out["val/neg_mean_heatmap_max"] = float(mean_map.max())
        out["val/neg_mean_heatmap_mean"] = float(mean_map.mean())
        if run is not None:
            save_neg_mean(run / f"neg_mean_heatmap_{step:06d}.png", mean_map, n_neg, step)
    if viz_dir is not None:
        viz_dir.mkdir(parents=True, exist_ok=True)
        idx = list(np.nonzero(pos)[0][: v["n_viz"] // 2]) + list(np.nonzero(null)[0][: v["n_viz"] // 4]) + \
            list(np.nonzero(~pos & ~null)[0][: v["n_viz"] // 4])
        cells = []
        for k in idx:
            img = xs[k].permute(1, 2, 0).numpy()
            prob = rows[k]["prob"]
            ov = overlay(img, prob >= v["threshold"], ys[k, 0].numpy())
            row = np.hstack([cv2.resize(a, (320, 320), interpolation=cv2.INTER_AREA) for a in (img, ov, heatmap(prob))])
            bar = np.zeros((20, row.shape[1], 3), np.uint8)
            cv2.putText(bar, f"#{k} {kinds[k]}  max_prob {rows[k]['max_prob']:.2f}  max_cc {rows[k]['max_cc_area']}px",
                        (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(np.vstack([bar, row]))
        write_png(viz_dir / f"val_step{step:06d}.png", np.vstack(cells))
    return out


def save_neg_mean(path, mean_map, n, step):
    """Left: fixed scale 0..1 (JET). Right: auto scale 0..max, to show the shape of low values."""
    mx = float(mean_map.max())
    fixed = heatmap(mean_map)
    auto = heatmap(mean_map / max(mx, 1e-6))
    row = np.hstack([cv2.resize(a, (320, 320), interpolation=cv2.INTER_AREA) for a in (fixed, auto)])
    bar = np.zeros((20, row.shape[1], 3), np.uint8)
    cv2.putText(bar, f"step {step}: mean prob of {n} negative/null val images  max {mx:.3f}  mean {mean_map.mean():.4f}"
                     f"  (left 0..1, right 0..max)", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    write_png(path, np.vstack([bar, row]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="experiment config (configs/exp_*.yaml)")
    ap.add_argument("--train-config", default="configs/train.yaml")
    ap.add_argument("--steps", type=int, default=None, help="override total steps (smoke test)")
    ap.add_argument("--tag", default="", help="run name suffix, e.g. smoke")
    ap.add_argument("--val-images", type=int, default=None)
    ap.add_argument("--val-every", type=int, default=None)
    ap.add_argument("--viz-dir", default=None)
    ap.add_argument("--crash-at", type=int, default=None, help=argparse.SUPPRESS)  # resume test only
    ap.add_argument("--resume", action="store_true",
                    help="continue from runs/<name>/last.pt (model + optimizer + step); the data stream "
                         "continues with exactly the samples the uninterrupted run would have used")
    args = ap.parse_args()

    cfg = load_exp_config(args.config)
    tcfg = copy.deepcopy(load_config(args.train_config))
    if args.steps:
        tcfg["train"]["steps"] = args.steps
    if args.val_images:
        tcfg["val"]["n_images"] = args.val_images
    if args.val_every:
        tcfg["train"]["val_every"] = args.val_every
    tr, oc = tcfg["train"], tcfg["optim"]
    name = cfg["name"] + (f"_{args.tag}" if args.tag else "")
    run = ROOT / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    viz_dir = Path(args.viz_dir) if args.viz_dir else run / "viz"
    snap = {k: v for k, v in cfg.items() if k not in ("common_cfg", "assets_real_cfg")}
    (run / "config.yaml").write_text(yaml.safe_dump(dict(experiment=snap, train=tcfg), allow_unicode=True,
                                                    sort_keys=False), encoding="utf-8")

    torch.manual_seed(tcfg["seed"])
    np.random.seed(tcfg["seed"])
    torch.backends.cudnn.benchmark = True
    device = "cuda"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[tr["amp_dtype"]]

    started = time.strftime("%Y-%m-%d %H:%M:%S")
    prov = provenance()
    if prov["git_dirty"]:
        print("WARNING: uncommitted changes; recorded as git_dirty in summary.json", flush=True)
    t0 = time.time()
    val = build_val(cfg, tcfg, tcfg["val"]["n_images"])
    print(f"val set: {len(val[0])} images from {cfg.get('val_backgrounds', tcfg['val']['bg_list'])} "
          f"({time.time() - t0:.1f}s), "
          f"kinds {dict(zip(*np.unique(val[2], return_counts=True)))}")

    total = tr["steps"]
    model = SegNet(tcfg["model"]).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=oc["lr"], weight_decay=oc["weight_decay"])
    best, step = -1.0, 0
    if args.resume:
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        if "opt" not in ck:
            raise SystemExit("last.pt has no optimizer state; cannot resume exactly")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best", -1.0)
        print(f"resumed from last.pt at step {step} (best {best:.4f})", flush=True)
    start_step = step
    ds = SynthDataset(cfg, length=(total - step) * tr["batch_size"], augment=True, offset=step * tr["batch_size"])
    dl = DataLoader(ds, batch_size=tr["batch_size"], shuffle=False, num_workers=tr["num_workers"],
                    pin_memory=True, drop_last=True, persistent_workers=tr["num_workers"] > 0,
                    prefetch_factor=tr["prefetch_factor"] if tr["num_workers"] > 0 else None)

    dice = smp.losses.DiceLoss("binary", from_logits=True)
    focal = smp.losses.FocalLoss("binary", gamma=tcfg["loss"]["focal_gamma"])
    lw = tcfg["loss"]
    writer = SummaryWriter(str(run / "tb"))
    metrics_f = open(run / "metrics.jsonl", "a", encoding="utf-8")

    gpu_log = open(run / "gpu_util.csv", "a" if args.resume else "w", encoding="utf-8")
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits", "-lms", "500"], stdout=gpu_log, stderr=subprocess.DEVNULL)

    wait_t = comp_t = 0.0
    win_wait = win_comp = 0.0
    torch.cuda.reset_peak_memory_stats()
    model.train()
    it = iter(dl)
    t_start = time.time()
    t_loop = time.time()
    try:
        while step < total:
            t_a = time.time()
            x, y = next(it)
            t_b = time.time()
            # uint8 from the workers -> float on the GPU (same values as dividing in the worker)
            x = x.to(device, non_blocking=True).float().div_(255).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True).float()
            lr = lr_at(step, oc, total)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=dtype):
                logits = model(x)
            logits = logits.float()
            l_d, l_f = dice(logits, y), focal(logits, y)
            loss = lw["dice_weight"] * l_d + lw["focal_weight"] * l_f
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), oc["grad_clip"])
            opt.step()
            step += 1
            if args.crash_at and step == args.crash_at:
                raise RuntimeError(f"simulated crash at step {step}")
            if step % tr["log_every"] == 0 or step == total:
                torch.cuda.synchronize()
            t_c = time.time()
            win_wait += t_b - t_a
            win_comp += t_c - t_b
            if step % tr["log_every"] == 0 or step == total:
                el = time.time() - t_loop
                rec = dict(step=step, loss=loss.item(), dice=l_d.item(), focal=l_f.item(), lr=lr,
                           sec_per_step=el / tr["log_every"], data_wait_frac=win_wait / max(win_wait + win_comp, 1e-9),
                           mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
                for k, v in rec.items():
                    if k != "step":
                        writer.add_scalar(f"train/{k}", v, step)
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()
                print(f"step {step:6d}  loss {rec['loss']:.4f} (dice {rec['dice']:.3f} focal {rec['focal']:.4f})  "
                      f"lr {lr:.2e}  {rec['sec_per_step']:.3f}s/step  data-wait {rec['data_wait_frac']:.0%}  "
                      f"mem {rec['mem_gb']:.2f}GB", flush=True)
                wait_t += win_wait
                comp_t += win_comp
                win_wait = win_comp = 0.0
                t_loop = time.time()
            if step % tr["val_every"] == 0 or step == total:
                m = evaluate(model, val, tcfg, device, dtype, viz_dir, step, run)
                for k, v in m.items():
                    writer.add_scalar(k, v, step)
                metrics_f.write(json.dumps(dict(step=step, **m)) + "\n")
                metrics_f.flush()
                print("  " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
                is_best = m[tcfg["val"]["best_metric"]] > best
                if is_best:
                    best = m[tcfg["val"]["best_metric"]]
                state = dict(model=model.state_dict(), step=step, metrics=m, train_cfg=tcfg, experiment=snap, best=best)
                if is_best:
                    torch.save(state, run / "best.pt")
                state["opt"] = opt.state_dict()          # last.pt can be resumed exactly
                tmp = run / "last.pt.tmp"
                torch.save(state, tmp)
                tmp.replace(run / "last.pt")
                t_loop = time.time()
            if step % tr["ckpt_every"] == 0:
                torch.save(dict(model=model.state_dict(), step=step, train_cfg=tcfg, experiment=snap),
                           run / f"step{step:06d}.pt")
    finally:
        smi.terminate()
        gpu_log.close()
        metrics_f.close()
        writer.close()
    wall = time.time() - t_start
    util = []
    for ln in (run / "gpu_util.csv").read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) == 3 and parts[1].isdigit():
            util.append(int(parts[1]))
    util = np.array(util)
    steady = util[len(util) // 5:] if len(util) > 10 else util   # skip start-up / val-set building tail
    summary = dict(steps=step, resumed_from=start_step, wall_s=round(wall, 1),
                   sec_per_step=round(wall / max(step - start_step, 1), 4),
                   data_wait_frac=round(wait_t / max(wait_t + comp_t, 1e-9), 3),
                   gpu_util_mean=round(float(steady.mean()), 1) if len(steady) else None,
                   gpu_util_p10=round(float(np.percentile(steady, 10)), 1) if len(steady) else None,
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), best=best,
                   started=started, finished=time.strftime("%Y-%m-%d %H:%M:%S"), **prov,
                   config=dict(experiment=snap, train=tcfg))
    (run / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("summary:", summary)


if __name__ == "__main__":
    main()
