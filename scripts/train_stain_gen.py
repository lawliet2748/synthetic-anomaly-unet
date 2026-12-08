"""Train the stain generator (configs/stain_gen.yaml). Separate from the defect detector.

  python scripts/train_stain_gen.py [--steps N] [--out runs/stain_gen_smoke]

Pair i of training = StainPairs.crop_pair(rng(seed, 0, i)) on the detector's training backgrounds
(production_fp excluded); each pair used once. Monitoring pairs come from val_bg + val_bg_extra with a
seed offset different from the evaluation's; they never pick a checkpoint (last.pt is the model).
Loss: L1 inside the range + edge_weight * L1 of the image-gradient difference in a band around the
range edge. Writes <out>/{last.pt, metrics.jsonl, summary.json} and previews to outputs/viz/<out name>/.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train import provenance  # noqa: E402
from src.preprocess import ROOT, load_config  # noqa: E402
from src.stain import StainPairs, extract_stain  # noqa: E402
from src.stain_model import StainGen  # noqa: E402

MONITOR_OFFSET = 2000003


class PairData(torch.utils.data.Dataset):
    def __init__(self, pairs, length, seed):
        self.pairs, self.length, self.seed = pairs, length, seed

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        inp, m, tgt, _ = self.pairs.crop_pair(np.random.default_rng([self.seed, 0, i]))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))
        return t(inp), torch.from_numpy(m[None].astype(np.uint8)), t(tgt)


def to_gpu(b, dev):
    inp, m, tgt = (x.to(dev, non_blocking=True) for x in b)
    return inp.float() / 255, m.float(), tgt.float() / 255


def losses(out, tgt, m, lcfg):
    l1 = ((out - tgt).abs() * m).sum() / (m.sum() * 3 + 1e-6)
    k = 2 * lcfg["edge_band_px"] + 1
    band = F.max_pool2d(m, k, 1, k // 2) - (-F.max_pool2d(-m, k, 1, k // 2))
    d = out - tgt
    gx, gy = d[..., :, 1:] - d[..., :, :-1], d[..., 1:, :] - d[..., :-1, :]
    bx, by = band[..., :, 1:] * band[..., :, :-1], band[..., 1:, :] * band[..., :-1, :]
    edge = ((gx.abs() * bx).sum() + (gy.abs() * by).sum()) / ((bx.sum() + by.sum()) * 3 + 1e-6)
    return l1, edge


def lr_at(step, tc, total):
    if step < tc["warmup_steps"]:
        return tc["lr"] * (step + 1) / tc["warmup_steps"]
    p = (step - tc["warmup_steps"]) / max(1, total - tc["warmup_steps"])
    return tc["lr"] * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def preview(model, batch, path, n=8):
    inp, m, tgt = batch
    with torch.no_grad():
        out = model(inp[:n], m[:n])
    rows = []
    for i in range(min(n, len(inp))):
        mm = m[i, 0].cpu().numpy() > 0.5
        ys, xs = np.nonzero(mm)
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        y0, x0 = int(np.clip(cy - 32, 0, mm.shape[0] - 64)), int(np.clip(cx - 32, 0, mm.shape[1] - 64))
        tiles = [(x[i].permute(1, 2, 0).cpu().numpy()[y0:y0 + 64, x0:x0 + 64] * 255).round().astype(np.uint8)
                 for x in (inp, out, tgt)]
        cs, _ = cv2.findContours(mm[y0:y0 + 64, x0:x0 + 64].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        rng_t = np.ascontiguousarray(tiles[0].copy())
        cv2.drawContours(rng_t, cs, -1, (255, 0, 255), 1)
        tiles.insert(1, rng_t)
        rows.append(np.concatenate([cv2.resize(t, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST) for t in tiles], 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate(rows, 0)[..., ::-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stain_gen.yaml")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc = cfg["train"]
    steps = args.steps or tc["steps"]
    if not steps:
        raise SystemExit("train.steps is not set: run a smoke test first (--steps) and set it in the config")
    out = ROOT / (args.out or tc["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    viz = ROOT / "outputs/viz" / out.name
    torch.manual_seed(cfg["seed"])
    dev = "cuda"
    stain = extract_stain(cfg)
    train_pairs = StainPairs(cfg, stain=stain)
    mon_pairs = StainPairs(cfg, bg_lists=cfg["eval"]["backgrounds"], stain=stain)
    bs = tc["batch_size"]
    dl = torch.utils.data.DataLoader(PairData(train_pairs, steps * bs, cfg["seed"]), batch_size=bs, shuffle=False,
                                     num_workers=tc["num_workers"], persistent_workers=True, pin_memory=True,
                                     prefetch_factor=2, drop_last=True)
    mon = [to_gpu(b, dev) for b in torch.utils.data.DataLoader(PairData(mon_pairs, 64, cfg["seed"] + MONITOR_OFFSET),
                                                                batch_size=32, num_workers=0)]
    model = StainGen(cfg["model"]).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    lc = cfg["loss"]
    prov = provenance()
    t0, tw, wait = time.time(), time.time(), 0.0
    log = open(out / "metrics.jsonl", "w", encoding="utf-8")
    model.train()
    for step, b in enumerate(dl):
        wait += time.time() - tw
        inp, m, tgt = to_gpu(b, dev)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc, steps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(inp.contiguous(memory_format=torch.channels_last), m)
        l1, edge = losses(o, tgt, m, lc)
        loss = lc["l1_weight"] * l1 + lc["edge_weight"] * edge
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            rec = dict(step=step, loss=float(loss), l1=float(l1), edge=float(edge), lr=opt.param_groups[0]["lr"],
                       s_per_step=(time.time() - t0) / (step + 1), data_wait_frac=wait / (time.time() - t0))
            if step % 1000 == 0 or step == steps - 1:
                model.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ml = [losses(model(a, c), t, c, lc) for a, c, t in mon]
                    mid = [((a - t).abs() * c).sum() / (c.sum() * 3) for a, c, t in mon]
                rec.update(val_l1=float(np.mean([x[0].item() for x in ml])), val_edge=float(np.mean([x[1].item() for x in ml])),
                           val_l1_identity=float(np.mean([x.item() for x in mid])))
                model.train()
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        tw = time.time()
    wall = time.time() - t0
    model.eval()
    preview(model, mon[0], viz / "monitor_final.png")
    torch.save(dict(model=model.state_dict(), cfg=cfg, step=steps, **prov), out / "last.pt")
    summ = dict(steps=steps, wall_s=round(wall, 1), sec_per_step=round(wall / steps, 4), batch_size=bs,
                data_wait_frac=round(wait / wall, 3), peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
                finished=time.strftime("%Y-%m-%d %H:%M:%S"), stain=stain["diag"],
                config=cfg, **prov)
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"done {steps} steps in {wall / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
