"""Implementation check (NOT part of the comparison): PatchCore on MVTec AD `grid`.

  python scripts/patchcore_mvtec_check.py

MVTec AD is CC BY-NC-SA 4.0: used only for this internal correctness check, never for training
or delivery. Standard PatchCore / anomalib settings: resize 256 -> centre crop 224, ImageNet
normalisation, wide_resnet50_2 layer2 + layer3, coreset 10 %, 9 neighbours, sigma 4.
Two builds are compared:
  native   anomalib PatchcoreModel training path (all embeddings, anomalib KCenterGreedy)
  project  src/patchcore.py (pool + greedy k-center on a random projection): pool 100 % /
           bank 10 % (= native settings), the project setting (per-image coreset pool 10 %,
           bank 1 % of all patches), and random pool 10 % / bank 1 % (rejected alternative)
Output: outputs/patchcore/mvtec_grid_check.json
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.patchcore import build_model, build_pool, kcenter_greedy, predict, to_input  # noqa: E402
from src.preprocess import ROOT  # noqa: E402

GRID = ROOT / "data/external/mvtec_ad/grid"


def load(path, mask=False):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE if mask else cv2.IMREAD_COLOR)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR)
    img = img[16:240, 16:240]
    return img > 127 if mask else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def batches(items, n=16):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def evaluate(model, test_imgs, test_lab, test_masks):
    maps, scores = [], []
    for b in batches(test_imgs, 8):
        m, s = predict(model, b)
        maps.append(m)
        scores.append(s)
    maps, scores = np.concatenate(maps), np.concatenate(scores)
    return dict(image_auroc=float(roc_auc_score(test_lab, scores)),
                pixel_auroc=float(roc_auc_score(np.stack(test_masks).ravel(), maps.ravel())))


def main():
    torch.manual_seed(0)
    train = [load(p) for p in sorted((GRID / "train/good").glob("*.png"))]
    test_imgs, test_lab, test_masks = [], [], []
    for d in sorted((GRID / "test").iterdir()):
        for p in sorted(d.glob("*.png")):
            test_imgs.append(load(p))
            test_lab.append(int(d.name != "good"))
            mp = GRID / "ground_truth" / d.name / f"{p.stem}_mask.png"
            test_masks.append(load(mp, mask=True) if d.name != "good" else np.zeros((224, 224), bool))
    print(f"grid: train {len(train)}, test {len(test_imgs)} ({sum(test_lab)} defective)")
    res = {}

    # native anomalib path
    t = time.time()
    model = build_model()
    model.train()
    with torch.no_grad():
        for b in batches(train):
            model(to_input(b))
    model.subsample_embedding(0.1)
    model.eval()
    res["native_anomalib_10pct"] = dict(bank=int(model.memory_bank.shape[0]), build_s=round(time.time() - t, 1),
                                        **evaluate(model, test_imgs, test_lab, test_masks))
    print("native", res["native_anomalib_10pct"], flush=True)

    # project pipeline: pool 100 %, bank 10 % (same settings as native)
    for name, pool_frac, bank_frac, mode in (("project_pool100_bank10pct", 1.0, 0.10, "local_coreset"),
                                             ("project_localcoreset10_bank1pct", 0.10, 0.01, "local_coreset"),
                                             ("rejected_random10_bank1pct", 0.10, 0.01, "random")):
        t = time.time()
        model = build_model()
        pool, st = build_pool(model, batches(train), pool_frac, log_every=0, pool_mode=mode)
        sel = kcenter_greedy(pool, int(round(bank_frac * st["patches_total"])), log_every=0)
        model.memory_bank = pool[sel].cuda()
        res[name] = dict(bank=int(len(sel)), pool=st["pool"], build_s=round(time.time() - t, 1),
                         **evaluate(model, test_imgs, test_lab, test_masks))
        print(name, res[name], flush=True)
    res["reference"] = dict(paper_patchcore_10pct=dict(image_auroc=0.979, pixel_auroc=0.987,
                                                      source="Roth et al. CVPR 2022, Tables S1/S2"),
                            anomalib_benchmark=dict(image_auroc=0.959, pixel_auroc=0.968,
                                                    source="anomalib PatchCore README, wide_resnet50_2"))
    out = ROOT / "outputs/patchcore"
    out.mkdir(parents=True, exist_ok=True)
    (out / "mvtec_grid_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
