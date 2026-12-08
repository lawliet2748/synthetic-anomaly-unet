"""PatchCore on anomalib's PatchcoreModel, with a memory-bounded memory-bank build.

anomalib keeps every training patch embedding in memory before coreset selection. For this
project (1,788 images x 80 x 80 patches x 1,536 dims, ~70 GB in fp32) that does not fit, so the
bank is built here in two steps; everything else (feature extractor, 3x3 average pooling,
layer2+layer3 embedding, nearest-neighbour search, the paper's re-weighted image score,
anomaly map with Gaussian sigma 4) is anomalib's own code, unchanged.

  1. pool:    for every training image keep `pool_fraction` of its patch embeddings, chosen by
              a greedy k-center coreset inside that image (pool_fraction = 1.0 keeps all of
              them, i.e. plain PatchCore). Random selection was tested on MVTec grid and loses
              ~1.5 image-AUROC points because it drops the rare patches a coreset must keep.
  2. coreset: greedy k-center selection on a fixed Gaussian random projection of the pool
              (`proj_dim` dims, as in the PatchCore paper), until `bank_size` embeddings;
              the bank stores the selected FULL embeddings.
Input: images already at working scale, RGB uint8; ImageNet normalisation is applied here.
"""
import math
import time

import numpy as np
import torch

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model(backbone="wide_resnet50_2", layers=("layer2", "layer3"), num_neighbors=9, device="cuda"):
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    m = PatchcoreModel(layers=list(layers), backbone=backbone, pre_trained=True, num_neighbors=num_neighbors)
    return m.to(device).eval()


def to_input(imgs, device="cuda"):
    """list / array of HxWx3 uint8 RGB -> normalised float tensor (N, 3, H, W)."""
    x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).permute(0, 3, 1, 2).float().div_(255)
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).to(device)


@torch.no_grad()
def embed(model, x):
    """(N, 3, H, W) -> patch embeddings (N * h * w, C) and the feature-map size (h, w)."""
    feats = model.feature_extractor(x)
    feats = {k: model.feature_pooler(v) for k, v in feats.items()}
    e = model.generate_embedding(feats)
    h, w = e.shape[-2:]
    return model.reshape_embedding(e), (h, w)


@torch.no_grad()
def build_pool(model, image_iter, pool_fraction, seed=0, device="cuda", log_every=200, pool_mode="local_coreset",
               proj_dim=128, store_dtype=torch.float32):
    """image_iter yields lists of HxWx3 uint8 RGB images (batches). Returns the pool as a CPU
    float32 tensor (K, C) and statistics. pool_mode: how each image's share is chosen when
    pool_fraction < 1 -- "local_coreset" (greedy k-center within the image; keeps rare patches)
    or "random"."""
    g = torch.Generator().manual_seed(seed)
    parts, n_total, n_img, t0 = [], 0, 0, time.time()
    for batch in image_iter:
        e, (h, w) = embed(model, to_input(batch, device))
        per = h * w
        for i in range(len(batch)):
            rows = e[i * per:(i + 1) * per]
            n_total += per
            if pool_fraction < 1.0:
                k = max(1, int(round(per * pool_fraction)))
                if pool_mode == "random":
                    idx = torch.randperm(per, generator=g)[:k].to(device)
                else:                       # "local_coreset": greedy k-center inside the image
                    idx = kcenter_greedy(rows, k, proj_dim=proj_dim, seed=int(torch.randint(2 ** 31, (1,), generator=g)),
                                         device=device, log_every=0).to(device)
                rows = rows[idx]
            parts.append(rows.to(store_dtype).cpu())
        n_img += len(batch)
        if log_every and n_img % log_every < len(batch):
            print(f"  pool: {n_img} images, {sum(p.shape[0] for p in parts):,} embeddings ({time.time() - t0:.0f}s)",
                  flush=True)
    pool = torch.cat(parts)
    return pool, dict(images=n_img, patches_total=n_total, feature_map=[h, w], pool=pool.shape[0], dim=pool.shape[1],
                      seconds=round(time.time() - t0, 1))


@torch.no_grad()
def kcenter_greedy(pool, bank_size, proj_dim=128, seed=0, device="cuda", chunk=262144, log_every=20000):
    """Greedy k-center (coreset) selection on a Gaussian random projection of `pool`.
    Returns the selected indices (LongTensor, CPU)."""
    g = torch.Generator().manual_seed(seed)
    n, d = pool.shape
    proj = torch.randn(d, proj_dim, generator=g) / math.sqrt(proj_dim)
    proj = proj.to(device)
    z = torch.empty(n, proj_dim, device=device)
    for i in range(0, n, chunk):
        z[i:i + chunk] = pool[i:i + chunk].to(device).float() @ proj
    min_d = torch.full((n,), float("inf"), device=device)
    sel = torch.empty(bank_size, dtype=torch.long, device=device)
    cur = int(torch.randint(n, (1,), generator=g))
    t0 = time.time()
    for k in range(bank_size):
        sel[k] = cur
        d2 = ((z - z[cur]) ** 2).sum(1)
        torch.minimum(min_d, d2, out=min_d)
        min_d[cur] = 0
        cur = int(torch.argmax(min_d))
        if log_every and (k + 1) % log_every == 0:
            print(f"  coreset: {k + 1:,}/{bank_size:,} ({time.time() - t0:.0f}s)", flush=True)
    return sel.cpu()


@torch.no_grad()
def predict(model, imgs, device="cuda"):
    """Anomaly maps (N, H, W) at input size and image scores (N,), numpy float32.
    model.memory_bank must be set and the model in eval mode."""
    out = model(to_input(imgs, device))
    return out.anomaly_map[:, 0].float().cpu().numpy(), out.pred_score.float().cpu().numpy()
