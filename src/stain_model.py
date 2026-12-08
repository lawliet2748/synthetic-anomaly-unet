"""Stain generator network (configs/stain_gen.yaml): UNet on RGB + range mask -> RGB inside the range.

Separate from the defect detector. Output = input + tanh residual inside the range; outside the range
the input is returned unchanged, so it can never alter pixels the user did not mark.
"""
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch import nn


class StainGen(nn.Module):
    def __init__(self, mcfg, pretrained=True):
        super().__init__()
        self.net = smp.create_model(mcfg["arch"], encoder_name=mcfg["encoder"],
                                    encoder_weights=mcfg["encoder_weights"] if pretrained else None,
                                    in_channels=mcfg["in_channels"], classes=3)
        p = smp.encoders.get_preprocessing_params(mcfg["encoder"], pretrained=mcfg["encoder_weights"] or "imagenet")
        self.register_buffer("mean", torch.tensor(p["mean"], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(p["std"], dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, rgb, mask):
        """rgb (B,3,H,W) in [0,1], mask (B,1,H,W) in {0,1} -> RGB in [0,1]; unchanged where mask == 0."""
        x = torch.cat([(rgb - self.mean) / self.std, mask * 2 - 1], 1)
        res = torch.tanh(self.net(x).float())
        return torch.where(mask > 0.5, (rgb + res).clamp(0, 1), rgb)


def crop_box(mask, size):
    """Top-left (x0, y0) of the size x size crop centred on the range bbox, clamped to the image."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    return int(np.clip(cx - size // 2, 0, W - size)), int(np.clip(cy - size // 2, 0, H - size))


@torch.no_grad()
def generate_full(model, img, mask, size):
    """Working-scale RGB uint8 image + bool range mask -> (generated image, range actually used).
    The range is cut to the crop centred on it; pixels outside the used range are copied exactly."""
    x0, y0 = crop_box(mask, size)
    sl = (slice(y0, y0 + size), slice(x0, x0 + size))
    used = np.zeros_like(mask)
    used[sl] = mask[sl]
    dev = next(model.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(img[sl].transpose(2, 0, 1)))[None].to(dev).float() / 255
    m = torch.from_numpy(used[sl][None, None].astype(np.float32)).to(dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        o = model(x, m)
    o = (o[0].float().permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    out = img.copy()
    out[sl] = np.where(used[sl][..., None], o, img[sl])
    return out, used


def load_stain_gen(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = StainGen(ck["cfg"]["model"], pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck
