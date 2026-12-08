"""Segmentation model with its input normalisation built in (input: RGB float in [0, 1])."""
import segmentation_models_pytorch as smp
import torch
from torch import nn


class SegNet(nn.Module):
    def __init__(self, mcfg, pretrained=True):
        super().__init__()
        weights = mcfg["encoder_weights"] if pretrained else None
        self.net = smp.create_model(mcfg["arch"], encoder_name=mcfg["encoder"], encoder_weights=weights,
                                    in_channels=3, classes=1)
        params = smp.encoders.get_preprocessing_params(mcfg["encoder"], pretrained=mcfg["encoder_weights"] or "imagenet")
        self.register_buffer("mean", torch.tensor(params["mean"], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(params["std"], dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        """x: (B, 3, H, W) RGB in [0, 1] -> logits (B, 1, H, W)."""
        return self.net((x - self.mean) / self.std)


def load_checkpoint(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = SegNet(ck["train_cfg"]["model"], pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck
