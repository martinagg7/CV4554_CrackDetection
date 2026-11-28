"""ResNet-18 for material classification: build, training regimes, prediction."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

REGIMES = ("head", "finetune")


def build_model(n_classes: int, regime: str, pretrained: bool = True) -> nn.Module:
    """ResNet-18 (ImageNet weights) with a new last layer of `n_classes`.

    regime='head':     every layer frozen except the new last layer.
    regime='finetune': every layer trainable.
    """
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    if regime == "head":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
    return model


def param_groups(model: nn.Module, regime: str, lr: float, head_lr_factor: float = 1.0):
    """Optimizer parameter groups: only the last layer for 'head'; for
    'finetune' the backbone at `lr` and the new last layer at lr x factor."""
    if regime == "head":
        return [{"params": model.fc.parameters(), "lr": lr}]
    head_ids = {id(p) for p in model.fc.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return [{"params": backbone, "lr": lr},
            {"params": model.fc.parameters(), "lr": lr * head_lr_factor}]


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple:
    """(y_true, y_pred) as Python lists for every batch of `loader`."""
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        y_pred += logits.argmax(1).cpu().tolist()
        y_true += y.tolist()
    return y_true, y_pred
