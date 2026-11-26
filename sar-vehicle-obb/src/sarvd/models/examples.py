"""Example FM factories showing the interface ``SarFMBackbone`` expects.

Replace with your own: any callable returning an ``nn.Module`` whose forward returns
feature maps (list/tuple/dict of (B,C,H,W)) or ViT tokens (B,N,C).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _ResNetFeatures(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.l1, self.l2, self.l3, self.l4 = net.layer1, net.layer2, net.layer3, net.layer4

    def forward(self, x):
        x = self.l1(self.stem(x))
        c3 = self.l2(x)
        c4 = self.l3(c3)
        c5 = self.l4(c4)
        return [c3, c4, c5]  # strides 8, 16, 32


def torchvision_resnet(name: str = "resnet50", weights: str | None = None, in_chans: int = 3) -> nn.Module:
    """CNN example (multi-scale outputs). ``in_chans=1`` adapts the stem for 1-channel SAR."""
    import torchvision

    net = torchvision.models.get_model(name, weights=weights)
    if in_chans == 1:
        w = net.conv1.weight.detach().sum(1, keepdim=True)
        net.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        net.conv1.weight.data.copy_(w)
    return _ResNetFeatures(net)


class TinyViT(nn.Module):
    """Minimal ViT encoder (token output) - stands in for a SAR foundation model
    such as a MAE-pretrained ViT. Returns (B, 1 + N, C) tokens (CLS first)."""

    def __init__(self, in_chans: int = 1, patch_size: int = 16, dim: int = 192, depth: int = 4, heads: int = 3):
        super().__init__()
        self.patch = nn.Conv2d(in_chans, dim, patch_size, patch_size)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth)

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(t.shape[0], -1, -1), t], 1)
        return self.blocks(t)  # (no abs pos-embed: keeps it resolution-agnostic for this demo)


def tiny_vit(**kw) -> nn.Module:
    return TinyViT(**kw)
