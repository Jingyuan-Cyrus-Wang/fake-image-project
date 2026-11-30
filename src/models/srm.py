"""SRM noise-residual filter layer, written from scratch.

The three fixed 5x5 high-pass kernels come from the Spatial Rich Model for steganalysis (Fridrich & Kodovsky, 2012)
and were used for manipulation detection in RGB-N (Zhou et al., CVPR 2018). They suppress image content and keep
the local noise pattern, which often differs between a pasted region and its host image.

SRMFilter: normalised RGB (N, 3, H, W) -> 9 residual channels (3 kernels x 3 colour channels), computed on the
0-255 pixel scale, truncated to [-T, T] and divided by T (T = 3, as in steganalysis).
WithSRM:   wraps a segmentation network that takes 3 + 9 = 12 input channels.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD

SRM_KERNELS = [
    [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],          # / 4
    [[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]],  # / 12
    [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],              # / 2
]
SRM_SCALES = [4.0, 12.0, 2.0]


class SRMFilter(nn.Module):
    def __init__(self, truncation=3.0):
        super().__init__()
        k = torch.tensor(SRM_KERNELS, dtype=torch.float32) / torch.tensor(SRM_SCALES).view(3, 1, 1)
        # grouped convolution: every colour channel is filtered with all 3 kernels -> 9 output channels
        self.register_buffer("weight", k.repeat(3, 1, 1).unsqueeze(1))  # (9, 1, 5, 5), not trainable
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.t = truncation

    def forward(self, x):
        pix = (x * self.std + self.mean) * 255.0           # back to the 0-255 pixel scale
        r = F.conv2d(pix, self.weight, padding=2, groups=3)
        return r.clamp(-self.t, self.t) / self.t


class WithSRM(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.srm, self.net = SRMFilter(), net

    def forward(self, x):
        return self.net(torch.cat([x, self.srm(x)], dim=1))
