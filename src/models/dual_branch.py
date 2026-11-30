"""Model C (custom, written from scratch): dual-branch RGB + frequency network.

  image ──► RGB branch (4 conv blocks) ─────────────────► 256-d ┐
     └───► grayscale ─► log-magnitude FFT (centred, per-image standardised)            ├─► concat ─► MLP ─► logit
                     └► FFT branch (4 conv blocks) ────► 256-d ┘

Why: the EDA (results/eda/fft_spectra_genimage.png) shows generator-specific patterns in the frequency
domain (less high-frequency energy, BigGAN's periodic up-sampling peaks) that are hard to see in RGB.
Giving the network the spectrum explicitly is a cheap way to use them. `branches` allows the ablation
RGB-only / FFT-only / both.
"""
import torch
import torch.nn as nn


class ConvBlock(nn.Sequential):
    """conv3x3 -> BN -> ReLU -> conv3x3 -> BN -> ReLU -> 2x2 max-pool (halves the resolution)."""

    def __init__(self, c_in, c_out):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )


class Branch(nn.Module):
    def __init__(self, c_in, widths=(32, 64, 128, 256)):
        super().__init__()
        layers, c = [], c_in
        for w in widths:
            layers.append(ConvBlock(c, w))
            c = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = c

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


class LogSpectrum(nn.Module):
    """Grayscale -> centred log-magnitude 2-D FFT -> standardised per image. No learnable parameters.

    The FFT runs in float32 with autocast disabled: cuFFT in half precision only supports power-of-two
    sizes, and 224 is not one.
    """

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
            gray = gray - gray.mean(dim=(-2, -1), keepdim=True)
            spec = torch.fft.fftshift(torch.fft.fft2(gray), dim=(-2, -1))
            mag = torch.log(spec.abs() + 1e-6)
            mag = (mag - mag.mean(dim=(-2, -1), keepdim=True)) / (mag.std(dim=(-2, -1), keepdim=True) + 1e-6)
            return mag.unsqueeze(1)


class DualBranchNet(nn.Module):
    def __init__(self, branches=("rgb", "fft"), dropout=0.3):
        super().__init__()
        assert set(branches) <= {"rgb", "fft"} and branches, branches
        self.branches = list(branches)
        self.rgb = Branch(3) if "rgb" in branches else None
        self.spectrum = LogSpectrum() if "fft" in branches else None
        self.fft = Branch(1) if "fft" in branches else None
        dim = sum(b.out_dim for b in (self.rgb, self.fft) if b is not None)
        self.head = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x):
        feats = []
        if self.rgb is not None:
            feats.append(self.rgb(x))
        if self.fft is not None:
            feats.append(self.fft(self.spectrum(x)))
        return self.head(torch.cat(feats, dim=1))
