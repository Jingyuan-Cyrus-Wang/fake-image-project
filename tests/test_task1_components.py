"""Unit tests for the custom Task 1 code: Grad-CAM, the dual-branch model, and the image pipeline."""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.data.transforms import MinSide, build_transform, parse_variant
from src.explain.gradcam import GradCAM
from src.models.dual_branch import DualBranchNet, LogSpectrum


class TwoChannelNet(nn.Module):
    """layer: 1x1 conv copying R -> channel 0 and G -> channel 1. Head uses ONLY channel 1."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Conv2d(3, 2, 1, bias=False)
        with torch.no_grad():
            self.layer.weight.zero_()
            self.layer.weight[0, 0] = 1.0
            self.layer.weight[1, 1] = 1.0
        self.fc = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.fc.weight[:] = torch.tensor([[0.0, 1.0]])

    def forward(self, x):
        return self.fc(self.layer(x).mean(dim=(2, 3)))


def test_gradcam_follows_the_channel_the_head_uses():
    x = torch.zeros(1, 3, 8, 8)
    x[0, 0, :, :4] = 1.0  # red on the left  (channel 0, ignored by the head)
    x[0, 1, :, 4:] = 1.0  # green on the right (channel 1, used by the head)
    model = TwoChannelNet()
    cam, _ = GradCAM(model, model.layer)(x)
    assert cam.shape == (1, 8, 8)
    assert cam[0, :, 4:].min() > 0.99 and cam[0, :, :4].max() < 0.01


def test_gradcam_matches_manual_formula():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 5, 3, padding=1),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(5, 1))
    x = torch.randn(2, 3, 6, 6)
    cam, _ = GradCAM(model, model[2])(x)
    acts = model[:3](x)
    y = model[3:](acts).sum()
    g = torch.autograd.grad(y, acts)[0]
    ref = torch.relu((g.mean(dim=(2, 3), keepdim=True) * acts).sum(1))
    ref = (ref - ref.flatten(1).min(1)[0].view(-1, 1, 1)) / (ref.flatten(1).max(1)[0] - ref.flatten(1).min(1)[0] + 1e-8).view(-1, 1, 1)
    assert torch.allclose(cam, ref.detach(), atol=1e-5)


def test_dual_branch_shapes_and_ablations():
    for branches in (["rgb", "fft"], ["rgb"], ["fft"]):
        m = DualBranchNet(branches)
        for size in (32, 224):
            assert m(torch.randn(2, 3, size, size)).shape == (2, 1)


def test_log_spectrum_is_standardised():
    s = LogSpectrum()(torch.randn(3, 3, 32, 32))
    assert s.shape == (3, 1, 32, 32)
    assert torch.allclose(s.mean(dim=(-2, -1)), torch.zeros(3, 1), atol=1e-4)


def test_pipeline_crop_and_minside():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8))
    assert MinSide(224)(img).size == (224, 224)
    big = Image.new("RGB", (512, 300))
    assert MinSide(224)(big).size == (512, 300)  # never down-scales
    assert build_transform(False, 224)(img).shape == (3, 224, 224)
    assert build_transform(True, 32, mode="resize")(img).shape == (3, 32, 32)


def test_perturbations_change_pixels():
    img = Image.fromarray(np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8))
    a = np.asarray(img, dtype=np.int16)
    assert np.abs(np.asarray(parse_variant("jpeg_50")(img), dtype=np.int16) - a).mean() > 1
    assert parse_variant("scale_0.5")(img).size == (32, 32)
    assert np.abs(np.asarray(parse_variant("blur_2.0")(img), dtype=np.int16) - a).mean() > 1
    assert parse_variant("none") is None
