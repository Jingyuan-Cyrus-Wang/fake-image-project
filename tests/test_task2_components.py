"""Unit tests for the Task 2 custom components: pixel metrics vs scikit-learn, losses, SRM layer, models."""
import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score, jaccard_score, roc_auc_score

from src.losses import DiceFocalLoss
from src.metrics import HistogramAUC, pixel_auc, pixel_f1, pixel_iou
from src.models.srm import SRMFilter, WithSRM

RNG = np.random.default_rng(0)


@pytest.mark.parametrize("p_fg", [0.02, 0.3, 0.7])
def test_pixel_f1_iou_match_sklearn(p_fg):
    for _ in range(20):
        gt = RNG.random((37, 53)) < p_fg
        pred = RNG.random((37, 53)) < 0.3
        assert pixel_f1(pred, gt) == pytest.approx(f1_score(gt.ravel(), pred.ravel(), zero_division=1.0))
        assert pixel_iou(pred, gt) == pytest.approx(jaccard_score(gt.ravel(), pred.ravel(), zero_division=1.0))


def test_empty_masks_convention():
    z = np.zeros((8, 8), bool)
    assert pixel_f1(z, z) == 1.0 and pixel_iou(z, z) == 1.0
    one = z.copy(); one[0, 0] = True
    assert pixel_f1(one, z) == 0.0 and pixel_iou(z, one) == 0.0


def test_pixel_auc_matches_sklearn_with_ties():
    for _ in range(20):
        gt = RNG.random(2000) < 0.1
        s = np.round(RNG.random(2000) + 0.3 * gt, 2)   # rounding creates many ties
        assert pixel_auc(gt, s) == pytest.approx(roc_auc_score(gt, s), abs=1e-12)
    assert np.isnan(pixel_auc(np.zeros(10), np.arange(10)))


def test_histogram_auc_close_to_exact():
    h, ys, ss = HistogramAUC(), [], []
    for _ in range(5):  # streamed in chunks, like images of a data set
        gt = RNG.random(50000) < 0.05
        s = np.clip(RNG.normal(0.3 + 0.3 * gt, 0.2), 0, 1)
        h.update(gt, s); ys.append(gt); ss.append(s)
    assert h.compute() == pytest.approx(roc_auc_score(np.concatenate(ys), np.concatenate(ss)), abs=1e-3)


def test_dice_focal_loss_behaviour():
    y = torch.zeros(2, 1, 16, 16); y[:, :, 4:8, 4:8] = 1
    loss = DiceFocalLoss()
    good, bad = loss(20 * (2 * y - 1), y), loss(-20 * (2 * y - 1), y)
    assert good.item() < 0.01 < 1.0 < bad.item()
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    loss(logits, y).backward()
    assert torch.isfinite(logits.grad).all()


def test_srm_filter_removes_content():
    srm = SRMFilter()
    flat = torch.zeros(1, 3, 32, 32)                    # constant image (normalised value 0)
    out = srm(flat)
    assert out.shape == (1, 9, 32, 32)
    assert out[..., 2:-2, 2:-2].abs().max().item() < 1e-5   # high-pass kernels sum to zero
    noisy = flat + 0.05 * torch.randn_like(flat)
    assert srm(noisy).abs().mean().item() > 0.01
    assert not any(p.requires_grad for p in srm.parameters())  # fixed kernels, nothing to train


def test_models_output_shape():
    from src.models.seg_models import build_segmenter
    x = torch.randn(2, 3, 64, 64)
    unet = build_segmenter({"arch": "unet", "encoder": "resnet34", "pretrained": False}, srm=True)
    assert isinstance(unet, WithSRM) and unet(x).shape == (2, 1, 64, 64)
    seg = build_segmenter({"arch": "segformer", "encoder": "nvidia/mit-b2", "pretrained": False})
    assert seg(x).shape == (2, 1, 64, 64)
