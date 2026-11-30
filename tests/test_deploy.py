"""Tests for the serving code (deploy/inference.py, deploy/app.py).

Self-contained: tiny random models are exported to ONNX in a temporary folder, so no trained weights are needed.
Checks: the numpy preprocessing equals the PyTorch evaluation pipeline, ONNX outputs equal PyTorch, and the API
contract (/health, /analyze with segment=auto|always|never, bad uploads).
"""
import base64
import io
import json

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

from deploy.app import create_app
from deploy.export_onnx import preprocess as torch_preprocess
from deploy.inference import Detector, preprocess_classifier, preprocess_segmenter
from src.data.transforms import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD

S = 32
PRE_CLS = {"resize_short_side_min": S, "center_crop": S, "mean": list(CLIP_MEAN), "std": list(CLIP_STD), "norm": "clip"}
PRE_SEG = {"resize": S, "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD), "norm": "imagenet"}


def random_image(w, h, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


class TinyCls(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4, 1)

    def forward(self, x):
        return torch.sigmoid(self.fc(self.conv(x).mean((2, 3))))


class TinySeg(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, 3, padding=1)

    def forward(self, x):
        return torch.sigmoid(self.conv(x))


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx")
    torch.manual_seed(0)
    models = {"task1": (TinyCls().eval(), PRE_CLS), "task2": (TinySeg().eval(), PRE_SEG)}
    for name, (m, pre) in models.items():
        torch.onnx.export(m, (torch.zeros(1, 3, S, S),), str(d / f"{name}.onnx"), input_names=["image"],
                          output_names=["prob"], opset_version=18, dynamo=False)
        (d / f"{name}.json").write_text(json.dumps({"run": f"tiny_{name}", "preprocess": pre, "output": "probability"}))
    return d, models


@pytest.mark.parametrize("size", [(20, 15), (32, 32), (57, 41), (40, 90)])  # up-scaled, exact, odd crops
def test_classifier_preprocessing_matches_torch(size):
    img = random_image(*size)
    np.testing.assert_allclose(preprocess_classifier(img, PRE_CLS), torch_preprocess(img, PRE_CLS).numpy(), atol=1e-5)


@pytest.mark.parametrize("size", [(20, 15), (57, 41)])
def test_segmenter_preprocessing_matches_torch(size):
    img = random_image(*size)
    np.testing.assert_allclose(preprocess_segmenter(img, PRE_SEG), torch_preprocess(img, PRE_SEG).numpy(), atol=1e-5)


def test_detector_matches_pytorch(model_dir):
    d, models = model_dir
    det = Detector(str(d))
    img = random_image(50, 40, seed=1)
    with torch.no_grad():
        p_torch = models["task1"][0](torch_preprocess(img, PRE_CLS)).item()
        m_torch = models["task2"][0](torch_preprocess(img, PRE_SEG))[0, 0].numpy()
    assert abs(det.fake_probability(img) - p_torch) < 1e-5
    seg = det.segmenter(preprocess_segmenter(img, PRE_SEG))[0, 0]
    np.testing.assert_allclose(seg, m_torch, atol=1e-5)
    full = det.tamper_map(img)
    assert full.shape == (40, 50) and 0 <= full.min() and full.max() <= 1


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_api(model_dir):
    d, _ = model_dir
    with TestClient(create_app(str(d), threads=1)) as client:
        h = client.get("/health").json()
        assert h["status"] == "ok" and h["classifier"] == "tiny_task1" and h["segmenter"] == "tiny_task2"

        img = random_image(64, 48, seed=2)
        files = {"file": ("x.png", png_bytes(img), "image/png")}
        r = client.post("/analyze?segment=always", files=files).json()
        assert 0 <= r["fake_probability"] <= 1 and r["prediction"] in ("real", "ai_generated")
        overlay = Image.open(io.BytesIO(base64.b64decode(r["localization"]["heatmap_overlay_png_base64"])))
        assert overlay.size == (64, 48)

        assert client.post("/analyze?segment=never", files=files).json()["localization"] is None
        # auto: the segmenter runs only when the image is predicted AI-generated
        assert client.post("/analyze?threshold=1.0", files=files).json()["localization"] is None
        assert client.post("/analyze?threshold=0.0", files=files).json()["localization"] is not None

        assert client.post("/analyze", files={"file": ("a.txt", b"not an image", "text/plain")}).status_code == 400
        assert client.post("/analyze?segment=sometimes", files=files).status_code == 422
