"""ONNX inference for the deployed models (used by deploy/app.py and deploy/demo_gradio.py).

Depends only on onnxruntime, numpy and Pillow (no PyTorch), so the CPU container stays small.

A model directory contains what deploy/export_onnx.py wrote:
  task1.onnx + task1.json   classifier,  input (1, 3, S, S) -> (1, 1) P(AI-generated)
  task2.onnx + task2.json   segmenter,   input (1, 3, S, S) -> (1, 1, S, S) P(tampered) per pixel
The .json files hold the preprocessing, so this code works unchanged for any exported candidate
(e.g. the real CLIP ViT-L/14 + SegFormer-B2 champions, or the small random-weight smoke-test models).

Preprocessing re-implements, in numpy, exactly what the models saw during evaluation (checked against the
PyTorch pipeline in tests/test_deploy.py):
  classifier: up-scale (bicubic) only if the short side is below the crop size, then a centre crop at native
              resolution (no whole-image resize - see src/data/transforms.py), /255, normalise.
  segmenter:  resize the whole image to S x S (bilinear), /255, normalise; the probability map is resized back
              to the original image size (bilinear) for the heatmap.
"""
import base64
import io
import json
import os
import time

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


def load_image(data: bytes) -> Image.Image:
    """Decode uploaded bytes into an RGB image, applying the EXIF orientation of phone photos."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def _normalise(img: Image.Image, mean, std) -> np.ndarray:
    x = np.asarray(img, dtype=np.float32) / 255.0                      # H, W, 3 in [0, 1]
    x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])           # 1, 3, H, W


def preprocess_classifier(img: Image.Image, pre: dict) -> np.ndarray:
    size = pre["center_crop"]
    w, h = img.size
    s = min(w, h)
    if s < pre.get("resize_short_side_min", size):                     # same rule as src.data.transforms.MinSide
        r = size / s
        img = img.resize((max(size, round(w * r)), max(size, round(h * r))), Image.BICUBIC)
        w, h = img.size
    top, left = int(round((h - size) / 2.0)), int(round((w - size) / 2.0))  # torchvision CenterCrop rounding
    img = img.crop((left, top, left + size, top + size))
    return _normalise(img, pre["mean"], pre["std"])


def preprocess_segmenter(img: Image.Image, pre: dict) -> np.ndarray:
    size = pre["resize"]
    return _normalise(img.resize((size, size), Image.BILINEAR), pre["mean"], pre["std"])


def heatmap_overlay(img: Image.Image, prob: np.ndarray, alpha: float = 0.55) -> Image.Image:
    """Red overlay whose opacity follows the per-pixel tampering probability (same size as img)."""
    base = np.asarray(img, dtype=np.float32)
    red = np.zeros_like(base)
    red[..., 0] = 255.0
    a = (alpha * prob)[..., None]
    return Image.fromarray((base * (1 - a) + red * a).clip(0, 255).astype(np.uint8))


def png_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Model:
    """One exported ONNX model and its preprocessing description."""

    def __init__(self, onnx_path: str, threads: int = 0):
        with open(os.path.splitext(onnx_path)[0] + ".json") as f:
            self.meta = json.load(f)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads                               # 0 = let onnxruntime use all cores
        self.session = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.run_name = self.meta.get("run", os.path.basename(onnx_path))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input: x})[0]


class Detector:
    """Classifier (is the whole image AI-generated?) plus optional segmenter (where was it edited?)."""

    def __init__(self, model_dir: str, threads: int = 0):
        self.model_dir = model_dir
        self.classifier = Model(os.path.join(model_dir, "task1.onnx"), threads)
        seg = os.path.join(model_dir, "task2.onnx")
        self.segmenter = Model(seg, threads) if os.path.exists(seg) else None

    def info(self) -> dict:
        return {"model_dir": self.model_dir,
                "classifier": self.classifier.run_name,
                "segmenter": self.segmenter.run_name if self.segmenter else None}

    def fake_probability(self, img: Image.Image) -> float:
        x = preprocess_classifier(img, self.classifier.meta["preprocess"])
        return float(self.classifier(x).reshape(-1)[0])

    def tamper_map(self, img: Image.Image) -> np.ndarray:
        """Per-pixel P(tampered) at the original image size (H, W), float32 in [0, 1]."""
        x = preprocess_segmenter(img, self.segmenter.meta["preprocess"])
        prob = self.segmenter(x)[0, 0].astype(np.float32)
        small = Image.fromarray(prob, mode="F")
        return np.asarray(small.resize(img.size, Image.BILINEAR), dtype=np.float32).clip(0, 1)

    def analyze(self, img: Image.Image, threshold: float = 0.5, segment: str = "auto", as_image: bool = False) -> dict:
        """segment: 'auto' = run the segmenter only if the image is predicted AI-generated, 'always', 'never'.
        as_image: return the overlay as a PIL image (`overlay_image`, for the Gradio demo) instead of base64 PNG."""
        t0 = time.perf_counter()
        p = self.fake_probability(img)
        out = {"fake_probability": round(p, 6),
               "prediction": "ai_generated" if p >= threshold else "real",
               "threshold": threshold,
               "image_size": list(img.size),
               "models": self.info(),
               "localization": None}
        t1 = time.perf_counter()
        run_seg = self.segmenter is not None and (segment == "always" or (segment == "auto" and p >= threshold))
        if run_seg:
            prob = self.tamper_map(img)
            overlay = heatmap_overlay(img, prob)
            out["localization"] = {
                "tampered_fraction": round(float((prob >= 0.5).mean()), 6),    # pixels above 0.5
                "max_probability": round(float(prob.max()), 6),
                **({"overlay_image": overlay} if as_image else
                   {"heatmap_overlay_png_base64": png_base64(overlay)}),
            }
        t2 = time.perf_counter()
        out["latency_ms"] = {"classifier": round(1000 * (t1 - t0), 1),
                             "segmenter": round(1000 * (t2 - t1), 1) if run_seg else None}
        return out
