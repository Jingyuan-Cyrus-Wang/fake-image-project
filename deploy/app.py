"""FastAPI service: is an image AI-generated, and if so, where might it have been manipulated?

  MODEL_DIR=checkpoints/onnx uvicorn deploy.app:app --host 0.0.0.0 --port 8000

Endpoints
  GET  /health    -> status and which exported models are loaded
  POST /analyze   -> multipart upload `file` (JPEG/PNG/...); query parameters
                     threshold (default 0.5, the threshold used in every evaluation of this project) and
                     segment = auto | always | never  (auto: run the segmenter only when predicted AI-generated)
                     Response: fake_probability, prediction, and (if the segmenter ran) tampered_fraction,
                     max_probability and a base64 PNG heatmap overlay.

Environment: MODEL_DIR (default checkpoints/onnx), ORT_THREADS (default 0 = all cores),
MAX_UPLOAD_MB (default 20).

Research prototype: see the report for what the scores do and do not mean (e.g. near-perfect scores on the
benchmark do not transfer to photos from other sources, and the segmenter was trained on CASIA splicing only).
"""
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import UnidentifiedImageError

from deploy.inference import Detector, load_image

MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", 20))


def create_app(model_dir: str | None = None, threads: int | None = None) -> FastAPI:
    model_dir = model_dir or os.environ.get("MODEL_DIR", "checkpoints/onnx")
    threads = int(os.environ.get("ORT_THREADS", 0)) if threads is None else threads
    state = {}

    @asynccontextmanager
    async def lifespan(app):
        state["detector"] = Detector(model_dir, threads)  # load the ONNX sessions once, at start-up
        yield
        state.clear()

    app = FastAPI(title="Seeing Is Not Believing – AI-image detector", version="1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", **state["detector"].info()}

    @app.post("/analyze")
    async def analyze(file: UploadFile = File(...),
                      threshold: float = Query(0.5, ge=0.0, le=1.0),
                      segment: Literal["auto", "always", "never"] = "auto"):
        data = await file.read()
        if len(data) > MAX_UPLOAD_MB * 1e6:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB:g} MB")
        try:
            img = load_image(data)
        except (UnidentifiedImageError, OSError, ValueError):
            raise HTTPException(400, "could not decode the upload as an image")
        result = state["detector"].analyze(img, threshold=threshold, segment=segment)
        result["filename"] = file.filename
        return result

    return app


app = create_app()
