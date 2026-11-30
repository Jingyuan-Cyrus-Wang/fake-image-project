# CPU inference container for the FastAPI service (deploy/app.py), onnxruntime only (no PyTorch, no GPU).
#
# Build (from the repository root):   docker build -f deploy/Dockerfile -t fake-image-api .
# Run (models are mounted, not baked in - the CLIP ViT-L/14 classifier alone is 1.2 GB):
#   docker run --rm -p 8000:8000 -v "$PWD/checkpoints/onnx:/models:ro" fake-image-api
# Try it:  curl -F "file=@photo.jpg" "http://localhost:8000/analyze?segment=always"
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODEL_DIR=/models ORT_THREADS=0 MAX_UPLOAD_MB=20

WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Only the serving code; deploy/export_onnx.py needs PyTorch and is not used at run time.
COPY deploy/__init__.py deploy/inference.py deploy/app.py deploy/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "deploy.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
