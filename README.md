# Seeing Is Not Believing: AI-Generated Image Detection and Forgery Localization

MSADS Advanced Computer Vision team project. Task 1: real vs AI-generated image classification.
Task 2: pixel-level forgery localization. Full plan: `docs/PROJECT_SPEC.md`; status: `PROGRESS.md`.

## Workflow
Code is written and smoke-tested locally; training runs on Google Colab (GPU).

### Local (smoke tests, report, slides)
```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
bash scripts/download_data.sh smoke      # ~60 MB of sample files into data/raw/
```
Kaggle credentials must be in `~/.kaggle/access_token`.

### Colab (full runs)
1. `bash scripts/make_colab_bundle.sh` and upload `dist/colab_bundle.zip` to `MyDrive/fake-image-project/`.
2. Add a Colab Secret `Kaggle_API` (content of `~/.kaggle/access_token`).
3. Open the notebooks in `notebooks/` in order (`00_…`, `01_…`, …) with a GPU runtime and run all cells.
4. Copy `MyDrive/fake-image-project/results/` back into the local `results/`.

_Reproduction steps for every experiment will be added as the phases are completed._

## Deployment prototype (Phase 5)
The exported models (`checkpoints/onnx/task1.onnx` + `task2.onnx` and their `.json` files, produced by notebook 03 on
Colab) are not in git; copy them from `MyDrive/fake-image-project/checkpoints/onnx/` first. Design, monitoring and
update process: `docs/MLOPS.md`.
```bash
MODEL_DIR=checkpoints/onnx .venv/bin/uvicorn deploy.app:app --port 8000          # API
curl -F "file=@photo.jpg" "http://localhost:8000/analyze?segment=always"
MODEL_DIR=checkpoints/onnx .venv/bin/python -m deploy.demo_gradio                 # demo UI, http://127.0.0.1:7860
docker build -f deploy/Dockerfile -t fake-image-api .                             # CPU container
docker run --rm -p 8000:8000 -v "$PWD/checkpoints/onnx:/models:ro" fake-image-api
```
Tests of the serving code (no trained models needed): `.venv/bin/python -m pytest tests/test_deploy.py`.
