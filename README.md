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
2. Add a Colab Secret `KAGGLE_API_TOKEN` (content of `~/.kaggle/access_token`).
3. Open the notebooks in `notebooks/` in order (`00_…`, `01_…`, …) with a GPU runtime and run all cells.
4. Copy `MyDrive/fake-image-project/results/` back into the local `results/`.

_Reproduction steps for every experiment will be added as the phases are completed._
