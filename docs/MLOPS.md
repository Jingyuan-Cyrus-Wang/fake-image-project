# Model operations – deployment, maintenance and parameter updates

This document covers Phase 5 of the project. It describes:

- what was built and measured: the ONNX export, `deploy/app.py`, `deploy/demo_gradio.py` and `deploy/Dockerfile`;
- how the system would be run and kept up to date in production. That part is a plan, not something we operated.

Numbers come from `results/deploy/export_summary.json` (Colab run of notebook 03, 2026-11-30) and from
`results/task1/` and `results/task2/`.

## 1. What is deployed

| | Task 1 – is the image AI-generated? | Task 2 – where was it manipulated? |
|---|---|---|
| Champion rule (fixed before the results) | best ROC-AUC on the Unbiased GenImage test set | best mean pixel-F1 on the CASIA test set |
| Rule winner | C_genimage (dual-branch RGB+FFT), AUC 0.99987 | B_segformer (SegFormer-B2), F1 0.693 |
| Export gate: ONNX vs PyTorch, max abs. difference < 1e-3 on 8 images | **C failed** (1.48e-3) → next candidate | passed (5.1e-6) |
| **Deployed** | **B_l14_genimage**: CLIP ViT-L/14 + linear head, AUC 0.99895, parity 3.6e-7 | **B_segformer** |
| ONNX size | 1,216 MB¹ | 110 MB |
| Latency, onnxruntime CPU, 1 thread | 1.93 s | 1.66 s |
| Latency, PyTorch GPU fp16 (Tesla T4) | 22 ms | 44 ms |

¹ The export summary lists 1,226 MB for CLIP L/14. That figure wrongly includes a 9.8 MB `task1.onnx.data` file left over from model C's rejected export; the CLIP graph does not use it (fixed in `deploy/export_onnx.py` on 2026-11-30). The true size is 1,216 MB.

The export gate did its job. The rule's winner was rejected automatically, and the rejection is recorded rather
than hidden. The next candidate is also the safer choice for real use: in the robustness experiment (notebook 02,
section 3) the CLIP probe was the most robust model to blur, while C was the most fragile model overall.

**Local end-to-end check** (`deploy/verify_local.py` → `results/deploy/local_check.json`). The service code path
(numpy preprocessing + onnxruntime) was run on this Mac (arm64, 8 CPUs) for the local sample images that are also
in the Colab test sets:

- **Classifier, 22 images:** at most 0.00057 away from the Colab PyTorch probability; the same decision for all 22.
- **Segmenter, 70 images:** the maximum score differs by at most 0.009 and the flagged area by at most 0.001 (Colab
  used fp16 on the GPU).
- **Latency, all cores:** classifier 1.0 s, segmenter 1.3 s per image. With 1 thread: 2.6 s and 3.1 s.

The CPU latencies in the table were measured with a single thread on the Colab VM. A multi-core server or a GPU is much faster
(see §5 for the sizing options).

## 2. Architecture

```mermaid
flowchart LR
    client["Client<br/>(web app, newsroom tool,<br/>Gradio demo)"] -->|"POST /analyze<br/>image"| gw["API gateway<br/>auth · rate limit · size limit"]
    gw --> api["FastAPI service<br/>deploy/app.py"]
    api --> pre["Preprocessing<br/>EXIF rotation · crop / resize<br/>(from model .json)"]
    pre --> cls["Classifier (ONNX)<br/>CLIP ViT-L/14 + linear<br/>P(AI-generated)"]
    cls -->|"P ≥ threshold<br/>or segment=always"| seg["Segmenter (ONNX)<br/>SegFormer-B2<br/>P(tampered) per pixel"]
    cls --> resp["JSON response<br/>probability · label ·<br/>heatmap overlay (base64)"]
    seg --> resp
    resp --> client

    reg[("Model registry<br/>(MLflow)<br/>champion / challenger<br/>+ thresholds")] -.->|"load at start-up"| api
    api -.->|"scores, input stats,<br/>latency (no images)"| mon["Monitoring<br/>score + input drift,<br/>latency, error rate"]
    mon -->|"alert / trigger"| retrain["Retraining pipeline<br/>new generator samples →<br/>train → evaluate → gates"]
    retrain -->|"register challenger"| reg
    shadow["Challenger<br/>(shadow mode)"] -.-> mon
    api -.->|"copy of traffic"| shadow
```

**Request flow.** `POST /analyze` takes one image upload and accepts two query parameters:

- `threshold`: default 0.5, the threshold used in every evaluation.
- `segment`: `auto` (default; run the segmenter only when the image is predicted AI-generated), `always` or `never`.

The response contains:

- `fake_probability` and `prediction`;
- when the segmenter ran: `tampered_fraction`, `max_probability` and a base64 PNG heatmap overlay;
- the latency of each model and the names of the loaded models.

`GET /health` reports which models are loaded.

**Preprocessing** is stored next to each model in its `.json` file (the crop or resize size and the normalisation)
and re-implemented in numpy. It is unit-tested against the PyTorch evaluation pipeline (`tests/test_deploy.py`), so
the service sees images exactly as the evaluation did:

- **Classifier:** a 224-px centre crop at native resolution. This matches the evaluation, which used no whole-image
  resize because of the image-size shortcut found in the EDA.
- **Segmenter:** the whole image resized to 512 px; the probability map is resized back to the original image size.

**Container.** `deploy/Dockerfile` builds a `python:3.11-slim` image with only fastapi, uvicorn, onnxruntime, numpy
and Pillow (`requirements-deploy.txt`), running as a non-root user with a health check. The models are mounted
read-only at `/models` instead of being baked into the image (1.3 GB), so one image serves any registered model
version.

**Status:** the Docker build has not been tested, because Docker is not installed on the development machine.
The code it runs is tested by `tests/test_deploy.py` and was started locally with uvicorn.

## 3. Maintenance plan

### 3.1 The main risk: new generators, and threshold drift

Our own results show how the detector will fail as time passes:

- **The ranking transfers to unseen generators, but the threshold does not.** A CLIP probe trained on one generator
  still ranks the fakes of the others well (AUC ≥ 0.92 in every cell). At the 0.5 threshold, however, it can miss
  almost all of them: the probe trained on BigGAN finds 0.3 % of SD1.5 fakes (`results/task1/cross_generator_auc.csv`).
  A new generator will therefore first show up as a **fall in the predicted-fake rate**, not as a fall in AUC.
- **Real photos from a different pipeline look "fake".** The unbiased-trained model drops to 38–66 % accuracy on
  real images after re-compression (`bias_experiment.csv`). Blur σ ≥ 1 or 0.25× down-scaling turns most real images
  into "fake" predictions (`robustness.csv`). Changes in what users upload (new phones, new compression, screenshots)
  will raise the false-alarm rate.
- **Local AI edits are a different problem.** The CASIA-trained segmenter does not transfer to diffusion inpainting
  (CocoGlide F1 0.155, image-AUC 0.54), so inpainting needs its own training data.

### 3.2 Temporal evaluation protocol (inspired by AI-GenBench)

AI-GenBench (Pellegrini et al., 2025) orders generators by release date. A detector is trained on the generators
available up to time *t* and tested on those released after *t*, in sliding windows. We adopt the same idea for
every model update:

1. Keep a **generator timeline**: each generator gets a release date and a fixed set of samples (for example, the 7
   generators used here range from BigGAN (2018) to Midjourney v5 (2023); every new generator collected later is
   added).
2. **Train on generators up to window *k*, test on window *k*+1**, and report AUC **and** recall at the deployed
   threshold. Our cross-generator matrix is the static version of this test; the temporal version also shows how
   fast a model ages.
3. Always include a **fixed real-photo panel** from several sources (camera JPEGs, social-media re-uploads,
   screenshots), because false alarms on real photos were the main failure in our robustness and bias experiments.
4. Report the robustness suite (JPEG 100→50, down-scaling, blur) for every candidate. The suite already exists in
   `src/eval_cls.py`.

### 3.3 Monitoring

The service logs the following for every request. It does not log images: they may be private, and uploads stay
out of the training data unless users consent.

| Signal | Why | Alert when |
|---|---|---|
| Distribution of `fake_probability` (histogram per day) | drift, new generators | Population Stability Index > 0.2 against the reference week |
| Share predicted "AI-generated" | threshold drift (§3.1) | moves > 2× its usual range |
| Input statistics: size, format, JPEG quality, EDA-style colour statistics | these were the shortcuts found in the EDA (size, PNG vs JPEG) | a new mode appears (e.g. many PNG screenshots) |
| Segmenter: `tampered_fraction`, how often it runs | change in manipulation type | distribution shift, as above |
| Latency p50 / p95, error rate (400 / 413 / 500) | service health | p95 > 2× the baseline |
| User feedback ("this is wrong") and an analyst-labelled weekly sample | the only direct accuracy signal in production | accuracy on the weekly sample below the release gate |

The Gradio demo and the API share the same `Detector` code, so a demo shows exactly what production would return.

### 3.4 Data collection

- **Every month,** collect samples from newly released or newly popular generators (open models run locally;
  commercial ones via their public galleries or APIs, within their terms of use), plus fresh real photos from the
  fixed sources of §3.2. Store them with the generator's name and release date (this is the timeline of §3.2).
- **Hard examples:** confirmed false alarms and misses from the feedback channel and the weekly labelled sample.
- **Avoid the shortcuts we found.** Store real and fake images in the same format and compression, and record image
  size, so format or size cannot separate the classes (EDA: PNG vs JPEG, fixed generator sizes).

### 3.5 Retraining triggers

Retraining is started by any of the following:

1. **Scheduled:** once per quarter.
2. **Drift alert** from §3.3 that persists for more than 7 days.
3. **New generator:** a generator is collected whose samples are detected below 80 % at the deployed threshold.
4. **Accuracy drop:** the weekly labelled sample falls below the release gate.

The CLIP linear probe is cheap to update: its head trains in seconds on cached features, so threshold
recalibration and head refits can happen often. Full fine-tuning (models A and C) and segmenter retraining are
heavier and follow the quarterly schedule.

## 4. Parameter-update process

**Who and what.** The monitoring system or the scheduler opens a retraining job; a named model owner approves
every promotion. Every run is tracked in **MLflow** (parameters = the YAML config; metrics = the evaluation CSVs;
artifacts = the checkpoint, the ONNX file and its `.json`).

**Validation gates** (all automatic; a candidate must pass every gate to become the challenger):

1. **No leakage:** the split is built with the group-split code (perceptual-hash groups; CASIA host/donor groups);
   no test image appears in training.
2. **Accuracy:** not worse than the champion on the frozen test sets, and better on the newest temporal window (§3.2).
3. **Robustness:** balanced accuracy under JPEG q70 and blur σ = 1 not worse than the champion.
4. **Real-photo false alarms:** on the multi-source real panel, not higher than the champion.
5. **Export parity:** ONNX vs PyTorch, max abs. difference < 1e-3. This gate rejected model C in this project.
6. **Cost:** p95 latency and model size within the serving budget.
7. **Threshold:** recalibrated on a held-out mix of the newest window and the real panel, and stored in the registry
   with the model (a new model never inherits the old threshold).

**Champion–challenger shadow deployment.** The challenger receives a copy of live traffic for at least two weeks.
Its outputs are logged but never returned to users. We compare its prediction distribution, its disagreement rate
with the champion, and its accuracy on the weekly labelled sample. It is promoted only if it is at least as good on
all of these, and the model owner signs off. Promotion means moving the registry alias `champion` to the new
version; services load the alias at start-up.

**Rollback.** The previous champion stays in the registry under the alias `previous`. Rollback means moving
`champion` back and restarting the containers (minutes, no rebuild, because models are mounted). It happens
automatically if, within 48 hours of a promotion:

- the error rate or latency exceeds the alert levels of §3.3, or
- the share predicted "AI-generated" moves more than 3× outside its range.

Every promotion and rollback is logged with its reason.

## 5. Known limitations of the prototype

- **The benchmark accuracy is an upper bound.** The near-perfect GenImage scores do not carry over to photos from
  other sources (notebook 02, sections 1–4), so the service should be presented as decision support, not as proof.
- **Slow on CPU.** CLIP ViT-L/14 takes about 2 s per image on one CPU thread. Options: more threads (`ORT_THREADS`),
  a GPU, the ViT-B/16 probe (Phase 3: same accuracy class on GenImage, smaller and faster), or int8 quantisation
  (not tested here).
- **The classifier only sees a 224-px centre crop** of the image, at native resolution, as in the evaluation. Large
  photos are judged by their centre region only.
- **The segmenter was trained on CASIA splicing and copy-move only.** Its heatmap is not reliable for AI inpainting
  (CocoGlide results).
