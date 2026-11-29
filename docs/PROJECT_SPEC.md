# PROJECT SPEC – "Seeing Is Not Believing: AI-Generated Image Detection and Forgery Localization"

This file holds the detailed plan. The rules in `CLAUDE.md` always apply on top of it.
Read the relevant section before starting each phase.

---

## 1. Repository layout

```
.
├── CLAUDE.md                  # core rules (always loaded)
├── PROGRESS.md
├── README.md                  # how to install, download data, reproduce every result
├── requirements.txt
├── configs/                   # YAML configs per experiment
├── data/                      # raw + processed data (git-ignored)
├── scripts/
│   ├── download_data.sh       # Kaggle + Hugging Face downloads
│   └── run_all.sh             # reproduces every experiment in order
├── src/
│   ├── data/                  # datasets, transforms, de-biasing
│   ├── models/                # task1 + task2 models, custom layers
│   ├── losses.py              # custom Dice + Focal loss
│   ├── metrics.py             # custom metric implementations
│   ├── explain/gradcam.py     # custom Grad-CAM
│   ├── train_cls.py
│   ├── train_seg.py
│   ├── eval_cls.py
│   └── eval_seg.py
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_task1_results.ipynb
│   └── 03_task2_results.ipynb
├── deploy/
│   ├── app.py                 # FastAPI service
│   ├── demo_gradio.py         # interactive demo
│   ├── export_onnx.py
│   └── Dockerfile
├── results/                   # metrics JSON/CSV + figures (PNG)
├── docs/
│   ├── PROJECT_SPEC.md        # this file
│   ├── REFERENCES.md
│   ├── MLOPS.md
│   ├── report.md              # final report source
│   └── report.docx / report.pdf
└── slides/
    └── presentation.pptx
```

---

## 2. Data

Kaggle credentials are already configured in `~/.kaggle/access_token` (new-style token). Use the `kaggle` CLI directly; never print or copy the token. Use `huggingface_hub` / `datasets`
for Hugging Face downloads.

### Task 1 – AI-generated image detection (image-level classification)

| Role | Dataset | Source |
|---|---|---|
| Primary, fast iteration | CIFAKE (real = CIFAR-10, fake = Stable Diffusion 1.4; 100k train / 20k test, 32×32) | Kaggle `birdy654/cifake-real-and-ai-generated-synthetic-images` |
| Main multi-generator set | Unbiased Tiny GenImage (all images re-encoded to JPEG q96, size-filtered) | Kaggle `cartografia/unbiased-tiny-genimage` |
| Bias experiment only | Tiny GenImage, original (fake = PNG, real = JPEG) | Kaggle `yangsangtai/tiny-genimage` |

If disk or time is limited, subsample GenImage per generator (keep classes balanced) and document it.

### Task 2 – Forgery localization (pixel-level segmentation)

| Role | Dataset | Source |
|---|---|---|
| Train / val / test | CASIA v2.0 tampered images + binary masks (5,123 tampered) | Hugging Face `KhangTruong/Casia-v2.0-Fake`; corrected masks also at github.com/SunnyHaze/CASIA2.0-Corrected-Groundtruth |
| Authentic images (for image-level AUC) | CASIA v2.0 authentic set | e.g. Kaggle `sagnikkayalcse52/casia-spicing-detection-localization` (verify contents) |
| Cross-dataset test (AI inpainting) | CocoGlide (512 GLIDE-inpainted COCO images + masks; real images use all-zero masks) | Hugging Face `nebula/CocoGlide` |

Split CASIA into train/val/test (e.g. 70/15/15) with a fixed seed. **Check for duplicate authentic images and
make sure no source image leaks across splits.**

---

## 3. Phase-by-phase plan

Complete the phases in order. At the end of each phase, update `PROGRESS.md` and commit.

### Phase 1 – Setup
- Create the repo structure, virtual env, `requirements.txt` (PyTorch, torchvision, timm, transformers,
  open_clip_torch or transformers CLIP, segmentation_models_pytorch, albumentations, scikit-learn, pandas,
  matplotlib, seaborn, scipy, opencv-python, fastapi, uvicorn, gradio, onnx, onnxruntime, python-pptx, mlflow).
- Write `scripts/download_data.sh`, download everything, and print a summary of what landed on disk.

### Phase 2 – EDA (`notebooks/01_eda.ipynb`, figures saved to `results/eda/`)
The rubric asks for record counts, missing values, schema, charts, histograms, samples, and outliers. Produce:
- A schema table per dataset (file path, label, generator/source, mask path, width, height, file format, JPEG quality).
- Record counts per class / generator / split (bar charts).
- Missing / corrupted files and missing masks (table; try opening every file).
- Resolution distribution (scatter of width vs height, real vs fake).
- **File format and estimated JPEG quality distribution, original vs unbiased GenImage.** This motivates the bias experiment.
- Per-channel RGB histograms and violin plots of brightness/saturation, real vs fake.
- **Average log-magnitude FFT spectrum, real vs fake** (per generator where possible), shown side by side.
- Sample grids: real vs fake; tampered image / mask / overlay triplets for CASIA and CocoGlide.
- Mask-area-ratio histogram for CASIA and CocoGlide (motivates the loss choice in Task 2).
- Outliers: extreme sizes, near-empty or near-full masks, duplicate images (perceptual hash).
- Write 2–4 sentences of interpretation under every figure.

### Phase 3 – Task 1: classification (champion vs challenger)
Models:
- **Model A (CNN):** ResNet-50 (or EfficientNet-B0 if compute is tight), ImageNet-pretrained, fully fine-tuned.
- **Model B (foundation-model features):** frozen CLIP ViT-B/16 (ViT-L/14 if the GPU allows) + linear head,
  following the UnivFD idea (Ojha et al., CVPR 2023). Cache features to disk so the head trains in seconds.
  Note: CIFAKE is 32×32 and must be upsampled for CLIP; discuss how that affects results.
- **Model C (custom, bonus):** a dual-branch network written from scratch: one branch on RGB, one on the
  log-magnitude FFT (or high-pass residual), fused before the classifier.

Experiments (save every result to `results/task1/`):
1. In-distribution performance on CIFAKE and on Unbiased Tiny GenImage: accuracy, precision, recall, F1,
   ROC-AUC, confusion matrix, ROC curves on one plot for all models.
2. **Cross-generator generalization matrix:** train on one generator (e.g. SD v1.4), test on each other
   generator; plot as a heatmap per model.
3. **Robustness:** accuracy vs JPEG quality (100→50), downscaling, and Gaussian blur; one line plot per model.
4. **Bias experiment:** train Model A on the original Tiny GenImage vs the unbiased version, evaluate both on
   real images re-compressed at different JPEG qualities. Show the shortcut learning clearly.
5. **Explainability:** implement Grad-CAM yourself in `src/explain/gradcam.py` (no grad-cam library), and show
   heatmaps for correct and incorrect predictions.
6. **Optional extension:** source attribution (multi-class: which generator made the image), if time allows.

### Phase 4 – Task 2: segmentation (champion vs challenger)
Models:
- **Model A:** U-Net with ResNet-34 encoder (`segmentation_models_pytorch`).
- **Model B:** SegFormer-B2 (Hugging Face `transformers`, encoder `nvidia/mit-b2`), decoder trained for 1 class.
- **Custom bonus components:**
  - An SRM noise-residual filter layer (fixed high-pass kernels) written from scratch, concatenated to the RGB
    input. Run an ablation with vs without SRM for at least one model.
  - A custom combined Dice + Focal loss in `src/losses.py`, compared against plain BCE.
  - Implement pixel-F1, IoU, and pixel-AUC in `src/metrics.py`; unit-test them against scikit-learn on random arrays.

Experiments (save to `results/task2/`):
1. CASIA test set: pixel-F1, IoU, pixel-AUC, plus image-level AUC (score = max of predicted mask, using authentic
   images as negatives).
2. **Cross-dataset:** apply the CASIA-trained models to CocoGlide with no fine-tuning. Discuss why traditional
   splicing training does or does not transfer to diffusion inpainting.
3. Loss ablation (BCE vs Dice+Focal) and SRM ablation.
4. Qualitative grid: image / ground truth / Model A / Model B, including failure cases.
5. Performance vs mask-area bucket (small / medium / large tampered regions).

### Phase 5 – Model operations (`deploy/` and `docs/MLOPS.md`)
- Export the champion model of each task to ONNX and verify the outputs match PyTorch within tolerance.
- `deploy/app.py`: FastAPI endpoint `/analyze` that takes an image and returns the fake probability, and when the
  image is predicted fake (or a flag is set) a base64 heatmap overlay from the segmentation model.
- `deploy/demo_gradio.py`: simple UI for the live presentation demo.
- `deploy/Dockerfile` that runs the API with onnxruntime on CPU.
- Measure and report latency per image (CPU, and GPU if available) and model size.
- `docs/MLOPS.md` (also summarized in the report):
  - Architecture diagram (Mermaid): client → API gateway → classifier → segmenter → response; model registry;
    monitoring; retraining pipeline.
  - Maintenance plan: the main risk is **new generators** appearing over time. Describe a temporal evaluation
    protocol (inspired by AI-GenBench), monitoring of score distributions and drift, a periodic collection of new
    generator samples, retraining triggers, MLflow model registry, and champion–challenger shadow deployment
    before promotion.
  - Parameter-update process: who/what triggers retraining, validation gates, rollback plan.

### Phase 6 – Final report (`docs/report.md`, then convert to `.docx` and `.pdf` with pandoc if available)
Follow the rubric exactly. Include a title page with **author names** and a **table of contents**.
1. **Abstract (5 pts):** problem, approach, key results (numbers from `results/`).
2. **Exploratory Data Analysis (15 pts):** schema, counts, missing values, the EDA figures with interpretation.
3. **Model Training and Evaluation (40 pts):** for each task, the algorithms, their pros and cons with respect to
   this data, training setup, full metric tables, comparison plots, error analysis, and which model is champion
   and why. Clearly flag the custom code written for bonus points.
4. **Model Operations (10 pts):** deployment architecture, maintenance plan, parameter-update process.
5. **Conclusion (10 pts):** findings, limitations (dataset bias, old generators, small CocoGlide), future work,
   and references and resources for interested readers.
6. **References:** datasets, papers, and every reused code source.
Embed figures from `results/`. Keep the report self-contained and readable by someone who has not seen the code.

### Phase 7 – Presentation (`slides/presentation.pptx`, generated with python-pptx)
- 15 minutes total, split into 3 (or 4) sections of roughly equal length so each team member presents one part:
  (1) problem, data, EDA, bias finding; (2) Task 1 models and results; (3) Task 2 models, results, deployment demo.
- About 14–18 slides, one key idea per slide, large figures, minimal text.
- Put a speaker script in each slide's notes and label which member presents which section.

### Phase 8 – Final check
Create `docs/SUBMISSION_CHECKLIST.md` that maps every rubric item to the file/section that satisfies it, and
confirm each one. Run `scripts/run_all.sh` on a smoke-test config from a clean environment to confirm it works.
Then give me a short summary: what was done, final headline metrics, anything skipped or substituted, and what
the team should review before submitting.

---

