# PROGRESS – Seeing Is Not Believing

_Last updated: 2026-11-30 (Phase 5 done except the untested Docker build)_

## Status
| Phase | State |
|---|---|
| 0. Hardware check + plan | ✅ done |
| 1. Setup + data download | ✅ done (Colab run 2026-11-30, L4) |
| 2. EDA | ✅ done (Colab run 2026-11-30, bundle 75152d7) |
| 3. Task 1 classification | ✅ done (Colab run 2026-11-30, L4, bundle 9c530ed); results in `results/task1/`, interpretations in notebook 02 |
| 4. Task 2 segmentation | ✅ done (Colab run 2026-11-30, **T4**, bundles 8670ff5 + d72259b); `results/task2/`, interpretations in notebook 03 |
| 5. Model operations | ✅ done: export, API, Gradio demo, `docs/MLOPS.md`; real models checked locally vs Colab (`results/deploy/local_check.json`). Docker build untested (no Docker locally) |
| 6. Report | not started |
| 7. Slides | not started |
| 8. Final check | not started |

**Running:** nothing.
**Next:** GitHub repo (user creates it) + Colab-from-GitHub workflow; optional notebook 04 (Task 1 models on real
photos from other sources); report (Phase 6); slides (Phase 7). Real ONNX models are in `checkpoints/onnx/` (local,
git-ignored, copied from Drive).

## Phase 5 (local part) log (2026-11-30)
- `deploy/inference.py`: ONNX-only inference (onnxruntime + numpy + Pillow, no PyTorch). Preprocessing read from each
  model's `.json`, re-implemented in numpy and unit-tested against the PyTorch evaluation pipeline. EXIF rotation
  applied. Segmenter map resized back to the original size; red heatmap overlay.
- `deploy/app.py`: FastAPI `GET /health`, `POST /analyze` (multipart `file`; `threshold` default 0.5;
  `segment=auto|always|never`, auto = segment only when predicted AI-generated); 400 for non-images, 413 > 20 MB.
- `deploy/demo_gradio.py`: same `Detector` in-process; threshold slider, "always localize" box.
- `deploy/Dockerfile` (python:3.11-slim, `requirements-deploy.txt`, non-root, health check, models mounted at
  /models) + `.dockerignore`. **Not built: Docker is not installed locally** (known issue 7).
- `tests/test_deploy.py` (8 tests, tiny models exported on the fly): preprocessing = PyTorch, ONNX = PyTorch,
  API contract. 25 tests pass in total. Checked by hand: uvicorn + curl and Gradio + gradio_client on the smoke ONNX
  models (random weights, so the numbers are meaningless; only the plumbing is tested).
- Real models (from Drive) in `checkpoints/onnx/`. `deploy/verify_local.py`: on the local sample images that are in
  the Colab test sets, ONNX on this Mac vs Colab PyTorch – classifier max diff 5.7e-4 (22 images, same decisions),
  segmenter img_score max diff 0.009 / flagged area 0.001 (70 images); latency all cores 1.0 s + 1.3 s, 1 thread
  2.6 s + 3.1 s. Gradio demo checked with the real models (GenImage fake → 1.000; CASIA copy-move and CocoGlide
  heatmaps on the right regions).
- Bug found: `task1.onnx.data` (9.8 MB) was left over from C's failed dynamo export and counted in B_l14's size
  (summary 1,226 MB, true 1,216 MB). `export()` now deletes stale files first and size counts only referenced external
  data; corrected in notebook 03 and MLOPS.md (the Colab summary file itself is left as produced).
- `docs/MLOPS.md`: deployed models + measured cost, Mermaid architecture, maintenance plan grounded in our results
  (threshold drift across generators, real-photo false alarms, inpainting gap), AI-GenBench-style temporal
  evaluation, monitoring table, retraining triggers, validation gates (incl. the ONNX parity gate that rejected C),
  MLflow registry, shadow deployment, rollback.

## Phase 4 + 5 (Colab part) results (2026-11-30)
- Runtime was a **Tesla T4** (15 GB), not an L4: the first attempt crashed with CUDA OOM at SegFormer step 0 (A_unet had
  finished). Fix d72259b: on GPUs < 20 GB SegFormer trains 2 × 8 images with gradient accumulation (same optimiser
  batch 16; decode-head BatchNorm sees 8). Recorded in run_info.json (`micro_batch`, `grad_accum_steps`).
- CASIA test F1 / IoU / pooled pixel-AUC / image-AUC: A_unet 0.552 / 0.504 / 0.935 / 0.959; **B_segformer 0.693 /
  0.637 / 0.965 / 0.954** (champion). Without shared donors: 0.488 / 0.643 – `f1_by_type.csv` (added to
  `src/report_task2.py`) shows this is mostly copy-move being harder (A 0.455, B 0.616); within splices a donor seen
  in training adds ≈ +0.09–0.11 F1.
- CocoGlide (no fine-tuning): F1 0.055 (A) / 0.155 (B), image-AUC ≈ 0.5 → splicing training does not transfer to
  diffusion inpainting. SRM ablation: worse on CASIA (0.413) but best U-Net on CocoGlide (0.191). BCE ≈ Dice+Focal
  (0.561 vs 0.552), also on small regions → expected loss benefit not observed.
- All U-Net runs had their best epoch = last epoch (25) → probably under-trained (T4 time); SegFormer plateaued.
- Phase 5: Task 1 rule champion C_genimage **failed ONNX parity** (1.48e-3 > tol 1e-3, dynamo exporter, FFT branch) →
  fallback B_l14_genimage deployed (parity 3.6e-7; head refit = Phase 3 preds to 1.5e-14). Task 2: B_segformer
  (parity 5.1e-6). ORT CPU 1 thread: CLIP-L/14 1.93 s, 1,216 MB (summary says 1,226: it counted a stale 9.8 MB `task1.onnx.data` from C's failed export – export code fixed); SegFormer 1.66 s, 110 MB; C 0.10 s, 10 MB.
- Local check: `src.report_task2` re-run on the saved predictions reproduces metrics_main / ablation / area_buckets
  (max diff 1e-16); the qualitative grid needs the images (Colab only, `--no-qualitative` locally).

## Phase 4 + 5 (Colab part) log (2026-11-29)
User asked for Phases 4 and 5 in one notebook so it can run overnight → `notebooks/03_task2_and_deploy.ipynb`.
**Design (configs/task2.yaml)**
- Splits (`src/data/splits_task2.py`): linking tampered images to BOTH CASIA sources chains 59 % of tampered images
  into one connected group (checked on the full file list), so a pure source split is impossible. Instead: group =
  tampered image + its host image (source with the same size) + identical pHash (union-find), 70/15/15 group split;
  val/test images whose donor image is in train are flagged `donor_in_train` and F1 is also reported without them.
  Masks > 90 % of the image (4) excluded. CocoGlide = cross-dataset test only.
- Masks: resized to image size if mismatched (nearest), binarised at 127; authentic = all-zero mask.
- Training: 512×512 resize, h-flip; tampered + 0.5× as many authentic images; AdamW + warm-up/cosine, AMP,
  per-epoch resume, best epoch by val pixel-F1. Runs: A_unet (U-Net R34, Dice+Focal, 25 ep), B_segformer
  (SegFormer-B2, Dice+Focal, 20 ep), A_unet_bce (loss ablation), A_unet_srm (SRM ablation).
- Evaluation at original resolution: per-image F1 / IoU (thr 0.5), exact pixel-AUC per image, pooled pixel-AUC
  (histogram, 10k bins), image-AUC (max of map, authentic as negatives); area buckets <2 %, 2–10 %, >10 %.
- Own code: `src/metrics.py` pixel metrics (tests vs sklearn), `src/losses.py` Dice+Focal, `src/models/srm.py`.
- Phase 5 (`deploy/export_onnx.py`): champion rule fixed in advance (Task 1: best unb_test AUC of A/B_l14/C
  all-generator models; Task 2: best CASIA test F1 of A_unet/B_segformer); ONNX export (TorchScript exporter,
  dynamo fallback – needed for the FFT branch of Model C), parity vs PyTorch on 8 images (tol 1e-3), latency
  (ORT CPU, PyTorch CPU / GPU fp32 / fp16), size. CLIP head refitted from cached features and folded into a Linear;
  refit checked against the Phase 3 predictions.
**Smoke test**: notebook 03 executed locally: 0 errors, 17 unit tests pass, all 4 runs trained/evaluated, report
figures, ONNX export of both champions; separately all 5 candidates (A, B-CLIP, C, U-Net, SegFormer) exported with
parity diff < 4e-5. Pretrained `nvidia/mit-b2` + `resnet34` load checked (only the decoder is newly initialised).

## Phase 3 log (2026-11-30)
**Design (configs/task1.yaml)**
- Splits (`src/data/splits_task1.py`): CIFAKE official train/test + 10 % val, test rows flagged `dup_in_train`;
  Unbiased GenImage 70/15/15 group split by pHash per generator and for the real pool; original GenImage SD1.5
  (bias experiment) train → 90/10, official val → test after removing images < 224 px and pHash overlaps with
  either bias training set.
- Pipeline: native-resolution 224 crops (random for train, centre for eval); short side < 224 is up-scaled first
  (BigGAN 128 px only – caveat for BigGAN numbers). CIFAKE resized 32→224 for A/B; C uses native 32×32.
- Model A ResNet-50 (timm, ImageNet), AdamW 1e-4, cosine, AMP, class-balanced BCE; Model B CLIP ViT-L/14 (main) and
  ViT-B/16 + standardised logistic regression, C chosen on val; Model C dual-branch RGB + log-FFT from scratch,
  plus RGB-only / FFT-only ablations.
- Runs: A_cifake, A_genimage, A_sd15, A_orig_sd15, C_cifake, C_genimage, C_sd15, C_genimage_rgb, C_genimage_fft;
  CLIP heads: cifake, genimage, 7 single-generator heads (full cross-generator matrix), 8-class attribution.
- Robustness: JPEG 100→50, down-scale 0.75/0.5/0.25, blur σ 0.5–3 on the unbiased test set (A, B, C all-generator
  models). Bias: A_orig_sd15 vs A_sd15 on the original SD1.5 test images, all re-saved as JPEG q100→50.
- Spec substitution: cross-generator training generator = SD1.5 (no SD v1.4 in either GenImage version).
**Code**: `src/utils.py`, `src/data/{splits_task1,transforms,datasets}.py`, `src/models/{cls_models,dual_branch}.py`,
`src/train_cls.py` (resumable per epoch), `src/eval_cls.py`, `src/clip_probe.py`, `src/explain/gradcam.py` (own
Grad-CAM, tensor hooks), `src/metrics.py`, `src/report_task1.py` (all tables/figures from saved predictions only),
`tests/test_task1_components.py` (Grad-CAM vs manual formula + channel test, model shapes, pipeline).
**Colab run (2026-11-30)**: completed, 0 errors (the first attempt had disconnected, known issue 9; the
re-run resumed from the cached steps). Executed notebook: `notebooks/02_task1_results.ipynb` (run with bundle 9c530ed,
i.e. without the Drive-logging change of dbf96cd, which only affects logging).
**Results** (`results/task1/`, downloaded from Drive; `src.report_task1` re-run locally on the saved predictions
reproduces summary.json and all CSVs byte for byte). Interpretations are in notebook 02. Key points:
- Unbiased GenImage is near the ceiling for every model (test AUC 0.998–1.000) and so is the cross-generator
  matrix (train on one generator, AUC ≥ 0.92 on every other one; most cells 0.99–1.00). Checked for leakage: the
  split is a pHash-group split and the shared real pool is split once, so no image is in both train and test.
  More likely cause: all real images come from ONE pipeline (ImageNet JPEG → size filter → JPEG q96), so a
  model can learn "what this real pool looks like" and call everything else fake – that transfers across
  generators for free. Evidence in our own results: A_sd15 (trained on unbiased SD1.5) tested on the original
  SD1.5 images (other real pipeline) drops to balanced accuracy 0.82, and after re-saving those as JPEG (any
  quality) its real-image accuracy falls to 0.38–0.66 while fakes stay ~0.99. Report must present the GenImage
  numbers as an upper bound for this dataset, not as real-world performance (→ known issue 10).
- Cross-generator: AUC stays ≥ 0.92 but fake recall at threshold 0.5 can collapse (CLIP L/14 trained on BigGAN finds
  0.3 % of SD1.5 fakes) → ranking transfers, threshold does not.
- Robustness: blur σ ≥ 1 and 0.25× down-scaling push all models close to chance, mostly by calling REAL images
  fake (supports the real-pipeline shortcut); JPEG re-compression hurts C most, A is the most robust.
- C's FFT branch adds nothing on GenImage (RGB-only ablation has the same confusion matrix); CIFAKE dedup changes
  no metric by > 0.001; CLIP 8-class attribution 87.5 % (errors within model families, e.g. SD1.5 ↔ Wukong).
- Original-GenImage bias confirmed: A_orig_sd15 detects 98.8 % of PNG fakes but only 28 % once they are saved as JPEG q50.
**Smoke test**: every run trained 1 epoch on ≤200 sample images, all eval sets / perturbations, CLIP probe with a
tiny random CLIP, Grad-CAM, report; notebook 02 executed locally: 0 errors, 10 figures. Resume + skip verified.

## Phase 2 log (2026-11-30)
- `src/data/jpeg_quality.py`: own JPEG quality estimator (match file quantization tables to IJG-scaled Annex K
  tables); `tests/test_jpeg_quality.py` recovers Pillow's quality exactly for q = 10…100.
- `src/data/build_index.py`: opens + fully decodes every file once (readable, size, format, JPEG quality, pHash,
  brightness, saturation, mean RGB; masks: exists, readable, size, grey levels, area) → `features/index/*.parquet`
  on Drive, reused for the splits in Phases 3–4. CASIA source ids parsed from file names.
- `src/eda.py` + `notebooks/01_eda.ipynb`: schema/missing, counts, integrity, resolution, format + JPEG quality
  (original vs unbiased), RGB histograms, brightness/saturation violins, FFT spectra per generator (+ difference to
  real), sample grids, CASIA/CocoGlide triplets, mask-area histogram, outliers (sizes, mask extremes, pHash
  duplicates incl. cross-label / cross-split / cross-dataset), CASIA source reuse + HF-vs-Kaggle mask comparison.
- Smoke test: notebook executed locally on the sample data, 0 errors, 15 figures.
- Colab run (bundle 75152d7): 17/17 cells, 0 errors; index of 191,966 images in ~20 min, **0 unreadable files**.
  Executed notebook (with outputs) saved as `notebooks/01_eda.ipynb`; all figures/tables in `results/eda/`.
- Interpretations (2–4 sentences per figure) written from `results/eda/eda_stats.json` + the figures, inserted into
  the notebook and copied to `results/eda/interpretations.md` (for the report).

**Findings that change the plan (details in `results/eda/interpretations.md`)**
1. Original Tiny GenImage: fake = 100 % PNG, real = 100 % JPEG → the bias experiment will show it clearly.
2. **Size shortcut in both GenImage versions:** every generator has one fixed size (128/256/512/1024 px); unbiased
   real images are 450–500 px. → Phase 3 uses fixed-size crops at native resolution, never whole-image resize, and
   the report names size as a remaining bias of the "unbiased" set.
3. Unbiased GenImage: 5,828 real vs 17,500 fake (one shared real pool) → balanced sampling, split real pool once.
4. CIFAKE: 381 pHash duplicate groups cross the official train/test split (same label) → report test results also
   on a de-duplicated test set.
5. CASIA: 5,123 tampered from 1,964 sources (one used 44×), 533 pHash groups mix Au and Tp, 53 groups cross the HF
   split → group split by connected source images + pHash; HF split not used. 17 masks wrong size, 12 non-binary,
   4 near-full masks look inverted → resize (nearest), binarise, inspect.
6. CASIA mask area median 3.1 % (61.5 % < 5 %) → Dice + Focal; CocoGlide median 16 % → domain shift.
7. 693 real images are in both GenImage versions → bias-experiment test reals must be in neither training set.
8. pHash Hamming-0 matches include false positives on flat/dark images → duplicates are candidates, not proof.


## Phase 1 log (2026-11-29)
**Done**
- Repo structure, git, `.gitignore` (data/, checkpoints/, .venv/, features/, credentials, results_smoke/).
- Local `.venv` (1.6 GB, CPU/MPS) for smoke tests; pinned `requirements.txt`; `requirements-colab.txt`.
- `src/data/kaggle_remote.py`: reads Kaggle zip listings / single files over HTTP range requests (no full download).
- `src/data/download.py` + `scripts/download_data.sh {full|smoke}`: same `data/raw/` layout in both modes.
- `src/data/summarize_data.py` (counts / sizes / extensions → `results/data_summary/`),
  `src/data/check_download.py` (compares full download with expected counts).
- `src/benchmark_gpu.py`: train / inference throughput of all 6 planned models → `results/env/benchmark.json`.
- `scripts/make_colab_bundle.sh`, `scripts/colab_bootstrap.sh`, `notebooks/00_colab_setup_download.ipynb`.
- Smoke test: notebook 00 executed end-to-end locally (download 54–400 files per dataset, summary, benchmark on MPS).
  Smoke outputs go to `results_smoke/` (git-ignored) so they can never be mistaken for real results.

**Colab run of notebook 00 (2026-11-30, bundle commit 7f0ce46, NVIDIA L4 24 GB, torch 2.14.1+cu130, Python 3.13)**
- Full download complete: `results/data_summary/download_check.json` → all 47 folders match the expected counts.
- First run failed only in the count check (`.JPEG` vs `*.jpeg` on case-sensitive Linux); fixed, re-run passed.
- Benchmark → `results/env/benchmark.json`; decisions in `configs/compute.yaml` (ResNet-50 stays, CLIP ViT-L/14
  affordable → main Model B, both seg models at 512 px; SegFormer-B2 bs16 uses 14.9 GB → T4 needs bs 8 + accum 2).
- Colab versions differ slightly from local (torch 2.14.1 vs 2.15.0, transformers 5.22.1 vs 5.24.1, Python 3.13 vs 3.11);
  recorded in `results/env/pip_freeze_00.txt`.

**Verified dataset facts (remote listings, 2026-11-29)**
| Dataset | What is actually there |
|---|---|
| CIFAKE | `{train,test}/{REAL,FAKE}/*.jpg`, 50k/50k + 10k/10k, 32×32 |
| Unbiased Tiny GenImage | 7 generator folders × 2,500 JPEG (ADM, BigGAN, Midjourney, VQDM, glide, stable_diffusion_v_1_5, wukong) + `Nature/` 5,828 real JPEG + `nature_metadata.csv` (all quality 96). No train/val split → we make one. Image sizes differ by generator (BigGAN 128², ADM/VQDM/GLIDE 256², SD/Wukong 512², Midjourney 1024², real ≈500×500) → **size is a possible shortcut; preprocessing must handle it (Phase 3).** |
| Tiny GenImage original | 7 generators (same list, `sdv5` = SD v1.5), each `train/{ai,nature}` 2,000 + `val/{ai,nature}` 500; **ai = PNG, nature = JPEG** (the format bias). |
| **No SD v1.4** in either Tiny GenImage version | Substitution: train cross-generator models on **SD v1.5** (recorded in `configs/data.yaml`). |
| CASIA tampered (HF) | 5,123 rows (HF train 4,354 + validation 769), original JPEG/TIFF bytes + original filenames (`Tp_D_..._<src1>_<src2>_<id>`) + `_gt.png` masks. Filenames allow the source-image group split. |
| CASIA Kaggle | `New folder/IMAGE/{Au 7,491, Tp 5,123}` + `MASK/{Au,Tp}`, everything converted to PNG. We use `Au` as authentic negatives. |
| CocoGlide (HF) | 1,024 rows: 512 fake (with masks) + 512 real (no mask). |


---

## Workflow decision (2026-11-29): train on Google Colab Pro, write code locally
The local Mac (M2, 8 GB unified memory, ~9 GB free disk) cannot hold the datasets or train the models in reasonable
time. The user has **Colab Pro** and enough Google Drive space, and will **upload code manually**.

| Where | What |
|---|---|
| **Local Mac** (`.venv/`, CPU-only, minimal) | Write all code; **smoke-test every script on ~200 images / 1 epoch** with tiny data subsets and `pretrained: false` configs; write report, slides, docs; later run the ONNX/FastAPI demo on CPU. |
| **Colab Pro** (GPU) | Full downloads into `/content/data` (ephemeral, re-downloaded each session from Kaggle/HF), full training and evaluation. |
| **Google Drive** `MyDrive/fake-image-project/` | `colab_bundle.zip` (code uploaded by the user), plus persistent outputs: `checkpoints/`, cached CLIP features, `results/`, `logs/`. |

**Round trip per phase**
1. Locally: `bash scripts/make_colab_bundle.sh` → `dist/colab_bundle.zip` (code + configs + notebooks only, stamped
   with git commit hash).
2. User uploads it to `MyDrive/fake-image-project/` (choose *Replace* if Drive asks), opens the phase notebook in
   Colab, runs all cells.
3. User downloads `MyDrive/fake-image-project/results/` and drops it into the local `results/`.
   **The report only uses numbers from these files.** If code errors, the user pastes the traceback.

**Kaggle credentials in Colab:** the user has a Colab Secret named `Kaggle_API` (content of
`~/.kaggle/access_token`). The notebook writes it to `~/.kaggle/access_token` with mode 600 and never prints it.

**Package versions:** local `requirements.txt` is fully pinned. Colab uses its preinstalled torch / torchvision /
transformers (reinstalling them is slow and can break CUDA); missing packages come from `requirements-colab.txt`
(pinned). Each Colab notebook saves `pip freeze` + GPU name to `results/env/` so the exact versions are recorded.

## Hardware
| Item | Value |
|---|---|
| Local | Apple M2, 8 GB unified memory, 9.3 GB free disk, Python 3.11.4, no Docker/pandoc |
| Training | Colab Pro GPU (T4 16 GB / L4 24 GB / A100 40 GB depending on availability). Default configs target **L4/T4**; throughput benchmark in notebook 00 records what we actually got. |

## Plan (scaled to Colab Pro)

### Data
- **CIFAKE:** full dataset (100k train / 20k test). Train on a balanced subset if epochs are slow (decided after benchmark).
- **Unbiased Tiny GenImage (2.5 GB):** full download. Use all generators present (verify list), balanced real/fake,
  split 70/15/15 with seed 42.
- **Tiny GenImage original (8.35 GB):** full download on Colab disk, used only for the bias experiment (SD v1.4 subset).
- **CASIA v2.0 tampered (HF, 5,123 + masks)** + **authentic** set from Kaggle (contents to verify). Group split
  70/15/15 by source image after perceptual-hash dedup.
- **CocoGlide (512):** full.
- Files are never re-encoded on disk (JPEG artifacts are what the bias experiment measures).

### Models
| Task | Model | Setting |
|---|---|---|
| T1 | A: ResNet-50, ImageNet-pretrained, full fine-tune | 224 px (CIFAKE upsampled 32→224, or 128 if slow), AMP |
| T1 | B: frozen CLIP ViT-B/16 + linear head (UnivFD) | Features cached to Drive; **ViT-L/14 also if benchmark shows it's affordable** |
| T1 | C: custom dual-branch RGB + log-FFT CNN (from scratch) | 128–224 px |
| T2 | A: U-Net ResNet-34 (smp) | 512 px (CASIA images are ~384×256 to 800×600), AMP |
| T2 | B: SegFormer-B2 (`nvidia/mit-b2`) | 512 px |
| T2 | Custom: SRM input layer, Dice+Focal loss, own metrics with sklearn unit tests | Ablations on U-Net |

### Experiments
As in `docs/PROJECT_SPEC.md` §3 (Phase 3: in-distribution, cross-generator matrix, robustness, bias, Grad-CAM,
optional source attribution; Phase 4: CASIA test, CocoGlide cross-dataset, loss + SRM ablations, qualitative grid,
mask-area buckets). Full cross-generator matrix for all three models.

### Notebooks (each runs top-to-bottom in Colab, calling `src/` scripts)
| Notebook | Purpose |
|---|---|
| `00_colab_setup_download.ipynb` | Mount Drive, unpack bundle, install, Kaggle auth, download all data, layout summary, GPU throughput benchmark |
| `01_eda.ipynb` | EDA figures → `results/eda/` |
| `02_task1_results.ipynb` | Train/eval Task 1 → `results/task1/` |
| `03_task2_results.ipynb` | Train/eval Task 2 → `results/task2/` |
| `04_deploy_export.ipynb` | ONNX export + parity check, Gradio demo with share link |

Long runs save a checkpoint to Drive every epoch so a Colab disconnect can resume.

### Deployment / report
- ONNX export in Colab; FastAPI + onnxruntime runs locally on CPU (small install). Latency on Colab GPU + local CPU.
- Dockerfile written but cannot be built locally (no Docker) → stated in report.
- Report `.docx` via `pypandoc_binary`; PDF route TBD. Slides via `python-pptx`.

## Known issues / risks
1. I (Claude) cannot run Colab or see its output; errors need a pasted traceback. Mitigated by local smoke tests.
2. Colab sessions can disconnect → per-epoch checkpoints on Drive, resumable training.
3. GenImage image size differs strongly by generator and vs. real images → shortcut risk (handle in Phase 3, show in EDA).
4. CASIA authentic images are PNG (converted by the Kaggle uploader) while tampered images are original JPEG/TIFF.
   Pixels are what the models see, so this should not matter, but EDA should confirm JPEG traces look similar.
5. Unbiased GenImage has one shared pool of 5,828 real images for 7 generators → real images must be split once
   (by file) and shared across generators, never reused across train/test.
6. Colab's preinstalled package versions may change; recorded per run in `results/env/`.
7. No Docker / pandoc / LaTeX locally.
8. File extensions are mixed case (GenImage real images end in `.JPEG`). Colab/Linux globbing is case-sensitive,
   macOS is not → **all loaders must match extensions case-insensitively** (bug found and fixed in
   `check_download.py` after the first Colab run; the download itself was complete).
9. First Colab run of notebook 02 (2026-11-29) stopped silently during CLIP ViT-L/14 feature extraction
   (runtime lost, no traceback; cause unknown – disconnect or out-of-RAM). Since then the notebook writes all
   output to `logs/nb02_<time>.log` on Drive, CLIP extraction prints progress + system RAM, and the bootstrap
   records CPU/RAM/disk in `results/env/runtime_02.txt`. Everything already finished is cached, so re-running resumes.
10. Task 1 GenImage metrics are near the ceiling (AUC ≈ 0.999, cross-generator ≈ 0.99). No train/test overlap was
    found; the likely cause is a shortcut tied to the single real-image pipeline of Unbiased GenImage (see
    Phase 3 log). Discuss in the report as a limitation; CIFAKE and the bias experiment give lower, more
    informative numbers.
11. Colab may assign a T4 even when an L4 was intended; notebook 03 now prints GPU memory and warns.
12. Model C's ONNX export differs from PyTorch by 1.5e-3 (probability) with the trained weights (smoke weights: < 4e-5);
    cause not investigated (likely FFT / log-magnitude numerics). C's ONNX file was overwritten by the fallback.

## Commit hashes before / after the history rewrite (2026-11-30)
The git history was rewritten once (author e-mail and commit-message trailers only; every file tree is identical).
Commit hashes printed in older notebook outputs and `results/env/runtime_*.txt` (e.g. "bundle 9c530ed") are the
old hashes; this table maps them to the commits in the current history.

| old | new | commit |
|---|---|---|
| 5a0fab7 | 91b7293 | Phase 1: repo setup, data download pipeline, Colab notebook 00, GPU be |
| 132a161 | 3738ec8 | Fix make_colab_bundle.sh exit on clean tree |
| ba9ad03 | 440a14e | Notebook 00: clearer message when the bundle zip is missing |
| 7f0ce46 | fcef8cf | check_download: match file extensions case-insensitively (.JPEG on Lin |
| a6ab001 | ebf4558 | Accept Colab secret name Kaggle_API for the Kaggle token |
| 96886d5 | d33891b | Phase 1 done: Colab download check + L4 benchmark results, compute con |
| f2126b5 | a85339c | Phase 2: file index (opens every file), JPEG quality estimator + test, |
| 75152d7 | b09f2a1 | Include tests/ in the Colab bundle |
| 8a219e1 | ad704df | Phase 2 done: Colab EDA results, executed notebook with interpretation |
| 9c530ed | 3369947 | Phase 3 code: Task 1 splits, Models A/B/C, training/eval, CLIP probe,  |
| 311c381 | a2f0b64 | CLIP probe: print extraction / head-fitting progress; read splits CSV  |
| dbf96cd | a387c3c | Notebook 02: log all output to Drive, report RAM during CLIP extractio |
| 8670ff5 | 7c09a7e | Phase 4 + 5 code: Task 2 splits, U-Net/SegFormer, SRM layer, Dice+Foca |
| 1965efb | 3c4cdaf | Phase 3 Colab run: executed notebook 02, first read of results in PROG |
| ee23454 | 1cb5642 | Phase 3 done: Task 1 results from Colab, interpretations in notebook 0 |
| d72259b | 3f5b3de | Task 2: micro-batching with gradient accumulation on GPUs < 20 GB (Seg |
| a0e8084 | 2101f96 | Phase 4 done: Task 2 results (T4), Phase 5 ONNX export results, interp |
| 277d080 | a2a03bc | Phase 5 local part: ONNX inference module, FastAPI /analyze, Gradio de |
| bb314db | bd68b32 | Phase 5: real ONNX models checked locally against Colab predictions; f |
| 568fa43 | c575990 | README: guide for teammates (where code, results, models and data are) |
