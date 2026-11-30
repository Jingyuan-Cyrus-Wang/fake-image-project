# References

## Datasets
| Dataset | Source | Used for |
|---|---|---|
| CIFAKE (Bird & Lotfi, 2024) | https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images | Task 1 |
| Unbiased Tiny GenImage | https://www.kaggle.com/datasets/cartografia/unbiased-tiny-genimage | Task 1 main set |
| Tiny GenImage (original) | https://www.kaggle.com/datasets/yangsangtai/tiny-genimage | Task 1 bias experiment |
| GenImage (Zhu et al., NeurIPS 2023) – parent benchmark of both Tiny versions | https://github.com/GenImage-Dataset/GenImage | Task 1 |
| CASIA v2.0 tampered + masks (MVSS protocol) | https://huggingface.co/datasets/KhangTruong/Casia-v2.0-Fake | Task 2 |
| CASIA v2.0 authentic images | https://www.kaggle.com/datasets/sagnikkayalcse52/casia-spicing-detection-localization | Task 2 image-level AUC |
| CASIA v2.0 (Dong, Wang & Tan, ChinaSIP 2013) | – | Task 2 |
| CocoGlide (Guillaro et al., TruFor, CVPR 2023) | https://huggingface.co/datasets/nebula/CocoGlide | Task 2 cross-dataset test |

## Papers
- Ojha, Li, Lee. *Towards Universal Fake Image Detectors that Generalize Across Generative Models* (UnivFD), CVPR 2023.
- Dong et al. *MVSS-Net: Multi-View Multi-Scale Supervised Networks for Image Manipulation Detection*, ICCV 2021 / TPAMI 2022.
- He, Zhang, Ren, Sun. *Deep Residual Learning for Image Recognition* (ResNet), CVPR 2016 – Task 1 Model A.
- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021 – Task 1 Model B backbone.
- Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017 – our own implementation in `src/explain/gradcam.py`.
- Durall, Keuper, Keuper. *Watch your Up-Convolution: CNN Based Generative Deep Neural Networks are Failing to Reproduce Spectral Distributions*, CVPR 2020 – motivation for the FFT branch of Model C.
- Zhu et al. *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*, NeurIPS 2023.
- Bird & Lotfi. *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*, IEEE Access 2024.
- Guillaro et al. *TruFor: Leveraging All-Round Clues for Trustworthy Image Forgery Detection and Localization*, CVPR 2023.
- Ronneberger, Fischer, Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015 – Task 2 Model A.
- Xie et al. *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*, NeurIPS 2021 – Task 2 Model B.
- Fridrich & Kodovsky. *Rich Models for Steganalysis of Digital Images*, IEEE TIFS 2012 – the three SRM kernels in `src/models/srm.py`.
- Zhou, Han, Morariu, Davis. *Learning Rich Features for Image Manipulation Detection* (RGB-N), CVPR 2018 – SRM noise stream for manipulation detection.
- Lin, Goyal, Girshick, He, Dollar. *Focal Loss for Dense Object Detection*, ICCV 2017 – focal term of `src/losses.py`.
- Milletari, Navab, Ahmadi. *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation*, 3DV 2016 – soft Dice term of `src/losses.py`.
- Pellegrini et al. *AI-GenBench: A New Ongoing Benchmark for AI-Generated Image Detection*, IJCNN 2025 workshop (Verimedia), https://arxiv.org/abs/2504.20865 – temporal evaluation protocol in `docs/MLOPS.md`.
- Mann & Whitney. *On a Test of Whether one of Two Random Variables is Stochastically Larger than the Other*, Ann. Math. Stat. 1947 – rank formulation of our pixel-AUC (`src/metrics.py`).

## Standards
- ITU-T T.81 / ISO 10918-1 (JPEG), Annex K standard quantization tables, and the IJG libjpeg quality scaling formula –
  basis of our own JPEG quality estimator (`src/data/jpeg_quality.py`, written from scratch).

## Code and libraries
| Library / code | Source | Where used |
|---|---|---|
| PyTorch, torchvision | https://pytorch.org | everywhere |
| timm | https://github.com/huggingface/pytorch-image-models | Task 1 CNNs |
| Hugging Face transformers | https://github.com/huggingface/transformers | CLIP, SegFormer |
| segmentation_models_pytorch | https://github.com/qubvel-org/segmentation_models.pytorch | U-Net |
| ImageHash (pHash) | https://github.com/JohannesBuchner/imagehash | duplicate detection (`src/data/build_index.py`) |
| Pretrained weights: `timm/resnet50.a1_in1k` (timm default), `openai/clip-vit-large-patch14`, `openai/clip-vit-base-patch16` | https://huggingface.co | Task 1 Models A and B |
| remotezip | https://github.com/gtsystem/python-remotezip | partial zip reads (`src/data/kaggle_remote.py`) |
| Pretrained weights: `nvidia/mit-b2` (SegFormer encoder), `smp-hub/resnet34.imagenet` (U-Net encoder) | https://huggingface.co | Task 2 Models A and B |
| ONNX, onnxruntime, onnxscript | https://onnx.ai, https://onnxruntime.ai | Phase 5 export and parity check (`deploy/export_onnx.py`) |
| FastAPI, Uvicorn, python-multipart | https://fastapi.tiangolo.com, https://www.uvicorn.org | `deploy/app.py` |
| Gradio | https://www.gradio.app | `deploy/demo_gradio.py` |
| MLflow (planned registry, not run) | https://mlflow.org | `docs/MLOPS.md` |
| kaggle CLI / kagglesdk | https://github.com/Kaggle/kaggle-api | downloads |
