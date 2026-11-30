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
- Guillaro et al. *TruFor: Leveraging All-Round Clues for Trustworthy Image Forgery Detection and Localization*, CVPR 2023.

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
| remotezip | https://github.com/gtsystem/python-remotezip | partial zip reads (`src/data/kaggle_remote.py`) |
| kaggle CLI / kagglesdk | https://github.com/Kaggle/kaggle-api | downloads |
