"""Image pipeline for Task 1 and the perturbations used in the robustness / bias experiments.

Pipeline (GenImage): load RGB -> optional perturbation on the FULL image -> if the short side is below the crop
size, up-scale so it equals the crop size -> crop (random for training, centre for evaluation) at native
resolution -> random horizontal flip (training) -> tensor -> normalise.
No whole-image resize: the EDA showed that each generator has one fixed image size, so resizing the whole
image would let a model learn the resampling pattern instead of generator artefacts.
CIFAKE (all 32x32): resize to the model input size instead of cropping (same for both classes).
"""
import io

import torch
from PIL import Image, ImageFilter
from torchvision import transforms as T
from torchvision.transforms import functional as F

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


# ----------------------------------------------------------------------------- perturbations
def jpeg(img: Image.Image, quality: int) -> Image.Image:
    """Re-compress in memory at the given JPEG quality (standard libjpeg tables, 4:2:0 subsampling)."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def downscale(img: Image.Image, factor: float) -> Image.Image:
    w, h = img.size
    return img.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.BICUBIC, reducing_gap=None)


def blur(img: Image.Image, sigma: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=float(sigma)))


def parse_variant(variant: str):
    """'none' | 'jpeg_70' | 'scale_0.5' | 'blur_2.0'  ->  function(img) -> img"""
    if variant in (None, "", "none"):
        return None
    kind, value = variant.split("_", 1)
    fn = {"jpeg": jpeg, "scale": downscale, "blur": blur}[kind]
    v = float(value)
    return lambda img: fn(img, v)


def variants_from_config(groups: dict):
    """{'jpeg': [100, 90], 'blur': [1.0]} -> ['jpeg_100', 'jpeg_90', 'blur_1.0']"""
    return [f"{kind}_{v}" for kind, values in groups.items() for v in values]


# ----------------------------------------------------------------------------- pipeline
class MinSide:
    """Up-scale (bicubic) so the short side is at least `size`; larger images are left untouched."""

    def __init__(self, size):
        self.size = size

    def __call__(self, img):
        w, h = img.size
        s = min(w, h)
        if s >= self.size:
            return img
        r = self.size / s
        return img.resize((max(self.size, round(w * r)), max(self.size, round(h * r))), Image.BICUBIC)


def build_transform(train: bool, size: int, norm: str = "imagenet", mode: str = "crop", variant: str = "none"):
    """mode='crop' (GenImage) or 'resize' (CIFAKE). norm='imagenet' or 'clip' or 'none'."""
    steps = []
    pert = parse_variant(variant)
    if pert is not None:
        steps.append(T.Lambda(pert))
    if mode == "resize":
        steps.append(T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR, antialias=True))
    else:
        steps += [MinSide(size), T.RandomCrop(size) if train else T.CenterCrop(size)]
    if train:
        steps.append(T.RandomHorizontalFlip())
    steps.append(T.ToTensor())
    if norm == "imagenet":
        steps.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    elif norm == "clip":
        steps.append(T.Normalize(CLIP_MEAN, CLIP_STD))
    return T.Compose(steps)


def denormalize(x: torch.Tensor, norm="imagenet"):
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if norm == "imagenet" else (CLIP_MEAN, CLIP_STD)
    m = torch.tensor(mean, device=x.device).view(-1, 1, 1)
    s = torch.tensor(std, device=x.device).view(-1, 1, 1)
    return (x * s + m).clamp(0, 1)
