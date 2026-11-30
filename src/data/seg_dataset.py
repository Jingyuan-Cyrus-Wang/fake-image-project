"""PyTorch dataset for Task 2 (image + binary tampering mask), over rows of features/splits/task2_splits.csv.

Mask clean-up found necessary in the EDA: masks whose size differs from the image are resized to the image size
(nearest neighbour), and every mask is binarised at grey level 127. Authentic / real images get an all-zero mask.
The network sees image and mask resized to img_size x img_size; evaluation is done at the original resolution
(src/eval_seg.py up-samples the predicted map back).
"""
import os

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD


def load_mask(root, mask_path, size_wh):
    """Binary mask (H, W) bool at the image size (width, height). None / NaN path -> all zeros."""
    w, h = size_wh
    if not isinstance(mask_path, str) or not mask_path:
        return np.zeros((h, w), dtype=bool)
    with Image.open(os.path.join(root, mask_path)) as m:
        m = m.convert("L")
        if m.size != (w, h):
            m = m.resize((w, h), Image.NEAREST)
        return np.asarray(m) > 127


class SegTable(Dataset):
    def __init__(self, df, root, size, train):
        self.root, self.size, self.train = root, size, train
        self.paths = df.path.tolist()
        self.masks = df.mask_path.tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.root, self.paths[i])) as im:
            img = im.convert("RGB")
        mask = Image.fromarray(load_mask(self.root, self.masks[i], img.size).astype(np.uint8) * 255)
        img = img.resize((self.size, self.size), Image.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.NEAREST)
        if self.train and torch.rand(1).item() < 0.5:  # the only augmentation: horizontal flip
            img, mask = TF.hflip(img), TF.hflip(mask)
        x = TF.normalize(TF.to_tensor(img), IMAGENET_MEAN, IMAGENET_STD)
        y = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32))[None]
        return x, y, i


def make_seg_loader(df, root, size, batch, workers, train):
    return DataLoader(SegTable(df, root, size, train), batch_size=batch, shuffle=train, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=train, persistent_workers=workers > 0)
