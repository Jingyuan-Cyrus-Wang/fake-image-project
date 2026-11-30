"""PyTorch dataset over rows of the split table (paths relative to the data root)."""
import os

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.transforms import build_transform


class ImageTable(Dataset):
    def __init__(self, df, root, transform):
        self.paths = [os.path.join(root, p) for p in df.path]
        self.labels = df.label.astype("float32").values
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), torch.tensor(self.labels[i]), i


def mode_for(df):
    """CIFAKE images are resized, everything else is cropped (see src/data/transforms.py)."""
    return "resize" if (df.dataset == "cifake").all() else "crop"


def make_loader(df, root, train, size, batch, workers, norm="imagenet", variant="none", shuffle=None):
    tf = build_transform(train, size, norm=norm, mode=mode_for(df), variant=variant)
    return DataLoader(ImageTable(df, root, tf), batch_size=batch, shuffle=train if shuffle is None else shuffle,
                      num_workers=workers, pin_memory=torch.cuda.is_available(), drop_last=train,
                      persistent_workers=workers > 0)
