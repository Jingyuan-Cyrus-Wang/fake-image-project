"""Build one table (index) per dataset with a row per image: label, generator/source, mask path,
and properties measured by OPENING EVERY FILE (readable?, size, format, JPEG quality, perceptual
hash, brightness, saturation, mask area ...).

The index is the backbone of the EDA (Phase 2) and of the train/val/test splits (Phases 3-4).
Output: <out>/<dataset>.parquet   (default out = features/index, which lives on Google Drive in Colab)

  python -m src.data.build_index                  # all datasets
  python -m src.data.build_index --limit 50       # smoke test: first 50 files per group
"""
import argparse
import os
import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.jpeg_quality import estimate_quality

Image.MAX_IMAGE_PIXELS = None  # some files are large; we want to open them, not warn
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

# Common generator names across the two GenImage versions.
GEN_UNBIASED = {"ADM": "ADM", "BigGAN": "BigGAN", "Midjourney": "Midjourney", "VQDM": "VQDM",
                "glide": "GLIDE", "stable_diffusion_v_1_5": "SD1.5", "wukong": "Wukong"}
GEN_TINY = {"imagenet_ai_0508_adm": "ADM", "imagenet_ai_0419_biggan": "BigGAN",
            "imagenet_midjourney": "Midjourney", "imagenet_ai_0419_vqdm": "VQDM",
            "imagenet_glide": "GLIDE", "imagenet_ai_0424_sdv5": "SD1.5", "imagenet_ai_0424_wukong": "Wukong"}


def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXT  # case-insensitive: GenImage uses '.JPEG'


def files_in(folder: Path):
    return sorted(p for p in folder.iterdir() if p.is_file() and is_image(p)) if folder.exists() else []


# ----------------------------------------------------------------------------- listing per dataset
def list_cifake(root):
    rows = []
    for split in ("train", "test"):
        for cls in ("REAL", "FAKE"):
            for p in files_in(root / "cifake" / split / cls):
                rows.append(dict(path=p, label=int(cls == "FAKE"), generator="SD1.4" if cls == "FAKE" else "real",
                                 source="CIFAR-10" if cls == "REAL" else "Stable Diffusion 1.4", orig_split=split))
    return rows


def list_unbiased(root):
    base = root / "unbiased_tiny_genimage"
    rows = [dict(path=p, label=0, generator="real", source="ImageNet", subset="Nature")
            for p in files_in(base / "Nature")]
    for folder, gen in GEN_UNBIASED.items():
        rows += [dict(path=p, label=1, generator=gen, source=gen, subset=gen) for p in files_in(base / folder)]
    return rows


def list_tiny(root):
    rows = []
    for folder, gen in GEN_TINY.items():
        for split in ("train", "val"):
            for cls in ("ai", "nature"):
                for p in files_in(root / "tiny_genimage" / folder / split / cls):
                    fake = cls == "ai"
                    rows.append(dict(path=p, label=int(fake), generator=gen if fake else "real",
                                     source=gen if fake else "ImageNet", subset=gen, orig_split=split))
    return rows


CASIA_SRC = re.compile(r"^([a-z]+)(\d+)$")


def casia_sources(stem: str):
    """Tp_D_CND_M_N_ani00018_sec00096_00138 -> ['Au_ani_00018', 'Au_sec_00096'] (target image, donor image)."""
    out = []
    for tok in stem.split("_")[-3:-1]:
        m = CASIA_SRC.match(tok)
        if m:
            out.append(f"Au_{m.group(1)}_{m.group(2)}")
    return out


def list_casia(root):
    rows = []
    md = pd.read_csv(root / "casia_tp" / "metadata.csv")
    for r in md.itertuples():
        stem = Path(r.image).stem
        src = casia_sources(stem)
        kind = {"D": "splicing", "S": "copy-move"}.get(stem.split("_")[1], "unknown")
        rows.append(dict(path=root / "casia_tp" / r.image, mask_path=root / "casia_tp" / r.mask, label=1,
                         generator=kind, source="CASIA v2.0 Tp (HF)", orig_split=r.hf_split,
                         casia_id=stem, casia_sources="|".join(src)))
    au_dir = root / "casia_kaggle" / "New folder" / "IMAGE" / "Au"
    for p in files_in(au_dir):
        rows.append(dict(path=p, mask_path=None, label=0, generator="authentic", source="CASIA v2.0 Au (Kaggle)",
                         casia_id=p.stem, casia_sources=p.stem))
    return rows


def list_cocoglide(root):
    md = pd.read_csv(root / "cocoglide" / "metadata.csv")
    rows = []
    for r in md.itertuples():
        mask = root / "cocoglide" / r.mask if isinstance(r.mask, str) and r.mask else None
        rows.append(dict(path=root / "cocoglide" / r.image, mask_path=mask, label=int(r.label),
                         generator="GLIDE-inpainting" if r.label == 1 else "real", source="COCO val2017",
                         prompt=r.prompt if isinstance(r.prompt, str) else None))
    return rows


DATASETS = {"cifake": list_cifake, "unbiased_tiny_genimage": list_unbiased, "tiny_genimage": list_tiny,
            "casia": list_casia, "cocoglide": list_cocoglide}


# ----------------------------------------------------------------------------- per-file analysis
def analyze(args):
    """Open one image (and its mask, if any) and measure everything the EDA needs."""
    path, mask_path = args
    out = {"readable": False, "error": None}
    try:
        out["file_bytes"] = os.path.getsize(path)
        with Image.open(path) as im:
            out["format"] = im.format
            out["mode"] = im.mode
            out["width"], out["height"] = im.size
            q, qerr = estimate_quality(getattr(im, "quantization", None))
            out["jpeg_quality"], out["jpeg_q_err"] = q, qerr
            im.load()  # full decode: catches truncated / corrupted files
            rgb = im.convert("RGB")
        import imagehash
        out["phash"] = str(imagehash.phash(rgb))
        small = rgb.copy()
        small.thumbnail((256, 256))
        hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0
        arr = np.asarray(small, dtype=np.float32) / 255.0
        out["brightness"] = float(hsv[..., 2].mean())
        out["saturation"] = float(hsv[..., 1].mean())
        out["mean_r"], out["mean_g"], out["mean_b"] = [float(x) for x in arr.reshape(-1, 3).mean(0)]
        out["readable"] = True
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    if mask_path is not None:
        out["mask_exists"] = os.path.exists(mask_path)
        if out["mask_exists"]:
            try:
                with Image.open(mask_path) as m:
                    m = np.asarray(m.convert("L"))
                out["mask_width"], out["mask_height"] = m.shape[1], m.shape[0]
                out["mask_n_unique"] = int(len(np.unique(m)))
                out["mask_area"] = float((m > 127).mean())  # fraction of tampered pixels
                out["mask_readable"] = True
            except Exception as e:
                out["mask_readable"] = False
                out["error"] = (out["error"] or "") + f" | mask {type(e).__name__}: {e}"[:200]
    return out


def build(name, root: Path, limit=None, workers=None):
    rows = DATASETS[name](root)
    df = pd.DataFrame(rows)
    if limit:  # smoke test: first `limit` files of every (label, generator) group
        df = df.groupby(["label", "generator"], group_keys=False).head(limit).reset_index(drop=True)
    if "mask_path" not in df:
        df["mask_path"] = None
    jobs = [(str(p), str(m) if isinstance(m, Path) else None) for p, m in zip(df.path, df.mask_path)]
    t = time.time()
    with Pool(workers or os.cpu_count()) as pool:
        res = pool.map(analyze, jobs, chunksize=64)
    df = pd.concat([df, pd.DataFrame(res)], axis=1)
    # store paths relative to the data root so the index works on any machine
    df["path"] = [str(Path(p).relative_to(root)) for p in df.path]
    df["mask_path"] = [str(Path(m).relative_to(root)) if isinstance(m, Path) else None for m in df.mask_path]
    df.insert(0, "dataset", name)
    print(f"{name}: {len(df)} files indexed in {time.time() - t:.0f}s, unreadable={int((~df.readable).sum())}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("DATA_ROOT", "data") + "/raw")
    ap.add_argument("--out", default="features/index")
    ap.add_argument("--only", nargs="*", default=list(DATASETS))
    ap.add_argument("--limit", type=int, default=None, help="files per (label, generator) group (smoke test)")
    ap.add_argument("--force", action="store_true", help="rebuild even if the parquet exists")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.only:
        out = Path(args.out) / f"{name}.parquet"
        if out.exists() and not args.force:
            print(f"[skip] {out} exists (use --force to rebuild)")
            continue
        build(name, Path(args.root), args.limit).to_parquet(out, index=False)


if __name__ == "__main__":
    main()
