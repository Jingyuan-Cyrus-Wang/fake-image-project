"""Download every dataset used in the project into data/raw/.

Two modes:
  --mode full   (Colab) complete downloads with the kaggle CLI and huggingface_hub.
  --mode smoke  (local) a few dozen files per class/generator, pulled with HTTP range
                requests (remotezip / parquet row groups) so nothing large lands on disk.

Both modes produce the SAME folder layout, so every downstream script works unchanged:

data/raw/
  cifake/{train,test}/{REAL,FAKE}/*.jpg                       Kaggle birdy654/...
  unbiased_tiny_genimage/<Generator>/*.jpg, Nature/*.jpeg     Kaggle cartografia/...
  tiny_genimage/imagenet_<gen>/{train,val}/{ai,nature}/*      Kaggle yangsangtai/...
  casia_kaggle/New folder/{IMAGE,MASK}/{Au,Tp}/*.png          Kaggle sagnikkayalcse52/... (we use Au)
  casia_tp/images/*.jpg|*.tif, casia_tp/masks/*_gt.png        HF KhangTruong/Casia-v2.0-Fake
  casia_tp/metadata.csv                                       (file name, mask name, HF split)
  cocoglide/{fake,real}/images/*.png, .../masks/*.png         HF nebula/CocoGlide
  cocoglide/metadata.csv                                      (key, label, prompt, paths)

Dataset IDs and layouts were verified on 2026-11-29 (see PROGRESS.md).
"""
import argparse
import io
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd

KAGGLE = {
    "cifake": "birdy654/cifake-real-and-ai-generated-synthetic-images",
    "unbiased_tiny_genimage": "cartografia/unbiased-tiny-genimage",
    "tiny_genimage": "yangsangtai/tiny-genimage",
    "casia_kaggle": "sagnikkayalcse52/casia-spicing-detection-localization",
}
HF_CASIA = "KhangTruong/Casia-v2.0-Fake"
HF_COCOGLIDE = "nebula/CocoGlide"

# Smoke mode: which zip prefixes to sample and how many files from each.
GENS_UNBIASED = ["ADM", "BigGAN", "Midjourney", "VQDM", "glide", "stable_diffusion_v_1_5", "wukong"]
GENS_TINY = ["biggan", "vqdm", "sdv5", "wukong", "adm", "glide", "midjourney"]
TINY_PREFIX = {"biggan": "imagenet_ai_0419_biggan", "vqdm": "imagenet_ai_0419_vqdm",
               "sdv5": "imagenet_ai_0424_sdv5", "wukong": "imagenet_ai_0424_wukong",
               "adm": "imagenet_ai_0508_adm", "glide": "imagenet_glide",
               "midjourney": "imagenet_midjourney"}
SMOKE_SUBSETS = {
    "cifake": ([f"{s}/{c}/" for s in ("train", "test") for c in ("REAL", "FAKE")], 100),
    "unbiased_tiny_genimage": ([f"{g}/" for g in GENS_UNBIASED] + ["Nature/"], 20),
    "tiny_genimage": ([f"{TINY_PREFIX[g]}/{s}/{c}/" for g in ("sdv5", "biggan")
                       for s in ("train", "val") for c in ("ai", "nature")], 15),
    "casia_kaggle": (["New folder/IMAGE/Au/", "New folder/MASK/Au/"], 60),
}


# ----------------------------------------------------------------------------- Kaggle
def kaggle_full(name: str, out: Path):
    """Download + unzip a Kaggle dataset with the official CLI (zip is deleted by --unzip)."""
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", KAGGLE[name], "-p", str(out), "--unzip", "-q"], check=True)


def kaggle_smoke(name: str, out: Path):
    from src.data.kaggle_remote import extract_subset
    prefixes, n = SMOKE_SUBSETS[name]
    if name == "casia_kaggle":
        # images and masks must match: sample image names, then pull the same-named masks
        _casia_au_smoke(out, n)
        return
    extract_subset(KAGGLE[name], str(out), prefixes, n)
    if name == "unbiased_tiny_genimage":
        extract_subset(KAGGLE[name], str(out), ["nature_metadata.csv"], 1)


def _casia_au_smoke(out: Path, n: int):
    import random
    from remotezip import RemoteZip
    from src.data.kaggle_remote import signed_zip_url
    with RemoteZip(signed_zip_url(KAGGLE["casia_kaggle"])) as z:
        names = {i.filename for i in z.infolist() if not i.is_dir()}
        imgs = sorted(x for x in names if x.startswith("New folder/IMAGE/Au/"))
        pick = random.Random(42).sample(imgs, n)
        for p in pick:
            z.extract(p, str(out))
            m = p.replace("/IMAGE/", "/MASK/")
            if m in names:
                z.extract(m, str(out))
    print(f"casia_kaggle Au: extracted {n} images (+ masks)")


# ----------------------------------------------------------------------------- Hugging Face
def _iter_hf_rows(repo: str, files, mode: str, row_groups=None):
    """Yield parquet rows as dicts. Full mode downloads whole shards; smoke mode reads
    selected row groups over HTTP without saving the shard."""
    import pyarrow.parquet as pq
    if mode == "full":
        from huggingface_hub import hf_hub_download
        for f in files:
            local = hf_hub_download(repo, f, repo_type="dataset")
            yield from (dict(r, _file=f) for r in pq.read_table(local).to_pylist())
    else:
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        for f in files:
            with fs.open(f"datasets/{repo}/{f}", "rb", block_size=2 ** 22) as fh:
                pf = pq.ParquetFile(fh)
                groups = row_groups if row_groups is not None else [0]
                for g in groups:
                    g = g % pf.num_row_groups
                    yield from (dict(r, _file=f) for r in pf.read_row_group(g).to_pylist())


def _hf_parquet_files(repo: str):
    from huggingface_hub import list_repo_files
    return sorted(f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))


def casia_tp(out: Path, mode: str, smoke_n: int = 60):
    """CASIA v2.0 tampered images (original JPEG/TIFF bytes, original filenames) + masks."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    files = _hf_parquet_files(HF_CASIA)
    if mode == "smoke":
        files = files[:1]  # one shard, first rows only
    rows = []
    for r in _iter_hf_rows(HF_CASIA, files, mode):
        img_name, mask_name = r["image"]["path"], r["mask"]["path"]
        (out / "images" / img_name).write_bytes(r["image"]["bytes"])  # bytes written as-is (no re-encode)
        (out / "masks" / mask_name).write_bytes(r["mask"]["bytes"])
        split = "validation" if "/validation/" in r["_file"] else "train"
        rows.append({"image": f"images/{img_name}", "mask": f"masks/{mask_name}", "hf_split": split})
        if mode == "smoke" and len(rows) >= smoke_n:
            break
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
    print(f"casia_tp: wrote {len(rows)} image/mask pairs")


def cocoglide(out: Path, mode: str, smoke_n: int = 30):
    """CocoGlide: 512 GLIDE-inpainted COCO images (label 1) + 512 real (label 0, no mask file)."""
    files = _hf_parquet_files(HF_COCOGLIDE)
    # row groups 0..5 hold the fakes, the last groups hold the reals (checked 2026-11-29)
    groups = [0, -1] if mode == "smoke" else None
    rows, per_label = [], {0: 0, 1: 0}
    it = _iter_hf_rows(HF_COCOGLIDE, files, mode, row_groups=groups)
    for r in it:
        lab = int(r["label"])
        if mode == "smoke" and per_label[lab] >= smoke_n:
            continue
        sub = "fake" if lab == 1 else "real"
        (out / sub / "images").mkdir(parents=True, exist_ok=True)
        (out / sub / "masks").mkdir(parents=True, exist_ok=True)
        img_path = f"{sub}/images/{os.path.basename(r['key'])}"
        (out / img_path).write_bytes(r["image"]["bytes"])
        mask_path = ""
        if r.get("mask") and r["mask"].get("bytes"):
            stem = os.path.splitext(os.path.basename(r["key"]))[0]
            mask_path = f"{sub}/masks/{stem}_mask.png"
            (out / mask_path).write_bytes(r["mask"]["bytes"])
        rows.append({"key": r["key"], "label": lab, "prompt": r.get("prompt"),
                     "image": img_path, "mask": mask_path})
        per_label[lab] += 1
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
    print(f"cocoglide: wrote {len(rows)} rows {per_label}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "smoke"], default="smoke")
    ap.add_argument("--root", default=os.environ.get("DATA_ROOT", "data") + "/raw")
    ap.add_argument("--only", nargs="*", help="subset of dataset names to (re)download")
    args = ap.parse_args()
    root = Path(args.root)
    names = args.only or list(KAGGLE) + ["casia_tp", "cocoglide"]
    for name in names:
        out = root / name
        if out.exists() and any(out.iterdir()):
            print(f"[skip] {name}: {out} already exists (delete it to re-download)")
            continue
        print(f"[download] {name} ({args.mode}) -> {out}")
        try:
            if name in KAGGLE:
                kaggle_full(name, out) if args.mode == "full" else kaggle_smoke(name, out)
            elif name == "casia_tp":
                casia_tp(out, args.mode)
            elif name == "cocoglide":
                cocoglide(out, args.mode)
        except Exception:
            # leave no half-downloaded folder behind, so a re-run starts clean
            shutil.rmtree(out, ignore_errors=True)
            raise


if __name__ == "__main__":
    main()
