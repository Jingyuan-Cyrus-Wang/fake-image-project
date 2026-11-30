"""Check that a FULL download is complete by comparing file counts with the counts we saw in
the remote zip listings / parquet metadata on 2026-11-29. Writes results/data_summary/download_check.json
and exits with an error if anything is missing, so a broken download is noticed before EDA.
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

# (folder relative to data/raw, glob pattern, expected number of files)
EXPECTED = [
    ("cifake/train/REAL", "*.jpg", 50000),
    ("cifake/train/FAKE", "*.jpg", 50000),
    ("cifake/test/REAL", "*.jpg", 10000),
    ("cifake/test/FAKE", "*.jpg", 10000),
    ("unbiased_tiny_genimage/Nature", "*.jpeg", 5828),
    *[(f"unbiased_tiny_genimage/{g}", "*.jpg", 2500) for g in
      ["ADM", "BigGAN", "Midjourney", "VQDM", "glide", "stable_diffusion_v_1_5", "wukong"]],
    *[(f"tiny_genimage/{p}/{s}/{c}", "*", n) for p in
      ["imagenet_ai_0419_biggan", "imagenet_ai_0419_vqdm", "imagenet_ai_0424_sdv5", "imagenet_ai_0424_wukong",
       "imagenet_ai_0508_adm", "imagenet_glide", "imagenet_midjourney"]
      for s, n in [("train", 2000), ("val", 500)] for c in ["ai", "nature"]],
    ("casia_kaggle/New folder/IMAGE/Au", "*.png", 7491),
    ("casia_kaggle/New folder/MASK/Au", "*.png", 7491),
    ("casia_tp/images", "*", 5123),
    ("casia_tp/masks", "*", 5123),
    ("cocoglide/fake/images", "*", 512),
    ("cocoglide/fake/masks", "*", 512),
    ("cocoglide/real/images", "*", 512),
]


def count_files(folder: Path, pattern: str) -> int:
    """Count files in `folder` matching `pattern` ('*' or '*.ext'), ignoring the extension's case.

    Needed because e.g. GenImage real images end in '.JPEG' and Linux (Colab) globbing is
    case-sensitive, while macOS is not.
    """
    if not folder.exists():
        return 0
    files = [p for p in folder.iterdir() if p.is_file()]
    if pattern == "*":
        return len(files)
    ext = pattern.lstrip("*").lower()
    return sum(p.suffix.lower() == ext for p in files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("DATA_ROOT", "data") + "/raw")
    ap.add_argument("--out", default="results/data_summary")
    args = ap.parse_args()
    root = Path(args.root)
    rows = []
    for folder, pattern, n in EXPECTED:
        found = count_files(root / folder, pattern)
        rows.append({"folder": folder, "expected": n, "found": found, "ok": found == n})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    os.makedirs(args.out, exist_ok=True)
    df.to_json(os.path.join(args.out, "download_check.json"), orient="records", indent=2)
    bad = df[~df.ok]
    if len(bad):
        raise SystemExit(f"{len(bad)} folders do not match the expected counts (see table above)")
    print("All folders complete.")


if __name__ == "__main__":
    main()
