"""Task 1 splits and named train / evaluation sets, built from the Phase 2 index (features/index/*.parquet).

Output: <out>/task1_splits.csv with one row per image and a `split` column. Rules (see configs/task1.yaml):
  CIFAKE      official train/test; 10 % of train -> val. Test rows get `dup_in_train` = their pHash also occurs
              in the training data (EDA found 381 such groups) so results can be reported on a de-duplicated test.
  Unbiased    70/15/15 per generator and, separately, for the shared pool of 5,828 real images. Images with the
              same pHash always land in the same split (group split), so near-duplicates cannot leak.
  Original    (bias experiment only) SD1.5 subset of the original Tiny GenImage: official train -> train/val
              (90/10); official val -> `test`, after removing (a) images with short side < crop and (b) images
              whose pHash appears in either bias-experiment training set (693 real photos are in both versions).

Named sets used by the training / evaluation code:
  cifake, unb_all, unb_<GEN>, orig_SD1.5             (training sets; `part` = train or val)
  cifake_test, unb_test, orig_test_bias              (evaluation sets)
"""
import argparse
import os

import numpy as np
import pandas as pd

from src.utils import load_config

GENERATORS = ["ADM", "BigGAN", "GLIDE", "Midjourney", "SD1.5", "VQDM", "Wukong"]
KEEP = ["dataset", "path", "label", "generator", "subset", "orig_split", "phash", "width", "height", "format"]


def group_split(df, fractions, seed, group_col="phash"):
    """Assign train/val/test so that all rows sharing `group_col` get the same split.
    Groups are shuffled with a fixed seed and filled in order until each split has its share of rows."""
    rng = np.random.default_rng(seed)
    groups = df[group_col].fillna(df["path"]).astype(str).to_numpy(dtype=object)  # rows without a hash: own group
    uniq = np.array(pd.unique(groups), dtype=object)
    rng.shuffle(uniq)
    sizes = pd.Series(groups).value_counts()
    n = len(df)
    bounds = np.cumsum([fractions["train"], fractions["val"]]) * n
    assign, filled = {}, 0
    for g in uniq:
        assign[g] = "train" if filled < bounds[0] else ("val" if filled < bounds[1] else "test")
        filled += sizes[g]
    return pd.Series([assign[g] for g in groups], index=df.index)


def build(index_dir, cfg):
    sp, seed = cfg["splits"], cfg["seed"]
    parts = []

    # ---- CIFAKE
    cf = pd.read_parquet(os.path.join(index_dir, "cifake.parquet"))[KEEP[:4] + ["orig_split", "phash", "width", "height", "format"]]
    cf["subset"] = None
    cf["split"] = cf.orig_split
    tr = cf[cf.split == "train"]
    val_idx = tr.groupby("label", group_keys=False).sample(frac=sp["cifake_val_fraction"], random_state=seed).index
    cf.loc[val_idx, "split"] = "val"
    train_hashes = set(cf.loc[cf.split.isin(["train", "val"]), "phash"])
    cf["dup_in_train"] = (cf.split == "test") & cf.phash.isin(train_hashes)
    parts.append(cf)

    # ---- Unbiased Tiny GenImage: group split per generator and for the real pool
    ub = pd.read_parquet(os.path.join(index_dir, "unbiased_tiny_genimage.parquet"))
    ub["orig_split"] = None
    ub = ub[KEEP].copy()
    ub["split"] = None
    for g, d in ub.groupby("generator"):
        ub.loc[d.index, "split"] = group_split(d, sp["fractions"], seed)
    # a pHash shared between a real and a fake image (rare) must not cross splits: move such fakes to the real's split
    real_split = ub[ub.label == 0].set_index("phash").split.to_dict()
    clash = (ub.label == 1) & ub.phash.isin(real_split)
    ub.loc[clash, "split"] = ub.loc[clash, "phash"].map(real_split)
    parts.append(ub)

    # ---- Original Tiny GenImage, SD1.5 subset (bias experiment)
    tg = pd.read_parquet(os.path.join(index_dir, "tiny_genimage.parquet"))
    tg = tg[tg.subset == cfg["splits"]["cross_gen_train_generator"]][KEEP].copy()
    tg["split"] = np.where(tg.orig_split == "val", "test", "train")
    small = np.minimum(tg.width, tg.height) < sp["orig_min_side"]
    tg.loc[small, "split"] = "excluded_small"
    tr = tg[tg.split == "train"]
    val_idx = tr.groupby("label", group_keys=False).sample(frac=sp["orig_val_fraction"], random_state=seed).index
    tg.loc[val_idx, "split"] = "val"
    parts_df = pd.concat(parts + [tg], ignore_index=True)
    # test images of the bias experiment must not appear (same pHash) in either of its training sets
    unb_train = train_set(parts_df, f"unb_{sp['cross_gen_train_generator']}", "train", seed)
    orig_train = parts_df[(parts_df.dataset == "tiny_genimage") & (parts_df.split == "train")]
    seen = set(unb_train.phash) | set(orig_train.phash)
    overlap = (parts_df.dataset == "tiny_genimage") & (parts_df.split == "test") & parts_df.phash.isin(seen)
    parts_df.loc[overlap, "split"] = "excluded_overlap"
    parts_df["dup_in_train"] = parts_df["dup_in_train"].fillna(False).astype(bool)
    return parts_df


def train_set(df, name, part, seed=42):
    """Rows of a named training set. part = 'train' or 'val'."""
    if name == "cifake":
        return df[(df.dataset == "cifake") & (df.split == part)]
    if name == "orig_SD1.5":
        return df[(df.dataset == "tiny_genimage") & (df.split == part)]
    ub = df[(df.dataset == "unbiased_tiny_genimage") & (df.split == part)]
    if name == "unb_all":
        return ub
    if name.startswith("unb_"):
        gen = name[4:]
        fakes = ub[ub.generator == gen]
        reals = ub[ub.label == 0]
        # the same random real images are paired with every single-generator set (balanced 1:1)
        reals = reals.sample(min(len(fakes), len(reals)), random_state=seed)
        return pd.concat([fakes, reals])
    raise ValueError(name)


def eval_set(df, name):
    if name == "cifake_test":
        return df[(df.dataset == "cifake") & (df.split == "test")]
    if name in ("unb_test", "unb_test_robustness"):
        return df[(df.dataset == "unbiased_tiny_genimage") & (df.split == "test")]
    if name == "orig_test_bias":
        return df[(df.dataset == "tiny_genimage") & (df.split == "test")]
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    ap.add_argument("--index", default="features/index")
    ap.add_argument("--out", default="features/splits")
    ap.add_argument("--results", default="results/task1")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = build(args.index, cfg)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "task1_splits.csv"), index=False)
    # small, human-readable summary for the report (committed to git)
    summary = df.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0)
    summary.columns = ["real", "fake"]
    os.makedirs(args.results, exist_ok=True)
    summary.to_csv(os.path.join(args.results, "split_summary.csv"))
    gen = df[df.dataset == "unbiased_tiny_genimage"].groupby(["generator", "split"]).size().unstack(fill_value=0)
    gen.to_csv(os.path.join(args.results, "split_summary_unbiased_by_generator.csv"))
    dedup = df[(df.dataset == "cifake") & (df.split == "test")].dup_in_train.agg(["sum", "count"])
    print(summary.to_string())
    print(gen.to_string())
    print(f"CIFAKE test images whose pHash also occurs in train/val: {int(dedup['sum'])} / {int(dedup['count'])}")


if __name__ == "__main__":
    main()
