"""Task 2 splits (CASIA v2.0 train/val/test + CocoGlide cross-dataset test), built from the Phase 2 index.

Output: <out>/task2_splits.csv, one row per image, `split` in {train, val, test, cross_test, excluded_*}.

Leakage control (EDA, results/eda/interpretations.md):
  * Each tampered image is grouped with its HOST authentic image: of the two source images named in the file name
    (Tp_D_CND_M_N_ani00018_sec00096_00138 -> Au_ani_00018, Au_sec_00096), the host is the one with the same width x
    height as the tampered image (the other one only donates the pasted region). If neither or both sizes match,
    the second name is used. Grouping by BOTH sources is not possible: it chains 59 % of all tampered images into
    one connected group.
  * Images with an identical perceptual hash are also put in the same group (union-find over both relations).
  * Groups are split 70/15/15 with a fixed seed (same group_split as Task 1).
  * `donor_in_train` marks val/test tampered images whose donor image lies in the training split, so results can
    also be reported on the subset without any shared source content.
  * Masks covering > 90 % of the image (4 in CASIA; they look inverted) are excluded and listed.
"""
import argparse
import os

import numpy as np
import pandas as pd

from src.data.build_index import casia_sources
from src.data.splits_task1 import group_split
from src.utils import load_config

KEEP = ["dataset", "path", "mask_path", "label", "generator", "casia_id", "width", "height", "phash", "mask_area",
        "mask_width", "mask_height", "mask_n_unique"]


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def host_and_donor(row, au_size):
    """Return (host, donor) authentic ids of a tampered CASIA row; donor is None for copy-move."""
    src = casia_sources(row.casia_id)
    if not src:
        return None, None
    if len(src) == 1 or src[0] == src[1]:
        return src[0], None
    size = (row.width, row.height)
    match = [s for s in src if au_size.get(s) == size]
    host = match[0] if len(match) == 1 else src[1]
    donor = src[0] if host == src[1] else src[1]
    return host, donor


def build(index_dir, cfg):
    sp, seed = cfg["splits"], cfg["seed"]
    ca = pd.read_parquet(os.path.join(index_dir, "casia.parquet"))
    ca = ca[ca.readable].copy()
    for c in KEEP:
        if c not in ca:
            ca[c] = None
    ca = ca[KEEP].reset_index(drop=True)
    au = ca[ca.label == 0]
    au_size = dict(zip(au.casia_id, zip(au.width, au.height)))

    hosts, donors, by_size = [], [], 0
    for r in ca.itertuples():
        if r.label == 1:
            h, d = host_and_donor(r, au_size)
            by_size += int(h is not None and au_size.get(h) == (r.width, r.height))
        else:
            h, d = None, None
        hosts.append(h)
        donors.append(d)
    ca["host"], ca["donor"] = hosts, donors

    uf = UnionFind()
    for r in ca.itertuples():
        uf.find(r.casia_id)
        if isinstance(r.host, str):  # pandas 3 stores missing strings as NaN (truthy, and NaN != NaN)
            uf.union(r.casia_id, r.host)
    for _, d in ca.dropna(subset=["phash"]).groupby("phash"):  # identical perceptual hash -> same group
        ids = d.casia_id.tolist()
        for other in ids[1:]:
            uf.union(ids[0], other)
    ca["group"] = [uf.find(i) for i in ca.casia_id]

    ca["split"] = group_split(ca, sp["fractions"], seed, group_col="group")
    full = (ca.label == 1) & (ca.mask_area > sp["exclude_mask_area_above"])
    ca.loc[full, "split"] = "excluded_near_full_mask"
    split_of = dict(zip(ca.casia_id, ca.split))
    ca["donor_in_train"] = [(s in ("val", "test")) and isinstance(d, str) and split_of.get(d) == "train"
                            for s, d in zip(ca.split, ca.donor)]

    cg = pd.read_parquet(os.path.join(index_dir, "cocoglide.parquet"))
    cg = cg[cg.readable].copy()
    for c in KEEP:
        if c not in cg:
            cg[c] = None
    cg = cg[KEEP].copy()
    cg["split"], cg["donor_in_train"] = "cross_test", False

    stats = {"casia_rows": len(ca), "tampered": int((ca.label == 1).sum()),
             "host_found_by_size": by_size,
             "groups": int(ca.group.nunique()),
             "largest_group": int(ca.group.value_counts().iloc[0]),
             "excluded_near_full_mask": ca.loc[full, "casia_id"].tolist(),
             "donor_in_train_test": int((ca.donor_in_train & (ca.split == "test")).sum())}
    df = pd.concat([ca, cg], ignore_index=True)
    return df, stats


def seg_set(df, name):
    """Rows of a named Task 2 set. casia_<part> includes authentic images (all-zero masks)."""
    if name.startswith("casia_"):
        return df[(df.dataset == "casia") & (df.split == name[len("casia_"):])]
    if name == "cocoglide":
        return df[df.dataset == "cocoglide"]
    raise ValueError(name)


def training_rows(df, part, ratio, seed):
    """Tampered images of the part plus `ratio` x as many authentic images (fixed random sample)."""
    d = seg_set(df, f"casia_{part}")
    tp, au = d[d.label == 1], d[d.label == 0]
    au = au.sample(min(len(au), int(round(ratio * len(tp)))), random_state=seed)
    return pd.concat([tp, au]).reset_index(drop=True)


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task2.yaml")
    ap.add_argument("--index", default="features/index")
    ap.add_argument("--out", default="features/splits")
    ap.add_argument("--results", default="results/task2")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df, stats = build(args.index, cfg)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "task2_splits.csv"), index=False)
    os.makedirs(args.results, exist_ok=True)
    summary = df.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0)
    summary.columns = ["authentic_or_real", "tampered_or_fake"][:len(summary.columns)]
    summary.to_csv(os.path.join(args.results, "split_summary.csv"))
    with open(os.path.join(args.results, "split_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, default=int)
    print(summary.to_string())
    print(json.dumps(stats, indent=2, default=int))


if __name__ == "__main__":
    main()
