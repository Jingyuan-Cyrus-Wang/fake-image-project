"""Print and save a summary of what landed in data/raw/ (Phase 1 deliverable).

For every dataset folder: number of files and size per sub-folder (up to --depth levels),
plus file-extension counts. Output:
  results/data_summary/data_summary.json   machine-readable
  results/data_summary/data_summary.txt    the same table as printed
Deep checks (corrupt files, resolutions, JPEG quality) are done in the EDA notebook.
"""
import argparse
import collections
import json
import os
from pathlib import Path


def summarize(root: Path, depth: int):
    out = {}
    for ds in sorted(p for p in root.iterdir() if p.is_dir()):
        groups = collections.defaultdict(lambda: {"files": 0, "bytes": 0, "ext": collections.Counter()})
        for dirpath, _, files in os.walk(ds):
            rel = Path(dirpath).relative_to(ds).parts
            key = "/".join(rel[:depth]) or "."
            g = groups[key]
            for f in files:
                g["files"] += 1
                g["bytes"] += os.path.getsize(os.path.join(dirpath, f))
                g["ext"][os.path.splitext(f)[1].lower() or "(none)"] += 1
        out[ds.name] = {k: {"files": v["files"], "MB": round(v["bytes"] / 1e6, 2), "ext": dict(v["ext"])}
                        for k, v in sorted(groups.items()) if v["files"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("DATA_ROOT", "data") + "/raw")
    ap.add_argument("--out", default="results/data_summary")
    ap.add_argument("--depth", type=int, default=3)
    args = ap.parse_args()
    summary = summarize(Path(args.root), args.depth)

    lines = []
    for ds, groups in summary.items():
        n = sum(g["files"] for g in groups.values())
        mb = sum(g["MB"] for g in groups.values())
        lines.append(f"\n=== {ds}: {n} files, {mb / 1e3:.2f} GB")
        for k, g in groups.items():
            lines.append(f"  {k:<60} {g['files']:>7} files {g['MB']:>9.1f} MB  {g['ext']}")
    text = "\n".join(lines)
    print(text)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "data_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, "data_summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
