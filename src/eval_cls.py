"""Score a trained Task 1 run on its evaluation sets (configs/task1.yaml -> evaluation) and save per-image
predictions. Metrics and figures are computed later from these files by src/report_task1.py.

  python -m src.eval_cls --run A_genimage [--smoke]

Output: results/task1/preds/<run>/<eval_set>__<variant>.csv  (path, label, generator, dup_in_train, prob)
variant = none (images as stored) or a perturbation such as jpeg_70, scale_0.5, blur_2.0.
Existing prediction files are skipped, so the command is safe to re-run after a disconnect.
"""
import argparse
import os

import pandas as pd
import torch

from src.data.datasets import make_loader
from src.data.splits_task1 import eval_set
from src.data.transforms import variants_from_config
from src.models.cls_models import build_classifier
from src.train_cls import predict
from src.utils import get_device, load_config, num_workers


def variants_for(eval_name, cfg):
    if eval_name == "unb_test_robustness":
        return variants_from_config(cfg["perturbations"]["robustness"])
    if eval_name == "orig_test_bias":
        return ["none"] + variants_from_config(cfg["perturbations"]["bias"])
    return ["none"]


def smoke_cap(df, n, seed=42):
    return df if len(df) <= n else df.sample(frac=1, random_state=seed).groupby("label").head(n // 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", default="features/splits/task1_splits.csv")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data") + "/raw")
    ap.add_argument("--ckpt-dir", default="checkpoints/task1")
    ap.add_argument("--results", default="results/task1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, smoke=args.smoke)
    run = cfg["runs"][args.run]
    mcfg = cfg["models"][run["model"]]
    device = get_device()
    amp = device.type == "cuda"
    workers = 0 if args.smoke else num_workers(cfg["num_workers"])
    size = run.get("img_size", cfg["crop"])
    model = build_classifier(mcfg, branches=run.get("branches")).to(device)
    st = torch.load(os.path.join(args.ckpt_dir, args.run, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(st["model"])
    splits = pd.read_csv(args.splits, low_memory=False)
    out_dir = os.path.join(args.results, "preds", args.run)
    os.makedirs(out_dir, exist_ok=True)

    for name in cfg["evaluation"][args.run]:
        df = eval_set(splits, name)
        if args.smoke:
            df = smoke_cap(df, cfg["smoke"]["max_train"])
        for variant in variants_for(name, cfg):
            out = os.path.join(out_dir, f"{name}__{variant}.csv")
            if os.path.exists(out):
                print(f"[skip] {out}")
                continue
            loader = make_loader(df, args.data_root, False, size, mcfg["batch"] * 2, workers, variant=variant)
            p, y = predict(model, loader, device, amp)
            res = df[["path", "label", "generator", "dup_in_train"]].copy()
            res["prob"] = p
            res.to_csv(out, index=False)
            print(f"{args.run} | {name} | {variant}: n={len(res)} acc={((p > 0.5) == y).mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
