"""Model B: frozen CLIP image encoder + logistic-regression head ("linear probe"), following UnivFD
(Ojha, Li & Lee, CVPR 2023): a generic foundation-model feature space where real and fake images are
linearly separable, without fine-tuning the backbone.

Steps (each cached, so the script can be re-run after a disconnect):
 1. extract  CLIP image embeddings (projected CLS token) for every image of CIFAKE and Unbiased GenImage,
             plus the Unbiased test split under every robustness perturbation -> features/clip/<backbone>/*.npy
 2. heads    fit standardisation + logistic regression; the regularisation C is chosen on the validation split
             by ROC-AUC. Heads: cifake, genimage (all generators), one per generator (cross-generator matrix),
             and an 8-class source-attribution head (real + 7 generators).
 3. predict  write per-image predictions in the same format as src/eval_cls.py:
             results/task1/preds/B_<backbone>_<head>/<eval_set>__<variant>.csv

  python -m src.clip_probe            # Colab (all backbones in configs/task1.yaml)
  python -m src.clip_probe --smoke    # local: tiny random CLIP, few images
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.datasets import make_loader
from src.data.splits_task1 import GENERATORS, eval_set, train_set
from src.data.transforms import variants_from_config
from src.eval_cls import smoke_cap
from src.utils import get_device, load_config, num_workers, seed_everything


def load_backbone(model_id, device):
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
    if model_id == "random-tiny":  # smoke test only: no download
        cfg = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                               image_size=64, patch_size=16, projection_dim=16)
        model = CLIPVisionModelWithProjection(cfg)
    else:
        model = CLIPVisionModelWithProjection.from_pretrained(model_id)
    return model.eval().to(device)


def ram_status():
    """System RAM in use, to diagnose out-of-memory crashes on Colab."""
    try:
        import psutil
        m = psutil.virtual_memory()
        return f"RAM {m.used / 1e9:.1f}/{m.total / 1e9:.1f} GB"
    except ImportError:
        return "RAM n/a"


@torch.no_grad()
def extract(model, df, root, size, batch, workers, device, variant="none", label=""):
    loader = make_loader(df, root, False, size, batch, workers, norm="clip", variant=variant)
    feats, done, t0, every = [], 0, time.time(), max(1, len(loader) // 10)
    print(f"  extracting {label} {variant}: {len(df)} images ...", flush=True)
    for i, (x, _, _) in enumerate(loader, 1):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            e = model(pixel_values=x.to(device, non_blocking=True)).image_embeds
        feats.append(e.float().cpu())
        done += len(x)
        if i % every == 0 or i == len(loader):  # ~10 progress lines per feature set
            rate = done / (time.time() - t0)
            print(f"    {done}/{len(df)} images, {rate:.0f} img/s, ~{(len(df) - done) / rate / 60:.1f} min left"
                  f" | {ram_status()}", flush=True)
    return torch.cat(feats).numpy().astype(np.float16)


def cached_features(name, model, df, root, size, batch, workers, device, feat_dir, variant="none"):
    """Features for the rows of df, cached as <feat_dir>/<name>__<variant>.npy (+ the path list)."""
    f = os.path.join(feat_dir, f"{name}__{variant}.npy")
    p = os.path.join(feat_dir, f"{name}__{variant}.paths.csv")
    if os.path.exists(f) and os.path.exists(p) and pd.read_csv(p).path.tolist() == df.path.tolist():
        print(f"  cached {name} {variant}", flush=True)
        return np.load(f).astype(np.float32)
    x = extract(model, df, root, size, batch, workers, device, variant, label=name)
    np.save(f, x)
    df[["path"]].to_csv(p, index=False)
    print(f"  extracted {name} {variant}: {x.shape}", flush=True)
    return x.astype(np.float32)


def fit_head(xtr, ytr, xva, yva, c_grid, multiclass=False):
    """Logistic regression with C picked on the validation split (ROC-AUC; macro one-vs-rest if multiclass)."""
    best = None
    for c in c_grid:
        t0 = time.time()
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))
        clf.fit(xtr, ytr)
        pv = clf.predict_proba(xva)
        try:
            auc = roc_auc_score(yva, pv, multi_class="ovr") if multiclass else roc_auc_score(yva, pv[:, 1])
        except ValueError:  # smoke test: one class only in val
            auc = float("nan")
        print(f"    C={c}: val AUC {auc:.4f} ({time.time() - t0:.0f}s, {len(ytr)} train)", flush=True)
        if best is None or auc > best[0] or np.isnan(best[0]):
            best = (auc, c, clf)
    return best


def save_preds(out_dir, eval_name, variant, df, prob):
    os.makedirs(out_dir, exist_ok=True)
    res = df[["path", "label", "generator", "dup_in_train"]].copy()
    res["prob"] = prob
    res.to_csv(os.path.join(out_dir, f"{eval_name}__{variant}.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    ap.add_argument("--splits", default="features/splits/task1_splits.csv")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data") + "/raw")
    ap.add_argument("--features", default="features/clip")
    ap.add_argument("--results", default="results/task1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, smoke=args.smoke)
    seed_everything(cfg["seed"])
    device = get_device()
    workers = 0 if args.smoke else num_workers(cfg["num_workers"])
    size, ccfg = (cfg["crop"], cfg["clip"])
    splits = pd.read_csv(args.splits, low_memory=False)
    if args.smoke:
        splits = pd.concat([smoke_cap(d, cfg["smoke"]["max_train"]) for _, d in splits.groupby(["dataset", "split"])])
    robust = variants_from_config(cfg["perturbations"]["robustness"])
    cifake = splits[splits.dataset == "cifake"].reset_index(drop=True)
    unb = splits[splits.dataset == "unbiased_tiny_genimage"].reset_index(drop=True)
    unb_test = eval_set(unb, "unb_test").reset_index(drop=True)

    for key, model_id in ccfg["backbones"].items():
        short = key.replace("clip_", "")
        feat_dir = os.path.join(args.features, key)
        os.makedirs(feat_dir, exist_ok=True)
        print(f"=== {key} ({model_id})", flush=True)
        model = load_backbone(model_id, device)
        size_in = 64 if model_id == "random-tiny" else size
        F = lambda name, df, v="none": cached_features(name, model, df, args.data_root, size_in, ccfg["batch"],
                                                     workers, device, feat_dir, v)
        x_cf, x_ub = F("cifake_all", cifake), F("unb_all", unb)
        x_rob = {v: F("unb_test", unb_test, v) for v in robust}
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

        def rows(df_all, x_all, part_df):
            pos = pd.Series(np.arange(len(df_all)), index=df_all.path)
            return x_all[pos[part_df.path].values]

        info = {}
        # --- binary heads
        heads = {"cifake": ("cifake", cifake, x_cf), "genimage": ("unb_all", unb, x_ub)}
        heads.update({f"gen_{g}": (f"unb_{g}", unb, x_ub) for g in GENERATORS})
        for head, (set_name, df_all, x_all) in heads.items():
            tr, va = train_set(df_all, set_name, "train", cfg["seed"]), train_set(df_all, set_name, "val", cfg["seed"])
            if tr.label.nunique() < 2:
                print(f"  [skip] {head}: one class only (smoke data)")
                continue
            auc, c, clf = fit_head(rows(df_all, x_all, tr), tr.label.values, rows(df_all, x_all, va), va.label.values,
                                   ccfg["C_grid"])
            info[head] = {"val_auc": auc, "C": c, "n_train": len(tr)}
            out_dir = os.path.join(args.results, "preds", f"B_{short}_{head}")
            if head == "cifake":
                te = cifake[cifake.split == "test"]
                save_preds(out_dir, "cifake_test", "none", te, clf.predict_proba(rows(cifake, x_cf, te))[:, 1])
            else:
                save_preds(out_dir, "unb_test", "none", unb_test, clf.predict_proba(rows(unb, x_ub, unb_test))[:, 1])
                if head == "genimage":
                    for v in robust:
                        save_preds(out_dir, "unb_test_robustness", v, unb_test, clf.predict_proba(x_rob[v])[:, 1])
            print(f"  head {head}: val AUC {auc:.4f} (C={c})", flush=True)

        # --- 8-class source attribution (real + 7 generators)
        tr, va = unb[unb.split == "train"], unb[unb.split == "val"]
        if tr.generator.nunique() > 2:
            auc, c, clf = fit_head(rows(unb, x_ub, tr), tr.generator.values, rows(unb, x_ub, va), va.generator.values,
                                   ccfg["C_grid"], multiclass=True)
            pr = clf.predict_proba(rows(unb, x_ub, unb_test))
            res = unb_test[["path", "label", "generator"]].copy()
            res["pred"] = clf.classes_[pr.argmax(1)]
            for i, k in enumerate(clf.classes_):
                res[f"p_{k}"] = pr[:, i]
            out_dir = os.path.join(args.results, "preds", f"B_{short}_attribution")
            os.makedirs(out_dir, exist_ok=True)
            res.to_csv(os.path.join(out_dir, "unb_test__none.csv"), index=False)
            info["attribution"] = {"val_auc_ovr": auc, "C": c, "n_train": len(tr)}
            print(f"  attribution: val macro AUC {auc:.4f} (C={c})", flush=True)
        os.makedirs(os.path.join(args.results, "runs"), exist_ok=True)
        with open(os.path.join(args.results, "runs", f"B_{short}_heads.json"), "w") as f:
            json.dump({"backbone": model_id, "smoke": args.smoke, "heads": info}, f, indent=2, default=float)


if __name__ == "__main__":
    main()
