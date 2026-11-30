"""Train one Task 1 classifier run (Model A or Model C) defined in configs/task1.yaml.

  python -m src.train_cls --run A_genimage            # Colab
  python -m src.train_cls --run A_genimage --smoke    # local smoke test (tiny images, 1 epoch, random weights)

Resumable: after every epoch `last.pt` is written to checkpoints/task1/<run>/; re-running the same command after a
Colab disconnect continues from the next epoch. The best epoch (highest validation ROC-AUC) is kept as `best.pt`.
Per-epoch history: results/task1/runs/<run>/history.csv; run summary: results/task1/runs/<run>/run_info.json.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from src.data.datasets import make_loader
from src.data.splits_task1 import train_set
from src.models.cls_models import build_classifier
from src.utils import get_device, load_config, num_workers, seed_everything


def balanced_subsample(df, n, seed):
    """Smoke tests: at most n rows, half real / half fake."""
    if len(df) <= n:
        return df
    return df.sample(frac=1, random_state=seed).groupby("label").head(n // 2).reset_index(drop=True)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs, labels = [], []
    for x, y, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logit = model(x.to(device, non_blocking=True)).squeeze(1)
        probs.append(torch.sigmoid(logit.float()).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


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
    seed_everything(cfg["seed"])
    device = get_device()
    amp = device.type == "cuda"
    workers = 0 if args.smoke else num_workers(cfg["num_workers"])
    size = run.get("img_size", cfg["crop"])
    ckpt_dir = os.path.join(args.ckpt_dir, args.run)
    out_dir = os.path.join(args.results, "runs", args.run)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(ckpt_dir, "DONE")):
        print(f"[skip] {args.run} already finished ({ckpt_dir}/DONE exists)")
        return

    splits = pd.read_csv(args.splits, low_memory=False)
    tr = train_set(splits, run["train_set"], "train", cfg["seed"])
    va = train_set(splits, run["train_set"], "val", cfg["seed"])
    if args.smoke:
        tr = balanced_subsample(tr, cfg["smoke"]["max_train"], cfg["seed"])
        va = balanced_subsample(va, cfg["smoke"]["max_train"], cfg["seed"])
    print(f"{args.run}: train {len(tr)} (fake {int(tr.label.sum())}), val {len(va)} | size {size} | device {device}")

    train_loader = make_loader(tr, args.data_root, True, size, mcfg["batch"], workers)
    val_loader = make_loader(va, args.data_root, False, size, mcfg["batch"] * 2, workers)

    model = build_classifier(mcfg, branches=run.get("branches")).to(device)
    # class-balanced loss: weight fakes by n_real / n_fake (unbiased GenImage is 1 real : 3 fake)
    pos_weight = torch.tensor((len(tr) - tr.label.sum()) / max(tr.label.sum(), 1), device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=mcfg["weight_decay"])
    total_steps = run["epochs"] * len(train_loader)
    warmup = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(  # linear warm-up, then cosine decay
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))
    scaler = torch.amp.GradScaler(enabled=amp)

    start_epoch, best_auc, history = 0, -1.0, []
    last = os.path.join(ckpt_dir, "last.pt")
    if os.path.exists(last):  # resume after a disconnect
        st = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_epoch, best_auc, history = st["epoch"] + 1, st["best_auc"], st["history"]
        print(f"resuming from epoch {start_epoch}")

    t_start = time.time()
    for epoch in range(start_epoch, run["epochs"]):
        model.train()
        t0, losses = time.time(), []
        for step, (x, y, _) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = crit(model(x).squeeze(1).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {np.mean(losses[-100:]):.4f}", flush=True)
        p, y = predict(model, val_loader, device, amp)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_auc": safe_auc(y, p),
               "val_acc": float(((p > 0.5) == y).mean()), "lr": sched.get_last_lr()[0],
               "epoch_seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(f"epoch {epoch}: {row}", flush=True)
        improved = not (row["val_auc"] <= best_auc)  # NaN (smoke, one class) counts as improvement
        if improved:
            best_auc = row["val_auc"] if not math.isnan(row["val_auc"]) else best_auc
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_auc": row["val_auc"]},
                       os.path.join(ckpt_dir, "best.pt"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_auc": best_auc, "history": history}, last)
        pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    best = torch.load(os.path.join(ckpt_dir, "best.pt"), map_location="cpu", weights_only=False)
    info = {"run": args.run, **run, "model_cfg": mcfg, "img_size": size, "n_train": len(tr), "n_val": len(va),
            "n_train_fake": int(tr.label.sum()), "best_epoch": best["epoch"], "best_val_auc": best["val_auc"],
            "train_minutes_this_session": round((time.time() - t_start) / 60, 1), "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "smoke": args.smoke,
            "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    open(os.path.join(ckpt_dir, "DONE"), "w").close()
    print(f"done: best epoch {best['epoch']} val AUC {best['val_auc']}")


if __name__ == "__main__":
    main()
