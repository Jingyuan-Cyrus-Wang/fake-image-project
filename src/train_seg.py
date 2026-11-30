"""Train one Task 2 segmentation run defined in configs/task2.yaml.

  python -m src.train_seg --run A_unet            # Colab
  python -m src.train_seg --run A_unet --smoke    # local smoke test (64 px, 1 epoch, random weights)

Resumable like src/train_cls.py: `last.pt` after every epoch in checkpoints/task2/<run>/, `best.pt` = epoch with the
highest validation pixel-F1 (mean over tampered validation images, threshold 0.5, at network resolution), `DONE`
when finished. History: results/task2/runs/<run>/history.csv; summary: results/task2/runs/<run>/run_info.json.
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation; set before CUDA init

import numpy as np
import pandas as pd
import torch

from src.data.seg_dataset import make_seg_loader
from src.data.splits_task2 import training_rows
from src.losses import build_loss
from src.metrics import pixel_f1
from src.models.seg_models import build_segmenter
from src.utils import get_device, load_config, num_workers, seed_everything


def seg_config(path, smoke):
    cfg = load_config(path, smoke=smoke)
    if smoke:
        cfg["img_size"] = cfg["smoke"]["img_size"]
    return cfg


def micro_batch(mcfg, device):
    """Images per forward pass. On a GPU smaller than `small_gpu_gb` (e.g. a 15 GB T4 instead of the 22.5 GB L4) the
    model config may ask for a smaller `micro_batch_small_gpu`; training then accumulates gradients over
    batch / micro_batch steps, so the optimiser still sees the configured batch. SEG_MICRO_BATCH overrides (tests)."""
    b = mcfg["batch"]
    if mcfg.get("micro_batch_small_gpu") and device.type == "cuda":
        gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        if gb < mcfg.get("small_gpu_gb", 20):
            b = mcfg["micro_batch_small_gpu"]
    b = int(os.environ.get("SEG_MICRO_BATCH", b))
    if mcfg["batch"] % b:
        raise ValueError(f"batch {mcfg['batch']} is not a multiple of micro-batch {b}")
    return b


def smoke_rows(df, n, seed):
    """At most n rows, half tampered / half authentic."""
    return df.sample(frac=1, random_state=seed).groupby("label").head(n // 2).reset_index(drop=True)


@torch.no_grad()
def validate(model, loader, device, amp, crit):
    """Mean loss over all validation images and mean pixel-F1 over the tampered ones."""
    model.eval()
    losses, f1s = [], []
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        losses.append(crit(logits.float(), y).item())
        pred = (logits.float() > 0).cpu().numpy()       # logit > 0  <=>  probability > 0.5
        gt = y.cpu().numpy() > 0.5
        f1s += [pixel_f1(p, g) for p, g in zip(pred, gt) if g.any()]
    return float(np.mean(losses)), float(np.mean(f1s)) if f1s else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task2.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", default="features/splits/task2_splits.csv")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data") + "/raw")
    ap.add_argument("--ckpt-dir", default="checkpoints/task2")
    ap.add_argument("--results", default="results/task2")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = seg_config(args.config, args.smoke)
    run = cfg["runs"][args.run]
    mcfg = cfg["models"][run["model"]]
    seed_everything(cfg["seed"])
    device = get_device()
    amp = device.type == "cuda"
    workers = 0 if args.smoke else num_workers(cfg["num_workers"])
    size = cfg["img_size"]
    ckpt_dir = os.path.join(args.ckpt_dir, args.run)
    out_dir = os.path.join(args.results, "runs", args.run)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(ckpt_dir, "DONE")):
        print(f"[skip] {args.run} already finished ({ckpt_dir}/DONE exists)")
        return

    splits = pd.read_csv(args.splits, low_memory=False)
    ratio = cfg["splits"]["authentic_train_ratio"]
    tr = training_rows(splits, "train", ratio, cfg["seed"])
    va = training_rows(splits, "val", ratio, cfg["seed"])
    if args.smoke:
        tr, va = smoke_rows(tr, cfg["smoke"]["max_train"], cfg["seed"]), smoke_rows(va, 16, cfg["seed"])
    mb = micro_batch(mcfg, device)
    accum = mcfg["batch"] // mb
    gpu = (f"{torch.cuda.get_device_name(0)} {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB"
           if device.type == "cuda" else str(device))
    print(f"{args.run}: train {len(tr)} (tampered {int(tr.label.sum())}), val {len(va)} | {size}px | {gpu} | "
          f"batch {mcfg['batch']} = {accum} x {mb}", flush=True)
    train_loader = make_seg_loader(tr, args.data_root, size, mb, workers, train=True)
    val_loader = make_seg_loader(va, args.data_root, size, mb, workers, train=False)

    model = build_segmenter(mcfg, srm=run["srm"]).to(device)
    crit = build_loss(run["loss"], cfg["loss"])
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=mcfg["weight_decay"])
    steps_per_epoch = math.ceil(len(train_loader) / accum)  # optimiser steps
    total_steps = run["epochs"] * steps_per_epoch
    warmup = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(  # linear warm-up, then cosine decay
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))
    scaler = torch.amp.GradScaler(enabled=amp)

    start_epoch, best_f1, history = 0, -1.0, []
    last = os.path.join(ckpt_dir, "last.pt")
    if os.path.exists(last):  # resume after a disconnect
        st = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_epoch, best_f1, history = st["epoch"] + 1, st["best_f1"], st["history"]
        print(f"resuming from epoch {start_epoch}")

    t_start = time.time()
    for epoch in range(start_epoch, run["epochs"]):
        model.train()
        t0, losses = time.time(), []
        opt.zero_grad(set_to_none=True)
        for i, (x, y, _) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = crit(logits.float(), y)
            scaler.scale(loss / accum).backward()  # gradients add up over `accum` micro-batches
            losses.append(loss.item())
            if (i + 1) % accum == 0 or i + 1 == len(train_loader):
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step = i // accum
                if step % 100 == 0:
                    print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {np.mean(losses[-100 * accum:]):.4f}",
                          flush=True)
        val_loss, val_f1 = validate(model, val_loader, device, amp, crit)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss, "val_f1": val_f1,
               "lr": sched.get_last_lr()[0], "epoch_seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(f"epoch {epoch}: {row}", flush=True)
        if not (val_f1 <= best_f1):  # NaN (smoke data without tampered val images) counts as improvement
            best_f1 = val_f1 if not math.isnan(val_f1) else best_f1
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_f1": val_f1},
                       os.path.join(ckpt_dir, "best.pt"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_f1": best_f1, "history": history}, last)
        pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    best = torch.load(os.path.join(ckpt_dir, "best.pt"), map_location="cpu", weights_only=False)
    info = {"run": args.run, **run, "model_cfg": mcfg, "img_size": size, "n_train": len(tr), "n_val": len(va),
            "n_train_tampered": int(tr.label.sum()), "micro_batch": mb, "grad_accum_steps": accum, "best_epoch": best["epoch"], "best_val_f1": best["val_f1"],
            "train_minutes_this_session": round((time.time() - t_start) / 60, 1), "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "smoke": args.smoke,
            "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    open(os.path.join(ckpt_dir, "DONE"), "w").close()
    print(f"done: best epoch {best['epoch']} val F1 {best['val_f1']}")


if __name__ == "__main__":
    main()
