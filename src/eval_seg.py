"""Evaluate a trained Task 2 run on CASIA test (+ authentic images) and on CocoGlide (cross-dataset, no fine-tuning).

  python -m src.eval_seg --run A_unet [--smoke]

Metrics are computed at the ORIGINAL image resolution: the predicted probability map (network resolution) is
up-sampled bilinearly to the image size and compared with the cleaned ground-truth mask (src/data/seg_dataset.py).
Per image (tampered / fake images): pixel-F1 and IoU at threshold 0.5, exact pixel-AUC.
Per data set: mean F1 / IoU over tampered images, pooled pixel-AUC over all their pixels (HistogramAUC), and
image-level AUC with score = maximum of the predicted map (authentic / real images as negatives), as in the spec.

Outputs:
  results/task2/preds/<run>/<set>.csv             one row per image (metrics, image score, mask area, flags)
  results/task2/preds/<run>/<set>__summary.json   data-set level metrics
  features/task2_preds/<run>/<set>/<row>.png      predicted maps (uint8) of tampered images, for the figures
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.seg_dataset import load_mask, make_seg_loader
from src.train_seg import micro_batch
from src.data.splits_task2 import seg_set
from src.metrics import HistogramAUC, pixel_auc, pixel_f1, pixel_iou
from src.models.seg_models import build_segmenter
from src.train_seg import seg_config, smoke_rows
from src.utils import get_device, num_workers


def load_model(cfg, run_name, ckpt_dir, device):
    run = cfg["runs"][run_name]
    model = build_segmenter(cfg["models"][run["model"]], srm=run["srm"]).to(device)
    st = torch.load(os.path.join(ckpt_dir, run_name, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(st["model"])
    return model.eval()


@torch.no_grad()
def evaluate(model, df, root, size, batch, workers, device, thr, map_dir=None):
    amp = device.type == "cuda"
    loader = make_seg_loader(df, root, size, batch, workers, train=False)
    rows, hist = [], HistogramAUC()
    recs = df.reset_index(drop=True)
    if map_dir:
        os.makedirs(map_dir, exist_ok=True)
    for x, _, idx in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            prob = torch.sigmoid(model(x.to(device, non_blocking=True)).float())
        for k, i in enumerate(idx.tolist()):
            r = recs.iloc[i]
            with Image.open(os.path.join(root, r.path)) as im:
                w, h = im.size
            pm = F.interpolate(prob[k:k + 1], size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            gt = load_mask(root, r.mask_path, (w, h))
            out = {"path": r.path, "label": int(r.label), "generator": r.generator, "row": i,
                   "donor_in_train": bool(r.donor_in_train), "mask_area": float(gt.mean()),
                   "img_score": float(pm.max()), "pred_area": float((pm > thr).mean())}
            if gt.any():
                pred = pm > thr
                out.update(f1=pixel_f1(pred, gt), iou=pixel_iou(pred, gt), pix_auc=pixel_auc(gt, pm))
                hist.update(gt, pm)
                if map_dir:
                    Image.fromarray((pm * 255).round().astype(np.uint8)).save(os.path.join(map_dir, f"{i}.png"))
            rows.append(out)
    res = pd.DataFrame(rows)
    tp = res[res.label == 1]
    summary = {"n_tampered": int(len(tp)), "n_authentic": int((res.label == 0).sum()),
               "mean_f1": float(tp.f1.mean()), "mean_iou": float(tp.iou.mean()),
               "pixel_auc_pooled": hist.compute(), "mean_pixel_auc_per_image": float(tp.pix_auc.mean()),
               "image_auc": pixel_auc(res.label.values == 1, res.img_score.values), "threshold": thr}
    return res, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task2.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", default="features/splits/task2_splits.csv")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data") + "/raw")
    ap.add_argument("--ckpt-dir", default="checkpoints/task2")
    ap.add_argument("--results", default="results/task2")
    ap.add_argument("--maps", default="features/task2_preds")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = seg_config(args.config, args.smoke)
    device = get_device()
    workers = 0 if args.smoke else num_workers(cfg["num_workers"])
    splits = pd.read_csv(args.splits, low_memory=False)
    out_dir = os.path.join(args.results, "preds", args.run)
    os.makedirs(out_dir, exist_ok=True)
    model = None
    for name in cfg["eval"]["sets"]:
        summ_path = os.path.join(out_dir, f"{name}__summary.json")
        if os.path.exists(summ_path):
            print(f"[skip] {summ_path}")
            continue
        if model is None:
            model = load_model(cfg, args.run, args.ckpt_dir, device)
        df = seg_set(splits, name)
        if args.smoke:
            df = smoke_rows(df, 16, cfg["seed"])
        res, summary = evaluate(model, df, args.data_root, cfg["img_size"], micro_batch(cfg["models"][cfg["runs"][args.run]["model"]], device),
                                workers, device, cfg["eval"]["threshold"], os.path.join(args.maps, args.run, name))
        res.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
        summary.update(run=args.run, eval_set=name, smoke=args.smoke)
        with open(summ_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"{args.run} | {name}: F1 {summary['mean_f1']:.4f} IoU {summary['mean_iou']:.4f} "
              f"pixel-AUC {summary['pixel_auc_pooled']:.4f} image-AUC {summary['image_auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
