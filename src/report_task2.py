"""Task 2 tables and figures, computed ONLY from saved outputs of src/eval_seg.py (per-image CSVs, summaries and
predicted maps). Never runs a model.

  python -m src.report_task2 [--results results/task2] [--maps features/task2_preds] [--data-root data/raw]

Outputs (results/task2/):
  metrics_main.csv           every run x eval set: F1, IoU, pixel-AUC, image-AUC (+ CASIA without shared donors)
  main_metrics.png           Model A vs Model B on CASIA test and CocoGlide
  ablation.csv / .png        loss ablation (Dice+Focal vs BCE) and SRM ablation, U-Net
  area_buckets.csv / .png    F1 by tampered-area bucket (small / medium / large)
  training_curves.png        validation F1 per epoch
  qualitative.png            image / ground truth / Model A / Model B, best, typical and failure cases
  summary.json
"""
import argparse
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data.seg_dataset import load_mask
from src.eda import PALETTE  # also applies the shared matplotlib style
from src.utils import load_config

RUNS = {  # run -> (display name, colour); fixed order = fixed colour
    "A_unet": ("A: U-Net R34 (Dice+Focal)", PALETTE[0]),
    "B_segformer": ("B: SegFormer-B2 (Dice+Focal)", PALETTE[1]),
    "A_unet_bce": ("A ablation: BCE loss", PALETTE[2]),
    "A_unet_srm": ("A ablation: + SRM input", PALETTE[3]),
}
SETS = {"casia_test": "CASIA v2.0 test (in-domain)", "cocoglide": "CocoGlide (cross-dataset, diffusion inpainting)"}
METRICS = {"mean_f1": "pixel-F1", "mean_iou": "IoU", "pixel_auc_pooled": "pixel-AUC", "image_auc": "image-AUC"}


class Report:
    def __init__(self, results, maps, data_root, cfg):
        self.res, self.maps, self.root, self.cfg = results, maps, data_root, cfg
        self.summary = {}

    def per_image(self, run, s):
        f = os.path.join(self.res, "preds", run, f"{s}.csv")
        return pd.read_csv(f) if os.path.exists(f) else None

    def save(self, fig, name):
        fig.savefig(os.path.join(self.res, f"{name}.png"))
        plt.close(fig)

    def runs(self):
        return [r for r in RUNS if os.path.exists(os.path.join(self.res, "preds", r))]

    # ------------------------------------------------------------------ main table
    def main_table(self):
        rows = []
        for run in self.runs():
            for s in SETS:
                f = os.path.join(self.res, "preds", run, f"{s}__summary.json")
                if not os.path.exists(f):
                    continue
                d = json.load(open(f))
                row = {"run": run, "model": RUNS[run][0], "eval_set": s, **{k: d[k] for k in
                       ["n_tampered", "n_authentic", "mean_f1", "mean_iou", "pixel_auc_pooled",
                        "mean_pixel_auc_per_image", "image_auc"]}}
                if s == "casia_test":  # robustness check: drop test images whose donor image is in training
                    p = self.per_image(run, s)
                    clean = p[(p.label == 1) & ~p.donor_in_train]
                    row["mean_f1_no_shared_donor"], row["n_no_shared_donor"] = clean.f1.mean(), len(clean)
                rows.append(row)
        self.table = pd.DataFrame(rows)
        self.table.to_csv(os.path.join(self.res, "metrics_main.csv"), index=False)
        self.summary["metrics"] = self.table.round(4).to_dict(orient="records")
        return self.table

    def bars(self, runs, name, title):
        t = self.table[self.table.run.isin(runs)]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
        for ax, s in zip(axes, SETS):
            d = t[t.eval_set == s].set_index("run")
            x = np.arange(len(METRICS))
            w = 0.8 / max(1, len(runs))
            for j, run in enumerate([r for r in runs if r in d.index]):
                vals = d.loc[run, list(METRICS)].astype(float).values
                b = ax.bar(x + (j - (len(runs) - 1) / 2) * w, vals, w * 0.92, color=RUNS[run][1], label=RUNS[run][0])
                ax.bar_label(b, fmt="%.2f", fontsize=6.5, padding=1)
            ax.set_xticks(x, list(METRICS.values()))
            ax.set_ylim(0, 1.08)
            ax.set_title(SETS[s], fontsize=9)
        axes[0].set_ylabel("score")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=len(runs), frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=8)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        self.save(fig, name)

    # ------------------------------------------------------------------ ablations
    def ablation(self):
        runs = [r for r in ["A_unet", "A_unet_bce", "A_unet_srm"] if r in self.runs()]
        t = self.table[self.table.run.isin(runs)][["run", "eval_set", *METRICS]]
        t.to_csv(os.path.join(self.res, "ablation.csv"), index=False)
        self.summary["ablation"] = t.round(4).to_dict(orient="records")
        self.bars(runs, "ablation", "U-Net ablations: loss (Dice+Focal vs BCE) and SRM noise-residual input")

    # ------------------------------------------------------------------ manipulation type x shared donor
    def by_type(self):
        """CASIA test F1 by manipulation type (from the file name: Tp_S = copy-move, Tp_D = splicing) and by whether
        the donor image of a splice is in the training split. Separates "copy-move is harder" from "a seen donor
        makes the pasted region easier" - both lower `mean_f1_no_shared_donor`."""
        rows = []
        for run in self.runs():
            p = self.per_image(run, "casia_test")
            if p is None:
                continue
            p = p[p.label == 1].copy()
            name = p.path.astype(str).str.split("/").str[-1]
            p["kind"] = np.where(name.str.startswith("Tp_S_"), "copy-move",
                                 np.where(name.str.startswith("Tp_D_"), "splicing", "other"))
            for (kind, shared), d in p.groupby(["kind", "donor_in_train"]):
                rows.append({"run": run, "kind": kind, "donor_in_train": bool(shared), "n": len(d),
                             "mean_f1": d.f1.mean(), "mean_iou": d.iou.mean()})
        t = pd.DataFrame(rows)
        t.to_csv(os.path.join(self.res, "f1_by_type.csv"), index=False)
        self.summary["f1_by_type"] = t.round(4).to_dict(orient="records")
        return t

    # ------------------------------------------------------------------ area buckets
    def area_buckets(self):
        buckets = self.cfg["eval"]["area_buckets"]
        rows = []
        for run in self.runs():
            for s in SETS:
                p = self.per_image(run, s)
                if p is None:
                    continue
                p = p[p.label == 1]
                for b, (lo, hi) in buckets.items():
                    d = p[(p.mask_area >= lo) & (p.mask_area < hi)]
                    rows.append({"run": run, "eval_set": s, "bucket": b, "area_range": f"{lo:.0%}-{min(hi, 1):.0%}",
                                 "n": len(d), "mean_f1": d.f1.mean(), "mean_iou": d.iou.mean()})
        t = pd.DataFrame(rows)
        t.to_csv(os.path.join(self.res, "area_buckets.csv"), index=False)
        self.summary["area_buckets"] = t.round(4).to_dict(orient="records")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
        runs = self.runs()
        for ax, s in zip(axes, SETS):
            d = t[t.eval_set == s]
            x = np.arange(len(buckets))
            w = 0.8 / len(runs)
            for j, run in enumerate(runs):
                v = d[d.run == run].set_index("bucket").reindex(list(buckets))
                ax.bar(x + (j - (len(runs) - 1) / 2) * w, v.mean_f1.values, w * 0.92, color=RUNS[run][1],
                       label=RUNS[run][0])
            n = d[d.run == runs[0]].set_index("bucket").reindex(list(buckets))
            ax.set_xticks(x, [f"{b}\n{r} (n={k})" for b, r, k in zip(buckets, n.area_range, n.n)], fontsize=7.5)
            ax.set_title(SETS[s], fontsize=9)
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("mean pixel-F1")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=len(runs), frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=8)
        fig.suptitle("Localization quality by size of the tampered region (fraction of image pixels)", fontsize=10)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        self.save(fig, "area_buckets")

    # ------------------------------------------------------------------ training curves
    def training_curves(self):
        fig, ax = plt.subplots(figsize=(6, 3.4))
        for run in self.runs():
            f = os.path.join(self.res, "runs", run, "history.csv")
            if os.path.exists(f):
                h = pd.read_csv(f)
                ax.plot(h.epoch + 1, h.val_f1, color=RUNS[run][1], lw=2, marker="o", ms=3, label=RUNS[run][0])
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation pixel-F1 (tampered images)")
        ax.legend(fontsize=7, frameon=False)
        ax.set_title("CASIA validation F1 during training", fontsize=10)
        self.save(fig, "training_curves")

    # ------------------------------------------------------------------ qualitative grid
    def pick(self, k):
        """Examples chosen by Model A's per-image F1: best, typical (median) and failures, CASIA and CocoGlide."""
        out = []
        for s in SETS:
            p = self.per_image("A_unet", s)
            if p is None:
                continue
            p = p[p.label == 1].sort_values("f1")
            mid = len(p) // 2
            for case, d in [("best", p.tail(k)[::-1]), ("typical", p.iloc[max(0, mid - k // 2): mid - k // 2 + k]),
                            ("failure", p.head(k))]:
                out += [(s, case, r) for r in d.itertuples()]
        return out

    def qualitative(self):
        k = self.cfg["eval"]["qualitative_per_case"]
        examples = self.pick(k)
        models = [r for r in ["A_unet", "B_segformer"] if r in self.runs()]
        if not examples:
            return
        n = len(examples)
        fig, ax = plt.subplots(2 + len(models), n, figsize=(1.45 * n, 1.55 * (2 + len(models))))
        ax = np.array(ax).reshape(2 + len(models), n)
        for j, (s, case, r) in enumerate(examples):
            with Image.open(os.path.join(self.root, r.path)) as im:
                img = np.asarray(im.convert("RGB"))
            gt = load_mask(self.root, self._mask_of(r.path), (img.shape[1], img.shape[0]))
            ax[0, j].imshow(img)
            ax[0, j].set_title(f"{'CASIA' if s == 'casia_test' else 'CocoGlide'}: {case}\narea {r.mask_area:.1%}",
                               fontsize=6)
            ax[1, j].imshow(gt, cmap="gray", vmin=0, vmax=1)
            for i, run in enumerate(models):
                f = os.path.join(self.maps, run, s, f"{int(r.row)}.png")
                pm = np.asarray(Image.open(f)) / 255.0 if os.path.exists(f) else np.zeros(gt.shape)
                f1 = self.per_image(run, s).set_index("row").f1.get(int(r.row), np.nan)
                ax[2 + i, j].imshow(pm, cmap="gray", vmin=0, vmax=1)
                ax[2 + i, j].set_title(f"F1 {f1:.2f}", fontsize=6)
        for a in ax.ravel():
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        for i, lab in enumerate(["image", "ground truth"] + [RUNS[m][0].split(" (")[0] for m in models]):
            ax[i, 0].set_ylabel(lab, fontsize=7)
        fig.suptitle("Predicted tampering probability (white = tampered). Cases chosen by Model A's F1", fontsize=9)
        fig.tight_layout()
        self.save(fig, "qualitative")

    def _mask_of(self, path):
        if not hasattr(self, "_masks"):
            sp = pd.read_csv(self.splits, low_memory=False)
            self._masks = dict(zip(sp.path, sp.mask_path))
        return self._masks.get(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task2.yaml")
    ap.add_argument("--results", default="results/task2")
    ap.add_argument("--maps", default="features/task2_preds")
    ap.add_argument("--splits", default="features/splits/task2_splits.csv")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data") + "/raw")
    ap.add_argument("--no-qualitative", action="store_true",
                    help="skip the qualitative grid (needs the images and prediction maps, i.e. Colab)")
    args = ap.parse_args()
    matplotlib.use("Agg")
    rep = Report(args.results, args.maps, args.data_root, load_config(args.config))
    rep.splits = args.splits
    t = rep.main_table()
    print(t.round(4).to_string())
    rep.bars([r for r in ["A_unet", "B_segformer"] if r in rep.runs()], "main_metrics",
             "Task 2: Model A (U-Net) vs Model B (SegFormer), trained on CASIA only")
    rep.ablation()
    rep.area_buckets()
    print(rep.by_type().round(4).to_string())
    rep.training_curves()
    if not args.no_qualitative:
        rep.qualitative()
    with open(os.path.join(args.results, "summary.json"), "w") as f:
        json.dump(rep.summary, f, indent=2, default=float)
    print("saved figures and tables to", args.results)


if __name__ == "__main__":
    main()
