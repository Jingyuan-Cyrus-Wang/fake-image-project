"""Task 1 tables and figures, computed ONLY from the saved per-image predictions in results/task1/preds/.
Runs anywhere (Colab or locally after copying results/), takes seconds, and never touches a model.

  python -m src.report_task1 [--results results/task1]

Outputs (results/task1/):
  metrics_in_distribution.csv, roc_cifake.png, roc_genimage.png, confusion_matrices.png
  per_generator_auc.csv / .png                (all-generator models, AUC per generator)
  cross_generator_auc.csv, cross_generator.png
  robustness.csv, robustness.png
  bias_experiment.csv, bias_experiment.png
  attribution_confusion.csv, attribution.png
  training_curves.png, summary.json
"""
import argparse
import glob
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src.eda import PALETTE  # also applies the shared matplotlib style
from src.metrics import binary_metrics

GENERATORS = ["ADM", "BigGAN", "GLIDE", "Midjourney", "SD1.5", "VQDM", "Wukong"]
MODELS = {  # run prefix -> (display name, colour). Fixed order = fixed colour (never re-assigned).
    "A": ("A: ResNet-50 (fine-tuned)", PALETTE[0]),
    "B_l14": ("B: CLIP ViT-L/14 + linear", PALETTE[1]),
    "B_b16": ("B: CLIP ViT-B/16 + linear", PALETTE[2]),
    "C": ("C: dual-branch RGB+FFT (ours)", PALETTE[3]),
    "C_rgb": ("C ablation: RGB branch only", PALETTE[4]),
    "C_fft": ("C ablation: FFT branch only", PALETTE[5]),
}
RUNS = {  # dataset -> {model key: run name}
    "cifake": {"A": "A_cifake", "B_l14": "B_l14_cifake", "B_b16": "B_b16_cifake", "C": "C_cifake"},
    "genimage": {"A": "A_genimage", "B_l14": "B_l14_genimage", "B_b16": "B_b16_genimage", "C": "C_genimage",
                 "C_rgb": "C_genimage_rgb", "C_fft": "C_genimage_fft"},
}


class Report:
    def __init__(self, results):
        self.res = results
        self.pred_dir = os.path.join(results, "preds")
        self.summary = {}

    def load(self, run, eval_set, variant="none"):
        f = os.path.join(self.pred_dir, run, f"{eval_set}__{variant}.csv")
        return pd.read_csv(f) if os.path.exists(f) else None

    def save(self, fig, name):
        fig.savefig(os.path.join(self.res, f"{name}.png"))
        plt.close(fig)

    # ------------------------------------------------------------------ 1. in-distribution
    def in_distribution(self):
        rows, curves = [], {"cifake": [], "genimage": []}
        for ds, runs in RUNS.items():
            eval_name = "cifake_test" if ds == "cifake" else "unb_test"
            for key, run in runs.items():
                d = self.load(run, eval_name)
                if d is None:
                    continue
                rows.append({"dataset": ds, "model": MODELS[key][0], "run": run, "test_set": "full",
                             **binary_metrics(d.label, d.prob)})
                if ds == "cifake":
                    dd = d[~d.dup_in_train.astype(bool)]
                    rows.append({"dataset": ds, "model": MODELS[key][0], "run": run, "test_set": "dedup",
                                 **binary_metrics(dd.label, dd.prob)})
                curves[ds].append((key, d))
        t = pd.DataFrame(rows)
        if t.empty:
            return t
        t.to_csv(os.path.join(self.res, "metrics_in_distribution.csv"), index=False)
        for ds, title in [("cifake", "CIFAKE test (20,000 images)"), ("genimage", "Unbiased Tiny GenImage test")]:
            if not curves[ds]:
                continue
            fig, ax = plt.subplots(figsize=(5, 4.6))
            for key, d in curves[ds]:
                if d.label.nunique() < 2:
                    continue
                fpr, tpr, _ = roc_curve(d.label, d.prob)
                auc = roc_auc_score(d.label, d.prob)
                ax.plot(fpr, tpr, color=MODELS[key][1], linewidth=2, linestyle="--" if "_" in key and key.startswith("C") else "-",
                        label=f"{MODELS[key][0]} (AUC {auc:.3f})")
            ax.plot([0, 1], [0, 1], color="#8a8984", linewidth=1, linestyle=":")
            ax.set_xlabel("false positive rate (real called fake)")
            ax.set_ylabel("true positive rate (fake detected)")
            ax.set_title(f"ROC – {title}")
            ax.legend(fontsize=7, loc="lower right")
            self.save(fig, f"roc_{ds}")
        # confusion matrices of the four main models
        main = [(ds, key, d) for ds in curves for key, d in curves[ds] if key in ("A", "B_l14", "B_b16", "C")]
        if main:
            fig, ax = plt.subplots(2, 4, figsize=(13, 6.2))
            ax = np.array(ax).reshape(2, 4)
            for a in ax.ravel():
                a.axis("off")
            for ds_i, ds in enumerate(["cifake", "genimage"]):
                for d_i, key in enumerate(["A", "B_l14", "B_b16", "C"]):
                    m = [d for dsx, k, d in main if dsx == ds and k == key]
                    if not m:
                        continue
                    d = m[0]
                    cm = confusion_matrix(d.label, (d.prob > 0.5).astype(int), labels=[0, 1])
                    a = ax[ds_i, d_i]
                    a.axis("on")
                    a.imshow(cm / cm.sum(1, keepdims=True).clip(min=1), cmap="Blues", vmin=0, vmax=1)
                    for (i, j), v in np.ndenumerate(cm):
                        frac = v / max(cm[i].sum(), 1)
                        a.text(j, i, f"{v:,}\n({frac:.1%})", ha="center", va="center", fontsize=8,
                               color="white" if frac > 0.6 else "#0b0b0b")
                    a.set_xticks([0, 1], ["real", "fake"])
                    a.set_yticks([0, 1], ["real", "fake"])
                    a.set_xlabel("predicted")
                    a.set_ylabel("true")
                    a.grid(False)
                    a.set_title(f"{'CIFAKE' if ds == 'cifake' else 'GenImage'} – {MODELS[key][0]}", fontsize=8)
            self.save(fig, "confusion_matrices")
        self.summary["in_distribution"] = t[t.test_set == "full"][["dataset", "model", "accuracy", "f1", "roc_auc"]].round(4).to_dict(orient="records")
        return t

    # ------------------------------------------------------------------ 2. per generator (all-generator models)
    def per_generator(self):
        rows = []
        for key, run in RUNS["genimage"].items():
            d = self.load(run, "unb_test")
            if d is None:
                continue
            real = d[d.label == 0]
            for g in GENERATORS:
                f = d[d.generator == g]
                if len(f) == 0 or len(real) == 0:
                    continue
                s = pd.concat([real, f])
                rows.append({"model": MODELS[key][0], "generator": g, "auc": roc_auc_score(s.label, s.prob),
                             "fake_recall": float((f.prob > 0.5).mean()), "real_accuracy": float((real.prob <= 0.5).mean())})
        t = pd.DataFrame(rows)
        if t.empty:
            return t
        t.to_csv(os.path.join(self.res, "per_generator_auc.csv"), index=False)
        fig, ax = plt.subplots(figsize=(11, 3.8))
        keys = [k for k in RUNS["genimage"] if MODELS[k][0] in set(t.model)]
        w = 0.8 / len(keys)
        for i, k in enumerate(keys):
            d = t[t.model == MODELS[k][0]].set_index("generator").reindex(GENERATORS)
            ax.bar(np.arange(len(GENERATORS)) + (i - (len(keys) - 1) / 2) * w, d.fake_recall, w * 0.92,
                   color=MODELS[k][1], label=MODELS[k][0])
        ax.set_xticks(np.arange(len(GENERATORS)), GENERATORS)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("share of fakes detected (recall)")
        ax.set_title("Models trained on all generators: detection rate per generator (Unbiased GenImage test)")
        ax.legend(fontsize=7, ncol=3, loc="lower left")
        self.save(fig, "per_generator_recall")
        return t

    # ------------------------------------------------------------------ 3. cross-generator generalisation
    def cross_generator(self):
        rows = []

        def score(run, train_gen, model):
            d = self.load(run, "unb_test")
            if d is None:
                return
            real = d[d.label == 0]
            for g in GENERATORS:
                f = d[d.generator == g]
                if len(f) and len(real):
                    s = pd.concat([real, f])
                    rows.append({"model": model, "train_generator": train_gen, "test_generator": g,
                                 "auc": roc_auc_score(s.label, s.prob), "fake_recall": float((f.prob > 0.5).mean()),
                                 "real_accuracy": float((real.prob <= 0.5).mean())})

        for bb in ("B_l14", "B_b16"):
            for g in GENERATORS:
                score(f"{bb}_gen_{g}", g, MODELS[bb][0])
        score("A_sd15", "SD1.5", MODELS["A"][0])
        score("C_sd15", "SD1.5", MODELS["C"][0])
        t = pd.DataFrame(rows)
        if t.empty:
            return t
        t.to_csv(os.path.join(self.res, "cross_generator_auc.csv"), index=False)
        full = [m for m in (MODELS["B_l14"][0], MODELS["B_b16"][0]) if (t.model == m).sum() > len(GENERATORS)]
        rows_only = [m for m in t.model.unique() if m not in full]
        fig = plt.figure(figsize=(6.2 * max(1, len(full)) + 0.5, 6.2 + 0.55 * max(1, len(rows_only) + 1)))
        gs = fig.add_gridspec(2, max(1, len(full)), height_ratios=[6, 0.55 * (len(rows_only) + 1) + 0.6], hspace=0.45)
        im = None
        for i, m in enumerate(full):
            a = fig.add_subplot(gs[0, i])
            mat = t[t.model == m].pivot(index="train_generator", columns="test_generator", values="auc").reindex(index=GENERATORS, columns=GENERATORS)
            im = self._heat(a, mat, f"{m}\n(train on one generator, test on each)")
            a.set_ylabel("trained on")
        a = fig.add_subplot(gs[1, :])
        row_models = rows_only + [m for m in full]
        mat = pd.DataFrame([t[(t.model == m) & (t.train_generator == "SD1.5")].set_index("test_generator").auc.reindex(GENERATORS)
                            for m in row_models], index=[f"{m} – trained on SD1.5" for m in row_models])
        im = self._heat(a, mat, "All models trained on SD1.5 only")
        a.set_xlabel("tested on")
        fig.colorbar(im, ax=fig.axes, shrink=0.6, label="ROC-AUC (fakes of test generator vs. all real test images)")
        self.save(fig, "cross_generator")
        sd = t[t.train_generator == "SD1.5"]
        self.summary["cross_generator_trained_on_SD1.5_mean_auc_other_generators"] = (
            sd[sd.test_generator != "SD1.5"].groupby("model").auc.mean().round(4).to_dict())
        return t

    @staticmethod
    def _heat(ax, mat, title):
        im = ax.imshow(mat.values.astype(float), cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")
        for (i, j), v in np.ndenumerate(mat.values.astype(float)):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.85 else "#0b0b0b")
        ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=30, ha="right")
        ax.set_yticks(range(mat.shape[0]), mat.index, fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.grid(False)
        return im

    # ------------------------------------------------------------------ 4. robustness
    def robustness(self):
        rows = []
        for key, run in RUNS["genimage"].items():
            if key in ("C_rgb", "C_fft"):
                continue
            base = self.load(run, "unb_test")
            if base is None:
                continue
            rows.append({"model": MODELS[key][0], "kind": "none", "value": None, **binary_metrics(base.label, base.prob)})
            for f in sorted(glob.glob(os.path.join(self.pred_dir, run, "unb_test_robustness__*.csv"))):
                variant = os.path.basename(f).split("__")[1][:-4]
                kind, value = variant.split("_", 1)
                d = pd.read_csv(f)
                rows.append({"model": MODELS[key][0], "kind": kind, "value": float(value), **binary_metrics(d.label, d.prob)})
        t = pd.DataFrame(rows)
        if t.empty:
            return t
        t.to_csv(os.path.join(self.res, "robustness.csv"), index=False)
        fig, ax = plt.subplots(2, 3, figsize=(14, 7), sharey="row")
        specs = [("jpeg", "JPEG re-compression quality", "as stored\n(q96)"), ("scale", "down-scaling factor", "1.0"),
                 ("blur", "Gaussian blur sigma (px)", "0")]
        for col, (kind, xlabel, clean_label) in enumerate(specs):
            for key in ("A", "B_l14", "B_b16", "C"):
                m = t[t.model == MODELS[key][0]]
                if m.empty:
                    continue
                base = m[m.kind == "none"]
                # strongest perturbation on the right: JPEG 100 -> 50, scale 0.75 -> 0.25, blur 0.5 -> 3
                d = m[m.kind == kind].sort_values("value", ascending=(kind == "blur"))
                labels = [clean_label] + [f"{v:g}" for v in d.value]
                for row, metric in enumerate(["balanced_accuracy", "roc_auc"]):
                    ys = base[metric].tolist() + d[metric].tolist()
                    ax[row, col].plot(range(len(ys)), ys, marker="o", markersize=5, linewidth=2,
                                      color=MODELS[key][1], label=MODELS[key][0])
                    ax[row, col].set_xticks(range(len(labels)), labels, fontsize=7)
            for row, metric in enumerate(["balanced accuracy", "ROC-AUC"]):
                ax[row, col].set_xlabel(xlabel)
                ax[row, col].set_ylabel(metric)
        ax[0, 0].legend(fontsize=7, loc="lower left")
        fig.subplots_adjust(hspace=0.45)
        fig.suptitle("Robustness on the Unbiased GenImage test set (models trained on all generators, no perturbation in training)")
        self.save(fig, "robustness")
        return t

    # ------------------------------------------------------------------ 5. bias experiment
    def bias(self):
        rows = []
        for run, trained in [("A_orig_sd15", "original (fake=PNG, real=JPEG)"), ("A_sd15", "unbiased (all JPEG q96)")]:
            for f in sorted(glob.glob(os.path.join(self.pred_dir, run, "orig_test_bias__*.csv"))):
                variant = os.path.basename(f).split("__")[1][:-4]
                d = pd.read_csv(f)
                q = 101 if variant == "none" else int(float(variant.split("_")[1]))
                real, fake = d[d.label == 0], d[d.label == 1]
                rows.append({"trained_on": trained, "run": run, "variant": variant, "jpeg_q": q,
                             "real_correct": float((real.prob <= 0.5).mean()), "fake_detected": float((fake.prob > 0.5).mean()),
                             "mean_p_fake_real": float(real.prob.mean()), "mean_p_fake_fake": float(fake.prob.mean()),
                             **binary_metrics(d.label, d.prob)})
        t = pd.DataFrame(rows)
        if t.empty:
            return t
        t.to_csv(os.path.join(self.res, "bias_experiment.csv"), index=False)
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for i, (trained, d) in enumerate(t.groupby("trained_on", sort=False)):
            d = d.sort_values("jpeg_q", ascending=False)
            x = np.arange(len(d))
            labels = ["as stored\n(fake PNG,\nreal JPEG)" if q == 101 else f"q{q}" for q in d.jpeg_q]
            for a, metric, title in [(ax[0], "fake_detected", "Fake images detected"),
                                     (ax[1], "real_correct", "Real images called real"),
                                     (ax[2], "balanced_accuracy", "Balanced accuracy")]:
                a.plot(x, d[metric], marker="o", markersize=6, linewidth=2, color=PALETTE[i], label=f"trained on {trained}")
                a.set_xticks(x, labels, fontsize=7)
                a.set_ylim(-0.03, 1.03)
                a.set_title(title)
                a.set_xlabel("all test images re-saved as JPEG at quality q")
        ax[0].set_ylabel("share")
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.08))
        fig.suptitle("Bias experiment – ResNet-50 trained on SD1.5 vs real, original vs unbiased Tiny GenImage; "
                     "tested on the original SD1.5 test images", fontsize=10)
        self.save(fig, "bias_experiment")
        self.summary["bias_experiment"] = t[["trained_on", "variant", "fake_detected", "real_correct", "balanced_accuracy"]].round(4).to_dict(orient="records")
        # the other direction: the original-trained model on unbiased (all-JPEG) SD1.5 fakes
        d = self.load("A_orig_sd15", "unb_test")
        if d is not None:
            s = d[(d.label == 0) | (d.generator == "SD1.5")]
            self.summary["bias_original_model_on_unbiased_SD1.5_test"] = {k: round(v, 4) if isinstance(v, float) else v
                                                                         for k, v in binary_metrics(s.label, s.prob).items()}
        return t

    # ------------------------------------------------------------------ 6. source attribution
    def attribution(self):
        out = {}
        for bb in ("B_l14", "B_b16"):
            f = os.path.join(self.pred_dir, f"{bb}_attribution", "unb_test__none.csv")
            if not os.path.exists(f):
                continue
            d = pd.read_csv(f)
            classes = ["real"] + GENERATORS
            cm = confusion_matrix(d.generator, d.pred, labels=classes)
            pd.DataFrame(cm, index=classes, columns=classes).to_csv(os.path.join(self.res, f"attribution_confusion_{bb}.csv"))
            out[bb] = {"accuracy": float((d.generator == d.pred).mean()), "n": len(d)}
            fig, ax = plt.subplots(figsize=(6.4, 5.6))
            norm = cm / cm.sum(1, keepdims=True).clip(min=1)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for (i, j), v in np.ndenumerate(norm):
                if cm[i, j]:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "#0b0b0b")
            ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
            ax.set_yticks(range(len(classes)), classes)
            ax.set_xlabel("predicted source")
            ax.set_ylabel("true source")
            ax.grid(False)
            ax.set_title(f"Source attribution – {MODELS[bb][0]}\n8 classes, accuracy {out[bb]['accuracy']:.3f}", fontsize=9)
            self.save(fig, f"attribution_{bb}")
        self.summary["attribution"] = out
        return out

    # ------------------------------------------------------------------ 7. training curves
    def training_curves(self):
        files = sorted(glob.glob(os.path.join(self.res, "runs", "*", "history.csv")))
        if not files:
            return
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
        for i, f in enumerate(files):
            run = os.path.basename(os.path.dirname(f))
            h = pd.read_csv(f)
            col = PALETTE[i % len(PALETTE)] if i < len(PALETTE) else "#52514e"
            ls = "-" if i < len(PALETTE) else "--"
            ax[0].plot(h.epoch, h.train_loss, marker="o", markersize=4, linewidth=2, color=col, linestyle=ls, label=run)
            ax[1].plot(h.epoch, h.val_auc, marker="o", markersize=4, linewidth=2, color=col, linestyle=ls, label=run)
        ax[0].set_title("training loss")
        ax[1].set_title("validation ROC-AUC")
        for a in ax:
            a.set_xlabel("epoch")
        ax[1].legend(fontsize=7, ncol=2)
        self.save(fig, "training_curves")

    def run_all(self):
        for f in (self.in_distribution, self.per_generator, self.cross_generator, self.robustness, self.bias,
                  self.attribution, self.training_curves):
            f()
        with open(os.path.join(self.res, "summary.json"), "w") as fh:
            json.dump(self.summary, fh, indent=2, default=float)
        print(json.dumps(self.summary, indent=1, default=float)[:3000])


if __name__ == "__main__":
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/task1")
    Report(ap.parse_args().results).run_all()
