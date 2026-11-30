"""Exploratory data analysis: one function per figure/table of notebooks/01_eda.ipynb.

Every function
  * reads the per-file indexes built by src/data/build_index.py (plus pixels for a sample),
  * saves its figure (PNG) or table (CSV) to results/eda/,
  * returns a small dict of numbers, which the notebook collects into results/eda/eda_stats.json.
The interpretation text in the notebook and report is written from those saved numbers.
"""
import json
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "axes.titleweight": "bold", "axes.titlesize": 10,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "legend.frameon": False,
})

# Categorical palette (validated default from the dataviz guide), always assigned in this fixed order.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GENERATORS = ["ADM", "BigGAN", "GLIDE", "Midjourney", "SD1.5", "VQDM", "Wukong"]
GROUP_ORDER = ["real"] + GENERATORS          # real is always slot 1 (blue)
GROUP_COLOR = dict(zip(GROUP_ORDER, PALETTE))
REAL, FAKE = PALETTE[0], PALETTE[1]          # two-class plots: real = blue, fake = orange
SEED = 42


class EDA:
    def __init__(self, index_dir, data_root, out_dir="results/eda", n_sample=300):
        self.root = Path(data_root)
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.n = n_sample
        self.ix = {p.stem: pd.read_parquet(p) for p in sorted(Path(index_dir).glob("*.parquet"))}
        self.stats = {}

    # ------------------------------------------------------------------ helpers
    def save(self, fig, name):
        fig.savefig(self.out / f"{name}.png")
        return fig

    def record(self, key, value):
        self.stats[key] = value
        return value

    def dump_stats(self):
        with open(self.out / "eda_stats.json", "w") as f:
            json.dump(self.stats, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    def load_rgb(self, rel):
        with Image.open(self.root / rel) as im:
            return im.convert("RGB")

    def sample(self, df, by, n=None, seed=SEED):
        n = n or self.n
        # shuffle once, then keep the first n rows of every group = random sample of n per group
        return df[df.readable].sample(frac=1, random_state=seed).groupby(by).head(n)

    # ------------------------------------------------------------------ 1. schema + missing values
    def schema(self):
        """One table per dataset: column, dtype, example value, number of missing values."""
        tables = {}
        for name, df in self.ix.items():
            t = pd.DataFrame({
                "column": df.columns,
                "dtype": [str(df[c].dtype) for c in df.columns],
                "example": [str(df[c].dropna().iloc[0])[:60] if df[c].notna().any() else "" for c in df.columns],
                "n_missing": [int(df[c].isna().sum()) for c in df.columns],
            })
            t.to_csv(self.out / f"schema_{name}.csv", index=False)
            tables[name] = t
        self.record("records_per_dataset", {k: len(v) for k, v in self.ix.items()})
        return tables

    # ------------------------------------------------------------------ 2. record counts
    def counts(self):
        cf, ub, tg = self.ix["cifake"], self.ix["unbiased_tiny_genimage"], self.ix["tiny_genimage"]
        ca, cg = self.ix["casia"], self.ix["cocoglide"]
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
        # CIFAKE: split x class
        c = cf.groupby(["orig_split", "label"]).size().unstack().reindex(["train", "test"])
        self._bars(ax[0], c.index, [c[0], c[1]], ["real (CIFAR-10)", "fake (SD 1.4)"], [REAL, FAKE])
        ax[0].set_title("CIFAKE")
        # Unbiased GenImage: real pool + each generator
        u = ub.groupby("generator").size().reindex(GROUP_ORDER).fillna(0)
        ax[1].bar(u.index, u.values, color=[GROUP_COLOR[g] for g in u.index], width=0.7)
        self._label_bars(ax[1])
        ax[1].set_title("Unbiased Tiny GenImage (no official split)")
        ax[1].tick_params(axis="x", rotation=35)
        # Original Tiny GenImage: per generator subset, real vs fake (train + val)
        t = tg.groupby(["subset", "label"]).size().unstack().reindex(GENERATORS)
        self._bars(ax[2], t.index, [t[0], t[1]], ["real (ImageNet)", "fake"], [REAL, FAKE])
        ax[2].set_title("Tiny GenImage original (train+val per subset)")
        ax[2].tick_params(axis="x", rotation=35)
        for a in ax:
            a.set_ylabel("images")
        self.save(fig, "counts_task1")

        fig2, ax2 = plt.subplots(1, 2, figsize=(9, 3.4))
        k = ca.groupby("generator").size().reindex(["authentic", "splicing", "copy-move"])
        ax2[0].bar(k.index, k.values, color=[REAL, FAKE, PALETTE[2]], width=0.6)
        self._label_bars(ax2[0])
        ax2[0].set_title("CASIA v2.0")
        g = cg.groupby("label").size()
        ax2[1].bar(["real", "GLIDE-inpainted"], [g.get(0, 0), g.get(1, 0)], color=[REAL, FAKE], width=0.5)
        self._label_bars(ax2[1])
        ax2[1].set_title("CocoGlide")
        for a in ax2:
            a.set_ylabel("images")
        self.save(fig2, "counts_task2")
        return self.record("counts", {
            "cifake": {f"{s}_{'fake' if l else 'real'}": int(v) for (s, l), v in cf.groupby(["orig_split", "label"]).size().items()},
            "unbiased": {k: int(v) for k, v in ub.groupby("generator").size().items()},
            "tiny_original": {f"{s}_{'fake' if l else 'real'}": int(v) for (s, l), v in tg.groupby(["subset", "label"]).size().items()},
            "casia": {k: int(v) for k, v in ca.groupby("generator").size().items()},
            "cocoglide": {("fake" if k else "real"): int(v) for k, v in cg.groupby("label").size().items()},
        })

    @staticmethod
    def _label_bars(ax):
        for p in ax.patches:
            ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=7, color="#52514e")

    @staticmethod
    def _bars(ax, cats, series, labels, colors):
        x = np.arange(len(cats))
        w = 0.38
        for i, (s, lab, col) in enumerate(zip(series, labels, colors)):
            ax.bar(x + (i - 0.5) * (w + 0.02), np.asarray(s, dtype=float), w, label=lab, color=col)
        ax.set_xticks(x, cats)
        ax.legend(fontsize=7)

    # ------------------------------------------------------------------ 3. integrity
    def integrity(self):
        rows, errors = [], []
        for name, df in self.ix.items():
            r = {"dataset": name, "files": len(df), "unreadable": int((~df.readable).sum())}
            if "mask_exists" in df and df.mask_path.notna().any():
                m = df[df.mask_path.notna()]
                r["with_mask"] = len(m)
                r["missing_mask"] = int((~m.mask_exists.astype(bool)).sum())
                r["unreadable_mask"] = int((m.mask_readable == False).sum())  # noqa: E712
                ok = m[m.mask_readable == True]  # noqa: E712
                r["mask_size_mismatch"] = int(((ok.mask_width != ok.width) | (ok.mask_height != ok.height)).sum())
                r["mask_not_binary"] = int((ok.mask_n_unique > 2).sum())
            if name == "casia":  # tampered images whose mask path is missing from the metadata
                r["tampered_without_mask_entry"] = int(((df.label == 1) & df.mask_path.isna()).sum())
            rows.append(r)
            bad = df[(~df.readable) | (df.get("mask_readable", pd.Series(True, index=df.index)) == False)]  # noqa: E712
            errors += [{"dataset": name, "path": p, "error": e} for p, e in zip(bad.path, bad.error)]
        t = pd.DataFrame(rows)
        t = t.astype({c: "Int64" for c in t.columns if c != "dataset"})  # integers; <NA> = not applicable
        t.to_csv(self.out / "integrity.csv", index=False)
        pd.DataFrame(errors, columns=["dataset", "path", "error"]).to_csv(self.out / "integrity_errors.csv", index=False)
        self.record("integrity", t.to_dict(orient="records"))
        return t

    # ------------------------------------------------------------------ 4. resolution
    def resolution(self):
        ub, tg, ca, cg = (self.ix[k] for k in ["unbiased_tiny_genimage", "tiny_genimage", "casia", "cocoglide"])
        fig, ax = plt.subplots(1, 4, figsize=(17, 4))
        for a, df, title in [(ax[0], ub, "Unbiased Tiny GenImage"), (ax[1], tg, "Tiny GenImage original")]:
            for g in GROUP_ORDER:
                d = df[(df.generator == g) & df.readable]
                d = d.sample(min(len(d), 1500), random_state=SEED)
                a.scatter(d.width, d.height, s=10, alpha=0.5, color=GROUP_COLOR[g], label=g, linewidths=0)
            # generators with one fixed size collapse onto a single point -> name them next to it
            clusters = {}
            for g in GENERATORS:
                d = df[(df.generator == g) & df.readable]
                if len(d) and ((d.width == d.width.mode()[0]) & (d.height == d.height.mode()[0])).mean() > 0.9:
                    clusters.setdefault((int(d.width.mode()[0]), int(d.height.mode()[0])), []).append(g)
            wmax = df[df.readable].width.max()
            for (w, h), gens in clusters.items():
                right = w >= wmax  # label on the left of the right-most point so it is not clipped
                a.annotate(", ".join(gens), (w, h), xytext=(-6 if right else 6, -10), textcoords="offset points",
                           fontsize=7, color="#0b0b0b", fontweight="bold", ha="right" if right else "left")
            a.set_title(title)
            a.legend(fontsize=7, markerscale=1.5, ncol=2)
        for a, df, title, names in [(ax[2], ca, "CASIA v2.0", {0: "authentic", 1: "tampered"}),
                                    (ax[3], cg, "CocoGlide", {0: "real", 1: "GLIDE-inpainted"})]:
            for lab, col in [(0, REAL), (1, FAKE)]:
                d = df[(df.label == lab) & df.readable]
                a.scatter(d.width, d.height, s=10, alpha=0.4, color=col, label=names[lab], linewidths=0)
            a.set_title(title)
            a.legend(fontsize=7, markerscale=1.5)
        for a in ax:
            a.set_xscale("log", base=2)
            a.set_yscale("log", base=2)
            a.set_xlabel("width (px, log2)")
            a.set_ylabel("height (px, log2)")
        fig.suptitle("Image resolution (CIFAKE omitted: every image is 32×32)", y=1.02)
        self.save(fig, "resolution_scatter")
        # table: most common size and share per group
        rows = []
        for name, df in self.ix.items():
            for g, d in df[df.readable].groupby("generator"):
                sizes = (d.width.astype(int).astype(str) + "×" + d.height.astype(int).astype(str)).value_counts()
                rows.append({"dataset": name, "group": g, "n": len(d), "most_common_size": sizes.index[0],
                             "share_most_common": round(sizes.iloc[0] / len(d), 3),
                             "min_side": int(np.minimum(d.width, d.height).min()),
                             "max_side": int(np.maximum(d.width, d.height).max()),
                             "median_megapixels": round(float((d.width * d.height).median() / 1e6), 3)})
        t = pd.DataFrame(rows)
        t.to_csv(self.out / "resolution_by_group.csv", index=False)
        self.record("resolution_by_group", t.to_dict(orient="records"))
        return t

    # ------------------------------------------------------------------ 5. file format + JPEG quality
    def format_quality(self):
        ub, tg, ca = self.ix["unbiased_tiny_genimage"], self.ix["tiny_genimage"], self.ix["casia"]
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.1, 1.4, 1.1]})
        # (a) share of PNG vs JPEG per class, original vs unbiased
        rows = []
        for dname, df in [("original", tg), ("unbiased", ub)]:
            for lab, lname in [(0, "real"), (1, "fake")]:
                d = df[(df.label == lab) & df.readable]
                rows.append({"version": dname, "class": lname, "JPEG": (d.format == "JPEG").mean(),
                             "PNG": (d.format == "PNG").mean(), "n": len(d)})
        fmt = pd.DataFrame(rows)
        labels = [f"{r.version}\n{r['class']}" for _, r in fmt.iterrows()]
        ax[0].bar(labels, fmt.JPEG, color=REAL, label="JPEG", width=0.6)
        ax[0].bar(labels, fmt.PNG, bottom=fmt.JPEG, color=FAKE, label="PNG", width=0.6,
                  edgecolor="#fcfcfb", linewidth=2)
        ax[0].set_ylabel("share of files")
        ax[0].set_title("File format by class")
        ax[0].set_ylim(0, 1.18)
        ax[0].legend(fontsize=7, loc="upper center", ncol=2)
        # (b) estimated JPEG quality, original vs unbiased, real vs fake (PNG = no quality)
        bins = np.arange(49.5, 101.5, 1)
        for (dname, df), ls in [(("original", tg), "-"), (("unbiased", ub), "--")]:
            for lab, col in [(0, REAL), (1, FAKE)]:
                q = df[(df.label == lab) & df.jpeg_quality.notna()].jpeg_quality
                if len(q):
                    ax[1].hist(q.clip(50, 100), bins=bins, histtype="step", linewidth=2, linestyle=ls, color=col,
                               label=f"{dname} {'fake' if lab else 'real'} (n={len(q)})")
        ax[1].set_yscale("log")
        ax[1].set_xlabel("estimated JPEG quality (values <50 clipped to 50)")
        ax[1].set_ylabel("images (log)")
        ax[1].set_title("JPEG quality – original fakes are PNG, so they have none")
        ax[1].legend(fontsize=7, loc="upper left")
        # (c) CASIA formats
        c = ca[ca.readable].groupby(["generator", "format"]).size().unstack(fill_value=0)
        c = c.reindex(["authentic", "splicing", "copy-move"])
        bottom = np.zeros(len(c))
        for i, f in enumerate(c.columns):
            ax[2].bar(c.index, c[f], bottom=bottom, label=f, color=PALETTE[i], width=0.6,
                      edgecolor="#fcfcfb", linewidth=2)
            bottom += c[f].values
        ax[2].set_title("CASIA v2.0 file formats")
        ax[2].legend(fontsize=7)
        self.save(fig, "format_quality")
        q_stats = {}
        for dname, df in [("original", tg), ("unbiased", ub), ("casia", ca), ("cifake", self.ix["cifake"]),
                          ("cocoglide", self.ix["cocoglide"])]:
            for lab in (0, 1):
                d = df[(df.label == lab) & df.readable]
                q = d.jpeg_quality.dropna()
                q_stats[f"{dname}_{'fake' if lab else 'real'}"] = {
                    "n": len(d), "formats": d.format.value_counts().to_dict(),
                    "jpeg_q_counts_top5": q.value_counts().head(5).astype(int).to_dict(),
                    "share_exact_ijg_table": round(float((d.jpeg_q_err == 0).mean()), 3) if len(q) else None}
        self.record("format_quality", q_stats)
        return fmt

    # ------------------------------------------------------------------ 6. colour statistics
    def color(self):
        cf, ub = self.ix["cifake"], self.ix["unbiased_tiny_genimage"]
        fig, ax = plt.subplots(2, 3, figsize=(14, 6), sharex=True)
        out = {}
        for row, (name, df) in enumerate([("CIFAKE", cf), ("Unbiased GenImage", ub)]):
            s = self.sample(df, "label")
            hist = {0: np.zeros((3, 256)), 1: np.zeros((3, 256))}
            for rel, lab in zip(s.path, s.label):
                a = np.asarray(self.load_rgb(rel))
                for ch in range(3):
                    hist[lab][ch] += np.bincount(a[..., ch].ravel(), minlength=256)
            for ch, cname in enumerate(["red", "green", "blue"]):
                for lab, col, lname in [(0, REAL, "real"), (1, FAKE, "fake")]:
                    h = hist[lab][ch] / hist[lab][ch].sum()
                    ax[row, ch].plot(np.arange(256), h, color=col, linewidth=2, label=lname)
                ax[row, ch].set_title(f"{name} – {cname} channel")
                ax[row, ch].set_ylabel("share of pixels")
            ax[row, 0].legend(fontsize=7)
            out[name] = {f"{'fake' if lab else 'real'}_share_pixels_0_or_255":
                         round(float((hist[lab][:, 0].sum() + hist[lab][:, 255].sum()) / hist[lab].sum()), 4)
                         for lab in (0, 1)}
        for a in ax[1]:
            a.set_xlabel("pixel value")
        fig.suptitle(f"Per-channel RGB histograms (sample of {self.n} images per class)", y=1.01)
        self.save(fig, "rgb_histograms")

        # violins of brightness / saturation (all images, from the index)
        fig2, ax2 = plt.subplots(2, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 3.5]})
        for col, metric in enumerate(["brightness", "saturation"]):
            for r, (name, df, groups) in enumerate([("CIFAKE", cf, ["real", "SD1.4"]),
                                                    ("Unbiased GenImage", ub, GROUP_ORDER)]):
                a = ax2[col, r]
                data = [df[(df.generator == g) & df.readable][metric].values for g in groups]
                parts = a.violinplot(data, showmedians=True, widths=0.8)
                colors = [REAL, FAKE] if name == "CIFAKE" else [GROUP_COLOR[g] for g in groups]
                for body, c in zip(parts["bodies"], colors):
                    body.set_facecolor(c)
                    body.set_alpha(0.6)
                for k in ("cmedians", "cmins", "cmaxes", "cbars"):
                    parts[k].set_color("#52514e")
                    parts[k].set_linewidth(1)
                a.set_xticks(np.arange(1, len(groups) + 1), groups)
                a.set_title(f"{name} – mean {metric} per image (HSV)")
                a.set_ylabel(metric)
                out[f"{name}_{metric}_median"] = {g: round(float(np.median(d)), 3) for g, d in zip(groups, data) if len(d)}
        self.save(fig2, "brightness_saturation_violin")
        return self.record("color", out)

    # ------------------------------------------------------------------ 7. frequency spectra
    @staticmethod
    def _log_spectrum(gray):
        g = gray.astype(np.float32)
        g -= g.mean()
        return np.log(np.abs(np.fft.fftshift(np.fft.fft2(g))) + 1e-3)

    def _mean_spectrum(self, paths, crop):
        acc, n = np.zeros((crop, crop)), 0
        for rel in paths:
            with Image.open(self.root / rel) as im:
                g = np.asarray(im.convert("L"))
            h, w = g.shape
            if h < crop or w < crop:
                continue
            t, l = (h - crop) // 2, (w - crop) // 2  # centre crop at native resolution (no resampling)
            acc += self._log_spectrum(g[t:t + crop, l:l + crop])
            n += 1
        return acc / max(n, 1), n

    def fft(self, crop=128):
        ub = self.ix["unbiased_tiny_genimage"]
        s = self.sample(ub, "generator")
        spec, used = {}, {}
        for g in GROUP_ORDER:
            spec[g], used[g] = self._mean_spectrum(s[s.generator == g].path, crop)
        fig, ax = plt.subplots(2, 8, figsize=(19, 5.2))
        vmin = min(v.min() for v in spec.values())
        vmax = max(v.max() for v in spec.values())
        lim = max(np.abs(spec[g] - spec["real"]).max() for g in GENERATORS)
        for i, g in enumerate(GROUP_ORDER):
            ax[0, i].imshow(spec[g], cmap="viridis", vmin=vmin, vmax=vmax)
            ax[0, i].set_title(f"{g} (n={used[g]})")
            if g != "real":
                im = ax[1, i].imshow(spec[g] - spec["real"], cmap="RdBu_r", vmin=-lim, vmax=lim)
                ax[1, i].set_title(f"{g} − real")
            for r in (0, 1):
                ax[r, i].axis("off")
        ax[1, 0].text(0.5, 0.5, "difference to\nreal spectrum\n(red = more energy\nin fakes)", ha="center",
                      va="center", fontsize=9, color="#52514e", transform=ax[1, 0].transAxes)
        fig.colorbar(im, ax=ax[1, :].tolist(), shrink=0.8, label="Δ log-magnitude")
        fig.suptitle(f"Mean log-magnitude FFT of centre {crop}×{crop} crops (grayscale, native resolution) – "
                     "Unbiased Tiny GenImage; centre = low frequencies", y=1.0)
        self.save(fig, "fft_spectra_genimage")

        cf = self.ix["cifake"]
        sc = self.sample(cf, "label")
        cs = {lab: self._mean_spectrum(sc[sc.label == lab].path, 32)[0] for lab in (0, 1)}
        fig2, ax2 = plt.subplots(1, 3, figsize=(9, 3.2))
        for i, (lab, t) in enumerate([(0, "CIFAKE real"), (1, "CIFAKE fake")]):
            ax2[i].imshow(cs[lab], cmap="viridis")
            ax2[i].set_title(t)
        d = cs[1] - cs[0]
        im2 = ax2[2].imshow(d, cmap="RdBu_r", vmin=-np.abs(d).max(), vmax=np.abs(d).max())
        ax2[2].set_title("fake − real")
        fig2.colorbar(im2, ax=ax2[2], shrink=0.8)
        for a in ax2:
            a.axis("off")
        self.save(fig2, "fft_spectra_cifake")
        # summary number: mean |difference| in the outer (high-frequency) ring vs the inner disc
        yy, xx = np.mgrid[:crop, :crop] - crop / 2
        r = np.sqrt(xx ** 2 + yy ** 2)
        hi, lo = r > crop * 0.35, r < crop * 0.15
        out = {g: {"high_freq_mean_diff": round(float((spec[g] - spec["real"])[hi].mean()), 3),
                   "low_freq_mean_diff": round(float((spec[g] - spec["real"])[lo].mean()), 3),
                   "n": used[g]} for g in GENERATORS}
        return self.record("fft", out)

    # ------------------------------------------------------------------ 8. sample grids
    @staticmethod
    def _square(im, size):
        w, h = im.size
        s = min(w, h)
        return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size))

    def samples(self, per_row=8):
        ub = self.ix["unbiased_tiny_genimage"]
        s = self.sample(ub, "generator", n=per_row, seed=1)
        fig, ax = plt.subplots(len(GROUP_ORDER), per_row, figsize=(per_row * 1.4, len(GROUP_ORDER) * 1.5))
        for r, g in enumerate(GROUP_ORDER):
            d = s[s.generator == g]
            for c in range(per_row):
                ax[r, c].axis("off")
                if c < len(d):
                    row = d.iloc[c]
                    ax[r, c].imshow(self._square(self.load_rgb(row.path), 128))
                    ax[r, c].set_title(f"{int(row.width)}×{int(row.height)}", fontsize=6, color="#52514e")
            ax[r, 0].text(-0.15, 0.5, g, transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=9,
                          fontweight="bold", color=GROUP_COLOR[g])
        fig.suptitle("Unbiased Tiny GenImage: real (top) vs each generator (centre-cropped, size = original)")
        self.save(fig, "samples_genimage")

        cf = self.ix["cifake"]
        s2 = self.sample(cf, "label", n=12, seed=1)
        fig2, ax2 = plt.subplots(2, 12, figsize=(12, 2.4))
        for r, (lab, name) in enumerate([(0, "real"), (1, "fake")]):
            d = s2[s2.label == lab]
            for c in range(12):
                ax2[r, c].axis("off")
                if c < len(d):
                    ax2[r, c].imshow(self.load_rgb(d.iloc[c].path))
            ax2[r, 0].text(-0.15, 0.5, name, transform=ax2[r, 0].transAxes, ha="right", va="center",
                           fontweight="bold", color=[REAL, FAKE][lab])
        fig2.suptitle("CIFAKE samples (32×32)")
        self.save(fig2, "samples_cifake")

    def triplets(self, n=5):
        out = {}
        for name, df, title in [("casia", self.ix["casia"], "CASIA v2.0"),
                                ("cocoglide", self.ix["cocoglide"], "CocoGlide")]:
            d = df[(df.label == 1) & df.readable & (df.mask_readable == True)]  # noqa: E712
            if name == "casia":  # mix of splicing and copy-move
                d = pd.concat([d[d.generator == "splicing"].sample(min(3, (d.generator == "splicing").sum()), random_state=3),
                               d[d.generator == "copy-move"].sample(min(n - 3, (d.generator == "copy-move").sum()), random_state=3)])
            else:
                d = d.sample(min(n, len(d)), random_state=3)
            fig, ax = plt.subplots(len(d), 3, figsize=(7.5, 2.4 * len(d)))
            ax = np.atleast_2d(ax)
            for i, row in enumerate(d.itertuples()):
                img = self.load_rgb(row.path)
                with Image.open(self.root / row.mask_path) as m:
                    mask = np.asarray(m.convert("L").resize(img.size)) > 127
                arr = np.asarray(img).astype(np.float32) / 255
                over = arr.copy()
                over[mask] = 0.5 * over[mask] + 0.5 * np.array([0.89, 0.29, 0.28])  # red tint on tampered pixels
                for j, (im, t) in enumerate([(arr, "image"), (mask, "mask"), (over, "overlay")]):
                    ax[i, j].imshow(im, cmap="gray" if j == 1 else None)
                    ax[i, j].axis("off")
                    if i == 0:
                        ax[i, j].set_title(t)
                ax[i, 0].text(-0.05, 0.5, f"{row.generator}\narea {row.mask_area:.1%}", transform=ax[i, 0].transAxes,
                              ha="right", va="center", fontsize=7, color="#52514e")
            fig.suptitle(f"{title}: tampered image / ground-truth mask / overlay")
            self.save(fig, f"triplets_{name}")
            out[name] = list(d.path)
        return out

    # ------------------------------------------------------------------ 9. mask area
    def mask_area(self):
        ca = self.ix["casia"]
        cg = self.ix["cocoglide"]
        a1 = ca[(ca.label == 1) & ca.mask_area.notna()].mask_area
        a2 = cg[(cg.label == 1) & cg.mask_area.notna()].mask_area
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        bins = np.linspace(0, 1, 41)
        for a, data, title in [(ax[0], a1, "CASIA v2.0 tampered"), (ax[1], a2, "CocoGlide inpainted")]:
            a.hist(data, bins=bins, color=FAKE, edgecolor="#fcfcfb", linewidth=1)
            a.axvline(data.median(), color="#0b0b0b", linewidth=1.5, linestyle="--")
            a.text(data.median(), a.get_ylim()[1] * 0.9, f"  median {data.median():.1%}", fontsize=8)
            a.set_title(f"{title} (n={len(data)})")
            a.set_xlabel("tampered area / image area")
            a.set_ylabel("images")
        self.save(fig, "mask_area_hist")
        q = lambda s: {"median": round(float(s.median()), 4), "p10": round(float(s.quantile(.1)), 4),
                       "p90": round(float(s.quantile(.9)), 4), "share_below_1pct": round(float((s < .01).mean()), 3),
                       "share_below_5pct": round(float((s < .05).mean()), 3),
                       "share_above_50pct": round(float((s > .5).mean()), 3)}
        by_kind = {k: q(g.mask_area) for k, g in ca[(ca.label == 1) & ca.mask_area.notna()].groupby("generator")}
        return self.record("mask_area", {"casia": q(a1), "casia_by_kind": by_kind, "cocoglide": q(a2)})

    # ------------------------------------------------------------------ 10. outliers + duplicates
    def outliers(self):
        rows = []
        for name, df in self.ix.items():
            d = df[df.readable].assign(pixels=lambda x: x.width * x.height)
            for kind, part in [("smallest", d.nsmallest(3, "pixels")), ("largest", d.nlargest(3, "pixels"))]:
                for r in part.itertuples():
                    rows.append({"dataset": name, "kind": kind, "path": r.path, "group": r.generator,
                                 "width": int(r.width), "height": int(r.height)})
        sizes = pd.DataFrame(rows)
        sizes.to_csv(self.out / "outliers_sizes.csv", index=False)

        # near-empty / near-full masks
        mask_rows, examples = {}, []
        for name in ("casia", "cocoglide"):
            d = self.ix[name]
            d = d[(d.label == 1) & d.mask_area.notna()]
            empty, full = d[d.mask_area < 0.005], d[d.mask_area > 0.9]
            mask_rows[name] = {"near_empty_lt_0.5pct": len(empty), "exactly_empty": int((d.mask_area == 0).sum()),
                               "near_full_gt_90pct": len(full)}
            examples += [(name, "near-empty", r) for r in empty.head(3).itertuples()]
            examples += [(name, "near-full", r) for r in full.head(3).itertuples()]
        if examples:
            fig, ax = plt.subplots(2, len(examples), figsize=(2 * len(examples), 4.2))
            ax = np.array(ax).reshape(2, -1)
            for j, (name, kind, r) in enumerate(examples):
                ax[0, j].imshow(self._square(self.load_rgb(r.path), 160))
                with Image.open(self.root / r.mask_path) as m:
                    ax[1, j].imshow(self._square(m.convert("L"), 160), cmap="gray", vmin=0, vmax=255)
                ax[0, j].set_title(f"{name}\n{kind} ({r.mask_area:.2%})", fontsize=7)
                ax[0, j].axis("off")
                ax[1, j].axis("off")
            fig.suptitle("Mask outliers: image (top) and mask (bottom)")
            self.save(fig, "mask_outliers")

        # exact duplicates by perceptual hash (64-bit pHash, Hamming distance 0)
        dup = {}
        for name, df in self.ix.items():
            d = df[df.readable & df.phash.notna()]
            g = d.groupby("phash")
            sizes_ = g.size()
            multi = sizes_[sizes_ > 1]
            info = {"images_in_duplicate_groups": int(multi.sum()), "duplicate_groups": int(len(multi)),
                    "groups_with_both_labels": int((g.label.nunique() > 1).sum())}
            split_col = "orig_split" if "orig_split" in d and d.orig_split.notna().any() else None
            if split_col:
                info["groups_across_orig_splits"] = int((g[split_col].nunique() > 1).sum())
            dup[name] = info
        # real images shared between the two GenImage versions (same pHash)
        a = set(self.ix["unbiased_tiny_genimage"].query("label == 0").phash.dropna())
        b = set(self.ix["tiny_genimage"].query("label == 0").phash.dropna())
        dup["real_phash_overlap_unbiased_vs_original"] = len(a & b)
        # same real image used in several subsets of the original Tiny GenImage
        tg = self.ix["tiny_genimage"].query("label == 0")
        dup["original_real_in_multiple_subsets"] = int((tg.groupby("phash").subset.nunique() > 1).sum())
        dup_examples = self._dup_examples()
        with open(self.out / "duplicates.json", "w") as f:
            json.dump(dup, f, indent=2)
        self.record("duplicates", dup)
        self.record("mask_outliers", mask_rows)
        return sizes, mask_rows, dup, dup_examples

    def _dup_examples(self, k=4):
        """Show up to k duplicate pairs (same pHash, different files) per Task-1 dataset."""
        pairs = []
        for name in ("cifake", "unbiased_tiny_genimage", "casia"):
            d = self.ix[name]
            d = d[d.readable]
            for _, g in d.groupby("phash"):
                if len(g) > 1:
                    pairs.append((name, g.iloc[0], g.iloc[1]))
                    if sum(p[0] == name for p in pairs) >= k:
                        break
        if not pairs:
            return []
        fig, ax = plt.subplots(2, len(pairs), figsize=(1.8 * len(pairs), 4))
        ax = np.array(ax).reshape(2, -1)
        for j, (name, r1, r2) in enumerate(pairs):
            for i, r in enumerate((r1, r2)):
                ax[i, j].imshow(self._square(self.load_rgb(r.path), 96))
                ax[i, j].axis("off")
                ax[i, j].set_title(f"{name[:8]} {r.generator}", fontsize=6)
        fig.suptitle("Examples of pHash-duplicate pairs (top/bottom = the two files)")
        self.save(fig, "duplicate_examples")
        return [(n, a.path, b.path) for n, a, b in pairs]

    # ------------------------------------------------------------------ 11. CASIA source images (leakage)
    def casia_sources(self):
        ca = self.ix["casia"]
        tp = ca[ca.label == 1]
        au_ids = set(ca[ca.label == 0].casia_id)
        refs = tp.casia_sources.fillna("").str.split("|")
        flat = pd.Series([s for lst in refs for s in lst if s])
        per_src = flat.value_counts()
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.hist(per_src.values, bins=np.arange(0.5, per_src.max() + 1.5), color=FAKE, edgecolor="#fcfcfb")
        ax.set_yscale("log")
        ax.set_xlabel("tampered images that use this authentic image as a source")
        ax.set_ylabel("authentic images (log)")
        ax.set_title("CASIA v2.0: reuse of source images")
        self.save(fig, "casia_source_reuse")
        # authentic images that are exact pHash duplicates of each other
        au = ca[(ca.label == 0) & ca.readable]
        au_dup = au.groupby("phash").size()
        out = {"tampered": len(tp), "distinct_sources_referenced": int(flat.nunique()),
               "sources_found_in_authentic_set": int(flat[flat.isin(au_ids)].nunique()),
               "sources_missing_from_authentic_set": int(flat[~flat.isin(au_ids)].nunique()),
               "max_tampered_per_source": int(per_src.max()), "share_sources_used_once": round(float((per_src == 1).mean()), 3),
               "authentic_used_as_source": int(len(au_ids & set(flat))), "authentic_total": len(au_ids),
               "authentic_exact_phash_duplicate_groups": int((au_dup > 1).sum()),
               "copy_move_same_source_twice": int((tp.generator == "copy-move").sum())}
        return self.record("casia_sources", out)

    def casia_mask_versions(self, n=300):
        """Compare HF masks (used) with the Kaggle upload's Tp masks for the same image name."""
        ca = self.ix["casia"]
        tp = ca[(ca.label == 1) & (ca.mask_readable == True)].sample(frac=1, random_state=SEED)  # noqa: E712
        kdir = self.root / "casia_kaggle" / "New folder" / "MASK" / "Tp"
        ious, size_match, found = [], [], 0
        for r in tp.itertuples():
            if found >= n:
                break
            kp = kdir / f"{r.casia_id}.png"
            if not kp.exists():
                continue
            found += 1
            with Image.open(self.root / r.mask_path) as a, Image.open(kp) as b:
                a, b = np.asarray(a.convert("L")) > 127, np.asarray(b.convert("L")) > 127
            size_match.append(a.shape == b.shape)
            if a.shape == b.shape:
                u = (a | b).sum()
                ious.append(1.0 if u == 0 else (a & b).sum() / u)
        ious = np.array(ious)
        return self.record("casia_mask_versions", {
            "compared": found, "same_size": int(np.sum(size_match)),
            "iou_median": round(float(np.median(ious)), 4) if len(ious) else None,
            "share_iou_below_0.9": round(float((ious < 0.9).mean()), 3) if len(ious) else None})
