"""Metrics.

Task 1 (image-level classification) uses scikit-learn's well-tested implementations via `binary_metrics`.
Task 2 pixel-level metrics (pixel-F1, IoU, pixel-AUC) are implemented from scratch below with numpy and are
unit-tested against scikit-learn in tests/test_task2_components.py.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


def binary_metrics(y, p, threshold=0.5):
    """y: 0 = real, 1 = fake. p: predicted probability of fake."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {"n": int(len(y)), "n_fake": int(y.sum()),
            "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred) if both else float("nan"),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, p) if both else float("nan"),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


# ----------------------------------------------------------------------------- Task 2: pixel-level metrics (own code)
def confusion_counts(pred, gt):
    """pred, gt: boolean arrays of the same shape -> (tp, fp, fn, tn)."""
    pred, gt = np.asarray(pred, bool).ravel(), np.asarray(gt, bool).ravel()
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    return tp, fp, fn, pred.size - tp - fp - fn


def pixel_f1(pred, gt):
    """F1 = 2TP / (2TP + FP + FN). Both masks empty -> 1.0 (perfect agreement)."""
    tp, fp, fn, _ = confusion_counts(pred, gt)
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else 2 * tp / d


def pixel_iou(pred, gt):
    """IoU (Jaccard) = TP / (TP + FP + FN). Both masks empty -> 1.0."""
    tp, fp, fn, _ = confusion_counts(pred, gt)
    d = tp + fp + fn
    return 1.0 if d == 0 else tp / d


def pixel_auc(gt, score):
    """Exact ROC-AUC via the Mann-Whitney U statistic: the probability that a random positive pixel scores higher
    than a random negative one (ties count 1/2). Tied scores get their average rank. NaN if one class is missing."""
    y = np.asarray(gt, bool).ravel()
    s = np.asarray(score, np.float64).ravel()
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    _, inv, counts = np.unique(s[order], return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)                  # 1-based rank of the last element of each tie block
    avg_rank = ends - (counts - 1) / 2.0      # average rank inside the block
    ranks = np.empty(s.size)
    ranks[order] = avg_rank[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


class HistogramAUC:
    """Pixel-AUC over a whole data set without keeping every pixel in memory: scores in [0, 1] are counted in
    `bins` equal-width bins per class, and the Mann-Whitney statistic is computed on the bins (scores in the
    same bin count as ties). With 10,000 bins the error vs the exact AUC is < 1e-3 (see tests)."""

    def __init__(self, bins=10000):
        self.bins = bins
        self.pos = np.zeros(bins, np.int64)
        self.neg = np.zeros(bins, np.int64)

    def update(self, gt, score):
        y = np.asarray(gt, bool).ravel()
        b = np.clip((np.asarray(score, np.float64).ravel() * self.bins).astype(np.int64), 0, self.bins - 1)
        self.pos += np.bincount(b[y], minlength=self.bins)
        self.neg += np.bincount(b[~y], minlength=self.bins)

    def compute(self):
        n1, n0 = self.pos.sum(), self.neg.sum()
        if n1 == 0 or n0 == 0:
            return float("nan")
        neg_below = np.cumsum(self.neg) - self.neg          # negatives in strictly lower bins
        return float((self.pos * (neg_below + 0.5 * self.neg)).sum() / (n1 * n0))
