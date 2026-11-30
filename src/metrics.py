"""Metrics.

Task 1 (image-level classification) uses scikit-learn's well-tested implementations via `binary_metrics`.
Task 2 pixel-level metrics (pixel-F1, IoU, pixel-AUC) are implemented from scratch in Phase 4 and unit-tested
against scikit-learn.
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
