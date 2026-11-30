"""Model evaluation utilities: threshold tuning, metrics, calibration, and plots.

Protocol (D7, D8): the decision threshold is chosen on the VALIDATION split only,
then the same threshold is applied to the test split. Test results are reported,
never used to choose anything.
"""

from __future__ import annotations
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

import matplotlib

# render to files; no display needed (works in Docker / CI)
matplotlib.use("Agg")

BLUE, ORANGE, INK, INK_2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def find_best_threshold(y_true, proba, metric: str = "f1") -> float:
    """Return the probability cutoff that maximizes F1 for the positive (default) class.

    Use validation data only.
    """
    if metric != "f1":
        raise ValueError(f"Unsupported threshold metric: {metric}")
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # precision/recall have one more element than thresholds; drop the last point
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[int(np.argmax(f1))])


def expected_calibration_error(y_true, proba, n_bins: int = 10) -> float:
    """Average gap between predicted probability and observed default rate.

    Bins are equal-count (quantile) bins; the gap is weighted by bin size.
    0 = perfectly calibrated.
    """
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    edges = np.unique(np.quantile(proba, np.linspace(0, 1, n_bins + 1)))
    bins = np.clip(np.searchsorted(
        edges, proba, side="right") - 1, 0, len(edges) - 2)
    ece = 0.0
    for b in np.unique(bins):
        mask = bins == b
        ece += mask.mean() * abs(proba[mask].mean() - y_true[mask].mean())
    return float(ece)


def compute_metrics(y_true, proba, threshold: float) -> dict:
    """All metrics for one split, using a fixed decision threshold."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        # threshold-independent (ranking quality)
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        # probability quality (calibration)
        "brier": brier_score_loss(y_true, proba),
        "log_loss": log_loss(y_true, proba, labels=[0, 1]),
        "ece": expected_calibration_error(y_true, proba),
        "mean_predicted_pd": float(proba.mean()),
        "observed_default_rate": float(y_true.mean()),
        # at the tuned threshold (default = positive class)
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def prefixed(metrics: dict, prefix: str) -> dict:
    """{'roc_auc': x} -> {'val_roc_auc': x}"""
    return {f"{prefix}_{k}": float(v) for k, v in metrics.items()}


def save_evaluation_plots(y_true, proba, threshold: float, title: str, path: str | Path) -> Path:
    """ROC curve, precision-recall curve, and calibration plot in one figure."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    fpr, tpr, _ = roc_curve(y_true, proba)
    ax = axes[0]
    ax.plot(fpr, tpr, color=BLUE, linewidth=2)
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle="--")
    ax.set_title(f"ROC curve (AUC {roc_auc_score(y_true, proba):.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")

    precision, recall, _ = precision_recall_curve(y_true, proba)
    ax = axes[1]
    ax.plot(recall, precision, color=BLUE, linewidth=2)
    ax.axhline(y_true.mean(), color=INK_2, linewidth=1, linestyle="--")
    pred = proba >= threshold
    ax.plot(recall_score(y_true, pred), precision_score(y_true, pred, zero_division=0),
            "o", color=ORANGE, markersize=8)
    ax.set_title(
        f"Precision-recall (AP {average_precision_score(y_true, proba):.3f})")
    ax.set_xlabel("Recall (defaults caught)")
    ax.set_ylabel("Precision")
    ax.annotate(f"threshold {threshold:.2f}", (recall_score(y_true, pred),
                precision_score(y_true, pred, zero_division=0)),
                textcoords="offset points", xytext=(8, 8), color=INK, fontsize=8)

    ax = axes[2]
    edges = np.unique(np.quantile(proba, np.linspace(0, 1, 11)))
    bins = np.clip(np.searchsorted(
        edges, proba, side="right") - 1, 0, len(edges) - 2)
    pred_mean = [proba[bins == b].mean() for b in np.unique(bins)]
    obs_mean = [y_true[bins == b].mean() for b in np.unique(bins)]
    lim = max(max(pred_mean), max(obs_mean)) * 1.1
    ax.plot([0, lim], [0, lim], color=INK_2, linewidth=1, linestyle="--")
    ax.plot(pred_mean, obs_mean, color=BLUE,
            linewidth=2, marker="o", markersize=6)
    ax.set_title(
        f"Calibration (ECE {expected_calibration_error(y_true, proba):.3f})")
    ax.set_xlabel("Mean predicted probability of default")
    ax.set_ylabel("Observed default rate")

    for ax in axes:
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(title, fontweight="bold", color=INK)
    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path
