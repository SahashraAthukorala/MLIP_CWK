"""
evaluate.py - Evaluation metrics and the cost based decision threshold.

"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

from src import config


# Q5.1 Evaluation metrics (the business cost from config: missed incident / false alarm)
def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """All test metrics for predicted probabilities `proba`; an incident is predicted when
    proba >= threshold"""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "brier": brier_score_loss(y_true, proba),
        "threshold": threshold,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "expected_cost_gbp": int(fn * config.COST_FALSE_NEGATIVE + fp * config.COST_FALSE_POSITIVE),
    }


# Q5.5 Cost based decision threshold
def cost_curve(y_true, proba, thresholds=None) -> pd.DataFrame:
    """Expected business cost, recall and precision at each candidate threshold"""
    thresholds = thresholds if thresholds is not None else np.round(np.arange(0.05, 0.96, 0.01), 2)
    y_true = np.asarray(y_true)
    rows = []
    for t in thresholds:
        pred = proba >= t
        fn = int(((~pred) & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        rows.append({"threshold": t, "fn": fn, "fp": fp,
                     "cost": fn * config.COST_FALSE_NEGATIVE + fp * config.COST_FALSE_POSITIVE,
                     "recall": recall_score(y_true, pred),
                     "precision": precision_score(y_true, pred, zero_division=0)})
    return pd.DataFrame(rows)


def choose_threshold(y_true, proba) -> tuple[float, pd.DataFrame]:
    """The threshold with the lowest expected cost (missed incident GBP 2,500, false alarm GBP 250)"""
    curve = cost_curve(y_true, proba)
    best = curve.loc[curve["cost"].idxmin(), "threshold"]
    return float(best), curve
