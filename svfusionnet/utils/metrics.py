from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from svfusionnet.constants import IDX_TO_LABEL


@dataclass
class BinaryStats:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / max(1, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return self.tp / max(1, self.tp + self.fn)

    @property
    def f1(self) -> float:
        p = self.precision
        r = self.recall
        return 2 * p * r / max(1e-8, p + r)


def classification_report(y_true: np.ndarray, y_pred: np.ndarray, none_idx: int) -> Dict[str, float]:
    """Compute caller-style positive-vs-negative metrics."""
    true_pos = y_true != none_idx
    pred_pos = y_pred != none_idx

    stats = BinaryStats(
        tp=int(np.logical_and(true_pos, pred_pos).sum()),
        fp=int(np.logical_and(~true_pos, pred_pos).sum()),
        fn=int(np.logical_and(true_pos, ~pred_pos).sum()),
    )
    return {
        "precision": stats.precision,
        "recall": stats.recall,
        "f1": stats.f1,
        "tp": stats.tp,
        "fp": stats.fp,
        "fn": stats.fn,
    }


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, none_idx: int) -> Dict[str, float]:
    """Per-class precision / recall / F1 for each SV type, excluding NONE."""
    report: Dict[str, float] = {}
    for idx, name in sorted(IDX_TO_LABEL.items()):
        if name == "NONE":
            continue
        tp = int(((y_true == idx) & (y_pred == idx)).sum())
        fp = int(((y_true != idx) & (y_pred == idx)).sum())
        fn = int(((y_true == idx) & (y_pred != idx)).sum())
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f = 2 * p * r / max(1e-8, p + r)
        report[f"val_p_{name}"] = p
        report[f"val_r_{name}"] = r
        report[f"val_f1_{name}"] = f
    return report


def mae(values: List[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(np.abs(values)))
