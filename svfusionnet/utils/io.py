from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

import yaml


def ensure_dir(path: str | os.PathLike[str]) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def load_yaml(path: str | os.PathLike[str]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_json(data: Dict[str, Any], path: str | os.PathLike[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def read_truvari_summary(path: str) -> Dict[str, Any]:
    """Read Truvari summary.json, compatible with both v4 and v5 formats.

    Truvari v5 removed top-level Precision/Recall/F1 keys and only outputs
    TP/FP/FN. This function computes P/R/F1 from TP/FP/FN when needed.
    """
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)

    precision = d.get("Precision")
    recall = d.get("Recall")
    f1 = d.get("F1")

    if precision is None or recall is None or f1 is None:
        tp = int(d.get("TP-comp_TP-gt", d.get("TP-comp", d.get("TP", 0))))
        fp = int(d.get("TP-comp_FP-gt", d.get("FP", 0)))
        fn = int(d.get("FN", 0))
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-8, precision + recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": int(d.get("TP-comp_TP-gt", d.get("TP-comp", d.get("TP", 0)))),
        "fp": int(d.get("TP-comp_FP-gt", d.get("FP", 0))),
        "fn": int(d.get("FN", 0)),
        "base_cnt": int(d.get("base cnt", 0)),
        "comp_cnt": int(d.get("comp cnt", 0)),
    }
