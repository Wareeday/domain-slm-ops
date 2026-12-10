"""Pure-python evaluation metrics (no sklearn needed): accuracy, F1, CI, latency percentiles, McNemar."""

from __future__ import annotations

import math

import numpy as np

INVALID = "INVALID"


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (better than normal approx for small n / extreme p)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def classification_report(y_true: list[str], y_pred: list[str | None], labels: list[str]) -> dict:
    """Invalid/failed predictions (None) count as wrong and appear in an extra INVALID confusion column."""
    cols = labels + [INVALID]
    idx = {label: i for i, label in enumerate(cols)}
    cm = [[0] * len(cols) for _ in labels]
    for t, p in zip(y_true, y_pred, strict=True):
        cm[idx[t]][idx[p] if p in idx else idx[INVALID]] += 1
    n = len(y_true)
    correct = sum(cm[i][i] for i in range(len(labels)))
    per_class = {}
    for i, label in enumerate(labels):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(len(labels))) - tp
        fn = sum(cm[i]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[label] = {"precision": prec, "recall": rec, "f1": f1, "support": sum(cm[i])}
    lo, hi = wilson_interval(correct, n)
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "accuracy_ci95": [lo, hi],
        "macro_f1": float(np.mean([c["f1"] for c in per_class.values()])) if per_class else 0.0,
        "per_class": per_class,
        "confusion": {"labels": labels, "columns": cols, "matrix": cm},
    }


def latency_stats(values_ms: list[float]) -> dict:
    if not values_ms:
        return {"mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    a = np.asarray(values_ms, dtype=float)
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def mcnemar_exact(a_correct: dict, b_correct: dict) -> dict:
    """Paired significance test on the *same* examples. H0: both models have equal error rate.

    b = A right & B wrong, c = A wrong & B right. Two-sided exact binomial test on the discordant pairs.
    """
    ids = a_correct.keys() & b_correct.keys()
    b = sum(1 for i in ids if a_correct[i] and not b_correct[i])
    c = sum(1 for i in ids if not a_correct[i] and b_correct[i])
    n = b + c
    if n == 0:
        return {"a_only": b, "b_only": c, "p_value": 1.0}
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"a_only": b, "b_only": c, "p_value": p}
