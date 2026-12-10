"""Offline replay of the SLM->frontier cascade from already-collected predictions (zero extra API calls).

For each example: take the SLM answer; if it is invalid or its confidence < threshold, take the frontier
answer instead and add its cost/latency. Sweeping the threshold gives the accuracy-vs-cost Pareto curve.
"""

from __future__ import annotations

from dslm.evaluation.metrics import classification_report, latency_stats
from dslm.serving.router import needs_escalation


def simulate_cascade(slm_rows: list[dict], frontier_rows: list[dict], labels: list[str], threshold: float) -> dict:
    """Rows are benchmark prediction dicts (id, true, pred, confidence, cost_usd, latency_ms, error)."""
    fr = {r["id"]: r for r in frontier_rows}
    y_true, y_pred, costs, lats = [], [], [], []
    escalated = 0
    for r in slm_rows:
        f = fr.get(r["id"])
        if f is None:
            continue
        use_frontier = bool(r.get("error")) or needs_escalation(r.get("pred"), r.get("confidence"), threshold)
        chosen = f if use_frontier else r
        cost = (r.get("cost_usd") or 0.0) + ((f.get("cost_usd") or 0.0) if use_frontier else 0.0)
        lat = (r.get("latency_ms") or 0.0) + ((f.get("latency_ms") or 0.0) if use_frontier else 0.0)
        y_true.append(r["true"])
        y_pred.append(None if chosen.get("error") else chosen.get("pred"))
        costs.append(cost)
        lats.append(lat)
        escalated += use_frontier
    n = len(y_true)
    rep = classification_report(y_true, y_pred, labels)
    return {
        "threshold": threshold,
        "n": n,
        "accuracy": rep["accuracy"],
        "macro_f1": rep["macro_f1"],
        "escalation_rate": escalated / n if n else 0.0,
        "cost_per_1k_usd": (sum(costs) / n * 1000) if n else 0.0,
        "latency_ms": latency_stats(lats),
    }


def sweep(slm_rows, frontier_rows, labels, thresholds: list[float]) -> list[dict]:
    return [simulate_cascade(slm_rows, frontier_rows, labels, t) for t in thresholds]
