import pytest

from dslm.evaluation.cascade import simulate_cascade, sweep
from dslm.evaluation.metrics import classification_report, latency_stats, mcnemar_exact, wilson_interval

L = ["A", "B", "C"]


def test_classification_report_with_invalid():
    y_true = ["A", "A", "B", "B", "C", "C"]
    y_pred = ["A", "B", "B", "B", None, "C"]
    r = classification_report(y_true, y_pred, L)
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["per_class"]["B"]["recall"] == 1.0
    assert r["per_class"]["B"]["precision"] == pytest.approx(2 / 3)
    assert r["per_class"]["C"]["recall"] == 0.5
    assert r["confusion"]["columns"][-1] == "INVALID" and r["confusion"]["matrix"][2][3] == 1
    lo, hi = r["accuracy_ci95"]
    assert lo < r["accuracy"] < hi


def test_wilson_bounds():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0 < hi < 0.35
    assert wilson_interval(5, 0) == (0.0, 0.0)
    lo, hi = wilson_interval(100, 100)
    assert hi == pytest.approx(1.0) and lo > 0.95


def test_latency_stats():
    s = latency_stats(list(range(1, 101)))
    assert s["p50"] == pytest.approx(50.5) and s["p95"] == pytest.approx(95.05) and s["max"] == 100
    assert latency_stats([])["p50"] is None


def test_mcnemar():
    a = {i: True for i in range(20)}
    b = {i: i >= 10 for i in range(20)}  # B wrong on 10 where A is right
    r = mcnemar_exact(a, b)
    assert r["a_only"] == 10 and r["b_only"] == 0 and r["p_value"] < 0.01
    same = mcnemar_exact(a, a)
    assert same["p_value"] == 1.0
    tie = mcnemar_exact({1: True, 2: False}, {1: False, 2: True})
    assert tie["p_value"] == 1.0


def _row(i, true, pred, conf=None, cost=0.0, lat=10.0, err=None):
    return {"id": i, "true": true, "pred": pred, "confidence": conf, "cost_usd": cost, "latency_ms": lat, "error": err}


def test_cascade_replay():
    slm = [_row(0, "A", "A", 0.99, 0.0), _row(1, "B", "A", 0.40, 0.0), _row(2, "C", None, None, 0.0), _row(3, "A", "A", 0.9)]
    fr = [_row(i, t, t, None, 0.01, 100.0) for i, t in enumerate("ABCA")]
    low = simulate_cascade(slm, fr, L, threshold=0.0)  # only the invalid output escalates
    assert low["escalation_rate"] == 0.25 and low["accuracy"] == pytest.approx(0.75)
    mid = simulate_cascade(slm, fr, L, threshold=0.5)  # row 1 (conf 0.40) now escalates too
    assert mid["escalation_rate"] == 0.5 and mid["accuracy"] == 1.0
    always = simulate_cascade(slm, fr, L, threshold=1.01)
    assert always["escalation_rate"] == 1.0 and always["accuracy"] == 1.0
    assert always["cost_per_1k_usd"] == pytest.approx(10.0)
    pts = sweep(slm, fr, L, [0.0, 0.5, 1.01])
    assert [p["escalation_rate"] for p in pts] == sorted(p["escalation_rate"] for p in pts)


def test_classification_report_with_class_never_predicted():
    y_true = ["A", "A", "B", "B", "C", "C"]
    y_pred = ["A", "B", "A", "B", "A", "B"]
    r = classification_report(y_true, y_pred, L)
    assert r["per_class"]["C"]["support"] == 2
    assert r["per_class"]["C"]["precision"] == 0.0
    assert r["per_class"]["C"]["recall"] == 0.0
    assert r["per_class"]["C"]["f1"] == 0.0
    assert r["macro_f1"] == pytest.approx(
        sum(r["per_class"][label]["f1"] for label in L) / len(L)
    )
