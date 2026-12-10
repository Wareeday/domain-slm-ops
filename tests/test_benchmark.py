import json

import pytest


def test_benchmark_end_to_end(bench_run):
    out, fakes = bench_run
    s = json.loads((out / "summary.json").read_text())
    m = s["models"]
    assert set(m) == {"base", "finetuned", "frontier"} and s["meta"]["n_samples"] == 90
    # ordering follows the scripted skill levels, and CIs bracket the point estimates
    assert m["base"]["accuracy"] < m["finetuned"]["accuracy"] < m["frontier"]["accuracy"]
    for v in m.values():
        lo, hi = v["accuracy_ci95"]
        assert lo <= v["accuracy"] <= hi and v["n"] == 90 and v["errors"] == 0
    # format compliance: base breaks the one-word format on ~25% of rows, fine-tuned never does
    assert m["finetuned"]["format_compliance"] == 1.0 and m["base"]["format_compliance"] < 0.9
    assert m["base"]["invalid_rate"] > 0.15
    # cost: only the API model costs money; per-1k scaling is consistent
    assert m["finetuned"]["cost_per_1k_usd"] == 0 and m["frontier"]["cost_per_1k_usd"] == pytest.approx(1.0)
    # significance + cascade replay
    assert "base__vs__frontier" in s["pairwise_mcnemar"]
    assert s["pairwise_mcnemar"]["base__vs__frontier"]["p_value"] < 0.05
    sweep = s["cascade_sweep"]
    assert sweep[0]["escalation_rate"] < sweep[-1]["escalation_rate"]
    # a confident-only cascade should land between the SLM and frontier on both accuracy and cost
    mid = next(p for p in sweep if p["threshold"] == 0.8)
    assert m["finetuned"]["accuracy"] <= mid["accuracy"] <= 1.0
    assert 0 < mid["cost_per_1k_usd"] < m["frontier"]["cost_per_1k_usd"]
    # artifacts
    assert (out / "predictions.csv").exists() and (out.parent / "latest" / "summary.json").exists()
    assert not list((out.parent / "latest").glob("raw_*.jsonl"))
    # warm-up calls are not recorded: 2 warm-up + 90 recorded
    assert fakes["finetuned"].calls == 92


def test_benchmark_resume_skips_finished_rows(bench_run, monkeypatch):
    import asyncio
    from argparse import Namespace

    from dslm.evaluation import benchmark

    out, fakes = bench_run
    before = fakes["frontier"].calls
    asyncio.run(benchmark.main_async(Namespace(contenders="frontier", limit=None, run_id="synthetic", no_resume=False)))
    assert fakes["frontier"].calls == before + 2  # only the warm-up calls; all 90 rows came from the JSONL cache
