from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "src" / "dslm" / "ui" / "app.py")


def test_dashboard_renders_benchmark_results(bench_run, monkeypatch):
    out, _ = bench_run
    monkeypatch.setenv("RESULTS_DIR", str(out.parent))
    monkeypatch.setenv("GATEWAY_URL", "http://127.0.0.1:9")  # nothing listens here -> graceful degradation
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 5
    # benchmark table has the three models; cascade tab rendered the projection table too
    tables = [d.value for d in at.dataframe]
    assert any({"Model", "Accuracy", "Macro-F1"} <= set(df.columns) for df in tables)
    bench = next(df for df in tables if "Macro-F1" in df.columns)
    assert len(bench) == 3
    assert any("Cascade" in str(s) for df in tables for s in df.get("Strategy", []))
    # gateway offline: warning in the playground, info in the stats tab, no crash
    assert any("Gateway not reachable" in w.value for w in at.warning)


def test_dashboard_without_results(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "nothing"))
    monkeypatch.setenv("GATEWAY_URL", "http://127.0.0.1:9")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("No benchmark results yet" in i.value for i in at.info)
