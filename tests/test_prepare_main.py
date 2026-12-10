import json
import sys

import pytest

pytest.importorskip("datasets")


def test_prepare_main_offline(tmp_path, monkeypatch):
    """Runs the real CLI end-to-end with a stubbed download (no network, no Hub push)."""
    from datasets import Dataset, DatasetDict

    from dslm.data import prepare

    monkeypatch.chdir(tmp_path)
    raw = [{"text": f"Company {i} reports quarterly results #{i}", "label": i % 3} for i in range(300)]
    raw += [{"text": "Company 0 reports quarterly results #0", "label": 0}]  # duplicate across 'splits'
    fake = DatasetDict({"train": Dataset.from_list(raw[:200]), "validation": Dataset.from_list(raw[200:])})
    monkeypatch.setattr("datasets.load_dataset", lambda *a, **k: fake)
    monkeypatch.setattr(sys, "argv", ["prepare", "--no-push"])
    prepare.main()

    manifest = json.loads((tmp_path / "artifacts" / "data_manifest.json").read_text())
    assert manifest["cleaning"]["dropped_duplicate"] == 1 and manifest["hub_revision"] is None
    total = sum(s["rows"] for s in manifest["splits"].values())
    assert total == 300 and manifest["content_hash"]
    rows = [json.loads(line) for line in (tmp_path / "data" / "processed" / "test.jsonl").read_text().splitlines()]
    assert set(rows[0]) == {"id", "text", "label"} and {r["label"] for r in rows} <= {"Bearish", "Bullish", "Neutral"}

    # loading goes through the same local files the trainer/benchmark use
    from dslm.config import get_config
    from dslm.data.io import load_split

    assert len(load_split(get_config(), "train")) == manifest["splits"]["train"]["rows"]
