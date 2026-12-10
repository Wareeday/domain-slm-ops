import json

from dslm.hub import render_model_card


def test_model_card_contains_benchmark_and_versions(bench_run, cfg):
    out, _ = bench_run
    summary = json.loads((out / "summary.json").read_text())
    manifest = {"hub_repo": "me/data", "hub_revision": "abcdef1234567890", "content_hash": "deadbeef"}
    card = render_model_card(cfg, "gguf", {"train_runtime": 1800, "eval_loss": 0.21, "peak_gpu_mem_gb": 7.5}, manifest, summary)
    assert card.startswith("---\nlicense:") and f"v{cfg.project.version}" in card
    assert "abcdef123456" in card and "deadbeef" in card
    assert "| Fine-tuned SLM" in card and "$ / 1k req" in card and "90 held-out test samples" in card
    no_bench = render_model_card(cfg, "adapter", {}, {}, None)
    assert "Benchmark" not in no_bench and "library_name: peft" in no_bench
