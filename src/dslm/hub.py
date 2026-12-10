"""Hugging Face Hub helpers: dataset/model versioning, git tags, auto-generated model cards.

    python -m dslm.hub publish-card   # after benchmarking: write model card with real metrics + tag vX.Y.Z
    python -m dslm.hub pull-lineage   # fetch train_metrics.json + data_manifest.json from the Hub
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dslm.config import Config, get_config


def _api(token: str):
    from huggingface_hub import HfApi

    return HfApi(token=token)


def push_dataset(dataset_dict, repo: str, token: str, private: bool, message: str) -> str:
    """Push a DatasetDict and return the resulting commit sha (the immutable dataset version)."""
    dataset_dict.push_to_hub(repo, token=token, private=private, commit_message=message)
    return _api(token).dataset_info(repo).sha


def tag_version(repo: str, version: str, repo_type: str, token: str, revision: str | None = None) -> None:
    """Create/refresh git tag v{version} so `revision='v1.0.0'` always resolves to this snapshot."""
    api = _api(token)
    api.create_tag(repo, tag=f"v{version}", revision=revision, repo_type=repo_type, exist_ok=True)


def repo_sha(repo: str, repo_type: str, token: str) -> str:
    api = _api(token)
    info = api.model_info(repo) if repo_type == "model" else api.dataset_info(repo)
    return info.sha


def _fmt(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def render_model_card(cfg: Config, kind: str, train_metrics: dict, manifest: dict, summary: dict | None) -> str:
    """kind: 'adapter' | 'gguf'. Includes benchmark table when a summary.json exists."""
    repo = cfg.export.adapter_repo if kind == "adapter" else cfg.export.gguf_repo
    fm = [
        "---",
        f"license: {cfg.export.license}",
        f"base_model: {cfg.train.base_model}",
        "library_name: peft" if kind == "adapter" else "library_name: gguf",
        "tags: [qlora, unsloth, text-classification, " + ("lora" if kind == "adapter" else "gguf, ollama") + "]",
        f"datasets: [{cfg.data.hub_dataset_repo}]",
        "---",
        "",
    ]
    body = [
        f"# {cfg.project.name} v{cfg.project.version} ({'LoRA adapter' if kind == 'adapter' else 'GGUF'})",
        "",
        f"Domain: **{cfg.domain.name}** - labels: {', '.join(cfg.domain.label_names)}.",
        f"Fine-tuned from `{cfg.train.base_model}` with QLoRA (r={cfg.train.lora_r}, alpha={cfg.train.lora_alpha}) using Unsloth.",
        "",
        "## Versioning",
        f"- Model repo: `{repo}` (git tag `v{cfg.project.version}`)",
        f"- Dataset: `{manifest.get('hub_repo') or cfg.data.hub_dataset_repo}` @ `{(manifest.get('hub_revision') or 'local')[:12]}`",
        f"- Dataset content hash: `{manifest.get('content_hash', 'n/a')}`",
        f"- Prompt family: `{cfg.train.chat_family}` (see `dslm/prompts.py`)",
        "",
        "## Training",
        f"- epochs={cfg.train.epochs}, lr={cfg.train.learning_rate}, "
        f"batch={cfg.train.per_device_batch_size}x{cfg.train.grad_accum_steps}, seq_len={cfg.train.max_seq_length}",
        f"- train_runtime_s={_fmt(train_metrics.get('train_runtime'), 0)}, "
        f"final_eval_loss={_fmt(train_metrics.get('eval_loss'))}, "
        f"peak_gpu_mem_gb={_fmt(train_metrics.get('peak_gpu_mem_gb'), 2)}",
    ]
    if summary:
        body += ["", f"## Benchmark ({summary['meta']['n_samples']} held-out test samples)", "",
                 "| Model | Accuracy | Macro-F1 | Format OK | p50 ms | p95 ms | $ / 1k req |",
                 "|---|---|---|---|---|---|---|"]
        for m in summary["models"].values():
            body.append(
                f"| {m['display_name']} | {_fmt(m['accuracy'])} | {_fmt(m['macro_f1'])} | "
                f"{_fmt(m['format_compliance'])} | {_fmt(m['latency_ms']['p50'], 0)} | "
                f"{_fmt(m['latency_ms']['p95'], 0)} | {_fmt(m['cost_per_1k_usd'], 4)} |"
            )
        body += ["", f"Latency measured on: `{summary['meta']['platform']}`. See the repo dashboard for confusion matrices."]
    return "\n".join(fm + body) + "\n"


LINEAGE_FILES = ("train_metrics.json", "data_manifest.json")


def pull_lineage(cfg: Config, token: str | None) -> None:
    """Fetch train_metrics.json / data_manifest.json (uploaded by `export --push`) into artifacts/."""
    from huggingface_hub import hf_hub_download

    Path("artifacts").mkdir(exist_ok=True)
    for name in LINEAGE_FILES:
        try:
            src = hf_hub_download(cfg.export.adapter_repo, name, token=token)
            Path("artifacts", name).write_bytes(Path(src).read_bytes())
            print(f"pulled {name}")
        except Exception as e:
            print(f"could not pull {name}: {e}")


def _publish_card(args) -> None:
    cfg = get_config()
    token = os.environ["HF_TOKEN"]
    if not all(Path("artifacts", n).exists() for n in LINEAGE_FILES):
        pull_lineage(cfg, token)
    tm_path, mf_path = Path("artifacts/train_metrics.json"), Path("artifacts/data_manifest.json")
    train_metrics = json.loads(tm_path.read_text()) if tm_path.exists() else {}
    manifest = json.loads(mf_path.read_text()) if mf_path.exists() else {}
    sp = Path(cfg.benchmark.output_dir) / "latest" / "summary.json"
    summary = json.loads(sp.read_text()) if sp.exists() else None
    api = _api(token)
    for kind, repo in (("adapter", cfg.export.adapter_repo), ("gguf", cfg.export.gguf_repo)):
        card = render_model_card(cfg, kind, train_metrics, manifest, summary)
        api.upload_file(
            path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, repo_type="model",
            commit_message=f"model card v{cfg.project.version}",
        )
        if summary:
            api.upload_file(
                path_or_fileobj=json.dumps(summary, indent=2).encode(), path_in_repo="benchmark_summary.json",
                repo_id=repo, repo_type="model", commit_message="benchmark summary",
            )
        tag_version(repo, cfg.project.version, "model", token)
        print(f"Updated card + tag v{cfg.project.version}: https://huggingface.co/{repo}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["publish-card", "pull-lineage"])
    args = ap.parse_args()
    if args.command == "publish-card":
        _publish_card(args)
    else:
        pull_lineage(get_config(), os.environ.get("HF_TOKEN"))


if __name__ == "__main__":
    main()
