# ruff: noqa: I001
"""Export the trained adapter: merged 16-bit weights -> GGUF (4-bit) -> Hugging Face Hub.

    python -m dslm.training.export          # local GGUF only
    python -m dslm.training.export --push   # also push adapter + GGUF repos and tag the version
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dslm.config import get_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--adapter-dir", default=None)
    args = ap.parse_args()

    cfg = get_config()
    adapter_dir = args.adapter_dir or cfg.train.adapter_dir
    token = os.environ.get("HF_TOKEN")
    if args.push and not token:
        raise SystemExit("HF_TOKEN is required for --push")

    from unsloth import FastLanguageModel  # import first

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_dir, max_seq_length=cfg.train.max_seq_length, dtype=None, load_in_4bit=True
    )

    gguf_dir = Path("artifacts/gguf")
    quants = cfg.export.gguf_quants
    print(f"Merging + converting to GGUF {quants} (this builds llama.cpp on first run; takes a few minutes) ...")
    model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method=quants)

    if args.push:
        from dslm import hub

        print(f"Pushing LoRA adapter -> {cfg.export.adapter_repo}")
        model.push_to_hub(cfg.export.adapter_repo, token=token)
        tokenizer.push_to_hub(cfg.export.adapter_repo, token=token)
        from huggingface_hub import HfApi

        for name in hub.LINEAGE_FILES:  # lineage travels with the model: reproducibility without the Colab VM
            src = Path("artifacts") / name
            if src.exists():
                HfApi(token=token).upload_file(
                    path_or_fileobj=str(src), path_in_repo=name, repo_id=cfg.export.adapter_repo, repo_type="model"
                )
        print(f"Pushing GGUF -> {cfg.export.gguf_repo}")
        model.push_to_hub_gguf(cfg.export.gguf_repo, tokenizer, quantization_method=quants, token=token)
        for repo in (cfg.export.adapter_repo, cfg.export.gguf_repo):
            hub.tag_version(repo, cfg.project.version, "model", token)
        print("Done. Next: `python -m dslm.hub publish-card` after you have benchmark results.")


if __name__ == "__main__":
    main()
