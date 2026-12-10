"""Reading dataset splits: local JSONL first, Hugging Face Hub (pinned revision) as fallback."""

from __future__ import annotations

import json
from pathlib import Path

from dslm.config import Config

SPLITS = ("train", "validation", "test")


def split_path(cfg: Config, split: str) -> Path:
    return Path(cfg.data.local_dir) / f"{split}.jsonl"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(cfg: Config, split: str, revision: str | None = None) -> list[dict]:
    """Rows are dicts: {id, text, label}. Local files win; otherwise pull the pinned Hub revision."""
    path = split_path(cfg, split)
    if path.exists():
        return read_jsonl(path)
    if not cfg.data.hub_dataset_repo:
        raise FileNotFoundError(f"{path} not found and no hub_dataset_repo configured. Run `make data` first.")
    from datasets import load_dataset  # lazy: not needed for serving

    rev = revision or cfg.data.hub_revision or "main"
    ds = load_dataset(cfg.data.hub_dataset_repo, split=split, revision=rev)
    return [dict(r) for r in ds]
