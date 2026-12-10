"""Dataset preparation: download -> clean -> de-duplicate -> stratified split -> manifest -> push to the Hub.

    python -m dslm.data.prepare            # full run, pushes to the Hub when HF_TOKEN is set
    python -m dslm.data.prepare --no-push  # offline

Every run writes ``artifacts/data_manifest.json`` (counts, label distribution, content hash, Hub commit sha),
which the trainer / benchmark / dashboard use to pin the exact dataset version.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from dslm.config import Config, get_config
from dslm.data.io import split_path, write_jsonl

MANIFEST_PATH = Path("artifacts/data_manifest.json")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def map_label(raw, label_map: dict[str, str], label_names: list[str]) -> str | None:
    """Source label (int id or string) -> one of our label names."""
    if str(raw) in label_map:
        return label_map[str(raw)]
    lowered = {n.lower(): n for n in label_names}
    return lowered.get(str(raw).strip().lower())


def clean_rows(
    raw_rows: list[dict], text_field: str, label_field: str, label_map: dict[str, str],
    label_names: list[str], min_chars: int,
) -> tuple[list[dict], dict]:
    seen: set[str] = set()
    rows: list[dict] = []
    stats = Counter()
    for r in raw_rows:
        stats["raw"] += 1
        text = (r.get(text_field) or "").strip()
        label = map_label(r.get(label_field), label_map, label_names)
        if len(text) < min_chars or label is None:
            stats["dropped_invalid"] += 1
            continue
        key = normalize(text)
        if key in seen:  # prevents the same headline leaking across train/test
            stats["dropped_duplicate"] += 1
            continue
        seen.add(key)
        rows.append({"text": text, "label": label})
    stats["kept"] = len(rows)
    return rows, dict(stats)


def stratified_split(
    rows: list[dict], val_fraction: float, test_fraction: float, seed: int
) -> dict[str, list[dict]]:
    """Deterministic per-label split. Adds a stable integer ``id`` to each row."""
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    out: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for label in sorted(by_label):
        items = sorted(by_label[label], key=lambda r: normalize(r["text"]))
        rng.shuffle(items)
        n_test = max(1, round(len(items) * test_fraction))
        n_val = max(1, round(len(items) * val_fraction))
        out["test"] += items[:n_test]
        out["validation"] += items[n_test : n_test + n_val]
        out["train"] += items[n_test + n_val :]
    for name in out:
        rng.shuffle(out[name])
        for i, r in enumerate(out[name]):
            r["id"] = i
        out[name] = [{"id": r["id"], "text": r["text"], "label": r["label"]} for r in out[name]]
    return out


def content_hash(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-push", action="store_true", help="skip Hugging Face Hub upload")
    ap.add_argument("--limit", type=int, default=None, help="debug: only use the first N source rows")
    args = ap.parse_args()

    cfg: Config = get_config()
    from datasets import load_dataset

    print(f"Downloading {cfg.data.hf_source} ...")
    dsd = load_dataset(cfg.data.hf_source)
    raw: list[dict] = []
    for ds in dsd.values():
        raw += [dict(r) for r in ds]
    if args.limit:
        raw = raw[: args.limit]

    rows, clean_stats = clean_rows(
        raw, cfg.data.text_field, cfg.data.label_field, cfg.data.label_map,
        cfg.domain.label_names, cfg.data.min_chars,
    )
    splits = stratified_split(rows, cfg.data.val_fraction, cfg.data.test_fraction, cfg.data.seed)

    paths = []
    for name, items in splits.items():
        p = split_path(cfg, name)
        write_jsonl(p, items)
        paths.append(p)
        print(f"  {name:<10} {len(items):>6} rows  {dict(Counter(r['label'] for r in items))}")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_version": cfg.project.version,
        "source": cfg.data.hf_source,
        "seed": cfg.data.seed,
        "cleaning": clean_stats,
        "splits": {n: {"rows": len(i), "labels": dict(Counter(r["label"] for r in i))} for n, i in splits.items()},
        "content_hash": content_hash(paths),
        "hub_repo": None,
        "hub_revision": None,
    }

    token = os.environ.get("HF_TOKEN")
    if not args.no_push and token and cfg.data.hub_dataset_repo:
        from datasets import Dataset, DatasetDict

        from dslm import hub

        dd = DatasetDict({n: Dataset.from_list(i) for n, i in splits.items()})
        sha = hub.push_dataset(
            dd, cfg.data.hub_dataset_repo, token, cfg.data.private,
            message=f"dataset v{cfg.project.version} ({manifest['content_hash']})",
        )
        hub.tag_version(cfg.data.hub_dataset_repo, cfg.project.version, "dataset", token, sha)
        manifest.update(hub_repo=cfg.data.hub_dataset_repo, hub_revision=sha)
        print(f"Pushed to https://huggingface.co/datasets/{cfg.data.hub_dataset_repo} @ {sha[:8]}")
    else:
        print("Hub push skipped (--no-push or HF_TOKEN not set).")

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"Manifest -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
