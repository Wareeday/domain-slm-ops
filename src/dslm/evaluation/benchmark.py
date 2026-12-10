"""Automated Base vs Fine-tuned vs Frontier benchmark: accuracy, latency, cost, significance, cascade replay.

    python -m dslm.evaluation.benchmark [--limit 100] [--contenders base,finetuned] [--no-resume]

Outputs results/benchmarks/<run_id>/{predictions.csv, summary.json} and refreshes results/benchmarks/latest/.
Predictions are streamed to JSONL while running, so a rate-limit/crash never loses finished work (resume).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import random
import shutil
import subprocess
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from dslm import __version__
from dslm.config import Config, get_config
from dslm.data.io import load_split
from dslm.evaluation.cascade import sweep
from dslm.evaluation.metrics import classification_report, latency_stats, mcnemar_exact
from dslm.llm import LLMClient, LLMError, build_clients
from dslm.prompts import build_messages, is_exact, parse_label


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def _hardware() -> str:
    parts = [platform.platform(), platform.processor() or platform.machine()]
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, stderr=subprocess.DEVNULL)
        parts.append("GPU: " + out.strip().splitlines()[0])
    except Exception:
        parts.append("GPU: none detected")
    return " | ".join(parts)


async def run_contender(key: str, client: LLMClient, rows: list[dict], cfg: Config, jsonl: Path, resume: bool) -> list[dict]:
    done: dict[int, dict] = {}
    if resume and jsonl.exists():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    elif jsonl.exists():
        jsonl.unlink()

    labels = cfg.domain.label_names
    todo = [r for r in rows if r["id"] not in done]
    print(f"[{key}] {len(done)} cached, {len(todo)} to run (concurrency={client.spec.concurrency}, rpm={client.spec.rpm})")

    # Warm-up (not recorded): loads the model into memory so the first sample does not pay the cold-start.
    failures, last_err = 0, None
    for r in rows[: cfg.benchmark.warmup]:
        try:
            await client.chat(build_messages(r["text"], cfg.domain))
        except LLMError as e:
            failures, last_err = failures + 1, e
    if cfg.benchmark.warmup and failures == cfg.benchmark.warmup and last_err:
        raise last_err  # backend unreachable / model missing: fail fast instead of recording N errors

    lock = asyncio.Lock()
    fh = jsonl.open("a", encoding="utf-8")
    counter = {"n": 0}

    async def one(r: dict) -> None:
        rec = {"id": r["id"], "text": r["text"], "true": r["label"], "model": key}
        try:
            res = await client.chat(build_messages(r["text"], cfg.domain))
            pred = parse_label(res.text, labels)
            rec.update(raw=res.text, pred=pred, correct=pred == r["label"], exact=is_exact(res.text, labels),
                       latency_ms=res.latency_ms, prompt_tokens=res.prompt_tokens,
                       completion_tokens=res.completion_tokens, cost_usd=res.cost_usd,
                       confidence=res.confidence, error=None)
        except LLMError as e:
            rec.update(raw="", pred=None, correct=False, exact=False, latency_ms=None, prompt_tokens=0,
                       completion_tokens=0, cost_usd=0.0, confidence=None, error=str(e)[:300])
        async with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            done[r["id"]] = rec
            counter["n"] += 1
            if counter["n"] % 25 == 0:
                print(f"[{key}] {counter['n']}/{len(todo)}")

    await asyncio.gather(*(one(r) for r in todo))
    fh.close()
    return [done[r["id"]] for r in rows if r["id"] in done]


def summarise_model(key: str, spec, preds: list[dict], labels: list[str]) -> dict:
    ok = [p for p in preds if not p.get("error")]
    rep = classification_report([p["true"] for p in preds], [p.get("pred") for p in preds], labels)
    n = len(preds)
    total_cost = sum(p.get("cost_usd") or 0.0 for p in preds)
    correct = sum(1 for p in preds if p.get("correct"))
    return {
        "display_name": spec.display_name,
        "model_id": spec.model,
        "kind": spec.kind,
        "n": n,
        "errors": n - len(ok),
        "accuracy": rep["accuracy"],
        "accuracy_ci95": rep["accuracy_ci95"],
        "macro_f1": rep["macro_f1"],
        "per_class": rep["per_class"],
        "confusion": rep["confusion"],
        "format_compliance": sum(1 for p in ok if p.get("exact")) / len(ok) if ok else 0.0,
        "invalid_rate": sum(1 for p in ok if p.get("pred") is None) / len(ok) if ok else 0.0,
        "latency_ms": latency_stats([p["latency_ms"] for p in ok if p.get("latency_ms") is not None]),
        "avg_prompt_tokens": sum(p["prompt_tokens"] for p in ok) / len(ok) if ok else 0.0,
        "avg_completion_tokens": sum(p["completion_tokens"] for p in ok) / len(ok) if ok else 0.0,
        "total_cost_usd": total_cost,
        "cost_per_1k_usd": total_cost / n * 1000 if n else 0.0,
        "cost_per_correct_usd": total_cost / correct if correct else None,
        "pricing": {"in_per_mtok": spec.price_in_per_mtok, "out_per_mtok": spec.price_out_per_mtok,
                    "gpu_hour_usd": spec.gpu_hour_usd},
    }


async def main_async(args) -> Path:
    cfg = get_config()
    labels = cfg.domain.label_names
    clients = build_clients(cfg.models)
    keys = [k.strip() for k in (args.contenders or ",".join(cfg.benchmark.contenders)).split(",") if k.strip()]
    keys = [k for k in keys if k in clients]
    skipped = [k for k in keys if not clients[k].configured]
    for k in skipped:
        print(f"[{k}] skipped: env var {clients[k].spec.api_key_env} is not set")
    keys = [k for k in keys if k not in skipped]

    rows = load_split(cfg, cfg.benchmark.split)
    random.Random(cfg.data.seed).shuffle(rows)
    n = args.limit or cfg.benchmark.n_samples
    rows = rows[:n]
    manifest_p = Path("artifacts/data_manifest.json")
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {}

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = Path(cfg.benchmark.output_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)

    all_preds: dict[str, list[dict]] = {}
    for key in keys:  # sequential across models => no GPU/CPU contention distorting latency
        try:
            all_preds[key] = await run_contender(key, clients[key], rows, cfg, out / f"raw_{key}.jsonl", not args.no_resume)
        except LLMError as e:
            print(f"[{key}] unavailable, skipped: {e}")
            skipped.append(key)

    models = {k: summarise_model(k, cfg.models[k], p, labels) for k, p in all_preds.items()}

    pairwise = {}
    for a, b in combinations(all_preds, 2):
        ca = {p["id"]: bool(p.get("correct")) for p in all_preds[a]}
        cb = {p["id"]: bool(p.get("correct")) for p in all_preds[b]}
        pairwise[f"{a}__vs__{b}"] = mcnemar_exact(ca, cb)

    casc_cfg = cfg.serving.cascade
    cascade = None
    if casc_cfg.primary in all_preds and casc_cfg.fallback in all_preds:
        cascade = sweep(all_preds[casc_cfg.primary], all_preds[casc_cfg.fallback], labels, cfg.benchmark.cascade_thresholds)

    summary = {
        "meta": {
            "run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_samples": len(rows), "split": cfg.benchmark.split, "platform": _hardware(),
            "git_sha": _git_sha(), "package_version": __version__, "project_version": cfg.project.version,
            "dataset_revision": manifest.get("hub_revision") or cfg.data.hub_revision,
            "dataset_hash": manifest.get("content_hash"), "labels": labels,
            "skipped": skipped, "cascade_pair": [casc_cfg.primary, casc_cfg.fallback],
        },
        "models": models,
        "pairwise_mcnemar": pairwise,
        "cascade_sweep": cascade,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["model", "id", "text", "true", "pred", "raw", "correct", "exact", "confidence",
                  "latency_ms", "prompt_tokens", "completion_tokens", "cost_usd", "error"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for preds in all_preds.values():
            w.writerows(preds)

    latest = Path(cfg.benchmark.output_dir) / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(out, latest, ignore=shutil.ignore_patterns("raw_*.jsonl"))
    _print_table(models)
    print(f"\nResults -> {out}   (also copied to {latest})")
    return out


def _print_table(models: dict) -> None:
    print(f"\n{'model':<12}{'acc':>8}{'macroF1':>9}{'fmtOK':>8}{'p50 ms':>9}{'p95 ms':>9}{'$/1k':>10}")
    for k, m in models.items():
        lat = m["latency_ms"]
        print(f"{k:<12}{m['accuracy']:>8.3f}{m['macro_f1']:>9.3f}{m['format_compliance']:>8.2f}"
              f"{(lat['p50'] or 0):>9.0f}{(lat['p95'] or 0):>9.0f}{m['cost_per_1k_usd']:>10.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--contenders", default=None, help="comma list, e.g. base,finetuned")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--no-resume", action="store_true")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
