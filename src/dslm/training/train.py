# ruff: noqa: I001
"""QLoRA fine-tuning with Unsloth (single free T4 on Colab/Kaggle).

    python -m dslm.training.train [--max-steps 30] [--max-train-samples 2000]

Loss is computed on the answer tokens only (train_on_responses_only). The adapter, tokenizer and a
``train_metrics.json`` (runtime, losses, GPU memory, dataset revision) are written under artifacts/.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import time
from pathlib import Path

from dslm.config import get_config
from dslm.data.io import load_split
from dslm.prompts import get_family, render_training_text


def _filter_kwargs(cls, kwargs: dict) -> dict:
    """TRL renames config fields between releases (max_seq_length->max_length, evaluation_strategy->eval_strategy).
    Resolve aliases against the installed version instead of pinning to one."""
    fields = {f.name for f in dataclasses.fields(cls)}
    aliases = {"max_seq_length": "max_length", "eval_strategy": "evaluation_strategy"}
    out = {}
    for k, v in kwargs.items():
        if k in fields:
            out[k] = v
        elif aliases.get(k) in fields:
            out[aliases[k]] = v
        else:
            print(f"[train] note: {cls.__name__} has no field '{k}' in this version - skipped")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-train-samples", type=int, default=None)
    args = ap.parse_args()

    cfg = get_config()
    t = cfg.train
    family = get_family(t.chat_family)

    # Unsloth must be imported before transformers / peft / trl so its patches apply.
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only

    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    manifest_path = Path("artifacts/data_manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    revision = cfg.data.hub_revision or manifest.get("hub_revision")

    train_rows = load_split(cfg, "train", revision)
    val_rows = load_split(cfg, "validation", revision)
    limit = args.max_train_samples or cfg.data.max_train_samples
    if limit:
        train_rows = train_rows[:limit]
    val_rows = val_rows[: t.eval_samples]
    print(f"train={len(train_rows)} val={len(val_rows)} dataset_revision={revision or 'local'}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=t.base_model, max_seq_length=t.max_seq_length, dtype=None, load_in_4bit=True
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=t.lora_r,
        target_modules=t.target_modules,
        lora_alpha=t.lora_alpha,
        lora_dropout=t.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=t.seed,
    )

    def to_dataset(rows: list[dict]) -> Dataset:
        texts = []
        for r in rows:
            text = render_training_text(r["text"], r["label"], cfg.domain, family)
            texts.append(text)
        return Dataset.from_dict({"text": texts})  # tokenizer adds BOS itself

    train_ds, val_ds = to_dataset(train_rows), to_dataset(val_rows)
    print("--- example training text ---\n" + train_ds[0]["text"] + "\n-----------------------------")

    sft_kwargs = dict(
        output_dir=t.output_dir,
        per_device_train_batch_size=t.per_device_batch_size,
        per_device_eval_batch_size=t.per_device_batch_size,
        gradient_accumulation_steps=t.grad_accum_steps,
        warmup_ratio=t.warmup_ratio,
        num_train_epochs=t.epochs,
        max_steps=args.max_steps if args.max_steps is not None else t.max_steps,
        learning_rate=t.learning_rate,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=t.logging_steps,
        eval_strategy="steps",
        eval_steps=t.eval_steps,
        save_strategy="no",
        optim=t.optim,
        weight_decay=t.weight_decay,
        lr_scheduler_type=t.lr_scheduler,
        seed=t.seed,
        report_to=t.report_to,
        dataset_text_field="text",
        max_seq_length=t.max_seq_length,
        packing=False,
        dataset_num_proc=2,
    )
    sft_config = SFTConfig(**_filter_kwargs(SFTConfig, sft_kwargs))

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    tok_kw = {"processing_class": tokenizer} if "processing_class" in trainer_params else {"tokenizer": tokenizer}
    trainer = SFTTrainer(model=model, train_dataset=train_ds, eval_dataset=val_ds, args=sft_config, **tok_kw)

    trainer = train_on_responses_only(
        trainer, instruction_part=family.instruction_part, response_part=family.response_part
    )

    start = time.time()
    stats = trainer.train()
    runtime = time.time() - start

    eval_losses = [h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h]
    metrics = {
        "base_model": t.base_model,
        "chat_family": t.chat_family,
        "dataset_revision": revision,
        "train_rows": len(train_rows),
        "train_runtime": runtime,
        "train_loss": stats.metrics.get("train_loss"),
        "eval_loss": eval_losses[-1] if eval_losses else None,
        "eval_loss_curve": eval_losses,
        "peak_gpu_mem_gb": (torch.cuda.max_memory_reserved() / 1024**3) if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "hyperparameters": t.model_dump(),
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/train_metrics.json").write_text(json.dumps(metrics, indent=2))

    adapter_dir = Path(t.adapter_dir)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Adapter saved to {adapter_dir}  (train {runtime / 60:.1f} min)")

    # Quick sanity check on a few validation rows
    FastLanguageModel.for_inference(model)
    for r in val_rows[:5]:
        prompt = family.render(cfg.domain.system, r["text"])
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(model.device)
        out = model.generate(**inputs, max_new_tokens=6, do_sample=False)
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        print(f"[sanity] gold={r['label']:<8} pred={gen!r}  | {r['text'][:70]}")


if __name__ == "__main__":
    main()
