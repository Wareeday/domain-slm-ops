"""Typed configuration loaded from configs/config.yaml with ${ENV} expansion."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def load_dotenv(path: Path) -> None:
    """Minimal .env loader (does not override variables that are already set)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.split(" #")[0].strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


def expand_env(obj: Any) -> Any:
    if isinstance(obj, str):

        def _sub(m: re.Match) -> str:
            val = os.environ.get(m.group(1))
            if val:  # empty string counts as unset so defaults still apply
                return val
            return m.group(2) if m.group(2) is not None else ""

        return _ENV.sub(_sub, obj)
    if isinstance(obj, dict):
        return {k: expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env(v) for v in obj]
    return obj


class ProjectCfg(BaseModel):
    name: str
    version: str = "0.1.0"
    hf_username: str = ""


class DomainCfg(BaseModel):
    name: str
    label_names: list[str]
    system_prompt: str

    @property
    def system(self) -> str:
        return self.system_prompt.format(labels=", ".join(self.label_names)).strip()


class DataCfg(BaseModel):
    hf_source: str
    text_field: str = "text"
    label_field: str = "label"
    label_map: dict[str, str]
    seed: int = 42
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    min_chars: int = 5
    max_train_samples: int | None = None
    local_dir: str = "data/processed"
    hub_dataset_repo: str = ""
    hub_revision: str | None = None
    private: bool = False


class TrainCfg(BaseModel):
    base_model: str
    chat_family: str = "llama3"
    max_seq_length: int = 512
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: list[str]
    epochs: float = 1
    max_steps: int = -1
    learning_rate: float = 2e-4
    per_device_batch_size: int = 8
    grad_accum_steps: int = 2
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    lr_scheduler: str = "linear"
    optim: str = "adamw_8bit"
    seed: int = 3407
    eval_samples: int = 500
    eval_steps: int = 100
    logging_steps: int = 10
    output_dir: str = "artifacts/run"
    adapter_dir: str = "artifacts/adapter"
    report_to: str = "none"


class ExportCfg(BaseModel):
    gguf_quants: list[str] = ["q4_k_m"]
    adapter_repo: str = ""
    gguf_repo: str = ""
    license: str = "other"
    ollama_model_name: str = "fin-slm"
    ollama_quant: str = "Q4_K_M"
    ollama_dir: str = "artifacts/ollama"


class ModelSpec(BaseModel):
    display_name: str
    kind: Literal["local", "api"] = "api"
    base_url: str
    api_key_env: str | None = None
    model: str
    enabled: bool = True
    max_tokens: int = 16
    temperature: float = 0.0
    timeout_s: float = 60.0
    retries: int = 3
    concurrency: int = 1
    rpm: int | None = None
    logprobs: bool = False
    price_in_per_mtok: float = 0.0
    price_out_per_mtok: float = 0.0
    gpu_hour_usd: float = 0.0
    extra_body: dict[str, Any] = Field(default_factory=dict)


class CacheCfg(BaseModel):
    enabled: bool = True
    redis_url: str = "redis://localhost:6379/0"
    embedder: Literal["fastembed", "hashing"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    similarity_threshold: float = 0.95
    ttl_seconds: int = 7 * 24 * 3600
    key_prefix: str = "dslm"
    max_scan: int = 5000
    guard_words: list[str] | None = None


class CascadeCfg(BaseModel):
    primary: str = "finetuned"
    fallback: str = "frontier"
    min_confidence: float = 0.0


class ServingCfg(BaseModel):
    default_mode: str = "cascade"
    max_text_chars: int = 4000
    rate_limit_per_min: int = 120
    cache: CacheCfg = Field(default_factory=CacheCfg)
    cascade: CascadeCfg = Field(default_factory=CascadeCfg)


class BenchmarkCfg(BaseModel):
    contenders: list[str] = ["base", "finetuned", "frontier"]
    split: str = "test"
    n_samples: int = 300
    warmup: int = 2
    output_dir: str = "results/benchmarks"
    cascade_thresholds: list[float] = [0.0, 0.5, 0.7, 0.9, 0.99]


class Config(BaseModel):
    project: ProjectCfg
    domain: DomainCfg
    data: DataCfg
    train: TrainCfg
    export: ExportCfg
    models: dict[str, ModelSpec]
    serving: ServingCfg = Field(default_factory=ServingCfg)
    benchmark: BenchmarkCfg = Field(default_factory=BenchmarkCfg)


def load_config(path: str | os.PathLike | None = None) -> Config:
    load_dotenv(ROOT / ".env")
    load_dotenv(Path.cwd() / ".env")
    cfg_path = Path(path or os.environ.get("DSLM_CONFIG") or ROOT / "configs" / "config.yaml")
    raw = yaml.safe_load(cfg_path.read_text())
    return Config.model_validate(expand_env(raw))


@lru_cache(maxsize=1)
def get_config() -> Config:
    return load_config()
