import asyncio
import json
import zlib
from argparse import Namespace

import pytest

from dslm.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


class FakeClient:
    """Stands in for LLMClient: returns scripted outputs, no network."""

    def __init__(self, key, cfg_models, text="Neutral", confidence=None, cost=0.0, fail=False, pt=20, ct=2):
        self.key = key
        self.spec = cfg_models[key]
        self.text, self.confidence, self.cost, self.fail, self.pt, self.ct = text, confidence, cost, fail, pt, ct
        self.calls = 0

    configured = True

    async def chat(self, messages):
        from dslm.llm import LLMError, LLMResult

        self.calls += 1
        if self.fail:
            raise LLMError(f"{self.key} down")
        text = self.text(messages) if callable(self.text) else self.text
        return LLMResult(text=text, prompt_tokens=self.pt, completion_tokens=self.ct, latency_ms=5.0,
                         cost_usd=self.cost, confidence=self.confidence, model=self.key)


# ------------------------------------------------------------------------------------------------
# Synthetic end-to-end benchmark run (no network): scripted backends with known accuracy levels.
# ------------------------------------------------------------------------------------------------
LABELS = ["Bearish", "Bullish", "Neutral"]


def _true_label(text: str) -> str:
    return LABELS[int(text.split("#")[1].split()[0]) % 3]


def _script(rate_correct, invalid_every=0, conf_correct=0.97, conf_wrong=0.45):
    """Deterministic 'model': correct for a fixed share of rows, wrong otherwise; optional format breaks."""

    def fn(messages):
        text = messages[-1]["content"]
        h = zlib.crc32(text.encode()) % 100
        true = _true_label(text)
        if invalid_every and h % invalid_every == 0:
            return "I would say the outlook looks fairly positive."
        if h < rate_correct * 100:
            return true
        return LABELS[(LABELS.index(true) + 1) % 3]

    return fn


@pytest.fixture
def bench_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    rows = [{"id": i, "text": f"headline #{i} about markets", "label": LABELS[i % 3]} for i in range(90)]
    (tmp_path / "data" / "processed" / "test.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    from dslm.config import get_config
    from dslm.evaluation import benchmark

    cfg = get_config()
    fakes = {
        "base": FakeClient("base", cfg.models, text=_script(0.55, invalid_every=4), cost=0.0),
        "finetuned": FakeClient("finetuned", cfg.models, text=_script(0.85), confidence=0.9, cost=0.0),
        "frontier": FakeClient("frontier", cfg.models, text=_script(0.96), cost=0.001),
    }

    # fine-tuned confidence: high when the scripted answer is right, low when wrong (a calibrated model)
    async def chat_ft(messages, _orig=fakes["finetuned"].chat):
        r = await _orig(messages)
        true = _true_label(messages[-1]["content"])
        r.confidence = 0.97 if r.text == true else 0.40
        return r

    fakes["finetuned"].chat = chat_ft
    monkeypatch.setattr(benchmark, "build_clients", lambda models: fakes)
    args = Namespace(contenders=None, limit=None, run_id="synthetic", no_resume=True)
    out = asyncio.run(benchmark.main_async(args))
    return out, fakes
