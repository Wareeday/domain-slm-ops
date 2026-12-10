"""One async client for every backend (Ollama, Gemini, OpenAI, Groq, vLLM...) via the OpenAI protocol.

The gateway and the benchmark use *this same class*, so the benchmark measures exactly the serving path.
Cost = API list-price tokens + (optional) self-host GPU time.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from dataclasses import dataclass

from dslm.config import ModelSpec


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float
    confidence: float | None
    model: str
    attempts: int = 1


def compute_cost(spec: ModelSpec, prompt_tokens: int, completion_tokens: int, latency_ms: float) -> float:
    api = prompt_tokens / 1e6 * spec.price_in_per_mtok + completion_tokens / 1e6 * spec.price_out_per_mtok
    gpu = spec.gpu_hour_usd * latency_ms / 3_600_000  # dedicated GPU, no batching (conservative)
    return api + gpu


class _RateLimiter:
    """Spaces calls to respect a requests-per-minute quota (free-tier friendly)."""

    def __init__(self, rpm: int):
        self.interval = 60.0 / rpm
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        if delay:
            await asyncio.sleep(delay)


def _first_token_confidence(choice) -> float | None:
    lp = getattr(choice, "logprobs", None)
    content = getattr(lp, "content", None) if lp else None
    if not content:
        return None
    try:
        return float(math.exp(content[0].logprob))
    except (AttributeError, TypeError, OverflowError):
        return None


class LLMClient:
    def __init__(self, key: str, spec: ModelSpec, client=None):
        self.key = key
        self.spec = spec
        if client is None:
            from openai import AsyncOpenAI

            api_key = os.environ.get(spec.api_key_env, "") if spec.api_key_env else ""
            client = AsyncOpenAI(
                base_url=spec.base_url, api_key=api_key or "not-needed", timeout=spec.timeout_s, max_retries=0
            )
        self._client = client
        self._sem = asyncio.Semaphore(spec.concurrency)
        self._limiter = _RateLimiter(spec.rpm) if spec.rpm else None

    @property
    def configured(self) -> bool:
        return self.spec.kind == "local" or not self.spec.api_key_env or bool(os.environ.get(self.spec.api_key_env))

    async def chat(self, messages: list[dict[str, str]]) -> LLMResult:
        from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

        s = self.spec
        kwargs: dict = dict(
            model=s.model, messages=messages, max_tokens=s.max_tokens, temperature=s.temperature
        )
        if s.logprobs:
            kwargs.update(logprobs=True, top_logprobs=5)
        if s.extra_body:
            kwargs["extra_body"] = s.extra_body

        last_err: Exception | None = None
        async with self._sem:
            for attempt in range(1, s.retries + 2):
                if self._limiter:
                    await self._limiter.wait()
                t0 = time.perf_counter()
                try:
                    resp = await self._client.chat.completions.create(**kwargs)
                except (RateLimitError, APIConnectionError, APITimeoutError) as e:
                    last_err = e
                except APIStatusError as e:
                    if e.status_code < 500 and e.status_code != 429:
                        raise LLMError(f"{self.key}: HTTP {e.status_code}: {e}") from e
                    last_err = e
                else:
                    latency_ms = (time.perf_counter() - t0) * 1000  # successful attempt only
                    choice = resp.choices[0]
                    text = (choice.message.content or "").strip()
                    usage = resp.usage
                    pt = getattr(usage, "prompt_tokens", None)
                    ct = getattr(usage, "completion_tokens", None)
                    if pt is None:
                        pt = max(1, sum(len(m["content"]) for m in messages) // 4)
                    if ct is None:
                        ct = max(1, len(text) // 4)
                    return LLMResult(
                        text=text,
                        prompt_tokens=int(pt),
                        completion_tokens=int(ct),
                        latency_ms=latency_ms,
                        cost_usd=compute_cost(s, int(pt), int(ct), latency_ms),
                        confidence=_first_token_confidence(choice) if s.logprobs else None,
                        model=self.key,
                        attempts=attempt,
                    )
                if attempt <= s.retries:
                    await asyncio.sleep(min(30.0, 1.5 ** attempt + 0.5))
        raise LLMError(f"{self.key}: failed after {s.retries + 1} attempts: {last_err!r}")


def build_clients(models: dict[str, ModelSpec]) -> dict[str, LLMClient]:
    return {k: LLMClient(k, spec) for k, spec in models.items() if spec.enabled}
