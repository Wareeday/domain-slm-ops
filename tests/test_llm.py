import json

import httpx
import pytest
from openai import AsyncOpenAI

from dslm.config import ModelSpec
from dslm.llm import LLMClient, LLMError, compute_cost


def completion(text="Bullish", logprob=-0.05, usage=True):
    body = {
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text},
                     "logprobs": {"content": [{"token": "Bull", "logprob": logprob, "bytes": None, "top_logprobs": []}],
                                  "refusal": None}}],
    }
    if usage:
        body["usage"] = {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102}
    return body


def make_client(handler, **spec_kw):
    spec = ModelSpec(display_name="t", base_url="http://test/v1", model="m", **spec_kw)
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return LLMClient("t", spec, client=AsyncOpenAI(base_url=spec.base_url, api_key="k", http_client=http, max_retries=0))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def _noop(_):
        return None

    monkeypatch.setattr("dslm.llm.asyncio.sleep", _noop)


async def test_success_cost_and_confidence():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json=completion())

    c = make_client(handler, logprobs=True, price_in_per_mtok=1.0, price_out_per_mtok=4.0, max_tokens=8)
    r = await c.chat([{"role": "user", "content": "hi"}])
    assert r.text == "Bullish" and r.prompt_tokens == 100 and r.completion_tokens == 2
    assert r.confidence == pytest.approx(0.951, abs=1e-3)
    assert r.cost_usd == pytest.approx(100 / 1e6 * 1.0 + 2 / 1e6 * 4.0, rel=0.05)
    assert seen["logprobs"] is True and seen["max_tokens"] == 8 and seen["temperature"] == 0.0


async def test_retries_rate_limit_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json=completion(usage=False))

    r = await make_client(handler, retries=3).chat([{"role": "user", "content": "hi"}])
    assert calls["n"] == 3 and r.attempts == 3
    assert r.prompt_tokens >= 1 and r.completion_tokens >= 1  # estimated when usage is missing


async def test_client_error_is_not_retried():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(404, json={"error": {"message": "model not found"}})

    with pytest.raises(LLMError, match="404"):
        await make_client(handler, retries=3).chat([{"role": "user", "content": "hi"}])
    assert calls["n"] == 1


async def test_gives_up_after_retries():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(503, json={"error": {"message": "overloaded"}})

    with pytest.raises(LLMError, match="failed after 3 attempts"):
        await make_client(handler, retries=2).chat([{"role": "user", "content": "hi"}])
    assert calls["n"] == 3


def test_compute_cost_includes_gpu_time():
    spec = ModelSpec(display_name="t", base_url="x", model="m", gpu_hour_usd=3.6)
    assert compute_cost(spec, 100, 2, latency_ms=1000) == pytest.approx(0.001)
