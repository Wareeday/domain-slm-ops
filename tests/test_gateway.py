import fakeredis.aioredis
import httpx
import pytest

from dslm.serving.cache import HashingEmbedder, SemanticCache
from dslm.serving.gateway import Deps, create_app
from dslm.serving.router import Router
from dslm.serving.stats import StatsStore
from tests.conftest import FakeClient


@pytest.fixture
async def env(cfg, monkeypatch):
    monkeypatch.delenv("GATEWAY_API_KEYS", raising=False)
    cfg = cfg.model_copy(deep=True)
    cfg.serving.cascade.min_confidence = 0.8
    cfg.serving.rate_limit_per_min = 5
    redis = fakeredis.aioredis.FakeRedis(decode_responses=False)
    slm = FakeClient("finetuned", cfg.models, text="Bullish", confidence=0.95, cost=0.0, pt=40, ct=2)
    fr = FakeClient("frontier", cfg.models, text="Bearish", cost=0.002, pt=40, ct=2)
    deps = Deps(cfg, Router(cfg, {"finetuned": slm, "frontier": fr}), redis,
                SemanticCache(redis, HashingEmbedder(), threshold=0.9), StatsStore(redis))
    return cfg, deps, slm, fr


def client_for(deps, **headers):
    app = create_app(deps)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", headers=headers)


async def test_health_ready_models(env):
    _, deps, *_ = env
    async with client_for(deps) as c:
        assert (await c.get("/health")).json() == {"status": "ok"}
        ready = (await c.get("/ready")).json()
        assert ready["redis"] is True and ready["semantic_cache"] is True
        models = (await c.get("/v1/models")).json()
        assert models["modes"] == ["finetuned", "frontier", "cascade"] and models["default"] == "cascade"


async def test_predict_miss_then_cache_hit_and_stats(env):
    cfg, deps, slm, fr = env
    async with client_for(deps) as c:
        body = {"text": "Tesla shares jump 8% after record deliveries"}
        r1 = (await c.post("/v1/predict", json=body)).json()
        assert r1["label"] == "Bullish" and r1["cache"]["hit"] is False and r1["route"] == ["finetuned"]
        assert r1["request_id"]
        r2 = (await c.post("/v1/predict", json=body)).json()
        assert r2["cache"] == {"hit": True, "kind": "exact", "similarity": 1.0}
        assert r2["usage"]["cost_usd"] == 0 and r2["usage"]["frontier_equivalent_cost_usd"] > 0
        assert slm.calls == 1  # second answer never touched the model
        r3 = (await c.post("/v1/predict", json={"text": "Tesla shares jump 8% after record deliveries today"})).json()
        assert r3["cache"]["kind"] == "semantic"
        r4 = (await c.post("/v1/predict", json={"text": "Tesla shares plunge 8% after record deliveries"})).json()
        assert r4["cache"]["hit"] is False and slm.calls == 2  # guard: opposite direction not served from cache

        s = (await c.get("/v1/stats")).json()
        assert s["requests"] == 4 and s["cache_hits"] == 2 and s["semantic_hits"] == 1
        assert s["cache_hit_rate"] == 0.5 and s["savings_pct"] > 0
        assert "metrics" not in s


async def test_use_cache_false_and_explicit_model(env):
    _, deps, slm, fr = env
    async with client_for(deps) as c:
        body = {"text": "Oil steady", "model": "frontier", "use_cache": False}
        for _ in range(2):
            r = (await c.post("/v1/predict", json=body)).json()
            assert r["label"] == "Bearish" and r["usage"]["cost_usd"] == 0.002
        assert fr.calls == 2


async def test_cascade_escalation_reported(env):
    cfg, deps, slm, fr = env
    slm.confidence = 0.2
    async with client_for(deps) as c:
        r = (await c.post("/v1/predict", json={"text": "Mixed signals from the Fed today"})).json()
        assert r["escalated"] and r["route"] == ["finetuned", "frontier"] and r["label"] == "Bearish"
        st = (await c.get("/v1/stats")).json()
        assert st["escalations"] == 1
        one_call = fr.pt / 1e6 * cfg.models["frontier"].price_in_per_mtok + fr.ct / 1e6 * cfg.models["frontier"].price_out_per_mtok
        assert st["frontier_equivalent_cost_usd"] == pytest.approx(one_call)  # not double counted


async def test_invalid_outputs_are_not_cached(env):
    _, deps, slm, fr = env
    slm.text, slm.confidence = "no idea", None
    fr.fail = True
    async with client_for(deps) as c:
        r = await c.post("/v1/predict", json={"text": "Gibberish headline here", "model": "finetuned"})
        assert r.status_code == 200 and r.json()["label"] is None
        await c.post("/v1/predict", json={"text": "Gibberish headline here", "model": "finetuned"})
        assert slm.calls == 2


async def test_validation_errors(env):
    _, deps, *_ = env
    async with client_for(deps) as c:
        assert (await c.post("/v1/predict", json={"text": ""})).status_code == 422
        assert (await c.post("/v1/predict", json={"text": "ok", "model": "gpt-9"})).status_code == 422
        too_long = "x" * (deps.cfg.serving.max_text_chars + 1)
        assert (await c.post("/v1/predict", json={"text": too_long})).status_code == 413


async def test_upstream_failure_is_502(env):
    _, deps, slm, fr = env
    fr.fail = True
    async with client_for(deps) as c:
        r = await c.post("/v1/predict", json={"text": "Anything here", "model": "frontier"})
        assert r.status_code == 502


async def test_api_key_auth(env, monkeypatch):
    _, deps, *_ = env
    monkeypatch.setenv("GATEWAY_API_KEYS", "k1,k2")
    async with client_for(deps) as c:
        assert (await c.post("/v1/predict", json={"text": "hello world"})).status_code == 401
    async with client_for(deps, **{"X-API-Key": "bad"}) as c:
        assert (await c.post("/v1/predict", json={"text": "hello world"})).status_code == 401
    async with client_for(deps, **{"X-API-Key": "k2"}) as c:
        assert (await c.post("/v1/predict", json={"text": "hello world"})).status_code == 200
        assert (await c.get("/v1/stats")).status_code == 200


async def test_rate_limit(env):
    _, deps, *_ = env
    async with client_for(deps) as c:
        codes = [(await c.post("/v1/predict", json={"text": f"headline {i}"})).status_code for i in range(7)]
    assert codes[:5] == [200] * 5 and codes[5:] == [429, 429]


async def test_degrades_without_redis(env):
    cfg, deps, slm, fr = env
    deps.redis = deps.cache = deps.stats = None
    async with client_for(deps) as c:
        r = await c.post("/v1/predict", json={"text": "No cache available"})
        assert r.status_code == 200 and r.json()["cache"]["hit"] is False
        assert (await c.get("/v1/stats")).status_code == 503


async def test_metrics_endpoint(env):
    _, deps, *_ = env
    async with client_for(deps) as c:
        await c.post("/v1/predict", json={"text": "metrics please"})
        m = await c.get("/metrics/")
        assert m.status_code == 200 and "gateway_requests_total" in m.text
