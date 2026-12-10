"""FastAPI inference gateway: auth, rate-limit, semantic cache, cost-aware routing, metrics.

    uvicorn dslm.serving.gateway:app --port 8000

POST /v1/predict   {"text": "...", "model": "cascade|finetuned|base|frontier", "use_cache": true}
GET  /v1/stats     cost + cache savings   |  GET /v1/models  |  GET /health  |  GET /ready  |  GET /metrics
"""

from __future__ import annotations

import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_client import CollectorRegistry, Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from dslm.config import Config, get_config
from dslm.llm import LLMError, build_clients
from dslm.serving.cache import SemanticCache, build_embedder
from dslm.serving.router import Router
from dslm.serving.stats import StatsStore

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("dslm.gateway")


# ----------------------------- schemas -----------------------------
class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    model: str | None = Field(None, description="cascade | finetuned | base | frontier (default from config)")
    use_cache: bool = True


class CacheInfo(BaseModel):
    hit: bool
    kind: str | None = None
    similarity: float | None = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    frontier_equivalent_cost_usd: float


class PredictResponse(BaseModel):
    request_id: str
    label: str | None
    raw_output: str
    model_used: str
    mode: str
    route: list[str]
    escalated: bool
    confidence: float | None
    cache: CacheInfo
    usage: Usage
    latency_ms: float


# ----------------------------- dependencies -----------------------------
@dataclass
class Deps:
    cfg: Config
    router: Router
    redis: object | None
    cache: SemanticCache | None
    stats: StatsStore | None


def _metrics(registry: CollectorRegistry):
    return (
        Counter("gateway_requests_total", "Requests", ["mode", "model_used", "cache"], registry=registry),
        Histogram(
            "gateway_request_latency_seconds", "End-to-end latency", ["mode"], registry=registry,
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
        ),
        Counter("gateway_cost_usd_total", "Spend (list-price USD)", ["model_used"], registry=registry),
        Counter("gateway_escalations_total", "SLM->frontier escalations", registry=registry),
    )


async def build_deps(cfg: Config) -> Deps:
    clients = build_clients(cfg.models)
    redis = cache = stats = None
    try:
        import redis.asyncio as aioredis

        redis = aioredis.from_url(cfg.serving.cache.redis_url, decode_responses=False)
        await redis.ping()
        stats = StatsStore(redis, cfg.serving.cache.key_prefix)
        if cfg.serving.cache.enabled:
            cc = cfg.serving.cache
            cache = SemanticCache(
                redis, build_embedder(cc.embedder, cc.embedding_model), prefix=cc.key_prefix,
                threshold=cc.similarity_threshold, ttl=cc.ttl_seconds, max_scan=cc.max_scan, guard_words=cc.guard_words,
            )
            await cache.setup()
    except Exception as e:
        log.warning("Redis unavailable (%s): caching, stats and rate-limiting are disabled", e)
        redis = cache = stats = None
    return Deps(cfg, Router(cfg, clients), redis, cache, stats)


# ----------------------------- app factory -----------------------------
def create_app(deps: Deps | None = None, cfg: Config | None = None) -> FastAPI:
    holder: dict = {"deps": deps}
    api_keys = [k.strip() for k in os.environ.get("GATEWAY_API_KEYS", "").split(",") if k.strip()]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if holder["deps"] is None:
            holder["deps"] = await build_deps(cfg or get_config())
        yield
        d = holder["deps"]
        if d and d.redis is not None and deps is None:
            await d.redis.aclose()

    app = FastAPI(title="Domain SLM Gateway", version="1.0.0", lifespan=lifespan)
    registry = CollectorRegistry()  # per-app registry: several apps can coexist in one process (tests)
    req_counter, latency_hist, cost_counter, esc_counter = _metrics(registry)
    app.mount("/metrics", make_asgi_app(registry))

    def get_deps() -> Deps:
        d = holder["deps"]
        if d is None:
            raise HTTPException(503, "gateway not initialised")
        return d

    async def auth(request: Request, x_api_key: str | None = Header(None)) -> str:
        if api_keys:
            if not x_api_key or not any(secrets.compare_digest(x_api_key, k) for k in api_keys):
                raise HTTPException(401, "invalid or missing X-API-Key")
            return x_api_key
        return request.client.host if request.client else "anon"

    async def rate_limit(identity: str = Depends(auth), d: Deps = Depends(get_deps)) -> None:
        if d.redis is None:
            return
        window = int(time.time() // 60)
        key = f"{d.cfg.serving.cache.key_prefix}:rl:{identity}:{window}"
        try:
            n = await d.redis.incr(key)
            if n == 1:
                await d.redis.expire(key, 70)
        except Exception:  # Redis hiccup must not take the API down
            return
        if n > d.cfg.serving.rate_limit_per_min:
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": "30"})

    @app.middleware("http")
    async def request_id_mw(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response

    @app.exception_handler(LLMError)
    async def llm_error_handler(_: Request, exc: LLMError):
        return JSONResponse(status_code=502, content={"detail": f"upstream model error: {exc}"})

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(d: Deps = Depends(get_deps)):
        redis_ok = False
        if d.redis is not None:
            try:
                redis_ok = bool(await d.redis.ping())
            except Exception:
                redis_ok = False
        return {
            "status": "ready",
            "redis": redis_ok,
            "semantic_cache": d.cache is not None,
            "vector_search": bool(d.cache and d.cache.vector_search),
            "backends": {k: c.configured for k, c in d.router.clients.items()},
        }

    @app.get("/v1/models")
    async def models(d: Deps = Depends(get_deps)):
        return {
            "default": d.cfg.serving.default_mode,
            "modes": d.router.modes(),
            "backends": {k: {"model": c.spec.model, "display_name": c.spec.display_name} for k, c in d.router.clients.items()},
        }

    @app.get("/v1/stats", dependencies=[Depends(auth)])
    async def stats(d: Deps = Depends(get_deps)):
        if d.stats is None:
            raise HTTPException(503, "stats unavailable (Redis down)")
        return await d.stats.summary()

    @app.post("/v1/predict", response_model=PredictResponse, dependencies=[Depends(rate_limit)])
    async def predict(body: PredictRequest, request: Request, d: Deps = Depends(get_deps)):
        t0 = time.perf_counter()
        text = body.text.strip()
        if len(text) > d.cfg.serving.max_text_chars:
            raise HTTPException(413, f"text too long (max {d.cfg.serving.max_text_chars} chars)")
        mode = body.model or d.cfg.serving.default_mode
        if mode not in d.router.modes():
            raise HTTPException(422, f"unknown model '{mode}'. Available: {d.router.modes()}")
        rid = request.state.request_id

        # ---- cache lookup ----
        if body.use_cache and d.cache is not None:
            try:
                hit = await d.cache.get(mode, text)
            except Exception as e:
                log.warning("cache get failed: %s", e)
                hit = None
            if hit:
                p = hit.payload
                latency = (time.perf_counter() - t0) * 1000
                equiv = d.router.frontier_equivalent_cost(p["prompt_tokens"], p["completion_tokens"])
                await _record(d, p["model_used"], hit.kind, 0.0, equiv, latency, False)
                req_counter.labels(mode, p["model_used"], hit.kind).inc()
                latency_hist.labels(mode).observe(latency / 1000)
                log.info("rid=%s mode=%s cache=%s sim=%.3f latency_ms=%.1f", rid, mode, hit.kind, hit.similarity, latency)
                return PredictResponse(
                    request_id=rid, label=p["label"], raw_output=p["raw"], model_used=p["model_used"], mode=mode,
                    route=p["route"], escalated=p["escalated"], confidence=p.get("confidence"),
                    cache=CacheInfo(hit=True, kind=hit.kind, similarity=round(hit.similarity, 4)),
                    usage=Usage(prompt_tokens=0, completion_tokens=0, cost_usd=0.0, frontier_equivalent_cost_usd=equiv),
                    latency_ms=round(latency, 2),
                )

        # ---- model call ----
        pred = await d.router.predict(text, mode)
        equiv = d.router.frontier_equivalent_cost(pred.baseline_prompt_tokens, pred.baseline_completion_tokens)

        if body.use_cache and d.cache is not None and pred.label is not None:  # never cache invalid outputs
            try:
                await d.cache.put(mode, text, {
                    "label": pred.label, "raw": pred.raw, "model_used": pred.model_used, "route": pred.route,
                    "escalated": pred.escalated, "confidence": pred.confidence,
                    # single-call token counts: what a cache hit saves versus one frontier call
                    "prompt_tokens": pred.baseline_prompt_tokens, "completion_tokens": pred.baseline_completion_tokens,
                })
            except Exception as e:
                log.warning("cache put failed: %s", e)

        latency = (time.perf_counter() - t0) * 1000
        await _record(d, pred.model_used, None, pred.cost_usd, equiv, latency, pred.escalated)
        req_counter.labels(mode, pred.model_used, "miss").inc()
        latency_hist.labels(mode).observe(latency / 1000)
        cost_counter.labels(pred.model_used).inc(pred.cost_usd)
        if pred.escalated:
            esc_counter.inc()
        log.info("rid=%s mode=%s model=%s label=%s cost=%.6f latency_ms=%.1f escalated=%s",
                 rid, mode, pred.model_used, pred.label, pred.cost_usd, latency, pred.escalated)
        return PredictResponse(
            request_id=rid, label=pred.label, raw_output=pred.raw, model_used=pred.model_used, mode=mode,
            route=pred.route, escalated=pred.escalated, confidence=pred.confidence,
            cache=CacheInfo(hit=False),
            usage=Usage(prompt_tokens=pred.prompt_tokens, completion_tokens=pred.completion_tokens,
                        cost_usd=pred.cost_usd, frontier_equivalent_cost_usd=equiv),
            latency_ms=round(latency, 2),
        )

    return app


async def _record(d: Deps, model_used, cache, cost, equiv, latency, escalated) -> None:
    if d.stats is None:
        return
    try:
        await d.stats.record(model_used=model_used, cache=cache, cost_usd=cost, frontier_equiv_usd=equiv,
                             latency_ms=latency, escalated=escalated)
    except Exception as e:
        log.warning("stats record failed: %s", e)


app = create_app()
