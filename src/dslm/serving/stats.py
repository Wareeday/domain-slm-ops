"""Aggregate cost / cache statistics in Redis (survives gateway restarts, shared across workers)."""

from __future__ import annotations

KEY = "dslm:stats"


class StatsStore:
    def __init__(self, redis, prefix: str = "dslm"):
        self.r = redis
        self.key = f"{prefix}:stats"

    async def record(
        self, *, model_used: str, cache: str | None, cost_usd: float, frontier_equiv_usd: float,
        latency_ms: float, escalated: bool,
    ) -> None:
        pipe = self.r.pipeline()
        pipe.hincrbyfloat(self.key, "requests", 1)
        pipe.hincrbyfloat(self.key, "cost_usd", cost_usd)
        pipe.hincrbyfloat(self.key, "frontier_equiv_usd", frontier_equiv_usd)
        pipe.hincrbyfloat(self.key, "latency_ms_sum", latency_ms)
        pipe.hincrbyfloat(self.key, f"model:{model_used}", 1)
        if cache:
            pipe.hincrbyfloat(self.key, "cache_hits", 1)
            pipe.hincrbyfloat(self.key, f"cache_hits_{cache}", 1)
        if escalated:
            pipe.hincrbyfloat(self.key, "escalations", 1)
        await pipe.execute()

    async def summary(self) -> dict:
        raw = await self.r.hgetall(self.key)
        d = {(k.decode() if isinstance(k, bytes) else k): float(v) for k, v in raw.items()}
        n = d.get("requests", 0.0)
        cost, equiv = d.get("cost_usd", 0.0), d.get("frontier_equiv_usd", 0.0)
        savings = max(0.0, equiv - cost)
        return {
            "requests": int(n),
            "cache_hits": int(d.get("cache_hits", 0)),
            "cache_hit_rate": (d.get("cache_hits", 0) / n) if n else 0.0,
            "semantic_hits": int(d.get("cache_hits_semantic", 0)),
            "exact_hits": int(d.get("cache_hits_exact", 0)),
            "escalations": int(d.get("escalations", 0)),
            "escalation_rate": (d.get("escalations", 0) / n) if n else 0.0,
            "avg_latency_ms": (d.get("latency_ms_sum", 0) / n) if n else 0.0,
            "cost_usd": cost,
            "frontier_equivalent_cost_usd": equiv,
            "savings_usd": savings,
            "savings_pct": (100 * savings / equiv) if equiv > 0 else 0.0,
            "by_model": {k[6:]: int(v) for k, v in d.items() if k.startswith("model:")},
        }

    async def reset(self) -> None:
        await self.r.delete(self.key)
