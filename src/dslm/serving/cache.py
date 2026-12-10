"""Two-level Redis cache: exact (hash) -> semantic (vector KNN) with a lexical safety guard.

Why a guard? Embedding models place "Shares up 5% after earnings" and "Shares down 5% after earnings"
almost on top of each other, but their sentiment is opposite. A hit is only accepted when the cosine
similarity passes the threshold AND the numbers + direction/negation words match.

Backends: RediSearch HNSW (Redis Stack) when available, otherwise a brute-force scan (fine for <~5k entries).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

log = logging.getLogger("dslm.cache")

DEFAULT_GUARD_WORDS = frozenset(
    """up down rise rises rose rising fall falls fell falling gain gains gained drop drops dropped surge surges
    surged plunge plunges plunged beat beats beaten miss misses missed raise raises raised cut cuts lower lowers
    higher above below upgrade upgrades upgraded downgrade downgrades downgraded buy sell bullish bearish not no
    never fail fails failed loss losses profit profits record slump slumps jump jumps tumble tumbles soar soars
    decline declines declined increase increases increased decrease decreases decreased positive negative
    growth shrink shrinks warns warning""".split()
)
_NUM = re.compile(r"[-+]?\$?\d[\d,]*\.?\d*%?")
_WORD = re.compile(r"[a-z']+")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def signature(text: str, guard_words: frozenset[str] = DEFAULT_GUARD_WORDS) -> str:
    low = normalize(text)
    nums = sorted(_NUM.findall(low))
    words = sorted({w for w in _WORD.findall(low) if w in guard_words})
    return hashlib.sha1(json.dumps([nums, words]).encode()).hexdigest()[:16]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _l2(a: np.ndarray) -> np.ndarray:
    return a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)


class FastEmbedder:
    """ONNX embeddings on CPU (no torch). Model is downloaded once and cached."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self._m = TextEmbedding(model_name=model_name)
        self.dim = len(next(iter(self._m.embed(["warmup"]))))

    def embed(self, texts: list[str]) -> np.ndarray:
        return _l2(np.asarray(list(self._m.embed(texts)), dtype=np.float32))


class HashingEmbedder:
    """Dependency-free bag-of-words hashing embedder. Used in tests and as an offline fallback."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in _WORD.findall(normalize(t)):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        return _l2(out)


def build_embedder(kind: str, model_name: str) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    try:
        return FastEmbedder(model_name)
    except Exception as e:  # pragma: no cover
        log.warning("fastembed unavailable (%s) - falling back to hashing embedder", e)
        return HashingEmbedder()


@dataclass
class CacheHit:
    payload: dict
    kind: Literal["exact", "semantic"]
    similarity: float


def _s(x) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


def _slug(ns: str) -> str:
    return re.sub(r"\W", "_", ns)


class SemanticCache:
    """Hash fields: ns, text, data, sig, embedding ("payload"/"score" are avoided: reserved in RediSearch).

    ``redis`` must be a ``redis.asyncio.Redis`` created with ``decode_responses=False``."""

    def __init__(
        self, redis, embedder: Embedder, *, prefix: str = "dslm", threshold: float = 0.95,
        ttl: int = 7 * 24 * 3600, max_scan: int = 5000, guard_words: list[str] | None = None,
    ):
        self.r = redis
        self.embedder = embedder
        self.prefix = prefix
        self.threshold = threshold
        self.ttl = ttl
        self.max_scan = max_scan
        self.guard = frozenset(w.lower() for w in guard_words) if guard_words else DEFAULT_GUARD_WORDS
        self.index = f"{prefix}:idx"
        self.vector_search = False

    # ---------- lifecycle ----------
    async def setup(self) -> None:
        """Create the RediSearch HNSW index if the module is available; else use brute force."""
        try:
            from redis.commands.search.field import TagField, VectorField
            from redis.exceptions import ResponseError

            try:
                from redis.commands.search.index_definition import IndexDefinition, IndexType
            except ImportError:  # redis-py 4.x module name
                from redis.commands.search.indexDefinition import IndexDefinition, IndexType

            try:
                await self.r.ft(self.index).info()
            except ResponseError as e:
                msg = str(e).lower()
                if "unknown command" in msg:
                    raise
                schema = (
                    TagField("ns"),
                    VectorField(
                        "embedding", "HNSW",
                        {"TYPE": "FLOAT32", "DIM": self.embedder.dim, "DISTANCE_METRIC": "COSINE"},
                    ),
                )
                await self.r.ft(self.index).create_index(
                    schema, definition=IndexDefinition(prefix=[f"{self.prefix}:v:"], index_type=IndexType.HASH)
                )
            self.vector_search = True
            log.info("semantic cache: RediSearch HNSW index ready")
        except Exception as e:
            self.vector_search = False
            log.warning("semantic cache: RediSearch unavailable (%s) - using brute-force scan", e)

    # ---------- keys ----------
    def _xkey(self, ns: str, text: str) -> str:
        return f"{self.prefix}:x:{_slug(ns)}:{hashlib.sha256(normalize(text).encode()).hexdigest()[:32]}"

    def _vkey(self, ns: str, text: str) -> str:
        return f"{self.prefix}:v:{_slug(ns)}:{hashlib.sha256(normalize(text).encode()).hexdigest()[:32]}"

    async def _embed(self, text: str) -> np.ndarray:
        return (await asyncio.to_thread(self.embedder.embed, [text]))[0].astype(np.float32)

    # ---------- API ----------
    async def get(self, ns: str, text: str) -> CacheHit | None:
        raw = await self.r.get(self._xkey(ns, text))
        if raw is not None:
            return CacheHit(json.loads(raw), "exact", 1.0)
        sig = signature(text, self.guard)
        vec = await self._embed(text)
        candidates = await (self._search_redis(ns, vec) if self.vector_search else self._search_scan(ns, vec))
        for sim, payload, csig in candidates:  # best first
            if sim < self.threshold:
                break
            if csig == sig:
                return CacheHit(payload, "semantic", float(sim))
        return None

    async def put(self, ns: str, text: str, payload: dict) -> None:
        vec = await self._embed(text)
        vkey = self._vkey(ns, text)
        pipe = self.r.pipeline()
        pipe.set(self._xkey(ns, text), json.dumps(payload), ex=self.ttl)
        pipe.hset(vkey, mapping={
            "ns": _slug(ns), "text": text, "data": json.dumps(payload),
            "sig": signature(text, self.guard), "embedding": vec.tobytes(),
        })
        pipe.expire(vkey, self.ttl)
        await pipe.execute()

    async def clear(self) -> int:
        n = 0
        async for key in self.r.scan_iter(match=f"{self.prefix}:[xv]:*", count=500):
            n += await self.r.delete(key)
        return n

    # ---------- search backends ----------
    async def _search_redis(self, ns: str, vec: np.ndarray, k: int = 3):
        from redis.commands.search.query import Query

        q = (
            Query(f"(@ns:{{{_slug(ns)}}})=>[KNN {k} @embedding $vec AS dist]")
            .sort_by("dist")
            .return_fields("data", "sig", "dist")
            .dialect(2)
        )
        res = await self.r.ft(self.index).search(q, query_params={"vec": vec.tobytes()})
        return [(1.0 - float(d.dist), json.loads(_s(d.data)), _s(d.sig)) for d in res.docs]

    async def _search_scan(self, ns: str, vec: np.ndarray, k: int = 3):
        scored = []
        scanned = 0
        async for key in self.r.scan_iter(match=f"{self.prefix}:v:{_slug(ns)}:*", count=500):
            scanned += 1
            if scanned > self.max_scan:
                break
            emb, data, sig = await self.r.hmget(key, "embedding", "data", "sig")
            if emb is None:
                continue
            other = np.frombuffer(emb, dtype=np.float32)
            if other.shape != vec.shape:
                continue
            scored.append((float(np.dot(vec, other)), json.loads(_s(data)), _s(sig)))
        scored.sort(key=lambda t: t[0], reverse=True)
        return scored[:k]
