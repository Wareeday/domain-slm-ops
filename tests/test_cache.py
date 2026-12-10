import json

import fakeredis.aioredis
import pytest

from dslm.serving.cache import HashingEmbedder, SemanticCache, signature


@pytest.fixture
async def cache():
    r = fakeredis.aioredis.FakeRedis(decode_responses=False)
    c = SemanticCache(r, HashingEmbedder(), threshold=0.9, ttl=60)
    await c.setup()
    yield c
    await r.aclose()


PAYLOAD = {"label": "Bullish", "raw": "Bullish", "model_used": "finetuned", "route": ["finetuned"],
           "escalated": False, "confidence": 0.99, "prompt_tokens": 30, "completion_tokens": 2}


async def test_setup_falls_back_without_redisearch(cache):
    assert cache.vector_search is False


async def test_miss_then_exact_hit(cache):
    assert await cache.get("slm", "Tesla shares jump 8% after record deliveries") is None
    await cache.put("slm", "Tesla shares jump 8% after record deliveries", PAYLOAD)
    hit = await cache.get("slm", "  tesla shares JUMP 8% after   record deliveries ")  # normalisation
    assert hit and hit.kind == "exact" and hit.payload["label"] == "Bullish"


async def test_semantic_hit_on_near_duplicate(cache):
    await cache.put("slm", "Tesla shares jump 8% after record quarterly deliveries", PAYLOAD)
    hit = await cache.get("slm", "Tesla shares jump 8% after record quarterly deliveries today")
    assert hit and hit.kind == "semantic" and hit.similarity >= 0.9


async def test_guard_blocks_opposite_direction(cache):
    await cache.put("slm", "Tesla shares jump 8% after record quarterly deliveries", PAYLOAD)
    # lexically almost identical (high cosine) but 'plunge' flips the sentiment -> must NOT be served from cache
    assert await cache.get("slm", "Tesla shares plunge 8% after record quarterly deliveries") is None


async def test_guard_blocks_different_numbers(cache):
    await cache.put("slm", "Company X raises dividend by 5% after strong quarterly results", PAYLOAD)
    assert await cache.get("slm", "Company X raises dividend by 50% after strong quarterly results") is None


async def test_namespaces_are_isolated(cache):
    await cache.put("slm", "Fed holds rates steady as inflation cools", PAYLOAD)
    assert await cache.get("frontier", "Fed holds rates steady as inflation cools") is None
    assert await cache.get("frontier", "Fed holds rates steady as inflation cools again") is None


async def test_ttl_and_clear(cache):
    await cache.put("slm", "Oil prices steady ahead of OPEC meeting", PAYLOAD)
    keys = [k async for k in cache.r.scan_iter(match="dslm:*")]
    assert keys
    for k in keys:
        assert await cache.r.ttl(k) > 0
    assert await cache.clear() == len(keys)
    assert await cache.get("slm", "Oil prices steady ahead of OPEC meeting") is None


def test_signature_stable_and_sensitive():
    assert signature("Shares up 5%") == signature("shares  UP 5%")
    assert signature("Shares up 5%") != signature("Shares down 5%")
    assert signature("Shares up 5%") != signature("Shares up 6%")


# ---- RediSearch code path: verify the exact commands we send (no Redis Stack in CI) ----
sig_holder = {}


class _SearchStub(fakeredis.aioredis.FakeRedis):
    """Intercepts FT.* commands and answers in RESP2 (list) or RESP3 (map) shape depending on the protocol."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.ft_calls = []
        self.created = False

    async def execute_command(self, *args, **kwargs):
        name = str(args[0])
        if not name.startswith("FT."):
            return await super().execute_command(*args, **kwargs)
        self.ft_calls.append(args)
        if name == "FT.INFO":
            if not self.created:
                from redis.exceptions import ResponseError

                raise ResponseError("Unknown index name")
            return ["index_name", "dslm:idx"]
        if name == "FT.CREATE":
            self.created = True
            return b"OK"
        if name == "FT.SEARCH":
            fields = {b"dist": b"0.03", b"data": json.dumps(PAYLOAD).encode(), b"sig": sig_holder["sig"].encode()}
            if self.get_connection_kwargs().get("protocol") in (3, "3"):
                # the real client's RESP3 response callback turns the server map into a Result
                from redis.commands.search.result import Result

                raw = {b"total_results": 1, b"results": [{b"id": b"dslm:v:slm:abc", b"extra_attributes": fields}]}
                return Result.from_resp3(raw)
            flat = [x for kv in fields.items() for x in kv]
            return [1, b"dslm:v:slm:abc", flat]


@pytest.mark.parametrize("protocol", [2, 3])
async def test_redisearch_path_builds_valid_commands(protocol):
    r = _SearchStub(decode_responses=False, protocol=protocol)
    c = SemanticCache(r, HashingEmbedder(dim=64), threshold=0.9)
    await c.setup()
    assert c.vector_search is True
    create = next(a for a in r.ft_calls if a[0] == "FT.CREATE")
    flat = [x.decode() if isinstance(x, bytes) else str(x) for x in create]
    assert flat[1] == "dslm:idx" and "PREFIX" in flat and "dslm:v:" in flat
    assert "VECTOR" in flat and "HNSW" in flat and "COSINE" in flat and "64" in flat and "FLOAT32" in flat

    text = "Tesla shares jump 8% after record quarterly deliveries"
    sig_holder["sig"] = signature(text)
    hit = await c.get("slm", text + " today")  # exact miss -> KNN path
    search = next(a for a in r.ft_calls if a[0] == "FT.SEARCH")
    assert "KNN 3 @embedding $vec AS dist" in str(search[2]) and "@ns:{slm}" in str(search[2])
    assert hit and hit.kind == "semantic" and hit.similarity == pytest.approx(0.97)
    sig_holder["sig"] = signature("Tesla shares plunge 8% after record quarterly deliveries")
    assert await c.get("slm", text + " today") is None  # guard still applies on the vector path
