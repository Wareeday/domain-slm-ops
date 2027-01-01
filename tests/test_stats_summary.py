import asyncio
from unittest.mock import AsyncMock

import pytest

from dslm.serving.stats import StatsStore


@pytest.mark.parametrize("cost,equiv,usd,pct", [(12, 10, 0, 0), (8, 10, 2, 20), (1, 0, 0, 0)])
def test_savings_share_the_same_floor(cost, equiv, usd, pct):
    redis = AsyncMock()
    redis.hgetall.return_value = {"cost_usd": cost, "frontier_equiv_usd": equiv}
    summary = asyncio.run(StatsStore(redis).summary())
    assert (summary["savings_usd"], summary["savings_pct"]) == (usd, pct)
