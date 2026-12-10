import pytest

from dslm.serving.router import Router, needs_escalation
from tests.conftest import FakeClient


def make_router(cfg, slm, fr, min_conf=0.8):
    cfg = cfg.model_copy(deep=True)
    cfg.serving.cascade.min_confidence = min_conf
    clients = {"finetuned": slm, "frontier": fr}
    return Router(cfg, clients), clients


def test_needs_escalation():
    assert needs_escalation(None, 0.99, 0.8)
    assert needs_escalation("Bullish", 0.5, 0.8)
    assert not needs_escalation("Bullish", 0.95, 0.8)
    assert not needs_escalation("Bullish", None, 0.8)  # no logprobs -> trust a valid label


async def test_cascade_keeps_confident_slm_answer(cfg):
    slm = FakeClient("finetuned", cfg.models, text="Bullish", confidence=0.97, cost=0.0)
    fr = FakeClient("frontier", cfg.models, text="Bearish", cost=0.01)
    router, _ = make_router(cfg, slm, fr)
    p = await router.predict("x", "cascade")
    assert p.label == "Bullish" and p.route == ["finetuned"] and not p.escalated and fr.calls == 0


async def test_cascade_escalates_low_confidence_and_sums_cost(cfg):
    slm = FakeClient("finetuned", cfg.models, text="Bullish", confidence=0.4, cost=0.001, pt=20, ct=2)
    fr = FakeClient("frontier", cfg.models, text="Bearish", cost=0.01, pt=25, ct=3)
    router, _ = make_router(cfg, slm, fr)
    p = await router.predict("x", "cascade")
    assert p.label == "Bearish" and p.route == ["finetuned", "frontier"] and p.escalated
    assert p.cost_usd == pytest.approx(0.011) and p.prompt_tokens == 45 and p.completion_tokens == 5
    # savings baseline = ONE frontier call, not the sum of both calls
    assert (p.baseline_prompt_tokens, p.baseline_completion_tokens) == (25, 3)
    assert router.frontier_equivalent_cost(p.baseline_prompt_tokens, p.baseline_completion_tokens) == pytest.approx(
        25 / 1e6 * cfg.models["frontier"].price_in_per_mtok + 3 / 1e6 * cfg.models["frontier"].price_out_per_mtok
    )


async def test_cascade_escalates_invalid_output(cfg):
    slm = FakeClient("finetuned", cfg.models, text="I think maybe positive?", confidence=None)
    fr = FakeClient("frontier", cfg.models, text="Neutral")
    router, _ = make_router(cfg, slm, fr)
    assert (await router.predict("x", "cascade")).label == "Neutral"


async def test_cascade_falls_back_to_slm_when_frontier_down(cfg):
    slm = FakeClient("finetuned", cfg.models, text="Bullish", confidence=0.3)
    fr = FakeClient("frontier", cfg.models, fail=True)
    router, _ = make_router(cfg, slm, fr)
    p = await router.predict("x", "cascade")
    assert p.label == "Bullish" and p.route == ["finetuned"]


async def test_cascade_raises_when_both_fail_to_answer(cfg):
    from dslm.llm import LLMError

    slm = FakeClient("finetuned", cfg.models, text="???")
    fr = FakeClient("frontier", cfg.models, fail=True)
    router, _ = make_router(cfg, slm, fr)
    with pytest.raises(LLMError):
        await router.predict("x", "cascade")


async def test_direct_modes_and_unknown(cfg):
    slm = FakeClient("finetuned", cfg.models, text="Neutral")
    fr = FakeClient("frontier", cfg.models, text="Bullish")
    router, _ = make_router(cfg, slm, fr)
    assert router.modes() == ["finetuned", "frontier", "cascade"]
    assert (await router.predict("x", "frontier")).label == "Bullish"
    with pytest.raises(ValueError):
        await router.predict("x", "base")


def test_frontier_equivalent_cost(cfg):
    router, _ = make_router(cfg, None, None)
    spec = cfg.models["frontier"]
    expected = 1000 / 1e6 * spec.price_in_per_mtok + 100 / 1e6 * spec.price_out_per_mtok
    assert router.frontier_equivalent_cost(1000, 100) == pytest.approx(expected)
