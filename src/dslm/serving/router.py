"""Cost-aware routing: fine-tuned SLM first, escalate to the frontier model only when needed."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from dslm.config import Config
from dslm.llm import LLMClient, LLMError, LLMResult
from dslm.prompts import build_messages, parse_label

log = logging.getLogger("dslm.router")


@dataclass
class Prediction:
    label: str | None
    raw: str
    model_used: str
    mode: str
    route: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    confidence: float | None = None
    latency_ms: float = 0.0
    escalated: bool = False
    # Tokens of ONE call (the answering model's). Used for the "what if everything went to the frontier model"
    # baseline: an escalated request must not be counted as two frontier calls.
    baseline_prompt_tokens: int = 0
    baseline_completion_tokens: int = 0


def needs_escalation(label: str | None, confidence: float | None, min_confidence: float) -> bool:
    """Escalate when the SLM broke the output format, or (if logprobs exist) is not confident."""
    if label is None:
        return True
    return confidence is not None and confidence < min_confidence


class Router:
    CASCADE = "cascade"

    def __init__(self, cfg: Config, clients: dict[str, LLMClient]):
        self.cfg = cfg
        self.clients = clients
        self.labels = cfg.domain.label_names

    def modes(self) -> list[str]:
        modes = list(self.clients)
        c = self.cfg.serving.cascade
        if c.primary in self.clients and c.fallback in self.clients:
            modes.append(self.CASCADE)
        return modes

    def frontier_equivalent_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """What this request would have cost if it had gone to the frontier model (list price)."""
        spec = self.cfg.models.get(self.cfg.serving.cascade.fallback)
        if not spec:
            return 0.0
        return prompt_tokens / 1e6 * spec.price_in_per_mtok + completion_tokens / 1e6 * spec.price_out_per_mtok

    async def predict(self, text: str, mode: str) -> Prediction:
        if mode not in self.modes():
            raise ValueError(f"unknown mode '{mode}'. Available: {self.modes()}")
        messages = build_messages(text, self.cfg.domain)
        t0 = time.perf_counter()
        if mode != self.CASCADE:
            r = await self.clients[mode].chat(messages)
            return self._finish(mode, [r], [mode], t0, escalated=False)

        c = self.cfg.serving.cascade
        primary = await self.clients[c.primary].chat(messages)
        label = parse_label(primary.text, self.labels)
        if not needs_escalation(label, primary.confidence, c.min_confidence):
            return self._finish(mode, [primary], [c.primary], t0, escalated=False)
        try:
            fallback = await self.clients[c.fallback].chat(messages)
        except LLMError as e:
            log.warning("fallback failed (%s); returning primary answer", e)
            if label is None:
                raise
            return self._finish(mode, [primary], [c.primary], t0, escalated=False)
        return self._finish(mode, [primary, fallback], [c.primary, c.fallback], t0, escalated=True)

    def _finish(self, mode: str, results: list[LLMResult], route: list[str], t0: float, escalated: bool) -> Prediction:
        final = results[-1]
        return Prediction(
            label=parse_label(final.text, self.labels),
            raw=final.text,
            model_used=route[-1],
            mode=mode,
            route=route,
            prompt_tokens=sum(r.prompt_tokens for r in results),
            completion_tokens=sum(r.completion_tokens for r in results),
            cost_usd=sum(r.cost_usd for r in results),
            confidence=results[0].confidence,
            latency_ms=(time.perf_counter() - t0) * 1000,
            escalated=escalated,
            baseline_prompt_tokens=final.prompt_tokens,
            baseline_completion_tokens=final.completion_tokens,
        )
