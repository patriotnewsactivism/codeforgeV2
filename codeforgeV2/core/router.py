"""
CodeForgeV2 — Multi-Model LLM Router
Routes tasks to the optimal model based on complexity and cost.
Tracks spend per task. Falls back automatically on rate limits.

Cost table (per 1M tokens, input/output):
  claude-opus-4-8:          $15 / $75
  claude-sonnet-4-6:        $3  / $15
  claude-haiku-4-5:         $0.25 / $1.25
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Optional

import anthropic
from anthropic import AsyncAnthropic

logger = logging.getLogger(__name__)


class ModelTier(str, Enum):
    STRONG = "strong"
    BALANCED = "balanced"
    FAST = "fast"


# Model IDs and cost per 1M tokens (input, output)
_MODEL_CATALOG: dict[str, tuple[str, float, float]] = {
    "strong":   ("claude-opus-4-8",          15.00, 75.00),
    "balanced": ("claude-sonnet-4-6",          3.00, 15.00),
    "fast":     ("claude-haiku-4-5-20251001",  0.25,  1.25),
}


@dataclass
class RouteDecision:
    model_id: str
    tier: ModelTier
    estimated_cost_usd: float
    reasoning: str


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class CostAccumulator:
    task_id: str
    usage_by_model: dict[str, TokenUsage] = field(default_factory=dict)
    total_cost_usd: float = 0.0
    started_at: float = field(default_factory=time.time)

    def record(self, model_id: str, usage: TokenUsage):
        if model_id not in self.usage_by_model:
            self.usage_by_model[model_id] = TokenUsage()
        acc = self.usage_by_model[model_id]
        acc.input_tokens += usage.input_tokens
        acc.output_tokens += usage.output_tokens
        acc.cache_read_tokens += usage.cache_read_tokens
        acc.cache_write_tokens += usage.cache_write_tokens

        # Find cost rates
        for tier_key, (mid, inp_rate, out_rate) in _MODEL_CATALOG.items():
            if mid == model_id:
                cost = (usage.input_tokens * inp_rate + usage.output_tokens * out_rate) / 1_000_000
                self.total_cost_usd += cost
                break

    def report(self) -> dict:
        return {
            "task_id": self.task_id,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "elapsed_seconds": round(time.time() - self.started_at, 1),
            "models_used": {
                model: {
                    "input_tokens": u.input_tokens,
                    "output_tokens": u.output_tokens,
                    "cache_read_tokens": u.cache_read_tokens,
                }
                for model, u in self.usage_by_model.items()
            },
        }


class LLMRouter:
    """
    Routes LLM calls to the optimal model. Tracks cost per task.
    All agents route through here — single source of truth for model calls.
    """

    def __init__(self, api_key: str, model_overrides: dict[str, str] | None = None):
        self._client = AsyncAnthropic(api_key=api_key)
        self._model_overrides = model_overrides or {}
        self._cost_accumulators: dict[str, CostAccumulator] = {}

    def get_model_id(self, tier: ModelTier) -> str:
        key = tier.value
        if key in self._model_overrides:
            return self._model_overrides[key]
        return _MODEL_CATALOG[key][0]

    def decide_route(
        self,
        tier: ModelTier,
        estimated_input_tokens: int = 4000,
        estimated_output_tokens: int = 1000,
    ) -> RouteDecision:
        model_id = self.get_model_id(tier)
        _, inp_rate, out_rate = _MODEL_CATALOG[tier.value]
        cost = (estimated_input_tokens * inp_rate + estimated_output_tokens * out_rate) / 1_000_000
        return RouteDecision(
            model_id=model_id,
            tier=tier,
            estimated_cost_usd=cost,
            reasoning=f"Tier={tier.value}, est_cost=${cost:.4f}",
        )

    def get_cost(self, task_id: str) -> CostAccumulator:
        if task_id not in self._cost_accumulators:
            self._cost_accumulators[task_id] = CostAccumulator(task_id=task_id)
        return self._cost_accumulators[task_id]

    async def complete(
        self,
        task_id: str,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        system: str = "",
        tools: list[dict] | None = None,
        max_tokens: int = 8192,
        temperature: float = 0.0,
    ) -> anthropic.types.Message:
        """
        Non-streaming completion. Returns full Message with tool_use support.
        Retries on rate limits with exponential backoff.
        """
        model_id = self.get_model_id(tier)
        accumulator = self.get_cost(task_id)

        kwargs: dict[str, Any] = {
            "model": model_id,
            "max_tokens": max_tokens,
            "messages": messages,
            "temperature": temperature,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        for attempt in range(4):
            try:
                response = await self._client.messages.create(**kwargs)
                usage = TokenUsage(
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    cache_read_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
                    cache_write_tokens=getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
                )
                accumulator.record(model_id, usage)
                logger.debug(
                    f"[Router] {task_id} {model_id} "
                    f"in={usage.input_tokens} out={usage.output_tokens} "
                    f"cost=${accumulator.total_cost_usd:.4f}"
                )
                return response

            except anthropic.RateLimitError:
                wait = 2 ** attempt
                logger.warning(f"[Router] Rate limit hit, retrying in {wait}s (attempt {attempt+1})")
                await asyncio.sleep(wait)

            except anthropic.APIError as e:
                if attempt < 3:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise

        raise RuntimeError(f"[Router] All retries exhausted for {task_id}")

    async def stream(
        self,
        task_id: str,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        system: str = "",
        tools: list[dict] | None = None,
        max_tokens: int = 8192,
    ) -> AsyncIterator[str]:
        """
        Streaming completion. Yields text deltas as they arrive.
        Also accumulates usage at end of stream.
        """
        model_id = self.get_model_id(tier)
        accumulator = self.get_cost(task_id)

        kwargs: dict[str, Any] = {
            "model": model_id,
            "max_tokens": max_tokens,
            "messages": messages,
            "stream": True,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        async with self._client.messages.stream(**kwargs) as stream_ctx:
            async for text in stream_ctx.text_stream:
                yield text

            final = await stream_ctx.get_final_message()
            usage = TokenUsage(
                input_tokens=final.usage.input_tokens,
                output_tokens=final.usage.output_tokens,
                cache_read_tokens=getattr(final.usage, "cache_read_input_tokens", 0) or 0,
                cache_write_tokens=getattr(final.usage, "cache_creation_input_tokens", 0) or 0,
            )
            accumulator.record(model_id, usage)
