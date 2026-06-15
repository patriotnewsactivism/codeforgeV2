"""Tests for the multi-model LLM router."""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from codeforgeV2.core.router import LLMRouter, ModelTier, CostAccumulator, TokenUsage


def test_model_tier_mapping():
    router = LLMRouter(api_key="test-key")
    assert "opus" in router.get_model_id(ModelTier.STRONG)
    assert "sonnet" in router.get_model_id(ModelTier.BALANCED)
    assert "haiku" in router.get_model_id(ModelTier.FAST)


def test_model_overrides():
    router = LLMRouter(api_key="test-key", model_overrides={"strong": "claude-custom"})
    assert router.get_model_id(ModelTier.STRONG) == "claude-custom"
    # Non-overridden tiers still use defaults
    assert "sonnet" in router.get_model_id(ModelTier.BALANCED)


def test_decide_route():
    router = LLMRouter(api_key="test-key")
    decision = router.decide_route(ModelTier.FAST, estimated_input_tokens=1000, estimated_output_tokens=500)
    assert decision.tier == ModelTier.FAST
    assert decision.estimated_cost_usd >= 0
    assert "haiku" in decision.model_id


def test_cost_accumulator_record():
    acc = CostAccumulator(task_id="test-123")
    usage = TokenUsage(input_tokens=1000, output_tokens=500)
    acc.record("claude-sonnet-4-6", usage)

    assert acc.usage_by_model["claude-sonnet-4-6"].input_tokens == 1000
    assert acc.usage_by_model["claude-sonnet-4-6"].output_tokens == 500
    assert acc.total_cost_usd > 0


def test_cost_accumulator_report():
    acc = CostAccumulator(task_id="report-test")
    acc.record("claude-sonnet-4-6", TokenUsage(input_tokens=500, output_tokens=200))
    report = acc.report()

    assert report["task_id"] == "report-test"
    assert "total_cost_usd" in report
    assert "models_used" in report
    assert "elapsed_seconds" in report


def test_cost_accumulates_across_calls():
    acc = CostAccumulator(task_id="multi")
    acc.record("claude-sonnet-4-6", TokenUsage(input_tokens=1000, output_tokens=500))
    cost_1 = acc.total_cost_usd
    acc.record("claude-sonnet-4-6", TokenUsage(input_tokens=1000, output_tokens=500))
    assert acc.total_cost_usd > cost_1


def test_get_cost_creates_accumulator():
    router = LLMRouter(api_key="test-key")
    acc = router.get_cost("new-task")
    assert acc.task_id == "new-task"
    # Calling again returns same accumulator
    acc2 = router.get_cost("new-task")
    assert acc is acc2


@pytest.mark.asyncio
async def test_complete_calls_anthropic():
    router = LLMRouter(api_key="test-key")

    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="Hello")]
    mock_response.stop_reason = "end_turn"
    mock_response.usage = MagicMock(input_tokens=10, output_tokens=5)
    # Ensure cache attributes exist
    mock_response.usage.cache_read_input_tokens = 0
    mock_response.usage.cache_creation_input_tokens = 0

    with patch.object(router._client.messages, "create", new=AsyncMock(return_value=mock_response)):
        response = await router.complete(
            task_id="test",
            tier=ModelTier.FAST,
            messages=[{"role": "user", "content": "hi"}],
        )
    assert response is mock_response
    cost = router.get_cost("test")
    assert cost.total_cost_usd > 0
