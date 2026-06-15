"""
CodeForgeV2 — Test fixtures and shared mocks.
"""
from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture(scope="session")
def event_loop():
    """Use a single event loop for the entire session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def mock_anthropic_response():
    """A mock Anthropic Message response with a text block."""
    block = MagicMock()
    block.type = "text"
    block.text = "Test response from mock LLM."

    response = MagicMock()
    response.content = [block]
    response.stop_reason = "end_turn"
    response.usage = MagicMock(input_tokens=100, output_tokens=50)
    return response


@pytest.fixture
def mock_router(mock_anthropic_response):
    """An LLMRouter whose .complete() returns mock responses."""
    from codeforgeV2.core.router import LLMRouter, ModelTier

    router = MagicMock(spec=LLMRouter)
    router.complete = AsyncMock(return_value=mock_anthropic_response)

    from codeforgeV2.core.router import CostAccumulator
    accumulator = CostAccumulator(task_id="test-task")
    router.get_cost = MagicMock(return_value=accumulator)
    router.get_model_id = MagicMock(return_value="claude-sonnet-4-6")
    return router


@pytest.fixture
def event_bus():
    from codeforgeV2.core.streaming import EventBus
    return EventBus()


@pytest.fixture
def tool_registry(tmp_path):
    """A default tool registry pointed at a temp workspace."""
    from codeforgeV2.tools.registry import build_default_registry
    return build_default_registry(workspace=str(tmp_path))


@pytest.fixture
def executor(mock_router, event_bus, tool_registry):
    from codeforgeV2.core.executor import AgentExecutor
    return AgentExecutor(
        router=mock_router,
        event_bus=event_bus,
        tool_registry=tool_registry,
    )


@pytest.fixture
def mock_redis():
    """A mock Redis client that does nothing."""
    r = MagicMock()
    r.xadd = MagicMock(return_value=b"1-0")
    r.expire = MagicMock()
    r.xread = MagicMock(return_value=[])
    r.xrange = MagicMock(return_value=[])
    r.setex = MagicMock()
    return r


@pytest.fixture
def tmp_workspace(tmp_path):
    """A temporary directory with some sample files for testing."""
    (tmp_path / "main.py").write_text("def hello():\n    return 'world'\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_main.py").write_text(
        "from main import hello\ndef test_hello():\n    assert hello() == 'world'\n"
    )
    return tmp_path
