"""Tests for the agent executor loop."""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock

from codeforgeV2.core.executor import AgentExecutor
from codeforgeV2.core.router import ModelTier
from codeforgeV2.core.streaming import EventType


@pytest.mark.asyncio
async def test_executor_runs_to_completion(executor, event_bus):
    """Executor should run and emit AGENT_DONE when LLM returns end_turn."""
    received_events = []
    q = event_bus.subscribe("task-001")

    result = await executor.run(
        task_id="task-001",
        agent_id="agent-001",
        agent_role="implementer",
        system_prompt="You are a helpful coder.",
        model_tier=ModelTier.FAST,
        initial_message="Write hello world in Python.",
        max_iterations=3,
    )

    assert result["status"] == "done"

    # Drain the queue
    events = []
    while not q.empty():
        events.append(q.get_nowait())

    event_types = [e.event_type for e in events]
    assert EventType.AGENT_SPAWNED in event_types
    assert EventType.AGENT_THINKING in event_types
    assert EventType.AGENT_DONE in event_types


@pytest.mark.asyncio
async def test_executor_emits_tool_call_events(event_bus, mock_router, tool_registry, tmp_path):
    """When LLM requests a tool call, executor should emit AGENT_TOOL_CALL and AGENT_TOOL_RESULT."""
    # Mock LLM to first respond with tool_use, then end_turn
    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.name = "codebase_list"
    tool_block.input = {}
    tool_block.id = "tool-1"

    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = "Done listing files."

    response_with_tool = MagicMock()
    response_with_tool.content = [tool_block]
    response_with_tool.stop_reason = "tool_use"
    response_with_tool.usage = MagicMock(input_tokens=50, output_tokens=20)
    response_with_tool.usage.cache_read_input_tokens = 0
    response_with_tool.usage.cache_creation_input_tokens = 0

    response_final = MagicMock()
    response_final.content = [text_block]
    response_final.stop_reason = "end_turn"
    response_final.usage = MagicMock(input_tokens=60, output_tokens=25)
    response_final.usage.cache_read_input_tokens = 0
    response_final.usage.cache_creation_input_tokens = 0

    mock_router.complete = AsyncMock(side_effect=[response_with_tool, response_final])

    executor = AgentExecutor(
        router=mock_router,
        event_bus=event_bus,
        tool_registry=build_registry_for_tmp(tmp_path),
    )

    q = event_bus.subscribe("task-002")

    result = await executor.run(
        task_id="task-002",
        agent_id="agent-002",
        agent_role="explorer",
        system_prompt="Explore the codebase.",
        model_tier=ModelTier.FAST,
        initial_message="List all files.",
        allowed_tools=["codebase_list"],
        max_iterations=5,
    )

    assert result["status"] == "done"

    events = []
    while not q.empty():
        events.append(q.get_nowait())

    event_types = [e.event_type for e in events]
    assert EventType.AGENT_TOOL_CALL in event_types
    assert EventType.AGENT_TOOL_RESULT in event_types


@pytest.mark.asyncio
async def test_executor_enforces_tool_allowlist(event_bus, mock_router, tool_registry):
    """Tool calls outside the allowlist should return an error, not execute."""
    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.name = "shell_run"  # not in allowlist
    tool_block.input = {"command": "ls"}
    tool_block.id = "tool-blocked"

    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = "OK"

    response_with_tool = MagicMock()
    response_with_tool.content = [tool_block]
    response_with_tool.stop_reason = "tool_use"
    response_with_tool.usage = MagicMock(input_tokens=30, output_tokens=10)
    response_with_tool.usage.cache_read_input_tokens = 0
    response_with_tool.usage.cache_creation_input_tokens = 0

    response_final = MagicMock()
    response_final.content = [text_block]
    response_final.stop_reason = "end_turn"
    response_final.usage = MagicMock(input_tokens=40, output_tokens=15)
    response_final.usage.cache_read_input_tokens = 0
    response_final.usage.cache_creation_input_tokens = 0

    mock_router.complete = AsyncMock(side_effect=[response_with_tool, response_final])

    executor = AgentExecutor(
        router=mock_router,
        event_bus=event_bus,
        tool_registry=tool_registry,
    )

    q = event_bus.subscribe("task-003")
    result = await executor.run(
        task_id="task-003",
        agent_id="agent-003",
        agent_role="tester",
        system_prompt="Run tests.",
        model_tier=ModelTier.FAST,
        initial_message="Run tests now.",
        allowed_tools=["run_tests"],  # shell_run NOT in list
        max_iterations=5,
    )

    events = []
    while not q.empty():
        events.append(q.get_nowait())

    tool_results = [e for e in events if e.event_type == EventType.AGENT_TOOL_RESULT]
    assert any("not in this agent" in str(e.payload.get("output", "")) for e in tool_results)


@pytest.mark.asyncio
async def test_executor_budget_exceeded(event_bus, mock_router, tool_registry):
    """Executor should stop and report budget_exceeded when max_iterations is hit."""
    # LLM always returns a tool_use (never end_turn) to force budget to be hit
    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.name = "codebase_list"
    tool_block.input = {}
    tool_block.id = "tool-loop"

    response = MagicMock()
    response.content = [tool_block]
    response.stop_reason = "tool_use"
    response.usage = MagicMock(input_tokens=20, output_tokens=10)
    response.usage.cache_read_input_tokens = 0
    response.usage.cache_creation_input_tokens = 0

    mock_router.complete = AsyncMock(return_value=response)

    from codeforgeV2.tools.registry import build_default_registry
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        reg = build_default_registry(workspace=tmp)
        executor = AgentExecutor(
            router=mock_router, event_bus=event_bus, tool_registry=reg
        )

        result = await executor.run(
            task_id="task-budget",
            agent_id="agent-budget",
            agent_role="implementer",
            system_prompt="Implement.",
            model_tier=ModelTier.FAST,
            initial_message="Do something.",
            allowed_tools=["codebase_list"],
            max_iterations=2,
        )

    assert result["status"] == "budget_exceeded"


def build_registry_for_tmp(tmp_path):
    from codeforgeV2.tools.registry import build_default_registry
    return build_default_registry(workspace=str(tmp_path))
