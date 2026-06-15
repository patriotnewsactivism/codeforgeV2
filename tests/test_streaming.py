"""Tests for the event bus and streaming infrastructure."""
from __future__ import annotations

import asyncio
import pytest

from codeforgeV2.core.streaming import AgentEvent, EventBus, EventType


@pytest.fixture
def bus():
    return EventBus()


def make_event(task_id: str, etype: EventType = EventType.TEXT_DELTA, **kwargs) -> AgentEvent:
    return AgentEvent(
        event_type=etype,
        task_id=task_id,
        agent_id=kwargs.get("agent_id", "agent-1"),
        agent_role=kwargs.get("agent_role", "implementer"),
        payload=kwargs.get("payload", {}),
    )


@pytest.mark.asyncio
async def test_subscribe_and_receive(bus):
    q = bus.subscribe("task-stream-1")
    event = make_event("task-stream-1", payload={"text": "hello"})
    await bus.publish(event)

    received = q.get_nowait()
    assert received.event_type == EventType.TEXT_DELTA
    assert received.payload["text"] == "hello"


@pytest.mark.asyncio
async def test_multiple_subscribers_all_receive(bus):
    q1 = bus.subscribe("task-multi")
    q2 = bus.subscribe("task-multi")
    event = make_event("task-multi", EventType.AGENT_SPAWNED)
    await bus.publish(event)
    assert not q1.empty()
    assert not q2.empty()


@pytest.mark.asyncio
async def test_event_only_goes_to_matching_task(bus):
    q_a = bus.subscribe("task-A")
    q_b = bus.subscribe("task-B")

    await bus.publish(make_event("task-A"))

    assert not q_a.empty()
    assert q_b.empty()


@pytest.mark.asyncio
async def test_unsubscribe_stops_delivery(bus):
    q = bus.subscribe("task-unsub")
    bus.unsubscribe("task-unsub", q)
    await bus.publish(make_event("task-unsub"))
    assert q.empty()


@pytest.mark.asyncio
async def test_stream_terminates_on_task_complete(bus):
    received = []

    async def consumer():
        async for event in bus.stream("task-done"):
            received.append(event)

    task = asyncio.create_task(consumer())
    await asyncio.sleep(0)

    await bus.publish(make_event("task-done", EventType.TEXT_DELTA))
    await bus.publish(make_event("task-done", EventType.TASK_COMPLETE))
    await asyncio.wait_for(task, timeout=2.0)

    types = [e.event_type for e in received]
    assert EventType.TEXT_DELTA in types
    assert EventType.TASK_COMPLETE in types


@pytest.mark.asyncio
async def test_stream_terminates_on_task_failed(bus):
    received = []

    async def consumer():
        async for event in bus.stream("task-fail"):
            received.append(event)

    task = asyncio.create_task(consumer())
    await asyncio.sleep(0)
    await bus.publish(make_event("task-fail", EventType.TASK_FAILED))
    await asyncio.wait_for(task, timeout=2.0)

    types = [e.event_type for e in received]
    assert EventType.TASK_FAILED in types


def test_event_to_json(bus):
    event = make_event("task-json", EventType.AGENT_TOOL_CALL, payload={"tool": "run_tests"})
    j = event.to_json()
    import json
    data = json.loads(j)
    assert data["type"] == "agent_tool_call"
    assert data["task_id"] == "task-json"
    assert data["payload"]["tool"] == "run_tests"


def test_event_to_sse(bus):
    event = make_event("task-sse", EventType.COST_UPDATE)
    sse = event.to_sse()
    assert sse.startswith("data: ")
    assert sse.endswith("\n\n")


@pytest.mark.asyncio
async def test_full_pipeline(bus):
    """Simulate a complete agent run through the event bus."""
    events_received = []

    async def listener():
        async for event in bus.stream("task-pipeline"):
            events_received.append(event.event_type)

    listener_task = asyncio.create_task(listener())
    await asyncio.sleep(0)

    pipeline = [
        EventType.TASK_STARTED,
        EventType.AGENT_SPAWNED,
        EventType.AGENT_THINKING,
        EventType.AGENT_TOOL_CALL,
        EventType.AGENT_TOOL_RESULT,
        EventType.TEXT_DELTA,
        EventType.AGENT_DONE,
        EventType.COST_UPDATE,
        EventType.TASK_COMPLETE,
    ]

    for etype in pipeline:
        await bus.publish(make_event("task-pipeline", etype))

    await asyncio.wait_for(listener_task, timeout=2.0)

    for etype in pipeline:
        assert etype in events_received, f"Missing event: {etype}"
