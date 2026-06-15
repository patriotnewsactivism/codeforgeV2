"""
CodeForgeV2 — Event Streaming
Structured events emitted by agents. Consumed by API (WebSocket/SSE) and CLI.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, AsyncIterator


class EventType(str, Enum):
    AGENT_SPAWNED = "agent_spawned"
    AGENT_THINKING = "agent_thinking"
    AGENT_TOOL_CALL = "agent_tool_call"
    AGENT_TOOL_RESULT = "agent_tool_result"
    AGENT_DONE = "agent_done"
    AGENT_FAILED = "agent_failed"
    TASK_STARTED = "task_started"
    TASK_COMPLETE = "task_complete"
    TASK_FAILED = "task_failed"
    DEBATE_OPENED = "debate_opened"
    DEBATE_ARGUMENT = "debate_argument"
    DEBATE_VERDICT = "debate_verdict"
    COST_UPDATE = "cost_update"
    PR_CREATED = "pr_created"
    DEPLOYMENT_CERTIFIED = "deployment_certified"
    SENTRY_ALERT = "sentry_alert"
    TEXT_DELTA = "text_delta"


@dataclass
class AgentEvent:
    event_type: EventType
    task_id: str
    agent_id: str = ""
    agent_role: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def to_json(self) -> str:
        return json.dumps({
            "id": self.event_id,
            "type": self.event_type.value,
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "role": self.agent_role,
            "payload": self.payload,
            "ts": self.timestamp,
        })

    def to_sse(self) -> str:
        return f"data: {self.to_json()}\n\n"


class EventBus:
    """
    In-process pub/sub for agent events.
    Multiple subscribers (WebSocket connections, CLI watchers) can listen to one task.
    """

    def __init__(self):
        self._queues: dict[str, list[asyncio.Queue]] = {}

    def subscribe(self, task_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._queues.setdefault(task_id, []).append(q)
        return q

    def unsubscribe(self, task_id: str, queue: asyncio.Queue):
        queues = self._queues.get(task_id, [])
        if queue in queues:
            queues.remove(queue)

    async def publish(self, event: AgentEvent):
        queues = self._queues.get(event.task_id, [])
        for q in list(queues):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass  # slow subscriber — drop event rather than block agent

    async def stream(self, task_id: str) -> AsyncIterator[AgentEvent]:
        """Stream events for a task until TASK_COMPLETE or TASK_FAILED."""
        q = self.subscribe(task_id)
        try:
            while True:
                event = await asyncio.wait_for(q.get(), timeout=120.0)
                yield event
                if event.event_type in (EventType.TASK_COMPLETE, EventType.TASK_FAILED):
                    break
        except TimeoutError:
            pass
        finally:
            self.unsubscribe(task_id, q)


# Global singleton — shared across API routes and executor
_bus: EventBus | None = None


def get_event_bus() -> EventBus:
    global _bus
    if _bus is None:
        _bus = EventBus()
    return _bus
