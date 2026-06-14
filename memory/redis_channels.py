"""
CodeForgeV2 — Redis Channel Manager
Short-term inter-agent messaging via Redis Streams. TTL: 24h.
"""
from __future__ import annotations

import json
import time
import logging
from typing import Any, Optional
from dataclasses import dataclass, field

import redis

logger = logging.getLogger(__name__)

CHANNEL_TTL_SECONDS = 86_400  # 24 hours


# ─── Redis Stream Schema ──────────────────────────────────────────────────────
#
# Stream key:   codeforge:channel:{task_id}:{agent_id}
# Message fields (all stored as JSON strings in the hash):
#   - msg_id       : str   — unique message ID (UUID)
#   - sender_id    : str   — agent_id of sender
#   - recipient_id : str   — agent_id of recipient ("broadcast" for all)
#   - msg_type     : str   — "task" | "result" | "debate_vote" | "alert" | "heartbeat"
#   - payload      : str   — JSON-encoded message body
#   - timestamp    : float — unix timestamp
#   - seq          : int   — monotonic sequence within stream
#
# Control channel: codeforge:control:{task_id}
#   Used for orchestrator-level signals: pause, terminate, escalate
#
# Broadcast channel: codeforge:broadcast:{task_id}
#   All agents subscribe; used for Sentry alerts and Orchestrator directives
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class RedisMessage:
    msg_id: str
    sender_id: str
    recipient_id: str
    msg_type: str
    payload: dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    seq: int = 0

    def to_redis_fields(self) -> dict[str, str]:
        return {
            "msg_id": self.msg_id,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "msg_type": self.msg_type,
            "payload": json.dumps(self.payload),
            "timestamp": str(self.timestamp),
            "seq": str(self.seq),
        }

    @classmethod
    def from_redis_fields(cls, fields: dict[bytes, bytes]) -> "RedisMessage":
        decoded = {k.decode(): v.decode() for k, v in fields.items()}
        return cls(
            msg_id=decoded["msg_id"],
            sender_id=decoded["sender_id"],
            recipient_id=decoded["recipient_id"],
            msg_type=decoded["msg_type"],
            payload=json.loads(decoded["payload"]),
            timestamp=float(decoded["timestamp"]),
            seq=int(decoded.get("seq", 0)),
        )


class RedisChannelManager:
    """
    Manages Redis Stream channels for inter-agent communication.
    Each agent gets an isolated stream. Shared broadcast channel per task.
    """

    SCHEMAS = {
        "agent_channel": "codeforge:channel:{task_id}:{agent_id}",
        "control": "codeforge:control:{task_id}",
        "broadcast": "codeforge:broadcast:{task_id}",
        "results": "codeforge:results:{task_id}",
        "debate": "codeforge:debate:{task_id}",
    }

    def __init__(self, redis_url: str):
        self._client = redis.from_url(redis_url, decode_responses=False)

    def create_channel(self, agent_id: str, task_id: str) -> str:
        """Initialize a Redis Stream for an agent. Returns the stream key."""
        key = self.SCHEMAS["agent_channel"].format(task_id=task_id, agent_id=agent_id)
        # Write an init message so the stream exists
        self._client.xadd(key, {"init": "1", "agent_id": agent_id, "task_id": task_id})
        self._client.expire(key, CHANNEL_TTL_SECONDS)
        logger.debug(f"[Channels] Created stream: {key}")
        return key

    def publish(self, stream_key: str, message: RedisMessage) -> str:
        """Publish a message to a stream. Returns the Redis stream entry ID."""
        entry_id = self._client.xadd(stream_key, message.to_redis_fields())
        self._client.expire(stream_key, CHANNEL_TTL_SECONDS)
        return entry_id.decode() if isinstance(entry_id, bytes) else entry_id

    def broadcast(self, task_id: str, message: RedisMessage) -> str:
        """Publish to the broadcast channel for all agents in a task."""
        key = self.SCHEMAS["broadcast"].format(task_id=task_id)
        return self.publish(key, message)

    def send_control(self, task_id: str, signal: str, metadata: dict = None) -> str:
        """Send an orchestrator control signal (pause/terminate/escalate)."""
        key = self.SCHEMAS["control"].format(task_id=task_id)
        entry_id = self._client.xadd(key, {
            "signal": signal,
            "metadata": json.dumps(metadata or {}),
            "timestamp": str(time.time()),
        })
        self._client.expire(key, CHANNEL_TTL_SECONDS)
        return entry_id.decode() if isinstance(entry_id, bytes) else entry_id

    def read(
        self,
        stream_key: str,
        last_id: str = "0",
        count: int = 100,
        block_ms: Optional[int] = None,
    ) -> list[RedisMessage]:
        """
        Read messages from a stream since last_id.
        Set block_ms to wait for new messages (blocking read).
        """
        if block_ms is not None:
            entries = self._client.xread({stream_key: last_id}, count=count, block=block_ms)
        else:
            entries = self._client.xrange(stream_key, min=last_id, count=count)

        messages = []
        if not entries:
            return messages

        # xread returns list of (stream_key, [(id, fields), ...])
        # xrange returns list of (id, fields)
        if block_ms is not None and entries:
            raw = entries[0][1]  # first stream's messages
        else:
            raw = entries

        for entry_id, fields in raw:
            if b"init" in fields:
                continue  # skip init messages
            try:
                msg = RedisMessage.from_redis_fields(fields)
                messages.append(msg)
            except Exception as e:
                logger.warning(f"[Channels] Failed to parse message {entry_id}: {e}")

        return messages

    def read_debate(self, task_id: str) -> list[RedisMessage]:
        """Read all debate messages for a task."""
        key = self.SCHEMAS["debate"].format(task_id=task_id)
        return self.read(key)

    def publish_debate_vote(self, task_id: str, agent_id: str, vote: dict) -> str:
        """Publish a structured debate vote."""
        key = self.SCHEMAS["debate"].format(task_id=task_id)
        import uuid
        msg = RedisMessage(
            msg_id=str(uuid.uuid4()),
            sender_id=agent_id,
            recipient_id="moderator",
            msg_type="debate_vote",
            payload=vote,
        )
        entry_id = self._client.xadd(key, msg.to_redis_fields())
        self._client.expire(key, CHANNEL_TTL_SECONDS)
        return entry_id.decode() if isinstance(entry_id, bytes) else entry_id

    def close_channel(self, stream_key: str):
        """Mark channel as closed (set TTL to 60s for cleanup)."""
        self._client.expire(stream_key, 60)
        logger.debug(f"[Channels] Closing stream: {stream_key}")

    def get_stream_info(self, stream_key: str) -> dict:
        """Get metadata about a stream."""
        try:
            info = self._client.xinfo_stream(stream_key)
            return {
                "length": info.get(b"length", 0),
                "first_entry": info.get(b"first-entry"),
                "last_entry": info.get(b"last-entry"),
            }
        except Exception:
            return {"error": "stream not found"}
