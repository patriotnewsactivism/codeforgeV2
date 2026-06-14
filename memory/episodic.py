"""
CodeForgeV2 — Episodic Memory
Stores scar tissue: failed builds, runtime exceptions, rejected PRs.
Backend: Qdrant (vector) + Redis (hot cache).
"""
from __future__ import annotations

import json
import time
import uuid
import logging
from typing import Any, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ScarTissueEntry:
    """
    A single episodic memory entry — one failure/lesson.
    These are vectorized and retrieved before similar tasks.
    """
    entry_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str = ""
    agent_role: str = ""
    prompt_version: str = ""
    task_id: str = ""
    task_type: str = ""                     # greenfield | bug_repair | refactoring
    failure_mode: str = ""                  # test_fail | deploy_fail | pr_rejected | timeout
    tool_call_sequence: list[str] = field(default_factory=list)
    error_message: str = ""
    traceback: str = ""
    fix_applied: str = ""
    fix_successful: bool = False
    created_at: float = field(default_factory=time.time)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "entry_id": self.entry_id,
            "agent_id": self.agent_id,
            "agent_role": self.agent_role,
            "prompt_version": self.prompt_version,
            "task_id": self.task_id,
            "task_type": self.task_type,
            "failure_mode": self.failure_mode,
            "tool_call_sequence": self.tool_call_sequence,
            "error_message": self.error_message,
            "traceback": self.traceback,
            "fix_applied": self.fix_applied,
            "fix_successful": self.fix_successful,
            "created_at": self.created_at,
            "tags": self.tags,
            "metadata": self.metadata,
        }

    def to_text_for_embedding(self) -> str:
        """Flatten to text for vectorization."""
        return (
            f"Role: {self.agent_role}. Task: {self.task_type}. "
            f"Failure: {self.failure_mode}. Error: {self.error_message}. "
            f"Tools used: {', '.join(self.tool_call_sequence)}. "
            f"Fix: {self.fix_applied}. Success: {self.fix_successful}."
        )


class EpisodicMemory:
    """
    Episodic memory store. Writes to Qdrant for semantic retrieval.
    Hot cache in Redis for fast scar-tissue injection at spawn time.
    """

    COLLECTION = "codeforge_episodic"
    REDIS_PREFIX = "codeforge:episodic:"
    HOT_CACHE_TTL = 3_600  # 1 hour

    def __init__(self, qdrant_url: str, redis_url: str, embedding_fn=None):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams, PointStruct
        import redis

        self._qdrant = QdrantClient(url=qdrant_url)
        self._redis = redis.from_url(redis_url)
        self._embedding_fn = embedding_fn or self._default_embedding
        self._PointStruct = PointStruct

        self._ensure_collection()

    def _ensure_collection(self):
        from qdrant_client.models import Distance, VectorParams
        collections = [c.name for c in self._qdrant.get_collections().collections]
        if self.COLLECTION not in collections:
            self._qdrant.create_collection(
                collection_name=self.COLLECTION,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
            )
            logger.info(f"[Episodic] Created Qdrant collection: {self.COLLECTION}")

    def write(self, entry: ScarTissueEntry):
        """Vectorize and store a scar tissue entry."""
        embedding = self._embedding_fn(entry.to_text_for_embedding())
        point = self._PointStruct(
            id=entry.entry_id,
            vector=embedding,
            payload=entry.to_dict(),
        )
        self._qdrant.upsert(collection_name=self.COLLECTION, points=[point])

        # Hot cache for agent spawn
        cache_key = f"{self.REDIS_PREFIX}{entry.agent_role}:{entry.entry_id}"
        self._redis.setex(
            cache_key,
            self.HOT_CACHE_TTL,
            json.dumps(entry.to_dict())
        )
        logger.info(f"[Episodic] Stored scar tissue: {entry.entry_id}")

    def get_scar_tissue(
        self,
        role: str,
        task_context: dict,
        top_k: int = 3,
    ) -> str:
        """
        Retrieve top-k relevant scar tissue entries for a given role + context.
        Returns a formatted string for injection into system prompt.
        """
        query_text = f"Role: {role}. Task: {json.dumps(task_context)[:500]}"
        embedding = self._embedding_fn(query_text)

        results = self._qdrant.search(
            collection_name=self.COLLECTION,
            query_vector=embedding,
            limit=top_k,
            query_filter={
                "must": [{"key": "agent_role", "match": {"value": role}}]
            },
        )

        if not results:
            return ""

        lines = ["[PRIOR FAILURES — apply lessons]:"]
        for r in results:
            p = r.payload
            lines.append(
                f"- [{p['failure_mode']}] {p['error_message'][:200]} "
                f"→ fix: {p['fix_applied'][:200]} (success={p['fix_successful']})"
            )
        return "\n".join(lines)

    def get_recent(self, hours: int = 24) -> list[ScarTissueEntry]:
        """Fetch all entries from the last N hours (for Reflection Agent)."""
        cutoff = time.time() - (hours * 3600)
        results = self._qdrant.scroll(
            collection_name=self.COLLECTION,
            scroll_filter={
                "must": [{"key": "created_at", "range": {"gte": cutoff}}]
            },
            limit=500,
        )
        entries = []
        for point in results[0]:
            try:
                entries.append(ScarTissueEntry(**point.payload))
            except Exception:
                pass
        return entries

    def _default_embedding(self, text: str) -> list[float]:
        """
        Placeholder embedding — replace with OpenAI/local model.
        Returns zero vector of size 1536.
        """
        logger.warning("[Episodic] Using zero-vector embedding — configure a real model!")
        return [0.0] * 1536
