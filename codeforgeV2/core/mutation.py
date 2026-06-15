"""
CodeForgeV2 — Prompt Mutation Engine
Implements the self-improvement loop: Forensic → Reflection → Mutation.

The Reflection Agent runs nightly and calls mutate_prompt() to prepend
lessons learned from recent failures into each agent's system prompt template.
This is what makes CodeForgeV2 a genuinely self-improving system —
it accumulates institutional knowledge that survives across all tasks.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class PromptMutator:
    """
    Mutates agent system prompts based on lessons extracted from episodic memory.
    The Reflection Agent is the only caller; all other agents are read-only.
    """

    LESSON_SEPARATOR = "\n\n[LEARNED LESSONS — from prior task failures]:\n"
    MAX_LESSON_CHARS = 2000

    def __init__(self, topology_registry: dict):
        self._registry = topology_registry
        self._mutation_log: list[dict[str, Any]] = []

    def mutate_prompt(
        self,
        role_key: str,
        new_lesson: str,
        source_task_id: str = "",
        failure_mode: str = "",
    ) -> bool:
        """
        Prepend a lesson to the given role's system_prompt_template.
        Lessons are formatted as bullet points and capped at MAX_LESSON_CHARS.
        Returns True if mutation was applied.
        """
        from spawn_engine.topology import AgentRole

        try:
            role = AgentRole(role_key)
        except ValueError:
            logger.warning(f"[Mutation] Unknown role: {role_key}")
            return False

        config = self._registry.get(role)
        if not config:
            logger.warning(f"[Mutation] No config for role: {role_key}")
            return False

        lesson_line = f"- [{failure_mode}] {new_lesson.strip()}"
        current = config.system_prompt_template

        if self.LESSON_SEPARATOR in current:
            # Append to existing lessons block
            parts = current.split(self.LESSON_SEPARATOR, 1)
            existing_lessons = parts[1]
            updated_lessons = f"{lesson_line}\n{existing_lessons}"
            # Trim to avoid unbounded growth
            updated_lessons = updated_lessons[:self.MAX_LESSON_CHARS]
            config.system_prompt_template = parts[0] + self.LESSON_SEPARATOR + updated_lessons
        else:
            config.system_prompt_template = current + self.LESSON_SEPARATOR + lesson_line

        self._mutation_log.append({
            "role": role_key,
            "lesson": new_lesson[:200],
            "failure_mode": failure_mode,
            "source_task": source_task_id,
        })
        logger.info(f"[Mutation] Applied lesson to {role_key}: {new_lesson[:80]}…")
        return True

    def bulk_mutate(self, lessons: list[dict[str, Any]]) -> int:
        """
        Apply multiple lessons at once (called by Reflection Agent at end-of-day).
        Each lesson dict: {role, lesson, failure_mode, source_task_id}
        Returns count of successful mutations.
        """
        count = 0
        for item in lessons:
            if self.mutate_prompt(
                role_key=item.get("role", ""),
                new_lesson=item.get("lesson", ""),
                source_task_id=item.get("source_task_id", ""),
                failure_mode=item.get("failure_mode", "general"),
            ):
                count += 1
        logger.info(f"[Mutation] Bulk mutation complete: {count}/{len(lessons)} applied")
        return count

    def get_mutation_log(self) -> list[dict[str, Any]]:
        return list(self._mutation_log)

    def reset_lessons(self, role_key: str) -> bool:
        """Remove all learned lessons from a role's prompt (for debugging)."""
        from spawn_engine.topology import AgentRole
        try:
            role = AgentRole(role_key)
        except ValueError:
            return False
        config = self._registry.get(role)
        if not config:
            return False
        if self.LESSON_SEPARATOR in config.system_prompt_template:
            config.system_prompt_template = config.system_prompt_template.split(
                self.LESSON_SEPARATOR, 1
            )[0]
        return True
