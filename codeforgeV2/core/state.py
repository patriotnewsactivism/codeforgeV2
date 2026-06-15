"""
CodeForgeV2 — Codeforge State
Live document tracking all active tasks, agents, and learned preferences.
Updated after every phase. Persists the system's institutional knowledge.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class AgentState:
    agent_id: str
    role: str
    status: str
    model_tier: str
    iterations: int = 0
    tools_called: list[str] = field(default_factory=list)
    cost_usd: float = 0.0


@dataclass
class TaskState:
    task_id: str
    description: str
    workflow: str
    status: str
    started_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    agents: list[AgentState] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)  # filename → content_summary
    cost_usd: float = 0.0
    pr_url: str | None = None
    error: str | None = None


@dataclass
class UserPreferences:
    """Learned user preferences updated after each feedback interaction."""
    prefers_explicit_types: bool = True
    prefers_functional_style: bool = False
    test_framework: str = "pytest"
    max_file_length: int = 300
    commit_style: str = "conventional"  # conventional | imperative | descriptive
    extra: dict[str, Any] = field(default_factory=dict)


class CodeforgeState:
    """
    The living state document. Tracks all tasks, active agents, learned
    preferences, and cost accumulation. Survives across phases within a session.
    Persisted to .codeforge/state.json for cross-session continuity.
    """

    STATE_PATH = Path(".codeforge/state.json")

    def __init__(self):
        self.session_id: str = ""
        self.tasks: dict[str, TaskState] = {}
        self.active_agent_ids: set[str] = set()
        self.user_preferences: UserPreferences = UserPreferences()
        self.known_issues: list[str] = []
        self.total_session_cost: float = 0.0
        self.session_started_at: float = time.time()
        self._load()

    def record_task(self, task: TaskState):
        self.tasks[task.task_id] = task

    def update_task_status(self, task_id: str, status: str, **kwargs):
        if task_id in self.tasks:
            self.tasks[task_id].status = status
            for k, v in kwargs.items():
                if hasattr(self.tasks[task_id], k):
                    setattr(self.tasks[task_id], k, v)

    def add_known_issue(self, issue: str):
        if issue not in self.known_issues:
            self.known_issues.append(issue)

    def learn_preference(self, key: str, value: Any):
        """Update a user preference from feedback."""
        if hasattr(self.user_preferences, key):
            setattr(self.user_preferences, key, value)
        else:
            self.user_preferences.extra[key] = value

    def accumulate_cost(self, cost_usd: float):
        self.total_session_cost += cost_usd

    def summary(self) -> dict:
        completed = [t for t in self.tasks.values() if t.status == "complete"]
        failed = [t for t in self.tasks.values() if t.status == "failed"]
        return {
            "session_id": self.session_id,
            "tasks_total": len(self.tasks),
            "tasks_complete": len(completed),
            "tasks_failed": len(failed),
            "total_cost_usd": round(self.total_session_cost, 4),
            "elapsed_seconds": round(time.time() - self.session_started_at, 1),
            "active_agents": len(self.active_agent_ids),
            "known_issues": self.known_issues[-5:],
        }

    def save(self):
        """Persist state to .codeforge/state.json."""
        self.STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "session_id": self.session_id,
            "tasks": {tid: asdict(t) for tid, t in self.tasks.items()},
            "user_preferences": asdict(self.user_preferences),
            "known_issues": self.known_issues,
            "total_session_cost": self.total_session_cost,
            "session_started_at": self.session_started_at,
        }
        self.STATE_PATH.write_text(json.dumps(data, indent=2, default=str))

    def _load(self):
        """Restore state from previous session if it exists."""
        if not self.STATE_PATH.exists():
            return
        try:
            data = json.loads(self.STATE_PATH.read_text())
            self.session_id = data.get("session_id", "")
            self.known_issues = data.get("known_issues", [])
            prefs = data.get("user_preferences", {})
            for k, v in prefs.items():
                if hasattr(self.user_preferences, k) and k != "extra":
                    setattr(self.user_preferences, k, v)
                elif k == "extra":
                    self.user_preferences.extra.update(v)
        except Exception:
            pass  # corrupt state file — start fresh


_global_state: CodeforgeState | None = None


def get_state() -> CodeforgeState:
    global _global_state
    if _global_state is None:
        _global_state = CodeforgeState()
    return _global_state
