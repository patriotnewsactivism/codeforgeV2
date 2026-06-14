"""
CodeForgeV2 — Orchestrator
The top-level intelligence that ingests tasks, decides topology, spawns agents,
and routes workflows A/B/C.
"""
from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Optional
from dataclasses import dataclass

from .factory import AgentFactory, AgentInstance
from .topology import AgentRole

logger = logging.getLogger(__name__)


class WorkflowType(str, Enum):
    GREENFIELD = "greenfield"       # Workflow A
    BUG_REPAIR = "bug_repair"       # Workflow B
    REFACTORING = "refactoring"     # Workflow C
    UNKNOWN = "unknown"


@dataclass
class Task:
    task_id: str
    workflow: WorkflowType
    description: str
    context: dict[str, Any]
    priority: int = 5  # 1 (highest) - 10 (lowest)
    requires_human_gate: bool = False


class Orchestrator:
    """
    Core orchestration intelligence.
    Decides which agents to spawn, in what topology, and manages the lifecycle.
    """

    def __init__(self, factory: AgentFactory):
        self.factory = factory
        self._active_tasks: dict[str, list[AgentInstance]] = {}

    def ingest(self, task: Task) -> list[AgentInstance]:
        """
        Main entry point. Classifies task, spawns appropriate agent topology,
        and returns the set of live agent instances.
        """
        logger.info(f"[Orchestrator] Ingesting task {task.task_id} ({task.workflow.value})")

        if task.workflow == WorkflowType.GREENFIELD:
            agents = self._workflow_a_greenfield(task)
        elif task.workflow == WorkflowType.BUG_REPAIR:
            agents = self._workflow_b_bug_repair(task)
        elif task.workflow == WorkflowType.REFACTORING:
            agents = self._workflow_c_refactoring(task)
        else:
            agents = self._workflow_b_bug_repair(task)  # default to repair

        self._active_tasks[task.task_id] = agents
        return agents

    # ─── Workflow A: Greenfield ───────────────────────────────────────────────

    def _workflow_a_greenfield(self, task: Task) -> list[AgentInstance]:
        """
        1. Architect decomposes PRD into epics
        2. For each epic: Implementer + Tester pair (parallel)
        3. Reviewer audits
        4. If architecture deviation: debate panel
        5. DevOps provisions infra
        6. Sentry monitors deployment
        """
        agents = []

        architect = self.factory.spawn(AgentRole.ARCHITECT, task.task_id, task.context)
        agents.append(architect)

        # Spawn Tester before Implementer (TDD enforcement)
        implementer, tester = self.factory.spawn_pair(task.task_id, task.context)
        agents.extend([tester, implementer])

        reviewer = self.factory.spawn(
            AgentRole.REVIEWER, task.task_id, task.context,
            parent_agent_id=architect.agent_id
        )
        agents.append(reviewer)

        devops = self.factory.spawn(
            AgentRole.DEVOPS, task.task_id, task.context,
            parent_agent_id=reviewer.agent_id
        )
        agents.append(devops)

        sentry = self.factory.spawn(AgentRole.SENTRY, task.task_id, task.context)
        agents.append(sentry)

        # Check if debate panel needed
        if task.context.get("has_architecture_decision") or task.priority <= 2:
            debate_agents = self.factory.spawn_debate_panel(
                task.task_id, task.context, high_stakes=task.requires_human_gate
            )
            agents.extend(debate_agents)

        graph = self.factory.build_graph(agents)
        logger.info(f"[Orchestrator] Greenfield graph compiled for {task.task_id}")
        return agents

    # ─── Workflow B: Bug Repair ───────────────────────────────────────────────

    def _workflow_b_bug_repair(self, task: Task) -> list[AgentInstance]:
        """
        1. Sentry anomaly already detected (pre-condition)
        2. Forensic correlates logs → commits
        3. Fixer generates patch with scar tissue
        4. Tester writes regression test
        5. Reviewer verifies no contract break
        6. DevOps canary deploy
        """
        agents = []

        forensic = self.factory.spawn(AgentRole.FORENSIC, task.task_id, task.context)
        agents.append(forensic)

        fixer = self.factory.spawn(
            AgentRole.FIXER, task.task_id, task.context,
            parent_agent_id=forensic.agent_id
        )
        agents.append(fixer)

        tester = self.factory.spawn(
            AgentRole.TESTER, task.task_id, task.context,
            parent_agent_id=fixer.agent_id
        )
        agents.append(tester)

        reviewer = self.factory.spawn(
            AgentRole.REVIEWER, task.task_id, task.context,
            parent_agent_id=fixer.agent_id
        )
        agents.append(reviewer)

        devops = self.factory.spawn(
            AgentRole.DEVOPS, task.task_id, task.context,
            parent_agent_id=reviewer.agent_id
        )
        agents.append(devops)

        return agents

    # ─── Workflow C: Refactoring ──────────────────────────────────────────────

    def _workflow_c_refactoring(self, task: Task) -> list[AgentInstance]:
        """
        1. Code Archaeologist scans for tech debt
        2. Debate panel evaluates risk/reward
        3. Refactor Agent applies changes on isolated branch
        4. Full test suite
        5. Deploy or archive failure
        """
        agents = []

        archaeologist = self.factory.spawn(
            AgentRole.CODE_ARCHAEOLOGIST, task.task_id, task.context
        )
        agents.append(archaeologist)

        debate_agents = self.factory.spawn_debate_panel(task.task_id, task.context)
        agents.extend(debate_agents)

        refactor = self.factory.spawn(
            AgentRole.REFACTOR, task.task_id, task.context,
            parent_agent_id=archaeologist.agent_id
        )
        agents.append(refactor)

        tester = self.factory.spawn(AgentRole.TESTER, task.task_id, task.context)
        agents.append(tester)

        reviewer = self.factory.spawn(AgentRole.REVIEWER, task.task_id, task.context)
        agents.append(reviewer)

        devops = self.factory.spawn(AgentRole.DEVOPS, task.task_id, task.context)
        agents.append(devops)

        return agents

    # ─── Status & Control ────────────────────────────────────────────────────

    def get_task_status(self, task_id: str) -> dict:
        agents = self._active_tasks.get(task_id, [])
        return {
            "task_id": task_id,
            "agent_count": len(agents),
            "agents": [a.to_dict() for a in agents],
            "overall_status": self._compute_status(agents),
        }

    def _compute_status(self, agents: list[AgentInstance]) -> str:
        statuses = {a.status for a in agents}
        if "failed" in statuses:
            return "failed"
        if all(s == "done" for s in statuses):
            return "complete"
        if "running" in statuses:
            return "in_progress"
        return "pending"
