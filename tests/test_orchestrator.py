"""Tests for the Orchestrator and AgentFactory."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_episodic():
    m = MagicMock()
    m.get_scar_tissue = MagicMock(return_value="No prior failures.")
    return m


@pytest.fixture
def mock_channel_manager():
    m = MagicMock()
    m.create_channel = MagicMock(return_value="codeforge:channel:task1:agent1")
    m.close_channel = MagicMock()
    return m


@pytest.fixture
def factory(mock_episodic, mock_channel_manager):
    from spawn_engine.factory import AgentFactory
    with patch("spawn_engine.factory.RedisChannelManager", return_value=mock_channel_manager):
        f = AgentFactory.__new__(AgentFactory)
        f.redis_url = "redis://localhost:6379"
        f.episodic = mock_episodic
        f._registry = {}
        f._channel_manager = mock_channel_manager
        return f


@pytest.fixture
def orchestrator(factory):
    from spawn_engine.orchestrator import Orchestrator
    return Orchestrator(factory=factory)


# ── AgentFactory ───────────────────────────────────────────────────────────────

def test_spawn_returns_instance(factory):
    from spawn_engine.topology import AgentRole
    instance = factory.spawn(AgentRole.ARCHITECT, "task-1", {"type": "greenfield"})
    assert instance.agent_id.startswith("architect-")
    assert instance.role == AgentRole.ARCHITECT
    assert instance.task_id == "task-1"
    assert instance.status == "idle"


def test_spawn_injects_scar_tissue(factory, mock_episodic):
    from spawn_engine.topology import AgentRole
    mock_episodic.get_scar_tissue.return_value = "Previous failure: test_fail in auth module"
    instance = factory.spawn(AgentRole.IMPLEMENTER, "task-2", {"type": "bug_repair"})
    assert "Previous failure" in instance.config.system_prompt_template


def test_spawn_pair_returns_implementer_and_tester(factory):
    impl, tester = factory.spawn_pair("task-3", {})
    from spawn_engine.topology import AgentRole
    assert impl.role == AgentRole.IMPLEMENTER
    assert tester.role == AgentRole.TESTER
    assert impl.parent_agent_id == tester.agent_id


def test_spawn_debate_panel_three_agents(factory):
    agents = factory.spawn_debate_panel("task-4", {}, high_stakes=False)
    assert len(agents) == 3
    roles = {a.role.value for a in agents}
    assert "proponent" in roles
    assert "opponent" in roles
    assert "moderator" in roles


def test_spawn_debate_panel_five_agents_high_stakes(factory):
    agents = factory.spawn_debate_panel("task-5", {}, high_stakes=True)
    assert len(agents) == 5


def test_factory_registry_tracks_instances(factory):
    from spawn_engine.topology import AgentRole
    a1 = factory.spawn(AgentRole.TESTER, "task-6", {})
    a2 = factory.spawn(AgentRole.REVIEWER, "task-6", {})
    assert factory.get(a1.agent_id) is a1
    assert factory.get(a2.agent_id) is a2


def test_factory_list_active(factory):
    from spawn_engine.topology import AgentRole
    a1 = factory.spawn(AgentRole.TESTER, "task-7", {})
    a2 = factory.spawn(AgentRole.REVIEWER, "task-7", {})
    a2.status = "done"
    active = factory.list_active()
    assert a1 in active
    assert a2 not in active


def test_factory_terminate(factory):
    from spawn_engine.topology import AgentRole
    instance = factory.spawn(AgentRole.DEVOPS, "task-8", {})
    factory.terminate(instance.agent_id, reason="test")
    assert instance.status == "done"


def test_spawn_unknown_role_raises(factory):
    with pytest.raises((ValueError, KeyError)):
        from spawn_engine.topology import AgentRole
        # Bypass by passing an invalid value directly
        factory._resolve_config("non_existent_role", None)


# ── Orchestrator ───────────────────────────────────────────────────────────────

def test_orchestrator_greenfield_spawns_agents(orchestrator):
    from spawn_engine.orchestrator import Task, WorkflowType
    task = Task(
        task_id="orch-1",
        workflow=WorkflowType.GREENFIELD,
        description="Build a REST API",
        context={},
    )
    agents = orchestrator.ingest(task)
    roles = {a.role.value for a in agents}
    assert "architect" in roles
    assert "implementer" in roles
    assert "tester" in roles
    assert "reviewer" in roles
    assert "devops" in roles


def test_orchestrator_bug_repair_spawns_forensic(orchestrator):
    from spawn_engine.orchestrator import Task, WorkflowType
    task = Task(
        task_id="orch-2",
        workflow=WorkflowType.BUG_REPAIR,
        description="Fix the auth crash",
        context={},
    )
    agents = orchestrator.ingest(task)
    roles = {a.role.value for a in agents}
    assert "forensic" in roles
    assert "fixer" in roles
    assert "tester" in roles


def test_orchestrator_refactoring_spawns_archaeologist(orchestrator):
    from spawn_engine.orchestrator import Task, WorkflowType
    task = Task(
        task_id="orch-3",
        workflow=WorkflowType.REFACTORING,
        description="Refactor the data layer",
        context={},
    )
    agents = orchestrator.ingest(task)
    roles = {a.role.value for a in agents}
    assert "code_archaeologist" in roles
    assert "refactor" in roles


def test_orchestrator_high_priority_spawns_debate(orchestrator):
    from spawn_engine.orchestrator import Task, WorkflowType
    task = Task(
        task_id="orch-4",
        workflow=WorkflowType.GREENFIELD,
        description="Redesign entire architecture",
        context={"has_architecture_decision": True},
        priority=1,
    )
    agents = orchestrator.ingest(task)
    roles = {a.role.value for a in agents}
    assert "proponent" in roles
    assert "opponent" in roles
    assert "moderator" in roles


def test_orchestrator_get_task_status(orchestrator):
    from spawn_engine.orchestrator import Task, WorkflowType
    task = Task(task_id="orch-5", workflow=WorkflowType.BUG_REPAIR, description="Fix", context={})
    orchestrator.ingest(task)
    status = orchestrator.get_task_status("orch-5")
    assert status["task_id"] == "orch-5"
    assert status["agent_count"] > 0
    assert "agents" in status


def test_orchestrator_status_complete_when_all_done(orchestrator):
    from spawn_engine.orchestrator import Task, WorkflowType
    task = Task(task_id="orch-6", workflow=WorkflowType.BUG_REPAIR, description="Fix", context={})
    agents = orchestrator.ingest(task)
    for a in agents:
        a.status = "done"
    status = orchestrator.get_task_status("orch-6")
    assert status["overall_status"] == "complete"


def test_orchestrator_status_failed_if_any_failed(orchestrator):
    from spawn_engine.orchestrator import Task, WorkflowType
    task = Task(task_id="orch-7", workflow=WorkflowType.BUG_REPAIR, description="Fix", context={})
    agents = orchestrator.ingest(task)
    agents[0].status = "failed"
    status = orchestrator.get_task_status("orch-7")
    assert status["overall_status"] == "failed"
