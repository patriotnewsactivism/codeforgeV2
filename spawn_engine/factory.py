"""
CodeForgeV2 — Agent Factory (Spawn Engine)
Creates, configures, and tracks agent instances as LangGraph nodes.
"""
from __future__ import annotations

import uuid
import time
import json
import logging
from typing import Any, Optional
from dataclasses import dataclass, field

from langgraph.graph import StateGraph, END
try:
    from langgraph.checkpoint.redis import RedisSaver as _RedisSaver
    _HAS_REDIS_SAVER = True
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver as _RedisSaver  # type: ignore[assignment]
    _HAS_REDIS_SAVER = False

from .topology import AgentRole, AgentConfig, TOPOLOGY_REGISTRY, ConcurrencyModel
from memory.redis_channels import RedisChannelManager
from memory.episodic import EpisodicMemory

logger = logging.getLogger(__name__)


@dataclass
class AgentInstance:
    """A live agent instance with isolated state and channel."""
    agent_id: str
    role: AgentRole
    config: AgentConfig
    task_id: str
    channel_name: str
    spawned_at: float = field(default_factory=time.time)
    status: str = "idle"  # idle | running | waiting | done | failed
    iteration_count: int = 0
    parent_agent_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "role": self.role.value,
            "task_id": self.task_id,
            "channel": self.channel_name,
            "status": self.status,
            "spawned_at": self.spawned_at,
            "iterations": self.iteration_count,
            "parent": self.parent_agent_id,
        }


class AgentFactory:
    """
    Spawn Engine — creates agent instances, assigns tool scopes,
    wires LangGraph state machines, and manages lifecycle.
    """

    def __init__(self, redis_url: str, episodic: EpisodicMemory):
        self.redis_url = redis_url
        self.episodic = episodic
        self._registry: dict[str, AgentInstance] = {}
        self._channel_manager = RedisChannelManager(redis_url)

    # ─── Spawn ───────────────────────────────────────────────────────────────

    def spawn(
        self,
        role: AgentRole,
        task_id: str,
        task_context: dict[str, Any],
        parent_agent_id: Optional[str] = None,
        config_override: Optional[dict] = None,
    ) -> AgentInstance:
        """
        Spawn a new agent for a given role and task.
        Injects scar tissue from episodic memory into system prompt.
        """
        agent_id = f"{role.value}-{uuid.uuid4().hex[:8]}"
        config = self._resolve_config(role, config_override)

        # Inject scar tissue into system prompt
        scar_tissue = self.episodic.get_scar_tissue(role=role.value, task_context=task_context)
        resolved_prompt = config.system_prompt_template.format(
            scar_tissue=scar_tissue or "No prior failures on this task type."
        )
        config.system_prompt_template = resolved_prompt

        channel = self._channel_manager.create_channel(agent_id=agent_id, task_id=task_id)

        instance = AgentInstance(
            agent_id=agent_id,
            role=role,
            config=config,
            task_id=task_id,
            channel_name=channel,
            parent_agent_id=parent_agent_id,
            metadata=task_context,
        )

        self._registry[agent_id] = instance
        logger.info(f"[Factory] Spawned {agent_id} for task {task_id}")
        return instance

    def spawn_pair(
        self,
        task_id: str,
        task_context: dict[str, Any],
    ) -> tuple[AgentInstance, AgentInstance]:
        """Spawn an Implementer + Tester pair (TDD enforcement)."""
        tester = self.spawn(AgentRole.TESTER, task_id, task_context)
        implementer = self.spawn(
            AgentRole.IMPLEMENTER, task_id, task_context,
            parent_agent_id=tester.agent_id
        )
        return implementer, tester

    def spawn_debate_panel(
        self,
        task_id: str,
        task_context: dict[str, Any],
        high_stakes: bool = False,
    ) -> list[AgentInstance]:
        """Spawn a 3 or 5-agent debate panel."""
        roles = [AgentRole.PROPONENT, AgentRole.OPPONENT, AgentRole.MODERATOR]
        if high_stakes:
            roles += [AgentRole.ADVOCATE, AgentRole.CRITIC]
        return [self.spawn(r, task_id, task_context) for r in roles]

    # ─── LangGraph State Machine ──────────────────────────────────────────────

    def build_graph(self, instances: list[AgentInstance]) -> StateGraph:
        """
        Build a LangGraph StateGraph from a list of agent instances.
        Wires nodes based on concurrency model declared in each agent's config.
        Uses Redis checkpointer for isolated per-agent state.
        """
        from langgraph.graph import StateGraph
        from typing import TypedDict

        class AgentState(TypedDict):
            task_id: str
            messages: list[dict]
            current_agent: str
            artifacts: dict[str, Any]
            status: str
            debate_votes: dict[str, str]
            deployment_certificate: Optional[str]
            iteration: int

        graph = StateGraph(AgentState)

        for instance in instances:
            node_fn = self._build_node_fn(instance)
            graph.add_node(instance.agent_id, node_fn)

        # Wire edges based on roles
        self._wire_edges(graph, instances)

        if _HAS_REDIS_SAVER:
            checkpointer = _RedisSaver.from_conn_string(self.redis_url)
        else:
            checkpointer = _RedisSaver()
        return graph.compile(checkpointer=checkpointer)

    def _build_node_fn(self, instance: AgentInstance):
        """Returns a LangGraph node function for the given agent instance."""
        def node_fn(state: dict) -> dict:
            instance.status = "running"
            instance.iteration_count += 1

            # Budget enforcement
            if instance.iteration_count > instance.config.lifecycle.max_iterations:
                logger.warning(f"[{instance.agent_id}] Iteration budget exceeded.")
                instance.status = "failed"
                return {**state, "status": "budget_exceeded", "current_agent": instance.agent_id}

            # Check termination conditions
            for condition in instance.config.lifecycle.termination_conditions:
                if state.get(condition):
                    instance.status = "done"
                    return {**state, "status": "done", "current_agent": instance.agent_id}

            # Append agent execution to messages
            messages = state.get("messages", [])
            messages.append({
                "agent_id": instance.agent_id,
                "role": instance.role.value,
                "iteration": instance.iteration_count,
                "status": "processing",
            })

            instance.status = "waiting"
            return {**state, "messages": messages, "current_agent": instance.agent_id}

        node_fn.__name__ = instance.agent_id
        return node_fn

    def _wire_edges(self, graph: StateGraph, instances: list[AgentInstance]):
        """Wire conditional edges between agents based on their roles."""
        role_map = {i.role: i.agent_id for i in instances}

        # Set entry point to architect if present, else first instance
        entry = role_map.get(AgentRole.ARCHITECT, instances[0].agent_id)
        graph.set_entry_point(entry)

        # Standard pipeline: Architect → Tester → Implementer → Reviewer → DevOps
        pipeline = [
            AgentRole.ARCHITECT,
            AgentRole.TESTER,
            AgentRole.IMPLEMENTER,
            AgentRole.REVIEWER,
            AgentRole.DEVOPS,
        ]

        prev = None
        for role in pipeline:
            if role in role_map:
                if prev and prev in role_map:
                    graph.add_edge(role_map[prev], role_map[role])
                prev = role

        # Reviewer → END or DevOps (conditional on certificate)
        if AgentRole.REVIEWER in role_map:
            def reviewer_router(state: dict) -> str:
                if state.get("deployment_certificate"):
                    return role_map.get(AgentRole.DEVOPS, END)
                return END

            graph.add_conditional_edges(
                role_map[AgentRole.REVIEWER],
                reviewer_router,
                {
                    role_map.get(AgentRole.DEVOPS, END): role_map.get(AgentRole.DEVOPS, END),
                    END: END,
                }
            )

        # DevOps → END
        if AgentRole.DEVOPS in role_map:
            graph.add_edge(role_map[AgentRole.DEVOPS], END)

    # ─── Lifecycle Management ─────────────────────────────────────────────────

    def get(self, agent_id: str) -> Optional[AgentInstance]:
        return self._registry.get(agent_id)

    def list_active(self) -> list[AgentInstance]:
        return [a for a in self._registry.values() if a.status in ("idle", "running", "waiting")]

    def terminate(self, agent_id: str, reason: str = "manual"):
        instance = self._registry.get(agent_id)
        if instance:
            instance.status = "done"
            self._channel_manager.close_channel(instance.channel_name)
            logger.info(f"[Factory] Terminated {agent_id}: {reason}")

    def _resolve_config(self, role: AgentRole, override: Optional[dict]) -> AgentConfig:
        """Deep-copy config from registry and apply any overrides."""
        import copy
        config = copy.deepcopy(TOPOLOGY_REGISTRY.get(role))
        if not config:
            raise ValueError(f"No topology entry for role: {role}")
        if override:
            for k, v in override.items():
                if hasattr(config, k):
                    setattr(config, k, v)
        return config
