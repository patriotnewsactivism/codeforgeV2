"""
CodeForgeV2 — FastAPI Server
REST + WebSocket API. Real-time agent streaming via WebSocket and SSE.

Endpoints:
  POST   /v1/tasks                    Submit a task → returns task_id
  GET    /v1/tasks/{task_id}          Poll task status + agent states
  WS     /v1/tasks/{task_id}/stream   Live event stream (WebSocket)
  GET    /v1/tasks/{task_id}/stream   Live event stream (SSE)
  GET    /v1/agents                   List all active agents
  GET    /v1/memory/cost/{task_id}    Cost report for a task
  GET    /v1/health                   Health check
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from codeforgeV2.core.config import get_settings
from codeforgeV2.core.router import LLMRouter, ModelTier
from codeforgeV2.core.executor import AgentExecutor
from codeforgeV2.core.streaming import EventType, get_event_bus, AgentEvent
from codeforgeV2.tools.registry import build_default_registry

logger = logging.getLogger(__name__)


# ── Request / Response Models ─────────────────────────────────────────────────

class TaskRequest(BaseModel):
    description: str = Field(..., min_length=1, max_length=8000,
                              description="What to build or fix")
    workflow: str = Field(default="auto",
                          description="greenfield | bug_repair | refactoring | auto")
    workspace: str = Field(default=".", description="Working directory for file ops")
    priority: int = Field(default=5, ge=1, le=10)
    max_tokens: int = Field(default=100_000, ge=1000, le=500_000)
    context: dict[str, Any] = Field(default_factory=dict)


class TaskResponse(BaseModel):
    task_id: str
    status: str
    workflow: str
    message: str


class TaskStatus(BaseModel):
    task_id: str
    status: str
    workflow: str
    agents: list[dict]
    cost_usd: float
    elapsed_seconds: float


# ── In-process task store ─────────────────────────────────────────────────────

_tasks: dict[str, dict[str, Any]] = {}


# ── App Factory ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="CodeForgeV2",
        description="Autonomous multi-agent software engineering platform",
        version="2.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Shared singletons
    router = LLMRouter(api_key=settings.anthropic_api_key)
    bus = get_event_bus()
    tools = build_default_registry()
    executor = AgentExecutor(router=router, event_bus=bus, tool_registry=tools)

    # ── Health ────────────────────────────────────────────────────────────────

    @app.get("/v1/health")
    async def health():
        return {
            "status": "ok",
            "version": "2.0.0",
            "active_tasks": len([t for t in _tasks.values() if t["status"] == "running"]),
        }

    # ── Submit Task ───────────────────────────────────────────────────────────

    @app.post("/v1/tasks", response_model=TaskResponse, status_code=202)
    async def submit_task(req: TaskRequest):
        if not settings.anthropic_api_key:
            raise HTTPException(
                status_code=503,
                detail="ANTHROPIC_API_KEY not configured. Set it in .env"
            )

        task_id = str(uuid.uuid4())
        workflow = _classify_workflow(req.description) if req.workflow == "auto" else req.workflow

        _tasks[task_id] = {
            "task_id": task_id,
            "status": "running",
            "workflow": workflow,
            "description": req.description,
            "agents": [],
            "cost_usd": 0.0,
            "started_at": asyncio.get_event_loop().time(),
        }

        # Launch orchestration in background
        asyncio.create_task(
            _run_orchestration(task_id, req, workflow, executor, router, bus, tools, settings)
        )

        return TaskResponse(
            task_id=task_id,
            status="running",
            workflow=workflow,
            message=f"Task started. Stream at /v1/tasks/{task_id}/stream",
        )

    # ── Get Task Status ───────────────────────────────────────────────────────

    @app.get("/v1/tasks/{task_id}")
    async def get_task(task_id: str):
        task = _tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
        cost = router.get_cost(task_id)
        return {
            **task,
            "cost_report": cost.report(),
        }

    # ── List Tasks ────────────────────────────────────────────────────────────

    @app.get("/v1/tasks")
    async def list_tasks(status: str | None = None):
        tasks = list(_tasks.values())
        if status:
            tasks = [t for t in tasks if t["status"] == status]
        return {"tasks": tasks, "count": len(tasks)}

    # ── WebSocket Stream ──────────────────────────────────────────────────────

    @app.websocket("/v1/tasks/{task_id}/stream")
    async def ws_stream(websocket: WebSocket, task_id: str):
        await websocket.accept()
        if task_id not in _tasks:
            await websocket.send_text('{"error": "task not found"}')
            await websocket.close()
            return

        try:
            async for event in bus.stream(task_id):
                await websocket.send_text(event.to_json())
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.warning(f"[WS] Stream error for {task_id}: {e}")

    # ── SSE Stream ────────────────────────────────────────────────────────────

    @app.get("/v1/tasks/{task_id}/stream")
    async def sse_stream(task_id: str):
        if task_id not in _tasks:
            raise HTTPException(status_code=404, detail="Task not found")

        async def event_generator():
            yield "retry: 1000\n\n"
            async for event in bus.stream(task_id):
                yield event.to_sse()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # ── Cost Report ───────────────────────────────────────────────────────────

    @app.get("/v1/memory/cost/{task_id}")
    async def cost_report(task_id: str):
        return router.get_cost(task_id).report()

    # ── Active Agents ─────────────────────────────────────────────────────────

    @app.get("/v1/agents")
    async def list_agents():
        all_agents = []
        for task in _tasks.values():
            all_agents.extend(task.get("agents", []))
        return {"agents": all_agents, "count": len(all_agents)}

    return app


# ── Orchestration Logic ───────────────────────────────────────────────────────

def _classify_workflow(description: str) -> str:
    desc = description.lower()
    if any(w in desc for w in ["fix", "bug", "error", "crash", "broken", "failing"]):
        return "bug_repair"
    if any(w in desc for w in ["refactor", "clean", "restructure", "optimize", "simplify"]):
        return "refactoring"
    return "greenfield"


async def _run_orchestration(
    task_id: str,
    req: TaskRequest,
    workflow: str,
    executor: AgentExecutor,
    router: LLMRouter,
    bus,
    tools,
    settings,
):
    """
    Orchestrates the full agent workflow for a task.
    Implements the 4-phase loop: Explore → Plan → Implement → Verify
    """
    from spawn_engine.topology import AgentRole, ModelTier as TopoModelTier, TOPOLOGY_REGISTRY

    task = _tasks[task_id]

    try:
        await bus.publish(AgentEvent(
            event_type=EventType.TASK_STARTED,
            task_id=task_id,
            payload={"workflow": workflow, "description": req.description[:200]},
        ))

        # ── Phase 1: Explorer ─────────────────────────────────────────────────
        explorer_id = f"explorer-{task_id[:8]}"
        task["agents"].append({"id": explorer_id, "role": "explorer", "status": "running"})

        explorer_result = await executor.run(
            task_id=task_id,
            agent_id=explorer_id,
            agent_role="explorer",
            system_prompt=_EXPLORER_PROMPT,
            model_tier=ModelTier.FAST,
            initial_message=f"Map this codebase for task: {req.description}\n\nWorkspace: {req.workspace}",
            allowed_tools=["codebase_list", "codebase_read", "ast_parse", "codebase_search"],
            max_iterations=8,
        )
        task["agents"][-1]["status"] = explorer_result["status"]
        codebase_summary = explorer_result.get("final_text", "No codebase summary available.")

        # ── Phase 2: Architect ────────────────────────────────────────────────
        architect_id = f"architect-{task_id[:8]}"
        task["agents"].append({"id": architect_id, "role": "architect", "status": "running"})

        arch_config = TOPOLOGY_REGISTRY.get(AgentRole.ARCHITECT)
        arch_prompt = arch_config.system_prompt_template.format(
            scar_tissue="No prior failures on this task type."
        ) if arch_config else _ARCHITECT_PROMPT

        architect_result = await executor.run(
            task_id=task_id,
            agent_id=architect_id,
            agent_role="architect",
            system_prompt=arch_prompt,
            model_tier=ModelTier.BALANCED,
            initial_message=(
                f"Task: {req.description}\n\n"
                f"Codebase summary:\n{codebase_summary[:3000]}\n\n"
                f"Workflow: {workflow}\n\n"
                "Produce a structured implementation plan with:\n"
                "1. List of files to create/modify\n"
                "2. Implementation steps in order\n"
                "3. Test cases to write\n"
                "4. Potential risks"
            ),
            allowed_tools=["codebase_read", "write_plan", "codebase_search"],
            max_iterations=5,
        )
        task["agents"][-1]["status"] = architect_result["status"]
        plan = architect_result.get("final_text", "")

        # ── Phase 3: Implementer ──────────────────────────────────────────────
        impl_config = TOPOLOGY_REGISTRY.get(AgentRole.IMPLEMENTER)
        impl_prompt = impl_config.system_prompt_template.format(
            scar_tissue="No prior failures on this task type."
        ) if impl_config else _IMPLEMENTER_PROMPT

        implementer_id = f"implementer-{task_id[:8]}"
        task["agents"].append({"id": implementer_id, "role": "implementer", "status": "running"})

        impl_result = await executor.run(
            task_id=task_id,
            agent_id=implementer_id,
            agent_role="implementer",
            system_prompt=impl_prompt,
            model_tier=ModelTier.BALANCED,
            initial_message=(
                f"Implement the following plan:\n\n{plan}\n\n"
                f"Original task: {req.description}\n\n"
                "Write all necessary code. Run lint_check when done."
            ),
            allowed_tools=[
                "codebase_read", "codebase_write", "codebase_list", "codebase_search",
                "ast_parse", "git_branch", "git_commit", "git_diff",
                "lint_check", "typecheck",
            ],
            max_iterations=req.max_tokens // 4000,  # rough budget
        )
        task["agents"][-1]["status"] = impl_result["status"]

        # ── Phase 4: Tester ───────────────────────────────────────────────────
        tester_config = TOPOLOGY_REGISTRY.get(AgentRole.TESTER)
        tester_prompt = tester_config.system_prompt_template.format(
            scar_tissue="No prior failures on this task type."
        ) if tester_config else _TESTER_PROMPT

        tester_id = f"tester-{task_id[:8]}"
        task["agents"].append({"id": tester_id, "role": "tester", "status": "running"})

        tester_result = await executor.run(
            task_id=task_id,
            agent_id=tester_id,
            agent_role="tester",
            system_prompt=tester_prompt,
            model_tier=ModelTier.BALANCED,
            initial_message=(
                f"Write and run tests for:\n\n{plan}\n\n"
                "Run the test suite and report results."
            ),
            allowed_tools=["codebase_read", "codebase_write", "run_tests", "coverage_report", "git_commit"],
            max_iterations=10,
        )
        task["agents"][-1]["status"] = tester_result["status"]

        # ── Phase 5: Reviewer ─────────────────────────────────────────────────
        reviewer_config = TOPOLOGY_REGISTRY.get(AgentRole.REVIEWER)
        reviewer_prompt = reviewer_config.system_prompt_template.format(
            scar_tissue="No prior failures on this task type."
        ) if reviewer_config else _REVIEWER_PROMPT

        reviewer_id = f"reviewer-{task_id[:8]}"
        task["agents"].append({"id": reviewer_id, "role": "reviewer", "status": "running"})

        reviewer_result = await executor.run(
            task_id=task_id,
            agent_id=reviewer_id,
            agent_role="reviewer",
            system_prompt=reviewer_prompt,
            model_tier=ModelTier.STRONG,
            initial_message=(
                "Review all changes for:\n"
                "1. Security vulnerabilities\n"
                "2. API contract breaks\n"
                "3. Performance issues\n"
                "4. Test coverage gaps\n\n"
                "Use git_diff to see all changes. Provide APPROVED or REJECTED verdict."
            ),
            allowed_tools=["codebase_read", "git_diff", "security_scan", "typecheck"],
            max_iterations=5,
        )
        task["agents"][-1]["status"] = reviewer_result["status"]

        # Update task status
        all_done = all(
            a["status"] in ("done", "budget_exceeded")
            for a in task["agents"]
        )
        task["status"] = "complete" if all_done else "partial"

        cost = router.get_cost(task_id)
        task["cost_usd"] = cost.total_cost_usd

        await bus.publish(AgentEvent(
            event_type=EventType.TASK_COMPLETE,
            task_id=task_id,
            payload={
                "status": task["status"],
                "agent_count": len(task["agents"]),
                "cost_usd": round(cost.total_cost_usd, 4),
            },
        ))

    except Exception as e:
        logger.exception(f"[Orchestration] Task {task_id} failed: {e}")
        task["status"] = "failed"
        task["error"] = str(e)
        await bus.publish(AgentEvent(
            event_type=EventType.TASK_FAILED,
            task_id=task_id,
            payload={"error": str(e)},
        ))


# ── Fallback prompts (if topology registry missing entry) ─────────────────────

_EXPLORER_PROMPT = (
    "You are the Explorer Agent. Your job: map the codebase structure for the task.\n"
    "Use codebase_list to get file tree. Read key files. Report: tech stack, "
    "entry points, relevant existing code, patterns to follow."
)

_ARCHITECT_PROMPT = (
    "You are the Architect Agent. Decompose the task into a precise implementation plan.\n"
    "Output structured steps with file paths. Query the codebase before proposing new patterns."
)

_IMPLEMENTER_PROMPT = (
    "You are the Implementer Agent. Write production-quality code to implement the plan.\n"
    "Read existing files first. Follow existing patterns. Run lint_check before committing."
)

_TESTER_PROMPT = (
    "You are the Tester Agent. Write pytest tests for all new code.\n"
    "TDD: prefer writing tests that describe the contract. Run them. Report pass/fail."
)

_REVIEWER_PROMPT = (
    "You are the Reviewer Agent. Review for security, correctness, and test coverage.\n"
    "Check: no secrets in code, no injection vectors, no O(n²) algorithms, tests exist.\n"
    "Output: APPROVED or REJECTED with specific findings."
)
