"""
CodeForgeV2 — Rich Terminal CLI
The fastest way to interact with the orchestrator from your terminal.

Usage:
  codeforge run "build a REST API for user auth"
  codeforge run "fix failing tests in auth module" --workflow bug_repair
  codeforge status <task_id>
  codeforge watch <task_id>
  codeforge agents
  codeforge cost <task_id>
  codeforge serve
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import click
from rich import print as rprint
from rich.columns import Columns
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

console = Console()


# ── CLI Group ────────────────────────────────────────────────────────────────

@click.group()
@click.version_option("2.0.0", prog_name="codeforge")
def cli():
    """
    \b
    ╔═══════════════════════════════════╗
    ║   CodeForgeV2  ·  v2.0.0         ║
    ║   Autonomous Engineering Platform ║
    ╚═══════════════════════════════════╝

    Outperforms Replit, Cursor, Lovable, and Base44 through
    multi-agent orchestration with institutional memory.
    """


# ── `codeforge run` ───────────────────────────────────────────────────────────

@cli.command()
@click.argument("description")
@click.option("--workflow", "-w", default="auto",
              type=click.Choice(["auto", "greenfield", "bug_repair", "refactoring"]),
              help="Workflow type (default: auto-detect)")
@click.option("--workspace", "-d", default=".", help="Working directory for file ops")
@click.option("--max-tokens", "-m", default=100_000, help="Token budget per task")
@click.option("--priority", "-p", default=5, type=int, help="Task priority 1-10")
@click.option("--stream/--no-stream", default=True, help="Stream agent output live")
def run(description: str, workflow: str, workspace: str, max_tokens: int, priority: int, stream: bool):
    """Submit a task and watch it execute. Use quotes around the description."""
    asyncio.run(_run_task(description, workflow, workspace, max_tokens, priority, stream))


async def _run_task(description: str, workflow: str, workspace: str, max_tokens: int, priority: int, stream: bool):
    from codeforgeV2.core.config import get_settings
    from codeforgeV2.core.router import LLMRouter, ModelTier
    from codeforgeV2.core.executor import AgentExecutor
    from codeforgeV2.core.streaming import EventType, get_event_bus, AgentEvent
    from codeforgeV2.tools.registry import build_default_registry
    from codeforgeV2.api.server import _classify_workflow, _run_orchestration
    from pydantic import BaseModel

    settings = get_settings()
    if not settings.anthropic_api_key:
        console.print("[red]Error:[/red] ANTHROPIC_API_KEY not set. Add it to .env")
        sys.exit(1)

    import uuid
    task_id = str(uuid.uuid4())

    # Classify workflow
    actual_workflow = _classify_workflow(description) if workflow == "auto" else workflow

    console.print()
    console.print(Panel.fit(
        f"[bold cyan]Task:[/bold cyan] {description}\n"
        f"[bold]Workflow:[/bold] {actual_workflow}  "
        f"[bold]Workspace:[/bold] {workspace}  "
        f"[bold]Budget:[/bold] {max_tokens:,} tokens",
        title="[bold green]⚡ CodeForgeV2 — Starting[/bold green]",
        border_style="green",
    ))
    console.print()

    router = LLMRouter(api_key=settings.anthropic_api_key)
    bus = get_event_bus()
    tools = build_default_registry(workspace=workspace)
    executor = AgentExecutor(router=router, event_bus=bus, tool_registry=tools)

    _tasks_local: dict = {}
    _tasks_local[task_id] = {
        "task_id": task_id,
        "status": "running",
        "workflow": actual_workflow,
        "description": description,
        "agents": [],
        "cost_usd": 0.0,
        "started_at": asyncio.get_event_loop().time(),
    }

    class FakeReq:
        def __init__(self):
            self.description = description
            self.workflow = actual_workflow
            self.workspace = workspace
            self.max_tokens = max_tokens
            self.priority = priority
            self.context = {}

    req = FakeReq()

    # Subscribe to events before launching task
    q = bus.subscribe(task_id)

    # Launch orchestration
    import codeforgeV2.api.server as srv
    srv._tasks[task_id] = _tasks_local[task_id]
    orch_task = asyncio.create_task(
        _run_orchestration(task_id, req, actual_workflow, executor, router, bus, tools, settings)
    )

    # Display events
    if stream:
        await _display_event_stream(task_id, q, router)
    else:
        await orch_task

    # Final summary
    cost = router.get_cost(task_id)
    task = srv._tasks.get(task_id, {})

    console.print()
    _print_summary(task, cost)


async def _display_event_stream(task_id: str, q: asyncio.Queue, router):
    """Display live event stream with Rich formatting."""
    agent_spinners: dict[str, str] = {}
    start_time = time.time()

    role_colors = {
        "explorer": "blue",
        "architect": "cyan",
        "implementer": "green",
        "tester": "yellow",
        "reviewer": "magenta",
        "devops": "red",
        "sentry": "bright_red",
        "forensic": "orange3",
    }

    def role_color(role: str) -> str:
        return role_colors.get(role.lower(), "white")

    def fmt_agent(agent_id: str, role: str) -> str:
        color = role_color(role)
        return f"[{color}]{role.upper()}[/{color}]"

    from codeforgeV2.core.streaming import EventType

    try:
        while True:
            try:
                event = await asyncio.wait_for(q.get(), timeout=120.0)
            except TimeoutError:
                console.print("[yellow]Stream timeout — no events for 120s[/yellow]")
                break

            etype = event.event_type
            role = event.agent_role or ""
            agent = event.agent_id or ""
            payload = event.payload

            if etype == EventType.TASK_STARTED:
                elapsed = time.time() - start_time
                console.print(f"  [dim]{elapsed:.1f}s[/dim] [bold]Task started[/bold]")

            elif etype == EventType.AGENT_SPAWNED:
                console.print(
                    f"  [dim]{time.time()-start_time:.1f}s[/dim] "
                    f"[bold green]↑ SPAWN[/bold green] {fmt_agent(agent, role)} "
                    f"[dim](tier={payload.get('model_tier', '?')})[/dim]"
                )

            elif etype == EventType.AGENT_THINKING:
                iteration = payload.get("iteration", "?")
                console.print(
                    f"  [dim]{time.time()-start_time:.1f}s[/dim] "
                    f"  {fmt_agent(agent, role)} [dim]thinking… (iter {iteration})[/dim]"
                )

            elif etype == EventType.AGENT_TOOL_CALL:
                tool = payload.get("tool", "?")
                tool_input = payload.get("input", {})
                summary = _summarize_tool_call(tool, tool_input)
                console.print(
                    f"  [dim]{time.time()-start_time:.1f}s[/dim] "
                    f"  {fmt_agent(agent, role)} [yellow]→ {tool}[/yellow] {summary}"
                )

            elif etype == EventType.AGENT_TOOL_RESULT:
                tool = payload.get("tool", "?")
                out = str(payload.get("output", ""))[:120]
                passed = "✓" if "error" not in out.lower() else "✗"
                color = "green" if passed == "✓" else "red"
                console.print(
                    f"  [dim]{time.time()-start_time:.1f}s[/dim] "
                    f"  {fmt_agent(agent, role)} [{color}]{passed} {tool}[/{color}] [dim]{out}[/dim]"
                )

            elif etype == EventType.TEXT_DELTA:
                text = payload.get("text", "")
                if text.strip():
                    for line in text.splitlines()[:3]:
                        if line.strip():
                            console.print(
                                f"  [dim]{time.time()-start_time:.1f}s[/dim] "
                                f"  {fmt_agent(agent, role)} [dim]{line[:120]}[/dim]"
                            )

            elif etype == EventType.AGENT_DONE:
                console.print(
                    f"  [dim]{time.time()-start_time:.1f}s[/dim] "
                    f"[bold green]✓ DONE[/bold green] {fmt_agent(agent, role)}"
                )

            elif etype == EventType.AGENT_FAILED:
                err = payload.get("error", "")[:100]
                console.print(
                    f"  [dim]{time.time()-start_time:.1f}s[/dim] "
                    f"[bold red]✗ FAIL[/bold red] {fmt_agent(agent, role)} [red]{err}[/red]"
                )

            elif etype == EventType.COST_UPDATE:
                cost = payload.get("total_cost_usd", 0)
                console.print(
                    f"  [dim]{time.time()-start_time:.1f}s[/dim] "
                    f"  [dim]Cost: ${cost:.4f}[/dim]"
                )

            elif etype in (EventType.TASK_COMPLETE, EventType.TASK_FAILED):
                break

    except asyncio.CancelledError:
        pass


def _summarize_tool_call(tool: str, inp: dict) -> str:
    if tool == "codebase_read":
        return f"[dim]{inp.get('file_path', '')}[/dim]"
    elif tool == "codebase_write":
        return f"[dim]{inp.get('file_path', '')} ({len(inp.get('content',''))} bytes)[/dim]"
    elif tool == "run_tests":
        return f"[dim]{inp.get('path', 'tests/')}[/dim]"
    elif tool == "git_commit":
        return f"[dim]{inp.get('message', '')[:60]}[/dim]"
    elif tool == "codebase_search":
        return f"[dim]{inp.get('query', '')[:40]}[/dim]"
    return ""


def _print_summary(task: dict, cost):
    report = cost.report()
    agents = task.get("agents", [])

    table = Table(title="Agent Summary", show_header=True, header_style="bold cyan")
    table.add_column("Agent", style="cyan")
    table.add_column("Role", style="white")
    table.add_column("Status", style="green")
    for a in agents:
        status = a.get("status", "?")
        color = "green" if status == "done" else "red" if status == "failed" else "yellow"
        table.add_row(
            a.get("id", "")[:20],
            a.get("role", ""),
            f"[{color}]{status}[/{color}]",
        )

    console.print(table)
    console.print()
    console.print(Panel.fit(
        f"[bold]Status:[/bold] {task.get('status', '?')}\n"
        f"[bold]Agents run:[/bold] {len(agents)}\n"
        f"[bold]Total cost:[/bold] ${report.get('total_cost_usd', 0):.4f}\n"
        f"[bold]Elapsed:[/bold] {report.get('elapsed_seconds', 0):.1f}s\n"
        f"[bold]Models used:[/bold] {', '.join(report.get('models_used', {}).keys())}",
        title="[bold]Task Complete[/bold]",
        border_style="cyan",
    ))


# ── `codeforge serve` ─────────────────────────────────────────────────────────

@cli.command()
@click.option("--host", default="0.0.0.0", help="Bind host")
@click.option("--port", default=8000, help="Port number")
@click.option("--reload", is_flag=True, help="Auto-reload on code changes")
def serve(host: str, port: int, reload: bool):
    """Start the CodeForgeV2 API server."""
    try:
        import uvicorn
    except ImportError:
        console.print("[red]uvicorn not installed.[/red] Run: pip install uvicorn")
        sys.exit(1)

    console.print(Panel.fit(
        f"[bold green]⚡ CodeForgeV2 API Server[/bold green]\n"
        f"Listening on [cyan]http://{host}:{port}[/cyan]\n"
        f"Docs: [cyan]http://{host}:{port}/docs[/cyan]",
        border_style="green",
    ))

    uvicorn.run(
        "codeforgeV2.api.server:create_app",
        host=host,
        port=port,
        reload=reload,
        factory=True,
        log_level="info",
    )


# ── `codeforge agents` ────────────────────────────────────────────────────────

@cli.command()
def agents():
    """List all active agents across all tasks."""
    import httpx
    try:
        r = httpx.get("http://localhost:8000/v1/agents")
        data = r.json()
        agents_list = data.get("agents", [])

        if not agents_list:
            console.print("[dim]No active agents[/dim]")
            return

        table = Table(title="Active Agents", show_header=True, header_style="bold cyan")
        table.add_column("Agent ID")
        table.add_column("Role")
        table.add_column("Task")
        table.add_column("Status")

        for a in agents_list:
            table.add_row(
                a.get("id", "")[:20],
                a.get("role", ""),
                a.get("task_id", "")[:8],
                a.get("status", "?"),
            )
        console.print(table)
    except Exception as e:
        console.print(f"[red]Cannot connect to API server: {e}[/red]")
        console.print("[dim]Start with: codeforge serve[/dim]")


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    cli()


if __name__ == "__main__":
    main()
