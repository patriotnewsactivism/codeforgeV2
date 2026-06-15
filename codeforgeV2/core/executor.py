"""
CodeForgeV2 — Agent Executor
The agentic loop that drives each agent: LLM → tool_use → LLM → ... until done.
Emits structured events so the API and CLI can stream live progress.
"""
from __future__ import annotations

import asyncio
import json
import logging
import traceback
from typing import Any

from .router import LLMRouter, ModelTier
from .streaming import AgentEvent, EventBus, EventType

logger = logging.getLogger(__name__)


class AgentExecutor:
    """
    Drives a single agent through its agentic loop.

    Flow:
      1. Construct initial messages (system prompt + task)
      2. Call LLM
      3. If stop_reason == "tool_use": execute tools, append results, goto 2
      4. If stop_reason == "end_turn" or budget exceeded: emit done
      5. Emit events to EventBus at every step (streamed to API + CLI)
    """

    MAX_TOOL_ROUNDS = 20

    def __init__(
        self,
        router: LLMRouter,
        event_bus: EventBus,
        tool_registry: "ToolRegistry",  # noqa: F821
    ):
        self.router = router
        self.bus = event_bus
        self.tools = tool_registry

    async def run(
        self,
        task_id: str,
        agent_id: str,
        agent_role: str,
        system_prompt: str,
        model_tier: ModelTier,
        initial_message: str,
        allowed_tools: list[str] | None = None,
        max_iterations: int = 15,
        max_tokens: int = 8192,
    ) -> dict[str, Any]:
        """
        Run the agent to completion. Returns final result dict.
        All activity is streamed via the EventBus.
        """
        await self.bus.publish(AgentEvent(
            event_type=EventType.AGENT_SPAWNED,
            task_id=task_id,
            agent_id=agent_id,
            agent_role=agent_role,
            payload={"model_tier": model_tier.value, "max_iterations": max_iterations},
        ))

        messages: list[dict] = [{"role": "user", "content": initial_message}]
        tool_defs = self._get_tool_definitions(allowed_tools)
        result: dict[str, Any] = {"status": "pending", "artifacts": {}}

        for iteration in range(max_iterations):
            # Emit thinking event
            await self.bus.publish(AgentEvent(
                event_type=EventType.AGENT_THINKING,
                task_id=task_id,
                agent_id=agent_id,
                agent_role=agent_role,
                payload={"iteration": iteration + 1, "message_count": len(messages)},
            ))

            try:
                response = await self.router.complete(
                    task_id=task_id,
                    tier=model_tier,
                    messages=messages,
                    system=system_prompt,
                    tools=tool_defs if tool_defs else None,
                    max_tokens=max_tokens,
                )
            except Exception as e:
                await self._emit_failure(task_id, agent_id, agent_role, str(e))
                result["status"] = "failed"
                result["error"] = str(e)
                return result

            # Append assistant response to message history
            messages.append({"role": "assistant", "content": response.content})

            # Stream text blocks to EventBus
            for block in response.content:
                if hasattr(block, "text"):
                    await self.bus.publish(AgentEvent(
                        event_type=EventType.TEXT_DELTA,
                        task_id=task_id,
                        agent_id=agent_id,
                        agent_role=agent_role,
                        payload={"text": block.text},
                    ))

            if response.stop_reason == "end_turn":
                result["status"] = "done"
                result["final_text"] = self._extract_text(response.content)
                break

            if response.stop_reason == "tool_use":
                tool_results = await self._execute_tool_calls(
                    task_id, agent_id, agent_role,
                    response.content, allowed_tools
                )
                messages.append({"role": "user", "content": tool_results})

                # Check for terminal signals from tools
                for tr in tool_results:
                    if isinstance(tr, dict) and tr.get("type") == "tool_result":
                        content = tr.get("content", "")
                        if isinstance(content, str) and "__DONE__" in content:
                            result["status"] = "done"
                            result["final_text"] = content.replace("__DONE__", "").strip()
                            break
                if result["status"] == "done":
                    break
            else:
                # Unexpected stop reason
                result["status"] = "done"
                result["final_text"] = self._extract_text(response.content)
                break
        else:
            result["status"] = "budget_exceeded"

        await self.bus.publish(AgentEvent(
            event_type=EventType.AGENT_DONE if result["status"] == "done" else EventType.AGENT_FAILED,
            task_id=task_id,
            agent_id=agent_id,
            agent_role=agent_role,
            payload=result,
        ))

        cost = self.router.get_cost(task_id)
        await self.bus.publish(AgentEvent(
            event_type=EventType.COST_UPDATE,
            task_id=task_id,
            agent_id=agent_id,
            agent_role=agent_role,
            payload=cost.report(),
        ))

        return result

    async def _execute_tool_calls(
        self,
        task_id: str,
        agent_id: str,
        agent_role: str,
        content_blocks: list,
        allowed_tools: list[str] | None,
    ) -> list[dict]:
        results = []
        for block in content_blocks:
            if not hasattr(block, "type") or block.type != "tool_use":
                continue

            tool_name = block.name
            tool_input = block.input
            tool_use_id = block.id

            # Governance: check if tool is allowed for this agent
            if allowed_tools is not None and tool_name not in allowed_tools and "*" not in allowed_tools:
                tool_output = {
                    "error": f"Tool '{tool_name}' is not in this agent's allowed tool list."
                }
            else:
                await self.bus.publish(AgentEvent(
                    event_type=EventType.AGENT_TOOL_CALL,
                    task_id=task_id,
                    agent_id=agent_id,
                    agent_role=agent_role,
                    payload={"tool": tool_name, "input": tool_input},
                ))

                try:
                    tool_output = await self.tools.execute(tool_name, tool_input)
                except Exception as e:
                    logger.warning(f"[Executor] Tool {tool_name} failed: {e}")
                    tool_output = {"error": str(e), "traceback": traceback.format_exc()[-500:]}

            await self.bus.publish(AgentEvent(
                event_type=EventType.AGENT_TOOL_RESULT,
                task_id=task_id,
                agent_id=agent_id,
                agent_role=agent_role,
                payload={"tool": tool_name, "output": str(tool_output)[:1000]},
            ))

            results.append({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": json.dumps(tool_output) if not isinstance(tool_output, str) else tool_output,
            })

        return results

    def _get_tool_definitions(self, allowed_tools: list[str] | None) -> list[dict]:
        if allowed_tools is None:
            return self.tools.all_definitions()
        return [d for d in self.tools.all_definitions() if d["name"] in allowed_tools]

    def _extract_text(self, content_blocks: list) -> str:
        return " ".join(b.text for b in content_blocks if hasattr(b, "text"))

    async def _emit_failure(self, task_id: str, agent_id: str, role: str, error: str):
        await self.bus.publish(AgentEvent(
            event_type=EventType.AGENT_FAILED,
            task_id=task_id,
            agent_id=agent_id,
            agent_role=role,
            payload={"error": error},
        ))
