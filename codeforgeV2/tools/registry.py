"""
CodeForgeV2 — Tool Registry
All tools available to agents. Each tool has:
  - Anthropic-compatible JSON schema (for tool_use)
  - Async execute() implementation
  - Risk level (read-only | write | destructive)
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Awaitable

logger = logging.getLogger(__name__)

ToolFn = Callable[[dict[str, Any]], Awaitable[Any]]


class ToolRegistry:
    """
    Central tool registry. Agents call tools by name through the executor,
    which checks the tool manifest before dispatching here.
    """

    def __init__(self):
        self._tools: dict[str, tuple[dict, ToolFn]] = {}

    def register(self, schema: dict, fn: ToolFn):
        """Register a tool with its Anthropic JSON schema and async implementation."""
        name = schema["name"]
        self._tools[name] = (schema, fn)
        logger.debug(f"[Tools] Registered: {name}")

    async def execute(self, name: str, inputs: dict[str, Any]) -> Any:
        if name not in self._tools:
            return {"error": f"Unknown tool: {name}"}
        _, fn = self._tools[name]
        return await fn(inputs)

    def all_definitions(self) -> list[dict]:
        return [schema for schema, _ in self._tools.values()]

    def __contains__(self, name: str) -> bool:
        return name in self._tools


def build_default_registry(workspace: str = ".") -> ToolRegistry:
    """
    Build the default registry with all built-in tools.
    workspace: root directory for file operations.
    """
    from .code_tools import register_code_tools
    from .exec_tools import register_exec_tools

    registry = ToolRegistry()
    register_code_tools(registry, workspace=workspace)
    register_exec_tools(registry, workspace=workspace)
    return registry
