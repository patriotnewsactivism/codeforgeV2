"""
CodeForgeV2 — Code Manipulation Tools
Read/write files, parse AST, git operations, codebase search.
"""
from __future__ import annotations

import ast
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def register_code_tools(registry, workspace: str = "."):
    root = Path(workspace).resolve()

    def _safe_path(rel: str) -> Path:
        """Resolve path safely within workspace root."""
        candidate = (root / rel).resolve()
        if not str(candidate).startswith(str(root)):
            raise PermissionError(f"Path traversal blocked: {rel}")
        return candidate

    # ── codebase_read ─────────────────────────────────────────────────────────

    async def codebase_read(inputs: dict[str, Any]) -> dict:
        file_path = inputs["file_path"]
        offset = inputs.get("offset", 0)
        limit = inputs.get("limit", 500)
        try:
            path = _safe_path(file_path)
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            sliced = lines[offset: offset + limit]
            return {
                "content": "\n".join(
                    f"{offset + i + 1}: {line}" for i, line in enumerate(sliced)
                ),
                "total_lines": len(lines),
                "file_path": str(path.relative_to(root)),
            }
        except FileNotFoundError:
            return {"error": f"File not found: {file_path}"}
        except Exception as e:
            return {"error": str(e)}

    registry.register(
        {
            "name": "codebase_read",
            "description": "Read a file from the workspace. Returns line-numbered content.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Relative path to file"},
                    "offset": {"type": "integer", "description": "Start line (0-indexed)", "default": 0},
                    "limit": {"type": "integer", "description": "Max lines to return", "default": 500},
                },
                "required": ["file_path"],
            },
        },
        codebase_read,
    )

    # ── codebase_write ────────────────────────────────────────────────────────

    async def codebase_write(inputs: dict[str, Any]) -> dict:
        file_path = inputs["file_path"]
        content = inputs["content"]
        try:
            path = _safe_path(file_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return {"success": True, "file_path": str(path.relative_to(root)), "bytes": len(content)}
        except Exception as e:
            return {"error": str(e)}

    registry.register(
        {
            "name": "codebase_write",
            "description": "Write or overwrite a file in the workspace.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Relative path to file"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["file_path", "content"],
            },
        },
        codebase_write,
    )

    # ── codebase_list ─────────────────────────────────────────────────────────

    async def codebase_list(inputs: dict[str, Any]) -> dict:
        directory = inputs.get("directory", ".")
        pattern = inputs.get("pattern", "**/*")
        try:
            dir_path = _safe_path(directory)
            files = [
                str(p.relative_to(root))
                for p in dir_path.glob(pattern)
                if p.is_file() and ".git" not in p.parts
            ]
            return {"files": sorted(files)[:200], "count": len(files)}
        except Exception as e:
            return {"error": str(e)}

    registry.register(
        {
            "name": "codebase_list",
            "description": "List files in the workspace matching a glob pattern.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "Directory to list", "default": "."},
                    "pattern": {"type": "string", "description": "Glob pattern", "default": "**/*"},
                },
            },
        },
        codebase_list,
    )

    # ── codebase_search ───────────────────────────────────────────────────────

    async def codebase_search(inputs: dict[str, Any]) -> dict:
        query = inputs["query"]
        file_pattern = inputs.get("file_pattern", "**/*.py")
        try:
            result = subprocess.run(
                ["grep", "-rn", "--include", file_pattern.lstrip("**/"), query, str(root)],
                capture_output=True, text=True, timeout=15
            )
            lines = result.stdout.strip().splitlines()
            return {
                "matches": [
                    {
                        "file": m.split(":", 1)[0].replace(str(root) + "/", ""),
                        "line": m.split(":", 2)[1] if ":" in m else "",
                        "content": m.split(":", 2)[2] if m.count(":") >= 2 else m,
                    }
                    for m in lines[:100]
                ],
                "total_matches": len(lines),
            }
        except Exception as e:
            return {"error": str(e)}

    registry.register(
        {
            "name": "codebase_search",
            "description": "Search for a string/pattern in the codebase. Returns file:line:content matches.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query (grep pattern)"},
                    "file_pattern": {"type": "string", "description": "File glob pattern", "default": "**/*.py"},
                },
                "required": ["query"],
            },
        },
        codebase_search,
    )

    # ── ast_parse ─────────────────────────────────────────────────────────────

    async def ast_parse(inputs: dict[str, Any]) -> dict:
        file_path = inputs["file_path"]
        try:
            path = _safe_path(file_path)
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            nodes = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    nodes.append({
                        "type": "function",
                        "name": node.name,
                        "line": node.lineno,
                        "args": [a.arg for a in node.args.args],
                        "docstring": ast.get_docstring(node) or "",
                    })
                elif isinstance(node, ast.ClassDef):
                    nodes.append({
                        "type": "class",
                        "name": node.name,
                        "line": node.lineno,
                        "bases": [getattr(b, "id", str(b)) for b in node.bases],
                        "docstring": ast.get_docstring(node) or "",
                    })
            return {"file": file_path, "nodes": nodes, "node_count": len(nodes)}
        except SyntaxError as e:
            return {"error": f"Syntax error: {e}"}
        except Exception as e:
            return {"error": str(e)}

    registry.register(
        {
            "name": "ast_parse",
            "description": "Parse a Python file and extract functions, classes, and their signatures.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Relative path to Python file"},
                },
                "required": ["file_path"],
            },
        },
        ast_parse,
    )

    # ── git_branch ────────────────────────────────────────────────────────────

    async def git_branch(inputs: dict[str, Any]) -> dict:
        branch_name = inputs["branch_name"]
        try:
            result = subprocess.run(
                ["git", "checkout", "-b", branch_name],
                capture_output=True, text=True, cwd=str(root)
            )
            if result.returncode != 0:
                # Try switching to existing branch
                result2 = subprocess.run(
                    ["git", "checkout", branch_name],
                    capture_output=True, text=True, cwd=str(root)
                )
                return {"branch": branch_name, "created": False, "output": result2.stdout or result2.stderr}
            return {"branch": branch_name, "created": True, "output": result.stdout}
        except Exception as e:
            return {"error": str(e)}

    registry.register(
        {
            "name": "git_branch",
            "description": "Create or switch to a git branch.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "branch_name": {"type": "string", "description": "Branch name to create or switch to"},
                },
                "required": ["branch_name"],
            },
        },
        git_branch,
    )

    # ── git_commit ────────────────────────────────────────────────────────────

    async def git_commit(inputs: dict[str, Any]) -> dict:
        message = inputs["message"]
        files = inputs.get("files", [])
        try:
            if files:
                subprocess.run(["git", "add"] + files, cwd=str(root), check=True)
            else:
                subprocess.run(["git", "add", "-A"], cwd=str(root), check=True)

            result = subprocess.run(
                ["git", "commit", "-m", message],
                capture_output=True, text=True, cwd=str(root)
            )
            if result.returncode != 0:
                return {"error": result.stderr, "stdout": result.stdout}
            return {"success": True, "output": result.stdout.strip()}
        except Exception as e:
            return {"error": str(e)}

    registry.register(
        {
            "name": "git_commit",
            "description": "Stage and commit changes to the current git branch.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "Commit message"},
                    "files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Files to stage. Empty = stage all changes.",
                    },
                },
                "required": ["message"],
            },
        },
        git_commit,
    )

    # ── git_diff ──────────────────────────────────────────────────────────────

    async def git_diff(inputs: dict[str, Any]) -> dict:
        base = inputs.get("base", "HEAD")
        try:
            result = subprocess.run(
                ["git", "diff", base],
                capture_output=True, text=True, cwd=str(root)
            )
            diff = result.stdout
            return {"diff": diff[:8000], "truncated": len(diff) > 8000}
        except Exception as e:
            return {"error": str(e)}

    registry.register(
        {
            "name": "git_diff",
            "description": "Show current git diff against a base ref.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "base": {"type": "string", "description": "Base ref to diff against", "default": "HEAD"},
                },
            },
        },
        git_diff,
    )

    # ── write_plan ────────────────────────────────────────────────────────────

    async def write_plan(inputs: dict[str, Any]) -> dict:
        plan_content = inputs["plan"]
        plan_path = ".codeforge/plans/" + inputs.get("filename", "plan.md")
        try:
            path = _safe_path(plan_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(plan_content, encoding="utf-8")
            return {"success": True, "plan_path": plan_path}
        except Exception as e:
            return {"error": str(e)}

    registry.register(
        {
            "name": "write_plan",
            "description": "Write a structured implementation plan to .codeforge/plans/.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "plan": {"type": "string", "description": "Plan content in Markdown"},
                    "filename": {"type": "string", "description": "Plan filename", "default": "plan.md"},
                },
                "required": ["plan"],
            },
        },
        write_plan,
    )
