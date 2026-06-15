"""
CodeForgeV2 — Execution Tools
Run tests, linters, type checkers, and security scanners. Read-only ops.
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def register_exec_tools(registry, workspace: str = "."):
    root = Path(workspace).resolve()

    def _run(cmd: list[str], timeout: int = 120) -> dict:
        try:
            result = subprocess.run(
                cmd,
                capture_output=True, text=True,
                cwd=str(root), timeout=timeout
            )
            return {
                "returncode": result.returncode,
                "stdout": result.stdout[-4000:] if len(result.stdout) > 4000 else result.stdout,
                "stderr": result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr,
                "passed": result.returncode == 0,
            }
        except subprocess.TimeoutExpired:
            return {"error": "Command timed out", "passed": False}
        except FileNotFoundError as e:
            return {"error": f"Command not found: {e}", "passed": False}

    # ── run_tests ─────────────────────────────────────────────────────────────

    async def run_tests(inputs: dict[str, Any]) -> dict:
        path = inputs.get("path", "tests/")
        flags = inputs.get("flags", ["-v", "--tb=short"])
        cmd = ["python", "-m", "pytest", path] + flags
        result = _run(cmd, timeout=300)
        # Parse test counts from output
        stdout = result.get("stdout", "")
        summary = next(
            (line for line in stdout.splitlines() if "passed" in line or "failed" in line or "error" in line),
            ""
        )
        result["summary"] = summary
        return result

    registry.register(
        {
            "name": "run_tests",
            "description": "Run the pytest test suite. Returns pass/fail with output.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Test path or file", "default": "tests/"},
                    "flags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Extra pytest flags",
                        "default": ["-v", "--tb=short"],
                    },
                },
            },
        },
        run_tests,
    )

    # ── coverage_report ───────────────────────────────────────────────────────

    async def coverage_report(inputs: dict[str, Any]) -> dict:
        source = inputs.get("source", "codeforgeV2")
        cmd = [
            "python", "-m", "pytest", "tests/",
            f"--cov={source}", "--cov-report=term-missing", "-q",
        ]
        result = _run(cmd, timeout=300)
        # Extract coverage % from output
        stdout = result.get("stdout", "")
        total_line = next((l for l in stdout.splitlines() if "TOTAL" in l), "")
        result["coverage_line"] = total_line
        return result

    registry.register(
        {
            "name": "coverage_report",
            "description": "Run tests with coverage and return coverage percentage.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Source package to measure", "default": "codeforgeV2"},
                },
            },
        },
        coverage_report,
    )

    # ── lint_check ────────────────────────────────────────────────────────────

    async def lint_check(inputs: dict[str, Any]) -> dict:
        path = inputs.get("path", ".")
        fix = inputs.get("fix", False)
        cmd = ["python", "-m", "ruff", "check", path]
        if fix:
            cmd.append("--fix")
        result = _run(cmd, timeout=60)
        lines = result.get("stdout", "").splitlines()
        result["issue_count"] = len([l for l in lines if ": " in l and "error" in l.lower()])
        return result

    registry.register(
        {
            "name": "lint_check",
            "description": "Run ruff linter. Optionally auto-fix issues.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to lint", "default": "."},
                    "fix": {"type": "boolean", "description": "Auto-fix issues", "default": False},
                },
            },
        },
        lint_check,
    )

    # ── typecheck ─────────────────────────────────────────────────────────────

    async def typecheck(inputs: dict[str, Any]) -> dict:
        path = inputs.get("path", "codeforgeV2/")
        result = _run(["python", "-m", "mypy", path, "--ignore-missing-imports"], timeout=120)
        lines = result.get("stdout", "").splitlines()
        errors = [l for l in lines if ": error:" in l]
        result["error_count"] = len(errors)
        result["errors"] = errors[:20]
        return result

    registry.register(
        {
            "name": "typecheck",
            "description": "Run mypy type checker and return any type errors.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to type-check", "default": "codeforgeV2/"},
                },
            },
        },
        typecheck,
    )

    # ── security_scan ─────────────────────────────────────────────────────────

    async def security_scan(inputs: dict[str, Any]) -> dict:
        path = inputs.get("path", "codeforgeV2/")
        result = _run(["python", "-m", "bandit", "-r", path, "-f", "json"], timeout=120)
        import json as _json
        try:
            data = _json.loads(result.get("stdout", "{}"))
            high = [r for r in data.get("results", []) if r.get("issue_severity") == "HIGH"]
            medium = [r for r in data.get("results", []) if r.get("issue_severity") == "MEDIUM"]
            return {
                "passed": len(high) == 0,
                "high_severity": len(high),
                "medium_severity": len(medium),
                "issues": high[:10],
            }
        except Exception:
            return result

    registry.register(
        {
            "name": "security_scan",
            "description": "Run bandit SAST security scanner on Python code.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to scan", "default": "codeforgeV2/"},
                },
            },
        },
        security_scan,
    )

    # ── shell_run ─────────────────────────────────────────────────────────────
    # Only available to DevOps + Sentry agents via tool manifest enforcement.

    async def shell_run(inputs: dict[str, Any]) -> dict:
        command = inputs["command"]
        # Block obviously dangerous commands
        blocked = ["rm -rf", "DROP TABLE", ":(){:|:&};:", "mkfs", "dd if="]
        for b in blocked:
            if b in command:
                return {"error": f"Blocked dangerous command pattern: {b}", "passed": False}

        result = _run(["bash", "-c", command], timeout=inputs.get("timeout", 60))
        return result

    registry.register(
        {
            "name": "shell_run",
            "description": "Run a shell command in the workspace. Blocked for destructive patterns.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 60},
                },
                "required": ["command"],
            },
        },
        shell_run,
    )
