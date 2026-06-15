"""Tests for code and exec tools."""
from __future__ import annotations

import pytest
from pathlib import Path


@pytest.fixture
def registry(tmp_path):
    from codeforgeV2.tools.registry import build_default_registry
    return build_default_registry(workspace=str(tmp_path))


@pytest.fixture
def sample_file(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text("def add(a, b):\n    return a + b\n\nclass Calc:\n    pass\n")
    return f


# ── codebase_read ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_codebase_read(registry, sample_file, tmp_path):
    result = await registry.execute("codebase_read", {"file_path": "sample.py"})
    assert "1:" in result["content"]
    assert "add" in result["content"]
    assert result["total_lines"] == 5


@pytest.mark.asyncio
async def test_codebase_read_offset(registry, sample_file):
    result = await registry.execute("codebase_read", {"file_path": "sample.py", "offset": 2, "limit": 2})
    assert "3:" in result["content"]
    assert "4:" in result["content"]


@pytest.mark.asyncio
async def test_codebase_read_missing_file(registry):
    result = await registry.execute("codebase_read", {"file_path": "nonexistent.py"})
    assert "error" in result


@pytest.mark.asyncio
async def test_codebase_read_path_traversal_blocked(registry):
    result = await registry.execute("codebase_read", {"file_path": "../../../etc/passwd"})
    assert "error" in result


# ── codebase_write ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_codebase_write(registry, tmp_path):
    result = await registry.execute("codebase_write", {
        "file_path": "new_file.py",
        "content": "x = 42\n"
    })
    assert result["success"] is True
    assert (tmp_path / "new_file.py").read_text() == "x = 42\n"


@pytest.mark.asyncio
async def test_codebase_write_creates_directories(registry, tmp_path):
    result = await registry.execute("codebase_write", {
        "file_path": "subdir/nested/file.py",
        "content": "# new\n"
    })
    assert result["success"] is True
    assert (tmp_path / "subdir" / "nested" / "file.py").exists()


@pytest.mark.asyncio
async def test_codebase_write_path_traversal_blocked(registry):
    result = await registry.execute("codebase_write", {
        "file_path": "../../../tmp/evil.py",
        "content": "evil"
    })
    assert "error" in result


# ── codebase_list ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_codebase_list(registry, sample_file):
    result = await registry.execute("codebase_list", {})
    assert "files" in result
    assert any("sample.py" in f for f in result["files"])


# ── ast_parse ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_ast_parse(registry, sample_file):
    result = await registry.execute("ast_parse", {"file_path": "sample.py"})
    assert "nodes" in result
    names = [n["name"] for n in result["nodes"]]
    assert "add" in names
    assert "Calc" in names


@pytest.mark.asyncio
async def test_ast_parse_syntax_error(registry, tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("def broken(\n")
    result = await registry.execute("ast_parse", {"file_path": "bad.py"})
    assert "error" in result


# ── lint_check ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_lint_check_runs(registry, sample_file):
    result = await registry.execute("lint_check", {"path": "sample.py"})
    # Should return a returncode even if ruff isn't installed (it'll fail gracefully)
    assert "passed" in result or "error" in result


# ── shell_run blocks dangerous commands ────────────────────────────────────────

@pytest.mark.asyncio
async def test_shell_run_blocks_rm_rf(registry):
    result = await registry.execute("shell_run", {"command": "rm -rf /"})
    assert "error" in result or result.get("passed") is False


@pytest.mark.asyncio
async def test_shell_run_allows_safe_commands(registry):
    result = await registry.execute("shell_run", {"command": "echo hello"})
    assert result.get("returncode") == 0
    assert "hello" in result.get("stdout", "")


# ── Tool registry ──────────────────────────────────────────────────────────────

def test_registry_contains_all_tools(registry):
    expected = [
        "codebase_read", "codebase_write", "codebase_list", "codebase_search",
        "ast_parse", "git_branch", "git_commit", "git_diff", "write_plan",
        "run_tests", "coverage_report", "lint_check", "typecheck",
        "security_scan", "shell_run",
    ]
    for tool in expected:
        assert tool in registry, f"Missing tool: {tool}"


def test_registry_all_definitions_have_schemas(registry):
    defs = registry.all_definitions()
    for d in defs:
        assert "name" in d
        assert "description" in d
        assert "input_schema" in d
