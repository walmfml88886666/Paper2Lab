"""MCP server tool registration, stdio handshake, and Antigravity plugin builder tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from paper2lab.adapters.antigravity_plugin import generate_antigravity_plugin
from paper2lab.adapters.mcp_server import mcp


@pytest.mark.asyncio
async def test_mcp_server_lists_all_tools_over_stdio():
    project_root = Path(__file__).resolve().parents[1]
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "paper2lab.adapters.mcp_server"],
        env={"PYTHONPATH": str(project_root / "src"), "PYTHONUNBUFFERED": "1"},
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_res = await session.list_tools()
            names = {t.name for t in tools_res.tools}
            assert {
                "inspect_paper_sources",
                "build_bilingual_lesson",
                "execute_repro_experiment",
                "audit_experiment_consistency",
                "render_and_probe_manim",
                "render_and_probe_threejs",
                "run_full_paper2lab_pipeline",
                "consolidate_memory_auto_dream",
            }.issubset(names)


def test_generate_antigravity_plugin_structure(tmp_path: Path):
    project_root = Path(__file__).resolve().parents[1]
    out_dir = generate_antigravity_plugin(tmp_path / "paper2lab", project_root)
    assert (out_dir / "plugin.json").exists()
    assert (out_dir / "mcp_config.json").exists()
    assert (out_dir / "skills" / "paper2lab" / "SKILL.md").exists()
    assert (out_dir / "agents" / "paper2lab-verifier.md").exists()
    assert (out_dir / "rules" / "AGENTS.md").exists()
    cfg = json.loads((out_dir / "mcp_config.json").read_text(encoding="utf-8"))
    assert "paper2lab" in cfg["mcpServers"]
