"""Multi-host MCP config exporter: Codex CLI / ChatGPT Developer Mode / DeepSeek Harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def generate_multi_host_configs(project_root: Path, output_dir: Path, http_port: int = 8765) -> dict[str, Path]:
    """Export integration templates for Codex CLI, ChatGPT Developer Mode, and DeepSeek Harness."""
    output_dir.mkdir(parents=True, exist_ok=True)
    mcp_bin = project_root / ".venv" / "bin" / "paper2lab-mcp"

    codex_toml = output_dir / "codex_mcp_snippet.toml"
    codex_toml.write_text(
        f'''# Append to ~/.codex/config.toml to share the Paper2Lab MCP server with OpenAI Codex CLI
[mcp_servers.paper2lab]
command = "{mcp_bin}"
args = []

[mcp_servers.paper2lab.env]
PYTHONUNBUFFERED = "1"
''',
        encoding="utf-8",
    )

    chatgpt_cfg = output_dir / "chatgpt_developer_mode.json"
    chatgpt_cfg.write_text(
        json.dumps(
            {
                "name": "Paper2Lab",
                "transport": "streamable_http",
                "endpoint_example": f"https://<your-secure-tunnel>/mcp",
                "local_bind": f"http://127.0.0.1:{http_port}/mcp",
                "notes": "Expose the local Streamable HTTP MCP server via a secure tunnel so ChatGPT shares the same ledger.db.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    dsh_cfg = output_dir / "deepseek_harness_plugin.json"
    dsh_cfg.write_text(
        json.dumps(
            {
                "plugin": "paper2lab",
                "runtime": "cordis-mcp",
                "stdio_command": str(mcp_bin),
                "prefix_cache_zones": ["zone1_static", "zone2_deferred_tools", "zone3_semi_static", "zone4_dynamic"],
                "shared_ledger": str(project_root / "data" / "ledger.db"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "codex": codex_toml,
        "chatgpt": chatgpt_cfg,
        "deepseek_harness": dsh_cfg,
    }
