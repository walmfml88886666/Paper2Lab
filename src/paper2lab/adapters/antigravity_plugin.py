"""Build the installed plugin from the same files reviewed in source control."""
import json
from pathlib import Path


def generate_antigravity_plugin(plugin_dir: Path, project_root: Path) -> Path:
    template = project_root / "antigravity-plugin"
    for rel in ("plugin.json", "assets/logo.svg", "skills/paper2lab/SKILL.md",
                "agents/paper2lab-verifier.md", "rules/AGENTS.md"):
        dest = plugin_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((template / rel).read_bytes())
    config = json.loads((template / "mcp_config.json").read_text(encoding="utf-8"))
    config["mcpServers"]["paper2lab"]["command"] = str(
        project_root.resolve() / ".venv/bin/paper2lab-mcp"
    )
    (plugin_dir / "mcp_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return plugin_dir
