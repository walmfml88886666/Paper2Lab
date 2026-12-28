"""Ensure package, module, and plugin manifest versions remain synchronized."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import paper2lab

ROOT = Path(__file__).resolve().parents[1]


def test_versions_are_synchronized() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    plugin = json.loads((ROOT / "antigravity-plugin" / "plugin.json").read_text(encoding="utf-8"))
    expected = pyproject["project"]["version"]
    assert paper2lab.__version__ == expected
    assert plugin["version"] == expected
