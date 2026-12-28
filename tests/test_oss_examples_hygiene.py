"""Verify portable quickstart example runs cleanly and public files stay sanitized."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
_CJK = re.compile(r"[\u4e00-\u9fff]")
_PRIVATE = re.compile(r"(?:/home/|/Users/|/media/)[A-Za-z0-9._-]{3,}/|\b192\.168\.\d+\.\d+\b")


def test_quickstart_ledger_demo_runs() -> None:
    demo = ROOT / "examples" / "quickstart_ledger_demo.py"
    proc = subprocess.run([sys.executable, str(demo)], capture_output=True, text=True, check=True)
    assert "consistent=True" in proc.stdout
    assert "consistent=False" in proc.stdout
    assert "accepted=False" in proc.stdout
    assert "converging=True" in proc.stdout


def test_public_files_contain_no_cjk_or_private_paths() -> None:
    for sub in ("src", "tests", "examples", "antigravity-plugin"):
        base = ROOT / sub
        for path in base.rglob("*"):
            if path.resolve() == SELF:
                continue
            if path.is_file() and path.suffix in {".py", ".md", ".json", ".toml", ".html", ".svg", ".txt"}:
                text = path.read_text(encoding="utf-8")
                assert not _CJK.search(text), f"Unexpected CJK character in {path.relative_to(ROOT)}"
                assert not _PRIVATE.search(text), f"Unexpected local host path/IP in {path.relative_to(ROOT)}"
