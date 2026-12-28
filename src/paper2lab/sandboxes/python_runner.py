"""Isolated Python experiment sandbox with timeout enforcement, snapshot inspection, and log compaction."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from paper2lab.core.context import compact_log


def run_python_experiment(
    script_path: Path,
    workspace_dir: Path,
    logs_dir: Path,
    run_id: str,
    timeout_seconds: int = 120,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Execute an experiment script inside a controlled workspace, compact logs, and collect JSON/NPZ artifacts."""
    py = python_executable or sys.executable
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("OMP_NUM_THREADS", "2")
    if "PYTHONPATH" in env:
        cleaned = [p for p in env["PYTHONPATH"].split(os.pathsep) if p and not p.startswith("/opt/ros")]
        if cleaned:
            env["PYTHONPATH"] = os.pathsep.join(cleaned)
        else:
            env.pop("PYTHONPATH", None)

    try:
        proc = subprocess.run(
            [py, str(script_path)],
            cwd=str(workspace_dir),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
        )
        exit_code = proc.returncode
        combined = f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
    except subprocess.TimeoutExpired as exc:
        exit_code = 124
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        combined = f"[TIMEOUT after {timeout_seconds}s]\n--- STDOUT ---\n{out}\n--- STDERR ---\n{err}"

    compacted = compact_log(
        raw_output=combined,
        logs_dir=logs_dir,
        run_id=run_id,
        step_name=f"py_{script_path.stem}",
        exit_code=exit_code,
    )

    metrics_file = workspace_dir / "metrics.json"
    metrics: dict[str, float] = {}
    has_nan = "nan" in combined.lower() and "nan=" not in combined.lower()
    if metrics_file.exists():
        try:
            loaded = json.loads(metrics_file.read_text(encoding="utf-8"))
            metrics = {k: float(v) for k, v in loaded.items() if isinstance(v, (int, float))}
            if any(v != v for v in metrics.values()):  # NaN check
                has_nan = True
        except Exception:
            pass

    npz_files = sorted(str(p) for p in workspace_dir.glob("*.npz"))
    return {
        **compacted,
        "metrics": metrics,
        "npz_files": npz_files,
        "has_nan": has_nan,
        "passed": exit_code == 0 and not has_nan,
    }
