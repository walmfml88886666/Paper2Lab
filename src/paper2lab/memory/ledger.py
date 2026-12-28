"""SQLite Experiment Ledger binding run_id, git commit, config snapshot, and GT-EIR numeric audits."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ExperimentLedger:
    """Persistent scientific experiment ledger supporting numeric provenance and claim audits."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiment_runs (
                    run_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    git_commit TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    data_uri TEXT NOT NULL,
                    ledger_hash TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS gt_eir_contracts (
                    task_id TEXT PRIMARY KEY,
                    contract_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def compute_ledger_hash(metrics: dict[str, Any], data_uri: str) -> str:
        payload = json.dumps({"metrics": metrics, "data_uri": data_uri}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def record_run(
        self,
        run_id: str,
        task_id: str,
        source_type: str,
        git_commit: str,
        config: dict[str, Any],
        metrics: dict[str, float],
        data_uri: str,
        verified: bool = True,
    ) -> str:
        # Bind small local replay files before another experiment can replace them.
        path = Path(data_uri)
        if (path.suffix == ".npz" and path.is_file() and not path.is_symlink()
                and path.stat().st_size <= 64_000_000):
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if config.get("npz_sha256", digest) != digest:
                raise ValueError("NPZ digest differs from the supplied snapshot")
            config = {**config, "npz_sha256": digest}
        ledger_hash = self.compute_ledger_hash(metrics, data_uri)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_runs
                (run_id, task_id, source_type, git_commit, config_json, metrics_json, data_uri, ledger_hash, verified, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    task_id,
                    source_type,
                    git_commit,
                    json.dumps(config, ensure_ascii=False),
                    json.dumps(metrics, ensure_ascii=False),
                    data_uri,
                    ledger_hash,
                    1 if verified else 0,
                    now,
                ),
            )
        return ledger_hash

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiment_runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            return None
        return {
            "run_id": row["run_id"],
            "task_id": row["task_id"],
            "source_type": row["source_type"],
            "git_commit": row["git_commit"],
            "config": json.loads(row["config_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "data_uri": row["data_uri"],
            "ledger_hash": row["ledger_hash"],
            "verified": bool(row["verified"]),
            "created_at": row["created_at"],
        }

    def save_gt_eir(self, task_id: str, contract_dict: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO gt_eir_contracts (task_id, contract_json, updated_at)
                VALUES (?, ?, ?)
                """,
                (task_id, json.dumps(contract_dict, ensure_ascii=False), now),
            )

    def audit_numeric_consistency(
        self, run_id: str, claimed_metrics: dict[str, float], rel_tol: float = 0.01
    ) -> dict[str, Any]:
        """Verify claimed numeric values against recorded ledger metrics (<=1% relative tolerance)."""
        rec = self.get_run(run_id)
        if not rec:
            return {"consistent": False, "reason": f"run_id not found in ledger: {run_id}", "mismatches": []}
        actual = rec["metrics"]
        mismatches = []
        for k, v in claimed_metrics.items():
            if k not in actual:
                mismatches.append({"metric": k, "claimed": v, "actual": None, "reason": "missing_in_ledger"})
                continue
            denom = max(abs(actual[k]), 1e-12)
            rel_err = abs(v - actual[k]) / denom
            if rel_err > rel_tol:
                mismatches.append({"metric": k, "claimed": v, "actual": actual[k], "rel_err": rel_err})
        return {"consistent": len(mismatches) == 0, "mismatches": mismatches}
