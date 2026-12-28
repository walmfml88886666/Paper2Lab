"""Verifier-gated dual-channel experience store (M+ successes / M- failure fixes) with FTS5 paper indexing."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


class VerifiedExperienceStore:
    """Admit only objectively verified experience entries to prevent hallucination poisoning."""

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
                CREATE TABLE IF NOT EXISTS experience_bank (
                    exp_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel TEXT NOT NULL CHECK(channel IN ('M+', 'M-')),
                    domain TEXT NOT NULL CHECK(domain IN ('repro', 'manim', 'threejs')),
                    fingerprint TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    pattern_summary TEXT NOT NULL,
                    fix_or_template TEXT NOT NULL,
                    reward_score REAL NOT NULL,
                    verifier_passed INTEGER NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_exp_fp ON experience_bank(fingerprint);
                CREATE TABLE IF NOT EXISTS paper_anchors_fts (
                    anchor_id TEXT,
                    task_id TEXT,
                    section TEXT,
                    content TEXT
                );
                """
            )

    def add_verified_experience(
        self,
        channel: Literal["M+", "M-"],
        domain: Literal["repro", "manim", "threejs"],
        title: str,
        pattern_summary: str,
        fix_or_template: str,
        reward_score: float,
        verifier_passed: bool,
        fingerprint: str = "",
    ) -> bool:
        """Enforce verifier gate: unverified experience is rejected from long-term memory."""
        if not verifier_passed:
            return False
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            if fingerprint:
                existing = conn.execute(
                    "SELECT exp_id, hit_count FROM experience_bank WHERE channel=? AND fingerprint=?",
                    (channel, fingerprint),
                ).fetchone()
                if existing:
                    conn.execute(
                        "UPDATE experience_bank SET hit_count=?, fix_or_template=?, reward_score=? WHERE exp_id=?",
                        (existing["hit_count"] + 1, fix_or_template, reward_score, existing["exp_id"]),
                    )
                    return True
            conn.execute(
                """
                INSERT INTO experience_bank
                (channel, domain, fingerprint, title, pattern_summary, fix_or_template, reward_score, verifier_passed, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (channel, domain, fingerprint, title, pattern_summary, fix_or_template, reward_score, now),
            )
        return True

    def query_by_fingerprint(self, fingerprint: str) -> list[dict[str, Any]]:
        if not fingerprint:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experience_bank WHERE fingerprint = ? ORDER BY reward_score DESC LIMIT 5",
                (fingerprint,),
            ).fetchall()
        return [dict(r) for r in rows]

    def query_top_patterns(
        self, domain: Literal["repro", "manim", "threejs"], channel: Literal["M+", "M-"] = "M+", limit: int = 5
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experience_bank WHERE domain=? AND channel=? ORDER BY reward_score DESC, hit_count DESC LIMIT ?",
                (domain, channel, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_all(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experience_bank ORDER BY channel ASC, reward_score DESC, hit_count DESC"
            ).fetchall()
        return [dict(r) for r in rows]
