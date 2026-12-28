"""Auto Dream consolidation: deduplicate verified entries into a compact <25 KB MEMORY.md index."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from paper2lab.memory.store import VerifiedExperienceStore


def run_auto_dream(
    store: VerifiedExperienceStore,
    memory_md_path: Path,
    max_bytes: int = 25_000,
) -> dict[str, int]:
    """Merge recurring verified entries and render a stable compact MEMORY.md index."""
    with sqlite3.connect(store.db_path) as conn:
        conn.row_factory = sqlite3.Row
        dups = conn.execute(
            """
            SELECT channel, domain, title, COUNT(*) AS cnt, MAX(exp_id) AS keep_id, SUM(hit_count) AS total_hits
            FROM experience_bank
            GROUP BY channel, domain, title
            HAVING cnt > 1
            """
        ).fetchall()
        dedup_removed = 0
        for row in dups:
            conn.execute(
                "UPDATE experience_bank SET hit_count=? WHERE exp_id=?",
                (row["total_hits"], row["keep_id"]),
            )
            res = conn.execute(
                "DELETE FROM experience_bank WHERE channel=? AND domain=? AND title=? AND exp_id != ?",
                (row["channel"], row["domain"], row["title"], row["keep_id"]),
            )
            dedup_removed += res.rowcount

    entries = store.list_all()
    lines = [
        "# VERIFIED MEMORY INDEX (Auto Dream Consolidated)",
        "",
        "## M+ Reusable Verified Patterns",
    ]
    m_plus = [e for e in entries if e["channel"] == "M+"]
    m_minus = [e for e in entries if e["channel"] == "M-"]

    for item in m_plus:
        lines.append(
            f"- [{item['domain']}] **{item['title']}** (hits={item['hit_count']}, R={item['reward_score']:.2f}): "
            f"{item['pattern_summary']} -> `{item['fix_or_template']}`"
        )
    lines.extend(["", "## M- Verified Failure Fingerprints & Fixes"])
    for item in m_minus:
        lines.append(
            f"- [{item['domain']} fp={item['fingerprint'] or 'generic'}] **{item['title']}** "
            f"(hits={item['hit_count']}): {item['pattern_summary']} -> `{item['fix_or_template']}`"
        )

    content = "\n".join(lines).strip() + "\n"
    encoded = content.encode("utf-8")
    if len(encoded) > max_bytes:
        content = encoded[:max_bytes].decode("utf-8", errors="ignore").rstrip() + "\n"

    memory_md_path.parent.mkdir(parents=True, exist_ok=True)
    memory_md_path.write_text(content, encoding="utf-8")
    return {
        "dedup_removed": dedup_removed,
        "retained_entries": len(entries),
        "index_bytes": len(content.encode("utf-8")),
    }
