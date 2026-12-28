"""Context engineering: 4-zone prefix-cache ordering, micro-compaction, and error fingerprinting."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_PATH_RE = re.compile(r"(?:/[^\s:'\"]+)+")
_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")
_LINE_NO_RE = re.compile(r"\bline \d+\b", re.IGNORECASE)
_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?")
_DIGITS_RE = re.compile(r"\b\d{4,}\b")

_ERROR_KEYWORDS = (
    "error",
    "exception",
    "traceback",
    "failed",
    "nan",
    "oom",
    "out of memory",
    "latex error",
    "assertionerror",
    "modulenotfounderror",
    "syntaxerror",
)


_FLOAT_RE = re.compile(r"-?\d+\.\d+")


def compute_error_fingerprint(raw_text: str) -> str:
    """Compute an MD5 error fingerprint after stripping paths, timestamps, addresses, and line numbers to break retry loops.

    For L1 geometry reports (overlap / out-of-bounds), preserve violation counts and object names
    while normalizing float coordinates so converging layout fixes are not tripped as identical failures.
    """
    is_l1_geom = any(k in raw_text.lower() for k in ("l1 fail", "overlap", "oob", "out-of-bounds", "collision"))
    normalized = _TIMESTAMP_RE.sub("<TS>", raw_text)
    normalized = _HEX_ADDR_RE.sub("<HEX>", normalized)
    normalized = _PATH_RE.sub("<PATH>", normalized)
    normalized = _LINE_NO_RE.sub("line <N>", normalized)
    if is_l1_geom:
        normalized = _FLOAT_RE.sub("<F>", normalized)
    else:
        normalized = _DIGITS_RE.sub("<NUM>", normalized)
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    tail = "\n".join(lines[-12:])
    return hashlib.md5(tail.encode("utf-8", errors="replace")).hexdigest()[:16]


def compact_log(
    raw_output: str,
    logs_dir: Path,
    run_id: str,
    step_name: str,
    exit_code: int,
    max_lines: int = 25,
) -> dict[str, Any]:
    """Persist full logs to disk and return only <=25 summary lines plus an error fingerprint."""
    run_log_dir = logs_dir / run_id
    run_log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_step = re.sub(r"[^a-zA-Z0-9_-]+", "_", step_name)[:40]
    log_path = run_log_dir / f"{safe_step}_{ts}.log"
    log_path.write_text(raw_output, encoding="utf-8", errors="replace")

    all_lines = raw_output.splitlines()
    if len(all_lines) <= max_lines:
        digest = "\n".join(all_lines)
    else:
        matched = [
            line for line in all_lines if any(kw in line.lower() for kw in _ERROR_KEYWORDS)
        ]
        head = all_lines[:5]
        tail = all_lines[-10:]
        middle = matched[: max(0, max_lines - len(head) - len(tail) - 1)]
        picked = head + (["... [compacted] ..."] if middle or len(all_lines) > max_lines else []) + middle + tail
        digest = "\n".join(picked[:max_lines])

    fingerprint = "" if exit_code == 0 else compute_error_fingerprint(raw_output)
    return {
        "exit_code": exit_code,
        "log_path": str(log_path),
        "total_lines": len(all_lines),
        "digest": digest,
        "error_fingerprint": fingerprint,
    }


def fold_old_turns(events: list[dict[str, Any]], keep_recent: int = 4) -> list[dict[str, Any]]:
    """Micro-compact older interaction turns beyond keep_recent into single-line pointers."""
    if len(events) <= keep_recent:
        return events
    cutoff = len(events) - keep_recent
    folded: list[dict[str, Any]] = []
    for idx, ev in enumerate(events):
        if idx < cutoff and not ev.get("folded"):
            folded.append(
                {
                    "step": ev.get("step", idx),
                    "folded": True,
                    "pointer": (
                        f"[compacted step={ev.get('step', idx)} "
                        f"exit={ev.get('exit_code', '?')} "
                        f"log={ev.get('log_path', 'none')} "
                        f"fp={ev.get('error_fingerprint', '')}]"
                    ),
                }
            )
        else:
            folded.append(ev)
    return folded


def build_cached_prompt_blocks(
    system_prompt: str,
    core_tools_schema: list[dict[str, Any]],
    deferred_tool_names: list[str],
    project_rule_text: str,
    memory_index_text: str,
    recent_events: list[dict[str, Any]],
    dynamic_tail: str,
    max_memory_bytes: int = 25_000,
) -> dict[str, Any]:
    """Assemble context blocks in 4-zone prefix-cache order and return the static prefix hash."""
    trimmed_memory = memory_index_text.encode("utf-8")[:max_memory_bytes].decode(
        "utf-8", errors="ignore"
    )
    zone1_static = f"{system_prompt}\n\n[CORE_TOOLS_COUNT={len(core_tools_schema)}]"
    zone2_deferred = "[DEFERRED_TOOLS_INDEX]\n" + ", ".join(sorted(deferred_tool_names))
    zone3_semi_static = (
        f"[PROJECT_RULE]\n{project_rule_text.strip()}\n\n"
        f"[VERIFIED_MEMORY_INDEX]\n{trimmed_memory.strip()}"
    )
    zone4_dynamic_history = "\n".join(
        ev.get("pointer") or f"[{ev.get('step', 'ev')}] {ev.get('summary', '')}"
        for ev in fold_old_turns(recent_events)
    )
    zone4_tail = f"{zone4_dynamic_history}\n\n[CURRENT_OBSERVATION]\n{dynamic_tail}".strip()

    stable_prefix = f"{zone1_static}\n---\n{zone2_deferred}\n---\n{zone3_semi_static}"
    prefix_hash = hashlib.sha256(stable_prefix.encode("utf-8")).hexdigest()[:16]
    return {
        "zones": {
            "zone1_static": zone1_static,
            "zone2_deferred_tools": zone2_deferred,
            "zone3_semi_static": zone3_semi_static,
            "zone4_dynamic": zone4_tail,
        },
        "prefix_hash": prefix_hash,
        "full_prompt": f"{stable_prefix}\n---\n{zone4_tail}",
    }
