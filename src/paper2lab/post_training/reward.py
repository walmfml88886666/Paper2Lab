"""Programmatic hierarchical dual-domain reward engine."""

from __future__ import annotations

from typing import Any


def compute_dual_domain_reward(
    repro_result: dict[str, Any] | None,
    ledger_consistent: bool,
    probe_report: dict[str, Any] | None,
    critic_result: dict[str, Any] | None,
    circuit_broken: bool,
    retry_count: int,
) -> dict[str, float]:
    """Compute tamper-resistant, reproducible dual-domain structured reward."""
    if repro_result is None:
        r_exec = 0.0
    else:
        has_metrics = repro_result.get("metrics")
        has_artifacts = bool(repro_result.get("artifacts"))
        empty_metrics_block = (has_metrics is not None and len(has_metrics) == 0 and not has_artifacts)
        exit_ok = 1.0 if (repro_result.get("passed") and not empty_metrics_block) else 0.0
        ledger_ok = 1.0 if (ledger_consistent and not empty_metrics_block) else 0.0
        r_exec = 0.6 * exit_ok + 0.4 * ledger_ok

    if probe_report is None:
        r_geom = 0.0
    else:
        r_geom = 1.0 if probe_report.get("passed") else 0.0

    if critic_result is None:
        r_vlm = 0.0
    else:
        r_vlm = float(critic_result.get("score", 0.0))

    loop_penalty = 1.0 if circuit_broken else min(1.0, max(0, retry_count - 1) * 0.25)
    total = 0.40 * r_exec + 0.30 * r_geom + 0.20 * r_vlm - 0.10 * loop_penalty
    return {
        "r_exec_numeric": round(r_exec, 4),
        "r_geom_dom": round(r_geom, 4),
        "r_vlm_rubric": round(r_vlm, 4),
        "p_penalty": round(loop_penalty, 4),
        "total_reward": round(total, 4),
    }
