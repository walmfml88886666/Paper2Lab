"""Global LangGraph StateGraph connecting Subgraph A, GT-EIR, Subgraph B, reward, and memory evolution."""

from __future__ import annotations

from typing import Any
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from paper2lab.config import AppConfig, DEFAULT_CONFIG
from paper2lab.core.state import Paper2LabState
from paper2lab.memory.ledger import ExperimentLedger
from paper2lab.memory.store import VerifiedExperienceStore
from paper2lab.post_training.reward import compute_dual_domain_reward
from paper2lab.post_training.trajectory import record_trajectory
from paper2lab.subgraphs.research_repro import make_repro_nodes
from paper2lab.subgraphs.visual_director import make_visual_nodes


def build_paper2lab_graph(config: AppConfig | None = None, checkpointer: Any = None):
    """Build the persistent dual-domain research agent StateGraph with SqliteSaver checkpointer."""
    cfg = config or DEFAULT_CONFIG
    cfg.paths.ensure_dirs()
    repro_nodes = make_repro_nodes(cfg)
    visual_nodes = make_visual_nodes(cfg)
    ledger = ExperimentLedger(cfg.paths.ledger_db)
    store = VerifiedExperienceStore(cfg.paths.ledger_db)

    def finalize_flywheel_node(state: Paper2LabState) -> dict[str, Any]:
        metrics = state.get("repro_metrics") or {}
        artifacts = state.get("repro_artifacts") or []
        repro_res = {
            "passed": state.get("last_exit_code", 1) == 0 and bool(metrics or artifacts),
            "metrics": metrics,
            "artifacts": artifacts,
        }
        audit = ledger.audit_numeric_consistency(
            state["run_id"], metrics
        )
        probe = state.get("last_probe_report")
        critic = state.get("last_critic_feedback")
        reward = compute_dual_domain_reward(
            repro_result=repro_res,
            ledger_consistent=bool(audit.get("consistent")),
            probe_report=probe,
            critic_result=critic,
            circuit_broken=bool(state.get("circuit_broken", False)),
            retry_count=int(state.get("retry_count", 0)),
        )

        record_trajectory(
            trajectories_dir=cfg.paths.trajectories_dir,
            run_id=state["run_id"],
            task_id=state["task_id"],
            domain="dual_domain",
            steps=state.get("trajectory_steps") or [],
            reward_breakdown=reward,
            gt_eir=state.get("gt_eir") or {},
        )

        # Verifier-gated admission: only verified runs enter long-term M+ memory
        if repro_res["passed"] and (probe is None or probe.get("passed")):
            store.add_verified_experience(
                channel="M+",
                domain="repro",
                title=f"Verified pipeline: {state.get('task_id')}",
                pattern_summary=f"source={state.get('source_type')} metrics={state.get('repro_metrics')}",
                fix_or_template=str(state.get("workspace_dir", "")),
                reward_score=reward["total_reward"],
                verifier_passed=True,
            )

        return {
            "reward_breakdown": reward,
            "event_log": (state.get("event_log") or [])
            + [{"step": "finalize_flywheel", "summary": f"Trajectory persisted with reward={reward['total_reward']}"}],
        }

    def route_after_repro(state: Paper2LabState) -> str:
        if state.get("circuit_broken"):
            return "finalize_flywheel"
        if state.get("last_exit_code", 1) != 0:
            can_retry = (
                bool(state.get("auto_synthesize"))
                and int(state.get("retry_count", 0)) < cfg.budget.max_step_retries
                and not state.get("pending_approval")
            )
            return "repro_synthesize" if can_retry else "finalize_flywheel"
        if not (state.get("repro_metrics") or state.get("repro_artifacts")):
            return "finalize_flywheel"
        if state.get("target_mode") == "repro_only":
            return "finalize_flywheel"
        return "director_validate_eir"

    def route_after_l1(state: Paper2LabState) -> str:
        probe = state.get("last_probe_report") or {}
        if not probe.get("passed", False):
            can_retry = (
                bool(state.get("auto_synthesize"))
                and int(state.get("visual_retry_count", 0)) < cfg.budget.max_step_retries
                and not state.get("pending_approval")
            )
            return "director_synthesize" if can_retry else "l2_critic"
        return "l2_critic"

    def route_after_repro_synth(state: Paper2LabState) -> str:
        if state.get("pending_host_requests"):
            return END
        return "repro_execute"

    def route_after_director_synth(state: Paper2LabState) -> str:
        if state.get("pending_host_requests"):
            return END
        return "l1_probe"

    def route_after_l2_critic(state: Paper2LabState) -> str:
        if state.get("pending_host_requests"):
            return END
        return "finalize_flywheel"

    def route_start(state: Paper2LabState) -> str:
        resume_from = state.get("resume_from") or ""
        if resume_from in {"repro_synthesize", "director_synthesize", "l2_critic"}:
            return resume_from
        if state.get("target_mode") == "visual_only":
            return "director_validate_eir"
        return "parse_paper"

    builder = StateGraph(Paper2LabState)
    builder.add_node("parse_paper", repro_nodes["parse_paper"])
    builder.add_node("repro_synthesize", repro_nodes["repro_synthesize"])
    builder.add_node("repro_execute", repro_nodes["repro_execute"])
    builder.add_node("repro_evaluate", repro_nodes["repro_evaluate"])
    builder.add_node("director_validate_eir", visual_nodes["director_validate_eir"])
    builder.add_node("director_synthesize", visual_nodes["director_synthesize"])
    builder.add_node("l1_probe", visual_nodes["l1_probe"])
    builder.add_node("l2_critic", visual_nodes["l2_critic"])
    builder.add_node("finalize_flywheel", finalize_flywheel_node)

    builder.add_conditional_edges(
        START,
        route_start,
        ["parse_paper", "repro_synthesize", "director_validate_eir", "director_synthesize", "l2_critic"],
    )
    builder.add_edge("parse_paper", "repro_synthesize")
    builder.add_conditional_edges("repro_synthesize", route_after_repro_synth, ["repro_execute", END])
    builder.add_edge("repro_execute", "repro_evaluate")
    builder.add_conditional_edges(
        "repro_evaluate",
        route_after_repro,
        ["repro_synthesize", "director_validate_eir", "finalize_flywheel"],
    )
    builder.add_edge("director_validate_eir", "director_synthesize")
    builder.add_conditional_edges("director_synthesize", route_after_director_synth, ["l1_probe", END])
    builder.add_conditional_edges(
        "l1_probe",
        route_after_l1,
        ["director_synthesize", "l2_critic"],
    )
    builder.add_conditional_edges("l2_critic", route_after_l2_critic, ["finalize_flywheel", END])
    builder.add_edge("finalize_flywheel", END)

    return builder.compile(checkpointer=checkpointer)


def create_sqlite_saver(config: AppConfig | None = None):
    cfg = config or DEFAULT_CONFIG
    cfg.paths.ensure_dirs()
    return SqliteSaver.from_conn_string(str(cfg.paths.ledger_db))


def create_async_sqlite_saver(config: AppConfig | None = None):
    cfg = config or DEFAULT_CONFIG
    cfg.paths.ensure_dirs()
    return AsyncSqliteSaver.from_conn_string(str(cfg.paths.ledger_db))
