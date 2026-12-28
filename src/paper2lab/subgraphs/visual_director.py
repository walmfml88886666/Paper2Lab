"""Subgraph B: modality selection -> GT-EIR rendering -> L1 zero-token probe -> L2 isolated critic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paper2lab.config import AppConfig, DEFAULT_CONFIG
from paper2lab.core.context import compute_error_fingerprint
from paper2lab.core.models import (
    HeterogeneousModelRouter,
    get_active_host_bridge,
    use_node_context,
)
from paper2lab.core.permissions import PermissionLevel, can_use_tool
from paper2lab.core.state import GTEIRContract, Paper2LabState
from paper2lab.core.synthesizer import synthesize_or_repair_artifact
from paper2lab.memory.store import VerifiedExperienceStore
from paper2lab.sandboxes.manim_probe import run_manim_with_l1_probe
from paper2lab.sandboxes.threejs_probe import run_threejs_with_l1_probe
from paper2lab.sandboxes.vlm_critic import run_isolated_vlm_critic


def count_l1_violations(probe_report: dict[str, Any]) -> int:
    """Count total L1 violations (overlaps + out-of-bounds) for convergence-aware retry gating."""
    if not probe_report:
        return 0
    if "scene_reports" in probe_report:
        return sum(
            len(r.get("overlap_pairs") or []) + len(r.get("out_of_bounds") or [])
            for r in probe_report.get("scene_reports") or []
        )
    return len(probe_report.get("overlap_pairs") or []) + len(probe_report.get("out_of_bounds") or [])


def is_l1_converging(prev_probe: dict[str, Any], curr_probe: dict[str, Any]) -> bool:
    """Return True when L1 layout violations strictly decreased relative to the previous attempt."""
    if not prev_probe or not curr_probe:
        return False
    prev_n = count_l1_violations(prev_probe)
    curr_n = count_l1_violations(curr_probe)
    if prev_n <= 0:
        return False
    return curr_n < prev_n


def make_visual_nodes(config: AppConfig | None = None):
    cfg = config or DEFAULT_CONFIG
    router = HeterogeneousModelRouter(cfg.models)
    store = VerifiedExperienceStore(cfg.paths.ledger_db)

    def director_validate_eir_node(state: Paper2LabState) -> dict[str, Any]:
        contract = GTEIRContract(**state["gt_eir"])
        return {
            "gt_eir": contract.model_dump(),
            "event_log": (state.get("event_log") or [])
            + [
                {
                    "step": "director_validate_eir",
                    "summary": f"GT-EIR grounding validated; scenes={len(contract.storyboard_scenes)}",
                }
            ],
        }

    async def director_synthesize_node(state: Paper2LabState) -> dict[str, Any]:
        workspace = Path(state["workspace_dir"])
        contract = GTEIRContract(**state["gt_eir"])
        last_probe = state.get("last_probe_report") or {}
        needs_repair = bool(last_probe) and (not last_probe.get("passed", True))
        steps = list(state.get("trajectory_steps") or [])
        providers = list(state.get("model_providers_used") or [])
        tokens_delta = 0
        synthesized_any = False
        pending_ids: list[str] = []

        for idx, scene in enumerate(contract.storyboard_scenes):
            ext = ".py" if scene.modality == "manim" else ".html"
            target_file = workspace / f"{scene.scene_id}{ext}"
            scene_reports = last_probe.get("scene_reports") or []
            scene_rep = scene_reports[idx] if idx < len(scene_reports) else {}
            scene_failed = bool(scene_rep) and (not scene_rep.get("passed", True))
            should_run = (not target_file.exists()) or (scene_failed and bool(state.get("auto_synthesize")))
            if not should_run:
                continue

            decision = can_use_tool(
                "write_sandbox_file",
                {"path": str(target_file)},
                workspace_dir=workspace,
                deny_rules=cfg.deny_tools,
            )
            if decision.level == PermissionLevel.DENY or decision.requires_interrupt:
                return {"pending_approval": {"tool": "write_sandbox_file", "reason": decision.reason}}

            diag = scene_rep.get("diagnostic_summary", "") if scene_rep else ""
            fp = compute_error_fingerprint(diag) if diag else ""
            existing_code = target_file.read_text(encoding="utf-8", errors="replace") if target_file.exists() else ""
            goal = (
                f"Repair scene {scene.scene_id} ({scene.modality}) from L1 probe diagnostics to eliminate overlaps/OOB/errors or fix slider response."
                if scene_failed
                else f"Author GT-EIR grounded scene {scene.scene_id} ({scene.modality}) loading real local snapshots; never hard-code metrics."
            )
            goal += (
                "Target beginners clearly: start with a concrete failure mode, then animate how the method resolves it."
                "Break down one equation into variable meaning, intuition, and code mapping with units, baselines, and unverified boundaries."
                "Present one causal step at a time; avoid crowded walls of equations."
            )
            with use_node_context("director_synthesize"):
                syn = await synthesize_or_repair_artifact(
                    cfg=cfg,
                    router=router,
                    store=store,
                    task_role="layout_patch" if scene_failed else "planner",
                    domain="manim" if scene.modality == "manim" else "threejs",
                    goal_instruction=goal,
                    gt_eir=state["gt_eir"],
                    recent_events=state.get("event_log") or [],
                    error_fingerprint=fp,
                    dynamic_observation=diag,
                    existing_code=existing_code,
                    tokens_used=int(state.get("tokens_used", 0)) + tokens_delta,
                    token_budget=int(state.get("token_budget", 100_000)),
                )
            if syn.get("pending_request_id"):
                pending_ids.append(str(syn["pending_request_id"]))
                continue
            if syn["synthesized"]:
                target_file.write_text(syn["code"], encoding="utf-8")
                synthesized_any = True
                tokens_delta += int(syn.get("tokens_delta", 0))
                if syn.get("provider") and syn["provider"] not in providers:
                    providers.append(syn["provider"])
                steps.append(
                    {
                        "domain": "manim" if scene.modality == "manim" else "threejs",
                        "is_repair": scene_failed,
                        "repair_of_fp": fp,
                        "provider": syn.get("provider", ""),
                        "model_name": syn.get("model_name", ""),
                        "prompt": syn["prompt"],
                        "completion": syn["completion"],
                    }
                )

        if pending_ids:
            bridge = get_active_host_bridge()
            pending = [r.model_dump() for r in (bridge.pending_requests if bridge else [])]
            return {
                "pending_host_requests": pending,
                "resume_from": "director_synthesize",
                "trajectory_steps": steps,
                "model_providers_used": providers,
                "tokens_used": int(state.get("tokens_used", 0)) + tokens_delta,
            }
        if not synthesized_any:
            return {"pending_host_requests": [], "resume_from": ""}
        return {
            "trajectory_steps": steps,
            "pending_host_requests": [],
            "resume_from": "",
            "model_providers_used": providers,
            "tokens_used": int(state.get("tokens_used", 0)) + tokens_delta,
            "event_log": (state.get("event_log") or [])
            + [{"step": "director_synthesize", "summary": f"{'Repaired' if needs_repair else 'Synthesized'} visual script"}],
        }

    def l1_probe_node(state: Paper2LabState) -> dict[str, Any]:
        workspace = Path(state["workspace_dir"])
        contract = GTEIRContract(**state["gt_eir"])
        artifacts = list(state.get("visual_artifacts") or [])
        reports: list[dict[str, Any]] = []
        all_passed = True

        for scene in contract.storyboard_scenes:
            if scene.modality == "manim":
                script = workspace / f"{scene.scene_id}.py"
                res = run_manim_with_l1_probe(
                    script_path=script,
                    scene_name=scene.scene_id,
                    artifacts_dir=cfg.paths.artifacts_dir,
                    logs_dir=cfg.paths.logs_dir,
                    run_id=state["run_id"],
                    iou_threshold=cfg.budget.manim_overlap_iou_threshold,
                    margin=cfg.budget.manim_margin,
                )
                rep = res["report"]
                if res.get("movie_path"):
                    artifacts.append(res["movie_path"])
            else:
                html = workspace / f"{scene.scene_id}.html"
                res = run_threejs_with_l1_probe(
                    html_path=html,
                    artifacts_dir=cfg.paths.artifacts_dir,
                    run_id=state["run_id"],
                    chrome_executable=cfg.chrome_executable,
                )
                rep = res["report"]
                artifacts.append(str(html))

            reports.append(rep)
            if not rep.get("passed"):
                all_passed = False

        prev_probe = state.get("last_probe_report") or {}
        combined_report = {
            "passed": all_passed and len(reports) > 0,
            "scene_reports": reports,
            "frame_paths": [fp for r in reports for fp in r.get("frame_paths", [])],
        }
        combined_report["violation_count"] = count_l1_violations(combined_report)
        combined_report["converging"] = is_l1_converging(prev_probe, combined_report)
        visual_retries = int(state.get("visual_retry_count", 0)) + (0 if combined_report["passed"] else 1)
        if prev_probe and not prev_probe.get("passed", True) and combined_report["passed"]:
            prev_diag = "; ".join(r.get("diagnostic_summary", "") for r in prev_probe.get("scene_reports", []))
            if prev_diag:
                fp = compute_error_fingerprint(prev_diag)
                store.add_verified_experience(
                    channel="M-",
                    domain="manim",
                    title=f"Visual L1 fix ({fp})",
                    pattern_summary=prev_diag[:300],
                    fix_or_template=str(state.get("workspace_dir", "")),
                    reward_score=1.0,
                    verifier_passed=True,
                    fingerprint=fp,
                )

        return {
            "last_probe_report": combined_report,
            "visual_artifacts": artifacts,
            "visual_retry_count": visual_retries,
            "total_tool_calls": int(state.get("total_tool_calls", 0)) + max(1, len(reports)),
            "event_log": (state.get("event_log") or [])
            + [
                {
                    "step": "l1_probe",
                    "summary": f"L1 probe completed passed={combined_report['passed']} scenes={len(reports)}",
                }
            ],
        }

    async def l2_critic_node(state: Paper2LabState) -> dict[str, Any]:
        probe = state.get("last_probe_report") or {}
        contract = GTEIRContract(**state["gt_eir"])
        summary = {
            "title": contract.title,
            "anchors": [a.model_dump() for a in contract.paper_anchors[:3]],
            "snapshots": [s.summary_metrics for s in contract.telemetry_snapshots],
        }
        with use_node_context("l2_critic"):
            critic = await run_isolated_vlm_critic(
                router=router,
                gt_eir_summary=summary,
                probe_report=probe,
                frame_paths=probe.get("frame_paths", []),
            )
        if critic.get("pending_request_id"):
            bridge = get_active_host_bridge()
            pending = [r.model_dump() for r in (bridge.pending_requests if bridge else [])]
            return {
                "pending_host_requests": pending,
                "resume_from": "l2_critic",
            }
        providers = list(state.get("model_providers_used") or [])
        if critic.get("provider") and critic["provider"] not in providers:
            providers.append(critic["provider"])
        return {
            "last_critic_feedback": critic,
            "pending_host_requests": [],
            "resume_from": "",
            "model_providers_used": providers,
            "tokens_used": int(state.get("tokens_used", 0)) + int(critic.get("tokens_delta", 0)),
            "event_log": (state.get("event_log") or [])
            + [{"step": "l2_critic", "summary": f"L2 critic score={critic.get('score')} passed={critic.get('passed')} provider={critic.get('provider', '')}"}],
        }

    return {
        "director_validate_eir": director_validate_eir_node,
        "director_synthesize": director_synthesize_node,
        "l1_probe": l1_probe_node,
        "l2_critic": l2_critic_node,
    }
