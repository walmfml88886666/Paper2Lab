"""Decoupled sandbox verifier rollout environment providing objective GRPO rewards."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from paper2lab.post_training.reward import compute_dual_domain_reward
from paper2lab.sandboxes.manim_probe import run_manim_with_l1_probe
from paper2lab.sandboxes.python_runner import run_python_experiment
from paper2lab.sandboxes.threejs_probe import run_threejs_with_l1_probe


@dataclass
class DualDomainTask:
    """Single dual-domain code synthesis or repair rollout task definition."""

    task_id: str
    domain: Literal["repro", "manim", "threejs"]
    prompt: str
    scene_or_entry: str = "repro_main.py"
    auxiliary_files: dict[str, str] = field(default_factory=dict)
    reference_fix: str = ""


def _evaluate_candidate(task: DualDomainTask, candidate_code: str, tmp_root: Path, idx: int) -> dict[str, Any]:
    """Execute one candidate completion in an isolated sandbox and score it with the dual-domain reward."""
    ws = tmp_root / f"{task.task_id}_cand_{idx}"
    ws.mkdir(parents=True, exist_ok=True)
    artifacts_dir = ws / "_artifacts"
    logs_dir = ws / "_logs"

    for rel_name, content in task.auxiliary_files.items():
        fpath = ws / rel_name
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")

    if task.domain == "repro":
        target = ws / task.scene_or_entry
        target.write_text(candidate_code, encoding="utf-8")
        res = run_python_experiment(
            script_path=target,
            workspace_dir=ws,
            logs_dir=logs_dir,
            run_id=f"rollout_{idx}",
            timeout_seconds=15,
        )
        metrics = res.get("metrics") or {}
        has_output = bool(metrics or res.get("npz_files"))
        reward_info = compute_dual_domain_reward(
            repro_result={"passed": res["passed"], "metrics": metrics},
            ledger_consistent=res["passed"] and has_output,
            probe_report=None,
            critic_result=None,
            circuit_broken=False,
            retry_count=0 if res["passed"] else 1,
        )
        # Normalize pure-repro single-domain rollouts onto [0, 1]
        score = reward_info["r_exec_numeric"] if res["passed"] else 0.0
        return {
            "passed": bool(res["passed"] and has_output),
            "reward": round(score, 4),
            "fingerprint": res.get("error_fingerprint", ""),
            "digest": res.get("digest", "")[:300],
        }

    if task.domain == "manim":
        script = ws / f"{task.scene_or_entry}.py"
        script.write_text(candidate_code, encoding="utf-8")
        res = run_manim_with_l1_probe(
            script_path=script,
            scene_name=task.scene_or_entry,
            artifacts_dir=artifacts_dir,
            logs_dir=logs_dir,
            run_id=f"rollout_{idx}",
        )
        rep = res["report"]
        return {
            "passed": bool(rep["passed"]),
            "reward": 1.0 if rep["passed"] else (0.25 if rep.get("overlap_pairs") or rep.get("out_of_bounds") else 0.0),
            "fingerprint": "",
            "digest": rep.get("diagnostic_summary", ""),
        }

    html = ws / task.scene_or_entry
    html.write_text(candidate_code, encoding="utf-8")
    res = run_threejs_with_l1_probe(
        html_path=html,
        artifacts_dir=artifacts_dir,
        run_id=f"rollout_{idx}",
    )
    rep = res["report"]
    return {
        "passed": bool(rep["passed"]),
        "reward": 1.0 if rep["passed"] else (0.3 if not rep.get("console_errors") else 0.0),
        "fingerprint": "",
        "digest": rep.get("diagnostic_summary", ""),
    }


def compute_grpo_advantages(rewards: list[float]) -> list[float]:
    """Compute GRPO group-normalized advantage A_i = (R_i - mean) / (std + eps)."""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    var = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std = var ** 0.5
    if std < 1e-6:
        return [0.0 for _ in rewards]
    return [round((r - mean_r) / (std + 1e-6), 6) for r in rewards]


class DualDomainRolloutEnv:
    """Wrap Python / Manim / Three.js L1 probes into a batched GRPO rollout verifier."""

    def evaluate_group(self, task: DualDomainTask, candidates: list[str]) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="sci_rollout_") as td:
            tmp_root = Path(td)
            outcomes = [_evaluate_candidate(task, code, tmp_root, idx) for idx, code in enumerate(candidates)]
        rewards = [float(o["reward"]) for o in outcomes]
        advantages = compute_grpo_advantages(rewards)
        pass_rate = sum(1 for o in outcomes if o["passed"]) / max(1, len(outcomes))
        return {
            "task_id": task.task_id,
            "domain": task.domain,
            "group_size": len(candidates),
            "pass_rate": round(pass_rate, 4),
            "mean_reward": round(sum(rewards) / max(1, len(rewards)), 4),
            "rewards": rewards,
            "advantages": advantages,
            "outcomes": outcomes,
        }
