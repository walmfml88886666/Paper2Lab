"""Unit tests for core contracts, micro-compaction, 3-layer permissions, ledger, and Auto Dream."""

from __future__ import annotations

from pathlib import Path
import pytest
from pydantic import ValidationError

from paper2lab.core.context import (
    build_cached_prompt_blocks,
    compact_log,
    compute_error_fingerprint,
)
from paper2lab.core.permissions import PermissionLevel, can_use_tool, filter_tools_by_deny_rules
from paper2lab.core.state import GTEIRContract, PaperAnchor, StoryboardScene, TelemetrySnapshot
from paper2lab.memory.auto_dream import run_auto_dream
from paper2lab.memory.ledger import ExperimentLedger
from paper2lab.memory.store import VerifiedExperienceStore
from paper2lab.post_training.reward import compute_dual_domain_reward
from paper2lab.post_training.trajectory import export_minimind_sft_samples, record_trajectory


def test_gt_eir_rejects_ungrounded_scene():
    with pytest.raises(ValidationError):
        GTEIRContract(
            task_id="t1",
            title="Test",
            paper_anchors=[PaperAnchor(anchor_id="a1", section="S1", claim_text="claim")],
            storyboard_scenes=[
                StoryboardScene(
                    scene_id="s1",
                    title="Ungrounded",
                    modality="manim",
                    narration="no anchor",
                    bound_anchor_ids=[],
                    bound_snapshot_runs=[],
                )
            ],
        )


def test_gt_eir_accepts_grounded_scene():
    contract = GTEIRContract(
        task_id="t1",
        title="Test",
        paper_anchors=[PaperAnchor(anchor_id="a1", section="S1", claim_text="claim")],
        telemetry_snapshots=[
            TelemetrySnapshot(
                run_id="r1",
                metric_name="loss",
                data_uri="/tmp/x.npz",
                summary_metrics={"final_loss": 0.12},
                ledger_hash="abc123",
            )
        ],
        storyboard_scenes=[
            StoryboardScene(
                scene_id="s1",
                title="Grounded",
                modality="manim",
                narration="bound to snapshot",
                bound_anchor_ids=["a1"],
                bound_snapshot_runs=["r1"],
            )
        ],
    )
    assert len(contract.storyboard_scenes) == 1


def test_prefix_cache_stability_and_micro_compaction(tmp_path: Path):
    b1 = build_cached_prompt_blocks(
        system_prompt="SYS",
        core_tools_schema=[{"name": "read_file"}],
        deferred_tool_names=["render_manim", "audit"],
        project_rule_text="Rule 1",
        memory_index_text="Mem 1",
        recent_events=[{"step": 1, "summary": "ok"}],
        dynamic_tail="obs A",
    )
    b2 = build_cached_prompt_blocks(
        system_prompt="SYS",
        core_tools_schema=[{"name": "read_file"}],
        deferred_tool_names=["audit", "render_manim"],
        project_rule_text="Rule 1",
        memory_index_text="Mem 1",
        recent_events=[{"step": 1, "summary": "ok"}, {"step": 2, "summary": "done"}],
        dynamic_tail="obs B changed",
    )
    assert b1["prefix_hash"] == b2["prefix_hash"]

    long_log = "\n".join([f"line {i}" for i in range(80)] + ["RuntimeError: CUDA out of memory at 0x7fff1234"])
    compacted = compact_log(long_log, tmp_path / "logs", "run1", "step1", exit_code=1, max_lines=25)
    assert len(compacted["digest"].splitlines()) <= 25
    assert Path(compacted["log_path"]).exists()

    fp1 = compute_error_fingerprint("File /tmp/a/x.py, line 12\n2026-12-15T10:00:00Z RuntimeError at 0x1234")
    fp2 = compute_error_fingerprint("File /home/u/y.py, line 99\n2026-12-15T11:22:33Z RuntimeError at 0xabcd")
    assert fp1 == fp2


def test_three_tier_permissions(tmp_path: Path):
    tools = [{"name": "read_file"}, {"name": "banned_tool"}]
    assert [t["name"] for t in filter_tools_by_deny_rules(tools, ["banned_tool"])] == ["read_file"]

    ws = tmp_path / "ws"
    ws.mkdir()
    assert can_use_tool("read_file", {"path": "/etc/hosts"}, ws).level == PermissionLevel.L0_ALLOW
    assert can_use_tool("write_sandbox_file", {"path": str(ws / "a.py")}, ws).level == PermissionLevel.L1_SANDBOX_WRITE
    assert can_use_tool("write_sandbox_file", {"path": str(tmp_path / "outside.py")}, ws).requires_interrupt
    assert can_use_tool("bash", {"command": "rm -rf /"}, ws).level == PermissionLevel.DENY
    assert can_use_tool("bash", {"command": "pip install torch"}, ws).level == PermissionLevel.L2_APPROVAL_REQUIRED


def test_ledger_store_auto_dream_and_post_training(tmp_path: Path):
    db = tmp_path / "ledger.db"
    ledger = ExperimentLedger(db)
    ledger.record_run("r1", "t1", "paper", "abc", {"lr": 0.1}, {"acc": 0.90, "loss": 0.10}, "x.npz")
    assert ledger.audit_numeric_consistency("r1", {"acc": 0.905})["consistent"] is True
    assert ledger.audit_numeric_consistency("r1", {"acc": 0.80})["consistent"] is False

    store = VerifiedExperienceStore(db)
    # Unverified experience must be rejected
    assert store.add_verified_experience("M+", "manim", "Bad", "sum", "fix", 0.9, verifier_passed=False) is False
    assert store.add_verified_experience("M+", "manim", "AlignFix", "sum1", "next_to()", 0.9, verifier_passed=True) is True
    assert store.add_verified_experience("M+", "manim", "AlignFix", "sum2", "next_to()", 0.95, verifier_passed=True) is True

    stats = run_auto_dream(store, tmp_path / "MEMORY.md", max_bytes=25_000)
    assert stats["dedup_removed"] == 1
    assert stats["index_bytes"] <= 25_000

    rw = compute_dual_domain_reward({"passed": True}, True, {"passed": True}, {"score": 0.9}, False, 0)
    assert rw["total_reward"] > 0.85

    trj_path = record_trajectory(
        tmp_path / "traj",
        "r1",
        "t1",
        "dual_domain",
        [{"prompt": "fix bbox", "completion": "scale(0.8)"}],
        rw,
        {"task_id": "t1"},
    )
    exported = export_minimind_sft_samples(trj_path, tmp_path / "sft.jsonl")
    assert exported == 1


def test_extract_tex_paper_anchors(tmp_path: Path):
    from paper2lab.subgraphs.research_repro import extract_paper_anchors

    tex = tmp_path / "sample.tex"
    tex.write_text(
        r"""\title{Decoupled Decay Test}
\section{Method}
\begin{equation}
\theta_{t+1} = (1 - \lambda)\theta_t - \alpha \nabla f(\theta_t)
\end{equation}
\begin{prop}[Equivalence]
Equivalent for standard SGD.
\end{prop}
""",
        encoding="utf-8",
    )
    res = extract_paper_anchors(tex)
    assert res["title"] == "Decoupled Decay Test"
    assert res["sections"] == ["Method"]
    assert any("1 - \\lambda" in a["equation_latex"] for a in res["anchors"])
    assert any("Equivalence" in a["claim_text"] for a in res["anchors"])
