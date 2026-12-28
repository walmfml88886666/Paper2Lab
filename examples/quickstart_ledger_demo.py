"""Offline Paper2Lab quickstart: ExperimentLedger audit, GT-EIR check, and anti-spoofing gates."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from paper2lab.core.context import compute_error_fingerprint
from paper2lab.core.state import GTEIRContract, PaperAnchor, StoryboardScene, TelemetrySnapshot
from paper2lab.core.synthesizer import validate_synthesized_python
from paper2lab.memory.ledger import ExperimentLedger
from paper2lab.subgraphs.visual_director import count_l1_violations, is_l1_converging


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="p2l_demo_") as tmp:
        ws = Path(tmp)
        ledger = ExperimentLedger(ws / "ledger.db")

        # 1. Record a verified controlled experiment run
        metrics = {"adam_l2_err": 0.315, "adamw_err": 0.290, "relative_gain_pct": 7.94}
        data_file = ws / "metrics.json"
        data_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        digest = ledger.record_run(
            run_id="demo_adamw_01",
            task_id="adamw_1711_05101",
            source_type="paper",
            git_commit="HEAD",
            config={"grid": "7x7", "seed": 42},
            metrics=metrics,
            data_uri=str(data_file),
        )
        print(f"[1/4] Ledger recorded  run_id=demo_adamw_01  hash={digest}")

        # 2. Audit accurate vs tampered numeric claims (<= 1% tolerance)
        ok_audit = ledger.audit_numeric_consistency("demo_adamw_01", {"adamw_err": 0.290})
        bad_audit = ledger.audit_numeric_consistency("demo_adamw_01", {"adamw_err": 0.210})
        print(f"[2/4] Audit accurate   consistent={ok_audit['consistent']}  mismatches={len(ok_audit['mismatches'])}")
        print(f"      Audit tampered   consistent={bad_audit['consistent']}  rel_err={bad_audit['mismatches'][0]['rel_err']:.3f}")

        # 3. Validate GT-EIR contract & anti-spoofing synthesizer guard
        contract = GTEIRContract(
            task_id="adamw_1711_05101",
            title="Decoupled Weight Decay Regularization",
            paper_anchors=[PaperAnchor(anchor_id="eq11", section="Sec 3", claim_text="Decoupled decay update")],
            telemetry_snapshots=[
                TelemetrySnapshot(
                    run_id="demo_adamw_01",
                    metric_name="adamw_err",
                    data_uri=str(data_file),
                    summary_metrics=metrics,
                    ledger_hash=digest,
                )
            ],
            storyboard_scenes=[
                StoryboardScene(
                    scene_id="s1",
                    modality="threejs_html",
                    title="Decay Trajectory",
                    narration="Compare coupled L2 vs decoupled weight decay.",
                    bound_anchor_ids=["eq11"],
                    bound_snapshot_runs=["demo_adamw_01"],
                )
            ],
        )
        json_ok, json_reason = validate_synthesized_python('{"status": "ok", "metric": 0.99}')
        print(f"[3/4] GT-EIR validated scenes={len(contract.storyboard_scenes)}  anchors={len(contract.paper_anchors)}  snapshots={len(contract.telemetry_snapshots)}")
        print(f"      Anti-spoof JSON  accepted={json_ok}  reason={json_reason}")

        # 4. V5.1 L1 convergence-aware fingerprinting
        prev = {"passed": False, "scene_reports": [{"overlap_pairs": [{}, {}, {}], "out_of_bounds": [{}]}]}
        curr = {"passed": False, "scene_reports": [{"overlap_pairs": [], "out_of_bounds": [{}]}]}
        fp_prev = compute_error_fingerprint("L1 FAIL: overlaps=3 [{'obj_a': 't1', 'obj_b': 't2'}]; oob=1 []")
        fp_curr = compute_error_fingerprint("L1 FAIL: overlaps=0 []; oob=1 [{'object': 'm3_Text:X-axis'}]")
        print(
            f"[4/4] L1 convergence   violations {count_l1_violations(prev)}->{count_l1_violations(curr)}"
            f"  converging={is_l1_converging(prev, curr)}  distinct_fp={fp_prev != fp_curr}"
        )


if __name__ == "__main__":
    main()
