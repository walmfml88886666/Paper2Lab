"""V5.1 regression tests: L1 convergence-aware fingerprinting and convergence detection."""

from __future__ import annotations

from paper2lab.core.context import compute_error_fingerprint
from paper2lab.subgraphs.visual_director import count_l1_violations, is_l1_converging


def test_l1_error_fingerprint_distinguishes_progress_vs_same_collision() -> None:
    err_3_ov = "L1 FAIL: overlaps=3 [{'obj_a': 't1', 'obj_b': 't2', 'iou': 0.42}]; oob=0 []"
    err_1_oob = "L1 FAIL: overlaps=0 []; oob=1 [{'object': 'm3_Text:X-axis', 'bbox': [6.2, -0.1, 7.2, 0.1]}]"
    err_1_oob_shifted = "L1 FAIL: overlaps=0 []; oob=1 [{'object': 'm3_Text:X-axis', 'bbox': [6.1, -0.1, 7.05, 0.1]}]"

    fp_ov = compute_error_fingerprint(err_3_ov)
    fp_oob1 = compute_error_fingerprint(err_1_oob)
    fp_oob2 = compute_error_fingerprint(err_1_oob_shifted)

    # Progress from overlap -> OOB must produce distinct fingerprints so breaker doesn't abort early
    assert fp_ov != fp_oob1
    # Pure floating-point jitter on the exact same object violation keeps identical fingerprint
    assert fp_oob1 == fp_oob2


def test_l1_convergence_detection() -> None:
    prev = {
        "passed": False,
        "scene_reports": [{"overlap_pairs": [{"a": 1}, {"a": 2}, {"a": 3}], "out_of_bounds": [{"o": 1}]}],
    }
    curr_better = {
        "passed": False,
        "scene_reports": [{"overlap_pairs": [], "out_of_bounds": [{"o": 1}]}],
    }
    curr_worse = {
        "passed": False,
        "scene_reports": [{"overlap_pairs": [{"a": 1}, {"a": 2}, {"a": 3}, {"a": 4}], "out_of_bounds": [{"o": 1}]}],
    }
    assert count_l1_violations(prev) == 4
    assert count_l1_violations(curr_better) == 1
    assert is_l1_converging(prev, curr_better) is True
    assert is_l1_converging(prev, curr_worse) is False
    assert is_l1_converging({}, curr_better) is False
