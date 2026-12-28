import json

import numpy as np
import pytest
from pydantic import ValidationError

from paper2lab.memory.ledger import ExperimentLedger
from paper2lab.reader.story import Lesson, render
from paper2lab.subgraphs.research_repro import extract_paper_anchors


def draft():
    return dict(topic="Walkthrough", source="README.md",
                scenes=[dict(role=r, title=["Problem", "Question"], body=["Summary", "Explanation"],
                             focus="Watch the gradient flow", anchor="main.py#L2", labels=["A", "B"])
                        for r in ["problem", "method", "detail", "evidence", "limits"]])


def test_repo_no_execution(tmp_path):
    (tmp_path / "README.md").write_text("# Project")
    (tmp_path / "main.py").write_text("raise RuntimeError()\ndef example(): pass")
    parsed = extract_paper_anchors(tmp_path)
    assert "main.py#L2" in parsed["sections"]
    assert "README.md#L1" in parsed["sections"]


def test_static_safe_inline_json():
    doc = draft()
    doc["source"] = "</script><script>alert(1)</script>"
    html = render(Lesson(**doc))
    assert html.count("</script>") == 1
    assert "/*LESSON*/" not in html


@pytest.mark.parametrize("change", [
    {"body": ["Missing second track", ""]}, {"role": "detail"}, {"seconds": 2},
    {"visual": "paths", "keys": ["x", "y"]}, {"visual": "map", "keys": ["x"]},
])
def test_reject_incomplete_lessons(change):
    doc = draft()
    doc["scenes"][0].update(change)
    with pytest.raises(ValidationError):
        Lesson(**doc)


def test_reads_real_values_and_checks_identity(tmp_path):
    p = tmp_path / "data.npz"
    np.savez(p, a=np.eye(2), b=np.ones((3, 2)))
    ledger = ExperimentLedger(tmp_path / "ledger.db")
    doc = draft()
    doc["run_id"] = "run"
    doc["scenes"][2].update(visual="paths", keys=["a", "b"])
    doc["scenes"][3].update(visual="bars", keys=["loss", "control"])
    lesson = Lesson(**doc)
    with pytest.raises(ValueError):
        render(lesson, ledger)
    ledger.record_run("run", "test", "paper", "HEAD",
                      {},
                      {"loss": 0.025, "control": 0.5}, str(p))
    html = render(lesson, ledger)
    payload = json.JSONDecoder().raw_decode(html.split("const doc=")[1])[0]
    assert payload["metrics"]["loss"] == .025
    assert payload["arrays"]["a"] == np.eye(2).tolist()
    np.savez(p, a=np.eye(3, 2), b=np.ones((3, 2)))
    with pytest.raises(ValueError, match="hash"):
        render(lesson, ledger)
