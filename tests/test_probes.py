"""L1 Manim geometry probe and Playwright Three.js interaction probe tests."""

from __future__ import annotations

import pytest
from pathlib import Path

from paper2lab.sandboxes.manim_probe import (
    compute_bbox_iou,
    evaluate_scene_boxes,
    run_manim_with_l1_probe,
)
from paper2lab.sandboxes.threejs_probe import run_threejs_with_l1_probe


def test_l1_geometry_math_detects_overlap_and_oob():
    items = [
        ("t1", "Text", (-1.0, -0.3, 1.0, 0.3)),
        ("t2", "MathTex", (-0.5, -0.2, 1.2, 0.4)),
        ("t3", "Text", (6.8, -0.2, 8.2, 0.3)),
    ]
    overlaps, oob = evaluate_scene_boxes(items, frame_half_w=6.86, frame_half_h=3.75, iou_threshold=0.01)
    assert len(overlaps) == 1
    assert overlaps[0]["obj_a"] == "t1" and overlaps[0]["obj_b"] == "t2"
    assert compute_bbox_iou(items[0][2], items[1][2]) > 0.3
    assert len(oob) == 1 and oob[0]["object"] == "t3"


def test_manim_probe_detects_overlap_and_oob(tmp_path: Path):
    pytest.importorskip("manim")
    bad_script = tmp_path / "BadOverlapScene.py"
    bad_script.write_text(
        """
from manim import *

class BadOverlapScene(Scene):
    def construct(self):
        t1 = Text("Overlapping Formula Alpha", font_size=42).move_to(ORIGIN)
        t2 = Text("Overlapping Formula Beta", font_size=42).move_to(ORIGIN + RIGHT * 0.2)
        t3 = Text("Out Of Bounds Text", font_size=36).move_to(RIGHT * 8.0)
        self.add(t1, t2, t3)
        self.wait(0.2)
""",
        encoding="utf-8",
    )
    res = run_manim_with_l1_probe(
        script_path=bad_script,
        scene_name="BadOverlapScene",
        artifacts_dir=tmp_path / "artifacts",
        logs_dir=tmp_path / "logs",
        run_id="test_manim_bad",
    )
    rep = res["report"]
    assert rep["passed"] is False
    assert len(rep["overlap_pairs"]) >= 1
    assert len(rep["out_of_bounds"]) >= 1


def test_manim_probe_passes_clean_layout(tmp_path: Path):
    pytest.importorskip("manim")
    good_script = tmp_path / "CleanScene.py"
    good_script.write_text(
        """
from manim import *

class CleanScene(Scene):
    def construct(self):
        title = Text("Gradient Descent Step", font_size=36).to_edge(UP, buff=0.6)
        eq = MathTex(r"x_{t+1} = x_t - \\eta \\nabla f(x_t)").next_to(title, DOWN, buff=0.8)
        self.play(Write(title), Write(eq))
        self.wait(0.2)
""",
        encoding="utf-8",
    )
    res = run_manim_with_l1_probe(
        script_path=good_script,
        scene_name="CleanScene",
        artifacts_dir=tmp_path / "artifacts",
        logs_dir=tmp_path / "logs",
        run_id="test_manim_good",
    )
    rep = res["report"]
    assert rep["passed"] is True, rep["diagnostic_summary"]
    assert rep["overlap_pairs"] == []
    assert rep["out_of_bounds"] == []


def test_threejs_probe_detects_dead_slider_and_passes_interactive_webgl(tmp_path: Path):
    dead_html = tmp_path / "dead.html"
    dead_html.write_text(
        """<!DOCTYPE html>
<html><body>
<input id="lr" type="range" min="0.01" max="1.0" step="0.01" value="0.1" />
<canvas id="c" width="600" height="400"></canvas>
<script>
window.__SIM_STATE__ = { lr: 0.1 };
const ctx = document.getElementById('c').getContext('2d');
ctx.fillStyle = '#112233';
ctx.fillRect(0, 0, 600, 400);
ctx.fillStyle = '#00ffcc';
ctx.fillRect(100, 100, 120, 120);
// Intentionally ignore slider input to verify dead-slider detection
</script>
</body></html>""",
        encoding="utf-8",
    )
    bad_res = run_threejs_with_l1_probe(
        html_path=dead_html,
        artifacts_dir=tmp_path / "artifacts",
        run_id="test_threejs_bad",
    )
    assert bad_res["report"]["passed"] is False
    assert bad_res["report"]["interaction_verified"] is False

    live_html = tmp_path / "live_webgl.html"
    live_html.write_text(
        """<!DOCTYPE html>
<html><body style="margin:0;background:#0f172a;color:#fff;font-family:sans-serif;">
<div style="padding:12px;">
  <label>Learning Rate: <input id="lr" type="range" min="0.05" max="0.95" step="0.05" value="0.1" /></label>
</div>
<canvas id="gl" width="800" height="500"></canvas>
<script>
const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
window.__SIM_STATE__ = { lr: 0.1, stepX: 0.0 };
function draw(lr) {
  window.__SIM_STATE__ = { lr: lr, stepX: lr * 1.5 };
  if (gl) {
    gl.clearColor(0.06, 0.1 + lr * 0.7, 0.25, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }
}
draw(0.1);
document.getElementById('lr').addEventListener('input', (e) => {
  draw(parseFloat(e.target.value));
});
</script>
</body></html>""",
        encoding="utf-8",
    )
    good_res = run_threejs_with_l1_probe(
        html_path=live_html,
        artifacts_dir=tmp_path / "artifacts",
        run_id="test_threejs_good",
    )
    rep = good_res["report"]
    assert rep["passed"] is True, rep["diagnostic_summary"]
    assert rep["interaction_verified"] is True
    assert rep["state_diff_score"] > 1.0


def test_threejs_probe_rejects_missing_canvas_and_slider(tmp_path: Path):
    fake_html = tmp_path / "fake.html"
    fake_html.write_text("print('not html')\n", encoding="utf-8")
    res = run_threejs_with_l1_probe(
        html_path=fake_html,
        artifacts_dir=tmp_path / "artifacts",
        run_id="test_threejs_fake",
    )
    assert res["report"]["passed"] is False
    assert res["report"]["interaction_verified"] is False
