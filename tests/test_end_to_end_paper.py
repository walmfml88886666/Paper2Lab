"""End-to-end test: paper micro-repro -> GT-EIR hydration -> Manim + HTML -> L1/L2 probes -> trajectory log."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import pytest

from paper2lab.config import AppConfig, BudgetConfig, ModelRoutingConfig, PathConfig
from paper2lab.core.state import GTEIRContract, PaperAnchor, StoryboardControl, StoryboardScene
from paper2lab.memory.ledger import ExperimentLedger
from paper2lab.subgraphs.orchestrator import build_paper2lab_graph, create_async_sqlite_saver


@pytest.mark.asyncio
async def test_full_paper_to_visual_director_pipeline(tmp_path: Path):
    ws = tmp_path / "paper_ws"
    ws.mkdir()

    # 1. Prepare local Markdown paper fixture with LaTeX equation and claims
    paper_md = ws / "momentum_paper.md"
    paper_md.write_text(
        """# Polyak Momentum Convergence on Ill-Conditioned Quadratics

## Method
The update rule is given by:
$$v_{t+1} = \\beta v_t + \\nabla f(x_t), \\quad x_{t+1} = x_t - \\eta v_{t+1}$$

On quadratic objective $f(x, y) = 0.5(x^2 + 10 y^2)$, momentum with $\\beta=0.8$ achieves lower final loss than vanilla GD ($\\beta=0$).
""",
        encoding="utf-8",
    )

    # 2. Prepare Subgraph A repro script exporting .npz snapshot and metrics.json
    repro_script = ws / "repro_main.py"
    repro_script.write_text(
        """
import json
import numpy as np

def run_opt(beta: float, lr: float = 0.08, steps: int = 40):
    x, y = 4.0, 2.0
    vx, vy = 0.0, 0.0
    losses = []
    traj_x, traj_y = [], []
    for _ in range(steps):
        loss = 0.5 * (x * x + 10.0 * y * y)
        losses.append(float(loss))
        traj_x.append(float(x))
        traj_y.append(float(y))
        gx, gy = x, 10.0 * y
        vx = beta * vx + gx
        vy = beta * vy + gy
        x -= lr * vx
        y -= lr * vy
    return np.array(losses), np.array(traj_x), np.array(traj_y)

loss_gd, gx, gy = run_opt(beta=0.0)
loss_mom, mx, my = run_opt(beta=0.8)

np.savez("repro_telemetry.npz", loss_gd=loss_gd, loss_mom=loss_mom, gx=gx, gy=gy, mx=mx, my=my)
snapshot_json = {
    "loss_gd": [round(float(v), 6) for v in loss_gd],
    "loss_mom": [round(float(v), 6) for v in loss_mom],
    "mx": [round(float(v), 6) for v in mx],
    "my": [round(float(v), 6) for v in my],
}
with open("repro_telemetry.json", "w", encoding="utf-8") as f:
    json.dump(snapshot_json, f)

metrics = {
    "gd_final_loss": float(loss_gd[-1]),
    "mom_final_loss": float(loss_mom[-1]),
    "speedup_ratio": float(loss_gd[-1] / max(loss_mom[-1], 1e-12)),
}
with open("metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f)
print("REPRO_OK", metrics)
""",
        encoding="utf-8",
    )

    # 3. Manim scene loading real repro_telemetry.npz directly
    manim_scene = ws / "MomentumLossScene.py"
    manim_scene.write_text(
        """
import numpy as np
from pathlib import Path
from manim import *

class MomentumLossScene(Scene):
    def construct(self):
        data = np.load(Path("repro_telemetry.npz"))
        loss_gd = data["loss_gd"]
        loss_mom = data["loss_mom"]

        title = Text("Real Repro Telemetry: GD vs Momentum", font_size=30).to_edge(UP, buff=0.5)
        eq = MathTex(r"v_{t+1} = \\beta v_t + \\nabla f(x_t)").scale(0.8).next_to(title, DOWN, buff=0.35)
        axes = Axes(
            x_range=[0, len(loss_gd), 10],
            y_range=[0, float(max(loss_gd[0], loss_mom[0])) * 1.1, 5],
            x_length=8.5,
            y_length=3.6,
            tips=False,
        ).to_edge(DOWN, buff=0.6)

        pts_gd = [axes.c2p(i, float(v)) for i, v in enumerate(loss_gd)]
        pts_mom = [axes.c2p(i, float(v)) for i, v in enumerate(loss_mom)]
        curve_gd = VMobject(color=RED).set_points_as_corners(pts_gd)
        curve_mom = VMobject(color=GREEN).set_points_as_corners(pts_mom)

        self.play(Write(title), Write(eq))
        self.play(Create(axes), Create(curve_gd), Create(curve_mom))
        self.wait(0.2)
""",
        encoding="utf-8",
    )

    # 4. Interactive HTML scene loading repro_telemetry.json with slider control
    threejs_html = ws / "MomentumExplorer.html"
    threejs_html.write_text(
        """<!DOCTYPE html>
<html><body style="margin:0;background:#0b1020;color:#e2e8f0;font-family:sans-serif;">
<div style="padding:12px;">
  <span>Momentum Step Explorer (GT-EIR Telemetry Driven):</span>
  <input id="stepSlider" type="range" min="1" max="39" step="1" value="5" />
  <span id="readout"></span>
</div>
<canvas id="gl" width="900" height="500"></canvas>
<script>
window.__SIM_STATE__ = { step: 5, momLoss: 0 };
fetch('./repro_telemetry.json')
  .then(r => r.json())
  .then(data => {
    const canvas = document.getElementById('gl');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    function render(step) {
      const loss = data.loss_mom[step] ?? 0;
      const ratio = Math.min(1.0, loss / (data.loss_mom[0] || 1));
      window.__SIM_STATE__ = { step: step, momLoss: loss };
      document.getElementById('readout').textContent = `step=${step}, loss=${loss.toFixed(4)}`;
      if (gl) {
        gl.clearColor(0.08 + ratio * 0.7, 0.25 + (1 - ratio) * 0.55, 0.35, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
      }
    }
    render(5);
    document.getElementById('stepSlider').addEventListener('input', (e) => {
      render(parseInt(e.target.value, 10));
    });
  });
</script>
</body></html>""",
        encoding="utf-8",
    )

    cfg = AppConfig(
        paths=PathConfig(project_root=tmp_path),
        budget=BudgetConfig(),
        models=ModelRoutingConfig(),
    )
    scenes = [
        StoryboardScene(
            scene_id="MomentumExplorer",
            title="Interactive Loss Explorer",
            modality="threejs_html",
            narration="Explore step telemetry",
            bound_anchor_ids=["p1_eq1"],
            controls=[
                StoryboardControl(
                    name="stepSlider", label="Step", min_val=1, max_val=39, step=1, default_val=5
                )
            ],
            physics_regime="dissipative",
        ),
    ]
    if importlib.util.find_spec("manim") is not None:
        scenes.insert(
            0,
            StoryboardScene(
                scene_id="MomentumLossScene",
                title="Real Convergence Curve",
                modality="manim",
                narration="Compare GD vs Momentum using real repro_telemetry.npz",
                bound_anchor_ids=["p1_eq1"],
            ),
        )

    contract = GTEIRContract(
        task_id="paper_momentum_01",
        title="Momentum Optimization",
        source_type="paper",
        paper_anchors=[PaperAnchor(anchor_id="p1_eq1", section="Page 1", claim_text="Momentum update")],
        storyboard_scenes=scenes,
    )

    async with create_async_sqlite_saver(cfg) as saver:
        graph = build_paper2lab_graph(cfg, checkpointer=saver)
        res = await graph.ainvoke(
            {
                "task_id": "paper_momentum_01",
                "run_id": "e2e_run_01",
                "source_type": "paper",
                "source_path": str(paper_md),
                "workspace_dir": str(ws),
                "target_mode": "full_pipeline",
                "gt_eir": contract.model_dump(),
            },
            config={"configurable": {"thread_id": "thread_e2e_01"}},
        )

    assert res["last_exit_code"] == 0
    assert res["repro_metrics"]["mom_final_loss"] < res["repro_metrics"]["gd_final_loss"]
    assert res["last_probe_report"]["passed"] is True
    assert res["reward_breakdown"]["total_reward"] >= 0.70

    # Confirm ledger and trajectory artifacts persisted
    ledger = ExperimentLedger(cfg.paths.ledger_db)
    saved = ledger.get_run("e2e_run_01")
    assert saved is not None and saved["verified"] is True
    assert (cfg.paths.trajectories_dir / "dual_domain_trajectories.jsonl").exists()
