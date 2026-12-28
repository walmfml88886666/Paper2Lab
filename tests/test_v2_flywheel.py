"""Unit tests for V2 autonomous repair loop, decoupled GRPO rollout, and host config export."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from paper2lab.adapters.host_configs import generate_multi_host_configs
from paper2lab.config import AppConfig, BudgetConfig, ModelRoutingConfig, PathConfig
from paper2lab.core.models import ModelResponse, ModelTier
from paper2lab.core.state import GTEIRContract, PaperAnchor, StoryboardScene
from paper2lab.memory.store import VerifiedExperienceStore
from paper2lab.post_training.rollout_env import DualDomainRolloutEnv, DualDomainTask, compute_grpo_advantages
from paper2lab.subgraphs.orchestrator import build_paper2lab_graph, create_async_sqlite_saver


def test_rollout_env_evaluates_real_sandbox_and_computes_grpo_advantages():
    env = DualDomainRolloutEnv()
    task = DualDomainTask(
        task_id="repro_fix_01",
        domain="repro",
        prompt="Fix ZeroDivisionError in repro_main.py",
        scene_or_entry="repro_main.py",
    )
    bad_cand = "import json\nx = 1 / 0\n"
    good_cand = (
        "import json\n"
        "metrics = {'loss': 0.05}\n"
        "with open('metrics.json', 'w') as f:\n"
        "    json.dump(metrics, f)\n"
        "print('OK', metrics)\n"
    )
    res = env.evaluate_group(task, [bad_cand, good_cand])
    assert res["group_size"] == 2
    assert res["rewards"][0] == 0.0
    assert res["rewards"][1] == 1.0
    assert res["advantages"][0] < 0 < res["advantages"][1]
    assert compute_grpo_advantages([1.0, 1.0]) == [0.0, 0.0]


@pytest.mark.asyncio
async def test_autonomous_self_repair_reflection_loop(tmp_path: Path, monkeypatch):
    ws = tmp_path / "auto_ws"
    ws.mkdir()
    paper = ws / "paper.md"
    paper.write_text("# Toy Decay\n$$x_{t+1} = 0.9 x_t$$\n", encoding="utf-8")

    # Seed a script with NameError to verify in-graph repair writes M- and trajectory_steps
    (ws / "repro_main.py").write_text("print(undefined_var)\n", encoding="utf-8")

    fixed_repro = (
        "```python\n"
        "import json, numpy as np\n"
        "vals = np.array([1.0, 0.81, 0.6561])\n"
        "np.savez('repro_telemetry.npz', vals=vals)\n"
        "with open('metrics.json', 'w') as f:\n"
        "    json.dump({'final_val': float(vals[-1])}, f)\n"
        "print('FIXED_OK')\n"
        "```\n"
    )

    async def fake_invoke(self, tier, messages, max_tokens=1024, temperature=0.2, **_kwargs):
        return ModelResponse(
            tier=tier,
            model_name="mock-local-fixer",
            content=fixed_repro,
            prompt_tokens=120,
            completion_tokens=45,
            used_fallback=False,
        )

    from paper2lab.core.models import HeterogeneousModelRouter

    monkeypatch.setattr(HeterogeneousModelRouter, "invoke", fake_invoke)

    cfg = AppConfig(
        paths=PathConfig(project_root=tmp_path),
        budget=BudgetConfig(max_step_retries=3),
        models=ModelRoutingConfig(),
    )
    contract = GTEIRContract(
        task_id="auto_repair_task",
        title="Toy Decay",
        source_type="paper",
        paper_anchors=[PaperAnchor(anchor_id="p1_eq1", section="S1", claim_text="decay")],
        storyboard_scenes=[],
    )

    async with create_async_sqlite_saver(cfg) as saver:
        graph = build_paper2lab_graph(cfg, checkpointer=saver)
        res = await graph.ainvoke(
            {
                "task_id": "auto_repair_task",
                "run_id": "repair_run_01",
                "source_type": "paper",
                "source_path": str(paper),
                "workspace_dir": str(ws),
                "target_mode": "repro_only",
                "auto_synthesize": True,
                "gt_eir": contract.model_dump(),
            },
            config={"configurable": {"thread_id": "repair_thread_01"}},
        )

    assert res["last_exit_code"] == 0
    assert res["repro_metrics"]["final_val"] == pytest.approx(0.6561)
    assert len(res["trajectory_steps"]) >= 1
    assert res["trajectory_steps"][0]["is_repair"] is True
    store = VerifiedExperienceStore(cfg.paths.ledger_db)
    m_minus = [x for x in store.list_all() if x["channel"] == "M-"]
    assert len(m_minus) >= 1


def test_generate_multi_host_configs(tmp_path: Path):
    project_root = Path(__file__).resolve().parents[1]
    out = generate_multi_host_configs(project_root, tmp_path / "hosts")
    assert out["codex"].exists()
    assert out["chatgpt"].exists()
    assert out["deepseek_harness"].exists()
    assert "paper2lab" in out["codex"].read_text(encoding="utf-8")
    assert json.loads(out["chatgpt"].read_text(encoding="utf-8"))["transport"] == "streamable_http"
