"""Host-model fallback bridge tests: cloud key parsing, MCP Sampling, and suspend/resume."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from paper2lab.config import AppConfig, BudgetConfig, ModelRoutingConfig, PathConfig
from paper2lab.core.models import (
    HeterogeneousModelRouter,
    HostModelBridge,
    ModelResponse,
    ModelTier,
    resolve_cloud_api,
    use_host_bridge,
)
from paper2lab.core.state import GTEIRContract, PaperAnchor, StoryboardControl, StoryboardScene
from paper2lab.subgraphs.orchestrator import build_paper2lab_graph, create_async_sqlite_saver


def test_resolve_cloud_api_supports_openai_deepseek_gemini(monkeypatch):
    cfg = ModelRoutingConfig()
    for k in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY", "SCI_CLOUD_BASE_URL", "SCI_CLOUD_MODEL", "SCI_CLOUD_VLM_MODEL"):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    ep, model, key = resolve_cloud_api(cfg, ModelTier.CLOUD_PLANNER)
    assert "generativelanguage.googleapis.com" in ep
    assert model == "gemini-2.5-flash"
    assert key == "gem-test"

    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test")
    ep, model, key = resolve_cloud_api(cfg, ModelTier.CLOUD_PLANNER)
    assert "api.deepseek.com" in ep
    assert model == "deepseek-chat"
    assert key == "ds-test"

    monkeypatch.setenv("OPENAI_API_KEY", "oa-test")
    ep, model, key = resolve_cloud_api(cfg, ModelTier.CLOUD_VLM)
    assert "api.openai.com" in ep
    assert model == cfg.cloud_vlm_model
    assert key == "oa-test"


@pytest.mark.asyncio
async def test_mcp_sampling_used_when_no_cloud_key(monkeypatch):
    for k in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    called = []

    async def fake_sampling(req):
        called.append(req)
        return ModelResponse(
            tier=ModelTier.HOST_MODEL,
            model_name="antigravity-helium",
            content="print('from-host-sampling')",
            provider="mcp_sampling",
            used_fallback=False,
        )

    router = HeterogeneousModelRouter(ModelRoutingConfig())
    bridge = HostModelBridge(sampling_callback=fake_sampling, capture_pending=True)
    with use_host_bridge(bridge):
        resp = await router.invoke(
            tier=ModelTier.CLOUD_PLANNER,
            messages=[{"role": "user", "content": "write code"}],
            task_role="planner",
        )
    assert len(called) == 1
    assert resp.tier == ModelTier.HOST_MODEL
    assert resp.provider == "mcp_sampling"
    assert resp.model_name == "antigravity-helium"
    assert resp.used_fallback is False


@pytest.mark.asyncio
async def test_local_fixer_falls_back_to_host_bridge_when_offline(monkeypatch):
    router = HeterogeneousModelRouter(
        ModelRoutingConfig(local_model_endpoint="http://127.0.0.1:1/v1")
    )
    bridge = HostModelBridge(capture_pending=True, fallback_on_local_error=True)
    with use_host_bridge(bridge):
        resp = await router.invoke(
            tier=ModelTier.LOCAL_FIXER,
            messages=[{"role": "user", "content": "fix syntax"}],
            task_role="syntax_fix",
        )
    assert resp.provider == "host_handoff_pending"
    assert resp.pending_request_id.startswith("hm_")
    assert len(bridge.pending_requests) == 1


@pytest.mark.asyncio
async def test_full_pipeline_pause_and_resume_with_host_model_handoff(tmp_path: Path, monkeypatch):
    for k in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    ws = tmp_path / "handoff_ws"
    ws.mkdir()
    paper = ws / "paper.md"
    paper.write_text("# Toy Decay\n$$x_{t+1} = 0.5 x_t$$\n", encoding="utf-8")

    cfg = AppConfig(
        paths=PathConfig(project_root=tmp_path),
        budget=BudgetConfig(max_step_retries=2),
        models=ModelRoutingConfig(local_model_endpoint="http://127.0.0.1:1/v1"),
    )
    contract = GTEIRContract(
        task_id="handoff_task",
        title="Toy Decay",
        source_type="paper",
        paper_anchors=[PaperAnchor(anchor_id="p1_eq1", section="S1", claim_text="x decays")],
        storyboard_scenes=[
            StoryboardScene(
                scene_id="DecayExplorer",
                title="Decay Slider",
                modality="threejs_html",
                narration="Interactive decay",
                bound_anchor_ids=["p1_eq1"],
                controls=[StoryboardControl(name="s", label="Step", min_val=0, max_val=3, step=1, default_val=1)],
            )
        ],
    )
    config = {"configurable": {"thread_id": "handoff_thread_01"}}

    async with create_async_sqlite_saver(cfg) as saver:
        graph = build_paper2lab_graph(cfg, checkpointer=saver)

        # Round 1: no API key -> suspend at repro_synthesize
        b1 = HostModelBridge(capture_pending=True)
        with use_host_bridge(b1):
            st1 = await graph.ainvoke(
                {
                    "task_id": "handoff_task",
                    "run_id": "handoff_run_01",
                    "source_type": "paper",
                    "source_path": str(paper),
                    "workspace_dir": str(ws),
                    "target_mode": "full_pipeline",
                    "auto_synthesize": True,
                    "gt_eir": contract.model_dump(),
                    "host_responses": {},
                    "pending_host_requests": [],
                    "resume_from": "",
                },
                config=config,
            )
        assert st1["resume_from"] == "repro_synthesize"
        assert len(st1["pending_host_requests"]) == 1
        req1 = st1["pending_host_requests"][0]

        repro_reply = (
            "```python\n"
            "import json, numpy as np\n"
            "vals = np.array([1.0, 0.5, 0.25, 0.125])\n"
            "np.savez('repro_telemetry.npz', vals=vals)\n"
            "with open('repro_telemetry.json', 'w') as f: json.dump({'vals': vals.tolist()}, f)\n"
            "with open('metrics.json', 'w') as f: json.dump({'final': float(vals[-1])}, f)\n"
            "```\n"
        )
        responses = {req1["request_id"]: {"content": repro_reply, "model_name": "helium"}}

        # Round 2: supply repro code -> run experiment & ledger -> suspend at director_synthesize
        b2 = HostModelBridge(capture_pending=True, prefilled_responses=responses)
        with use_host_bridge(b2):
            st2 = await graph.ainvoke(
                {"host_responses": responses, "pending_host_requests": [], "resume_from": st1["resume_from"]},
                config=config,
            )
        assert st2["last_exit_code"] == 0
        assert st2["repro_metrics"]["final"] == pytest.approx(0.125)
        assert st2["resume_from"] == "director_synthesize"
        req2 = st2["pending_host_requests"][0]

        html_reply = """```html
<!DOCTYPE html><html><body style="margin:0;background:#111;color:#fff">
<input id="s" type="range" min="0" max="3" step="1" value="1"/>
<canvas id="c" width="600" height="300"></canvas>
<script>
const vals=[1.0,0.5,0.25,0.125];
const ctx=document.getElementById('c').getContext('2d');
function draw(i){
  window.__SIM_STATE__={idx:i,v:vals[i]};
  ctx.fillStyle='#101828'; ctx.fillRect(0,0,600,300);
  ctx.fillStyle='#38bdf8'; ctx.fillRect(40,260-vals[i]*200,120+i*110,vals[i]*200);
}
draw(1);
document.getElementById('s').addEventListener('input',e=>draw(Number(e.target.value)));
</script></body></html>
```"""
        responses[req2["request_id"]] = {"content": html_reply, "model_name": "helium"}

        # Round 3: supply HTML -> run Playwright L1 probe -> suspend at l2_critic with screenshot paths
        b3 = HostModelBridge(capture_pending=True, prefilled_responses=responses)
        with use_host_bridge(b3):
            st3 = await graph.ainvoke(
                {"host_responses": responses, "pending_host_requests": [], "resume_from": st2["resume_from"]},
                config=config,
            )
        assert st3["last_probe_report"]["passed"] is True
        assert st3["resume_from"] == "l2_critic"
        req3 = st3["pending_host_requests"][0]
        assert len(req3["image_paths"]) >= 1
        assert "data:image/png;base64" not in json.dumps(req3["messages"])

        responses[req3["request_id"]] = {
            "content": '```json\n{"score": 0.92, "passed": true, "issues": [], "fix_hint": "looks clear"}\n```',
            "model_name": "helium",
        }

        # Round 4: supply critic JSON -> finalize with non-empty trajectory_steps
        b4 = HostModelBridge(capture_pending=True, prefilled_responses=responses)
        with use_host_bridge(b4):
            st4 = await graph.ainvoke(
                {"host_responses": responses, "pending_host_requests": [], "resume_from": st3["resume_from"]},
                config=config,
            )
        assert not st4.get("pending_host_requests")
        assert st4["last_critic_feedback"]["score"] == pytest.approx(0.92)
        assert st4["last_critic_feedback"]["provider"] == "host_model_handoff"
        assert "host_model_handoff" in st4["model_providers_used"]
        assert len(st4["trajectory_steps"]) == 2
        assert st4["reward_breakdown"]["total_reward"] >= 0.85

        traj_file = cfg.paths.trajectories_dir / "dual_domain_trajectories.jsonl"
        rows = [json.loads(ln) for ln in traj_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 1 and len(rows[0]["steps"]) == 2
