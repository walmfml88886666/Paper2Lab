"""Standard MCP server exposing Paper2Lab dual-domain tools to AI hosts."""

from __future__ import annotations

import base64
import json
import uuid
from pathlib import Path
from typing import Any, Literal

import mcp.types as mcp_types
from mcp.server.mcpserver import Context, MCPServer

from paper2lab.config import DEFAULT_CONFIG
from paper2lab.core.models import (
    HostModelBridge,
    HostModelRequest,
    ModelResponse,
    ModelTier,
    use_host_bridge,
)
from paper2lab.core.state import GTEIRContract
from paper2lab.memory.auto_dream import run_auto_dream
from paper2lab.memory.ledger import ExperimentLedger
from paper2lab.memory.store import VerifiedExperienceStore
from paper2lab.sandboxes.manim_probe import run_manim_with_l1_probe
from paper2lab.sandboxes.python_runner import run_python_experiment
from paper2lab.sandboxes.threejs_probe import run_threejs_with_l1_probe
from paper2lab.subgraphs.orchestrator import build_paper2lab_graph, create_async_sqlite_saver
from paper2lab.subgraphs.research_repro import extract_paper_anchors

mcp = MCPServer("paper2lab")


@mcp.tool()
def inspect_paper_sources(source_path: str, max_pages: int = 8) -> str:
    """Parse a local paper (PDF/TeX/Markdown/TXT) or repository root into structured sections, LaTeX equations, and claim anchors."""
    p = Path(source_path).expanduser().resolve()
    if not p.exists():
        return json.dumps({"error": f"File not found: {p}"}, ensure_ascii=False)
    res = extract_paper_anchors(p, max_pages=max_pages)
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def build_bilingual_lesson(lesson_json: str) -> str:
    """Build an offline interactive dual-track HTML lesson. Pass lesson_json='{}' to inspect the schema. Bind a run_id to pull verified ledger metrics and NPZ arrays."""
    from paper2lab.reader.story import Lesson, render
    if lesson_json.strip() == "{}":
        return json.dumps(Lesson.model_json_schema(), ensure_ascii=False)
    lesson = Lesson.model_validate_json(lesson_json)
    paths = DEFAULT_CONFIG.paths
    html = render(lesson, ExperimentLedger(paths.ledger_db) if lesson.run_id else None)
    folder = paths.artifacts_dir / f"lesson_{uuid.uuid4().hex[:12]}"
    folder.mkdir(parents=True)
    target = folder / "index.html"
    target.write_text(html, encoding="utf-8")
    return json.dumps({"html": str(target), "run_id": lesson.run_id,
                       "seconds": sum(s.seconds for s in lesson.scenes),
                       "next": "render_and_probe_threejs"}, ensure_ascii=False)


@mcp.tool()
def execute_repro_experiment(
    script_path: str,
    task_id: str,
    run_id: str = "",
    timeout_seconds: int = 120,
) -> str:
    """Execute a reproduction script in an isolated workspace, micro-compact logs, fingerprint errors, and record the Experiment Ledger."""
    script = Path(script_path).expanduser().resolve()
    if not script.exists():
        return json.dumps({"error": f"Script not found: {script}"}, ensure_ascii=False)
    rid = run_id or f"run_{uuid.uuid4().hex[:8]}"
    DEFAULT_CONFIG.paths.ensure_dirs()
    res = run_python_experiment(
        script_path=script,
        workspace_dir=script.parent,
        logs_dir=DEFAULT_CONFIG.paths.logs_dir,
        run_id=rid,
        timeout_seconds=min(timeout_seconds, DEFAULT_CONFIG.budget.max_smoke_seconds),
    )
    if res["passed"]:
        ledger = ExperimentLedger(DEFAULT_CONFIG.paths.ledger_db)
        data_uri = res["npz_files"][0] if res["npz_files"] else str(script.parent / "metrics.json")
        res["ledger_hash"] = ledger.record_run(
            run_id=rid,
            task_id=task_id,
            source_type="paper",
            git_commit="HEAD",
            config={"script": str(script)},
            metrics=res.get("metrics", {}),
            data_uri=data_uri,
            verified=True,
        )
    res["run_id"] = rid
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def audit_experiment_consistency(run_id: str, claimed_metrics_json: str, rel_tol: float = 0.01) -> str:
    """Audit numeric claims cited in a report or animation against the SQLite Experiment Ledger."""
    ledger = ExperimentLedger(DEFAULT_CONFIG.paths.ledger_db)
    claimed = json.loads(claimed_metrics_json)
    return json.dumps(ledger.audit_numeric_consistency(run_id, claimed, rel_tol=rel_tol), ensure_ascii=False, indent=2)


@mcp.tool()
def render_and_probe_manim(script_path: str, scene_name: str, run_id: str = "") -> str:
    """Render a Manim animation and run the L1 zero-token geometry probe (overlap, out-of-bounds, blank-frame checks)."""
    script = Path(script_path).expanduser().resolve()
    rid = run_id or f"manim_{uuid.uuid4().hex[:8]}"
    DEFAULT_CONFIG.paths.ensure_dirs()
    res = run_manim_with_l1_probe(
        script_path=script,
        scene_name=scene_name,
        artifacts_dir=DEFAULT_CONFIG.paths.artifacts_dir,
        logs_dir=DEFAULT_CONFIG.paths.logs_dir,
        run_id=rid,
    )
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def render_and_probe_threejs(html_path: str, run_id: str = "") -> str:
    """Launch a Three.js/HTML5 interactive page in headless Chromium and run L1 console, blank-canvas, and slider-diff probes."""
    html = Path(html_path).expanduser().resolve()
    rid = run_id or f"threejs_{uuid.uuid4().hex[:8]}"
    DEFAULT_CONFIG.paths.ensure_dirs()
    res = run_threejs_with_l1_probe(
        html_path=html,
        artifacts_dir=DEFAULT_CONFIG.paths.artifacts_dir,
        run_id=rid,
        chrome_executable=DEFAULT_CONFIG.chrome_executable,
    )
    return json.dumps(res, ensure_ascii=False, indent=2)


def _make_mcp_sampling_callback(ctx: Context | None):
    """Return a callback forwarding LLM requests through MCP sampling/createMessage when supported by the host."""
    if ctx is None:
        return None
    caps = getattr(ctx, "client_capabilities", None)
    if caps is None or getattr(caps, "sampling", None) is None:
        return None
    session = getattr(ctx, "session", None)
    if session is None or not hasattr(session, "create_message"):
        return None

    async def _sample(req: HostModelRequest) -> ModelResponse | None:
        system_parts: list[str] = []
        sampling_messages: list[mcp_types.SamplingMessage] = []
        for msg in req.messages:
            role = str(msg.get("role", "user"))
            text = str(msg.get("content", ""))
            if role == "system":
                system_parts.append(text)
            else:
                sampling_messages.append(
                    mcp_types.SamplingMessage(
                        role="assistant" if role == "assistant" else "user",
                        content=mcp_types.TextContent(type="text", text=text),
                    )
                )
        for img_path_str in req.image_paths[:2]:
            img_p = Path(img_path_str)
            if img_p.exists():
                b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
                mime = "image/jpeg" if img_p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
                sampling_messages.append(
                    mcp_types.SamplingMessage(
                        role="user",
                        content=mcp_types.ImageContent(type="image", data=b64, mimeType=mime),
                    )
                )
        if not sampling_messages:
            return None
        res = await session.create_message(
            messages=sampling_messages,
            max_tokens=req.max_tokens,
            system_prompt="\n\n".join(system_parts) if system_parts else None,
            temperature=req.temperature,
        )
        content_obj = getattr(res, "content", None)
        if isinstance(content_obj, list):
            text_out = "\n".join(getattr(p, "text", "") for p in content_obj if getattr(p, "type", "") == "text")
        else:
            text_out = getattr(content_obj, "text", "") or ""
        if not text_out.strip():
            return None
        return ModelResponse(
            tier=ModelTier.HOST_MODEL,
            model_name=str(getattr(res, "model", None) or "host-sampling-model"),
            content=text_out,
            used_fallback=False,
            provider="mcp_sampling",
        )

    return _sample


@mcp.tool()
async def run_full_paper2lab_pipeline(
    task_id: str,
    source_path: str,
    workspace_dir: str,
    gt_eir_json: str,
    source_type: Literal["paper", "repo", "book"] = "paper",
    thread_id: str = "",
    host_responses_json: str = "",
    auto_synthesize: bool = True,
    ctx: Context | None = None,
) -> str:
    """Run the full LangGraph dual-domain pipeline: paper parsing -> sandbox reproduction -> GT-EIR grounding -> L1/L2 probes -> trajectory logging.

    Without a cloud API key, prefers MCP Sampling to invoke the host application's active model;
    if Sampling is unavailable, returns status='awaiting_host_model' with structured requests,
    allowing the host model to reply and resume the same checkpoint via thread_id and host_responses_json.
    """
    if not thread_id.strip() and gt_eir_json.strip() == "{}":
        return json.dumps(
            {
                "status": "schema",
                "gt_eir_schema": GTEIRContract.model_json_schema(),
                "hint": "Fill task_id, title, paper_anchors/telemetry_snapshots, and storyboard_scenes before invoking.",
            },
            ensure_ascii=False,
        )

    incoming_responses: dict[str, Any] = {}
    if host_responses_json.strip():
        parsed = json.loads(host_responses_json)
        if not isinstance(parsed, dict):
            return json.dumps({"error": "host_responses_json must be a JSON object {request_id: response}"}, ensure_ascii=False)
        incoming_responses = parsed

    async with create_async_sqlite_saver(DEFAULT_CONFIG) as saver:
        graph = build_paper2lab_graph(DEFAULT_CONFIG, checkpointer=saver)
        resuming = bool(thread_id.strip())
        if resuming:
            tid = thread_id.strip()
            config = {"configurable": {"thread_id": tid}}
            snapshot = await graph.aget_state(config)
            saved_values = dict(getattr(snapshot, "values", None) or {})
            if not saved_values:
                return json.dumps({"error": f"No resumable thread_id found: {tid}"}, ensure_ascii=False)
            merged_responses = dict(saved_values.get("host_responses") or {})
            merged_responses.update(incoming_responses)
            rid = str(saved_values.get("run_id") or f"pipe_{uuid.uuid4().hex[:8]}")
            graph_input: dict[str, Any] = {
                "host_responses": merged_responses,
                "pending_host_requests": [],
                "resume_from": str(saved_values.get("resume_from") or ""),
                "auto_synthesize": bool(saved_values.get("auto_synthesize", auto_synthesize)),
            }
        else:
            rid = f"pipe_{uuid.uuid4().hex[:8]}"
            tid = f"{task_id}_{rid}"
            config = {"configurable": {"thread_id": tid}}
            merged_responses = dict(incoming_responses)
            contract = GTEIRContract(**json.loads(gt_eir_json))
            graph_input = {
                "task_id": task_id,
                "run_id": rid,
                "source_type": source_type,
                "source_path": str(Path(source_path).expanduser().resolve()),
                "workspace_dir": str(Path(workspace_dir).expanduser().resolve()),
                "target_mode": "full_pipeline",
                "auto_synthesize": bool(auto_synthesize),
                "gt_eir": contract.model_dump(),
                "host_responses": merged_responses,
                "pending_host_requests": [],
                "resume_from": "",
            }

        bridge = HostModelBridge(
            sampling_callback=_make_mcp_sampling_callback(ctx),
            capture_pending=True,
            prefilled_responses=merged_responses,
        )
        with use_host_bridge(bridge):
            final_state: dict[str, Any] = await graph.ainvoke(graph_input, config=config)

    pending_reqs = final_state.get("pending_host_requests") or []
    providers = list(final_state.get("model_providers_used") or [])
    for p in bridge.providers_used:
        if p != "host_handoff_pending" and p not in providers:
            providers.append(p)

    if pending_reqs:
        return json.dumps(
            {
                "status": "awaiting_host_model",
                "run_id": rid,
                "thread_id": tid,
                "resume_from": final_state.get("resume_from", ""),
                "host_model_requests": pending_reqs,
                "model_providers_used": providers,
                "instructions": (
                    "No cloud API key was injected and this host did not advertise MCP sampling. "
                    "Execute each item in host_model_requests using your currently selected host model "
                    "(read any image_paths directly for visual review), then call run_full_paper2lab_pipeline "
                    "again with the same task_id/source_path/workspace_dir/gt_eir_json, thread_id, and "
                    "host_responses_json mapping {request_id: response_text}."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )

    return json.dumps(
        {
            "status": "completed",
            "run_id": rid,
            "thread_id": tid,
            "last_exit_code": final_state.get("last_exit_code"),
            "repro_metrics": final_state.get("repro_metrics"),
            "last_probe_report": final_state.get("last_probe_report"),
            "last_critic_feedback": final_state.get("last_critic_feedback"),
            "reward_breakdown": final_state.get("reward_breakdown"),
            "visual_artifacts": final_state.get("visual_artifacts"),
            "model_providers_used": providers,
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
def consolidate_memory_auto_dream() -> str:
    """Run Auto Dream consolidation: deduplicate verified M+/M- experience entries into a compact <25 KB MEMORY.md."""
    DEFAULT_CONFIG.paths.ensure_dirs()
    store = VerifiedExperienceStore(DEFAULT_CONFIG.paths.ledger_db)
    stats = run_auto_dream(
        store=store,
        memory_md_path=DEFAULT_CONFIG.paths.memory_index_file,
        max_bytes=DEFAULT_CONFIG.budget.auto_dream_max_bytes,
    )
    return json.dumps(stats, ensure_ascii=False, indent=2)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
