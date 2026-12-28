"""LangGraph state schema and GT-EIR (Ground-Truth Explorable Intermediate Representation) contract."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, model_validator


class PaperAnchor(BaseModel):
    """Traceable anchor extracted from a paper, book, or repository."""

    anchor_id: str
    section: str
    page: int | None = None
    equation_latex: str = ""
    claim_text: str


class CodeAnchor(BaseModel):
    """Code symbol anchor from a reproduction repository."""

    file_path: str
    symbol: str
    git_commit: str = "HEAD"
    tensor_shapes: dict[str, str] = Field(default_factory=dict)


class TelemetrySnapshot(BaseModel):
    """Verified metric and telemetry snapshot produced by Subgraph A (never fabricated)."""

    run_id: str
    metric_name: str
    data_uri: str
    param_grid: dict[str, Any] = Field(default_factory=dict)
    summary_metrics: dict[str, float] = Field(default_factory=dict)
    ledger_hash: str


class StoryboardControl(BaseModel):
    """Interactive control declaration for Three.js / HTML5 scenes."""

    name: str
    label: str
    min_val: float
    max_val: float
    step: float
    default_val: float


class StoryboardScene(BaseModel):
    """Storyboard scene specification for Subgraph B visual rendering."""

    scene_id: str
    title: str
    modality: Literal["manim", "threejs_html"]
    narration: str
    bound_anchor_ids: list[str] = Field(default_factory=list)
    bound_snapshot_runs: list[str] = Field(default_factory=list)
    controls: list[StoryboardControl] = Field(default_factory=list)
    physics_regime: Literal["conservative", "dissipative", "general"] = "general"


class GTEIRContract(BaseModel):
    """Ground-truth contract binding research reproduction (Subgraph A) to visual narration (Subgraph B)."""

    task_id: str
    title: str
    source_type: Literal["paper", "repo", "book"] = "paper"
    paper_anchors: list[PaperAnchor] = Field(default_factory=list)
    code_anchors: list[CodeAnchor] = Field(default_factory=list)
    telemetry_snapshots: list[TelemetrySnapshot] = Field(default_factory=list)
    storyboard_scenes: list[StoryboardScene] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_grounding(self) -> GTEIRContract:
        anchor_ids = {a.anchor_id for a in self.paper_anchors}
        snapshot_runs = {s.run_id for s in self.telemetry_snapshots}
        for scene in self.storyboard_scenes:
            if not scene.bound_anchor_ids and not scene.bound_snapshot_runs:
                raise ValueError(
                    f"Scene {scene.scene_id} binds no paper anchor or verified experiment run (GT-EIR violation)"
                )
            unknown_anchors = set(scene.bound_anchor_ids) - anchor_ids
            if unknown_anchors:
                raise ValueError(f"Scene {scene.scene_id} references unknown paper anchors: {unknown_anchors}")
            unknown_runs = set(scene.bound_snapshot_runs) - snapshot_runs
            if unknown_runs:
                raise ValueError(f"Scene {scene.scene_id} references unknown experiment runs: {unknown_runs}")
        return self


class ProbeReport(BaseModel):
    """Zero-token deterministic L1 probe report."""

    modality: Literal["manim", "threejs_html"]
    passed: bool
    overlap_pairs: list[dict[str, Any]] = Field(default_factory=list)
    out_of_bounds: list[dict[str, Any]] = Field(default_factory=list)
    console_errors: list[str] = Field(default_factory=list)
    interaction_verified: bool | None = None
    state_diff_score: float = 0.0
    diagnostic_summary: str = ""
    frame_paths: list[str] = Field(default_factory=list)


class Paper2LabState(TypedDict, total=False):
    """Shared global LangGraph StateGraph state."""

    # Task & provenance
    task_id: str
    run_id: str
    source_type: Literal["paper", "repo", "book"]
    source_path: str
    workspace_dir: str
    git_commit: str
    target_mode: Literal["repro_only", "visual_only", "full_pipeline"]

    # Planning & messages
    plan: list[dict[str, Any]]
    current_step_idx: int
    messages: Annotated[list[Any], add_messages]
    event_log: list[dict[str, Any]]

    # Dual-domain contract & artifacts
    gt_eir: dict[str, Any]
    repro_metrics: dict[str, float]
    repro_artifacts: list[str]
    visual_artifacts: list[str]

    # Compaction & circuit breakers
    last_exit_code: int
    last_log_path: str
    last_error_digest: str
    error_fingerprints: list[str]
    circuit_broken: bool
    reverify_requested: bool
    reverify_reason: str
    retry_count: int
    visual_retry_count: int
    auto_synthesize: bool
    last_repro_code: str
    last_visual_code: str
    total_tool_calls: int
    tokens_used: int
    token_budget: int

    # Two-stage probes & flywheel
    last_probe_report: dict[str, Any]
    last_critic_feedback: dict[str, Any]
    trajectory_steps: list[dict[str, Any]]
    reward_breakdown: dict[str, float]
    pending_approval: dict[str, Any] | None

    # Host-model fallback bridge (checkpoint suspend/resume without cloud API key)
    pending_host_requests: list[dict[str, Any]]
    host_responses: dict[str, Any]
    resume_from: str
    model_providers_used: list[str]
