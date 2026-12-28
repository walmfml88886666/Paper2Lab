"""Global paths, budget breakers, permission policy, and heterogeneous model routing config."""

from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel, Field


def detect_chrome_executable() -> str | None:
    """Prefer an already-installed system Chrome/Chromium binary to avoid redundant browser downloads."""
    candidates = [
        "/opt/google/chrome/google-chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


class PathConfig(BaseModel):
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])

    @property
    def logs_dir(self) -> Path:
        return self.project_root / ".agent_logs"

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def ledger_db(self) -> Path:
        return self.data_dir / "ledger.db"

    @property
    def trajectories_dir(self) -> Path:
        return self.data_dir / "trajectories"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def project_rule_file(self) -> Path:
        return self.project_root / "PROJECT_RULE.md"

    @property
    def memory_index_file(self) -> Path:
        return self.data_dir / "MEMORY.md"

    def ensure_dirs(self) -> None:
        for d in (self.logs_dir, self.data_dir, self.trajectories_dir, self.artifacts_dir):
            d.mkdir(parents=True, exist_ok=True)


class BudgetConfig(BaseModel):
    max_step_retries: int = 3
    max_total_tool_calls: int = 15
    fingerprint_breaker_limit: int = 2
    max_smoke_seconds: int = 300
    max_log_summary_lines: int = 25
    compact_after_turns: int = 4
    auto_dream_max_bytes: int = 25_000
    manim_overlap_iou_threshold: float = 0.01
    manim_margin: float = 0.25


class ModelRoutingConfig(BaseModel):
    cloud_provider: str = os.getenv("SCI_CLOUD_PROVIDER", "openai")
    cloud_model: str = os.getenv("SCI_CLOUD_MODEL", "gpt-4o-mini")
    cloud_vlm_model: str = os.getenv("SCI_CLOUD_VLM_MODEL", "gpt-4o")
    local_model_endpoint: str = os.getenv("SCI_LOCAL_ENDPOINT", "http://127.0.0.1:8000/v1")
    local_model_name: str = os.getenv("SCI_LOCAL_MODEL", "qwen2.5-coder-1.5b-sci-v5")
    token_downgrade_ratio: float = 0.70


class AppConfig(BaseModel):
    paths: PathConfig = Field(default_factory=PathConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    models: ModelRoutingConfig = Field(default_factory=ModelRoutingConfig)
    chrome_executable: str | None = Field(default_factory=detect_chrome_executable)
    deny_tools: list[str] = Field(default_factory=list)


DEFAULT_CONFIG = AppConfig()
