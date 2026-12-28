"""Trajectory JSONL logger and SFT/GRPO training dataset exporter."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def record_trajectory(
    trajectories_dir: Path,
    run_id: str,
    task_id: str,
    domain: str,
    steps: list[dict[str, Any]],
    reward_breakdown: dict[str, float],
    gt_eir: dict[str, Any],
) -> Path:
    """Persist dual-domain execution trajectories as JSONL tagged for SFT/DPO/GRPO."""
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    out_file = trajectories_dir / f"{domain}_trajectories.jsonl"
    record = {
        "run_id": run_id,
        "task_id": task_id,
        "domain": domain,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "reward": reward_breakdown,
        "is_positive": reward_breakdown.get("total_reward", 0.0) >= 0.70,
        "gt_eir": gt_eir,
        "steps": steps,
    }
    with out_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out_file


def export_minimind_sft_samples(trajectories_file: Path, output_sft_jsonl: Path) -> int:
    """Filter high-reward dual-domain trajectories into SFT conversation format."""
    if not trajectories_file.exists():
        return 0
    count = 0
    output_sft_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with trajectories_file.open("r", encoding="utf-8") as src, output_sft_jsonl.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            item = json.loads(line)
            if not item.get("is_positive"):
                continue
            for step in item.get("steps", []):
                if step.get("prompt") and step.get("completion"):
                    sft_row = {
                        "conversations": [
                            {"role": "user", "content": step["prompt"]},
                            {"role": "assistant", "content": step["completion"]},
                        ],
                        "reward": item["reward"]["total_reward"],
                    }
                    dst.write(json.dumps(sft_row, ensure_ascii=False) + "\n")
                    count += 1
    return count
