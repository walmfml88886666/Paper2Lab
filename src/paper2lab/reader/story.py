"""Offline bilingual lessons. Render only typed data, never user-provided JS."""
import hashlib
import io
import json
import math
import re
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from paper2lab.memory.ledger import ExperimentLedger


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class Scene(Strict):
    role: Literal["problem", "method", "detail", "evidence", "limits"]
    title: tuple[str, str]
    body: tuple[str, str]
    focus: str = Field(min_length=1, max_length=70)
    anchor: str = Field(min_length=1, max_length=100)
    visual: Literal["flow", "bars", "paths", "steps", "map", "decay", "shrink", "spiral", "tangent", "door", "view"] = "flow"
    labels: list[str] = Field(min_length=2, max_length=4)
    keys: list[str] = Field(default_factory=list)
    unit: Literal["", "%", "fraction"] = ""
    cell_size: float = Field(default=1, gt=0)
    seconds: int = Field(default=12, ge=8, le=60)

    @model_validator(mode="after")
    def check(self):
        for (primary, secondary), lengths in [(self.title, (60, 60)), (self.body, (200, 200))]:
            if not primary.strip() or not secondary.strip() or not re.search("[a-zA-Z]", secondary):
                raise ValueError("Both caption tracks must be non-empty, with Latin text in the secondary track")
            if len(primary) > lengths[0] or len(secondary) > lengths[1]:
                raise ValueError(f"Caption track exceeds length limits {lengths}")
        if any(not x or len(x) > 38 for x in self.labels):
            raise ValueError("Each legend label must be 1-38 characters")
        expected = {"flow": 0, "bars": len(self.labels), "paths": len(self.labels), "steps": len(self.labels), "map": 4}
        if len(self.keys) != expected.get(self.visual, 0) or (self.visual == "map" and len(self.labels) != 4):
            raise ValueError("Data keys length must match legend labels")
        return self


class Lesson(Strict):
    topic: str = Field(min_length=1, max_length=42)
    source: str = Field(min_length=3, max_length=500)
    run_id: str = ""
    scenes: list[Scene] = Field(min_length=5, max_length=15)

    @model_validator(mode="after")
    def check(self):
        roles = [s.role for i, s in enumerate(self.scenes) if not i or self.scenes[i-1].role != s.role]
        if roles != ["problem", "method", "detail", "evidence", "limits"] or self.scenes[-1].role != "limits":
            raise ValueError("Scenes must follow problem -> method -> detail -> evidence -> limits order")
        if self.run_id and not any(s.keys and s.role == "evidence" for s in self.scenes):
            raise ValueError("Experiment lessons must bind comparison data in an evidence scene")
        if not self.run_id and any(s.keys for s in self.scenes):
            raise ValueError("Missing experiment run_id for data-backed visual")
        return self


def snapshot(path: Path, scenes: list[Scene]) -> tuple[dict, str]:
    import zipfile
    if path.suffix != ".npz" or path.stat().st_size > 64_000_000:
        raise ValueError("Export a compact NPZ snapshot first")
    raw = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(x.file_size for x in archive.infolist()) > 64_000_000:
            raise ValueError("Snapshot exceeds size limit")
    data = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        for scene in scenes:
            if scene.visual not in ("paths", "steps", "map"):
                continue
            for i, k in enumerate(scene.keys):
                a = arrays[k]
                if a.ndim != 2 or min(a.shape) < 2 or a.size > 50000 or a.dtype.kind not in "buif" or not np.isfinite(a).all():
                    raise ValueError(f"Expected finite 2D array for key {k}")
                if scene.visual == "map" and i < 2:
                    if i and a.shape != arrays[scene.keys[0]].shape:
                        raise ValueError("Background grid shapes must match")
                elif a.shape[1] != 2:
                    raise ValueError("Trajectory arrays must have shape N x 2")
                data[k] = a.tolist()
    return data, hashlib.sha256(raw).hexdigest()


def render(lesson: Lesson, ledger: ExperimentLedger | None = None) -> str:
    doc = lesson.model_dump()
    doc.update(metrics={}, arrays={}, sha256="")
    if lesson.run_id:
        run = ledger.get_run(lesson.run_id) if ledger else None
        if not run or not run["verified"] or run["ledger_hash"] != ExperimentLedger.compute_ledger_hash(
                run["metrics"], run["data_uri"]):
            raise ValueError("No verified experiment record found")
        path = Path(run["data_uri"])
        for scene in lesson.scenes:
            if scene.visual == "bars":
                for key in scene.keys:
                    v = run["metrics"][key]
                    if not math.isfinite(v) or v < 0:
                        raise ValueError("Bar charts require finite non-negative values")
                    if (scene.unit == "fraction" and v > 1) or (scene.unit == "%" and v > 100):
                        raise ValueError("Percentage or fraction value out of range")
                    doc["metrics"][key] = v
        if any(s.visual in ("paths", "steps", "map") for s in lesson.scenes):
            doc["arrays"], doc["sha256"] = snapshot(path, lesson.scenes)
            if run["config"].get("npz_sha256", doc["sha256"]) != doc["sha256"]:
                raise ValueError("Snapshot hash mismatch")
        doc["ledger"] = run["ledger_hash"]
    template = Path(__file__).with_name("player.html").read_text(encoding="utf-8")
    payload = json.dumps(doc, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return template.replace("/*LESSON*/", payload)
