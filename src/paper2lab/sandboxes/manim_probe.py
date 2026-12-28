"""Headless Manim renderer and L1 zero-token geometry overlap/OOB probe."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from paper2lab.core.context import compact_log
from paper2lab.core.state import ProbeReport


def compute_bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Compute IoU between two 2D axis-aligned bounding boxes (x_min, y_min, x_max, y_max)."""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / max(union, 1e-9)


def evaluate_scene_boxes(
    items: list[tuple[str, str, tuple[float, float, float, float]]],
    frame_half_w: float,
    frame_half_h: float,
    iou_threshold: float = 0.01,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Programmatically detect frame out-of-bounds and text/equation overlap collisions."""
    overlaps: list[dict[str, Any]] = []
    oob: list[dict[str, Any]] = []
    for name, cls_name, box in items:
        if box[0] < -frame_half_w or box[2] > frame_half_w or box[1] < -frame_half_h or box[3] > frame_half_h:
            oob.append(
                {
                    "object": name,
                    "class": cls_name,
                    "bbox": [round(v, 3) for v in box],
                    "safe_bounds": [
                        round(-frame_half_w, 3),
                        round(-frame_half_h, 3),
                        round(frame_half_w, 3),
                        round(frame_half_h, 3),
                    ],
                }
            )
    text_types = {"Text", "MathTex", "Tex", "DecimalNumber"}
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            n1, c1, b1 = items[i]
            n2, c2, b2 = items[j]
            if not (c1 in text_types or c2 in text_types):
                continue
            val = compute_bbox_iou(b1, b2)
            if val > iou_threshold:
                overlaps.append({"obj_a": n1, "obj_b": n2, "iou": round(val, 4)})
    return overlaps, oob


_PROBE_RUNNER_TEMPLATE = r'''
import importlib.util
import json
import sys
from pathlib import Path
from manim import Scene, config, Text, MathTex, Tex, DecimalNumber
from paper2lab.sandboxes.manim_probe import evaluate_scene_boxes

script_path = Path(sys.argv[1]).resolve()
scene_name = sys.argv[2]
media_dir = Path(sys.argv[3]).resolve()
probe_out = Path(sys.argv[4]).resolve()
iou_thresh = float(sys.argv[5])
margin = float(sys.argv[6])

config.media_dir = str(media_dir)
config.quality = "low_quality"
config.pixel_width = 854
config.pixel_height = 480
config.frame_rate = 15
config.disable_caching = True
config.write_to_movie = True

spec = importlib.util.spec_from_file_location("target_manim_scene", str(script_path))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
TargetCls = getattr(mod, scene_name)

def _bbox(m):
    pts = m.get_all_points()
    if pts is None or len(pts) == 0:
        return None
    x_min = float(m.get_left()[0])
    x_max = float(m.get_right()[0])
    y_min = float(m.get_bottom()[1])
    y_max = float(m.get_top()[1])
    if x_max - x_min < 1e-4 or y_max - y_min < 1e-4:
        return None
    return (x_min, y_min, x_max, y_max)

def _collect_checkable_items(mobjects):
    items = []
    def walk(m, prefix):
        if isinstance(m, (Text, MathTex, Tex, DecimalNumber)):
            b = _bbox(m)
            if b:
                lbl = getattr(m, "text", None) or getattr(m, "tex_string", None) or type(m).__name__
                items.append((f"{prefix}:{str(lbl)[:28]}", type(m).__name__, b))
            return
        subs = getattr(m, "submobjects", [])
        if subs and any(isinstance(s, (Text, MathTex, Tex, DecimalNumber)) or getattr(s, "submobjects", []) for s in subs):
            for idx, s in enumerate(subs):
                walk(s, f"{prefix}[{idx}]")
        else:
            b = _bbox(m)
            if b:
                items.append((prefix, type(m).__name__, b))
    for i, top in enumerate(mobjects):
        walk(top, f"mob_{i}_{type(top).__name__}")
    return items

snapshots = []
orig_wait = Scene.wait
orig_play = Scene.play

def _snapshot_scene(self, tag):
    fw = float(config.frame_width) / 2.0 - margin
    fh = float(config.frame_height) / 2.0 - margin
    items = _collect_checkable_items(self.mobjects)
    overlaps, oob = evaluate_scene_boxes(items, fw, fh, iou_threshold=iou_thresh)
    snapshots.append({"tag": tag, "item_count": len(items), "overlaps": overlaps, "oob": oob})

def patched_play(self, *args, **kwargs):
    res = orig_play(self, *args, **kwargs)
    _snapshot_scene(self, f"after_play_{len(snapshots)}")
    return res

def patched_wait(self, *args, **kwargs):
    res = orig_wait(self, *args, **kwargs)
    _snapshot_scene(self, f"after_wait_{len(snapshots)}")
    return res

Scene.play = patched_play
Scene.wait = patched_wait

scene = TargetCls()
scene.render()
if not snapshots:
    _snapshot_scene(scene, "final")

last_frame = scene.renderer.get_frame()
from PIL import Image
img_path = media_dir / f"{scene_name}_last_frame.png"
Image.fromarray(last_frame).save(img_path)

probe_out.write_text(json.dumps({
    "snapshots": snapshots,
    "last_frame_path": str(img_path),
    "movie_file_path": str(getattr(scene.renderer.file_writer, "movie_file_path", "")),
}, ensure_ascii=False, indent=2), encoding="utf-8")
'''


def run_manim_with_l1_probe(
    script_path: Path,
    scene_name: str,
    artifacts_dir: Path,
    logs_dir: Path,
    run_id: str,
    iou_threshold: float = 0.01,
    margin: float = 0.25,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """Render a Manim scene and run L1 overlap, out-of-bounds, and pixel-variance checks."""
    media_dir = artifacts_dir / run_id / "manim"
    media_dir.mkdir(parents=True, exist_ok=True)
    probe_runner = media_dir / "_probe_runner.py"
    probe_out = media_dir / f"{scene_name}_probe.json"
    probe_runner.write_text(_PROBE_RUNNER_TEMPLATE, encoding="utf-8")

    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(probe_runner),
                str(script_path),
                scene_name,
                str(media_dir),
                str(probe_out),
                str(iou_threshold),
                str(margin),
            ],
            cwd=str(script_path.parent),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        exit_code = proc.returncode
        combined = f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
    except subprocess.TimeoutExpired:
        exit_code = 124
        combined = f"[TIMEOUT] Manim render exceeded {timeout_seconds}s"

    compacted = compact_log(combined, logs_dir, run_id, f"manim_{scene_name}", exit_code)
    if exit_code != 0 or not probe_out.exists():
        report = ProbeReport(
            modality="manim",
            passed=False,
            console_errors=[compacted["digest"]],
            diagnostic_summary=f"Manim render or LaTeX compile failed (exit={exit_code}): {compacted['error_fingerprint']}",
        )
        return {"report": report.model_dump(), "compacted_log": compacted, "movie_path": ""}

    raw_probe = json.loads(probe_out.read_text(encoding="utf-8"))
    all_overlaps: list[dict[str, Any]] = []
    all_oob: list[dict[str, Any]] = []
    for snap in raw_probe.get("snapshots", []):
        for ov in snap.get("overlaps", []):
            all_overlaps.append({"tag": snap["tag"], **ov})
        for ob in snap.get("oob", []):
            all_oob.append({"tag": snap["tag"], **ob})

    frame_path = raw_probe.get("last_frame_path", "")
    pixel_std = 0.0
    if frame_path and Path(frame_path).exists():
        arr = np.asarray(Image.open(frame_path), dtype=np.float32)
        pixel_std = float(arr.std())

    blank_error = [] if pixel_std > 1.5 else [f"Final frame pixel std is too low ({pixel_std:.2f}); likely blank or black canvas"]
    passed = (len(all_overlaps) == 0) and (len(all_oob) == 0) and (len(blank_error) == 0)

    diag_parts = []
    if all_overlaps:
        diag_parts.append(f"Detected {len(all_overlaps)} overlapping element pair(s) (first: {all_overlaps[0]})")
    if all_oob:
        diag_parts.append(f"Detected {len(all_oob)} out-of-bounds element(s) (first: {all_oob[0]})")
    if blank_error:
        diag_parts.append(blank_error[0])
    if passed:
        diag_parts.append(f"L1 geometry probe passed: 0 overlaps, 0 out-of-bounds, frame std={pixel_std:.2f}")

    report = ProbeReport(
        modality="manim",
        passed=passed,
        overlap_pairs=all_overlaps,
        out_of_bounds=all_oob,
        console_errors=blank_error,
        state_diff_score=round(pixel_std, 3),
        diagnostic_summary="；".join(diag_parts),
        frame_paths=[frame_path] if frame_path else [],
    )
    return {
        "report": report.model_dump(),
        "compacted_log": compacted,
        "movie_path": raw_probe.get("movie_file_path", ""),
    }
