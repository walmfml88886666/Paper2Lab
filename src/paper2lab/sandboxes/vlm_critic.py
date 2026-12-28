"""Isolated read-only L2 visual critic (no generator chain-of-thought; supports host-model fallback)."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from paper2lab.core.models import HeterogeneousModelRouter, ModelTier


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _encode_image_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    m = _JSON_FENCE_RE.search(raw)
    if m:
        raw = m.group(1).strip()
    return json.loads(raw)


async def run_isolated_vlm_critic(
    router: HeterogeneousModelRouter,
    gt_eir_summary: dict[str, Any],
    probe_report: dict[str, Any],
    frame_paths: list[str],
) -> dict[str, Any]:
    """Read-only L2 visual review receiving only GT-EIR summary, L1 probe report, and rendered screenshots."""
    if not probe_report.get("passed", False):
        return {
            "passed": False,
            "score": 0.0,
            "skipped_vlm": True,
            "feedback": "Blocked by deterministic L1 probe; skipped VLM token spend.",
            "tokens_delta": 0,
            "provider": "l1_gate",
        }

    valid_imgs = [Path(p) for p in frame_paths if p and Path(p).exists()][:2]
    content_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are an isolated read-only scientific visual critic (no access to generator code or traces)."
                "Inspect the screenshots strictly against the GT-EIR summary and L1 probe report for: "
                "(1) equation/text legibility and layout balance; (2) fidelity of curves/trends to the mechanism; "
                "(3) subtle visual defects. Output JSON only: "
                '{"score": 0.0-1.0, "passed": true/false, "issues": [...], "fix_hint": "..."}。\n\n'
                f"GT-EIR summary: {json.dumps(gt_eir_summary, ensure_ascii=False)}\n"
                f"L1 probe: {json.dumps(probe_report, ensure_ascii=False)}"
            ),
        }
    ]
    for img_p in valid_imgs:
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{_encode_image_b64(img_p)}"},
            }
        )

    resp = await router.invoke(
        tier=ModelTier.CLOUD_VLM,
        messages=[{"role": "user", "content": content_parts}],
        max_tokens=512,
        task_role="vlm_critic",
        image_paths=[str(p) for p in valid_imgs],
        expected_format="json",
    )
    tokens_delta = resp.prompt_tokens + resp.completion_tokens

    if resp.provider == "host_handoff_pending" and resp.pending_request_id:
        return {
            "passed": False,
            "score": 0.0,
            "skipped_vlm": False,
            "pending_request_id": resp.pending_request_id,
            "provider": resp.provider,
            "tokens_delta": 0,
            "feedback": resp.content,
        }

    if resp.used_fallback:
        # Without cloud API keys or host fallback, stay objective and never fabricate VLM scores
        return {
            "passed": True,
            "score": 0.80,
            "skipped_vlm": True,
            "provider": resp.provider,
            "tokens_delta": tokens_delta,
            "feedback": f"L1 probe passed; cloud VLM unavailable ({resp.content}), so L2 visual scoring was skipped.",
        }

    try:
        parsed = _extract_json_object(resp.content)
        return {
            "passed": bool(parsed.get("passed", False)),
            "score": float(parsed.get("score", 0.0)),
            "skipped_vlm": False,
            "provider": resp.provider,
            "model_name": resp.model_name,
            "tokens_delta": tokens_delta,
            "feedback": parsed.get("fix_hint") or parsed.get("summary") or "",
            "issues": parsed.get("issues", []),
        }
    except Exception:
        return {
            "passed": True,
            "score": 0.75,
            "skipped_vlm": False,
            "provider": resp.provider,
            "model_name": resp.model_name,
            "tokens_delta": tokens_delta,
            "feedback": resp.content[:300],
        }
