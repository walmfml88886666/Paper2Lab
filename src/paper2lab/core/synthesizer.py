"""Autonomous code synthesis and repair guided by 4-zone prefix caching and M+/M- experience."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from paper2lab.config import AppConfig
from paper2lab.core.context import build_cached_prompt_blocks
from paper2lab.core.models import HeterogeneousModelRouter
from paper2lab.memory.store import VerifiedExperienceStore


_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)


def validate_synthesized_python(code: str, existing_code: str = "") -> tuple[bool, str]:
    """Block pure JSON/dict literals, syntax errors, or destructive truncation from overwriting scripts."""
    stripped = (code or "").strip()
    if not stripped:
        return False, "empty_code"
    try:
        tree = ast.parse(stripped)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg}"
    if not tree.body:
        return False, "empty_ast"
    # Reject JSON objects/lists/constants disguised as Python (which silently exit 0 as bare expressions)
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
        val = tree.body[0].value
        if isinstance(val, (ast.Dict, ast.List, ast.Tuple, ast.Set, ast.Constant)):
            return False, "non_executable_literal_only"
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            json.loads(stripped)
            return False, "json_payload_not_python"
        except Exception:
            pass
    has_struct = any(
        isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AugAssign))
        for n in ast.walk(tree)
    )
    if not has_struct:
        return False, "missing_executable_structure"
    old_s = (existing_code or "").strip()
    if len(old_s) >= 200 and any(tok in old_s for tok in ("def ", "class ", "import ")):
        has_defs_or_imports = any(
            isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            for n in ast.walk(tree)
        )
        if not has_defs_or_imports or len(stripped) < max(60, int(len(old_s) * 0.15)):
            return False, "destructive_shrink_rejected"
    return True, "ok"


def extract_code_block(text: str, fallback_prefix: str = "") -> str:
    """Extract raw source code from a model completion by stripping Markdown fences."""
    matches = _CODE_FENCE_RE.findall(text or "")
    if matches:
        return max(matches, key=len).strip() + "\n"
    stripped = (text or "").strip()
    if fallback_prefix and not stripped.startswith(fallback_prefix):
        return stripped
    return stripped + ("\n" if stripped else "")


def _load_text_safe(path: Path, max_chars: int = 4000) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")[:max_chars]


async def synthesize_or_repair_artifact(
    *,
    cfg: AppConfig,
    router: HeterogeneousModelRouter,
    store: VerifiedExperienceStore,
    task_role: str,
    domain: str,
    goal_instruction: str,
    gt_eir: dict[str, Any],
    recent_events: list[dict[str, Any]],
    error_fingerprint: str = "",
    dynamic_observation: str = "",
    existing_code: str = "",
    tokens_used: int = 0,
    token_budget: int = 100_000,
) -> dict[str, Any]:
    """Assemble 4-zone cached context and invoke the model router to synthesize or repair code."""
    rule_text = _load_text_safe(cfg.paths.project_rule_file, max_chars=2500)
    memory_text = _load_text_safe(cfg.paths.memory_index_file, max_chars=cfg.budget.auto_dream_max_bytes)

    exp_hints: list[dict[str, Any]] = []
    if error_fingerprint:
        exp_hints.extend(store.query_by_fingerprint(error_fingerprint))
    if domain in {"repro", "manim", "threejs"}:
        exp_hints.extend(store.query_top_patterns(domain=domain, channel="M+", limit=3))  # type: ignore[arg-type]

    obs_parts = [
        f"[GOAL]\n{goal_instruction}",
        f"[GT_EIR]\n{json.dumps(gt_eir, ensure_ascii=False)[:3500]}",
    ]
    if exp_hints:
        obs_parts.append(f"[VERIFIED_EXPERIENCE_HINTS]\n{json.dumps(exp_hints[:4], ensure_ascii=False)[:1500]}")
    if existing_code:
        obs_parts.append(f"[EXISTING_CODE_SNIPPET]\n{existing_code[:3500]}")
    if dynamic_observation:
        obs_parts.append(f"[DIAGNOSTIC_OBSERVATION]\n{dynamic_observation[:2500]}")

    blocks = build_cached_prompt_blocks(
        system_prompt=(
            "You are the Paper2Lab dual-domain reproduction and visual code synthesizer."
            "Strictly obey GT-EIR grounding: never fabricate metrics; output complete runnable code only."
        ),
        core_tools_schema=[
            {"name": "inspect_paper_sources"},
            {"name": "execute_repro_experiment"},
            {"name": "render_and_probe_manim"},
            {"name": "render_and_probe_threejs"},
        ],
        deferred_tool_names=["audit_experiment_consistency", "consolidate_memory_auto_dream"],
        project_rule_text=rule_text or "1. Never hard-code fabricated experimental numbers.",
        memory_index_text=memory_text,
        recent_events=recent_events,
        dynamic_tail="\n\n".join(obs_parts),
        max_memory_bytes=cfg.budget.auto_dream_max_bytes,
    )

    tier = router.select_tier(task_role=task_role, tokens_used=tokens_used, token_budget=token_budget)
    is_repair = bool(error_fingerprint or dynamic_observation) or task_role in {"code_fix", "layout_patch"}
    resp = await router.invoke(
        tier=tier,
        messages=[
            {"role": "system", "content": blocks["zones"]["zone1_static"] + "\n" + blocks["zones"]["zone3_semi_static"]},
            {"role": "user", "content": blocks["zones"]["zone4_dynamic"]},
        ],
        max_tokens=2048,
        temperature=0.22 if is_repair else 0.15,
        task_role=task_role,
        expected_format="code_block",
    )
    if resp.used_fallback or not resp.content.strip():
        return {
            "synthesized": False,
            "used_fallback": True,
            "prefix_hash": blocks["prefix_hash"],
            "prompt": blocks["zones"]["zone4_dynamic"],
            "completion": "",
            "code": "",
            "tokens_delta": 0,
            "reason": resp.content,
            "provider": resp.provider,
            "pending_request_id": resp.pending_request_id,
        }

    code = extract_code_block(resp.content)
    if domain in {"repro", "manim"}:
        ok, reason = validate_synthesized_python(code, existing_code=existing_code)
        if not ok:
            return {
                "synthesized": False,
                "used_fallback": False,
                "prefix_hash": blocks["prefix_hash"],
                "prompt": blocks["zones"]["zone4_dynamic"],
                "completion": resp.content,
                "code": "",
                "tokens_delta": resp.prompt_tokens + resp.completion_tokens,
                "model_name": resp.model_name,
                "tier": resp.tier.value,
                "provider": resp.provider,
                "reason": f"{domain}_guard_rejected:{reason}",
                "pending_request_id": "",
            }
    return {
        "synthesized": bool(code.strip()),
        "used_fallback": False,
        "prefix_hash": blocks["prefix_hash"],
        "prompt": blocks["zones"]["zone4_dynamic"],
        "completion": resp.content,
        "code": code,
        "tokens_delta": resp.prompt_tokens + resp.completion_tokens,
        "model_name": resp.model_name,
        "tier": resp.tier.value,
        "provider": resp.provider,
        "pending_request_id": "",
    }
