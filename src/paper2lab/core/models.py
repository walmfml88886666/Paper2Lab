"""Heterogeneous model router: cloud API, host-model fallback bridge (MCP Sampling / checkpoint handoff), and local SLM."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable
import httpx
from pydantic import BaseModel, Field

from paper2lab.config import ModelRoutingConfig


class ModelTier(str, Enum):
    CLOUD_PLANNER = "cloud_planner"
    CLOUD_VLM = "cloud_vlm"
    HOST_MODEL = "host_model"
    LOCAL_FIXER = "local_fixer"


class ModelResponse(BaseModel):
    tier: ModelTier
    model_name: str
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    used_fallback: bool = False
    provider: str = ""
    pending_request_id: str = ""


class HostModelRequest(BaseModel):
    """Normalized request handed back to the host chat model when no cloud API key or Sampling is available."""

    request_id: str
    node: str
    tier_requested: str
    task_role: str
    messages: list[dict[str, Any]]
    image_paths: list[str] = Field(default_factory=list)
    max_tokens: int = 1024
    temperature: float = 0.2
    expected_format: str = "text"


@dataclass
class HostModelBridge:
    """Runtime host-model fallback bridge (prefers MCP Sampling, then checkpoint suspend/resume)."""

    sampling_callback: Callable[[HostModelRequest], Awaitable[ModelResponse | None]] | None = None
    capture_pending: bool = False
    prefilled_responses: dict[str, dict[str, Any] | str] = field(default_factory=dict)
    pending_requests: list[HostModelRequest] = field(default_factory=list)
    providers_used: list[str] = field(default_factory=list)
    fallback_on_local_error: bool = True

    def record_provider(self, provider: str) -> None:
        if provider and provider not in self.providers_used:
            self.providers_used.append(provider)

    def lookup_prefilled(self, request_id: str) -> ModelResponse | None:
        if request_id not in self.prefilled_responses:
            return None
        raw = self.prefilled_responses[request_id]
        if isinstance(raw, str):
            content = raw
            model_name = "host-active-model"
            p_tok = 0
            c_tok = 0
        elif isinstance(raw, dict):
            content = str(raw.get("content", ""))
            model_name = str(raw.get("model_name") or "host-active-model")
            p_tok = int(raw.get("prompt_tokens", 0))
            c_tok = int(raw.get("completion_tokens", 0))
        else:
            return None
        if not content.strip():
            return None
        self.record_provider("host_model_handoff")
        return ModelResponse(
            tier=ModelTier.HOST_MODEL,
            model_name=model_name,
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            used_fallback=False,
            provider="host_model_handoff",
        )


_ACTIVE_HOST_BRIDGE: contextvars.ContextVar[HostModelBridge | None] = contextvars.ContextVar(
    "paper2lab_host_bridge", default=None
)
_ACTIVE_CALL_NODE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "paper2lab_call_node", default=""
)


def get_active_host_bridge() -> HostModelBridge | None:
    return _ACTIVE_HOST_BRIDGE.get()


def get_active_call_node() -> str:
    return _ACTIVE_CALL_NODE.get()


@contextlib.contextmanager
def use_host_bridge(bridge: HostModelBridge):
    token = _ACTIVE_HOST_BRIDGE.set(bridge)
    try:
        yield bridge
    finally:
        _ACTIVE_HOST_BRIDGE.reset(token)


@contextlib.contextmanager
def use_node_context(node_name: str):
    token = _ACTIVE_CALL_NODE.set(node_name)
    try:
        yield node_name
    finally:
        _ACTIVE_CALL_NODE.reset(token)


def _strip_data_urls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip large data:image base64 payloads, keeping clean text plus local image_paths pointers."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            text_parts = []
            img_count = 0
            for part in content:
                if not isinstance(part, dict):
                    text_parts.append(str(part))
                elif part.get("type") == "text":
                    text_parts.append(str(part.get("text", "")))
                elif part.get("type") == "image_url":
                    img_count += 1
            joined = "\n".join(p for p in text_parts if p)
            if img_count:
                joined += f"\n\n[Attached images: {img_count} file(s); see image_paths]"
            cleaned.append({"role": str(msg.get("role", "user")), "content": joined})
        else:
            cleaned.append({"role": str(msg.get("role", "user")), "content": str(content or "")})
    return cleaned


def compute_host_request_id(
    *,
    node: str,
    tier: str,
    task_role: str,
    messages: list[dict[str, Any]],
    image_paths: list[str],
) -> str:
    payload = {
        "node": node,
        "tier": tier,
        "task_role": task_role,
        "messages": _strip_data_urls(messages),
        "image_paths": image_paths,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return f"hm_{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:12]}"


def resolve_cloud_api(config: ModelRoutingConfig, tier: ModelTier) -> tuple[str, str, str]:
    """Resolve OpenAI-compatible cloud endpoint, model name, and API key from env vars (OpenAI / DeepSeek / Gemini)."""
    env_base = os.getenv("SCI_CLOUD_BASE_URL", "").strip()
    env_model = os.getenv("SCI_CLOUD_MODEL", "").strip()
    env_vlm = os.getenv("SCI_CLOUD_VLM_MODEL", "").strip()

    if openai_key := os.getenv("OPENAI_API_KEY", "").strip():
        base = env_base or "https://api.openai.com/v1"
        model = (env_vlm or config.cloud_vlm_model) if tier == ModelTier.CLOUD_VLM else (env_model or config.cloud_model)
        return base.rstrip("/") + "/chat/completions", model, openai_key

    if deepseek_key := os.getenv("DEEPSEEK_API_KEY", "").strip():
        base = env_base or "https://api.deepseek.com/v1"
        default_m = "deepseek-chat"
        model = (env_vlm or default_m) if tier == ModelTier.CLOUD_VLM else (env_model or default_m)
        return base.rstrip("/") + "/chat/completions", model, deepseek_key

    if gemini_key := os.getenv("GEMINI_API_KEY", "").strip():
        base = env_base or "https://generativelanguage.googleapis.com/v1beta/openai"
        default_m = "gemini-2.5-flash"
        model = (env_vlm or default_m) if tier == ModelTier.CLOUD_VLM else (env_model or default_m)
        return base.rstrip("/") + "/chat/completions", model, gemini_key

    fallback_model = config.cloud_vlm_model if tier == ModelTier.CLOUD_VLM else config.cloud_model
    return (env_base or "https://api.openai.com/v1").rstrip("/") + "/chat/completions", fallback_model, ""


def has_cloud_api_key() -> bool:
    return bool(
        os.getenv("OPENAI_API_KEY", "").strip()
        or os.getenv("DEEPSEEK_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
    )


class HeterogeneousModelRouter:
    """Dynamically route calls across cloud API, host model, and local SLM by task, budget ratio, and availability."""

    def __init__(self, config: ModelRoutingConfig | None = None) -> None:
        self.config = config or ModelRoutingConfig()

    def select_tier(
        self,
        task_role: str,
        tokens_used: int = 0,
        token_budget: int = 100_000,
    ) -> ModelTier:
        if task_role == "vlm_critic":
            return ModelTier.CLOUD_VLM
        ratio = tokens_used / max(1, token_budget)
        if task_role in {"syntax_fix", "layout_patch", "ledger_audit"} or ratio >= self.config.token_downgrade_ratio:
            return ModelTier.LOCAL_FIXER
        return ModelTier.CLOUD_PLANNER

    async def _try_host_bridge(
        self,
        *,
        bridge: HostModelBridge,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        task_role: str,
        image_paths: list[str],
        expected_format: str,
        reason: str,
    ) -> ModelResponse | None:
        node = get_active_call_node() or "unknown"
        req_id = compute_host_request_id(
            node=node,
            tier=tier.value,
            task_role=task_role,
            messages=messages,
            image_paths=image_paths,
        )
        # 1. Resume turn: return host-provided response when available
        prefilled = bridge.lookup_prefilled(req_id)
        if prefilled is not None:
            return prefilled

        req = HostModelRequest(
            request_id=req_id,
            node=node,
            tier_requested=tier.value,
            task_role=task_role or "planner",
            messages=_strip_data_urls(messages),
            image_paths=image_paths,
            max_tokens=max_tokens,
            temperature=temperature,
            expected_format=expected_format,
        )

        # 2. Native MCP Sampling: forward directly to the host app's active model
        if bridge.sampling_callback is not None:
            try:
                sampled = await bridge.sampling_callback(req)
                if sampled is not None and sampled.content.strip():
                    bridge.record_provider(sampled.provider or "mcp_sampling")
                    return sampled
            except Exception:
                # If Sampling fails (e.g., unsupported images or denied), fall back to checkpoint handoff
                pass

        # 3. Checkpoint handoff: save structured request for host fulfillment and resume
        if bridge.capture_pending:
            if not any(r.request_id == req_id for r in bridge.pending_requests):
                bridge.pending_requests.append(req)
            bridge.record_provider("host_handoff_pending")
            return ModelResponse(
                tier=ModelTier.HOST_MODEL,
                model_name="host-active-model",
                content=f"[awaiting-host-model] {reason}; queued host model request {req_id}.",
                used_fallback=True,
                provider="host_handoff_pending",
                pending_request_id=req_id,
            )
        return None

    async def invoke(
        self,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.2,
        *,
        task_role: str = "",
        image_paths: list[str] | None = None,
        expected_format: str = "text",
    ) -> ModelResponse:
        bridge = get_active_host_bridge()
        imgs = [str(p) for p in (image_paths or []) if p]

        if tier == ModelTier.LOCAL_FIXER:
            endpoint = f"{self.config.local_model_endpoint.rstrip('/')}/chat/completions"
            model_name = self.config.local_model_name
            api_key = os.getenv("SCI_LOCAL_API_KEY", "local-minimind")
            payload = {
                "model": model_name,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            try:
                async with httpx.AsyncClient(timeout=45.0) as client:
                    resp = await client.post(endpoint, json=payload, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                choice = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                if bridge is not None:
                    bridge.record_provider("local_model")
                return ModelResponse(
                    tier=tier,
                    model_name=model_name,
                    content=choice,
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    provider="local_model",
                )
            except Exception as exc:
                if bridge is not None and bridge.fallback_on_local_error:
                    delegated = await self._try_host_bridge(
                        bridge=bridge,
                        tier=tier,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        task_role=task_role or "syntax_fix",
                        image_paths=imgs,
                        expected_format=expected_format,
                        reason=f"Local SLM endpoint unavailable ({type(exc).__name__})",
                    )
                    if delegated is not None:
                        return delegated
                return ModelResponse(
                    tier=tier,
                    model_name=model_name,
                    content=f"[fallback:{type(exc).__name__}] {exc}",
                    used_fallback=True,
                    provider="local_error_fallback",
                )

        # CLOUD_PLANNER / CLOUD_VLM / HOST_MODEL
        endpoint, model_name, api_key = resolve_cloud_api(self.config, tier)
        if not api_key or tier == ModelTier.HOST_MODEL:
            if bridge is not None:
                delegated = await self._try_host_bridge(
                    bridge=bridge,
                    tier=tier,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    task_role=task_role or ("vlm_critic" if tier == ModelTier.CLOUD_VLM else "planner"),
                    image_paths=imgs,
                    expected_format=expected_format,
                    reason="No cloud API key configured",
                )
                if delegated is not None:
                    return delegated
            return ModelResponse(
                tier=tier,
                model_name=model_name,
                content="[offline-stub] No cloud API key configured; deterministic local execution and probes remain active.",
                used_fallback=True,
                provider="offline_stub",
            )

        payload = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            choice = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            if bridge is not None:
                bridge.record_provider("cloud_api")
            return ModelResponse(
                tier=tier,
                model_name=model_name,
                content=choice,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                provider="cloud_api",
            )
        except Exception as exc:
            return ModelResponse(
                tier=tier,
                model_name=model_name,
                content=f"[fallback:{type(exc).__name__}] {exc}",
                used_fallback=True,
                provider="cloud_error_fallback",
            )
