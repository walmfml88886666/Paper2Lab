"""OpenAI-compatible local inference server for Qwen/MiniMind + LoRA adapters."""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str = "minimind-sci-lora"
    messages: list[ChatMessage]
    max_tokens: int = 1024
    temperature: float = 0.2


def create_local_llm_app(model_path: str, adapter_path: str = "", served_name: str = "minimind-sci-lora") -> FastAPI:
    """Build a lightweight FastAPI server supporting /v1/chat/completions."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=dtype,
        use_kernels=False,
    )
    if torch.cuda.is_available():
        model = model.to("cuda")
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    device = next(model.parameters()).device

    app = FastAPI(title="Paper2Lab Local LLM Server")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": served_name, "cuda": torch.cuda.is_available()}

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
        norm_msgs = []
        for m in req.messages:
            if isinstance(m.content, list):
                txt = "\n".join(p.get("text", "") for p in m.content if isinstance(p, dict) and p.get("type") == "text")
            else:
                txt = str(m.content)
            norm_msgs.append({"role": m.role, "content": txt})

        prompt_text = tokenizer.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(prompt_text, return_tensors="pt").to(device)
        prompt_tokens = int(enc["input_ids"].shape[1])

        with torch.no_grad():
            do_sample = req.temperature > 0.05
            out = model.generate(
                **enc,
                max_new_tokens=req.max_tokens,
                do_sample=do_sample,
                temperature=max(req.temperature, 0.01) if do_sample else None,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = out[0, prompt_tokens:]
        completion_tokens = int(gen_ids.shape[0])
        last_tok = int(gen_ids[-1].item()) if completion_tokens > 0 else -1
        hit_cap = (
            completion_tokens >= req.max_tokens
            and tokenizer.eos_token_id is not None
            and last_tok != int(tokenizer.eos_token_id)
        )
        finish_reason = "length" if hit_cap else "stop"
        reply = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": served_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    return app


def main() -> None:
    import uvicorn

    model_path = os.environ["SCI_SERVE_MODEL_PATH"]
    adapter_path = os.getenv("SCI_SERVE_ADAPTER_PATH", "")
    served_name = os.getenv("SCI_LOCAL_MODEL", "minimind-sci-lora")
    port = int(os.getenv("SCI_LOCAL_PORT", "8000"))
    app = create_local_llm_app(model_path=model_path, adapter_path=adapter_path, served_name=served_name)
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
