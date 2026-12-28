"""Stage 1 LoRA SFT and Stage 2 decoupled sandbox-verifier GRPO trainer (Qwen/PEFT and MiniMind compatible)."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paper2lab.core.synthesizer import extract_code_block
from paper2lab.post_training.rollout_env import DualDomainRolloutEnv, DualDomainTask


@dataclass
class GRPOTrainConfig:
    model_path: str
    output_dir: Path
    lora_r: int = 8
    lora_alpha: int = 16
    sft_lr: float = 2e-4
    grpo_lr: float = 5e-5
    group_size: int = 4
    kl_beta: float = 0.04
    max_new_tokens: int = 384
    temperature: float = 0.8


def _sequence_logprob(model, input_ids, prompt_len: int):
    """Compute differentiable sum of log-probabilities over completion tokens."""
    import torch
    import torch.nn.functional as F

    outputs = model(input_ids=input_ids)
    logits = outputs.logits[:, :-1, :]
    targets = input_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    # Keep completion tokens only (after prompt_len - 1)
    start = max(0, prompt_len - 1)
    return token_lp[:, start:].sum(dim=-1)


def run_lora_sft(
    *,
    model_path: str,
    sft_jsonl: Path,
    output_dir: Path,
    epochs: int = 2,
    lr: float = 2e-4,
    lora_r: int = 8,
    lora_alpha: int = 16,
) -> dict[str, Any]:
    """Stage 1: Run LoRA SFT warm-start on verifier-gated dual-domain trajectories."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(line) for line in sft_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty SFT dataset: {sft_jsonl}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=dtype,
        use_kernels=False,
    )
    if torch.cuda.is_available():
        base_model = base_model.to("cuda")
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base_model, peft_cfg)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    device = next(model.parameters()).device

    losses: list[float] = []
    for _ in range(epochs):
        for row in rows:
            convs = row["conversations"]
            user_msg = convs[0]["content"]
            asst_msg = convs[1]["content"]
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}],
                tokenize=False,
                add_generation_prompt=False,
            )
            p_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
            full_enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=1024)
            input_ids = full_enc["input_ids"].to(device)
            labels = input_ids.clone()
            prompt_len = min(p_ids.shape[1], labels.shape[1])
            labels[:, :prompt_len] = -100

            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(round(float(out.loss.item()), 5))

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return {
        "samples": len(rows),
        "steps": len(losses),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "adapter_dir": str(output_dir),
    }


def run_sandbox_grpo(
    *,
    cfg: GRPOTrainConfig,
    tasks: list[DualDomainTask],
    adapter_dir: Path | None = None,
    steps: int = 3,
) -> dict[str, Any]:
    """Stage 2: Sample G candidates against decoupled sandbox verifiers and update LoRA via group advantage."""
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        cfg.model_path,
        local_files_only=True,
        dtype=dtype,
        use_kernels=False,
    )
    if torch.cuda.is_available():
        base = base.to("cuda")
    if adapter_dir and adapter_dir.exists():
        model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
    else:
        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(base, peft_cfg)

    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.grpo_lr)
    env = DualDomainRolloutEnv()
    device = next(model.parameters()).device

    history: list[dict[str, Any]] = []
    for step_idx in range(steps):
        for task in tasks:
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": task.prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = tokenizer(prompt_text, return_tensors="pt").to(device)
            prompt_len = enc["input_ids"].shape[1]

            model.eval()
            candidates_code: list[str] = []
            seq_tensors: list[torch.Tensor] = []
            with torch.no_grad():
                for _ in range(cfg.group_size):
                    gen = model.generate(
                        **enc,
                        max_new_tokens=cfg.max_new_tokens,
                        do_sample=True,
                        temperature=cfg.temperature,
                        top_p=0.95,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    seq_tensors.append(gen)
                    comp_text = tokenizer.decode(gen[0, prompt_len:], skip_special_tokens=True)
                    candidates_code.append(extract_code_block(comp_text))

            eval_res = env.evaluate_group(task, candidates_code)
            advantages = eval_res["advantages"]

            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_pg_loss = torch.tensor(0.0, device=device)
            active_adv = False
            for seq, adv in zip(seq_tensors, advantages):
                if abs(adv) < 1e-6 or seq.shape[1] <= prompt_len:
                    continue
                active_adv = True
                lp_theta = _sequence_logprob(model, seq, prompt_len)
                with torch.no_grad():
                    lp_ref = _sequence_logprob(ref_model, seq, prompt_len)
                kl = torch.clamp(lp_theta - lp_ref, min=-10.0, max=10.0)
                # Normalize by token count to stabilize gradients on long completions
                gen_len = max(1, seq.shape[1] - prompt_len)
                pg = -((lp_theta / gen_len) * float(adv) - cfg.kl_beta * (kl / gen_len)).mean()
                (pg / len(seq_tensors)).backward()
                total_pg_loss = total_pg_loss + pg.detach() / len(seq_tensors)

            if active_adv:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            history.append(
                {
                    "step": step_idx,
                    "task_id": task.task_id,
                    "mean_reward": eval_res["mean_reward"],
                    "pass_rate": eval_res["pass_rate"],
                    "rewards": eval_res["rewards"],
                    "pg_loss": round(float(total_pg_loss.item()), 5),
                }
            )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(cfg.output_dir))
    tokenizer.save_pretrained(str(cfg.output_dir))
    return {"history": history, "grpo_adapter_dir": str(cfg.output_dir)}
