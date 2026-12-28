# Paper2Lab Architecture & Evaluation

**Paper2Lab** couples traceable paper-to-code reproduction (**Subgraph A**) with interactive visual narration (**Subgraph B**) through a strict Pydantic contract (**GT-EIR** — Ground-Truth Explorable Intermediate Representation) and a standard 8-tool MCP interface.

---

## 1. Visual Overview

<p align="center">
  <img src="paper2lab_workflow.png" alt="Paper2Lab 8-tool MCP workflow" width="100%" />
</p>

<p align="center">
  <img src="paper2lab_architecture.png" alt="Naive LLM vs Paper2Lab 3-stage architecture" width="100%" />
</p>

---

## 2. Core Design Pillars

### 2.1 GT-EIR Grounding Contract (`src/paper2lab/core/state.py`)
Every `StoryboardScene` in Subgraph B must bind at least one verified `anchor_id` (extracted from PDF, LaTeX, Markdown, or source files) or one verified `run_id` recorded in `ExperimentLedger`. Scenes citing unknown anchors, missing runs, or unverified metrics fail Pydantic validation before any renderer executes.

### 2.2 Anti-Spoofing & Permission Gates (`core/permissions.py`, `core/synthesizer.py`)
- **Three-layer permission gate**: static deny-rule pre-filter (`filter_tools_by_deny_rules`), parameter-level classification (`L0` read-only / `L1` scoped workspace write / `L2` elevated approval / `DENY`).
- **Synthesizer anti-spoofing guard (`validate_synthesized_python`)**: rejects pure JSON/dict/constant literals (which silently exit 0 as bare expressions in Python), syntax errors, and destructive `<15%` shrink overwrites on both reproduction and Manim scripts.
- **Empty-metric gate**: `exit_code == 0` with empty `metrics={}` and no generated artifact yields `r_exec_numeric=0.0` and does not enter Subgraph B or positive memory `M+`.
- **Prompt-injection quarantine**: instructions embedded inside papers or repository READMEs are flagged and isolated as read-only data.

### 2.3 Two-Stage Visual Probes & V5.1 Convergence Loop (`sandboxes/`, `subgraphs/visual_director.py`)
- **QA-1 (Zero-token deterministic L1 probes)**:
  - `manim_probe.py`: renders with headless `manim` + `pdflatex` and checks axis-aligned bounding-box IoU overlaps, safe-frame out-of-bounds margins, and final-frame pixel std.
  - `threejs_probe.py`: launches headless Chromium via Playwright to detect console/page errors, blank 2D canvases (safely skipping WebGL where `preserveDrawingBuffer=false` yields false blanks), missing `<input type="range">` controls, and active slider pixel diffs.
- **V5.1 convergence-aware retry gating**: `compute_error_fingerprint()` preserves L1 violation counts and object names while normalizing floating-point coordinates, so progress from overlap → OOB is never misclassified as a dead loop. `is_l1_converging()` permits targeted repair turns (`T=0.22`) while circuit-breaking stagnant repeats.
- **QA-2 (Isolated read-only L2 visual critic)**: receives only the GT-EIR summary, L1 probe JSON, and rendered screenshots — never the generator's chain-of-thought. If neither a cloud VLM key nor host fallback is available, scoring is skipped transparently without fabricating ratings.

### 2.4 Host-Model Fallback Bridge (`core/models.py`, `adapters/mcp_server.py`)
When `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, and `GEMINI_API_KEY` are unset, `run_full_paper2lab_pipeline`:
1. Tries **MCP Sampling (`sampling/createMessage`)** to reuse the host application's active model.
2. If Sampling is unavailable, persists the LangGraph SQLite checkpoint and returns `status="awaiting_host_model"` with structured `host_model_requests` (using local `image_paths` instead of large base64 payloads). The host fulfills each request and resumes via `thread_id` + `host_responses_json`.

### 2.5 Four-Tier Memory & Post-Training Flywheel (`memory/`, `post_training/`)
- **Short-term & Micro-compaction**: 4-zone prefix-cache ordering (`Tools → System → Rules → Messages`) with `<=25`-line compacted execution summaries.
- **ExperimentLedger (SQLite)**: binds `run_id`, git commit, config snapshot, NPZ SHA-256 digest, and `<=1%` relative-error claim auditing.
- **Verifier-Gated `M+`/`M-` Store**: only objectively verified patterns (`M+`) and failure-fingerprint repairs (`M-`) enter long-term memory, compacted by `Auto Dream` into `<25 KB` `MEMORY.md`.
- **Decoupled Sandbox GRPO Flywheel**: Stage 1 zero-truncation LoRA SFT + Stage 2 real-Manim L1 reward GRPO (`rollout_env.py`, `reward.py`, `grpo_trainer.py`).

---

## 3. Benchmarks & Honest Limitations

Full sanitized machine-readable reports are committed under [`docs/benchmarks/`](benchmarks/):
- [`plugin_head_to_head_20261228.json`](benchmarks/plugin_head_to_head_20261228.json)
- [`external_benchmarks_report_v5_20261228.json`](benchmarks/external_benchmarks_report_v5_20261228.json)

### 3.1 System-Level Plugin Head-to-Head (`qwen2.5-coder-1.5b-sci-v5`, `max_retries=2`)
Closed-source VLM critics, TTS voiceover, and cloud APIs were stripped from baseline systems (`TheoremExplainAgent`, `Code2Video`, `Paper2Code`) so every plugin ran on the exact same local 1.5B model backend.

**Track 1 — Manim Visual Plugins (`n=12`: 6 TheoremExplainBench + 6 MMMC, judge: `manim==0.22.1` + `pdflatex` + `evaluate_scene_boxes`)**

| System | Render OK | L1 Clean Pass | Avg Overlaps | Avg OOB | Avg Calls | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla (1-shot) | 8/12 (66.7%) | 1/12 (8.3%) | 6.88 | 0.25 | 1.00 | 456.6 |
| Code2Video (6×6 grid) | 3/12 (25.0%) | 0/12 (0.0%) | 8.00 | 1.00 | 2.50 | 1465.5 |
| TheoremExplainAgent | **9/12 (75.0%)** | 1/12 (8.3%) | 1.67 | 1.00 | 1.50 | 836.0 |
| **Paper2Lab (V5.1)** | **9/12 (75.0%)** | **2/12 (16.7%)** | **1.22** | **0.56** | 1.92 | 1082.2 |

**Track 2 — Reproduction & Anti-Spoofing (`10` real `assert` unit tests + `3` adversarial attacks)**

| System | Exec Pass | Avg Calls | Avg Tokens | Anti-Spoof Blocked |
| :--- | :---: | :---: | :---: | :---: |
| Vanilla (1-shot) | 6/10 (60%) | 1.00 | 52.5 | 0/3 |
| Paper2Code (`SEARCH/REPLACE`) | 6/10 (60%) | 1.80 | 95.7 | 0/3 |
| **Paper2Lab** | **7/10 (70%)** | **1.70** | **85.8** | **3/3** |

### 3.2 Five Public Benchmarks — Single-Shot `Base (1.5B)` vs. `V5 GRPO` (No Retry Loop)
- **Root cause fixed in V5**: tokenizer audit revealed `71.3%` (`712/998`) of V4 SFT examples exceeded `max_len=640` and lost closing fences / `<|im_end|>`. V5 trains on `1,136` zero-truncation samples (`max_len=1536`, `43` external-benchmark Manim titles removed) with `r=32` all-linear LoRA + 2 rounds of dual-machine real-Manim L1 GRPO (`19/24` non-zero updates).
- **Manim total (`n=84`: ManiBench 12 + TEB 48 + MMMC 24)**: `render_ok` `17 (20.2%) → 64 (76.2%)`, `latex_error` `50 → 4`, `deprecated_api` `10 → 0`, `MMMC l1_pass` `0 → 6/24 (25.0%)`.
- **SciReplicate-Bench (`n=100`)**: `syntax 97.0%`, `ext_api_recall 29.9%` (Base `28.6%`), `token_jaccard 0.169` (Base `0.152`), `truncation 4.0%`.
- **ScienceAgentBench (`n=102`)**: `syntax 90.2%`, `output_fname_hit 83.3%`, `truncation 10.8%` (Base `95.1% / 92.2% / 5.9%`).

### 3.3 Honest Limitations
1. **Complex theorem crowding**: On `TheoremExplainBench` (`n=48`), V5 GRPO single-shot `l1_pass` is `1/48` (`37/48` renderable scenes still flag overlaps). Overall, L1 probes catch `57/64 (89.1%)` renderable scenes — underscoring why L1 gating plus retry or host-model handoff remains essential for 1.5B models.
2. **ManiBench runtime errors**: `6/12` scenes fail with runtime exceptions under the 1.5B SLM.
3. **Cross-benchmark trade-off**: On `ScienceAgentBench`, the fine-tuned 1.5B model still trails the base model on `output_fname_hit` (`83.3% vs 92.2%`).
4. **Companion tool boundary**: Paper2Lab does not perform deep silent-bug static/dynamic auditing of arbitrary ML/robotics codebases; pair it with [**PySci-Auditor**](https://github.com/walmfml88886666/PySci-Auditor) (strictly read-only).

---

## 4. Related Work & Companion Plugins
- **PySci-Auditor**: [walmfml88886666/PySci-Auditor](https://github.com/walmfml88886666/PySci-Auditor) — strictly read-only Python & ML/robotics silent-bug auditor (`bwrap` sandbox).
- Inspired by design ideas from LangGraph, Anthropic *Building Effective Agents*, Paper2Code, TheoremExplainAgent, Code2Video, and MiniMind.
