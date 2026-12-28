<div align="center">
  <img src="antigravity-plugin/assets/logo.svg" width="84" height="84" alt="Paper2Lab logo" />
  <h1>Paper2Lab</h1>
  <p><strong>Grounded paper-to-code reproduction &amp; interactive Manim / Three.js visual director via MCP.</strong></p>
  <p>
    <a href="https://github.com/walmfml88886666/Paper2Lab/actions/workflows/ci.yml"><img src="https://github.com/walmfml88886666/Paper2Lab/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="https://github.com/walmfml88886666/Paper2Lab/releases"><img src="https://img.shields.io/github/v/release/walmfml88886666/Paper2Lab?color=0d9488" alt="Latest Release" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-emerald.svg" alt="MIT License" /></a>
    <img src="https://img.shields.io/badge/python-3.12%2B-2563eb.svg" alt="Python 3.12+" />
    <img src="https://img.shields.io/badge/MCP-8%20tools-7c3aed.svg" alt="8 MCP Tools" />
  </p>
  <p>
    <a href="#demo">Demo</a> &bull;
    <a href="#architecture">Architecture</a> &bull;
    <a href="#quickstart">Quickstart</a> &bull;
    <a href="#mcp-tools">MCP Tools</a> &bull;
    <a href="#evaluations">Evaluations</a> &bull;
    <a href="docs/architecture.md">Docs</a>
  </p>
</div>

<p align="center">
  <img src="docs/paper2lab_workflow.png" alt="Paper2Lab 8-tool MCP workflow" width="100%" />
</p>

> **Evidence-first guarantee:** Every visual scene must bind a real paper anchor or verified SQLite `ExperimentLedger` `run_id` (`GT-EIR` contract). Non-executable JSON overwrites, empty-metric false successes, overlapping Manim labels, and dead interactive sliders are blocked deterministically before delivery.

---

## Demo

Offline quickstart (`examples/quickstart_ledger_demo.py`), MCP `stdio` handshake, and test suite verification — **zero cloud API keys required**:

<p align="center">
  <img src="docs/demo_cli_pipeline.png" alt="Terminal output from running Paper2Lab quickstart, MCP handshake, and pytest" width="100%" />
</p>

<details>
<summary><strong>Reproduce locally in 30 seconds</strong></summary>

```bash
python examples/quickstart_ledger_demo.py
paper2lab-mcp --transport stdio
pytest -q -rs
```

</details>

---

## Architecture

Single-shot LLMs frequently fabricate metrics, crash on LaTeX, or ship animations with severe overlap and dead sliders. **Paper2Lab** separates parsing/reproduction (**Subgraph A**), truth binding (**GT-EIR**), and deterministic visual verification (**Subgraph B**):

<p align="center">
  <img src="docs/paper2lab_architecture.png" alt="Naive single-shot LLM vs Paper2Lab 3-stage architecture" width="100%" />
</p>

Full module breakdown, V5.1 convergence-aware retry loop, host-model fallback bridge, and GRPO flywheel details live in [`docs/architecture.md`](docs/architecture.md).

---

## Quickstart

```bash
git clone https://github.com/walmfml88886666/Paper2Lab.git
cd Paper2Lab
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m playwright install chromium   # Required for Three.js / HTML L1 probes
```

Optional rendering and local inference extras:

```bash
pip install -e ".[manim]"             # Headless Manim + L1 bounding-box probe (requires TeX)
python examples/quickstart_ledger_demo.py
```

Run as a standard MCP server:

```bash
paper2lab-mcp --transport stdio
# or: paper2lab-mcp --transport streamable-http --port 8765
```

Multi-host configuration templates: [Codex CLI](examples/host_configs/codex_mcp_snippet.toml) &middot; [ChatGPT Developer Mode](examples/host_configs/chatgpt_developer_mode.json) &middot; [DeepSeek Harness](examples/host_configs/deepseek_harness_plugin.json) &middot; [Antigravity Plugin](antigravity-plugin/).

---

## MCP Tools

| Tool | Scope | Permission | Purpose |
| :--- | :---: | :---: | :--- |
| `inspect_paper_sources` | Subgraph&nbsp;A | `L0`&nbsp;read | Parses PDF, TeX (`\input`), Markdown, or repos; quarantines injections |
| `build_bilingual_lesson` | Subgraph&nbsp;B | `L0`&nbsp;schema | Builds XSS-safe offline interactive HTML lessons bound to NPZ data |
| `execute_repro_experiment` | Subgraph&nbsp;A | `L1`&nbsp;sandbox | Runs repro scripts with timeouts, log compaction &amp; ledger writes |
| `audit_experiment_consistency` | Subgraph&nbsp;A | `L0`&nbsp;audit | Verifies claimed numbers against SQLite ledger (`<=1%` tolerance) |
| `render_and_probe_manim` | Subgraph&nbsp;B | `L1`&nbsp;+&nbsp;`QA-1` | Renders Manim and runs zero-token bbox overlap / OOB / blank checks |
| `render_and_probe_threejs` | Subgraph&nbsp;B | `L1`&nbsp;+&nbsp;`QA-1` | Chromium console, blank 2D canvas &amp; active slider pixel-diff probe |
| `run_full_paper2lab_pipeline` | Global | `L1`&nbsp;+&nbsp;`QA-2` | 9-node LangGraph `StateGraph` with host-model fallback resume |
| `consolidate_memory_auto_dream` | Memory | `L0`&nbsp;index | Deduplicates verified `M+`/`M-` entries into `<25 KB` `MEMORY.md` |

---

## Evaluations

Apples-to-apples plugin comparison sharing the exact same local model backend (**`qwen2.5-coder-1.5b-sci-v5`**, `max_retries=2`, closed VLM/TTS/cloud APIs stripped from baselines) plus 5 public single-shot benchmarks (**`ManiBench`**, **`TheoremExplainBench`**, **`MMMC`**, **`SciReplicate-Bench`**, **`ScienceAgentBench`**):

<p align="center">
  <img src="docs/demo_comparison.png" alt="Plugin head-to-head comparison and 5 public benchmarks" width="100%" />
</p>

Sanitized machine-readable reports live under [`docs/benchmarks/`](docs/benchmarks/). Full methodology and honest limitations (e.g., `1/48` clean L1 pass on `TheoremExplainBench`, `6/12` `ManiBench` runtime errors under the 1.5B SLM, and `83.3% vs 92.2%` `ScienceAgentBench` filename hit rate) are documented in [`docs/architecture.md`](docs/architecture.md#3-benchmarks--honest-limitations).

---

## Project Structure

```text
Paper2Lab/
├── antigravity-plugin/          # Antigravity plugin manifest, skill, rules, verifier & logo
├── docs/
│   ├── architecture.md          # Design deep-dive, benchmarks & honest limitations
│   ├── benchmarks/              # Sanitized JSON evaluation reports
│   └── *.png                    # 2x Retina workflow, demo, architecture & comparison visuals
├── examples/
│   ├── host_configs/            # Placeholder MCP templates (Codex, ChatGPT, DeepSeek Harness)
│   └── quickstart_ledger_demo.py
├── src/paper2lab/
│   ├── adapters/                # MCP server (8 tools), host config exporter & local LLM server
│   ├── core/                    # GT-EIR state, context cache, permissions, router & synthesizer
│   ├── memory/                  # SQLite ExperimentLedger, M+/M- store & Auto Dream compactor
│   ├── post_training/           # Verifiable reward, rollout env, trajectory export & GRPO trainer
│   ├── reader/                  # Repo scanner & offline XSS-safe interactive HTML lesson renderer
│   ├── sandboxes/               # Python runner, Manim L1 probe, Chromium probe & L2 critic
│   └── subgraphs/               # LangGraph Subgraph A, Subgraph B & global orchestrator
└── tests/                       # 41 unit, integration, hygiene & version-sync tests
```

---

## Related Projects & License

- **Companion plugin:** [**PySci-Auditor**](https://github.com/walmfml88886666/PySci-Auditor) — strictly read-only Python &amp; ML/robotics silent-bug auditor (`bwrap` sandbox).
- **License:** [MIT](LICENSE) &middot; **Scope:** Currently focused on engineering disciplines, with planned expansion to all academic disciplines.
- **No-API-key mode:** When cloud keys are unset, `run_full_paper2lab_pipeline` prefers MCP Sampling and gracefully suspends with `status="awaiting_host_model"` so your host model completes synthesis and visual review without fabricated scores.
