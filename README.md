<div align="center">
  <img src="antigravity-plugin/assets/logo.svg" width="80" height="80" alt="Paper2Lab logo" />
  <h1>Paper2Lab</h1>
  <p><strong>Evidence-grounded paper-to-code reproduction &amp; interactive visual director via MCP.</strong></p>
  <p>
    <a href="https://github.com/walmfml88886666/Paper2Lab/actions/workflows/ci.yml"><img src="https://github.com/walmfml88886666/Paper2Lab/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="https://github.com/walmfml88886666/Paper2Lab/releases"><img src="https://img.shields.io/github/v/release/walmfml88886666/Paper2Lab?color=0d9488" alt="Release" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-emerald.svg" alt="MIT License" /></a>
    <img src="https://img.shields.io/badge/python-3.12%2B-2563eb.svg" alt="Python 3.12+" />
    <img src="https://img.shields.io/badge/MCP-8%20tools-7c3aed.svg" alt="8 MCP Tools" />
  </p>
  <p>
    <a href="#why-paper2lab">Why Paper2Lab</a> &bull;
    <a href="#demo">Demo</a> &bull;
    <a href="#quickstart">Quickstart</a> &bull;
    <a href="#mcp-tools">MCP Tools</a> &bull;
    <a href="#evaluations">Evaluations</a> &bull;
    <a href="docs/architecture.md">Docs</a>
  </p>
</div>

<p align="center">
  <img src="docs/paper2lab_workflow.png" alt="Paper2Lab 8-tool MCP workflow" width="100%" />
</p>

> **Grounded by contract (`GT-EIR`):** Every visual scene must cite a parsed paper anchor or verified SQLite `run_id`. When cloud API keys are unset, the pipeline uses MCP Sampling or pauses cleanly for host-model completion — never fabricating metrics or scores.

---

## Why Paper2Lab

<p align="center">
  <img src="docs/paper2lab_architecture.png" alt="Naive single-shot LLM vs Paper2Lab" width="100%" />
</p>

Design details, convergence-aware retry gating, memory tiers, and GRPO training live in [`docs/architecture.md`](docs/architecture.md).

---

## Demo

<p align="center">
  <img src="docs/demo_cli_pipeline.png" alt="Paper2Lab offline quickstart, MCP handshake, and pytest output" width="100%" />
</p>

---

## Quickstart

```bash
git clone https://github.com/walmfml88886666/Paper2Lab.git
cd Paper2Lab
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m playwright install chromium   # HTML / Three.js L1 probes
# pip install -e ".[manim]"           # Optional: Manim L1 bbox probe (requires TeX)
```

Verify offline and start the MCP server:

```bash
python examples/quickstart_ledger_demo.py
pytest -q -rs
paper2lab-mcp --transport stdio
# or: paper2lab-mcp --transport streamable-http --port 8765
```

> **Note:** `execute_repro_experiment` executes Python scripts inside a timeout-bounded workspace sandbox. Run untrusted papers or repositories in an isolated container or VM.

**Host configs:** [Codex CLI](examples/host_configs/codex_mcp_snippet.toml) &middot; [ChatGPT Dev Mode](examples/host_configs/chatgpt_developer_mode.json) &middot; [DeepSeek Harness](examples/host_configs/deepseek_harness_plugin.json) &middot; [Antigravity Plugin](antigravity-plugin/)

---

## MCP Tools

| Tool | Lane | Gate | Role |
| :--- | :---: | :---: | :--- |
| `inspect_paper_sources` | A | `L0`&nbsp;read | Parses PDF, TeX, Markdown &amp; repos; quarantines injections |
| `build_bilingual_lesson` | B | `L0`&nbsp;schema | Builds XSS-safe offline interactive HTML from NPZ data |
| `execute_repro_experiment` | A | `L1`&nbsp;sandbox | Runs repro scripts with timeouts &amp; SQLite ledger writes |
| `audit_experiment_consistency` | A | `L0`&nbsp;audit | Checks claimed metrics vs. ledger (`<=1%` tolerance) |
| `render_and_probe_manim` | B | `L1`&nbsp;+&nbsp;`QA-1` | Manim render with bbox overlap, OOB &amp; blank checks |
| `render_and_probe_threejs` | B | `L1`&nbsp;+&nbsp;`QA-1` | Chromium console, blank 2D canvas &amp; slider-diff probe |
| `run_full_paper2lab_pipeline` | All | `L1`&nbsp;+&nbsp;`QA-2` | 9-node LangGraph pipeline with checkpoint resume |
| `consolidate_memory_auto_dream` | Mem | `L0`&nbsp;index | Compacts verified `M+`/`M-` notes into `<25 KB` `MEMORY.md` |

---

## Evaluations

<p align="center">
  <img src="docs/demo_comparison.png" alt="Plugin head-to-head comparison and public benchmarks" width="100%" />
</p>

- **Protocol:** Tracks 1 &amp; 2 share the same local `qwen2.5-coder-1.5b-sci-v5` backend (`max_retries=2`, upstream cloud VLMs/TTS stripped for fairness). The 5-benchmark table compares un-tuned `Base 1.5B` vs. `V5 GRPO` single-shot (no retries); raw JSONs live under [`docs/benchmarks/`](docs/benchmarks/).
- **Honest limits:** Under the 1.5B local SLM, single-shot `TheoremExplainBench` (`n=48`) clean L1 pass is `1/48` (`37/48` renderable scenes flag overlaps) and `ManiBench` sees `6/12` runtime errors — see [`docs/architecture.md`](docs/architecture.md#3-benchmarks--honest-limitations) for full methodology and trade-offs.

---

## Project Structure

```text
Paper2Lab/
├── antigravity-plugin/          # Manifest, skill, rules, verifier agent & logo
├── docs/                        # Architecture deep-dive, visuals & benchmark JSONs
├── examples/                    # Host MCP config templates & offline quickstart demo
├── src/paper2lab/
│   ├── adapters/                # MCP server (8 tools), host config & local LLM server
│   ├── core/                    # GT-EIR state, prefix cache, permissions & synthesizer
│   ├── memory/                  # SQLite ExperimentLedger, M+/M- store & Auto Dream
│   ├── post_training/           # Verifiable reward, rollout env & GRPO trainer
│   ├── reader/                  # Repo scanner & offline HTML lesson renderer
│   ├── sandboxes/               # Python runner, Manim/Chromium probes & L2 critic
│   └── subgraphs/               # LangGraph Subgraph A, Subgraph B & orchestrator
└── tests/                       # 41 unit, integration, hygiene & version-sync tests
```

---

## Related Projects & License

- **Companion plugin:** [**PySci-Auditor**](https://github.com/walmfml88886666/PySci-Auditor) — strictly read-only Python &amp; ML/robotics silent-bug auditor (`bwrap` sandbox).
- **References:** Inspired by [DeepCode](https://github.com/HKUDS/DeepCode), [AI-Scientist](https://github.com/SakanaAI/AI-Scientist), [PaperQA2](https://github.com/Future-House/paper-qa), [Paper2Code](https://github.com/going-doer/Paper2Code), [Code2Video](https://github.com/showlab/Code2Video), and [MiniMind](https://github.com/jingyaogong/minimind).
- **License &amp; scope:** [MIT](LICENSE) &middot; Currently focused on engineering disciplines, with planned expansion to all academic disciplines.
