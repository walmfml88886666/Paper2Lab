# Changelog

All notable changes to **Paper2Lab** are documented in this file.

## [0.5.0] - 2026-12-28
### Added
- Flagship pure-English `README.md` with badges, 2x Retina diagrams, quickstart, 8-tool MCP table, and benchmark comparison.
- Version-synchronization regression test (`tests/test_version_sync.py`).

### Changed
- Aligned `pyproject.toml`, `paper2lab.__version__`, and `antigravity-plugin/plugin.json` to `0.5.0`.

## [0.4.0] - 2026-12-28
### Added
- 2x Retina English diagrams: `paper2lab_workflow.png`, `paper2lab_architecture.png`, `demo_cli_pipeline.png`, and `demo_comparison.png`.
- Deep-dive documentation `docs/architecture.md` with honest benchmark boundaries.
- Sanitized machine-readable evaluation reports under `docs/benchmarks/`.

## [0.3.0] - 2026-12-28
### Added
- Portable placeholder multi-host MCP templates under `examples/host_configs/`.
- Self-contained offline demo `examples/quickstart_ledger_demo.py`.
- Hygiene and example regression tests (`tests/test_oss_examples_hygiene.py`).

## [0.2.0] - 2026-12-28
### Added
- GitHub Actions CI workflow (read-only `ruff --no-fix`, Playwright Chromium install, `pytest -q -rs`).
- Issue templates, PR template, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, and `PROJECT_RULE.md`.

### Fixed
- Resolved 9 Ruff lint issues (`F401`, `F541`, `B905`) across `src/paper2lab/` and `tests/`.

## [0.1.0] - 2026-12-28
### Added
- Initial public release of Paper2Lab core package, 9-node LangGraph `StateGraph`, SQLite `ExperimentLedger`, GT-EIR contract, L1 Manim/Three.js probes, L2 isolated critic, host-model fallback bridge, 8 MCP tools, and Antigravity plugin bundle.
