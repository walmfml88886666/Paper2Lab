# Security Policy

## Scope & Execution Boundaries
- `inspect_paper_sources`, `build_bilingual_lesson`, `audit_experiment_consistency`, and `consolidate_memory_auto_dream` are **L0 read-only / schema** tools and do not execute target code.
- `execute_repro_experiment`, `render_and_probe_manim`, and `render_and_probe_threejs` execute code inside a scoped workspace directory with timeout limits. **Only run untrusted scripts inside an external OS container/VM.**
- Extracted paper/repository text is treated as untrusted data; prompt-injection patterns are flagged and quarantined.
- Never pass cloud API keys into committed files or test fixtures.

## Reporting a Vulnerability
Please open a GitHub Security Advisory (preferred) or a minimal private report with steps to reproduce and impact scope.
