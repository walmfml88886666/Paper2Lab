# Paper2Lab Rules

When calling `paper2lab` MCP tools: every demonstrated metric must trace back to a verified `run_id` recorded in `ExperimentLedger`, and no rendered artifact may be marked accepted without passing the L1 probe (`render_and_probe_manim` or `render_and_probe_threejs`).

- **Artifact co-location**: keep all docs, paper sources, license records, reproduction code/data, interactive HTML animations, and probe screenshots inside `Paper2Lab/data/papers/<id_slug>/` (`sources/`, `repro/`, `animations/`, optional `probes/` / `checks/`). Avoid scattering temporary folders at the workspace root.
- **Single deliverable format**: retain interactive `.html` animations under `data/papers/<id_slug>/animations/` and `data/repository_demo/`; do not export or keep `.mp4` files by default.
