# Paper2Lab Engineering Rules

1. **GT-EIR grounding**: Every visual storyboard scene must bind at least one real paper anchor or verified `ExperimentLedger` `run_id`.
2. **No fabricated scores**: Never synthesize passing critic reviews or hard-code experimental metrics when a cloud VLM or runner is unavailable.
3. **Anti-spoofing gates**: Reject non-executable literal overwrites (`JSON` / `dict`) and empty-metric false successes before advancing to visual stages.
4. **Single deliverable format**: Prefer self-contained interactive `.html` outputs for browser animations; do not retain generated `.mp4` files by default.
