# Contributing to Paper2Lab

Thank you for your interest in contributing to **Paper2Lab**!

## Development Setup

```bash
git clone https://github.com/walmfml88886666/Paper2Lab.git
cd Paper2Lab
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m playwright install chromium
```

## Checks Before Opening a PR

```bash
ruff check --no-fix --select E9,F,B src tests
pytest -q -rs
```

## Guidelines
- Keep all repository code, docs, and tests in English.
- Never commit API keys, local user paths, or fabricated benchmark metrics.
- Separate verified local runs, upstream paper numbers, and unverified limitations.
