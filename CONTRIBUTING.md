# Contributing

Thank you for reviewing or contributing to **Shopping Copilot (TechJam 2026, Track 4)**.

## Local Setup

1. Clone the repository (Python 3.10+ required; scored agent uses standard library only):
   ```bash
   git clone https://github.com/Khanna-Aman/techjam-2026-shopping-copilot.git
   cd techjam-2026-shopping-copilot
   ```
2. Install test/lint dependencies (only needed for tests, tools, and CI):
   ```bash
   python -m pip install pytest ruff mypy
   ```
3. Download and SHA-256 verify the frozen 50,000-product catalog:
   ```bash
   base="https://github.com/TechJam2026/techjam-conversational-search/releases/download/participant-kit"
   curl -fsSL -o catalog.jsonl.gz "$base/catalog.jsonl.gz"
   curl -fsSL -o SHA256SUMS "$base/SHA256SUMS"
   sha256sum -c SHA256SUMS --ignore-missing
   gzip -dc catalog.jsonl.gz > data/catalog.jsonl
   rm -f catalog.jsonl.gz SHA256SUMS
   ```

## Verification Gate

Run all checks before pushing a commit or opening a pull request:

```bash
python -m pytest tests/ -q
python -m evaluator.local_evaluator
ruff check copilot/ tools/ tests/
mypy copilot/
python -c "import copilot.agent, copilot.catalog, copilot.retrieval; print('stdlib-only OK')"
```

## Non-Negotiable Rules

1. **Do Not Touch Organizer Files:** CI rejects any commit modifying or deleting files under `evaluator/`, `data/public_set.jsonl`, or `docs/`, or adding files under `evaluator/` or `data/public_set.jsonl`. Place any new documentation at root (`ARCHITECTURE.md`) and visuals under `assets/`.
2. **Zero Third-Party Runtime Dependencies:** Never import non-stdlib packages unconditionally inside `copilot/`.
3. **Keep Documentation Mechanically True:** `tests/test_documentation.py` and `tests/test_submission_docs.py` assert every metric, ablation delta, and test count in `README.md`, `DEVPOST.md`, and `REPRODUCE.md` against `results/*.json` and pytest's live collection count.
