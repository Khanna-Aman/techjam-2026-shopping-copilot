# Security Policy

## Supported Scope

Security reports apply to the participant-authored agent (`copilot/`), tooling (`tools/`), and tests (`tests/`). Organizer-provided files (`evaluator/`, `data/public_set.jsonl`, `docs/`) are frozen competition artifacts.

## Security & Supply-Chain Guarantees

1. **Zero-Dependency, Offline Default Path:** The scored agent (`copilot.agent`, `copilot.catalog`, `copilot.retrieval`) uses **only the Python 3.10+ standard library**, opens no network sockets, and makes zero external API calls.
2. **Restricted Index Cache Deserialization:** `copilot/catalog.py` stores precomputed index caches under `artifacts/` using `pickle` for startup speed, and reads them exclusively through `_RestrictedUnpickler`, which allowlists only built-in container/primitive types and `array.array`. Unrecognized types or corrupted caches fail closed and trigger a clean rebuild from `data/catalog.jsonl`.
3. **Catalog-Digest-Bound Dense Artifacts:** `copilot/dense.py` binds mmap'd `fp16` artifacts (`docs.f16`, `terms.f16`) to the SHA-256 prefix of `data/catalog.jsonl` and validates row alignment before unpacking.
4. **Double-Gated Optional LLM Reranking:** `copilot/llm.py` lazily imports `anthropic` only when **both** `AgentConfig.use_llm_rerank=True` and `COPILOT_LLM=1` are set. Never commit API keys or `.env` files; `.gitignore` excludes `.env`.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories or by contacting the repository owner rather than opening a public issue with exploit details.
