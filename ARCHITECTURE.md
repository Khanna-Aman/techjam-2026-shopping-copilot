# System Architecture

`ShoppingCopilot` is a stateful, deterministic, standard-library-only conversational recommender over a frozen 50,000-item catalog (`Clothing_Shoes_and_Jewelry`). It implements the `reset(session_id, user_profile)` / `respond(session_id, user_message, turn, top_k)` contract in [copilot/agent.py](copilot/agent.py).

## 1. End-to-End Request Lifecycle

```
user_message (turn t)
   │
   ├─► copilot/dialogue.py ──► Tier 1: Exact template parser (BUYING / BROWSING / OVERRIDE / BOUNDARY)
   │                       └── Tier 2: Longest catalog-category n-gram scan + cue/negation recovery
   │                       └── Observed-token safety net (non-chrome words retained on parse miss)
   ▼
copilot/slots.py (ConversationState)
   │  Typed constraints: material | color | budget | phrase
   │  Intent Override: opening provisional constraints decay (w=0.5) instead of erasing
   ▼
copilot/retrieval.py
   │  Stage 1 — Candidate Pool: Category bucket (50,000 → ~180 median) + global BM25 fallback (<40)
   │  Stage 2 — Hybrid Scoring:
   │      1.00 * normalised weighted BM25 (field weights: title=6, cat=4, feat=3, det=3, store=2, desc=1)
   │    + 2.60 * typed constraint satisfaction (first-material/colour=1.0, mention=0.6, price proximity, phrase)
   │    + 1.20 * popularity prior (0.65 * log1p(rating_number)/log_max + 0.35 * rating/5)
   │    + 1.00 * cold-start profile affinity (disabled once hard constraints arrive)
   │    (+ optional 0.60 * fp16 mmap dense cosine / optional LLM rerank — both OFF in scored path)
   ▼
Confidence Gate (copilot/agent.py)
   │  If turn <= 3 and len(active_constraints) < 4: emit top-1 instead of top-10
   │  Trades 0.20-weighted MTTC turn cost for 0.30-weighted MRR rank precision (+0.0579 TechnicalScore)
   ▼
copilot/question.py (Clarification Policy)
   │  EV(attr) = P(answered | attr) * E[yield] * discriminative_power(pool, attr)
   │  Excludes provably zero-yield attributes (`category`, `brand`)
   └── Selects open channel (`other`, EV=1.50) until exhausted, then best expected-value attribute
```

## 2. Module Responsibilities

| Module | Role | Key Design Invariant |
|---|---|---|
| `copilot/agent.py` | Public `Agent` contract & confidence gate | Never raises; `_fallback()` emits valid top-k popular items on unexpected fault |
| `copilot/catalog.py` | Inverted BM25 index + bitmask attribute tables | Folds 6 field weights into a single postings list (`1/6` memory); `_RestrictedUnpickler` cache |
| `copilot/dialogue.py` | Exact + paraphrase-resilient message parser | Separates chrome tokens from product attributes; splits only on `;` |
| `copilot/slots.py` | Per-session typed constraint state machine | Retracted overrides retain `weight=0.5` because both decoys and replacements come from the target |
| `copilot/retrieval.py` | Candidate generation, scoring & padding | Always returns up to `top_k` valid `parent_asin` IDs |
| `copilot/question.py` | Expected-value clarification policy | Models `P(answered) * yield * entropy`, avoiding high-entropy / low-yield traps like `size` |
| `copilot/dense.py` | Stdlib `mmap` + `struct` (`<e`) fp16 cosine scorer | Bound to catalog SHA-256 digest; measured and kept disabled (hurts precision at all weights) |
| `copilot/llm.py` | Optional Anthropic reranker | Double-gated (`use_llm_rerank` + `COPILOT_LLM=1`); silent fallback + exact token reporting |
| `copilot/config.py` | Immutable `AgentConfig` & `BASELINE_CONFIG` | All ablations toggle flags here rather than branching core code |

## 3. Verification & Organizer Boundaries

- **Organizer Immutability:** `evaluator/`, `data/public_set.jsonl`, and `docs/` are preserved verbatim from the participant kit and verified on every CI run via git diff checks against commit `e8ccc21`.
- **Mechanical Documentation Coupling:** `tests/test_documentation.py` and `tests/test_submission_docs.py` validate every table, ablation CI, and headline metric in `README.md`, `DEVPOST.md`, and `REPRODUCE.md` directly against `results/*.json`.
