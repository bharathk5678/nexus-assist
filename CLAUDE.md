# Nexus Assist

A retrieval-augmented question-answering service for bank loan officers, answering questions about **mortgage and auto loan policies**. Portfolio project. All data is invented; there is no real customer data anywhere in the repo.

## Purpose and users

Loan officers ask policy questions in natural language and get grounded answers with citations to the source clause. Users belong to one of three access groups, and retrieval must never return content outside the caller's group:

| Group | Typical use |
|---|---|
| `retail` | Eligibility, rates, documentation requirements, product rules |
| `underwriting` | Credit/risk thresholds, exceptions, approval limits |
| `compliance` | Regulatory rules, disclosures, audit and retention policy |

Access filtering is enforced inside both retrieval paths (vector and BM25), not after the fact.

## Request flow (query path)

1. **Gateway**: auth (resolves user and access group), rate limit
2. **Input guardrails**: prompt-injection, PII, off-topic checks
3. **Embed question**
4. **Semantic cache** lookup (keyed per access group)
5. **Clarity check**: ask a clarifying question if the query is too vague to retrieve against
6. **Hybrid retrieval**: vector + BM25, both access-filtered
7. **Reciprocal rank fusion (RRF)**
8. **Rerank**
9. **Token budget**: trim context to fit
10. **Model routing by rules**: pick small or strong model
11. **Generate** with the small or strong model
12. **Quality gate** (faithfulness check against retrieved chunks)
13. **Cascade** to the strong model if the gate fails
14. **Respond with citations**
15. **Cache store only after the gate passes**

## Fault ladder

Applied to every external call, in this order:

1. Timeout
2. Retries with exponential backoff and jitter (retryable errors only)
3. Circuit breaker
4. Backup model
5. Degraded answer (top retrieved chunks with links, no generation)
6. Clear error, last resort

## Ingestion flow

1. Change detected
2. Queue
3. Parse and clean
4. **Parse gate**: clause count must match the document's clause register
5. Chunk: parent = section, child = clause
6. Tag: `access_group`, `doc_id`, `version`, `parent_id`
7. Embed
8. Index (vector + BM25)
9. Clear cache by `doc_id`
10. Mark done

Reliability: dead-letter queue, retries with backoff, idempotent jobs (re-running a job for the same `doc_id` + `version` leaves the index unchanged).

## Engineering rules

- Python 3.11, full type hints, small single-purpose modules.
- **Every external dependency sits behind an interface** (`typing.Protocol` or ABC): vector store, cache, models, queue. Ship in-memory implementations first; they must be swappable later for MongoDB Atlas, Redis and real model APIs without touching pipeline code.
- **Fake deterministic models by default** (embedder, reranker, small/strong LLM, faithfulness judge). Same input gives the same output. Real model APIs are opt-in via config and never required to run tests.
- All data is invented. No real customer data, no real bank policies, no real keys committed. `.env` stays gitignored.
- Tests with pytest. No network in tests.
- **Every pipeline step emits an OpenTelemetry span** (query path, ingestion path, and each fault-ladder rung), with the step name as span name and access group, doc id, and cache hit/miss as attributes where relevant. Never put question text or document text in span attributes.

## Definition of done (per step)

A step is done only when:
1. Its tests pass (`pytest`), and
2. A short section describing it is added to `README.md`.

Build one step at a time and stop for review after each.

## Layout

Repo name is `Production-RAG`; the Python package is `nexus` under a `src/` layout (import as `from nexus...`). This supersedes the earlier `production_rag` plan.

```
src/nexus/
├── gateway/  guardrails/  ingestion/  retrieval/  cache/  models/
├── routing/  quality/  resilience/  observability/  orchestrator/  evals/
└── settings.py          # pydantic-settings, NEXUS_* env vars, safe defaults
tests/  data/  reports/
```

Interfaces and in-memory adapters are added inside these packages as steps land (for example `cache/` holds the cache interface and its in-memory version).

## Commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```
