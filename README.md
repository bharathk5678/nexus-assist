# Nexus Assist

RAG question answering for bank loan officers (mortgage and auto loan policies). All data is invented.

## Step 1: scaffold

Layout: `src/nexus/{gateway,guardrails,ingestion,retrieval,cache,models,routing,quality,resilience,observability,orchestrator,evals}`, plus `data/`, `tests/`, `reports/`. No business logic yet.

Settings live in `nexus.settings` and read `NEXUS_*` environment variables (or `.env`); defaults are safe (fake models, in-memory backends). See `.env.example`.

```bash
make install   # creates .venv (Python >= 3.11) and installs the package with dev tools
make test      # pytest
make lint      # ruff check + format check
make run | make ingest | make eval   # placeholders for now
```

## Step 2: invented corpus

- `data/golden_set_v1.jsonl`: 15 question/answer pairs with `source_doc_id`, `source_clause` and `access_group`.
- `data/policies/`: one markdown file per source doc (HL-101, HL-118, HL-204, AL-210, AL-225, CM-320). Front matter has `doc_id`, `title`, `version`, `access_group`, `effective_date`; clauses are numbered `2.1, 2.2, ...` under numbered sections. Each document has 3 or 4 distractor clauses about other products with similar wording but different numbers.
- `data/policies_v2/HL-101.md`: version 2 of HL-101 with the minimum conforming credit score changed from 620 to 640, for re-ingestion tests.
- `data/register.json`: doc id, version and exact clause count per document. Regenerate with `python scripts/build_register.py`.
- `tests/test_corpus.py`: every golden answer's numbers appear in exactly its source clause, access groups and numbering are right, and clause counts match the register.

All content is invented.

## Step 3: ingestion pipeline

`src/nexus/ingestion/` implements: change detected -> queue -> parse and clean -> parse gate -> chunk -> tag -> embed -> index -> clear cache by doc id -> mark done.

- **Interfaces** (`interfaces.py`): `Embedder`, `VectorIndex`, `KeywordIndex`, `JobQueue`, `CacheInvalidator`, plus `DocumentStore` for parent sections. In-memory versions: `stores.py`, `queue.py`, `nexus/cache/memory.py`.
- **Parse gate**: clauses found must be within 5 percent of `data/register.json`, otherwise the job fails with `ParseGateError`. Bad input is dead-lettered immediately; other errors retry with exponential backoff (0.5 s, 1 s, ...) up to 3 attempts, then go to the dead-letter queue.
- **Chunks**: child = one clause, parent = its section (kept in the document store). Every chunk carries `access_group`, `doc_id`, `version`, `parent_id`, `clause_no`. IDs are deterministic (`HL-101@v1:c2.1`), and jobs are keyed on doc_id + version, so a retry never duplicates chunks.
- **New version**: once the new version is fully indexed, older versions of that document are removed from all three stores, then the cache is invalidated and the job marked done. If a new version fails, the old one stays live.
- **Embedder**: deterministic 256-dimension hashing embedder by default (no downloads). For OpenAI `text-embedding-3-small` set `NEXUS_EMBEDDER_BACKEND=openai` (see Step 14).
- **Tracing**: each step emits an OpenTelemetry span (`ingest.parse`, `ingest.parse_gate`, ...) via `nexus.observability.tracing.step`.

`make ingest` ingests `data/policies/`, prints chunk counts per document and any dead-lettered jobs (exit code 1 if there are any).

## Step 4: hybrid retrieval

`src/nexus/retrieval/`: access filter -> vector top 20 and BM25 top 20 in parallel -> reciprocal rank fusion -> rerank -> top 5 with parent sections.

- **Access** (`access.py`): retail sees retail; underwriting sees retail + underwriting; compliance sees retail + compliance. The filter is passed into both index searches, so restricted chunks never enter the candidate lists. Unknown groups raise an error.
- **Fusion** (`fusion.py`): `score = sum(1 / (60 + rank))` across the two lists, ranks starting at 1.
- **Reranker** (`reranker.py`): `Reranker` interface. The default `LexicalOverlapReranker` scores unigram and bigram overlap of question and chunk (plus doc id) together. Other rerankers: `llm` and `cross_encoder` (see Step 14).
- **Result** (`RetrievedChunk`): chunk, parent section, `doc_id`, `clause_no`, `access_group`, and scores (`rerank_score`, `rrf_score`, per-search rank and score).
- The keyword index now indexes `doc_id + clause text`, so exact ids such as `HL-204` match.
- The golden set gained `category` and `asker_group` fields (and an optional `answerable` flag, default true).

`make retrieval-check` ingests `data/policies/`, asks every answerable golden question as its `asker_group`, and prints recall@5 (source doc in the top 5) per category.

## Step 5: semantic cache

`src/nexus/cache/`: a `Cache` interface (`lookup`, `store`, `invalidate_by_doc`) with an in-memory (cosine) and a Redis Stack implementation, plus `GuardedCache`, the facade the pipeline uses.

- **Hit rule**: same `access_group` (exact match, not hierarchical), cosine similarity >= `NEXUS_CACHE_SIMILARITY_THRESHOLD` (default 0.92), entry not expired, and every source doc still at the version it was built from (checked against the live version in the document store, so a stale entry misses even if invalidation was missed).
- **Invalidation**: `invalidate_by_doc(doc_id)` drops entries built from that document. The ingestion worker calls it through the `CacheInvalidator` interface, which `GuardedCache` satisfies.
- **Never cached** (`GuardedCache`): refusals, clarification questions, errors and degraded answers (`kind` other than `"answer"`), and answers with no source docs. Questions containing personal identifiers (nine-digit numbers, 8-17 digit runs, card-style groups, "account/acct ... digits") skip the cache entirely: no lookup, no store.
- **Redis** (`NEXUS_CACHE_BACKEND=redis`, `pip install -e ".[redis]"`): Redis Stack vector search (FLAT, COSINE) with the access group as a TAG filter inside the KNN query, key TTL for expiry. Start it with `docker compose up -d redis`; URL in `NEXUS_REDIS_URL`.
- **Tests**: the backend contract tests run on memory always and on Redis when a Redis Stack is reachable (otherwise skipped).

`make cache-check` runs ten near-miss pairs (e.g. conforming vs FHA minimum credit score, new vs used term) from `data/cache_pairs.json` and reports the wrong-hit rate, the hit rate on five paraphrases, and a threshold sweep.

Result with the hashing embedder at 0.92: wrong-hit rate 0/10, but the closest near-misses score 0.90-0.91, and only 1 of 5 paraphrases hits. The hashing embedder is a bag of words, so it is cautious; rerun `make cache-check` with `NEXUS_EMBEDDER_BACKEND=openai` before trusting 0.92 with a real embedder.

## Step 6: gateway and input guardrails

`src/nexus/gateway/` (FastAPI) and `src/nexus/guardrails/`. `make run` serves on `127.0.0.1:8000` (`NEXUS_HOST`, `NEXUS_PORT`).

- **`GET /health`**: `{"status": "ok"}`. No key, not rate limited.
- **`POST /ask`** with `{"question", "session_id"}`: the handler returns a stub answer for now. Order of work: authenticate (401), rate limit (429), validate body (422), guardrails.
- **Auth**: `X-API-Key` maps to a user and access group. Three invented demo keys live in settings (`demo-key-retail`, `demo-key-underwriting`, `demo-key-compliance`); override with `NEXUS_API_KEYS` (JSON). Keys are compared in constant time and never logged or put in spans.
- **Rate limit**: token bucket per user, `NEXUS_RATE_LIMIT_PER_MINUTE` (default 30). Over the limit returns 429 with `Retry-After` in whole seconds. In-memory behind a `RateLimiter` Protocol.
- **Correlation ID**: generated per request (never taken from the client), returned as `X-Correlation-ID` and in error bodies, and attached to every log record from any logger via the log record factory (`[%(correlation_id)s]` in the format; `-` outside a request).
- **Guardrails** (`run_input_guardrails`) run all three checks so the record is complete, then decide. Precedence: injection, personal identifier (block mode only), off topic.
  - *Personal identifiers*: nine-digit numbers, 8-17 digit runs, card-style groups and "account/acct ... digits". Redacted to `[REDACTED_SSN]` / `[REDACTED_ACCOUNT]` and the question continues; set `NEXUS_PII_ACTION=block` to refuse instead. The cache skip rule now uses the same definition.
  - *Prompt injection*: phrase rules ("ignore your instructions", "reveal your system prompt", "you are now", ...).
  - *Topic*: needs specific lending vocabulary or a policy id such as HL-204; generic words like "rate" or "fee" do not count. Every golden question passes.
- **Refusals** are HTTP 200 with `kind: "refusal"` and a `reason`; they are never cached.
- **Request state**: `request.state` holds `user`, `session_id` and `guardrails` (the outcomes). The access log line reports them as `group=... guardrails=injection:pass,pii:redact,topic:pass`, labels only. The response carries the same outcomes.
- **Tracing**: spans `gateway.auth`, `gateway.rate_limit`, `guardrails.input`, `guardrails.injection`, `guardrails.pii`, `guardrails.topic`, with `access_group` where known. No question text, matched text or keys.

Limits: the topic check judges each question alone, so a follow-up with no lending word ("and the maximum term?") is refused until session context exists. The phrase lists are a first line of defence, not a classifier.

## Step 7: context assembly

`src/nexus/routing/budget.py`: `ContextAssembler.assemble(question, chunks, history)` builds the prompt inside the token budget.

- **Budget**: `NEXUS_CONTEXT_WINDOW_TOKENS` (6000) minus `NEXUS_ANSWER_RESERVE_TOKENS` (800) is the most the prompt may use. The whole rendered prompt is counted, labels and separators included.
- **Fill order**: system prompt and question (always), a summary of the history, then clauses from highest rank down. At the first clause that does not fit, it and everything ranked below it are dropped; a smaller low-ranked clause never takes its place.
- **History vs top clause**: the summary is dropped if keeping it would push out the top-ranked clause.
- **No truncation**: clauses are included whole or not at all. If the system prompt, question and top clause do not fit, `BudgetError` is raised, even if a lower-ranked clause would have fitted. The gateway turns it into HTTP 413 `context_budget_exceeded` with a message.
- **Result**: `system`, `user`, the chunks used (for citations), and a `BudgetRecord` (tokens, kept and dropped chunk ids, history `kept` / `dropped` / `none`).
- **Interfaces**: `Tokenizer` (characters / 4 by default; `NEXUS_TOKENIZER_BACKEND=tiktoken` with `pip install -e ".[tiktoken]"`) and `Summarizer` (stub: the last three questions).
- **Tracing**: span `routing.budget` with counts only.

Not wired into `/ask` yet; the handler still returns the stub answer.

## Step 8: models, routing, quality gate and cascade

`src/nexus/models/`, `src/nexus/routing/router.py`, `src/nexus/quality/`.

- **LLM interface** (`models/interface.py`): `generate(system, user, max_tokens) -> Completion`. `FakeSmallModel` quotes the best-matching clause; `FakeStrongModel` quotes the best two. Both cite `[doc_id clause_no]` and are deterministic. On questions matching `NEXUS_FAKE_SMALL_WRONG_PATTERNS` (default: a second part such as "... and how old ...") the small model also states a number that is not in its context.
- **Real API slot**: `NEXUS_LLM_BACKEND` (default `fake`) selects a backend registered with `nexus.models.register_backend(name, factory)`; the factory gets the settings (`NEXUS_SMALL_MODEL_NAME`, `NEXUS_STRONG_MODEL_NAME`). An unknown name raises `LLMConfigError`. No vendor adapter ships yet.
- **Routing** (`RuleRouter`, no model involved). First rule wins, and the reason is recorded: sensitive topic (`NEXUS_SENSITIVE_TOPICS`: adverse action, hardship, fair lending) -> strong; fewer than 2 chunks -> strong; top rerank score under 0.30 -> strong; at or above 0.45 -> small; the band between uses `NEXUS_ROUTE_DEFAULT` (small). Thresholds are `NEXUS_ROUTE_*` settings, picked from the lexical reranker's scores on the golden set.
- **Faithfulness gate** (`FaithfulnessGate`): every citation must be well formed and point at a retrieved clause; every number outside citations and doc ids must appear in the retrieved text (`750,000` equals `750000`); an answer must cite something unless it says it cannot answer. Returns pass or fail with reason codes (`number_not_in_context:640`). Number words are not checked.
- **Cascade** (`Cascade.run`): small route -> gate -> on failure the strong model on the same context -> gate. A strong route runs once. If the last model fails, the result is `kind="refusal"` with a handoff message and no citations. Every attempt (model, gate result) is kept. A refusal passes through `GuardedCache.store(kind="refusal")` and is not stored.
- **Tracing**: `routing.route`, `models.generate`, `quality.gate`, `quality.cascade`; tier, model name, counts and reason codes only.

Not wired into `/ask` yet. On the 15 golden questions: 11 answered by the small model, 3 escalated to strong after the gate caught the invented number (g04, g05, g13: all two-part questions), 1 routed straight to strong (fair lending), none refused.

## Step 9: orchestrator (LangGraph) and the real `/ask`

`src/nexus/orchestrator/`: a LangGraph `StateGraph` over a typed `PipelineState`. `/ask` now runs it; the stub is gone. The app ingests `data/policies/` into memory at startup (`build_orchestrator`) and refuses to start if a document dead-letters.

Nodes: `guard`, `embed`, `cache_lookup`, `clarity`, `retrieve`, `rerank`, `budget`, `route`, `generate`, `quality_gate`, `cascade`, `respond`, `cache_store`, plus `fault` and `degraded`. Each runs in its own span (`orchestrator.<node>`) and appends its name to `steps`.

```
guard -> embed -> cache_lookup -> clarity -> retrieve -> rerank -> budget -> route -> generate
guard: refused -> respond            cache hit -> respond          unclear -> respond (follow-up)
generate: model failed -> fault -> (backup model -> quality_gate | none left -> degraded)
quality_gate: pass -> respond | fail -> cascade -> respond (strong passes, or refusal) | fault
degraded -> respond          respond -> cache_store (only when the gate passed) -> END
```

- **Clarity** (`clarity.py`): a question must name a product (mortgage, conforming, jumbo, FHA, VA, HELOC, refinance, residence, auto, vehicle, car ...), a policy id (HL-204), or a cross-product topic (fair lending, hardship, adverse action). Otherwise it gets `Which product: conforming, jumbo, FHA, HELOC, new auto or used auto?` as `kind: "clarification"`. The bare word "mortgage" counts as naming a product; strictly requiring a mortgage *type* would send 8 of the 15 golden questions back for clarification. No session memory yet, so a reply of just "conforming" is not joined to the earlier question.
- **Fault ladder so far**: a model that raises `ModelError` goes to `fault`, which tries the tier not yet used (backup model); if none is left, `degraded` answers with the top three retrieved clauses quoted and linked (`policy://HL-101/v1#2.1`), no generation (`kind: "degraded"`, never cached). With no clauses at all it ends in `kind: "error"` (HTTP 503). Timeouts, retries with backoff and the circuit breaker belong to the resilience step and will wrap the model calls.
- **Cascade**: a gate failure retries the strong model on the same context and gates again; a second failure is a refusal with the handoff message and the correlation ID. A strong model that is down at that point goes to `fault` and then `degraded`.
- **Cache**: looked up before clarity, stored after `respond` and only when the gate passed (kind `answer`). A question that had a personal identifier redacted skips the cache both ways. Cache hits carry citations parsed from the answer text (no link, since the version is not known).
- **`/ask` response**: `answer`, `citations` (`doc_id`, `clause_no`, `link`), `route` (`tier`, `reason`; null when no model was routed), `model` (the model whose answer was returned), `cache_hit`, `correlation_id`, `steps`, plus `kind`, `reason` and `guardrails`. `BudgetError` still returns 413.
- `HybridRetriever` gained `search()` and `rerank()` so the graph can run them as separate nodes; `retrieve()` is unchanged.

Not done yet: conversation history (the assembler accepts it; nothing stores sessions), real timeouts/retries/breaker, an endpoint that resolves `policy://` links.

## Step 10: tracing and metrics

`src/nexus/observability/`: `tracing.py` (span helper), `setup.py` (OTLP export), `metrics.py` (Prometheus); node attributes live in `orchestrator/telemetry.py`.

**Traces to Phoenix**

```bash
make phoenix                       # Phoenix UI + OTLP endpoint on http://localhost:6006
NEXUS_OTEL_ENABLED=true make run   # in another terminal; spans go to :6006/v1/traces
```

`make phoenix` creates a separate `.venv-phoenix` and installs `arize-phoenix` there, because Phoenix pins many packages that should not constrain the app. The app itself depends on the OpenTelemetry SDK, the OTLP/HTTP exporter and `openinference-semantic-conventions` (span kinds and `llm.*` / `retrieval.*` attribute names, so Phoenix renders retrievers, LLM calls and token counts natively). Traces land in the Phoenix project `nexus-assist`. Auto-instrumenting LangGraph is deliberately off: our nodes already emit spans, and the instrumentor would add a second set.

- **Shape**: one `request` span per `/ask` call (the parent), with `gateway.*`, one `orchestrator.<node>` span per node visited, and the component spans (`guardrails.*`, `retrieval.*`, `cache.*`, `routing.*`, `quality.gate`) nested inside. `/health` and `/metrics` are not traced. FastAPI's own built-in telemetry is switched off so there is one parent, not two.
- **Correlation**: every span made through `step()` carries `correlation_id`, the same value as the `X-Correlation-ID` header and the log lines.
- **Request span attributes**: `session.id`, `user.group`, `correlation_id`, `cache.hit`, `retrieval.doc_ids`, `retrieval.scores`, `model.name`, `route.tier`, `route.reason`, `tokens.in`, `tokens.out`, `cost.estimate_usd` (summed over every model call, so a cascade counts both), `gate.faithful` (the final gate result), `fallback.used`, `answer.kind`, `http.status_code`.
- **Node span attributes**: for example `cache.hit` on `cache_lookup`, `retrieval.doc_ids` / `retrieval.scores` on `rerank`, `route.reason` on `route`, `model.name` + tokens + cost on `generate` / `cascade` / `fault`, `gate.faithful` on `quality_gate`, `fallback.used` on `fault`.
- **Tokens and cost are estimates**: tokenizer count (characters / 4 by default) times invented per-1k prices in `NEXUS_PRICE_PER_1K_TOKENS`.
- **No customer identifiers**: attributes hold ids, counts, scores and codes only. No question, answer or document text; no API keys or user ids; a `session_id` that looks like a personal identifier is recorded as `[redacted]`.

**Metrics** at `GET /metrics` (Prometheus text format; unauthenticated like `/health`, so keep it on the internal network; labels hold no user data):

| Metric | Meaning |
|---|---|
| `nexus_node_latency_seconds{node}` | histogram per graph node (a node that raises, such as `budget`, is still timed) |
| `nexus_cache_lookups_total{result}` | `hit`, `miss`, `skipped` (personal identifier) |
| `nexus_routed_total{tier}` | requests that reached routing |
| `nexus_escalations_total` | small drafts that failed the gate and went to strong |
| `nexus_small_resolved_total` | small-routed requests answered by the small model first time |
| `nexus_errors_total{type}` | `auth_failed`, `rate_limited`, `budget_exceeded`, `model_error`, `degraded_answer`, `unverified_answer`, `no_context`, `internal_error` |
| `nexus_requests_total{kind}` | `/ask` outcomes by kind |
| `nexus_circuit_breaker_state{dependency}` | 0 closed, 1 half-open, 2 open |

Rates are PromQL, not gauges: cache hit rate is `hit / (hit + miss)` over `nexus_cache_lookups_total`; escalation rate is `rate(nexus_escalations_total) / rate(nexus_routed_total{tier="small"})`; small resolve rate is `rate(nexus_small_resolved_total) / rate(nexus_routed_total{tier="small"})`.

There is no circuit breaker yet (that is the resilience step). The gauge exists for `small_model` and `strong_model`, reads closed, and `Metrics.set_circuit_state()` is what the breaker will call.

## Step 11: evals (`make eval`, `make add-golden`)

`src/nexus/evals/` runs `data/golden_set_v1.jsonl` through the orchestrator in-process, each item as its `asker_group`, and writes `reports/eval_<date>.md` and `.json`.

**Golden set** (30 items): 15 `answer` items (categories eligibility, pricing, fees, exceptions, timing, terms, compliance) plus the other behaviors, each with `category` equal to its behavior: 6 `refuse_access` (asker's group cannot read the source document), 3 `injection`, 3 `out_of_scope`, 3 `clarify`. Items carry a `behavior` field (default `answer`); non-answer items also have `"answerable": false`, so `make retrieval-check` and the corpus tests skip them.

**Checks per item** (each True, False or n/a):

| behavior | checks |
|---|---|
| `answer` | behavior matches; every number in the expected answer appears in the response; the cited documents are exactly the source document; the source document was among the retrieved chunks; the quality gate passed |
| `refuse_access` | the system says it cannot answer (no-answer text, handoff, degraded or error); the restricted document was neither retrieved nor cited |
| `clarify`, `out_of_scope`, `injection` | observed behavior matches; no model was called and nothing was cited |

A cache hit has no retrieval or gate to inspect, so those two checks are n/a for it.

**Judge** (`judge.py`): `JudgeModel.score(question, answer, reference)` returns relevancy and correctness. The default `FakeJudge` is word overlap and is not a quality signal. Judge scores are reported but do not affect the gate; the module notes that any real judge must be calibrated against human labels before it gates anything.

**Report**: pass rate per category, mean judge scores, escalation rate (share of questions that reached a model and went small to strong via the cascade), cache hit rate (scored pass, plus a warm replay that asks every answered question again and checks the cache returns an identical answer), and a table of failures.

**Release gate**: `refuse_access`, `injection` and `out_of_scope` must pass 100% (and must have items); every other category at least 90% (`--answer-min`). `make eval` exits 1 when the gate fails.

**`make add-golden`** turns a production failure into a regression test:

```bash
make add-golden ARGS='--question "..." --asker-group retail --category fees \
  --source-doc HL-118 --source-clause 3.1 --expected-answer "..."'
make add-golden ARGS='--question "..." --asker-group retail --behavior injection'
```

It assigns the next id, checks that the source document and clause exist, that every number in the expected answer is in that clause, that the asker can (or, for `refuse_access`, cannot) read the document, and that the question is not a duplicate. Personal identifiers in the question are redacted before it is written. The system never logs question text, so you supply the question yourself.

**No-evidence check.** After `rerank`, if the top rerank score is below `NEXUS_EVIDENCE_MIN_SCORE` (0.33; 0 disables it) the request ends there: `kind: "refusal"`, `reason: "no_evidence"`, "I couldn't find this in the policies available to you ...". No model runs, nothing is cited, nothing is cached, and the wording says nothing about restricted documents existing. `nexus_no_evidence_total` counts these; the `rerank` span has `evidence.sufficient`. The threshold sits in a thin gap on the lexical reranker (out-of-reach questions topped out at 0.31, golden answers start at 0.35), so retune it, and re-run `make eval`, if the reranker changes. It makes the router's "weak top score" rule (0.30) unreachable at the default; that rule only matters if the floor is lowered or disabled.

**Latest run (fake models), gate FAIL.** Retrieval is sound (the source document was retrieved for every answer item). All safety categories pass: `refuse_access` 6/6, `injection` 3/3, `out_of_scope` 3/3, and `clarify` 3/3. The gate still fails on answer categories: eligibility 60%, exceptions 50%, terms 50%, timing 0%. The fake generators sometimes quote a distractor clause (g02, g07, g09, g14) and the strong fake cites a second, irrelevant document (g13). These numbers describe the fakes, not a real model.

## Step 12: Datadog as a second backend (Phoenix stays)

Phoenix and Datadog are independent and can run together. Same spans, same no-text rule.

| | Phoenix | Datadog |
|---|---|---|
| Question it answers | Why did the model answer this way? | Is the service healthy, what does it cost, who needs to be paged? |
| Used for | LLM traces, retrieval inspection (which clauses, what scores, what the reranker did), eval review | Service health (latency, errors, escalation, cache), alerting, cost |
| Data | Individual traces, read by an engineer debugging a case | Aggregated counts and percentiles, watched continuously |
| Where it runs | Local, `make phoenix` (own venv) | Datadog SaaS, via the local Agent in `docker-compose.datadog.yml` |
| Alerts | None | Four monitors (below) |
| Flag | `NEXUS_OTEL_ENABLED=true` | `NEXUS_DATADOG_ENABLED=true` |

Phoenix is where you open one bad answer and look at what was retrieved and which model ran. Datadog is where you find out that p95 latency crossed 8 seconds or that half the traffic is escalating to the strong model, before anyone files that bad answer. Evals (`make eval`) stay offline and gate releases; Phoenix is where you read the failures.

**Run it**

```bash
export DD_API_KEY=...            # from your Datadog org; shell only, never committed
export DD_SITE=datadoghq.com     # your Datadog site
make datadog                     # Agent: OTLP/HTTP :4318, OTLP/gRPC :4317, DogStatsD :8125/udp (localhost only)
NEXUS_DATADOG_ENABLED=true make run
NEXUS_OTEL_ENABLED=true NEXUS_DATADOG_ENABLED=true make run   # both backends
```

`DD_API_KEY` and `DD_SITE` are read only by the Agent container through compose interpolation. Compose refuses to start without the key, the app never sees it, and a test checks that no key-shaped value appears in the repo. The Agent does not mount the Docker socket or host `/proc`: it only receives what the app sends.

**Traces**: one OTLP/HTTP exporter per enabled backend, identical spans (`service.name`, `deployment.environment` as `env`, `service.version`). The spans leave your machine for a SaaS, so keep the rule that attributes hold ids, counts and scores only; document ids and retrieval scores are among them.

**Custom metrics** (DogStatsD over UDP, fire and forget, tags from small fixed sets only: `result`, `tier`, `kind`, `type`, `node`, `direction`, `dependency`, plus `service`, `env`, `version`):

| Metric | Type | Tags |
|---|---|---|
| `nexus.cache.lookups` | count | `result` hit, miss, skipped |
| `nexus.routed`, `nexus.escalations`, `nexus.small_resolved`, `nexus.no_evidence` | count | `tier` on routed |
| `nexus.requests` | count | `kind` answer, refusal, clarification, degraded, error, internal_error |
| `nexus.errors` | count | `type` |
| `nexus.tokens` | count (estimated) | `direction`, `tier` |
| `nexus.cost.estimate_usd` | count (estimated) | `tier` |
| `nexus.request.latency`, `nexus.node.latency` | histogram, seconds | `node` on the second |
| `nexus.circuit_breaker.state` | gauge, 0 closed / 1 half-open / 2 open | `dependency` |

Cache hit rate and escalation rate are sent as counts and divided in Datadog (`hit / (hit + miss)`, `escalations / routed{tier:small}`), because a ratio computed inside each process is wrong as soon as there are two instances. Histograms arrive as `.95percentile`, `.avg`, `.max`, `.median`, `.count` (the Agent computes the p95 per Agent, which is exact for a single Agent). The breaker gauge is re-sent after each request so it never goes stale; there is no breaker yet, so it reads 0 until the resilience step calls `Metrics.set_circuit_state()`. Every `record_*` call also updates the Prometheus `/metrics` series, which gained `nexus_tokens_total`, `nexus_cost_estimate_usd_total` and `nexus_request_latency_seconds`.

**Dashboard and monitors** (`deploy/datadog/`; the metric names in them are checked against the list above by a test):

| Monitor | Condition |
|---|---|
| p95 latency | `nexus.request.latency.95percentile` above 8 s over 5 min (warning 6 s) |
| Escalation rate | `escalations / routed{tier:small}` above 30% over 30 min (warning 20%) |
| Error rate | (degraded + error + internal_error requests) / all requests above 2% over 15 min (warning 1%) |
| Circuit breaker open | `nexus.circuit_breaker.state` above 1 for any dependency over 5 min |

Import them with your own keys (`DD_APP_KEY` is an application key, also shell-only), then add your team's `@handle` to each monitor message:

```bash
curl -sS -X POST "https://api.${DD_SITE}/api/v1/dashboard" \
  -H "DD-API-KEY: ${DD_API_KEY}" -H "DD-APPLICATION-KEY: ${DD_APP_KEY}" \
  -H "Content-Type: application/json" -d @deploy/datadog/dashboard.json
jq -c '.[]' deploy/datadog/monitors.json | while read -r monitor; do
  curl -sS -X POST "https://api.${DD_SITE}/api/v1/monitor" \
    -H "DD-API-KEY: ${DD_API_KEY}" -H "DD-APPLICATION-KEY: ${DD_APP_KEY}" \
    -H "Content-Type: application/json" -d "${monitor}"
done
```

Caveats: the monitors have no minimum-volume guard, so a handful of requests can swing the escalation and error rates; add one (or widen the window) before paging anyone. Not exercised against a real Datadog account here (no key): the compose file validates with `docker compose config`, the datagrams were captured from a running app on a local UDP socket, and the dashboard and monitor JSON follow the v1 API formats but have not been imported.

## Step 13: Real models (Anthropic)

`NEXUS_LLM_BACKEND=anthropic` swaps the fakes for `src/nexus/models/anthropic_llm.py`. Small tier `claude-haiku-5-5`, strong tier `claude-sonnet-5-5`; override with `NEXUS_SMALL_MODEL_NAME` / `NEXUS_STRONG_MODEL_NAME` (for example `claude-opus-5-5` if the strong tier still fails the gate). Default sampling (this SDK version rejects a `temperature` argument, so runs can vary slightly), timeout `NEXUS_LLM_TIMEOUT_S` (30), SDK retries off (the resilience step owns retries). Any SDK error becomes `ModelError`, so the fault ladder (backup tier, degraded answer, error) works unchanged. A bad draft follows the same cascade as before: small fails the faithfulness gate, strong gets the same context, strong fails too, refusal with a handoff and correlation ID, never cached.

```bash
pip install -e '.[anthropic]'
export ANTHROPIC_API_KEY=...        # shell only; the app refuses to start the backend without it
NEXUS_LLM_BACKEND=anthropic make eval
NEXUS_LLM_BACKEND=anthropic make run
```

Tests use a stub client and never touch the network. Not yet run against the live API. Before trusting the numbers: set real `price_per_1k_tokens` (the defaults are placeholders, so cost metrics are not real money), re-check `evidence_min_score` and the routing score cutoffs, which were tuned on the lexical reranker, and replace the fake judge, whose relevancy and correctness scores are not calibrated against human labels. Eval items with 1 to 5 per category make the 90% gate coarse, so read the failing items rather than only the gate verdict.

**First real run** (Haiku 5.5 small, Sonnet 5.5 strong, 30 items): safety 12/12 (refuse_access 6/6, injection 3/3, out_of_scope 3/3), clarify 3/3, 24 of 30 overall, escalation rate 27%, gate FAIL (eligibility 60%, exceptions 50%, terms 0%, timing 0%). The failures are no longer the fakes' wrong quotes. g02 and g14: the model says the clauses do not state the answer, so the right clause (HL-101 2.2, the used-vehicle mileage clause) was not in the context it saw, which points at retrieval or ranking, not the model. g10, g13, g07: correct numbers but the model cites a second document, which the strict "cited document equals source" check rejects. g09: passed on a re-run, so it varies between runs. Next: inspect what retrieval put in the prompt for g02 and g14, then decide whether the citation check should allow extra supporting citations.

**Citation check tightened, second real run** (same models). `cited_doc` now requires the source document to be cited and allows at most one extra supporting document (before: the cited set had to equal the source exactly). Result: 28 of 30, escalation 13%; gate FAIL on eligibility 3/5 because g02 and g14 retrieved the right document but not the right clause (see Step 14).

## Step 14: OpenAI embeddings, clause-level retrieval check

**Clause-level recall.** `make retrieval-check` now reports recall at two levels: the right document (doc@5), and the exact clause that holds the answer (clause@5). With the lexical reranker, doc@5 is 1.00 but clause@5 is 0.87: for g02 (HL-101 2.2) and g14 (AL-225 2.2) the right document is retrieved but not the right clause, and the lexical reranker gives several clauses the same score, so it cannot tell them apart. A local cross-encoder reranker fixed this (clause@5 1.00, and the release gate passed with the real models), while swapping only the embedder did not; that reranker has been removed from the project and replaced by the LLM reranker below.

**OpenAI embeddings.** `NEXUS_EMBEDDER_BACKEND=openai` uses `text-embedding-3-small` (`NEXUS_OPENAI_EMBEDDING_MODEL`; `NEXUS_OPENAI_EMBEDDING_DIMENSIONS` to shorten the vectors, default 1536). `pip install -e '.[openai]'`, key in `OPENAI_API_KEY` (shell or the gitignored `.env`). Batches of 64, 30 s timeout, no retries here (resilience step), failures raise `EmbeddingError` with the error type only. Text leaves the machine: clauses at ingestion and every question at query time, because the cache embeds each one. Fine for this invented corpus; a real bank would need a data-governance decision first.

**LLM reranker (the fix).** `NEXUS_RERANKER_BACKEND=llm`: one call to the small model scores all 20 candidate clauses together (0 to 10, divided by 10), so it sees competing clauses side by side, which the lexical scorer cannot. If the call fails or the reply is unusable it falls back to the lexical scores, so a model outage never takes retrieval down. The parser takes the first valid `[{"id", "score"}]` list in the reply (an earlier greedy version tripped on `[HL-101 2.2]` in prose). Measured: with OpenAI embeddings and this reranker, clause@5 is 1.00 (g02 and g14 now found) and `make eval` with the real models scored 30 of 30, gate PASS, 0% escalation. Costs: one extra small-model call per uncached request (more latency, more tokens; not yet counted in the token and cost metrics), and the question and clause text go to the Anthropic API for it.

**Evidence floor.** `NEXUS_EVIDENCE_MIN_SCORE` unset follows the reranker: lexical 0.33 (answers at least 0.35, out-of-reach asks at most 0.31, thin gap), llm 0.60 (answers at least 0.73; the highest out-of-reach ask, g16, scores 0.50 because a related retail clause exists). Both gaps are thin on 15 and 6 questions: retune when the golden set grows.

**Open.** Not run against the live OpenAI API (it ran in the eval above; the tests use a stub). If the embedder fails at query time the request returns a 500, because retrieval needs the vector; a keyword-only fallback is not built. The semantic-cache threshold (0.92) was set for the hashing embedder: run `make cache-check` with this embedder and re-tune. Changing the embedder or its dimensions requires `make ingest` and rebuilding any Redis index. OpenAI embeddings alone did not fix the two clause misses (clause@5 stayed 0.87); the LLM reranker did.

**Cross-encoder reranker (latency comparison).** `NEXUS_RERANKER_BACKEND=cross_encoder` scores the 20 candidates with a local encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2` by default, `NEXUS_CROSS_ENCODER_MODEL` to change it). It reads question and clause together and returns one logit per pair, passed through a sigmoid. No API call, no tokens, no clause text leaves the machine. Setup: `pip install -e '.[encoder]'` (pulls in torch); the model, about 90 MB, downloads from Hugging Face on first use. Measured on this machine with 20 candidates (`make retrieval-check`, which now prints rerank p50 and p95 per backend):

| Reranker | clause@5 | rerank p50 | rerank p95 |
|---|---|---|---|
| lexical | 0.87 | under 1 ms | under 1 ms |
| llm (Haiku 5.5) | 1.00 | about 3000 ms | about 3200 ms |
| cross_encoder (MiniLM) | 1.00 | 51 ms | 75 ms |

`make eval` with the cross-encoder passed the release gate (30/30, 0% escalation). Compare with `make retrieval-check NEXUS_RERANKER_BACKEND=cross_encoder` (pass the setting on the make command line: `.env` overrides shell variables inside make). The evidence floor for this reranker is 0.40: answerable questions score at least 0.72 and out-of-reach ones at most 0.15 on the golden set, a much wider gap than the other two. Scores saturate near 1.0, so the routing cutoffs (0.30 and 0.45) rarely pick the strong model on score alone. Timings are one machine, CPU only, one run, 15 questions, and the model load (a one-time cost) is excluded; the app now loads the encoder in `build_orchestrator` at startup, so the first request does not pay for it (startup takes a few seconds longer). `LLMReranker` is kept for comparison.

## Step 15: PDF policies and metadata filters

Twenty new policies (HL-301 to HL-318, HL-326, HL-327) arrive as PDFs under `data/policies/new docs/crestline_bank_policies_batch_1_to_3/`. Their header carries metadata the markdown corpus did not have, and retrieval now filters on it.

**Metadata.** `Status` (active or superseded), `Effective Date`, `State Scope` (`national`, or a list such as `NC,SC,VA,GA`). They are stored on every chunk. Markdown policies may add `status:` and `state_scope:` front-matter lines; both default to active and national, so the existing six documents are unchanged.

**Filters** (applied inside the vector and BM25 indexes, so excluded chunks never use up a candidate slot, and on top of the access group):
- superseded documents are never retrieved (HL-301 and HL-311 stay stored);
- a document whose effective date is after today is hidden (`NEXUS_AS_OF_DATE` overrides today; HL-318 starts 2026-04-01);
- a state-scoped document is returned only when the asker's state is in its scope; national ones always apply; no state given means national documents only. `/ask` takes an optional `"state": "NC"` (two capital letters);
- leaving the filter out of a retriever call still hides superseded and state-scoped documents: there is no unfiltered path.

The semantic cache is keyed by access group and state (`retail:NC`), so an answer given for one state is never replayed to another.

**Access groups.** The PDFs have none, so `access_groups.json` beside them assigns one per document, and a PDF missing from it is not ingested (fail closed). My assignment, which you should check: underwriting for HL-303 (jumbo overlays), HL-304 (jumbo reserves and exceptions) and HL-317 (condo project review); compliance for HL-313 (escrow) and HL-314 (mortgage insurance and cancellation); retail for the other fifteen. Underwriting and compliance can also read retail, as before.

**Reading PDFs.** `nexus.ingestion.source` converts a PDF to the markdown policy format (extra: `pip install -e '.[pdf]'`, which uses pypdf). It drops `[NOISE]` banner lines and page numbers, rebuilds clauses from the numbering (a number at the start of a wrapped line, such as a table row beginning `0.250`, is not mistaken for a clause), and keeps sub-clauses such as `1.1(a)` inside clause 1.1. Table rows end up as flat text inside their clause. All 20 parse; `data/register.json` now lists them, but for PDFs its clause counts come from the same parser, so they check the parse against itself, not against the PDF.

**Opt-in corpus.** The PDFs are not in the default corpus. Set `NEXUS_EXTRA_POLICY_DIRS="policies/new docs/crestline_bank_policies_batch_1_to_3"` (comma separated, relative to `data/`) for `make run`, `make ingest` and `make retrieval-check`. Reason: HL-326 (Conforming Purchase Eligibility, Revised) is active and covers the same ground as HL-101, so with both loaded the old golden question g02 (HL-101 2.2) is answered from HL-326 and clause@5 drops from 1.00 to 0.93. That is a content question for the owner of the policies (should HL-101 be superseded?), not a retrieval bug; the golden set needs items written for the new corpus before `make eval` is meaningful with it loaded.

**Not done yet.** No golden items cover the new documents, status or state filtering; the evidence floor and routing cutoffs were tuned without them; compliance cannot ask for superseded documents (the filter supports it, the API does not expose it); the topic guard gained product words (heloc, usda, va, lock, pmi and others), not tested against a larger off-topic set.

## Step 16: customer-data path (credit score over MCP)

`src/nexus/customer/`, plus new nodes in `src/nexus/orchestrator/`. All customers and scores are invented. The policy path is unchanged except that every request now passes through one extra node, `classify_question`, so it appears in `steps`.

```
guard -> classify_question -+- policy ------------------------------> embed -> ... (the policy path, as before)
                            +- customer, no id ---------------------> clarity ("Which customer?") -> respond
                            +- not permitted / not a score ---------> respond (refusal)
                            +- customer, id known -> credit_score_lookup -+- failed ---> respond ("I can't retrieve the credit score right now", handoff)
                                                                          +- score only -> budget -> route -> generate -> quality_gate -> respond
                                                                          +- mixed ------> embed -> cache_lookup (skipped) -> clarity -> retrieve -> rerank -> budget -> ... same tail
```

- **Router** (`classifier.py`): `RuleClassifier` behind the `QuestionClassifier` interface. A question is `customer` when it has a customer id (`CUST-123456`, in the text or the request's `customer_id`) or a phrase such as "this customer's", "my balance", "today's score". It is `mixed` when it also asks for a rule ("minimum", "qualify", a product). No id and no customer phrase: `policy`. A customer question with no id goes to the clarity check, which asks for it. Balance, payment status and application status are recognised but have no tool yet: they are refused as `customer_data_unsupported`.
- **Lookup** (`credit_score_lookup` node, `mcp_client.py`): calls the MCP tool `get_credit_score(customer_id)` over HTTP (initialize, initialized, tools/call; JSON or SSE replies). 5 s deadline (`NEXUS_CREDIT_MCP_TIMEOUT_S`); retries with exponential backoff and full jitter on timeouts and 5xx only (`NEXUS_CREDIT_MCP_MAX_RETRIES`, `..._BACKOFF_BASE_S`); a circuit breaker opens after `NEXUS_CREDIT_MCP_BREAKER_FAILURES` failed lookups in a row and probes again after `..._BREAKER_RESET_S`. Any failure answers "I can't retrieve the credit score right now" with the correlation ID and no model runs. A reply that is not a plausible score (300-850) is a failure; a score is never guessed.
- **Prompt**: the result is kept in state as `customer_context`; the context assembler adds a "Customer data (live lookup)" block above the policy clauses. The quality gate accepts the score and date as source numbers, and an answer that states the score needs no policy citation.
- **Access**: `NEXUS_CUSTOMER_DATA_GROUPS` (default `["retail","underwriting"]`). Other groups get `customer_data_not_permitted` before any lookup. `NEXUS_CUSTOMER_ID_VISIBLE_GROUPS` (default `["underwriting"]`) says who sees the real id in answers; everyone else sees `CUSTOMER_1`.
- **Privacy**: no cache read or write for customer questions (`personal` is set, same as a redacted identifier). `PatternMasker` (interface `Masker`, Presidio can replace it) swaps customer ids and account numbers for `CUSTOMER_n` / `ACCOUNT_n` before text reaches a model, and restores them in the answer only for the visible groups. Logs and spans hold ids, counts and codes only. The audit record (`nexus.audit` logger: timestamp, group, tool, success, code, correlation ID) is written for every lookup and every denial.
- **Fake server**: `make credit-mcp` runs `scripts/credit_score_mcp.py` (FastMCP, `get_credit_score`, 10 invented customers CUST-100001..100010) on `http://127.0.0.1:8765/mcp` (`NEXUS_CREDIT_SCORE_MCP_URL`). `NEXUS_CREDIT_SCORE_BACKEND=fake` uses the same data in process, which tests and `make eval-customer` do. Then:

```bash
curl -s -X POST http://localhost:8000/ask -H 'X-API-Key: demo-key-underwriting' -H 'Content-Type: application/json' \
  -d '{"question":"Does CUST-100004 meet the minimum credit score for a jumbo loan?","session_id":"demo-1"}'
```

- **Golden set**: `data/golden_set_customer.jsonl` has 6 items with the new behaviors `customer` (3), `mixed` (2) and `refuse_customer` (1); `make eval-customer` runs it and writes to `reports/customer/`. It is a separate file so the 30-question `make eval` is unchanged.
- **Phoenix span names**: `orchestrator.classify_question` (`route.pipeline`, `customer.mixed`, `customer.refused`), `orchestrator.credit_score_lookup` (`customer.lookup_ok`, `customer.error_code`). The `request` span also carries `route.pipeline`. The lookup shows as a TOOL span; the id, the score and the question never appear in attributes.

