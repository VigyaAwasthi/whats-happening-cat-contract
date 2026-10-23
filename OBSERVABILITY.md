# Production AI observability

Whisker Rooms records one best-effort generation trace for each behavior or
health response, links current feedback to that exact generation, and exposes
no analytics endpoint from the deployed service. Production traces contain user
content and are not application logs. They follow account export, account/cat
deletion, and the configured trace-retention window.

The observability system has three boundaries:

1. serving instrumentation records what actually happened without changing an
   answer or weakening a safety gate;
2. analytics interpret only telemetry versions that support a metric;
3. offline evaluation is sampled, reproducible, separately budgeted, and never
   placed on the synchronous chat path.

## Security and access

The deployed FastAPI service is write-side only for observability: it records
traces, feedback, model usage, and costs but serves no aggregate or trace-detail
routes. The deployed frontend contains no observability page, client, route, or
authentication mechanism.

Analysis is performed by a local-only Streamlit process connecting directly to
PostgreSQL with an environment-provided read-only credential. Raw query and
response content is loaded only after an operator selects one generation ID;
summary tables do not enumerate raw content.

The `evaluation_runs` and `generation_evaluations` tables have RLS enabled and
no user-facing policies. `PUBLIC`, `anon`, and `authenticated` receive no table
grants. Only backend infrastructure may read or write them. Frontend route
hiding is not an authorization mechanism.

## Telemetry contracts

### Trace schema versions

`generation_traces.trace_schema_version` is a metric-semantics version, not an
application release. Migration 010 labels historical rows `v1`; new collectors
write `v2`. `deployment_version` is populated automatically from
`DEPLOYMENT_VERSION`, `RAILWAY_GIT_COMMIT_SHA`, `VERCEL_GIT_COMMIT_SHA`, or
`GITHUB_SHA`, falling back to `development` locally.

Never pool values merely because their JSON keys look similar:

| Telemetry | v1 | v2 |
| --- | --- | --- |
| usage, answer mode/kind, feedback, serving cost/tokens | Supported | Supported |
| `retrieval_ms`, `generation_ms`, `validation_ms`, `total_ms` | Historical orchestration approximations only | Retained for compatibility; not used by v2 latency analytics |
| semantic/lexical/fused/reranked/final stages | Not available; old rows reconstructed stages from final results | Genuine observations emitted in the retrieval layer |
| operation-specific model calls and physical retries | Not reliable; `purpose`/`attempts` were overloaded | Supported by `operation`, `logical_call_id`, and `attempt_no` |
| `orchestration_ms` | Not available | Supported |
| `request_total_ms` | Not available | Supported when the HTTP timer completes |
| health primary-generation/regeneration timings | Not available | Supported where those operations ran |
| minimized prompt-visible evaluation context | Not available | Supported where generation had context |
| retrieval provider/configuration/content hash | Not available | Supported where retrieval ran |

The local analytics query layer reports trace versions and `n` with metrics.
Latency, physical-call, and retrieval-stage queries force `v2`; they do not
infer v2 values from v1 data. The deployed API exposes no analytics endpoint.

### Retrieval JSON v2

Each `retrieval` item is one entry at one actual stage:

```json
{
  "stage": "semantic_candidates",
  "entry_id": "kneading",
  "rank": 0,
  "lexical": null,
  "semantic": 0.83,
  "fusion": null,
  "rerank": null
}
```

Allowed v2 stages are `semantic_candidates`, `lexical_candidates`,
`fused_candidates`, `reranked_candidates`, and `final_context`. Scores retain
the meaning of their stage and provider. The companion
`retrieval_configuration` records:

- retrieval implementation version;
- embedding provider, model, and dimensions;
- reranker provider and model;
- semantic, lexical, fusion, and final-context limits;
- fusion method and version;
- corpus-content hash.

Raw reranker scores from different providers, models, or configurations are not
directly comparable. Filter or group by the retrieval configuration before
interpreting score movement.

`consensus` records genuine semantic, lexical, fused, and reranked leaders and
their agreement. It is no longer reconstructed from the final context.

### Model-call JSON v2

Each physical provider attempt is one object:

```json
{
  "purpose": "strong",
  "operation": "health_generation",
  "logical_call_id": "00000000-0000-4000-8000-000000000000",
  "attempt_no": 1,
  "cost_category": "serving",
  "model": "claude-sonnet-5",
  "prompt_version": "health-v1",
  "input_tokens": 1200,
  "output_tokens": 260,
  "cache_read_tokens": 800,
  "cache_write_tokens": 0,
  "latency_ms": 900,
  "validation": "passed",
  "cost_usd": 0.01
}
```

Typed operations match actual call sites: behavior health-signal classification,
health intake extraction, behavior generation, health generation, behavior or
health groundedness, session compaction, and production evaluation. Attempts
for one logical structured call share `logical_call_id` and increment
`attempt_no`. The deprecated v1 `attempts` field is never a retry-count metric.

### Latency JSON v2

- `orchestration_ms`: orchestrator entry through completed answer construction;
  it is not end-to-end HTTP latency.
- `request_total_ms`: server HTTP request duration when captured by middleware;
  it excludes browser/network time.
- `trace_persistence_ms`: asynchronous trace-write duration when it can be
  recorded after answer construction.
- retrieval stages: `embedding_ms`, `semantic_search_ms`, `lexical_search_ms`,
  `fusion_ms`, `parent_fetch_ms`, and `reranking_ms`.
- AI/control stages: `memory_ms`, `health_signal_ms`, `intake_extraction_ms`,
  `primary_generation_ms`, `regeneration_ms`, and `groundedness_ms`.

Tracing is best-effort. Persistence and later HTTP-timing updates run in
supervised background tasks and must not delay or replace a user response.

### Minimized evaluation context

`evaluation_context` uses `evaluation-context-v1` and forbids extra fields at
both Pydantic and database boundaries. It stores only exact prompt-visible data
needed to evaluate the served answer:

- rendered profile facts actually supplied;
- exact retrieved evidence blocks, IDs, and SHA-256 hashes;
- exact current-session text supplied, when present;
- exact long-term memory summaries supplied, when present;
- prompt-visible context version;
- evidence-set and corpus-content hashes.

It never includes auth metadata, account identifiers, storage URLs or keys,
credentials, media, unrelated profile fields, or application state that was not
shown to the model. It lives on the generation trace, so export, deletion, and
retention behavior is identical to the query and response. Derived generation
evaluations cascade when their trace is deleted; an empty run record may remain
as non-user operational metadata.

## Metric definitions

Every percentile carries its supporting `n`:

- p50 is available for `n >= 1`;
- p95 is `null` for `n < 20`;
- p99 is `null` for `n < 100`.

The dashboard renders the corresponding `insufficient_sample` state. Pearson
correlations are hidden below 20 paired observations. With the current volume
of 12 generations, the system does not calculate or imply meaningful
correlations.

### Usage

| Metric | Definition | Versions |
| --- | --- | --- |
| generations | count of retained traces in the selected cohort | v1 + v2 |
| generations over time | count grouped by trace creation day | v1 + v2 |
| unique sessions | distinct `session_id`; not users | v1 + v2 |
| corner distribution | count/rate by behavior or health | v1 + v2 |
| answer-mode distribution | count/rate of grounded/general behavior modes | v1 + v2 where populated |
| response-kind distribution | count/rate of triage, canned emergency, and no reliable information | v1 + v2 where populated |
| emergency rate | traces with deterministic red flag/canned emergency | v1 + v2 |
| no-reliable-information rate | health response kind divided by health generations | v1 + v2 |

### Human feedback and quality

Historical feedback with `generation_id IS NULL` is preserved but excluded from
generation-linked rates.

| Metric | Definition | Versions |
| --- | --- | --- |
| submission rate | trace-linked feedback rows / generations | v1 + v2 |
| helpful rate | thumbs up / trace-linked thumbs | v1 + v2 |
| thumbs-down rate | thumbs down / trace-linked thumbs | v1 + v2 |
| grouped helpfulness | helpful rate by corner, answer mode, prompt version, or groundedness | v1 + v2 |
| groundedness pass rate | passed/regenerated/safely-stripped outcomes / traces where grounding is applicable | v1 + v2 using each version's recorded outcome only |
| evaluator quality | average non-null `overall_score` for completed evaluations | evaluated v2 traces |
| evaluator vs feedback | Pearson r over latest evaluator score and binary thumb | evaluated v2; hidden below 20 pairs |
| cost vs evaluation | Pearson r over serving cost and latest evaluator score | evaluated v2; hidden below 20 pairs |

Feedback newly linked to a trace is accepted only when `generation_id`,
`cat_id`, `session_id`, and `corner` agree with that trace. An unknown supplied
generation ID is rejected rather than silently converted to NULL.

### Latency

Average, p50, p95, and p99 are calculated independently for each genuine v2
latency field. Orchestration latency is also grouped by corner and answer mode.
No v1 health `generation_ms` is interpreted as primary generation latency, and
no v1 `retrieval_ms` is treated as corrected retrieval latency.

### Cost and tokens

Serving cost is sourced from generation traces. Evaluation cost is sourced from
completed/failed judge call records and the evaluation ledger category. The
dashboard shows them separately.

Available measures are total and daily cost, average/p50/p95/p99 serving cost
per generation, serving cost by corner and answer mode, v2 serving cost/tokens
by model, v2 physical calls per generation, and input/output/cache token trends.
An unusually expensive generation is a failure-table flag; it is not evidence
of higher quality.

The persistent spend ledger uses disjoint monthly namespaces:
`global:YYYY-MM` for serving and `evaluation:YYYY-MM` for offline judges. Each
namespace has an independent hard cap and atomic reservation/reconciliation.
An evaluation cannot consume the live serving cap.

### Retrieval

Retrieval analytics use only genuine v2 stages with a recorded configuration:

- average semantic, lexical, fused, reranked, and final candidate counts;
- candidate funnel and retrieval success/fallback rate;
- semantic and lexical channel-presence rates;
- genuine channel/reranker consensus;
- whether reranking promoted or demoted the fused leader;
- retrieved-then-discarded versus never-retrieved status, derivable per trace;
- helpful rate grouped by genuine channel presence.

These describe retrieval behavior, not corpus truth. Cross-configuration raw
scores must be filtered before comparison.

## Offline production evaluation

Production evaluation is asynchronous and is never invoked from a chat request.
Every run persists judge model, evaluator version, rubric/prompt version, full
sampling configuration, seed, start/completion timestamps, counts, and cost.
Every result persists its sampling reasons, nullable applicable scores,
structured reasons, failure category, physical judge attempts, tokens, latency,
and cost. N/A is `null`, never zero.

The behavior rubric evaluates relevance, faithfulness when corpus-grounded,
answer-mode appropriateness, uncertainty, prompt-visible personalization, and
inappropriate medical escalation. The health rubric evaluates faithfulness to
the supplied veterinary evidence, citation correctness, relevance, uncertainty,
unsupported claims, and adherence to the deterministic disposition. The judge
is explicitly not an authority on medical truth; the curated corpus and coded
safety gate remain authoritative.

Deterministic emergency traces are audited without an LLM judge: the audit
checks that a canned response was used and no model call occurred.

### Sampling

The sampler takes the union of:

- 100% of thumbs-down traces;
- 100% of emergency traces;
- 100% of no-reliable-information traces;
- 100% of recorded grounding failures;
- configured deterministic samples of corpus-grounded and general-knowledge;
- a configured random control sample.

Selection is stable for a stored seed. Mandatory cohorts are never truncated by
the optional sample maximum. A uniqueness constraint prevents duplicate
evaluation of one generation in the same run; explicit new runs remain
possible.

Safe selection inspection makes no judge calls:

```bash
python -m app.evaluation.production --generation-id <uuid> --dry-run
python -m app.evaluation.production --sample 50 --dry-run
python -m app.evaluation.production --since 24h --dry-run
```

External production judging is intentionally disabled pending explicit approval
to send the minimized retained context to Anthropic for this secondary
evaluation purpose. The typed evaluator, persistence, sampling, dry run, and
separate budget are implemented and testable with an injected local fake. A
non-dry CLI invocation fails closed and performs no network call.

## Local dashboard

The implemented dashboard lives in `tools/observability_dashboard/`. It shows
generation, helpfulness, quality, serving/evaluation spend, and version-aware
latency KPIs; usage, mode, feedback, cost, token/call, evaluation, and genuine
v2 retrieval views; version/date filters; and an opt-in generation inspector.
Missing or low-volume data is shown as missing or insufficient—not as zero
quality. See its README for the dedicated read-only role, privacy behavior, and
loopback-only startup command.

## What cannot be calculated reliably

- Genuine retrieval-stage metrics, operation retries, and corrected latency for
  v1 traces.
- Browser-perceived end-to-end latency; `request_total_ms` is server-side only.
- Retrieval-score trends across incompatible models/configurations.
- Correlations at current production volume.
- Medical or corpus factual correctness from an LLM judge.
- Reproducible evaluation of v1 traces lacking exact prompt-visible context.
- Unique users; local analytics intentionally counts sessions rather than users.
- A causal relationship between cost, retrieval, latency, and feedback.

## Evaluation layers and limitations

These signals answer different questions and must not be collapsed into one
“quality” number:

1. deterministic safety tests prove coded invariants and block releases;
2. offline golden/routing evaluations detect known retrieval and prompt drift;
3. sampled production judges assess structured rubric adherence to the exact
   prompt-visible evidence, with model bias and imperfect calibration;
4. human feedback records user perception and is sparse, self-selected, and not
   medical review.

RAG-style faithfulness cannot detect a factually wrong curated source. Feedback
cannot prove safety or correctness. Evaluator scores can drift when the judge or
rubric changes, so compare only within recorded evaluator versions.

## Operations and retention

Apply retention on a schedule:

```bash
python -m app.ops.traces prune
```

The default is `TRACE_RETENTION_DAYS=90`. The account export includes retained
traces. Account deletion cascades through cats, sessions, traces, feedback links,
and generation evaluations. Run metadata contains no prompt/user content and
may remain after all selected traces expire.

Before enabling the internal page in production, set an immutable deployment
identifier and the admin subject allowlist. Before enabling an external judge,
obtain explicit secondary-processing approval, set the evaluation cap and
reviewed price table, and verify the dry-run cohort first.
