# Local production observability dashboard

This Streamlit app is the read/analysis surface for Whisker Rooms production AI
telemetry. It runs on an operator's machine and connects directly to PostgreSQL.
It is not imported by FastAPI, bundled into the frontend, or deployed to
Railway or Cloudflare.

The dashboard never writes. Its connection layer:

- requires `OBSERVABILITY_DATABASE_URL` and deliberately ignores `DATABASE_URL`;
- sets `default_transaction_read_only=on`;
- verifies both the session default and an active `BEGIN READ ONLY` transaction;
- wraps every dashboard query in its own `BEGIN READ ONLY` transaction;
- accepts only one `SELECT`, `WITH`, or `SHOW` statement and rejects mutation
  keywords, mutation-bearing CTEs, and stacked statements.

This is defense in depth, not a substitute for a restricted database role.

## Install locally

From the repository root:

```bash
python -m venv .venv
.venv/bin/pip install -e '.[observability-dashboard]'
```

The Streamlit and Plotly packages live in an optional dependency group. They
are not part of the production runtime dependency set.

## Configure a read-only connection

Set only the dedicated dashboard variable:

```bash
export OBSERVABILITY_DATABASE_URL='postgresql://...'
```

Use a PostgreSQL direct connection or Supabase session-mode pooler connection.
Do not use the transaction-mode pooler for session configuration. Credentials
are read from the environment and must never be committed.

### Recommended database role

Ask the database operator to create a dedicated login whose only object
privileges are `CONNECT`, schema `USAGE`, and `SELECT` on the telemetry tables.
The role should have no memberships, ownership, DDL, function execution beyond
what its reads require, or write grants. Its role default should also set
`default_transaction_read_only=on`.

An illustrative operator-reviewed setup is:

```sql
CREATE ROLE whisker_observability_reader
    LOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
ALTER ROLE whisker_observability_reader
    SET default_transaction_read_only = on;
GRANT CONNECT ON DATABASE postgres TO whisker_observability_reader;
GRANT USAGE ON SCHEMA public TO whisker_observability_reader;
GRANT SELECT ON generation_traces, feedback
    TO whisker_observability_reader;
-- After migration 010 is approved and applied:
GRANT SELECT ON evaluation_runs, generation_evaluations, llm_spend_totals
    TO whisker_observability_reader;
```

Do not run that example automatically. Adapt database name, password handling,
and grants to the actual Supabase environment. `generation_traces` and the
future evaluation tables use Row Level Security. A normal role will see only
rows allowed by applicable policies. If cross-account internal analysis is
required, the database operator must deliberately choose an audited internal
access design (for example, a narrowly scoped `BYPASSRLS` reader or
security-definer aggregate functions). The dashboard does not grant or bypass
RLS itself.

## Start safely

Bind to loopback explicitly:

```bash
streamlit run tools/observability_dashboard/app.py \
  --server.address 127.0.0.1
```

Do not bind to `0.0.0.0`. The generation inspector can reveal retained user
content and is intended for the operator sitting at that machine.

## Dashboard sections

### Overview

- generation and distinct-session counts;
- behavior/health, answer-mode, response-kind, and groundedness distributions;
- red-flag, emergency, and no-reliable-information dispositions;
- total, traceable, and historical untraceable feedback;
- trace-linked submission, thumbs-up, and thumbs-down rates;
- serving cost, cost per generation, tokens, and calls;
- V1 and V2 orchestration latency shown separately.

### V2 retrieval and evaluation

This tab activates automatically only when the required post-010 columns and
tables exist. It shows genuine semantic, lexical, fused, reranked, and final
candidate stages; consensus; rank promotion/demotion; retrieval configuration;
V2 stage latency; typed model operations; evaluator scores and failures;
serving/evaluation spend; and sufficiently sampled evaluator relationships.

### Generation inspector

The selector lists only `generation_id`, timestamp, and corner. Query and
response text are fetched only after one ID is explicitly selected. Raw content
is never included in aggregate queries and is not placed in a Streamlit cache.

## Metric definitions and version support

| Metric | Definition | Versions |
| --- | --- | --- |
| Generations | Count of retained `generation_traces` rows | V1, V2 |
| Sessions | Distinct non-null `session_id` values in the trace cohort | V1, V2 |
| Behavior / health | Trace count grouped by `corner` | V1, V2 |
| Answer mode / response kind | Trace count grouped by the recorded disposition | V1, V2 |
| Red-flag rate | `red_flag_fired` traces divided by generations | V1, V2 |
| Emergency rate/count | `response_kind='emergency_canned'` | V1, V2 |
| No reliable information | `response_kind='no_reliable_information'` | V1, V2 |
| Feedback submission rate | trace-linked feedback divided by generations in the filtered trace cohort | V1, V2 |
| Helpful / unhelpful rate | linked `thumb='up'` or `thumb='down'` divided by linked feedback | V1, V2 |
| Serving cost | Sum of trace `cost_usd`; it is realized serving cost, not the conservative reservation ledger | V1, V2 |
| Token/call usage | Sum of trace token and model-call counters | V1, V2 |
| V1 latency | `latency.total_ms`, labeled historical orchestration total | V1 only |
| V2 orchestration latency | `latency.orchestration_ms` | V2 only |
| Retrieval funnel and rank movement | Counts/ranks from actual stage observations in `retrieval` | V2 only |
| Retrieval configuration | Exact recorded provider/model/limits/fusion/content-hash JSON | V2 only |
| Model operations | Physical call JSON grouped by typed `operation` | V2 only |
| Evaluation scores/cost | Persisted offline `generation_evaluations` rows; nullable means N/A | V2/evaluation tables only |

The dashboard never combines V1 and V2 latency into one percentile. It never
manufactures semantic/lexical stages, retry counts, health primary-generation
latency, or operation metrics for V1. Unsupported panels say **Available for V2
traces only**, not zero.

Raw reranker scores are not compared across incompatible configurations. The
dashboard exposes configuration cohorts and rank movement rather than implying
that different model score scales share a unit.

## Sample-size rules

Every metric or chart displays `n`.

- p50 is available for `n >= 1`;
- p95 is unavailable for `n < 20`;
- p99 is unavailable for `n < 100`;
- correlations are unavailable below 20 paired observations and when either
  measure has no variance.

Unavailable values are shown as null/unavailable with the threshold and sample
size. The UI has no trend arrows and makes no statistical-significance claims.

## Feedback and filters

Historical feedback with `generation_id IS NULL` is counted separately and is
never attributed to a prompt, answer mode, deployment, retrieval configuration,
or evaluation. Trace filters affect only feedback joined to a generation. The
untraceable historical count uses only the selected date range.

Available filters are date range, trace schema version, corner, answer mode,
response kind, prompt version, deployment version, and evaluator version.
Filters whose columns/tables do not exist before migration 010 are disabled.

## Privacy and retention

Aggregate queries do not select account IDs, cat IDs, session IDs, raw queries,
or raw responses. Distinct sessions are counted in PostgreSQL; identifiers are
not returned. The only raw-content query requires an exact selected UUID.

The dashboard does not copy traces, write exports, call an LLM, or send content
to an external service. Database rows retain their existing deletion and
retention behavior; this tool neither extends nor changes it. Avoid screenshots
or screen sharing while the inspector is open, and close the local server when
analysis is complete.

## Tests

Run the isolated suite without any database URL:

```bash
python -B -m pytest -p no:cacheprovider tests/test_observability_dashboard.py
```

The tests use in-memory connection/query doubles and cannot connect to
production by default.
