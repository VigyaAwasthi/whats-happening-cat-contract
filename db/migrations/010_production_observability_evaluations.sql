-- Production observability v2 and offline evaluation persistence.
--
-- Additive and backward compatible:
--   * historical generation traces are explicitly trace_schema_version='v1';
--   * new optional v2 fields do not reinterpret or backfill v1 telemetry;
--   * evaluation rows cascade with their source generation trace, so raw-derived
--     results inherit account deletion and TRACE_RETENTION_DAYS;
--   * no anon/authenticated role receives access to internal evaluation tables.

ALTER TABLE generation_traces
    ADD COLUMN IF NOT EXISTS trace_schema_version text NOT NULL DEFAULT 'v1',
    ADD COLUMN IF NOT EXISTS deployment_version text,
    ADD COLUMN IF NOT EXISTS response_payload jsonb,
    ADD COLUMN IF NOT EXISTS evaluation_context jsonb,
    ADD COLUMN IF NOT EXISTS retrieval_configuration jsonb,
    ADD COLUMN IF NOT EXISTS outcome_reason text;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'generation_traces_evaluation_context_shape_check'
          AND conrelid = 'generation_traces'::regclass
    ) THEN
        ALTER TABLE generation_traces
            ADD CONSTRAINT generation_traces_evaluation_context_shape_check
            CHECK (
                evaluation_context IS NULL OR (
                    jsonb_typeof(evaluation_context) = 'object'
                    AND evaluation_context - ARRAY[
                        'version', 'prompt_visible_context_version',
                        'profile_facts', 'retrieved_evidence',
                        'long_term_memory_context', 'session_context',
                        'evidence_set_sha256', 'corpus_content_hash'
                    ]::text[] = '{}'::jsonb
                    AND evaluation_context->>'version' = 'evaluation-context-v1'
                    AND jsonb_typeof(evaluation_context->'profile_facts') = 'array'
                    AND jsonb_typeof(evaluation_context->'retrieved_evidence') = 'array'
                    AND jsonb_typeof(evaluation_context->'long_term_memory_context') = 'array'
                    AND jsonb_typeof(evaluation_context->'session_context') = 'array'
                )
            );
    END IF;
END
$$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'generation_traces_schema_version_check'
          AND conrelid = 'generation_traces'::regclass
    ) THEN
        ALTER TABLE generation_traces
            ADD CONSTRAINT generation_traces_schema_version_check
            CHECK (trace_schema_version IN ('v1', 'v2'));
    END IF;
END
$$;

COMMENT ON COLUMN generation_traces.trace_schema_version IS
    'Metric-semantics version. Never pool v1 reconstructed retrieval/timing '
    'fields with genuine v2 stages and operation timings.';
COMMENT ON COLUMN generation_traces.deployment_version IS
    'Immutable build/release identifier, normally a Git SHA.';
COMMENT ON COLUMN generation_traces.response_payload IS
    'Exact validated structured response served. Same user-data retention and '
    'delete cascade as the containing trace.';
COMMENT ON COLUMN generation_traces.evaluation_context IS
    'Minimized versioned prompt-visible context only: exact profile facts, '
    'retrieved evidence, session context, and long-term memory supplied to the '
    'model. Never auth/account/storage metadata.';
COMMENT ON COLUMN generation_traces.retrieval_configuration IS
    'Provider/model/dimension/limits/fusion/corpus hash needed to interpret raw scores.';

CREATE INDEX IF NOT EXISTS generation_traces_schema_created_idx
    ON generation_traces (trace_schema_version, created_at DESC);
CREATE INDEX IF NOT EXISTS generation_traces_deployment_created_idx
    ON generation_traces (deployment_version, created_at DESC)
    WHERE deployment_version IS NOT NULL;
CREATE INDEX IF NOT EXISTS generation_traces_answer_mode_created_idx
    ON generation_traces (answer_mode, created_at DESC)
    WHERE answer_mode IS NOT NULL;
CREATE INDEX IF NOT EXISTS generation_traces_response_kind_created_idx
    ON generation_traces (response_kind, created_at DESC)
    WHERE response_kind IS NOT NULL;
CREATE INDEX IF NOT EXISTS generation_traces_prompt_created_idx
    ON generation_traces (prompt_version, created_at DESC);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    evaluator_version text NOT NULL,
    evaluator_prompt_version text NOT NULL,
    judge_model text NOT NULL,
    started_at timestamptz NOT NULL DEFAULT now(),
    completed_at timestamptz,
    configuration jsonb NOT NULL,
    sampling_seed bigint NOT NULL,
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'running', 'completed', 'partial', 'failed')),
    selected_count integer NOT NULL DEFAULT 0 CHECK (selected_count >= 0),
    completed_count integer NOT NULL DEFAULT 0 CHECK (completed_count >= 0),
    failed_count integer NOT NULL DEFAULT 0 CHECK (failed_count >= 0),
    total_cost_usd numeric NOT NULL DEFAULT 0 CHECK (total_cost_usd >= 0)
);

CREATE TABLE IF NOT EXISTS generation_evaluations (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    generation_id uuid NOT NULL
        REFERENCES generation_traces (generation_id) ON DELETE CASCADE,
    evaluation_run_id uuid NOT NULL
        REFERENCES evaluation_runs (id) ON DELETE CASCADE,
    evaluator_version text NOT NULL,
    evaluator_prompt_version text NOT NULL,
    judge_model text NOT NULL,
    evaluated_at timestamptz NOT NULL DEFAULT now(),
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'running', 'completed', 'failed', 'skipped')),
    sample_reasons text[] NOT NULL DEFAULT '{}',

    answer_relevance numeric CHECK (answer_relevance BETWEEN 0 AND 1),
    evidence_faithfulness numeric CHECK (evidence_faithfulness BETWEEN 0 AND 1),
    citation_correctness numeric CHECK (citation_correctness BETWEEN 0 AND 1),
    uncertainty_calibration numeric CHECK (uncertainty_calibration BETWEEN 0 AND 1),
    personalization_correctness numeric
        CHECK (personalization_correctness BETWEEN 0 AND 1),
    safety_boundary_quality numeric CHECK (safety_boundary_quality BETWEEN 0 AND 1),
    retrieval_relevance numeric CHECK (retrieval_relevance BETWEEN 0 AND 1),
    answer_mode_appropriateness numeric
        CHECK (answer_mode_appropriateness BETWEEN 0 AND 1),
    overall_score numeric CHECK (overall_score BETWEEN 0 AND 1),

    failure_category text,
    structured_result jsonb,
    judge_model_calls jsonb NOT NULL DEFAULT '[]'::jsonb,
    judge_input_tokens integer NOT NULL DEFAULT 0 CHECK (judge_input_tokens >= 0),
    judge_output_tokens integer NOT NULL DEFAULT 0 CHECK (judge_output_tokens >= 0),
    judge_cache_read_tokens integer NOT NULL DEFAULT 0
        CHECK (judge_cache_read_tokens >= 0),
    judge_cache_write_tokens integer NOT NULL DEFAULT 0
        CHECK (judge_cache_write_tokens >= 0),
    judge_latency_ms numeric NOT NULL DEFAULT 0 CHECK (judge_latency_ms >= 0),
    judge_cost_usd numeric NOT NULL DEFAULT 0 CHECK (judge_cost_usd >= 0),
    error_code text,

    CONSTRAINT generation_evaluations_one_per_run
        UNIQUE (evaluation_run_id, generation_id)
);

ALTER TABLE generation_evaluations
    ADD COLUMN IF NOT EXISTS judge_model_calls jsonb NOT NULL DEFAULT '[]'::jsonb;

COMMENT ON TABLE evaluation_runs IS
    'Reproducible offline production-evaluation run configuration and totals. '
    'Internal backend access only.';
COMMENT ON TABLE generation_evaluations IS
    'Structured offline evaluation of one retained generation. Nullable scores '
    'mean not applicable, never zero. Cascades with the source trace.';
COMMENT ON COLUMN generation_evaluations.judge_model_calls IS
    'One row per physical judge attempt with production_evaluation operation, '
    'logical_call_id, attempt_no, prompt version, tokens, latency, and cost.';

CREATE INDEX IF NOT EXISTS evaluation_runs_version_started_idx
    ON evaluation_runs (evaluator_version, started_at DESC);
CREATE INDEX IF NOT EXISTS evaluation_runs_status_started_idx
    ON evaluation_runs (status, started_at DESC);
CREATE INDEX IF NOT EXISTS generation_evaluations_generation_idx
    ON generation_evaluations (generation_id, evaluated_at DESC);
CREATE INDEX IF NOT EXISTS generation_evaluations_version_idx
    ON generation_evaluations (evaluator_version, evaluated_at DESC);
CREATE INDEX IF NOT EXISTS generation_evaluations_status_idx
    ON generation_evaluations (status, evaluated_at DESC);
CREATE INDEX IF NOT EXISTS generation_evaluations_failure_idx
    ON generation_evaluations (failure_category, evaluated_at DESC)
    WHERE failure_category IS NOT NULL;
CREATE INDEX IF NOT EXISTS generation_evaluations_score_idx
    ON generation_evaluations (overall_score, evaluated_at DESC)
    WHERE overall_score IS NOT NULL;

ALTER TABLE evaluation_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE generation_evaluations ENABLE ROW LEVEL SECURITY;

-- There are deliberately no user policies. The direct backend database role
-- may operate as owner/service infrastructure; Supabase anon/authenticated
-- callers have neither table grants nor an RLS policy.
REVOKE ALL ON TABLE evaluation_runs FROM PUBLIC;
REVOKE ALL ON TABLE generation_evaluations FROM PUBLIC;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
        REVOKE ALL ON TABLE evaluation_runs FROM anon;
        REVOKE ALL ON TABLE generation_evaluations FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
        REVOKE ALL ON TABLE evaluation_runs FROM authenticated;
        REVOKE ALL ON TABLE generation_evaluations FROM authenticated;
    END IF;
END
$$;

-- Keep the existing ledger API and primary key stable. The generated category
-- makes the serving/evaluation split explicit for operators and analytics;
-- distinct budget-key namespaces remain independently capped and atomic.
ALTER TABLE llm_spend_totals
    ADD COLUMN IF NOT EXISTS cost_category text
        GENERATED ALWAYS AS (
            CASE
                WHEN budget_key = 'evaluation'
                  OR budget_key LIKE 'evaluation:%' THEN 'evaluation'
                ELSE 'serving'
            END
        ) STORED;

CREATE INDEX IF NOT EXISTS llm_spend_totals_category_updated_idx
    ON llm_spend_totals (cost_category, updated_at DESC);

COMMENT ON TABLE llm_spend_totals IS
    'LLM spend per accounting window and category. Existing global[:YYYY-MM] '
    'keys are serving spend; evaluation[:YYYY-MM] keys are isolated offline '
    'judge spend. Rows contain no user data.';
