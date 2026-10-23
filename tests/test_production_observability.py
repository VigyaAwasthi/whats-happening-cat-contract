"""Versioning, privacy, analytics, and offline-evaluation invariants."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.api.routes import router as deployed_api_router
from app.evaluation.production import (
    JudgeOutcome,
    ProductionEvaluator,
    SelectedGeneration,
    select_candidates,
)
from app.evaluation.production_repository import (
    EvaluationCandidate,
    ProductionEvaluationRepository,
)
from app.llm.client import InMemorySpendLedger, SpendTracker, TokenPricing
from app.observability.analytics import (
    PostgresObservabilityAnalyticsRepository,
    correlation_metric,
    percentile_metric,
)
from app.observability.collector import TraceCollector, trace_scope
from app.observability.repository import InMemoryTraceRepository
from app.schemas.enums import Corner
from app.schemas.evaluation import (
    EvaluationSamplingConfiguration,
    ProductionEvaluationVerdict,
    SampleReason,
)
from app.schemas.observability import (
    MetricAvailability,
    SanitizedGenerationDetail,
)
from app.schemas.trace import (
    CostCategory,
    EvaluationContextV1,
    EvaluationEvidence,
    ModelCallTrace,
    ModelOperation,
    RetrievalStage,
    TraceSchemaVersion,
)


NOW = datetime.now(timezone.utc)


class EmptyDatabase:
    """Database double for empty-cohort analytics and SQL capture."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    async def fetch_one(self, query: str, params: object = None) -> dict[str, object]:
        self.queries.append(query)
        return {}

    async def fetch_all(
        self, query: str, params: object = None
    ) -> list[dict[str, object]]:
        self.queries.append(query)
        return []

    async def execute(self, query: str, params: object = None) -> int:
        self.queries.append(query)
        return 0

    def transaction(self) -> object:  # pragma: no cover - not used
        raise NotImplementedError


def _candidate(
    *,
    answer_mode: str | None = None,
    response_kind: str | None = None,
    groundedness: str = "passed",
    red_flag: bool = False,
    thumb: str | None = None,
) -> EvaluationCandidate:
    return EvaluationCandidate(
        generation_id=uuid4(),
        created_at=NOW,
        answer_mode=answer_mode,
        response_kind=response_kind,
        groundedness=groundedness,
        red_flag_fired=red_flag,
        feedback_thumb=thumb,
        trace_schema_version="v2",
    )


def _evaluation_context() -> EvaluationContextV1:
    return EvaluationContextV1(
        prompt_visible_context_version="behavior-context-v1",
        profile_facts=["name: Mochi", "age: 3 years"],
        retrieved_evidence=[
            EvaluationEvidence(
                entry_id="kneading",
                prompt_text="ENTRY_ID: kneading\nSUMMARY: Cats may knead soft surfaces.",
                content_sha256="a" * 64,
            )
        ],
        long_term_memory_context=["Mochi often kneads one blanket."],
        session_context=["user: Why this blanket?"],
        evidence_set_sha256="c" * 64,
        corpus_content_hash="b" * 64,
    )


def test_percentile_sample_policy_and_empty_data() -> None:
    empty = percentile_metric([], definition="test", versions=["v2"])
    assert empty.n == 0
    assert empty.p50 is empty.p95 is empty.p99 is None
    assert empty.p50_availability is MetricAvailability.INSUFFICIENT_SAMPLE

    nineteen = percentile_metric(range(19), definition="test", versions=["v2"])
    assert nineteen.p50 is not None
    assert nineteen.p95 is None
    assert nineteen.p99 is None
    assert nineteen.p95_availability is MetricAvailability.INSUFFICIENT_SAMPLE

    twenty = percentile_metric(range(20), definition="test", versions=["v2"])
    assert twenty.p95 is not None
    assert twenty.p99 is None

    hundred = percentile_metric(range(100), definition="test", versions=["v2"])
    assert hundred.p99 is not None
    assert hundred.n == 100


def test_correlations_are_hidden_below_twenty_pairs() -> None:
    metric = correlation_metric(
        [(float(index), float(index % 2)) for index in range(12)],
        definition="small production cohort",
    )
    assert metric.value is None
    assert metric.n == 12
    assert metric.availability is MetricAvailability.INSUFFICIENT_SAMPLE


async def test_empty_analytics_never_invents_values() -> None:
    database = EmptyDatabase()
    repository = PostgresObservabilityAnalyticsRepository(database)  # type: ignore[arg-type]
    from app.schemas.observability import AnalyticsFilters

    summary = await repository.summary(AnalyticsFilters())
    quality = await repository.quality(AnalyticsFilters())
    latency = await repository.latency(AnalyticsFilters())
    cost = await repository.cost(AnalyticsFilters())
    retrieval = await repository.retrieval(AnalyticsFilters())

    assert summary.generations.value == 0
    assert summary.helpful_rate.value is None
    assert quality.feedback_submission_rate.value is None
    assert quality.evaluator_feedback_correlation.value is None
    assert latency.stages["orchestration_ms"].n == 0
    assert cost.serving_cost_per_generation.p95 is None
    assert retrieval.n == 0
    sql = "\n".join(database.queries)
    assert "f.generation_id = t.generation_id" in sql
    assert "trace_schema_version = 'v2'" in sql


def test_evaluation_context_rejects_unrestricted_snapshot_fields() -> None:
    payload = _evaluation_context().model_dump(mode="json")
    payload["account_id"] = str(uuid4())
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        EvaluationContextV1.model_validate(payload)


def test_v2_trace_has_genuine_stage_and_operation_contracts() -> None:
    collector = TraceCollector(
        cat_id=uuid4(), session_id=uuid4(), corner=Corner.BEHAVIOR, query="kneading"
    )
    with trace_scope(collector):
        collector.record_stage(
            RetrievalStage.SEMANTIC_CANDIDATES,
            [("kneading", None, 0.8, None, None)],
        )
        collector.record_model_call(
            ModelCallTrace(
                purpose="behavior",
                operation=ModelOperation.BEHAVIOR_GENERATION,
                logical_call_id=uuid4(),
                attempt_no=1,
                cost_category=CostCategory.SERVING,
                model="reasoning-model",
                prompt_version="behavior-v1",
            )
        )
        collector.set_evaluation_context(_evaluation_context())
    trace = collector.build()
    assert trace.trace_schema_version is TraceSchemaVersion.V2
    assert trace.entries_at(RetrievalStage.SEMANTIC_CANDIDATES) == ["kneading"]
    assert not trace.entries_at(RetrievalStage.HYBRID_CANDIDATES)
    assert trace.model_calls[0].operation is ModelOperation.BEHAVIOR_GENERATION
    assert trace.model_calls[0].logical_call_id is not None
    assert trace.model_calls[0].attempt_no == 1


async def test_serving_and_evaluation_budgets_use_distinct_ledger_keys() -> None:
    ledger = InMemorySpendLedger()
    pricing = {
        "judge": TokenPricing(
            input_per_million_usd=Decimal("1"),
            output_per_million_usd=Decimal("1"),
            cache_write_per_million_usd=Decimal("1"),
            cache_read_per_million_usd=Decimal("1"),
        )
    }
    serving = SpendTracker(
        cap_usd=Decimal("1"), pricing=pricing, ledger=ledger, window="monthly"
    )
    evaluation = SpendTracker(
        cap_usd=Decimal("0.01"),
        pricing=pricing,
        ledger=ledger,
        window="monthly",
        budget_namespace="evaluation",
    )
    assert serving.budget_key.startswith("global:")
    assert evaluation.budget_key.startswith("evaluation:")
    assert serving.budget_key != evaluation.budget_key
    assert await evaluation.reserve("judge", 1000, 1000) is not None
    assert await serving.current_spend() == Decimal("0")


def test_sampler_includes_all_mandatory_cohorts_and_is_deterministic() -> None:
    candidates = [
        _candidate(thumb="down"),
        _candidate(red_flag=True, response_kind="emergency_canned"),
        _candidate(response_kind="no_reliable_information"),
        _candidate(groundedness="claims_stripped"),
        _candidate(answer_mode="general_knowledge"),
    ]
    configuration = EvaluationSamplingConfiguration(
        maximum=2,
        corpus_grounded_rate=0,
        general_knowledge_rate=1,
        random_control_rate=0,
        seed=42,
    )
    first = select_candidates(candidates, configuration)
    second = select_candidates(candidates, configuration)
    assert [item.candidate.generation_id for item in first] == [
        item.candidate.generation_id for item in second
    ]
    reasons = {reason for item in first for reason in item.reasons}
    assert {
        SampleReason.THUMBS_DOWN,
        SampleReason.EMERGENCY,
        SampleReason.NO_RELIABLE_INFORMATION,
        SampleReason.GROUNDING_FAILURE,
    }.issubset(reasons)
    # The maximum never truncates mandatory safety/quality cohorts.
    assert len(first) >= 4


def test_evaluator_scores_are_nullable_but_never_out_of_range() -> None:
    verdict = ProductionEvaluationVerdict(
        answer_relevance=0.8,
        citation_correctness=None,
        overall_score=0.8,
        reasons=["Citation correctness was not applicable."],
    )
    assert verdict.citation_correctness is None
    with pytest.raises(ValidationError):
        ProductionEvaluationVerdict(overall_score=1.1, reasons=["invalid"])


async def test_duplicate_evaluation_reservation_is_prevented() -> None:
    class DuplicateDatabase(EmptyDatabase):
        async def fetch_one(
            self, query: str, params: object = None
        ) -> dict[str, object] | None:
            self.queries.append(query)
            return None

    database = DuplicateDatabase()
    repository = ProductionEvaluationRepository(database)  # type: ignore[arg-type]
    reserved = await repository.reserve_generation(
        run_id=uuid4(),
        generation_id=uuid4(),
        evaluator_version="production-evaluator-v1",
        evaluator_prompt_version="production-evaluator-rubric-v1",
        judge_model="judge",
        sample_reasons=[SampleReason.RANDOM_CONTROL],
    )
    assert reserved is None
    assert "ON CONFLICT (evaluation_run_id, generation_id) DO NOTHING" in database.queries[0]


async def test_failed_judge_call_is_contained_and_run_is_finished() -> None:
    trace_collector = TraceCollector(
        cat_id=uuid4(), session_id=uuid4(), corner=Corner.BEHAVIOR, query="why"
    )
    trace_collector.set_evaluation_context(_evaluation_context())
    trace_collector.set_outcome(
        answer_mode="corpus_grounded",
        response_text="answer",
        response_payload={"interpretation": "answer"},
    )
    trace = trace_collector.build()
    traces = InMemoryTraceRepository()
    await traces.write(trace)

    class RaisingJudge:
        async def evaluate(self, trace: object) -> JudgeOutcome:
            raise RuntimeError("judge unavailable")

    class RecordingRepository:
        def __init__(self) -> None:
            self.run_id = uuid4()
            self.failed: list[str] = []
            self.finished = False

        async def create_run(self, **kwargs: object) -> UUID:
            return self.run_id

        async def reserve_generation(self, **kwargs: object) -> UUID:
            return uuid4()

        async def fail(
            self, evaluation_id: UUID, error_code: str, calls: object = None
        ) -> None:
            self.failed.append(error_code)

        async def complete(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("failed judge must not complete")

        async def finish_run(self, run_id: UUID) -> None:
            self.finished = True

    repository = RecordingRepository()
    evaluator = ProductionEvaluator(
        judge=RaisingJudge(),  # type: ignore[arg-type]
        judge_model="judge",
        traces=traces,  # type: ignore[arg-type]
        repository=repository,  # type: ignore[arg-type]
    )
    selected = [
        SelectedGeneration(
            candidate=EvaluationCandidate(
                generation_id=trace.generation_id,
                created_at=trace.created_at,
                answer_mode=trace.answer_mode,
                response_kind=trace.response_kind,
                groundedness=trace.groundedness.value,
                red_flag_fired=False,
                feedback_thumb=None,
                trace_schema_version="v2",
            ),
            reasons=(SampleReason.RANDOM_CONTROL,),
        )
    ]
    await evaluator.run(
        selected,
        EvaluationSamplingConfiguration(
            corpus_grounded_rate=0,
            general_knowledge_rate=0,
            random_control_rate=1,
            seed=1,
        ),
    )
    assert repository.failed == ["JUDGE_FAILED"]
    assert repository.finished is True


def test_local_detail_contract_does_not_expose_owner_scope_ids() -> None:
    fields = set(SanitizedGenerationDetail.model_fields)
    assert "account_id" not in fields
    assert "cat_id" not in fields
    assert "session_id" not in fields


def test_deployed_api_exposes_no_observability_read_surface() -> None:
    paths = {getattr(route, "path", "") for route in deployed_api_router.routes}
    assert not any(path.startswith("/internal/observability") for path in paths)


def test_migration_is_additive_versioned_and_private() -> None:
    migration = Path("db/migrations/010_production_observability_evaluations.sql").read_text()
    assert "trace_schema_version text NOT NULL DEFAULT 'v1'" in migration
    assert "evaluation-context-v1" in migration
    assert "ENABLE ROW LEVEL SECURITY" in migration
    assert "REVOKE ALL ON TABLE evaluation_runs FROM authenticated" in migration
    assert "REFERENCES generation_traces (generation_id) ON DELETE CASCADE" in migration
    assert "cost_category text" in migration
