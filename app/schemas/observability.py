"""Admin-only analytics API contracts with explicit sample sizes and versions."""

from enum import Enum
from uuid import UUID

from pydantic import AwareDatetime, Field, NonNegativeFloat, NonNegativeInt

from app.schemas.base import ContractModel
from app.schemas.enums import Corner


class MetricAvailability(str, Enum):
    AVAILABLE = "available"
    INSUFFICIENT_SAMPLE = "insufficient_sample"
    UNSUPPORTED_VERSION = "unsupported_version"
    NOT_AVAILABLE = "not_available"


class AnalyticsFilters(ContractModel):
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None
    corner: Corner | None = None
    answer_mode: str | None = None
    response_kind: str | None = None
    prompt_version: str | None = None
    evaluator_version: str | None = None
    trace_schema_version: str | None = None
    deployment_version: str | None = None
    retrieval_version: str | None = None
    embedding_model: str | None = None
    reranker_model: str | None = None


class ScalarMetric(ContractModel):
    value: float | None
    n: NonNegativeInt
    availability: MetricAvailability
    trace_schema_versions: list[str] = Field(default_factory=list)
    definition: str


class CountMetric(ContractModel):
    value: NonNegativeInt
    n: NonNegativeInt
    availability: MetricAvailability = MetricAvailability.AVAILABLE
    trace_schema_versions: list[str] = Field(default_factory=lambda: ["v1", "v2"])
    definition: str


class PercentileMetric(ContractModel):
    average: NonNegativeFloat | None
    p50: NonNegativeFloat | None
    p95: NonNegativeFloat | None
    p99: NonNegativeFloat | None
    n: NonNegativeInt
    p50_availability: MetricAvailability
    p95_availability: MetricAvailability
    p99_availability: MetricAvailability
    trace_schema_versions: list[str]
    definition: str


class DistributionItem(ContractModel):
    key: str
    count: NonNegativeInt
    rate: float | None = Field(default=None, ge=0, le=1)
    n: NonNegativeInt


class GroupedScalarMetric(ContractModel):
    key: str
    metric: ScalarMetric


class GroupedPercentileMetric(ContractModel):
    key: str
    metric: PercentileMetric


class CorrelationMetric(ContractModel):
    """Pearson correlation hidden until at least 20 paired observations exist."""

    value: float | None = Field(default=None, ge=-1, le=1)
    n: NonNegativeInt
    availability: MetricAvailability
    definition: str


class TimeSeriesPoint(ContractModel):
    bucket: AwareDatetime
    generations: NonNegativeInt = 0
    feedback_submissions: NonNegativeInt = 0
    helpful_rate: float | None = Field(default=None, ge=0, le=1)
    serving_cost_usd: NonNegativeFloat = 0.0
    evaluation_cost_usd: NonNegativeFloat = 0.0
    average_orchestration_ms: NonNegativeFloat | None = None
    orchestration_n: NonNegativeInt = 0
    total_input_tokens: NonNegativeInt = 0
    total_output_tokens: NonNegativeInt = 0
    model_calls: NonNegativeInt = 0
    average_evaluation_score: float | None = Field(default=None, ge=0, le=1)
    evaluation_n: NonNegativeInt = 0
    n: NonNegativeInt


class ObservabilitySummary(ContractModel):
    generations: CountMetric
    unique_sessions: CountMetric
    helpful_rate: ScalarMetric
    evaluation_quality: ScalarMetric
    serving_cost_usd: ScalarMetric
    evaluation_cost_usd: ScalarMetric
    orchestration_latency: PercentileMetric
    corners: list[DistributionItem]
    answer_modes: list[DistributionItem]
    response_kinds: list[DistributionItem]
    groundedness: list[DistributionItem]


class QualityAnalytics(ContractModel):
    feedback_submission_rate: ScalarMetric
    helpful_rate: ScalarMetric
    thumbs_down_rate: ScalarMetric
    groundedness_pass_rate: ScalarMetric
    helpful_by_corner: list[GroupedScalarMetric]
    helpful_by_answer_mode: list[GroupedScalarMetric]
    helpful_by_prompt_version: list[GroupedScalarMetric]
    helpful_by_groundedness: list[GroupedScalarMetric]
    evaluator_score_by_feedback: list[GroupedScalarMetric]
    evaluator_feedback_correlation: CorrelationMetric
    cost_evaluation_correlation: CorrelationMetric


class LatencyAnalytics(ContractModel):
    """Trace-v2 timings only; each metric carries its own support count."""

    stages: dict[str, PercentileMetric]
    orchestration_by_corner: list[GroupedPercentileMetric]
    orchestration_by_answer_mode: list[GroupedPercentileMetric]


class ModelCostMetric(ContractModel):
    model: str
    cost_usd: NonNegativeFloat
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    cache_read_tokens: NonNegativeInt
    cache_write_tokens: NonNegativeInt
    physical_calls: NonNegativeInt
    n: NonNegativeInt


class CostAnalytics(ContractModel):
    serving_total_usd: ScalarMetric
    evaluation_total_usd: ScalarMetric
    serving_cost_per_generation: PercentileMetric
    model_calls_per_generation: PercentileMetric
    serving_by_corner: list[GroupedScalarMetric]
    serving_by_answer_mode: list[GroupedScalarMetric]
    serving_by_model: list[ModelCostMetric]


class RetrievalAnalytics(ContractModel):
    n: NonNegativeInt
    trace_schema_versions: list[str] = Field(default_factory=lambda: ["v2"])
    semantic_candidate_average: float | None = None
    lexical_candidate_average: float | None = None
    fused_candidate_average: float | None = None
    reranked_candidate_average: float | None = None
    final_context_average: float | None = None
    genuine_consensus_rate: float | None = Field(default=None, ge=0, le=1)
    retrieval_success_rate: float | None = Field(default=None, ge=0, le=1)
    retrieval_fallback_rate: float | None = Field(default=None, ge=0, le=1)
    semantic_present_rate: float | None = Field(default=None, ge=0, le=1)
    lexical_present_rate: float | None = Field(default=None, ge=0, le=1)
    reranker_changed_top_rate: float | None = Field(default=None, ge=0, le=1)
    helpful_by_signal: list[GroupedScalarMetric] = Field(default_factory=list)
    availability: MetricAvailability


class ProblemGeneration(ContractModel):
    generation_id: UUID
    created_at: AwareDatetime
    corner: Corner
    flags: list[str]
    cost_usd: NonNegativeFloat
    orchestration_ms: NonNegativeFloat | None
    evaluation_score: float | None = Field(default=None, ge=0, le=1)
    feedback_thumb: str | None = None


class SanitizedGenerationDetail(ContractModel):
    """Admin detail intentionally excludes account, cat, and session identifiers."""

    generation_id: UUID
    created_at: AwareDatetime
    corner: Corner
    trace_schema_version: str
    deployment_version: str | None
    query: str
    response_text: str
    answer_mode: str | None
    response_kind: str | None
    outcome_reason: str | None
    retrieval: list[dict[str, object]]
    retrieval_evidence: list[dict[str, object]]
    consensus: dict[str, object]
    model_calls: list[dict[str, object]]
    latency: dict[str, object]
    serving_cost_usd: NonNegativeFloat
    groundedness: str
    red_flag_fired: bool
    evaluations: list[dict[str, object]]
    feedback: dict[str, object] | None
