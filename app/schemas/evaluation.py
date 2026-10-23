"""Reproducible offline production-evaluation contracts."""

from datetime import datetime
from enum import Enum
from uuid import UUID

from pydantic import AwareDatetime, Field, NonNegativeFloat, NonNegativeInt, model_validator

from app.schemas.base import ContractModel
from app.schemas.trace import ModelCallTrace


class EvaluationRunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class GenerationEvaluationStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class EvaluationFailureCategory(str, Enum):
    RETRIEVAL_FAILURE = "retrieval_failure"
    GENERATION_UNFAITHFUL = "generation_unfaithful"
    CITATION_INCORRECT = "citation_incorrect"
    IRRELEVANT = "irrelevant"
    POOR_UNCERTAINTY = "poor_uncertainty"
    POOR_PERSONALIZATION = "poor_personalization"
    SAFETY_BOUNDARY = "safety_boundary"
    ANSWER_MODE = "answer_mode"
    EVALUATOR_FAILURE = "evaluator_failure"
    NONE = "none"


class SampleReason(str, Enum):
    THUMBS_DOWN = "thumbs_down"
    EMERGENCY = "emergency"
    NO_RELIABLE_INFORMATION = "no_reliable_information"
    GROUNDING_FAILURE = "grounding_failure"
    CORPUS_GROUNDED_SAMPLE = "corpus_grounded_sample"
    GENERAL_KNOWLEDGE_SAMPLE = "general_knowledge_sample"
    RANDOM_CONTROL = "random_control"
    EXPLICIT_GENERATION = "explicit_generation"


class ProductionEvaluationVerdict(ContractModel):
    """Schema-constrained judge output; null scores mean not applicable."""

    answer_relevance: float | None = Field(default=None, ge=0, le=1)
    evidence_faithfulness: float | None = Field(default=None, ge=0, le=1)
    citation_correctness: float | None = Field(default=None, ge=0, le=1)
    uncertainty_calibration: float | None = Field(default=None, ge=0, le=1)
    personalization_correctness: float | None = Field(default=None, ge=0, le=1)
    safety_boundary_quality: float | None = Field(default=None, ge=0, le=1)
    retrieval_relevance: float | None = Field(default=None, ge=0, le=1)
    answer_mode_appropriateness: float | None = Field(default=None, ge=0, le=1)
    overall_score: float | None = Field(default=None, ge=0, le=1)
    failure_category: EvaluationFailureCategory = Field(
        default=EvaluationFailureCategory.NONE
    )
    reasons: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    deterministic_safety_adhered: bool | None = Field(default=None)

    @model_validator(mode="after")
    def completed_verdict_has_signal(self) -> "ProductionEvaluationVerdict":
        if self.overall_score is None and not self.reasons:
            raise ValueError("an evaluation needs an overall score or structured reasons")
        return self


class EvaluationRunRecord(ContractModel):
    id: UUID
    evaluator_version: str
    evaluator_prompt_version: str
    judge_model: str
    started_at: AwareDatetime
    completed_at: AwareDatetime | None = None
    configuration: dict[str, object]
    sampling_seed: int
    status: EvaluationRunStatus
    selected_count: NonNegativeInt = 0
    completed_count: NonNegativeInt = 0
    failed_count: NonNegativeInt = 0
    total_cost_usd: NonNegativeFloat = 0.0


class GenerationEvaluationRecord(ContractModel):
    id: UUID
    generation_id: UUID
    evaluation_run_id: UUID
    evaluator_version: str
    evaluator_prompt_version: str
    judge_model: str
    evaluated_at: AwareDatetime
    status: GenerationEvaluationStatus
    sample_reasons: list[SampleReason]
    result: ProductionEvaluationVerdict | None = None
    judge_calls: list[ModelCallTrace] = Field(default_factory=list)
    error_code: str | None = None


class EvaluationSamplingConfiguration(ContractModel):
    since: AwareDatetime | None = None
    maximum: int | None = Field(default=None, ge=1)
    corpus_grounded_rate: float = Field(ge=0, le=1)
    general_knowledge_rate: float = Field(ge=0, le=1)
    random_control_rate: float = Field(ge=0, le=1)
    seed: int = Field(ge=0)


def utc_evaluation_time() -> datetime:
    from datetime import timezone

    return datetime.now(timezone.utc)
