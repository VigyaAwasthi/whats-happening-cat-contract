"""Versioned production generation-trace contracts.

Trace v1 is retained for historical rows. Trace v2 corrects retrieval-stage,
model-call, and latency semantics and adds a deliberately minimized evaluation
context. Analytics must opt in to the versions that support each metric; a v1
field and a similarly named v2 field are never silently pooled.
"""

from datetime import datetime
from enum import Enum
from uuid import UUID

from pydantic import (
    AwareDatetime,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
)

from app.schemas.base import ContractModel
from app.schemas.enums import Corner


class TraceSchemaVersion(str, Enum):
    """Telemetry schema with stable metric semantics."""

    V1 = "v1"
    V2 = "v2"


class RetrievalStage(str, Enum):
    """Versioned retrieval stages.

    ``hybrid_candidates`` and ``post_rerank`` are v1-only reconstructed stages.
    The remaining stages are v2 observations emitted by the retrieval layer.
    """

    HYBRID_CANDIDATES = "hybrid_candidates"
    POST_RERANK = "post_rerank"
    SEMANTIC_CANDIDATES = "semantic_candidates"
    LEXICAL_CANDIDATES = "lexical_candidates"
    FUSED_CANDIDATES = "fused_candidates"
    RERANKED_CANDIDATES = "reranked_candidates"
    FINAL_CONTEXT = "final_context"


class RetrievalProvider(str, Enum):
    """Providers whose score scales must be interpreted separately."""

    POSTGRES = "postgres"
    VOYAGE = "voyage"
    HOSTED = "hosted"
    LOCAL = "local"
    DEVELOPMENT = "development"


class ModelOperation(str, Enum):
    """Actual structured-model call sites, independent of model tier."""

    BEHAVIOR_HEALTH_SIGNAL = "behavior_health_signal"
    HEALTH_INTAKE_EXTRACTION = "health_intake_extraction"
    BEHAVIOR_GENERATION = "behavior_generation"
    HEALTH_GENERATION = "health_generation"
    BEHAVIOR_GROUNDEDNESS = "behavior_groundedness"
    HEALTH_GROUNDEDNESS = "health_groundedness"
    SESSION_COMPACTION = "session_compaction"
    PRODUCTION_EVALUATION = "production_evaluation"


class CostCategory(str, Enum):
    """Disjoint ledgers: offline evaluation cannot consume serving budget."""

    SERVING = "serving"
    EVALUATION = "evaluation"


class TracedRetrievalEntry(ContractModel):
    """One entry's position and scores at one observed stage.

    Raw scores are meaningful only alongside ``RetrievalConfiguration``. In
    particular, reranker scores from different providers/models are never
    assumed to share a scale.
    """

    stage: RetrievalStage = Field(description="Observed retrieval stage.")
    entry_id: str = Field(min_length=1, description="Stable corpus entry id.")
    rank: NonNegativeInt = Field(description="Zero-based rank within this stage.")
    lexical: NonNegativeFloat | None = Field(default=None)
    semantic: NonNegativeFloat | None = Field(default=None)
    fusion: NonNegativeFloat | None = Field(default=None)
    rerank: NonNegativeFloat | None = Field(default=None)


class RetrievalConsensus(ContractModel):
    """Genuine v2 channel agreement, or the historical v1 approximation."""

    top_entry_id: str | None = Field(default=None)
    semantic_top_entry_id: str | None = Field(default=None)
    lexical_top_entry_id: str | None = Field(default=None)
    fused_top_entry_id: str | None = Field(default=None)
    reranked_top_entry_id: str | None = Field(default=None)
    semantic_agrees: bool = Field(default=False)
    lexical_agrees: bool = Field(default=False)
    rerank_agrees: bool = Field(default=False)
    coverage_ratio: float | None = Field(default=None, ge=0, le=1)


class RetrievalConfiguration(ContractModel):
    """Configuration required to interpret one retrieval trace reproducibly."""

    version: str = Field(min_length=1, description="Retrieval implementation version.")
    embedding_provider: RetrievalProvider
    embedding_model: str = Field(min_length=1)
    embedding_dimensions: PositiveInt
    reranker_provider: RetrievalProvider
    reranker_model: str = Field(min_length=1)
    semantic_limit: PositiveInt
    lexical_limit: PositiveInt
    fusion_limit: PositiveInt
    final_context_limit: PositiveInt
    fusion_method: str = Field(min_length=1)
    fusion_version: str = Field(min_length=1)
    corpus_content_hash: str | None = Field(default=None)


class EvaluationEvidence(ContractModel):
    """Exact corpus block supplied to generation, with no unrelated entry data."""

    entry_id: str = Field(min_length=1)
    prompt_text: str = Field(min_length=1)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class EvaluationContextV1(ContractModel):
    """Minimized, versioned prompt-visible context for reproducible evaluation.

    This contains only information actually supplied to generation: rendered
    profile facts, retrieved evidence blocks, long-term memory summaries, and
    current-session context. It deliberately cannot carry auth metadata,
    account identifiers, media/storage data, credentials, or unused profile
    fields. It lives on the generation trace and therefore inherits the trace's
    export, account/cat deletion cascade, and retention window.
    """

    version: str = Field(default="evaluation-context-v1", frozen=True)
    prompt_visible_context_version: str = Field(min_length=1)
    profile_facts: list[str] = Field(default_factory=list)
    retrieved_evidence: list[EvaluationEvidence] = Field(default_factory=list)
    long_term_memory_context: list[str] = Field(default_factory=list)
    session_context: list[str] = Field(default_factory=list)
    evidence_set_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    corpus_content_hash: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )


class GroundednessOutcome(str, Enum):
    """What the groundedness validator did to the draft."""

    NOT_APPLICABLE = "not_applicable"
    PASSED = "passed"
    CLAIMS_STRIPPED = "claims_stripped"
    REGENERATED = "regenerated"
    FAILED_FELL_BACK = "failed_fell_back"


class ModelCallTrace(ContractModel):
    """One physical model API attempt.

    V2 groups attempts using ``logical_call_id`` and counts retries from distinct
    ``attempt_no`` values. The legacy ``attempts`` field remains readable for v1
    rows but is never used as a retry-count metric.
    """

    purpose: str = Field(min_length=1, description="Legacy model tier label.")
    operation: ModelOperation | None = Field(default=None)
    logical_call_id: UUID | None = Field(default=None)
    attempt_no: PositiveInt | None = Field(default=None)
    cost_category: CostCategory = Field(default=CostCategory.SERVING)
    model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    input_tokens: NonNegativeInt = Field(default=0)
    output_tokens: NonNegativeInt = Field(default=0)
    cache_read_tokens: NonNegativeInt = Field(default=0)
    cache_write_tokens: NonNegativeInt = Field(default=0)
    latency_ms: NonNegativeFloat = Field(default=0.0)
    validation: str = Field(default="unknown")
    attempts: NonNegativeInt = Field(
        default=1, description="Deprecated v1 attempt ordinal; do not aggregate."
    )
    cost_usd: NonNegativeFloat = Field(default=0.0)


class StageLatency(ContractModel):
    """Versioned latency values with deliberately distinct semantics.

    The first four fields are retained for v1 reads. V2 metrics use
    ``orchestration_ms`` and the operation-specific fields. ``request_total_ms``
    is nullable because it may only be populated by an HTTP-layer timer; it must
    never be inferred from orchestration time. ``trace_persistence_ms`` measures
    the best-effort trace write when it can be observed independently.
    """

    retrieval_ms: NonNegativeFloat = Field(default=0.0)
    generation_ms: NonNegativeFloat = Field(default=0.0)
    validation_ms: NonNegativeFloat = Field(default=0.0)
    total_ms: NonNegativeFloat = Field(default=0.0)
    orchestration_ms: NonNegativeFloat | None = Field(default=None)
    request_total_ms: NonNegativeFloat | None = Field(default=None)
    trace_persistence_ms: NonNegativeFloat | None = Field(default=None)
    embedding_ms: NonNegativeFloat | None = Field(default=None)
    semantic_search_ms: NonNegativeFloat | None = Field(default=None)
    lexical_search_ms: NonNegativeFloat | None = Field(default=None)
    fusion_ms: NonNegativeFloat | None = Field(default=None)
    parent_fetch_ms: NonNegativeFloat | None = Field(default=None)
    reranking_ms: NonNegativeFloat | None = Field(default=None)
    memory_ms: NonNegativeFloat | None = Field(default=None)
    health_signal_ms: NonNegativeFloat | None = Field(default=None)
    intake_extraction_ms: NonNegativeFloat | None = Field(default=None)
    primary_generation_ms: NonNegativeFloat | None = Field(default=None)
    regeneration_ms: NonNegativeFloat | None = Field(default=None)
    groundedness_ms: NonNegativeFloat | None = Field(default=None)


class GenerationTrace(ContractModel):
    """Everything needed to explain one answer within the retention window."""

    generation_id: UUID
    cat_id: UUID = Field(description="Cat isolation key.")
    session_id: UUID
    corner: Corner
    created_at: AwareDatetime
    trace_schema_version: TraceSchemaVersion = Field(default=TraceSchemaVersion.V1)
    deployment_version: str | None = Field(default=None)

    query: str = Field(default="")
    response_text: str = Field(default="")
    response_payload: dict[str, object] | None = Field(default=None)
    evaluation_context: EvaluationContextV1 | None = Field(default=None)

    retrieval: list[TracedRetrievalEntry] = Field(default_factory=list)
    consensus: RetrievalConsensus = Field(default_factory=RetrievalConsensus)
    retrieval_configuration: RetrievalConfiguration | None = Field(default=None)

    answer_mode: str | None = Field(default=None)
    response_kind: str | None = Field(default=None)
    outcome_reason: str | None = Field(default=None)

    model_calls: list[ModelCallTrace] = Field(default_factory=list)
    prompt_version: str = Field(default="v1")
    model_call_count: NonNegativeInt = Field(default=0)
    total_input_tokens: NonNegativeInt = Field(default=0)
    total_output_tokens: NonNegativeInt = Field(default=0)
    cache_read_tokens: NonNegativeInt = Field(default=0)
    cache_write_tokens: NonNegativeInt = Field(default=0)
    cost_usd: NonNegativeFloat = Field(default=0.0)
    latency: StageLatency = Field(default_factory=StageLatency)

    groundedness: GroundednessOutcome = Field(default=GroundednessOutcome.NOT_APPLICABLE)
    red_flag_fired: bool = Field(default=False)
    red_flag_rules: list[str] = Field(default_factory=list)
    canned_response_id: str | None = Field(default=None)

    def entries_at(self, stage: RetrievalStage) -> list[str]:
        return [
            item.entry_id
            for item in sorted(
                (row for row in self.retrieval if row.stage is stage),
                key=lambda row: row.rank,
            )
        ]


def utc_now() -> datetime:
    """Timezone-aware creation stamp, isolated so tests can freeze it."""

    from datetime import timezone

    return datetime.now(timezone.utc)
