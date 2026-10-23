"""Per-request trace collection via a context variable.

Why a context variable rather than threading a parameter through every call:
the model client and the retrievers are several layers below orchestration and
are shared by both corners. Passing a collector explicitly would change the
`StructuredLLMClient` and retriever protocols — the same typed contracts the
safety tests pin — for a purely observational concern. A context variable keeps
the contracts untouched and makes it impossible for a missed parameter to
silently drop half the trace.

`asyncio.gather` copies the current context into each task it creates. Because
the collector is a mutable object held *in* the variable, appends made inside
those tasks are visible to the caller afterwards, which is what the concurrent
retrieval/signal fan-out in both orchestrators relies on.
"""

import logging
import os
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from collections.abc import Awaitable, Iterator, Sequence
from decimal import Decimal
from uuid import UUID, uuid4
from typing import TypeVar

from app.schemas.enums import Corner
from app.schemas.trace import (
    GenerationTrace,
    GroundednessOutcome,
    EvaluationContextV1,
    ModelCallTrace,
    RetrievalConsensus,
    RetrievalConfiguration,
    RetrievalStage,
    StageLatency,
    TraceSchemaVersion,
    TracedRetrievalEntry,
    utc_now,
)

logger = logging.getLogger(__name__)
TimedT = TypeVar("TimedT")


_V2_LATENCY_FIELDS = frozenset(
    {
        "embedding_ms",
        "semantic_search_ms",
        "lexical_search_ms",
        "fusion_ms",
        "parent_fetch_ms",
        "reranking_ms",
        "memory_ms",
        "health_signal_ms",
        "intake_extraction_ms",
        "primary_generation_ms",
        "regeneration_ms",
        "groundedness_ms",
    }
)


def deployment_version_from_environment() -> str:
    """Return the immutable release identifier supplied by common build systems."""

    return (
        os.getenv("DEPLOYMENT_VERSION")
        or os.getenv("RAILWAY_GIT_COMMIT_SHA")
        or os.getenv("VERCEL_GIT_COMMIT_SHA")
        or os.getenv("GITHUB_SHA")
        or "development"
    )


class TraceCollector:
    """Accumulates one generation's trace. Never raises into the request path."""

    def __init__(
        self,
        *,
        cat_id: UUID,
        session_id: UUID,
        corner: Corner,
        query: str,
        deployment_version: str | None = None,
    ) -> None:
        self.generation_id = uuid4()
        self._cat_id = cat_id
        self._session_id = session_id
        self._corner = corner
        self._query = query
        self._deployment_version = (
            deployment_version or deployment_version_from_environment()
        )
        self._started = time.perf_counter()

        self._retrieval: list[TracedRetrievalEntry] = []
        self._consensus = RetrievalConsensus()
        self._model_calls: list[ModelCallTrace] = []
        self._latency: dict[str, float] = {
            "retrieval": 0.0,
            "generation": 0.0,
            "validation": 0.0,
        }
        self._groundedness = GroundednessOutcome.NOT_APPLICABLE
        self._red_flag_rules: list[str] = []
        self._canned_response_id: str | None = None
        self._answer_mode: str | None = None
        self._response_kind: str | None = None
        self._response_text = ""
        self._response_payload: dict[str, object] | None = None
        self._evaluation_context: EvaluationContextV1 | None = None
        self._retrieval_configuration: RetrievalConfiguration | None = None
        self._outcome_reason: str | None = None
        self._prompt_version = "v1"

    # -- recording ---------------------------------------------------------

    def record_stage(
        self,
        stage: RetrievalStage,
        rows: Sequence[
            tuple[
                str,
                float | None,
                float | None,
                float | None,
                float | None,
            ]
        ],
    ) -> None:
        """Record entry ids and scores at one retrieval stage, in rank order."""
        for rank, (entry_id, lexical, semantic, fusion, rerank) in enumerate(rows):
            self._retrieval.append(
                TracedRetrievalEntry(
                    stage=stage,
                    entry_id=entry_id,
                    rank=rank,
                    lexical=None if lexical is None else max(0.0, lexical),
                    semantic=None if semantic is None else max(0.0, semantic),
                    fusion=None if fusion is None else max(0.0, fusion),
                    rerank=None if rerank is None else max(0.0, rerank),
                )
            )

    def set_consensus(self, consensus: RetrievalConsensus) -> None:
        self._consensus = consensus

    def set_consensus_coverage(self, coverage_ratio: float | None) -> None:
        """Add mode-selection coverage without erasing genuine channel leaders."""

        self._consensus = self._consensus.model_copy(
            update={"coverage_ratio": coverage_ratio}
        )

    def set_retrieval_configuration(
        self, configuration: RetrievalConfiguration
    ) -> None:
        self._retrieval_configuration = configuration

    @property
    def corpus_content_hash(self) -> str | None:
        """Exact configured corpus version visible to this retrieval pipeline."""

        if self._retrieval_configuration is None:
            return None
        return self._retrieval_configuration.corpus_content_hash

    def set_evaluation_context(self, context: EvaluationContextV1) -> None:
        self._evaluation_context = context

    def record_model_call(self, call: ModelCallTrace) -> None:
        self._model_calls.append(call)

    def add_latency(self, stage: str, milliseconds: float) -> None:
        if stage in self._latency or stage in _V2_LATENCY_FIELDS:
            self._latency[stage] = self._latency.get(stage, 0.0) + milliseconds

    @contextmanager
    def stage_timer(self, stage: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.add_latency(stage, (time.perf_counter() - started) * 1000)

    def set_groundedness(self, outcome: GroundednessOutcome) -> None:
        self._groundedness = outcome

    def record_red_flag(self, rules: Sequence[str], canned_response_id: str | None) -> None:
        self._red_flag_rules = list(rules)
        self._canned_response_id = canned_response_id

    def set_outcome(
        self,
        *,
        answer_mode: str | None = None,
        response_kind: str | None = None,
        response_text: str = "",
        response_payload: dict[str, object] | None = None,
        prompt_version: str | None = None,
        outcome_reason: str | None = None,
    ) -> None:
        if answer_mode is not None:
            self._answer_mode = answer_mode
        if response_kind is not None:
            self._response_kind = response_kind
        if response_text:
            self._response_text = response_text
        if response_payload is not None:
            self._response_payload = response_payload
        if prompt_version is not None:
            self._prompt_version = prompt_version
        if outcome_reason is not None:
            self._outcome_reason = outcome_reason

    # -- finalization ------------------------------------------------------

    def build(self) -> GenerationTrace:
        """Assemble the immutable record. Pure; safe to call once at the end."""
        return GenerationTrace(
            generation_id=self.generation_id,
            cat_id=self._cat_id,
            session_id=self._session_id,
            corner=self._corner,
            created_at=utc_now(),
            trace_schema_version=TraceSchemaVersion.V2,
            deployment_version=self._deployment_version,
            query=self._query,
            response_text=self._response_text,
            response_payload=self._response_payload,
            evaluation_context=self._evaluation_context,
            retrieval=list(self._retrieval),
            consensus=self._consensus,
            retrieval_configuration=self._retrieval_configuration,
            answer_mode=self._answer_mode,
            response_kind=self._response_kind,
            outcome_reason=self._outcome_reason,
            model_calls=list(self._model_calls),
            prompt_version=self._prompt_version,
            total_input_tokens=sum(call.input_tokens for call in self._model_calls),
            total_output_tokens=sum(call.output_tokens for call in self._model_calls),
            cache_read_tokens=sum(call.cache_read_tokens for call in self._model_calls),
            cache_write_tokens=sum(call.cache_write_tokens for call in self._model_calls),
            cost_usd=float(sum(Decimal(str(c.cost_usd)) for c in self._model_calls)),
            latency=StageLatency(
                retrieval_ms=self._latency["retrieval"],
                generation_ms=self._latency["generation"],
                validation_ms=self._latency["validation"],
                total_ms=(time.perf_counter() - self._started) * 1000,
                orchestration_ms=(time.perf_counter() - self._started) * 1000,
                **{
                    field: self._latency.get(field)
                    for field in _V2_LATENCY_FIELDS
                },
            ),
            groundedness=self._groundedness,
            red_flag_fired=bool(self._red_flag_rules),
            red_flag_rules=self._red_flag_rules,
            canned_response_id=self._canned_response_id,
            model_call_count=len(self._model_calls),
        )


_current: ContextVar[TraceCollector | None] = ContextVar("generation_trace", default=None)


def current_trace() -> TraceCollector | None:
    """The collector for the in-flight generation, or None outside one."""
    return _current.get()


async def timed_awaitable(stage: str, awaitable: Awaitable[TimedT]) -> TimedT:
    """Measure a real async operation when a trace is active."""

    collector = current_trace()
    timer = collector.stage_timer(stage) if collector is not None else nullcontext()
    with timer:
        return await awaitable


@contextmanager
def trace_scope(collector: TraceCollector) -> Iterator[TraceCollector]:
    """Bind a collector for the duration of one generation."""
    token = _current.set(collector)
    try:
        yield collector
    finally:
        _current.reset(token)
