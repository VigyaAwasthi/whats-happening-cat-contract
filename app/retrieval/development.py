"""Seeded deterministic corpus retrieval for zero-cost development."""

import re
from collections.abc import Sequence
from typing import TypeVar

from app.schemas.corpora import BehaviorEntry, CorporaEntryBase, HealthEntry
from app.observability.collector import current_trace
from app.schemas.trace import (
    RetrievalConfiguration,
    RetrievalConsensus,
    RetrievalStage,
)
from app.tools.contracts import (
    BehaviorKnowledgeRetriever,
    BehaviorKnowledgeRetrieverInput,
    BehaviorKnowledgeRetrieverOutput,
    RankedBehaviorEntry,
    RankedHealthEntry,
    RetrievalScores,
    VetKnowledgeRetriever,
    VetKnowledgeRetrieverInput,
    VetKnowledgeRetrieverOutput,
)

CorpusEntryT = TypeVar("CorpusEntryT", bound=CorporaEntryBase)


class InMemoryVetKnowledgeRetriever(VetKnowledgeRetriever):
    """Token-overlap development retriever over validated health parents."""

    def __init__(
        self,
        entries: list[HealthEntry],
        final_size: int = 5,
        trace_configuration: RetrievalConfiguration | None = None,
    ) -> None:
        self._entries = entries
        self._limit = final_size
        self._trace_configuration = trace_configuration

    async def retrieve(
        self, request: VetKnowledgeRetrieverInput
    ) -> VetKnowledgeRetrieverOutput:
        filtered = [
            entry
            for entry in self._entries
            if (
                not request.filters.body_systems
                or entry.body_system in request.filters.body_systems
            )
            and (
                not request.filters.urgency_tiers
                or entry.urgency_tier in request.filters.urgency_tiers
            )
        ]
        ranked = _rank(request.query, filtered)
        _trace_development_ranking(ranked, self._trace_configuration)
        return VetKnowledgeRetrieverOutput(
            entries=[
                RankedHealthEntry(
                    entry_id=entry.id,
                    scores=RetrievalScores(
                        lexical=score, semantic=score, rerank=score
                    ),
                    entry=entry,
                )
                for score, entry in ranked[: self._limit]
            ]
        )


class InMemoryBehaviorKnowledgeRetriever(BehaviorKnowledgeRetriever):
    """Token-overlap development retriever over validated behavior parents."""

    def __init__(
        self,
        entries: list[BehaviorEntry],
        final_size: int = 5,
        trace_configuration: RetrievalConfiguration | None = None,
    ) -> None:
        self._entries = entries
        self._limit = final_size
        self._trace_configuration = trace_configuration

    async def retrieve(
        self, request: BehaviorKnowledgeRetrieverInput
    ) -> BehaviorKnowledgeRetrieverOutput:
        filtered = [
            entry
            for entry in self._entries
            if (
                request.filters.category is None
                or entry.category is request.filters.category
            )
            and (
                request.filters.confidence is None
                or entry.confidence is request.filters.confidence
            )
        ]
        ranked = _rank(request.query, filtered)
        _trace_development_ranking(ranked, self._trace_configuration)
        return BehaviorKnowledgeRetrieverOutput(
            entries=[
                RankedBehaviorEntry(
                    entry_id=entry.id,
                    scores=RetrievalScores(
                        lexical=score, semantic=score, rerank=score
                    ),
                    entry=entry,
                )
                for score, entry in ranked[: self._limit]
            ]
        )


def _rank(
    query: str, entries: Sequence[CorpusEntryT]
) -> list[tuple[float, CorpusEntryT]]:
    query_terms = _terms(query)
    ranked: list[tuple[float, CorpusEntryT]] = []
    for entry in entries:
        text = " ".join(
            [entry.topic, entry.summary, *entry.aliases, *entry.keywords]
        )
        overlap = query_terms & _terms(text)
        if overlap:
            ranked.append((float(len(overlap)), entry))
    ranked.sort(key=lambda pair: (-pair[0], pair[1].id))
    return ranked


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def _trace_development_ranking(
    ranked: Sequence[tuple[float, CorpusEntryT]],
    configuration: RetrievalConfiguration | None,
) -> None:
    """Record actual deterministic development stages at the retriever boundary."""

    collector = current_trace()
    if collector is None:
        return
    if configuration is not None:
        collector.set_retrieval_configuration(configuration)
    rows = [(entry.id, score, score, score, score) for score, entry in ranked]
    collector.record_stage(RetrievalStage.SEMANTIC_CANDIDATES, rows)
    collector.record_stage(RetrievalStage.LEXICAL_CANDIDATES, rows)
    collector.record_stage(RetrievalStage.FUSED_CANDIDATES, rows)
    collector.record_stage(RetrievalStage.RERANKED_CANDIDATES, rows)
    top = ranked[0][1].id if ranked else None
    collector.set_consensus(
        RetrievalConsensus(
            top_entry_id=top,
            semantic_top_entry_id=top,
            lexical_top_entry_id=top,
            fused_top_entry_id=top,
            reranked_top_entry_id=top,
            semantic_agrees=top is not None,
            lexical_agrees=top is not None,
            rerank_agrees=top is not None,
        )
    )
