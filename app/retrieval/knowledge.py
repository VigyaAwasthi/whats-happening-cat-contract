"""Phase 1 retriever interface implementations."""

import logging
import re
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass

from app.ingestion.embeddings import EmbeddingProvider
from app.retrieval.repository import HybridCandidates, HybridSearchRepository
from app.retrieval.rerank import RerankResult, Reranker
from app.schemas.corpora import BehaviorEntry, HealthEntry
from app.schemas.enums import BodySystem, ToolErrorCode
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
    ToolError,
    VetKnowledgeRetriever,
    VetKnowledgeRetrieverInput,
    VetKnowledgeRetrieverOutput,
)

logger = logging.getLogger(__name__)
RRF_K = 60


@dataclass(frozen=True)
class _AcceptedRerankItem:
    index: int
    score: float | None


@dataclass(frozen=True)
class _FusionScore:
    semantic: float
    lexical: float
    fusion: float


class PostgresVetKnowledgeRetriever(VetKnowledgeRetriever):
    """Hybrid child-match/parent-return implementation for medical facts."""

    def __init__(
        self,
        repository: HybridSearchRepository,
        embedder: EmbeddingProvider,
        reranker: Reranker,
        *,
        rerank_pool_size: int = 20,
        final_size: int = 5,
        minimum_rerank_score: float = 0.05,
        trace_configuration: RetrievalConfiguration | None = None,
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._reranker = reranker
        self._rerank_pool_size = rerank_pool_size
        self._final_size = final_size
        self._minimum_rerank_score = minimum_rerank_score
        self._trace_configuration = trace_configuration

    async def retrieve(
        self, request: VetKnowledgeRetrieverInput
    ) -> VetKnowledgeRetrieverOutput:
        try:
            systems = request.filters.body_systems or infer_body_systems(request.query)
            collector = current_trace()
            if collector is not None and self._trace_configuration is not None:
                collector.set_retrieval_configuration(self._trace_configuration)
            embedding_timer = (
                collector.stage_timer("embedding_ms")
                if collector is not None
                else nullcontext()
            )
            with embedding_timer:
                embedding = await self._embedder.embed_query(request.query)
            candidates = await self._repository.health_candidates(
                request.query,
                embedding,
                cat_id=request.cat_id,
                body_systems=systems,
                urgency_tiers=request.filters.urgency_tiers,
            )
            _record_channel_candidates(candidates)
            fusion_timer = (
                collector.stage_timer("fusion_ms")
                if collector is not None
                else nullcontext()
            )
            with fusion_timer:
                fused_ids, scores = _rrf(candidates, self._rerank_pool_size)
            _record_fused_candidates(fused_ids, scores)
            parent_timer = (
                collector.stage_timer("parent_fetch_ms")
                if collector is not None
                else nullcontext()
            )
            with parent_timer:
                parents = await self._repository.fetch_health(
                    fused_ids, cat_id=request.cat_id
                )
            rerank_timer = (
                collector.stage_timer("reranking_ms")
                if collector is not None
                else nullcontext()
            )
            with rerank_timer:
                ranked, rerank_result, rerank_error = await _rerank_health(
                    request.query,
                    parents,
                    scores,
                    self._reranker,
                    self._final_size,
                    self._minimum_rerank_score,
                )
            _record_reranked_candidates(parents, scores, rerank_result)
            _record_genuine_consensus(candidates, fused_ids, parents, rerank_result, ranked)
            return VetKnowledgeRetrieverOutput(entries=ranked, error=rerank_error)
        except Exception as exc:  # repository/provider exceptions fail at tool boundary
            logger.exception("veterinary retrieval failed closed")
            return VetKnowledgeRetrieverOutput(
                entries=[],
                error=_tool_error(str(exc)),
            )


class PostgresBehaviorKnowledgeRetriever(BehaviorKnowledgeRetriever):
    """Hybrid parent retrieval that preserves candidates for evidence selection.

    Behavior reranker magnitudes are not calibrated relevance probabilities, so
    this layer ranks candidates but does not discard them by absolute score.
    """

    def __init__(
        self,
        repository: HybridSearchRepository,
        embedder: EmbeddingProvider,
        reranker: Reranker,
        *,
        rerank_pool_size: int = 20,
        final_size: int = 5,
        trace_configuration: RetrievalConfiguration | None = None,
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._reranker = reranker
        self._rerank_pool_size = rerank_pool_size
        self._final_size = final_size
        self._trace_configuration = trace_configuration

    async def retrieve(
        self, request: BehaviorKnowledgeRetrieverInput
    ) -> BehaviorKnowledgeRetrieverOutput:
        try:
            collector = current_trace()
            if collector is not None and self._trace_configuration is not None:
                collector.set_retrieval_configuration(self._trace_configuration)
            embedding_timer = (
                collector.stage_timer("embedding_ms")
                if collector is not None
                else nullcontext()
            )
            with embedding_timer:
                embedding = await self._embedder.embed_query(request.query)
            candidates = await self._repository.behavior_candidates(
                request.query,
                embedding,
                cat_id=request.cat_id,
                category=request.filters.category,
                confidence=request.filters.confidence,
            )
            _record_channel_candidates(candidates)
            fusion_timer = (
                collector.stage_timer("fusion_ms")
                if collector is not None
                else nullcontext()
            )
            with fusion_timer:
                fused_ids, scores = _rrf(candidates, self._rerank_pool_size)
            _record_fused_candidates(fused_ids, scores)
            parent_timer = (
                collector.stage_timer("parent_fetch_ms")
                if collector is not None
                else nullcontext()
            )
            with parent_timer:
                parents = await self._repository.fetch_behavior(
                    fused_ids, cat_id=request.cat_id
                )
            rerank_timer = (
                collector.stage_timer("reranking_ms")
                if collector is not None
                else nullcontext()
            )
            with rerank_timer:
                ranked, rerank_result, rerank_error = await _rerank_behavior(
                    request.query,
                    parents,
                    scores,
                    self._reranker,
                    self._final_size,
                )
            _record_reranked_candidates(parents, scores, rerank_result)
            _record_genuine_consensus(candidates, fused_ids, parents, rerank_result, ranked)
            return BehaviorKnowledgeRetrieverOutput(
                entries=ranked, error=rerank_error
            )
        except Exception as exc:
            logger.exception("behavior retrieval failed closed")
            return BehaviorKnowledgeRetrieverOutput(
                entries=[],
                error=_tool_error(str(exc)),
            )


def infer_body_systems(query: str) -> list[BodySystem]:
    """Conservative deterministic metadata inference used as a hard SQL filter."""
    text = query.casefold()
    mappings = {
        BodySystem.URINARY: ("pee", "urine", "urinary", "litter box", "flutd"),
        BodySystem.RESPIRATORY: ("breath", "cough", "wheez", "asthma"),
        BodySystem.DIGESTIVE: ("vomit", "throwing up", "diarrhea", "stool", "poop"),
        BodySystem.EYES: ("eye", "squint", "pupil"),
        BodySystem.EARS: ("ear",),
        BodySystem.SKIN: ("skin", "itch", "fur", "hair loss"),
        BodySystem.DENTAL: ("tooth", "teeth", "mouth", "gum", "breath"),
        BodySystem.KIDNEY: ("kidney", "drinking", "thirst"),
        BodySystem.NEUROLOGICAL: ("seizure", "collapse", "unresponsive"),
        BodySystem.TOXIN: ("toxin", "poison", "lily", "medication", "pill"),
        BodySystem.MUSCULOSKELETAL: ("limp", "leg", "weight", "jump"),
    }
    matches = [
        system
        for system, terms in mappings.items()
        if any(re.search(rf"\b{re.escape(term)}", text) for term in terms)
    ]
    return matches[:1] if len(matches) == 1 else []


def _rrf(
    candidates: HybridCandidates, limit: int
) -> tuple[list[str], dict[str, _FusionScore]]:
    fused: dict[str, float] = defaultdict(float)
    semantic_scores = {item.entry_id: item.score for item in candidates.semantic}
    lexical_scores = {item.entry_id: item.score for item in candidates.lexical}
    for ranked in (candidates.semantic, candidates.lexical):
        for rank, item in enumerate(ranked, start=1):
            fused[item.entry_id] += 1 / (RRF_K + rank)
    ordered = sorted(fused, key=lambda entry_id: (-fused[entry_id], entry_id))[:limit]
    return ordered, {
        entry_id: _FusionScore(
            semantic=semantic_scores.get(entry_id, 0.0),
            lexical=lexical_scores.get(entry_id, 0.0),
            fusion=fused[entry_id],
        )
        for entry_id in ordered
    }


async def _rerank_health(
    query: str,
    entries: list[HealthEntry],
    scores: dict[str, _FusionScore],
    reranker: Reranker,
    final_size: int,
    minimum_rerank_score: float,
) -> tuple[list[RankedHealthEntry], RerankResult, ToolError | None]:
    result = await reranker.rerank(
        query, [_health_document(entry) for entry in entries], len(entries)
    )
    order = _accepted_rerank_items(
        result, len(entries), final_size, minimum_rerank_score
    )
    ranked = []
    for item in order:
        entry = entries[item.index]
        score = scores[entry.id]
        ranked.append(
            RankedHealthEntry(
                entry_id=entry.id,
                scores=RetrievalScores(
                    lexical=score.lexical,
                    semantic=score.semantic,
                    rerank=None if item.score is None else max(0.0, item.score),
                ),
                entry=entry,
            )
        )
    return ranked, result, result.error


async def _rerank_behavior(
    query: str,
    entries: list[BehaviorEntry],
    scores: dict[str, _FusionScore],
    reranker: Reranker,
    final_size: int,
) -> tuple[list[RankedBehaviorEntry], RerankResult, ToolError | None]:
    result = await reranker.rerank(
        query, [_behavior_document(entry) for entry in entries], len(entries)
    )
    # Do not threshold behavior candidates by raw reranker magnitude. The local
    # MS-MARCO model produces saturated sigmoid scores (valid paraphrases can be
    # near zero); orchestration selects sourced mode from rank agreement and
    # deterministic coverage instead.
    order = _accepted_rerank_items(result, len(entries), final_size, 0.0)
    ranked = []
    for item in order:
        entry = entries[item.index]
        score = scores[entry.id]
        ranked.append(
            RankedBehaviorEntry(
                entry_id=entry.id,
                scores=RetrievalScores(
                    lexical=score.lexical,
                    semantic=score.semantic,
                    rerank=None if item.score is None else max(0.0, item.score),
                ),
                entry=entry,
            )
        )
    return ranked, result, result.error


def _record_channel_candidates(candidates: HybridCandidates) -> None:
    collector = current_trace()
    if collector is None:
        return
    try:
        collector.record_stage(
            RetrievalStage.SEMANTIC_CANDIDATES,
            [
                (item.entry_id, None, item.score, None, None)
                for item in candidates.semantic
            ],
        )
        collector.record_stage(
            RetrievalStage.LEXICAL_CANDIDATES,
            [
                (item.entry_id, item.score, None, None, None)
                for item in candidates.lexical
            ],
        )
    except Exception:  # pragma: no cover - tracing never breaks retrieval
        logger.debug("trace: raw retrieval candidates unavailable", exc_info=True)


def _record_fused_candidates(
    entry_ids: list[str], scores: dict[str, _FusionScore]
) -> None:
    collector = current_trace()
    if collector is None:
        return
    try:
        collector.record_stage(
            RetrievalStage.FUSED_CANDIDATES,
            [
                (
                    entry_id,
                    scores[entry_id].lexical,
                    scores[entry_id].semantic,
                    scores[entry_id].fusion,
                    None,
                )
                for entry_id in entry_ids
            ],
        )
    except Exception:  # pragma: no cover
        logger.debug("trace: fused retrieval candidates unavailable", exc_info=True)


def _record_reranked_candidates(
    parents: list[HealthEntry] | list[BehaviorEntry],
    scores: dict[str, _FusionScore],
    result: RerankResult,
) -> None:
    collector = current_trace()
    if collector is None:
        return
    try:
        rows = []
        for item in result.items:
            if item.index >= len(parents):
                continue
            entry_id = parents[item.index].id
            score = scores[entry_id]
            rows.append(
                (
                    entry_id,
                    score.lexical,
                    score.semantic,
                    score.fusion,
                    max(0.0, item.score),
                )
            )
        collector.record_stage(RetrievalStage.RERANKED_CANDIDATES, rows)
    except Exception:  # pragma: no cover
        logger.debug("trace: reranked candidates unavailable", exc_info=True)


def _record_genuine_consensus(
    candidates: HybridCandidates,
    fused_ids: list[str],
    parents: list[HealthEntry] | list[BehaviorEntry],
    rerank_result: RerankResult,
    final: list[RankedHealthEntry] | list[RankedBehaviorEntry],
) -> None:
    collector = current_trace()
    if collector is None:
        return
    try:
        semantic_top = candidates.semantic[0].entry_id if candidates.semantic else None
        lexical_top = candidates.lexical[0].entry_id if candidates.lexical else None
        fused_top = fused_ids[0] if fused_ids else None
        reranked_top = None
        if rerank_result.items and rerank_result.items[0].index < len(parents):
            reranked_top = parents[rerank_result.items[0].index].id
        top = final[0].entry_id if final else reranked_top or fused_top
        collector.set_consensus(
            RetrievalConsensus(
                top_entry_id=top,
                semantic_top_entry_id=semantic_top,
                lexical_top_entry_id=lexical_top,
                fused_top_entry_id=fused_top,
                reranked_top_entry_id=reranked_top,
                semantic_agrees=top is not None and semantic_top == top,
                lexical_agrees=top is not None and lexical_top == top,
                rerank_agrees=top is not None and reranked_top == top,
            )
        )
    except Exception:  # pragma: no cover
        logger.debug("trace: genuine retrieval consensus unavailable", exc_info=True)


def _health_document(entry: HealthEntry) -> str:
    return " ".join([entry.topic, entry.summary, *entry.aliases, *entry.keywords])


def _behavior_document(entry: BehaviorEntry) -> str:
    return " ".join([entry.topic, entry.summary, *entry.aliases, *entry.keywords])


def _accepted_rerank_items(
    result: RerankResult,
    entry_count: int,
    final_size: int,
    minimum_score: float,
) -> list[_AcceptedRerankItem]:
    if result.items:
        return [
            _AcceptedRerankItem(index=item.index, score=item.score)
            for item in result.items
            if item.score >= minimum_score
        ][:final_size]
    if result.error is not None:
        return [
            _AcceptedRerankItem(index=index, score=None)
            for index in range(min(final_size, entry_count))
        ]
    return []


def _tool_error(message: str) -> ToolError:
    return ToolError(
        code=ToolErrorCode.UNAVAILABLE,
        message=message or "retrieval unavailable",
        retryable=True,
    )
