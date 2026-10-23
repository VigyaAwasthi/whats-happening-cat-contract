"""Helpers that turn ranked retrieval output into trace rows.

Kept out of the orchestrators so the safety-critical control flow reads as it
did before tracing existed: one call per stage, no bookkeeping inline.
"""

import logging
import hashlib
from collections.abc import Sequence
from typing import Protocol

from app.observability.collector import current_trace
from app.schemas.trace import EvaluationContextV1, EvaluationEvidence, RetrievalStage

logger = logging.getLogger(__name__)


class _Scored(Protocol):
    """Structural view of RankedBehaviorEntry / RankedHealthEntry."""

    entry_id: str

    @property
    def scores(self) -> object: ...


def record_retrieval_stages(entries: Sequence[object]) -> None:
    """Deprecated v1 helper retained as an explicit no-op.

    Reconstructing earlier stages from the final list made v1 analytics look
    more precise than the data allowed. V2 retrieval stages are emitted only by
    the retrieval layer. Keeping this symbol avoids breaking third-party/test
    imports while making it impossible to manufacture v2 stages accidentally.
    """

    del entries


def record_final_context(entries: Sequence[object]) -> None:
    """Record the entries that actually reached the model's context window."""
    collector = current_trace()
    if collector is None:
        return
    try:
        collector.record_stage(
            RetrievalStage.FINAL_CONTEXT,
            [
                (
                    str(getattr(entry, "entry_id")),
                    _score(entry, "lexical"),
                    _score(entry, "semantic"),
                    None,
                    _score(entry, "rerank"),
                )
                for entry in entries
            ],
        )
    except Exception:  # pragma: no cover
        logger.debug("generation trace: final context not recorded", exc_info=True)


def record_evaluation_context(
    *,
    prompt_visible_context_version: str,
    evidence: Sequence[tuple[str, str]],
    profile_facts: Sequence[str],
    long_term_memory_context: Sequence[str],
    session_context: Sequence[str],
) -> None:
    """Persist only the exact context components supplied to generation."""

    collector = current_trace()
    if collector is None:
        return
    try:
        evidence_rows = [
            EvaluationEvidence(
                entry_id=entry_id,
                prompt_text=prompt_text,
                content_sha256=hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
            )
            for entry_id, prompt_text in evidence
        ]
        joined = "\n\n".join(
            f"{item.entry_id}\n{item.prompt_text}" for item in evidence_rows
        )
        collector.set_evaluation_context(
            EvaluationContextV1(
                prompt_visible_context_version=prompt_visible_context_version,
                profile_facts=list(profile_facts),
                retrieved_evidence=evidence_rows,
                long_term_memory_context=list(long_term_memory_context),
                session_context=list(session_context),
                evidence_set_sha256=(
                    hashlib.sha256(joined.encode("utf-8")).hexdigest()
                    if joined
                    else None
                ),
                corpus_content_hash=(
                    collector.corpus_content_hash
                ),
            )
        )
    except Exception:  # pragma: no cover
        logger.debug("generation trace: evaluation context not recorded", exc_info=True)


def record_consensus(
    entries: Sequence[object], *, coverage_ratio: float | None = None
) -> None:
    """Attach deterministic coverage without reconstructing channel leaders.

    Genuine channel leaders are captured inside the retrieval layer. ``entries``
    remains in the signature for backward compatibility and is intentionally
    ignored.
    """
    collector = current_trace()
    if collector is None:
        return
    try:
        del entries
        collector.set_consensus_coverage(coverage_ratio)
    except Exception:  # pragma: no cover
        logger.debug("generation trace: consensus not recorded", exc_info=True)


def _score(entry: object, channel: str) -> float | None:
    scores = getattr(entry, "scores", None)
    if scores is None:
        return None
    value = getattr(scores, channel, None)
    return None if value is None else float(value)
