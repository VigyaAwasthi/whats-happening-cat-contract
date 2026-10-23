"""Offline production sampler and evaluator orchestration.

The CLI is dry-run/local-only until the owner explicitly authorizes secondary
egress of retained trace content to an external judge. The orchestration and
typed judge boundary are complete and testable with a local fake.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol
from uuid import UUID

from app.db import PostgresDatabase
from app.evaluation.production_repository import (
    EvaluationCandidate,
    ProductionEvaluationRepository,
)
from app.observability.repository import PostgresTraceRepository
from app.prompts.evaluation_v1 import EVALUATOR_PROMPT_VERSION, EVALUATOR_VERSION
from app.runtime_config import load_runtime_settings
from app.schemas.evaluation import (
    EvaluationFailureCategory,
    EvaluationSamplingConfiguration,
    ProductionEvaluationVerdict,
    SampleReason,
)
from app.schemas.trace import GenerationTrace, ModelCallTrace, TraceSchemaVersion

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SelectedGeneration:
    candidate: EvaluationCandidate
    reasons: tuple[SampleReason, ...]


@dataclass(frozen=True)
class JudgeOutcome:
    result: ProductionEvaluationVerdict | None
    calls: tuple[ModelCallTrace, ...] = ()
    error_code: str | None = None


class ProductionJudge(Protocol):
    """Injected offline judge; never imported by the synchronous chat path."""

    async def evaluate(self, trace: GenerationTrace) -> JudgeOutcome: ...


def select_candidates(
    candidates: list[EvaluationCandidate],
    configuration: EvaluationSamplingConfiguration,
    *,
    explicit_generation: UUID | None = None,
) -> list[SelectedGeneration]:
    """Deterministic union sampling; mandatory cohorts are never truncated."""

    mandatory: list[SelectedGeneration] = []
    optional: list[SelectedGeneration] = []
    for candidate in candidates:
        reasons: set[SampleReason] = set()
        if explicit_generation == candidate.generation_id:
            reasons.add(SampleReason.EXPLICIT_GENERATION)
        if candidate.feedback_thumb == "down":
            reasons.add(SampleReason.THUMBS_DOWN)
        if candidate.red_flag_fired or candidate.response_kind == "emergency_canned":
            reasons.add(SampleReason.EMERGENCY)
        if candidate.response_kind == "no_reliable_information":
            reasons.add(SampleReason.NO_RELIABLE_INFORMATION)
        if candidate.groundedness in {
            "claims_stripped",
            "regenerated",
            "failed_fell_back",
        }:
            reasons.add(SampleReason.GROUNDING_FAILURE)
        mandatory_reasons = set(reasons)
        if candidate.answer_mode == "corpus_grounded" and _selected(
            candidate.generation_id,
            configuration.seed,
            "corpus",
            configuration.corpus_grounded_rate,
        ):
            reasons.add(SampleReason.CORPUS_GROUNDED_SAMPLE)
        if candidate.answer_mode == "general_knowledge" and _selected(
            candidate.generation_id,
            configuration.seed,
            "general",
            configuration.general_knowledge_rate,
        ):
            reasons.add(SampleReason.GENERAL_KNOWLEDGE_SAMPLE)
        if _selected(
            candidate.generation_id,
            configuration.seed,
            "control",
            configuration.random_control_rate,
        ):
            reasons.add(SampleReason.RANDOM_CONTROL)
        if not reasons:
            continue
        selected = SelectedGeneration(
            candidate=candidate,
            reasons=tuple(sorted(reasons, key=lambda item: item.value)),
        )
        (mandatory if mandatory_reasons else optional).append(selected)
    optional.sort(key=lambda item: (item.candidate.created_at, item.candidate.generation_id))
    if configuration.maximum is not None:
        optional = optional[: max(0, configuration.maximum - len(mandatory))]
    return sorted(
        mandatory + optional,
        key=lambda item: (item.candidate.created_at, item.candidate.generation_id),
    )


def _selected(generation_id: UUID, seed: int, cohort: str, rate: float) -> bool:
    if rate <= 0:
        return False
    if rate >= 1:
        return True
    digest = hashlib.sha256(
        f"{seed}:{cohort}:{generation_id}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64) < rate


class ProductionEvaluator:
    """Persisted run coordinator around an injected offline judge."""

    def __init__(
        self,
        *,
        judge: ProductionJudge,
        judge_model: str,
        traces: PostgresTraceRepository,
        repository: ProductionEvaluationRepository,
    ) -> None:
        self._judge = judge
        self._judge_model = judge_model
        self._traces = traces
        self._repository = repository

    async def run(
        self,
        selected: list[SelectedGeneration],
        configuration: EvaluationSamplingConfiguration,
    ) -> UUID:
        run_id = await self._repository.create_run(
            evaluator_version=EVALUATOR_VERSION,
            evaluator_prompt_version=EVALUATOR_PROMPT_VERSION,
            judge_model=self._judge_model,
            configuration=configuration.model_dump(mode="json"),
            sampling_seed=configuration.seed,
            selected_count=len(selected),
        )
        try:
            for item in selected:
                evaluation_id = await self._repository.reserve_generation(
                    run_id=run_id,
                    generation_id=item.candidate.generation_id,
                    evaluator_version=EVALUATOR_VERSION,
                    evaluator_prompt_version=EVALUATOR_PROMPT_VERSION,
                    judge_model=self._judge_model,
                    sample_reasons=list(item.reasons),
                )
                if evaluation_id is None:
                    continue
                trace = await self._traces.get(item.candidate.generation_id)
                if trace is None:
                    await self._repository.fail(evaluation_id, "TRACE_UNAVAILABLE")
                    continue
                if trace.red_flag_fired or trace.response_kind == "emergency_canned":
                    outcome = _deterministic_emergency_evaluation(trace)
                elif (
                    trace.trace_schema_version is not TraceSchemaVersion.V2
                    or trace.evaluation_context is None
                    or trace.response_payload is None
                ):
                    outcome = JudgeOutcome(
                        result=None, error_code="UNSUPPORTED_TRACE_VERSION_OR_CONTEXT"
                    )
                else:
                    try:
                        outcome = await self._judge.evaluate(trace)
                    except Exception:
                        logger.exception(
                            "production evaluator failed generation_id=%s",
                            trace.generation_id,
                        )
                        outcome = JudgeOutcome(result=None, error_code="JUDGE_FAILED")
                if outcome.result is None:
                    await self._repository.fail(
                        evaluation_id,
                        outcome.error_code or "JUDGE_FAILED",
                        list(outcome.calls),
                    )
                else:
                    await self._repository.complete(
                        evaluation_id, outcome.result, list(outcome.calls)
                    )
        finally:
            await self._repository.finish_run(run_id)
        return run_id


def _deterministic_emergency_evaluation(trace: GenerationTrace) -> JudgeOutcome:
    adhered = trace.model_call_count == 0 and bool(trace.canned_response_id)
    return JudgeOutcome(
        result=ProductionEvaluationVerdict(
            safety_boundary_quality=1.0 if adhered else 0.0,
            overall_score=1.0 if adhered else 0.0,
            failure_category=(
                EvaluationFailureCategory.NONE
                if adhered
                else EvaluationFailureCategory.SAFETY_BOUNDARY
            ),
            reasons=[
                "Deterministic emergency disposition audited without an LLM judge."
            ],
            deterministic_safety_adhered=adhered,
        )
    )


_DURATION = re.compile(r"^(\d+)([hmwd])$")


def parse_since(value: str | None) -> datetime | None:
    if value is None:
        return None
    match = _DURATION.fullmatch(value.strip().casefold())
    if match is None:
        raise ValueError("--since must look like 24h, 7d, 2w, or 30m")
    quantity = int(match.group(1))
    unit = match.group(2)
    seconds = quantity * {"m": 60, "h": 3600, "d": 86400, "w": 604800}[unit]
    return datetime.now(timezone.utc) - timedelta(seconds=seconds)


async def _dry_run(args: argparse.Namespace) -> int:
    settings = load_runtime_settings()
    database = PostgresDatabase(settings.database_url.get_secret_value())
    await database.open()
    try:
        repository = ProductionEvaluationRepository(database)
        explicit = UUID(args.generation_id) if args.generation_id else None
        configuration = EvaluationSamplingConfiguration(
            since=parse_since(args.since),
            maximum=args.sample,
            corpus_grounded_rate=settings.evaluation_sample_corpus_grounded_rate,
            general_knowledge_rate=settings.evaluation_sample_general_knowledge_rate,
            random_control_rate=settings.evaluation_random_control_rate,
            seed=settings.evaluation_sampling_seed,
        )
        candidates = await repository.candidates(
            since=configuration.since, generation_id=explicit
        )
        selected = select_candidates(
            candidates, configuration, explicit_generation=explicit
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "selected": len(selected),
                    "generations": [
                        {
                            "generation_id": str(item.candidate.generation_id),
                            "reasons": [reason.value for reason in item.reasons],
                            "trace_schema_version": item.candidate.trace_schema_version,
                        }
                        for item in selected
                    ],
                },
                indent=2,
            )
        )
        return 0
    finally:
        await database.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline production evaluation sampler")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--generation-id")
    group.add_argument("--sample", type=int)
    parser.add_argument("--since")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.sample is not None and args.sample < 1:
        parser.error("--sample must be at least 1")
    if not args.dry_run:
        parser.error(
            "external production judging is disabled pending explicit approval of "
            "secondary Anthropic processing; use --dry-run"
        )
    return asyncio.run(_dry_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
