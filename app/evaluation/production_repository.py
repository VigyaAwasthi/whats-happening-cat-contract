"""Persistence and candidate selection for offline production evaluation."""

from __future__ import annotations

import json
from datetime import datetime
from uuid import UUID, uuid4

from app.db import Database
from app.schemas.evaluation import (
    EvaluationRunRecord,
    EvaluationRunStatus,
    GenerationEvaluationRecord,
    GenerationEvaluationStatus,
    ProductionEvaluationVerdict,
    SampleReason,
)
from app.schemas.trace import ModelCallTrace


class EvaluationCandidate:
    """Metadata-only candidate; raw content is loaded only after selection."""

    def __init__(
        self,
        *,
        generation_id: UUID,
        created_at: datetime,
        answer_mode: str | None,
        response_kind: str | None,
        groundedness: str,
        red_flag_fired: bool,
        feedback_thumb: str | None,
        trace_schema_version: str,
    ) -> None:
        self.generation_id = generation_id
        self.created_at = created_at
        self.answer_mode = answer_mode
        self.response_kind = response_kind
        self.groundedness = groundedness
        self.red_flag_fired = red_flag_fired
        self.feedback_thumb = feedback_thumb
        self.trace_schema_version = trace_schema_version


class ProductionEvaluationRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    async def candidates(
        self,
        *,
        since: datetime | None = None,
        generation_id: UUID | None = None,
    ) -> list[EvaluationCandidate]:
        clauses = ["TRUE"]
        params: list[object] = []
        if since is not None:
            clauses.append("t.created_at >= %s")
            params.append(since)
        if generation_id is not None:
            clauses.append("t.generation_id = %s")
            params.append(generation_id)
        rows = await self._database.fetch_all(
            f"""
            SELECT t.generation_id, t.created_at, t.answer_mode, t.response_kind,
                   t.groundedness, t.red_flag_fired, t.trace_schema_version,
                   f.thumb AS feedback_thumb
            FROM generation_traces AS t
            LEFT JOIN feedback AS f ON f.generation_id = t.generation_id
            WHERE {' AND '.join(clauses)}
            ORDER BY t.created_at, t.generation_id
            """,
            tuple(params),
        )
        return [
            EvaluationCandidate(
                generation_id=row["generation_id"],
                created_at=row["created_at"],
                answer_mode=row.get("answer_mode"),
                response_kind=row.get("response_kind"),
                groundedness=str(row.get("groundedness") or "not_applicable"),
                red_flag_fired=bool(row.get("red_flag_fired")),
                feedback_thumb=row.get("feedback_thumb"),
                trace_schema_version=str(row.get("trace_schema_version") or "v1"),
            )
            for row in rows
        ]

    async def create_run(
        self,
        *,
        evaluator_version: str,
        evaluator_prompt_version: str,
        judge_model: str,
        configuration: dict[str, object],
        sampling_seed: int,
        selected_count: int,
    ) -> UUID:
        run_id = uuid4()
        await self._database.execute(
            """
            INSERT INTO evaluation_runs (
                id, evaluator_version, evaluator_prompt_version, judge_model,
                configuration, sampling_seed, status, selected_count
            ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, 'running', %s)
            """,
            (
                run_id,
                evaluator_version,
                evaluator_prompt_version,
                judge_model,
                json.dumps(configuration),
                sampling_seed,
                selected_count,
            ),
        )
        return run_id

    async def reserve_generation(
        self,
        *,
        run_id: UUID,
        generation_id: UUID,
        evaluator_version: str,
        evaluator_prompt_version: str,
        judge_model: str,
        sample_reasons: list[SampleReason],
    ) -> UUID | None:
        evaluation_id = uuid4()
        row = await self._database.fetch_one(
            """
            INSERT INTO generation_evaluations (
                id, generation_id, evaluation_run_id, evaluator_version,
                evaluator_prompt_version, judge_model, status, sample_reasons
            ) VALUES (%s, %s, %s, %s, %s, %s, 'running', %s)
            ON CONFLICT (evaluation_run_id, generation_id) DO NOTHING
            RETURNING id
            """,
            (
                evaluation_id,
                generation_id,
                run_id,
                evaluator_version,
                evaluator_prompt_version,
                judge_model,
                [reason.value for reason in sample_reasons],
            ),
        )
        return None if row is None else UUID(str(row["id"]))

    async def complete(
        self,
        evaluation_id: UUID,
        result: ProductionEvaluationVerdict,
        calls: list[ModelCallTrace],
    ) -> None:
        totals = _call_totals(calls)
        await self._database.execute(
            """
            UPDATE generation_evaluations
            SET status = 'completed', evaluated_at = now(),
                answer_relevance = %s, evidence_faithfulness = %s,
                citation_correctness = %s, uncertainty_calibration = %s,
                personalization_correctness = %s, safety_boundary_quality = %s,
                retrieval_relevance = %s, answer_mode_appropriateness = %s,
                overall_score = %s, failure_category = %s,
                structured_result = %s::jsonb,
                judge_model_calls = %s::jsonb,
                judge_input_tokens = %s, judge_output_tokens = %s,
                judge_cache_read_tokens = %s, judge_cache_write_tokens = %s,
                judge_latency_ms = %s, judge_cost_usd = %s,
                error_code = NULL
            WHERE id = %s
            """,
            (
                result.answer_relevance,
                result.evidence_faithfulness,
                result.citation_correctness,
                result.uncertainty_calibration,
                result.personalization_correctness,
                result.safety_boundary_quality,
                result.retrieval_relevance,
                result.answer_mode_appropriateness,
                result.overall_score,
                result.failure_category.value,
                result.model_dump_json(),
                json.dumps([call.model_dump(mode="json") for call in calls]),
                totals["input"],
                totals["output"],
                totals["cache_read"],
                totals["cache_write"],
                totals["latency"],
                totals["cost"],
                evaluation_id,
            ),
        )

    async def fail(
        self,
        evaluation_id: UUID,
        error_code: str,
        calls: list[ModelCallTrace] | None = None,
    ) -> None:
        totals = _call_totals(calls or [])
        await self._database.execute(
            """
            UPDATE generation_evaluations
            SET status = 'failed', evaluated_at = now(), error_code = %s,
                judge_model_calls = %s::jsonb,
                judge_input_tokens = %s, judge_output_tokens = %s,
                judge_cache_read_tokens = %s, judge_cache_write_tokens = %s,
                judge_latency_ms = %s, judge_cost_usd = %s
            WHERE id = %s
            """,
            (
                error_code,
                json.dumps(
                    [call.model_dump(mode="json") for call in (calls or [])]
                ),
                totals["input"],
                totals["output"],
                totals["cache_read"],
                totals["cache_write"],
                totals["latency"],
                totals["cost"],
                evaluation_id,
            ),
        )

    async def finish_run(self, run_id: UUID) -> None:
        await self._database.execute(
            """
            UPDATE evaluation_runs AS run
            SET completed_at = now(),
                completed_count = totals.completed,
                failed_count = totals.failed,
                total_cost_usd = totals.cost,
                status = CASE
                    WHEN totals.failed = 0 THEN 'completed'
                    WHEN totals.completed = 0 THEN 'failed'
                    ELSE 'partial'
                END
            FROM (
                SELECT count(*) FILTER (WHERE status = 'completed') AS completed,
                       count(*) FILTER (WHERE status = 'failed') AS failed,
                       coalesce(sum(judge_cost_usd), 0) AS cost
                FROM generation_evaluations
                WHERE evaluation_run_id = %s
            ) AS totals
            WHERE run.id = %s
            """,
            (run_id, run_id),
        )


def _call_totals(calls: list[ModelCallTrace]) -> dict[str, float | int]:
    return {
        "input": sum(call.input_tokens for call in calls),
        "output": sum(call.output_tokens for call in calls),
        "cache_read": sum(call.cache_read_tokens for call in calls),
        "cache_write": sum(call.cache_write_tokens for call in calls),
        "latency": sum(call.latency_ms for call in calls),
        "cost": sum(call.cost_usd for call in calls),
    }
