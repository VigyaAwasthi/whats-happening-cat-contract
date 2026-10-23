"""Version-aware, admin-only production analytics queries."""

from __future__ import annotations

import re
import math
from collections.abc import Sequence
from decimal import Decimal
from typing import Protocol
from uuid import UUID

from app.db import Database, Row
from app.schemas.observability import (
    AnalyticsFilters,
    CountMetric,
    CorrelationMetric,
    CostAnalytics,
    DistributionItem,
    GroupedPercentileMetric,
    GroupedScalarMetric,
    LatencyAnalytics,
    MetricAvailability,
    ModelCostMetric,
    ObservabilitySummary,
    PercentileMetric,
    ProblemGeneration,
    QualityAnalytics,
    RetrievalAnalytics,
    SanitizedGenerationDetail,
    ScalarMetric,
    TimeSeriesPoint,
)


class ObservabilityAnalyticsRepository(Protocol):
    async def summary(self, filters: AnalyticsFilters) -> ObservabilitySummary: ...

    async def timeseries(self, filters: AnalyticsFilters) -> list[TimeSeriesPoint]: ...

    async def retrieval(self, filters: AnalyticsFilters) -> RetrievalAnalytics: ...

    async def quality(self, filters: AnalyticsFilters) -> QualityAnalytics: ...

    async def latency(self, filters: AnalyticsFilters) -> LatencyAnalytics: ...

    async def cost(self, filters: AnalyticsFilters) -> CostAnalytics: ...

    async def failures(
        self, filters: AnalyticsFilters, limit: int
    ) -> list[ProblemGeneration]: ...

    async def detail(self, generation_id: UUID) -> SanitizedGenerationDetail | None: ...


def percentile_metric(
    values: Sequence[float], *, definition: str, versions: list[str]
) -> PercentileMetric:
    """PostgreSQL percentile_cont-equivalent interpolation with fixed sample floors."""

    ordered = sorted(max(0.0, float(value)) for value in values)
    n = len(ordered)

    def percentile(fraction: float) -> float | None:
        if not ordered:
            return None
        position = (n - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, n - 1)
        weight = position - lower
        return ordered[lower] * (1 - weight) + ordered[upper] * weight

    return PercentileMetric(
        average=(sum(ordered) / n if n else None),
        p50=percentile(0.50),
        p95=percentile(0.95) if n >= 20 else None,
        p99=percentile(0.99) if n >= 100 else None,
        n=n,
        p50_availability=(
            MetricAvailability.AVAILABLE
            if n >= 1
            else MetricAvailability.INSUFFICIENT_SAMPLE
        ),
        p95_availability=(
            MetricAvailability.AVAILABLE
            if n >= 20
            else MetricAvailability.INSUFFICIENT_SAMPLE
        ),
        p99_availability=(
            MetricAvailability.AVAILABLE
            if n >= 100
            else MetricAvailability.INSUFFICIENT_SAMPLE
        ),
        trace_schema_versions=versions,
        definition=definition,
    )


def correlation_metric(
    pairs: Sequence[tuple[float, float]], *, definition: str
) -> CorrelationMetric:
    """Return Pearson r only at the documented minimum meaningful sample size."""

    n = len(pairs)
    if n < 20:
        return CorrelationMetric(
            value=None,
            n=n,
            availability=MetricAvailability.INSUFFICIENT_SAMPLE,
            definition=definition,
        )
    xs = [item[0] for item in pairs]
    ys = [item[1] for item in pairs]
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    denominator = math.sqrt(
        sum((x - x_mean) ** 2 for x in xs)
        * sum((y - y_mean) ** 2 for y in ys)
    )
    return CorrelationMetric(
        value=None if denominator == 0 else numerator / denominator,
        n=n,
        availability=(
            MetricAvailability.NOT_AVAILABLE
            if denominator == 0
            else MetricAvailability.AVAILABLE
        ),
        definition=definition,
    )


def _grouped_percentiles(
    groups: dict[str, list[float]], definition: str
) -> list[GroupedPercentileMetric]:
    return [
        GroupedPercentileMetric(
            key=key,
            metric=percentile_metric(
                values, definition=definition, versions=["v2"]
            ),
        )
        for key, values in sorted(groups.items())
    ]


class PostgresObservabilityAnalyticsRepository:
    """Server-side aggregates; no query accepts raw SQL or account/cat scope."""

    def __init__(self, database: Database) -> None:
        self._database = database

    async def summary(self, filters: AnalyticsFilters) -> ObservabilitySummary:
        where, params = _trace_where(filters)
        row = await self._database.fetch_one(
            f"""
            SELECT count(*) AS generations,
                   count(DISTINCT t.session_id) AS sessions,
                   coalesce(sum(t.cost_usd), 0) AS serving_cost,
                   count(DISTINCT t.trace_schema_version) AS schema_count,
                   coalesce(array_agg(DISTINCT t.trace_schema_version)
                       FILTER (WHERE t.trace_schema_version IS NOT NULL), ARRAY[]::text[])
                       AS schema_versions,
                   count(f.id) FILTER (WHERE f.generation_id IS NOT NULL) AS feedback_n,
                   count(f.id) FILTER (
                       WHERE f.generation_id IS NOT NULL AND f.thumb = 'up'
                   ) AS feedback_up
            FROM generation_traces AS t
            LEFT JOIN feedback AS f ON f.generation_id = t.generation_id
            {where}
            """,
            params,
        )
        row = row or {}
        versions = list(row.get("schema_versions") or [])
        feedback_n = int(row.get("feedback_n") or 0)
        feedback_up = int(row.get("feedback_up") or 0)

        eval_where, eval_params = _trace_where(filters)
        evaluator_clause = ""
        if filters.evaluator_version is not None:
            evaluator_clause = " AND ge.evaluator_version = %s"
            eval_params = (*eval_params, filters.evaluator_version)
        evaluation = await self._database.fetch_one(
            f"""
            SELECT count(ge.overall_score) AS n,
                   avg(ge.overall_score) AS score,
                   coalesce(sum(ge.judge_cost_usd), 0) AS evaluation_cost,
                   coalesce(array_agg(DISTINCT t.trace_schema_version), ARRAY[]::text[])
                       AS schema_versions
            FROM generation_traces AS t
            JOIN generation_evaluations AS ge
              ON ge.generation_id = t.generation_id
             AND ge.status = 'completed'
            {eval_where}
            {evaluator_clause}
            """,
            eval_params,
        ) or {}
        evaluation_versions = list(evaluation.get("schema_versions") or [])

        latency_rows = await self._database.fetch_all(
            f"""
            SELECT (t.latency->>'orchestration_ms')::numeric AS value
            FROM generation_traces AS t
            {where}
              AND t.trace_schema_version = 'v2'
              AND t.latency->>'orchestration_ms' IS NOT NULL
            """,
            params,
        )
        latency = percentile_metric(
            [float(item["value"]) for item in latency_rows],
            definition=(
                "Trace-v2 orchestration entry through completed answer construction; "
                "not end-to-end HTTP latency."
            ),
            versions=["v2"],
        )

        return ObservabilitySummary(
            generations=CountMetric(
                value=int(row.get("generations") or 0),
                n=int(row.get("generations") or 0),
                trace_schema_versions=versions,
                definition="Served generation traces in the selected cohort.",
            ),
            unique_sessions=CountMetric(
                value=int(row.get("sessions") or 0),
                n=int(row.get("generations") or 0),
                trace_schema_versions=versions,
                definition="Distinct session_id values; not distinct users.",
            ),
            helpful_rate=_rate_metric(
                feedback_up,
                feedback_n,
                versions,
                "Current thumbs-up ratings divided by trace-linked submitted thumbs.",
            ),
            evaluation_quality=_average_metric(
                evaluation.get("score"),
                int(evaluation.get("n") or 0),
                evaluation_versions,
                "Mean applicable production-evaluator overall score; not medical truth.",
            ),
            serving_cost_usd=_sum_metric(
                row.get("serving_cost"),
                int(row.get("generations") or 0),
                versions,
                "Serving model cost recorded on generation traces.",
            ),
            evaluation_cost_usd=_sum_metric(
                evaluation.get("evaluation_cost"),
                int(evaluation.get("n") or 0),
                evaluation_versions,
                "Offline judge cost from the isolated evaluation ledger category.",
            ),
            orchestration_latency=latency,
            corners=await self._distribution("corner", where, params),
            answer_modes=await self._distribution("answer_mode", where, params),
            response_kinds=await self._distribution("response_kind", where, params),
            groundedness=await self._distribution("groundedness", where, params),
        )

    async def _distribution(
        self, field: str, where: str, params: tuple[object, ...]
    ) -> list[DistributionItem]:
        if field not in {"corner", "answer_mode", "response_kind", "groundedness"}:
            raise ValueError("unsupported distribution")
        rows = await self._database.fetch_all(
            f"""
            SELECT t.{field} AS key, count(*) AS count,
                   sum(count(*)) OVER () AS n
            FROM generation_traces AS t
            {where} AND t.{field} IS NOT NULL
            GROUP BY t.{field} ORDER BY count(*) DESC, t.{field}
            """,
            params,
        )
        return [
            DistributionItem(
                key=str(row["key"]),
                count=int(row["count"]),
                n=int(row["n"]),
                rate=float(row["count"]) / float(row["n"]) if row["n"] else None,
            )
            for row in rows
        ]

    async def timeseries(self, filters: AnalyticsFilters) -> list[TimeSeriesPoint]:
        where, params = _trace_where(filters)
        rows = await self._database.fetch_all(
            f"""
            SELECT date_trunc('day', t.created_at) AS bucket,
                   count(*) AS generations,
                   count(f.id) FILTER (WHERE f.generation_id IS NOT NULL) AS feedback_n,
                   count(f.id) FILTER (WHERE f.thumb = 'up') AS feedback_up,
                   coalesce(sum(t.cost_usd), 0) AS serving_cost,
                   avg((t.latency->>'orchestration_ms')::numeric)
                       FILTER (WHERE t.trace_schema_version = 'v2') AS orchestration,
                   count(*) FILTER (
                       WHERE t.trace_schema_version = 'v2'
                         AND t.latency->>'orchestration_ms' IS NOT NULL
                   ) AS orchestration_n,
                   coalesce(sum(t.total_input_tokens), 0) AS input_tokens,
                   coalesce(sum(t.total_output_tokens), 0) AS output_tokens,
                   coalesce(sum(t.model_call_count) FILTER (
                       WHERE t.trace_schema_version = 'v2'
                   ), 0) AS model_calls,
                   count(*) AS n
            FROM generation_traces AS t
            LEFT JOIN feedback AS f ON f.generation_id = t.generation_id
            {where}
            GROUP BY 1 ORDER BY 1
            """,
            params,
        )
        evaluator_clause = ""
        evaluation_params = params
        if filters.evaluator_version is not None:
            evaluator_clause = " AND ge.evaluator_version = %s"
            evaluation_params = (*params, filters.evaluator_version)
        evaluation_rows = await self._database.fetch_all(
            f"""
            SELECT date_trunc('day', t.created_at) AS bucket,
                   coalesce(sum(ge.judge_cost_usd), 0) AS cost,
                   avg(ge.overall_score) AS score,
                   count(ge.overall_score) AS n
            FROM generation_traces AS t
            JOIN generation_evaluations AS ge ON ge.generation_id = t.generation_id
            {where} AND ge.status = 'completed'{evaluator_clause}
            GROUP BY 1 ORDER BY 1
            """,
            evaluation_params,
        )
        evaluations = {row["bucket"]: row for row in evaluation_rows}
        points = []
        for row in rows:
            evaluation = evaluations.get(row["bucket"], {})
            feedback_n = int(row["feedback_n"] or 0)
            points.append(
                TimeSeriesPoint(
                    bucket=row["bucket"],
                    generations=int(row["generations"]),
                    feedback_submissions=feedback_n,
                    helpful_rate=(
                        int(row["feedback_up"] or 0) / feedback_n
                        if feedback_n
                        else None
                    ),
                    serving_cost_usd=float(row["serving_cost"] or 0),
                    evaluation_cost_usd=float(evaluation.get("cost") or 0),
                    average_orchestration_ms=(
                        None
                        if row.get("orchestration") is None
                        else float(row["orchestration"])
                    ),
                    orchestration_n=int(row.get("orchestration_n") or 0),
                    total_input_tokens=int(row["input_tokens"] or 0),
                    total_output_tokens=int(row["output_tokens"] or 0),
                    model_calls=int(row["model_calls"] or 0),
                    average_evaluation_score=(
                        None
                        if evaluation.get("score") is None
                        else float(evaluation["score"])
                    ),
                    evaluation_n=int(evaluation.get("n") or 0),
                    n=int(row["n"]),
                )
            )
        return points

    async def quality(self, filters: AnalyticsFilters) -> QualityAnalytics:
        """Feedback uses trace-linked rows only; historical NULL links remain excluded."""

        where, params = _trace_where(filters)
        counts = await self._database.fetch_one(
            f"""
            SELECT count(*) AS generations,
                   count(f.id) FILTER (WHERE f.generation_id IS NOT NULL) AS feedback_n,
                   count(f.id) FILTER (WHERE f.thumb = 'up') AS helpful_n,
                   count(f.id) FILTER (WHERE f.thumb = 'down') AS down_n,
                   count(*) FILTER (WHERE t.groundedness <> 'not_applicable') AS grounded_n,
                   count(*) FILTER (
                       WHERE t.groundedness IN ('passed', 'regenerated', 'claims_stripped')
                   ) AS grounded_pass_n,
                   coalesce(array_agg(DISTINCT t.trace_schema_version)
                       FILTER (WHERE t.trace_schema_version IS NOT NULL), ARRAY[]::text[])
                       AS versions
            FROM generation_traces AS t
            LEFT JOIN feedback AS f ON f.generation_id = t.generation_id
            {where}
            """,
            params,
        ) or {}
        generations = int(counts.get("generations") or 0)
        feedback_n = int(counts.get("feedback_n") or 0)
        helpful_n = int(counts.get("helpful_n") or 0)
        versions = list(counts.get("versions") or [])

        evaluator_suffix = ""
        evaluator_params: tuple[object, ...] = ()
        if filters.evaluator_version is not None:
            evaluator_suffix = " AND ge.evaluator_version = %s"
            evaluator_params = (filters.evaluator_version,)
        evaluation_rows = await self._database.fetch_all(
            f"""
            SELECT f.thumb AS key, avg(ge.overall_score) AS value,
                   count(ge.overall_score) AS n
            FROM generation_traces AS t
            JOIN feedback AS f ON f.generation_id = t.generation_id
            JOIN LATERAL (
                SELECT candidate.overall_score, candidate.evaluator_version
                FROM generation_evaluations AS candidate
                WHERE candidate.generation_id = t.generation_id
                  AND candidate.status = 'completed'
                  AND candidate.overall_score IS NOT NULL
                ORDER BY candidate.evaluated_at DESC LIMIT 1
            ) AS ge ON true
            {where}{evaluator_suffix}
            GROUP BY f.thumb ORDER BY f.thumb
            """,
            (*params, *evaluator_params),
        )
        pairs = await self._database.fetch_all(
            f"""
            SELECT t.cost_usd, CASE WHEN f.thumb = 'up' THEN 1.0 ELSE 0.0 END AS helpful,
                   ge.overall_score
            FROM generation_traces AS t
            JOIN feedback AS f ON f.generation_id = t.generation_id
            JOIN LATERAL (
                SELECT candidate.overall_score, candidate.evaluator_version
                FROM generation_evaluations AS candidate
                WHERE candidate.generation_id = t.generation_id
                  AND candidate.status = 'completed'
                  AND candidate.overall_score IS NOT NULL
                ORDER BY candidate.evaluated_at DESC LIMIT 1
            ) AS ge ON true
            {where}{evaluator_suffix}
            """,
            (*params, *evaluator_params),
        )
        return QualityAnalytics(
            feedback_submission_rate=_rate_metric(
                feedback_n,
                generations,
                versions,
                "Trace-linked feedback submissions divided by served generations; "
                "historical feedback with generation_id NULL is excluded.",
            ),
            helpful_rate=_rate_metric(
                helpful_n,
                feedback_n,
                versions,
                "Thumbs-up divided by trace-linked feedback submissions.",
            ),
            thumbs_down_rate=_rate_metric(
                int(counts.get("down_n") or 0),
                feedback_n,
                versions,
                "Thumbs-down divided by trace-linked feedback submissions.",
            ),
            groundedness_pass_rate=_rate_metric(
                int(counts.get("grounded_pass_n") or 0),
                int(counts.get("grounded_n") or 0),
                versions,
                "Passed, regenerated, or safely stripped outcomes among traces where "
                "groundedness is semantically applicable.",
            ),
            helpful_by_corner=await self._helpful_groups("corner", where, params),
            helpful_by_answer_mode=await self._helpful_groups(
                "answer_mode", where, params
            ),
            helpful_by_prompt_version=await self._helpful_groups(
                "prompt_version", where, params
            ),
            helpful_by_groundedness=await self._helpful_groups(
                "groundedness", where, params
            ),
            evaluator_score_by_feedback=[
                GroupedScalarMetric(
                    key=str(row["key"]),
                    metric=_average_metric(
                        row.get("value"),
                        int(row.get("n") or 0),
                        versions,
                        "Latest applicable evaluator score grouped by user thumb; "
                        "the evaluator is not a medical-truth authority.",
                    ),
                )
                for row in evaluation_rows
            ],
            evaluator_feedback_correlation=correlation_metric(
                [
                    (_required_float(row["overall_score"]), _required_float(row["helpful"]))
                    for row in pairs
                ],
                definition=(
                    "Pearson correlation between latest evaluator score and binary "
                    "thumb; hidden below 20 paired observations."
                ),
            ),
            cost_evaluation_correlation=correlation_metric(
                [
                    (_required_float(row["cost_usd"]), _required_float(row["overall_score"]))
                    for row in pairs
                ],
                definition=(
                    "Pearson correlation between serving cost and latest evaluator "
                    "score; hidden below 20 paired observations."
                ),
            ),
        )

    async def _helpful_groups(
        self, field: str, where: str, params: tuple[object, ...]
    ) -> list[GroupedScalarMetric]:
        if field not in {"corner", "answer_mode", "prompt_version", "groundedness"}:
            raise ValueError("unsupported feedback grouping")
        rows = await self._database.fetch_all(
            f"""
            SELECT coalesce(t.{field}, 'not_applicable') AS key,
                   count(f.id) AS n,
                   count(f.id) FILTER (WHERE f.thumb = 'up') AS helpful_n,
                   coalesce(array_agg(DISTINCT t.trace_schema_version), ARRAY[]::text[])
                       AS versions
            FROM generation_traces AS t
            JOIN feedback AS f ON f.generation_id = t.generation_id
            {where}
            GROUP BY coalesce(t.{field}, 'not_applicable') ORDER BY 1
            """,
            params,
        )
        return [
            GroupedScalarMetric(
                key=str(row["key"]),
                metric=_rate_metric(
                    int(row.get("helpful_n") or 0),
                    int(row.get("n") or 0),
                    list(row.get("versions") or []),
                    f"Thumbs-up rate grouped by {field}; trace-linked feedback only.",
                ),
            )
            for row in rows
        ]

    async def latency(self, filters: AnalyticsFilters) -> LatencyAnalytics:
        """Return only genuine v2 timers; similarly named v1 values are excluded."""

        where, params = _trace_where(filters, force_version="v2")
        rows = await self._database.fetch_all(
            f"SELECT t.corner, t.answer_mode, t.latency FROM generation_traces AS t {where}",
            params,
        )
        stage_names = (
            "orchestration_ms",
            "request_total_ms",
            "trace_persistence_ms",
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
        )
        values: dict[str, list[float]] = {name: [] for name in stage_names}
        by_corner: dict[str, list[float]] = {}
        by_mode: dict[str, list[float]] = {}
        for row in rows:
            latency = _as_dict(row.get("latency"))
            for stage in stage_names:
                value = _optional_float(latency.get(stage))
                if value is not None:
                    values[stage].append(value)
            orchestration = _optional_float(latency.get("orchestration_ms"))
            if orchestration is not None:
                by_corner.setdefault(str(row["corner"]), []).append(orchestration)
                by_mode.setdefault(str(row.get("answer_mode") or "not_applicable"), []).append(
                    orchestration
                )
        definitions = {
            "orchestration_ms": "Orchestrator entry through completed answer construction; not HTTP.",
            "request_total_ms": "HTTP-layer request duration when captured; never inferred from orchestration.",
            "trace_persistence_ms": "Best-effort trace write duration when captured after answer construction.",
        }
        return LatencyAnalytics(
            stages={
                stage: percentile_metric(
                    stage_values,
                    definition=definitions.get(
                        stage, f"Measured trace-v2 {stage.removesuffix('_ms')} operation."
                    ),
                    versions=["v2"],
                )
                for stage, stage_values in values.items()
            },
            orchestration_by_corner=_grouped_percentiles(
                by_corner, "Trace-v2 orchestration latency grouped by corner."
            ),
            orchestration_by_answer_mode=_grouped_percentiles(
                by_mode, "Trace-v2 orchestration latency grouped by answer mode."
            ),
        )

    async def cost(self, filters: AnalyticsFilters) -> CostAnalytics:
        where, params = _trace_where(filters)
        rows = await self._database.fetch_all(
            f"""
            SELECT t.cost_usd, t.model_call_count, t.trace_schema_version
            FROM generation_traces AS t {where}
            """,
            params,
        )
        versions = sorted({str(row["trace_schema_version"]) for row in rows})
        serving_values = [_required_float(row["cost_usd"]) for row in rows]
        v2_calls = [
            _required_float(row["model_call_count"])
            for row in rows
            if row["trace_schema_version"] == "v2"
        ]
        evaluator_clause = ""
        evaluation_params = params
        if filters.evaluator_version is not None:
            evaluator_clause = " AND ge.evaluator_version = %s"
            evaluation_params = (*params, filters.evaluator_version)
        evaluation = await self._database.fetch_one(
            f"""
            SELECT coalesce(sum(ge.judge_cost_usd), 0) AS cost, count(*) AS n
            FROM generation_traces AS t
            JOIN generation_evaluations AS ge ON ge.generation_id = t.generation_id
            {where} AND ge.status = 'completed'{evaluator_clause}
            """,
            evaluation_params,
        ) or {}
        return CostAnalytics(
            serving_total_usd=_sum_metric(
                sum(serving_values),
                len(serving_values),
                versions,
                "Serving-model cost recorded on generation traces.",
            ),
            evaluation_total_usd=_sum_metric(
                evaluation.get("cost"),
                int(evaluation.get("n") or 0),
                versions,
                "Offline judge cost; accounted under the isolated evaluation budget.",
            ),
            serving_cost_per_generation=percentile_metric(
                serving_values,
                definition="Serving cost per generated response.",
                versions=versions,
            ),
            model_calls_per_generation=percentile_metric(
                v2_calls,
                definition=(
                    "Physical model attempts per generation from trace v2; legacy "
                    "attempt counters are never used."
                ),
                versions=["v2"],
            ),
            serving_by_corner=await self._cost_groups("corner", where, params),
            serving_by_answer_mode=await self._cost_groups(
                "answer_mode", where, params
            ),
            serving_by_model=await self._model_costs(where, params),
        )

    async def _cost_groups(
        self, field: str, where: str, params: tuple[object, ...]
    ) -> list[GroupedScalarMetric]:
        if field not in {"corner", "answer_mode"}:
            raise ValueError("unsupported cost grouping")
        rows = await self._database.fetch_all(
            f"""
            SELECT coalesce(t.{field}, 'not_applicable') AS key,
                   sum(t.cost_usd) AS cost, count(*) AS n,
                   coalesce(array_agg(DISTINCT t.trace_schema_version), ARRAY[]::text[])
                       AS versions
            FROM generation_traces AS t {where}
            GROUP BY coalesce(t.{field}, 'not_applicable') ORDER BY 1
            """,
            params,
        )
        return [
            GroupedScalarMetric(
                key=str(row["key"]),
                metric=_sum_metric(
                    row.get("cost"),
                    int(row.get("n") or 0),
                    list(row.get("versions") or []),
                    f"Serving cost grouped by {field}.",
                ),
            )
            for row in rows
        ]

    async def _model_costs(
        self, where: str, params: tuple[object, ...]
    ) -> list[ModelCostMetric]:
        rows = await self._database.fetch_all(
            f"""
            SELECT call->>'model' AS model,
                   coalesce(sum((call->>'cost_usd')::numeric), 0) AS cost,
                   coalesce(sum((call->>'input_tokens')::integer), 0) AS input_tokens,
                   coalesce(sum((call->>'output_tokens')::integer), 0) AS output_tokens,
                   coalesce(sum((call->>'cache_read_tokens')::integer), 0) AS cache_read,
                   coalesce(sum((call->>'cache_write_tokens')::integer), 0) AS cache_write,
                   count(*) AS physical_calls,
                   count(DISTINCT t.generation_id) AS n
            FROM generation_traces AS t
            CROSS JOIN LATERAL jsonb_array_elements(t.model_calls) AS call
            {where} AND t.trace_schema_version = 'v2'
              AND coalesce(call->>'cost_category', 'serving') = 'serving'
            GROUP BY call->>'model' ORDER BY cost DESC
            """,
            params,
        )
        return [
            ModelCostMetric(
                model=str(row["model"]),
                cost_usd=_required_float(row["cost"]),
                input_tokens=int(row["input_tokens"]),
                output_tokens=int(row["output_tokens"]),
                cache_read_tokens=int(row["cache_read"]),
                cache_write_tokens=int(row["cache_write"]),
                physical_calls=int(row["physical_calls"]),
                n=int(row["n"]),
            )
            for row in rows
        ]

    async def retrieval(self, filters: AnalyticsFilters) -> RetrievalAnalytics:
        where, params = _trace_where(filters, force_version="v2")
        row = await self._database.fetch_one(
            f"""
            WITH per_generation AS (
                SELECT t.generation_id,
                       count(*) FILTER (WHERE r->>'stage' = 'semantic_candidates') AS semantic_n,
                       count(*) FILTER (WHERE r->>'stage' = 'lexical_candidates') AS lexical_n,
                       count(*) FILTER (WHERE r->>'stage' = 'fused_candidates') AS fused_n,
                       count(*) FILTER (WHERE r->>'stage' = 'reranked_candidates') AS reranked_n,
                       count(*) FILTER (WHERE r->>'stage' = 'final_context') AS final_n,
                       coalesce((t.consensus->>'rerank_agrees')::boolean, false) AS agrees,
                       coalesce(t.consensus->>'fused_top_entry_id', '') <>
                           coalesce(t.consensus->>'reranked_top_entry_id', '')
                           AS reranker_changed_top,
                       t.outcome_reason
                FROM generation_traces AS t
                LEFT JOIN LATERAL jsonb_array_elements(t.retrieval) AS r ON true
                {where} AND t.retrieval_configuration IS NOT NULL
                GROUP BY t.generation_id, t.consensus, t.outcome_reason
            )
            SELECT count(*) AS n,
                   avg(semantic_n) AS semantic_n,
                   avg(lexical_n) AS lexical_n,
                   avg(fused_n) AS fused_n,
                   avg(reranked_n) AS reranked_n,
                   avg(final_n) AS final_n,
                   avg(agrees::int) AS consensus_rate,
                   avg((final_n > 0)::int) AS success_rate,
                   avg((final_n = 0)::int) AS fallback_rate,
                   avg((semantic_n > 0)::int) AS semantic_present_rate,
                   avg((lexical_n > 0)::int) AS lexical_present_rate,
                   avg(reranker_changed_top::int) AS reranker_changed_top_rate
            FROM per_generation
            """,
            params,
        ) or {}
        n = int(row.get("n") or 0)
        helpful_rows = await self._database.fetch_all(
            f"""
            WITH signals AS (
                SELECT t.generation_id,
                       CASE
                         WHEN bool_or(r->>'stage' = 'semantic_candidates')
                          AND bool_or(r->>'stage' = 'lexical_candidates') THEN 'both'
                         WHEN bool_or(r->>'stage' = 'semantic_candidates') THEN 'semantic_only'
                         WHEN bool_or(r->>'stage' = 'lexical_candidates') THEN 'lexical_only'
                         ELSE 'neither'
                       END AS signal,
                       coalesce(array_agg(DISTINCT t.trace_schema_version), ARRAY['v2'])
                           AS versions
                FROM generation_traces AS t
                LEFT JOIN LATERAL jsonb_array_elements(t.retrieval) AS r ON true
                {where} AND t.retrieval_configuration IS NOT NULL
                GROUP BY t.generation_id
            )
            SELECT signals.signal AS key, count(f.id) AS n,
                   count(f.id) FILTER (WHERE f.thumb = 'up') AS helpful_n
            FROM signals JOIN feedback AS f ON f.generation_id = signals.generation_id
            GROUP BY signals.signal ORDER BY signals.signal
            """,
            params,
        )
        return RetrievalAnalytics(
            n=n,
            semantic_candidate_average=_optional_float(row.get("semantic_n")),
            lexical_candidate_average=_optional_float(row.get("lexical_n")),
            fused_candidate_average=_optional_float(row.get("fused_n")),
            reranked_candidate_average=_optional_float(row.get("reranked_n")),
            final_context_average=_optional_float(row.get("final_n")),
            genuine_consensus_rate=_optional_float(row.get("consensus_rate")),
            retrieval_success_rate=_optional_float(row.get("success_rate")),
            retrieval_fallback_rate=_optional_float(row.get("fallback_rate")),
            semantic_present_rate=_optional_float(row.get("semantic_present_rate")),
            lexical_present_rate=_optional_float(row.get("lexical_present_rate")),
            reranker_changed_top_rate=_optional_float(
                row.get("reranker_changed_top_rate")
            ),
            helpful_by_signal=[
                GroupedScalarMetric(
                    key=str(item["key"]),
                    metric=_rate_metric(
                        int(item.get("helpful_n") or 0),
                        int(item.get("n") or 0),
                        ["v2"],
                        "Thumbs-up rate grouped by genuine v2 retrieval-channel presence.",
                    ),
                )
                for item in helpful_rows
            ],
            availability=(
                MetricAvailability.AVAILABLE
                if n
                else MetricAvailability.INSUFFICIENT_SAMPLE
            ),
        )

    async def failures(
        self, filters: AnalyticsFilters, limit: int
    ) -> list[ProblemGeneration]:
        where, params = _trace_where(filters)
        rows = await self._database.fetch_all(
            f"""
            WITH cohort AS (
                SELECT t.* FROM generation_traces AS t {where}
            ),
            cost_stats AS (
                SELECT count(*) AS n,
                       CASE WHEN count(*) >= 20
                            THEN percentile_cont(0.95) WITHIN GROUP (ORDER BY cost_usd)
                       END AS p95
                FROM cohort
            )
            SELECT t.generation_id, t.created_at, t.corner, t.cost_usd,
                   CASE WHEN t.trace_schema_version = 'v2'
                        THEN (t.latency->>'orchestration_ms')::numeric END AS orchestration,
                   t.red_flag_fired, t.groundedness, t.response_kind,
                   cost_stats.p95 AS cohort_cost_p95,
                   (
                       t.trace_schema_version = 'v2'
                       AND coalesce(t.consensus->>'fused_top_entry_id', '') <> ''
                       AND coalesce(t.consensus->>'reranked_top_entry_id', '') <> ''
                       AND t.consensus->>'fused_top_entry_id'
                           <> t.consensus->>'reranked_top_entry_id'
                   ) AS retrieval_disagreement,
                   f.thumb,
                   latest.overall_score
            FROM cohort AS t
            CROSS JOIN cost_stats
            LEFT JOIN feedback AS f ON f.generation_id = t.generation_id
            LEFT JOIN LATERAL (
                SELECT ge.overall_score
                FROM generation_evaluations AS ge
                WHERE ge.generation_id = t.generation_id
                ORDER BY ge.evaluated_at DESC LIMIT 1
            ) AS latest ON true
            WHERE (
                  f.thumb = 'down'
                  OR t.groundedness IN ('claims_stripped', 'regenerated', 'failed_fell_back')
                  OR t.red_flag_fired
                  OR latest.overall_score < 0.5
                  OR (cost_stats.p95 IS NOT NULL AND t.cost_usd >= cost_stats.p95)
                  OR (
                      t.trace_schema_version = 'v2'
                      AND coalesce(t.consensus->>'fused_top_entry_id', '') <> ''
                      AND coalesce(t.consensus->>'reranked_top_entry_id', '') <> ''
                      AND t.consensus->>'fused_top_entry_id'
                          <> t.consensus->>'reranked_top_entry_id'
                  )
                  OR (t.trace_schema_version = 'v2'
                      AND (t.latency->>'orchestration_ms')::numeric >= 10000)
              )
            ORDER BY t.created_at DESC LIMIT %s
            """,
            (*params, limit),
        )
        return [_problem(row) for row in rows]

    async def detail(self, generation_id: UUID) -> SanitizedGenerationDetail | None:
        row = await self._database.fetch_one(
            """
            SELECT t.generation_id, t.created_at, t.corner, t.trace_schema_version,
                   t.deployment_version, t.query, t.response_text, t.answer_mode,
                   t.response_kind, t.outcome_reason, t.retrieval, t.consensus,
                   t.model_calls, t.latency, t.cost_usd, t.groundedness,
                   t.red_flag_fired, t.evaluation_context,
                   CASE WHEN f.id IS NULL THEN NULL ELSE
                       jsonb_build_object('thumb', f.thumb,
                                          'helpfulness_score', f.helpfulness_score,
                                          'reason', f.reason,
                                          'created_at', f.created_at) END AS feedback
            FROM generation_traces AS t
            LEFT JOIN feedback AS f ON f.generation_id = t.generation_id
            WHERE t.generation_id = %s
            """,
            (generation_id,),
        )
        if row is None:
            return None
        evaluations = await self._database.fetch_all(
            """
            SELECT evaluator_version, evaluator_prompt_version, judge_model,
                   evaluated_at, status, overall_score, failure_category,
                   structured_result, judge_model_calls,
                   judge_latency_ms, judge_cost_usd
            FROM generation_evaluations
            WHERE generation_id = %s ORDER BY evaluated_at DESC
            """,
            (generation_id,),
        )
        context = _as_dict(row.get("evaluation_context"))
        evidence = _as_list(context.get("retrieved_evidence"))
        return SanitizedGenerationDetail(
            generation_id=row["generation_id"],
            created_at=row["created_at"],
            corner=row["corner"],
            trace_schema_version=row["trace_schema_version"],
            deployment_version=row.get("deployment_version"),
            query=_sanitize_text(str(row.get("query") or "")),
            response_text=_sanitize_text(str(row.get("response_text") or "")),
            answer_mode=row.get("answer_mode"),
            response_kind=row.get("response_kind"),
            outcome_reason=row.get("outcome_reason"),
            retrieval=[
                _sanitize_mapping(item) for item in _as_list(row.get("retrieval"))
            ],
            consensus=_sanitize_mapping(_as_dict(row.get("consensus"))),
            model_calls=[
                _sanitize_mapping(item) for item in _as_list(row.get("model_calls"))
            ],
            latency=_sanitize_mapping(_as_dict(row.get("latency"))),
            serving_cost_usd=float(row.get("cost_usd") or 0),
            groundedness=str(row.get("groundedness") or "not_applicable"),
            red_flag_fired=bool(row.get("red_flag_fired")),
            retrieval_evidence=[_sanitize_mapping(item) for item in evidence],
            evaluations=[_sanitize_mapping(dict(item)) for item in evaluations],
            feedback=(
                None
                if row.get("feedback") is None
                else _sanitize_mapping(dict(row["feedback"]))
            ),
        )


def _trace_where(
    filters: AnalyticsFilters, *, force_version: str | None = None
) -> tuple[str, tuple[object, ...]]:
    clauses = ["TRUE"]
    params: list[object] = []
    values = (
        ("t.created_at >= %s", filters.start),
        ("t.created_at < %s", filters.end),
        ("t.corner = %s", None if filters.corner is None else filters.corner.value),
        ("t.answer_mode = %s", filters.answer_mode),
        ("t.response_kind = %s", filters.response_kind),
        ("t.prompt_version = %s", filters.prompt_version),
        (
            "t.trace_schema_version = %s",
            force_version or filters.trace_schema_version,
        ),
        ("t.deployment_version = %s", filters.deployment_version),
        (
            "t.retrieval_configuration->>'version' = %s",
            filters.retrieval_version,
        ),
        (
            "t.retrieval_configuration->>'embedding_model' = %s",
            filters.embedding_model,
        ),
        (
            "t.retrieval_configuration->>'reranker_model' = %s",
            filters.reranker_model,
        ),
    )
    for clause, value in values:
        if value is not None:
            clauses.append(clause)
            params.append(value)
    return "WHERE " + " AND ".join(clauses), tuple(params)


def _rate_metric(
    numerator: int, denominator: int, versions: list[str], definition: str
) -> ScalarMetric:
    return ScalarMetric(
        value=(numerator / denominator if denominator else None),
        n=denominator,
        availability=(
            MetricAvailability.AVAILABLE
            if denominator
            else MetricAvailability.INSUFFICIENT_SAMPLE
        ),
        trace_schema_versions=versions,
        definition=definition,
    )


def _average_metric(
    value: object, n: int, versions: list[str], definition: str
) -> ScalarMetric:
    return ScalarMetric(
        value=_optional_float(value),
        n=n,
        availability=(
            MetricAvailability.AVAILABLE
            if n
            else MetricAvailability.INSUFFICIENT_SAMPLE
        ),
        trace_schema_versions=versions,
        definition=definition,
    )


def _sum_metric(
    value: object, n: int, versions: list[str], definition: str
) -> ScalarMetric:
    return ScalarMetric(
        value=_optional_float(value) or 0.0,
        n=n,
        availability=MetricAvailability.AVAILABLE,
        trace_schema_versions=versions,
        definition=definition,
    )


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float, str, Decimal)):
        return float(value)
    raise TypeError(f"expected a numeric database value, got {type(value).__name__}")


def _required_float(value: object) -> float:
    converted = _optional_float(value)
    if converted is None:
        raise TypeError("expected a non-null numeric database value")
    return converted


def _problem(row: Row) -> ProblemGeneration:
    flags = []
    if row.get("thumb") == "down":
        flags.append("thumbs_down")
    if row.get("groundedness") in {"claims_stripped", "regenerated", "failed_fell_back"}:
        flags.append("grounding_failure")
    if row.get("red_flag_fired"):
        flags.append("emergency_path")
    if row.get("overall_score") is not None and float(row["overall_score"]) < 0.5:
        flags.append("low_evaluation_score")
    if (
        row.get("cohort_cost_p95") is not None
        and float(row.get("cost_usd") or 0) >= float(row["cohort_cost_p95"])
    ):
        flags.append("unusually_high_cost")
    if row.get("retrieval_disagreement"):
        flags.append("retrieval_disagreement")
    if row.get("orchestration") is not None and float(row["orchestration"]) >= 10000:
        flags.append("high_latency")
    return ProblemGeneration(
        generation_id=row["generation_id"],
        created_at=row["created_at"],
        corner=row["corner"],
        flags=flags,
        cost_usd=float(row.get("cost_usd") or 0),
        orchestration_ms=_optional_float(row.get("orchestration")),
        evaluation_score=_optional_float(row.get("overall_score")),
        feedback_thumb=row.get("thumb"),
    )


_EMAIL = re.compile(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}(?!\d)")
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b", re.I)


def _sanitize_text(value: str) -> str:
    value = _EMAIL.sub("[redacted-email]", value)
    value = _PHONE.sub("[redacted-phone]", value)
    return _UUID.sub("[redacted-id]", value)


def _sanitize_mapping(value: dict[str, object]) -> dict[str, object]:
    return {key: _sanitize_json(item) for key, item in value.items()}


def _sanitize_json(value: object) -> object:
    if isinstance(value, str):
        return _sanitize_text(value)
    if isinstance(value, dict):
        return _sanitize_mapping(value)
    if isinstance(value, list):
        return [_sanitize_json(item) for item in value]
    return value


def _as_dict(value: object) -> dict[str, object]:
    return dict(value) if isinstance(value, dict) else {}


def _as_list(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, dict)]
