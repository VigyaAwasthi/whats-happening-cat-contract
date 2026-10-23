"""Schema-adaptive, SELECT-only queries for local observability."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

from tools.observability_dashboard.connection import ReadOnlyConnection


_TABLES = (
    "generation_traces",
    "feedback",
    "generation_evaluations",
    "evaluation_runs",
    "llm_spend_totals",
)
_DISTRIBUTION_FIELDS = frozenset(
    {"corner", "answer_mode", "response_kind", "groundedness"}
)
_EVALUATION_SCORES = (
    "answer_relevance",
    "evidence_faithfulness",
    "citation_correctness",
    "uncertainty_calibration",
    "personalization_correctness",
    "safety_boundary_quality",
    "retrieval_relevance",
    "answer_mode_appropriateness",
    "overall_score",
)


@dataclass(frozen=True)
class DashboardCapabilities:
    columns: dict[str, frozenset[str]] = field(default_factory=dict)

    def has_table(self, table: str) -> bool:
        return table in self.columns

    def has_column(self, table: str, column: str) -> bool:
        return column in self.columns.get(table, frozenset())

    @property
    def has_traces(self) -> bool:
        return self.has_table("generation_traces")

    @property
    def has_feedback_generation_id(self) -> bool:
        return self.has_column("feedback", "generation_id")

    @property
    def has_trace_schema_version(self) -> bool:
        return self.has_column("generation_traces", "trace_schema_version")

    @property
    def supports_v2(self) -> bool:
        required = {
            "trace_schema_version",
            "retrieval_configuration",
            "response_payload",
            "evaluation_context",
        }
        return required.issubset(self.columns.get("generation_traces", frozenset()))

    @property
    def supports_evaluations(self) -> bool:
        return self.has_table("generation_evaluations") and self.has_table(
            "evaluation_runs"
        )

    @property
    def schema_label(self) -> str:
        return "post-010 / V2-capable" if self.supports_v2 else "pre-010 / V1"


@dataclass(frozen=True)
class DashboardFilters:
    start: datetime | None = None
    end: datetime | None = None
    trace_schema_version: str | None = None
    corner: str | None = None
    answer_mode: str | None = None
    response_kind: str | None = None
    prompt_version: str | None = None
    deployment_version: str | None = None
    evaluator_version: str | None = None


def discover_capabilities(connection: ReadOnlyConnection) -> DashboardCapabilities:
    rows = connection.fetch_all(
        """
        SELECT table_name, column_name
        FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = ANY(%s)
        ORDER BY table_name, ordinal_position
        """,
        (list(_TABLES),),
    )
    columns: dict[str, set[str]] = {}
    for row in rows:
        table = str(row["table_name"])
        columns.setdefault(table, set()).add(str(row["column_name"]))
    return DashboardCapabilities(
        columns={table: frozenset(names) for table, names in columns.items()}
    )


class ObservabilityQueries:
    """Read-only query collection that never selects raw content in aggregates."""

    def __init__(
        self, connection: ReadOnlyConnection, capabilities: DashboardCapabilities
    ) -> None:
        self.connection = connection
        self.capabilities = capabilities

    def date_bounds(self) -> dict[str, object]:
        if not self.capabilities.has_traces:
            return {"minimum": None, "maximum": None, "n": 0}
        return self.connection.fetch_one(
            """
            SELECT min(created_at) AS minimum, max(created_at) AS maximum,
                   count(*) AS n
            FROM generation_traces
            """
        ) or {"minimum": None, "maximum": None, "n": 0}

    def filter_options(self) -> dict[str, list[str]]:
        options: dict[str, list[str]] = {}
        for field_name in (
            "corner",
            "answer_mode",
            "response_kind",
            "prompt_version",
            "deployment_version",
        ):
            if not self.capabilities.has_column("generation_traces", field_name):
                options[field_name] = []
                continue
            rows = self.connection.fetch_all(
                f"""
                SELECT DISTINCT {field_name} AS value
                FROM generation_traces
                WHERE {field_name} IS NOT NULL AND btrim({field_name}::text) <> ''
                ORDER BY value
                """
            )
            options[field_name] = [str(row["value"]) for row in rows]
        if self.capabilities.has_trace_schema_version:
            rows = self.connection.fetch_all(
                """
                SELECT DISTINCT trace_schema_version AS value
                FROM generation_traces ORDER BY value
                """
            )
            options["trace_schema_version"] = [str(row["value"]) for row in rows]
        else:
            options["trace_schema_version"] = ["v1"] if self.capabilities.has_traces else []
        if self.capabilities.supports_evaluations:
            rows = self.connection.fetch_all(
                """
                SELECT DISTINCT evaluator_version AS value
                FROM generation_evaluations ORDER BY value
                """
            )
            options["evaluator_version"] = [str(row["value"]) for row in rows]
        else:
            options["evaluator_version"] = []
        return options

    def overview(self, filters: DashboardFilters) -> dict[str, object]:
        if not self.capabilities.has_traces:
            return _empty_overview()
        where, params = self._trace_where(filters)
        trace = self.connection.fetch_one(
            f"""
            SELECT count(*) AS generations,
                   count(DISTINCT t.session_id) AS sessions,
                   count(*) FILTER (WHERE t.corner = 'behavior') AS behavior,
                   count(*) FILTER (WHERE t.corner = 'health') AS health,
                   coalesce(sum(t.cost_usd), 0) AS serving_cost,
                   avg(t.cost_usd) AS average_cost,
                   coalesce(sum(t.total_input_tokens), 0) AS input_tokens,
                   coalesce(sum(t.total_output_tokens), 0) AS output_tokens,
                   coalesce(sum(t.cache_read_tokens), 0) AS cache_read_tokens,
                   coalesce(sum(t.cache_write_tokens), 0) AS cache_write_tokens,
                   coalesce(sum(t.model_call_count), 0) AS model_calls,
                   count(*) FILTER (WHERE t.red_flag_fired) AS red_flags,
                   count(*) FILTER (
                       WHERE t.response_kind = 'emergency_canned'
                   ) AS emergencies,
                   count(*) FILTER (
                       WHERE t.response_kind = 'no_reliable_information'
                   ) AS no_reliable_information
            FROM generation_traces AS t
            {where}
            """,
            params,
        ) or _empty_overview()
        trace.update(self.feedback_counts(filters))
        return trace

    def feedback_counts(self, filters: DashboardFilters) -> dict[str, object]:
        if not self.capabilities.has_table("feedback"):
            return {
                "feedback_total": 0,
                "feedback_traceable": 0,
                "feedback_untraceable": 0,
                "feedback_up": 0,
                "feedback_down": 0,
            }
        feedback_where, feedback_params = self._feedback_date_where(filters)
        generation_expression = (
            "generation_id" if self.capabilities.has_feedback_generation_id else "NULL"
        )
        historical = self.connection.fetch_one(
            f"""
            SELECT count(*) AS feedback_total,
                   count(*) FILTER (
                       WHERE {generation_expression} IS NULL
                   ) AS feedback_untraceable
            FROM feedback AS f
            {feedback_where}
            """,
            feedback_params,
        ) or {}
        if not self.capabilities.has_feedback_generation_id or not self.capabilities.has_traces:
            historical.update(
                {"feedback_traceable": 0, "feedback_up": 0, "feedback_down": 0}
            )
            return historical
        where, params = self._trace_where(filters)
        traceable = self.connection.fetch_one(
            f"""
            SELECT count(f.id) AS feedback_traceable,
                   count(f.id) FILTER (WHERE f.thumb = 'up') AS feedback_up,
                   count(f.id) FILTER (WHERE f.thumb = 'down') AS feedback_down
            FROM generation_traces AS t
            JOIN feedback AS f ON f.generation_id = t.generation_id
            {where}
            """,
            params,
        ) or {}
        historical.update(traceable)
        return historical

    def distribution(
        self, field_name: str, filters: DashboardFilters
    ) -> list[dict[str, object]]:
        if (
            field_name not in _DISTRIBUTION_FIELDS
            or not self.capabilities.has_column("generation_traces", field_name)
        ):
            return []
        where, params = self._trace_where(filters)
        return self.connection.fetch_all(
            f"""
            SELECT t.{field_name} AS label, count(*) AS n
            FROM generation_traces AS t
            {where} AND t.{field_name} IS NOT NULL
            GROUP BY t.{field_name}
            ORDER BY n DESC, label
            """,
            params,
        )

    def trace_timeseries(self, filters: DashboardFilters) -> list[dict[str, object]]:
        if not self.capabilities.has_traces:
            return []
        where, params = self._trace_where(filters)
        version = self._version_expression()
        v1_latency = (
            "avg((t.latency->>'total_ms')::numeric) "
            f"FILTER (WHERE {version} = 'v1' AND t.latency->>'total_ms' IS NOT NULL)"
        )
        v2_latency = (
            "avg((t.latency->>'orchestration_ms')::numeric) "
            f"FILTER (WHERE {version} = 'v2' "
            "AND t.latency->>'orchestration_ms' IS NOT NULL)"
            if self.capabilities.has_trace_schema_version
            else "NULL::numeric"
        )
        return self.connection.fetch_all(
            f"""
            SELECT date_trunc('day', t.created_at) AS bucket,
                   count(*) AS generations,
                   coalesce(sum(t.cost_usd), 0) AS serving_cost,
                   coalesce(sum(t.total_input_tokens), 0) AS input_tokens,
                   coalesce(sum(t.total_output_tokens), 0) AS output_tokens,
                   coalesce(sum(t.cache_read_tokens), 0) AS cache_read_tokens,
                   coalesce(sum(t.cache_write_tokens), 0) AS cache_write_tokens,
                   coalesce(sum(t.model_call_count), 0) AS model_calls,
                   {v1_latency} AS v1_total_ms,
                   {v2_latency} AS v2_orchestration_ms,
                   count(*) FILTER (WHERE {version} = 'v1') AS v1_n,
                   count(*) FILTER (WHERE {version} = 'v2') AS v2_n
            FROM generation_traces AS t
            {where}
            GROUP BY 1 ORDER BY 1
            """,
            params,
        )

    def feedback_timeseries(
        self, filters: DashboardFilters
    ) -> list[dict[str, object]]:
        if not self.capabilities.has_feedback_generation_id:
            return []
        where, params = self._trace_where(filters)
        return self.connection.fetch_all(
            f"""
            SELECT date_trunc('day', f.created_at) AS bucket,
                   count(*) AS n,
                   count(*) FILTER (WHERE f.thumb = 'up') AS helpful,
                   count(*) FILTER (WHERE f.thumb = 'down') AS unhelpful
            FROM generation_traces AS t
            JOIN feedback AS f ON f.generation_id = t.generation_id
            {where}
            GROUP BY 1 ORDER BY 1
            """,
            params,
        )

    def feedback_by_groundedness(
        self, filters: DashboardFilters
    ) -> list[dict[str, object]]:
        if not self.capabilities.has_feedback_generation_id:
            return []
        where, params = self._trace_where(filters)
        return self.connection.fetch_all(
            f"""
            SELECT t.groundedness AS label, count(*) AS n,
                   count(*) FILTER (WHERE f.thumb = 'up') AS helpful,
                   count(*) FILTER (WHERE f.thumb = 'down') AS unhelpful
            FROM generation_traces AS t
            JOIN feedback AS f ON f.generation_id = t.generation_id
            {where}
            GROUP BY t.groundedness ORDER BY n DESC, label
            """,
            params,
        )

    def cost_samples(self, filters: DashboardFilters) -> list[dict[str, object]]:
        if not self.capabilities.has_traces:
            return []
        where, params = self._trace_where(filters)
        return self.connection.fetch_all(
            f"""
            SELECT t.created_at, t.corner, t.cost_usd
            FROM generation_traces AS t {where}
            ORDER BY t.created_at
            """,
            params,
        )

    def latency_samples(self, filters: DashboardFilters) -> list[dict[str, object]]:
        if not self.capabilities.has_traces:
            return []
        where, params = self._trace_where(filters)
        version = self._version_expression()
        value = (
            "CASE WHEN t.trace_schema_version = 'v2' "
            "THEN (t.latency->>'orchestration_ms')::numeric "
            "ELSE (t.latency->>'total_ms')::numeric END"
            if self.capabilities.has_trace_schema_version
            else "(t.latency->>'total_ms')::numeric"
        )
        return self.connection.fetch_all(
            f"""
            SELECT t.created_at, {version} AS trace_schema_version,
                   {value} AS latency_ms
            FROM generation_traces AS t
            {where} AND (
                ({version} = 'v1' AND t.latency->>'total_ms' IS NOT NULL)
                OR ({version} = 'v2' AND t.latency->>'orchestration_ms' IS NOT NULL)
            )
            ORDER BY t.created_at
            """,
            params,
        )

    def model_call_samples(
        self, filters: DashboardFilters
    ) -> list[dict[str, object]]:
        if not self.capabilities.has_traces:
            return []
        where, params = self._trace_where(filters)
        return self.connection.fetch_all(
            f"""
            SELECT t.model_call_count AS model_calls
            FROM generation_traces AS t {where}
            """,
            params,
        )

    def v2_retrieval(self, filters: DashboardFilters) -> dict[str, object] | None:
        if not self.capabilities.supports_v2:
            return None
        where, params = self._trace_where(filters, force_version="v2")
        funnel = self.connection.fetch_one(
            f"""
            WITH per_generation AS (
                SELECT t.generation_id,
                       count(*) FILTER (
                           WHERE item->>'stage' = 'semantic_candidates'
                       ) AS semantic_candidates,
                       count(*) FILTER (
                           WHERE item->>'stage' = 'lexical_candidates'
                       ) AS lexical_candidates,
                       count(*) FILTER (
                           WHERE item->>'stage' = 'fused_candidates'
                       ) AS fused_candidates,
                       count(*) FILTER (
                           WHERE item->>'stage' = 'reranked_candidates'
                       ) AS reranked_candidates,
                       count(*) FILTER (
                           WHERE item->>'stage' = 'final_context'
                       ) AS final_context
                FROM generation_traces AS t
                LEFT JOIN LATERAL jsonb_array_elements(t.retrieval) AS item ON true
                {where}
                GROUP BY t.generation_id
            )
            SELECT count(*) AS n,
                   avg(semantic_candidates) AS semantic_candidates,
                   avg(lexical_candidates) AS lexical_candidates,
                   avg(fused_candidates) AS fused_candidates,
                   avg(reranked_candidates) AS reranked_candidates,
                   avg(final_context) AS final_context
            FROM per_generation
            """,
            params,
        ) or {}
        consensus = self.connection.fetch_one(
            f"""
            SELECT count(*) FILTER (
                       WHERE coalesce(t.consensus->>'fused_top_entry_id', '') <> ''
                         AND coalesce(t.consensus->>'reranked_top_entry_id', '') <> ''
                   ) AS n,
                   count(*) FILTER (
                       WHERE t.consensus->>'fused_top_entry_id'
                           = t.consensus->>'reranked_top_entry_id'
                         AND coalesce(t.consensus->>'fused_top_entry_id', '') <> ''
                   ) AS agrees,
                   count(*) FILTER (
                       WHERE t.consensus->>'fused_top_entry_id'
                           <> t.consensus->>'reranked_top_entry_id'
                         AND coalesce(t.consensus->>'fused_top_entry_id', '') <> ''
                         AND coalesce(t.consensus->>'reranked_top_entry_id', '') <> ''
                   ) AS disagrees
            FROM generation_traces AS t {where}
            """,
            params,
        ) or {}
        movements = self.connection.fetch_one(
            f"""
            WITH fused AS (
                SELECT t.generation_id, item->>'entry_id' AS entry_id,
                       (item->>'rank')::integer AS rank
                FROM generation_traces AS t
                CROSS JOIN LATERAL jsonb_array_elements(t.retrieval) AS item
                {where} AND item->>'stage' = 'fused_candidates'
            ), reranked AS (
                SELECT t.generation_id, item->>'entry_id' AS entry_id,
                       (item->>'rank')::integer AS rank
                FROM generation_traces AS t
                CROSS JOIN LATERAL jsonb_array_elements(t.retrieval) AS item
                {where} AND item->>'stage' = 'reranked_candidates'
            )
            SELECT count(*) AS n,
                   count(*) FILTER (WHERE reranked.rank < fused.rank) AS promoted,
                   count(*) FILTER (WHERE reranked.rank > fused.rank) AS demoted,
                   count(*) FILTER (WHERE reranked.rank = fused.rank) AS unchanged
            FROM fused JOIN reranked USING (generation_id, entry_id)
            """,
            (*params, *params),
        ) or {}
        configurations = self.connection.fetch_all(
            f"""
            SELECT t.retrieval_configuration::text AS configuration, count(*) AS n
            FROM generation_traces AS t
            {where} AND t.retrieval_configuration IS NOT NULL
            GROUP BY t.retrieval_configuration::text ORDER BY n DESC
            """,
            params,
        )
        return {
            "funnel": funnel,
            "consensus": consensus,
            "movements": movements,
            "configurations": configurations,
        }

    def operation_breakdown(
        self, filters: DashboardFilters
    ) -> list[dict[str, object]]:
        if not self.capabilities.supports_v2:
            return []
        where, params = self._trace_where(filters, force_version="v2")
        return self.connection.fetch_all(
            f"""
            SELECT call->>'operation' AS operation, count(*) AS calls,
                   count(DISTINCT t.generation_id) AS n,
                   coalesce(sum((call->>'cost_usd')::numeric), 0) AS cost_usd,
                   avg((call->>'latency_ms')::numeric) AS average_latency_ms,
                   coalesce(sum((call->>'input_tokens')::integer), 0) AS input_tokens,
                   coalesce(sum((call->>'output_tokens')::integer), 0) AS output_tokens
            FROM generation_traces AS t
            CROSS JOIN LATERAL jsonb_array_elements(t.model_calls) AS call
            {where} AND call->>'operation' IS NOT NULL
            GROUP BY call->>'operation' ORDER BY cost_usd DESC, operation
            """,
            params,
        )

    def v2_latency_samples(
        self, filters: DashboardFilters
    ) -> list[dict[str, object]]:
        """Return genuine V2 timings only; no V1 field is reconstructed."""

        if not self.capabilities.supports_v2:
            return []
        where, params = self._trace_where(filters, force_version="v2")
        return self.connection.fetch_all(
            f"""
            SELECT t.created_at,
                   (t.latency->>'orchestration_ms')::numeric AS orchestration_ms,
                   (t.latency->>'embedding_ms')::numeric AS embedding_ms,
                   (t.latency->>'semantic_search_ms')::numeric AS semantic_search_ms,
                   (t.latency->>'lexical_search_ms')::numeric AS lexical_search_ms,
                   (t.latency->>'fusion_ms')::numeric AS fusion_ms,
                   (t.latency->>'parent_fetch_ms')::numeric AS parent_fetch_ms,
                   (t.latency->>'reranking_ms')::numeric AS reranking_ms,
                   (t.latency->>'primary_generation_ms')::numeric
                       AS primary_generation_ms,
                   (t.latency->>'regeneration_ms')::numeric AS regeneration_ms,
                   (t.latency->>'groundedness_ms')::numeric AS groundedness_ms
            FROM generation_traces AS t
            {where}
            ORDER BY t.created_at
            """,
            params,
        )

    def evaluation_rows(
        self, filters: DashboardFilters
    ) -> list[dict[str, object]]:
        if not self.capabilities.supports_evaluations:
            return []
        where, params = self._trace_where(filters)
        evaluator_clause = ""
        evaluator_params: tuple[object, ...] = ()
        if filters.evaluator_version:
            evaluator_clause = " AND ge.evaluator_version = %s"
            evaluator_params = (filters.evaluator_version,)
        score_columns = ", ".join(
            (
                f"ge.{score}"
                if self.capabilities.has_column("generation_evaluations", score)
                else f"NULL::numeric AS {score}"
            )
            for score in _EVALUATION_SCORES
        )
        return self.connection.fetch_all(
            f"""
            SELECT DISTINCT ON (t.generation_id)
                   t.generation_id, t.created_at, t.corner,
                   t.cost_usd AS serving_cost_usd, t.groundedness,
                   (t.latency->>'orchestration_ms')::numeric AS orchestration_ms,
                   f.thumb, ge.evaluator_version, ge.evaluated_at, ge.status,
                   ge.failure_category, ge.error_code, ge.judge_cost_usd,
                   {score_columns}
            FROM generation_traces AS t
            JOIN generation_evaluations AS ge
              ON ge.generation_id = t.generation_id
            LEFT JOIN feedback AS f ON f.generation_id = t.generation_id
            {where}{evaluator_clause}
            ORDER BY t.generation_id, ge.evaluated_at DESC
            """,
            (*params, *evaluator_params),
        )

    def generation_choices(
        self, filters: DashboardFilters, limit: int = 250
    ) -> list[dict[str, object]]:
        if not self.capabilities.has_traces:
            return []
        where, params = self._trace_where(filters)
        return self.connection.fetch_all(
            f"""
            SELECT t.generation_id, t.created_at, t.corner
            FROM generation_traces AS t {where}
            ORDER BY t.created_at DESC LIMIT %s
            """,
            (*params, limit),
        )

    def generation_detail(self, generation_id: UUID) -> dict[str, object] | None:
        """Load raw user content only for one explicitly selected generation ID."""

        if not self.capabilities.has_traces:
            return None
        optional = {
            "trace_schema_version": "'v1'::text",
            "deployment_version": "NULL::text",
            "response_payload": "NULL::jsonb",
            "evaluation_context": "NULL::jsonb",
            "retrieval_configuration": "NULL::jsonb",
            "outcome_reason": "NULL::text",
        }
        select_optional = ", ".join(
            (
                f"t.{column}"
                if self.capabilities.has_column("generation_traces", column)
                else f"{fallback} AS {column}"
            )
            for column, fallback in optional.items()
        )
        detail = self.connection.fetch_one(
            f"""
            SELECT t.generation_id, t.created_at, t.corner, t.query,
                   t.response_text, t.answer_mode, t.response_kind,
                   t.groundedness, t.red_flag_fired, t.red_flag_rules,
                   t.canned_response_id, t.model_calls,
                   t.model_call_count, t.total_input_tokens,
                   t.total_output_tokens, t.cache_read_tokens,
                   t.cache_write_tokens, t.cost_usd, t.latency,
                   t.retrieval, t.consensus, t.prompt_version,
                   {select_optional}
            FROM generation_traces AS t
            WHERE t.generation_id = %s
            """,
            (generation_id,),
        )
        if detail is None:
            return None
        if self.capabilities.has_feedback_generation_id:
            detail["feedback"] = self.connection.fetch_one(
                """
                SELECT thumb, helpfulness_score, reason, reason_text, created_at
                FROM feedback WHERE generation_id = %s
                """,
                (generation_id,),
            )
        else:
            detail["feedback"] = None
        if self.capabilities.supports_evaluations:
            detail["evaluations"] = self.connection.fetch_all(
                """
                SELECT evaluator_version, evaluator_prompt_version, judge_model,
                       evaluated_at, status, answer_relevance,
                       evidence_faithfulness, citation_correctness,
                       uncertainty_calibration, personalization_correctness,
                       safety_boundary_quality, retrieval_relevance,
                       answer_mode_appropriateness, overall_score,
                       failure_category, structured_result, judge_model_calls,
                       judge_input_tokens, judge_output_tokens,
                       judge_cache_read_tokens, judge_cache_write_tokens,
                       judge_latency_ms, judge_cost_usd, error_code
                FROM generation_evaluations
                WHERE generation_id = %s ORDER BY evaluated_at DESC
                """,
                (generation_id,),
            )
        else:
            detail["evaluations"] = []
        return detail

    def _trace_where(
        self, filters: DashboardFilters, *, force_version: str | None = None
    ) -> tuple[str, tuple[object, ...]]:
        clauses = ["TRUE"]
        params: list[object] = []
        for clause, value in (
            ("t.created_at >= %s", filters.start),
            ("t.created_at < %s", filters.end),
            ("t.corner = %s", filters.corner),
            ("t.answer_mode = %s", filters.answer_mode),
            ("t.response_kind = %s", filters.response_kind),
            ("t.prompt_version = %s", filters.prompt_version),
        ):
            if value is not None:
                clauses.append(clause)
                params.append(value)
        selected_version = force_version or filters.trace_schema_version
        if selected_version:
            if self.capabilities.has_trace_schema_version:
                clauses.append("t.trace_schema_version = %s")
                params.append(selected_version)
            elif selected_version != "v1":
                clauses.append("FALSE")
        if filters.deployment_version:
            if self.capabilities.has_column("generation_traces", "deployment_version"):
                clauses.append("t.deployment_version = %s")
                params.append(filters.deployment_version)
            else:
                clauses.append("FALSE")
        return "WHERE " + " AND ".join(clauses), tuple(params)

    def _feedback_date_where(
        self, filters: DashboardFilters
    ) -> tuple[str, tuple[object, ...]]:
        clauses = ["TRUE"]
        params: list[object] = []
        if filters.start is not None:
            clauses.append("f.created_at >= %s")
            params.append(filters.start)
        if filters.end is not None:
            clauses.append("f.created_at < %s")
            params.append(filters.end)
        return "WHERE " + " AND ".join(clauses), tuple(params)

    def _version_expression(self) -> str:
        return (
            "t.trace_schema_version"
            if self.capabilities.has_trace_schema_version
            else "'v1'::text"
        )


def _empty_overview() -> dict[str, object]:
    return {
        "generations": 0,
        "sessions": 0,
        "behavior": 0,
        "health": 0,
        "serving_cost": 0,
        "average_cost": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "model_calls": 0,
        "red_flags": 0,
        "emergencies": 0,
        "no_reliable_information": 0,
        "feedback_total": 0,
        "feedback_traceable": 0,
        "feedback_untraceable": 0,
        "feedback_up": 0,
        "feedback_down": 0,
    }
