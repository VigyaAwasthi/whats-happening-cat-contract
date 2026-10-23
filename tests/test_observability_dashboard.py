"""Local dashboard safety, compatibility, and metric-contract tests.

These tests use database doubles exclusively. They must never depend on or
connect to a production database.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

import pytest

from tools.observability_dashboard.connection import (
    ReadOnlyConnectionError,
    ReadOnlyQueryError,
    assert_read_only_sql,
    connect_read_only,
    require_observability_database_url,
)
from tools.observability_dashboard.metrics import (
    correlation_summary,
    percentile_summary,
    unsupported_v2_message,
)
from tools.observability_dashboard.queries import (
    DashboardCapabilities,
    DashboardFilters,
    ObservabilityQueries,
    discover_capabilities,
)


NOW = datetime(2026, 8, 8, tzinfo=timezone.utc)

TRACE_V1_COLUMNS = frozenset(
    {
        "generation_id",
        "cat_id",
        "session_id",
        "corner",
        "created_at",
        "query",
        "response_text",
        "retrieval",
        "consensus",
        "answer_mode",
        "response_kind",
        "model_calls",
        "prompt_version",
        "model_call_count",
        "total_input_tokens",
        "total_output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "cost_usd",
        "latency",
        "groundedness",
        "red_flag_fired",
        "red_flag_rules",
        "canned_response_id",
    }
)
TRACE_V2_COLUMNS = TRACE_V1_COLUMNS | frozenset(
    {
        "trace_schema_version",
        "deployment_version",
        "response_payload",
        "evaluation_context",
        "retrieval_configuration",
        "outcome_reason",
    }
)
FEEDBACK_COLUMNS = frozenset(
    {
        "id",
        "generation_id",
        "thumb",
        "helpfulness_score",
        "reason",
        "reason_text",
        "created_at",
    }
)
EVALUATION_COLUMNS = frozenset(
    {
        "generation_id",
        "evaluator_version",
        "evaluator_prompt_version",
        "judge_model",
        "evaluated_at",
        "status",
        "failure_category",
        "error_code",
        "judge_cost_usd",
        "answer_relevance",
        "evidence_faithfulness",
        "citation_correctness",
        "uncertainty_calibration",
        "personalization_correctness",
        "safety_boundary_quality",
        "retrieval_relevance",
        "answer_mode_appropriateness",
        "overall_score",
    }
)


class QueryDouble:
    def __init__(
        self,
        *,
        all_results: list[list[dict[str, object]]] | None = None,
        one_results: list[dict[str, object] | None] | None = None,
    ) -> None:
        self.all_results = deque(all_results or [])
        self.one_results = deque(one_results or [])
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    def fetch_all(
        self, query: str, params: tuple[object, ...] = ()
    ) -> list[dict[str, object]]:
        self.calls.append((query, tuple(params)))
        return self.all_results.popleft() if self.all_results else []

    def fetch_one(
        self, query: str, params: tuple[object, ...] = ()
    ) -> dict[str, object] | None:
        self.calls.append((query, tuple(params)))
        return self.one_results.popleft() if self.one_results else None


class SettingCursor:
    def __init__(self, owner: "SettingConnection") -> None:
        self.owner = owner
        self.description = None
        self.last_query = ""

    def execute(self, query: str, params: tuple[object, ...] = ()) -> None:
        del params
        self.last_query = query
        self.owner.statements.append(query)

    def fetchone(self) -> dict[str, str] | None:
        if self.last_query == "SHOW default_transaction_read_only":
            return {"default_transaction_read_only": self.owner.default_setting}
        if self.last_query == "SHOW transaction_read_only":
            return {"transaction_read_only": self.owner.transaction_setting}
        return None

    def fetchall(self) -> list[object]:
        return []

    def __enter__(self) -> "SettingCursor":
        return self

    def __exit__(self, *args: object) -> None:
        del args


class SettingConnection:
    def __init__(self, default: str = "on", transaction: str = "on") -> None:
        self.default_setting = default
        self.transaction_setting = transaction
        self.statements: list[str] = []
        self.closed = False

    def cursor(self) -> SettingCursor:
        return SettingCursor(self)

    def close(self) -> None:
        self.closed = True


def _capabilities(*, v2: bool = False, evaluations: bool = False) -> DashboardCapabilities:
    columns = {
        "generation_traces": TRACE_V2_COLUMNS if v2 else TRACE_V1_COLUMNS,
        "feedback": FEEDBACK_COLUMNS,
    }
    if evaluations:
        columns["generation_evaluations"] = EVALUATION_COLUMNS
        columns["evaluation_runs"] = frozenset({"id", "evaluator_version"})
    return DashboardCapabilities(columns=columns)


def test_dashboard_requires_dedicated_database_url_without_fallback() -> None:
    with pytest.raises(ReadOnlyConnectionError, match="never used as a fallback"):
        require_observability_database_url({"DATABASE_URL": "postgresql://unsafe"})
    assert require_observability_database_url(
        {"OBSERVABILITY_DATABASE_URL": " postgresql://read-only "}
    ) == "postgresql://read-only"


@pytest.mark.parametrize(
    "query",
    [
        "SELECT 1",
        "WITH cohort AS (SELECT 1 AS n) SELECT n FROM cohort",
        "SHOW transaction_read_only",
    ],
)
def test_read_only_sql_allowlist(query: str) -> None:
    assert_read_only_sql(query)


@pytest.mark.parametrize(
    "query",
    [
        "INSERT INTO traces VALUES (1)",
        "UPDATE traces SET cost_usd = 0",
        "DELETE FROM traces",
        "ALTER TABLE traces ADD COLUMN bad text",
        "CREATE TABLE bad(id int)",
        "DROP TABLE traces",
        "TRUNCATE traces",
        "GRANT SELECT ON traces TO public",
        "REVOKE SELECT ON traces FROM public",
        "WITH changed AS (UPDATE traces SET cost_usd = 0 RETURNING *) SELECT * FROM changed",
        "SELECT 1; SELECT 2",
    ],
)
def test_read_only_sql_rejects_mutation_and_stacked_statements(query: str) -> None:
    with pytest.raises(ReadOnlyQueryError):
        assert_read_only_sql(query)


def test_connection_sets_and_verifies_read_only_session() -> None:
    raw = SettingConnection()

    def factory(*args: object, **kwargs: object) -> SettingConnection:
        assert args == ("postgresql://read-only",)
        assert kwargs["autocommit"] is True
        return raw

    connection = connect_read_only(
        "postgresql://read-only", connect_factory=factory  # type: ignore[arg-type]
    )
    assert raw.statements[:5] == [
        "SET default_transaction_read_only = on",
        "SHOW default_transaction_read_only",
        "BEGIN READ ONLY",
        "SHOW transaction_read_only",
        "ROLLBACK",
    ]
    assert connection.fetch_all("SELECT 1") == []
    assert raw.statements[-3:] == ["BEGIN READ ONLY", "SELECT 1", "ROLLBACK"]
    connection.close()
    assert raw.closed


def test_connection_fails_closed_when_transaction_is_not_read_only() -> None:
    raw = SettingConnection(transaction="off")

    with pytest.raises(ReadOnlyConnectionError, match="did not confirm"):
        connect_read_only(
            "postgresql://read-only",
            connect_factory=lambda *args, **kwargs: raw,  # type: ignore[arg-type]
        )
    assert raw.closed


def test_capability_discovery_supports_current_pre_010_schema() -> None:
    rows: list[dict[str, object]] = [
        {"table_name": table, "column_name": column}
        for table, columns in _capabilities().columns.items()
        for column in columns
    ]
    database = QueryDouble(all_results=[rows])
    capability = discover_capabilities(database)  # type: ignore[arg-type]
    assert capability.schema_label == "pre-010 / V1"
    assert not capability.supports_v2
    assert not capability.supports_evaluations


def test_capability_discovery_supports_post_010_schema() -> None:
    rows: list[dict[str, object]] = [
        {"table_name": table, "column_name": column}
        for table, columns in _capabilities(v2=True, evaluations=True).columns.items()
        for column in columns
    ]
    database = QueryDouble(all_results=[rows])
    capability = discover_capabilities(database)  # type: ignore[arg-type]
    assert capability.schema_label == "post-010 / V2-capable"
    assert capability.supports_v2
    assert capability.supports_evaluations


def test_empty_data_returns_counts_not_fabricated_rates() -> None:
    database = QueryDouble(one_results=[None, None, None])
    queries = ObservabilityQueries(database, _capabilities())  # type: ignore[arg-type]
    result = queries.overview(DashboardFilters())
    assert result["generations"] == 0
    assert result["average_cost"] is None
    assert result["feedback_total"] == 0
    assert percentile_summary([]).p50 is None


def test_one_row_allows_p50_but_not_tail_percentiles() -> None:
    result = percentile_summary([137.5])
    assert result.n == 1
    assert result.average == result.p50 == 137.5
    assert result.p95 is None
    assert result.p99 is None
    assert "n=1" in result.p95_message()


def test_null_generation_feedback_is_counted_but_never_attributed() -> None:
    database = QueryDouble(
        one_results=[
            {"feedback_total": 5, "feedback_untraceable": 3},
            {"feedback_traceable": 2, "feedback_up": 1, "feedback_down": 1},
        ]
    )
    queries = ObservabilityQueries(database, _capabilities())  # type: ignore[arg-type]
    result = queries.feedback_counts(DashboardFilters(corner="health"))
    assert result == {
        "feedback_total": 5,
        "feedback_untraceable": 3,
        "feedback_traceable": 2,
        "feedback_up": 1,
        "feedback_down": 1,
    }
    historical_sql, historical_params = database.calls[0]
    traceable_sql, traceable_params = database.calls[1]
    assert "generation_id IS NULL" in historical_sql
    assert "t.corner" not in historical_sql
    assert historical_params == ()
    assert "f.generation_id = t.generation_id" in traceable_sql
    assert traceable_params == ("health",)


def test_percentile_and_correlation_sample_thresholds() -> None:
    nineteen = percentile_summary(range(19))
    twenty = percentile_summary(range(20))
    hundred = percentile_summary(range(100))
    assert nineteen.p95 is None
    assert twenty.p95 is not None and twenty.p99 is None
    assert hundred.p99 is not None

    small = correlation_summary((index, index % 2) for index in range(19))
    enough = correlation_summary((index, index * 2) for index in range(20))
    flat = correlation_summary((index, 1) for index in range(20))
    assert small.value is None and small.n == 19
    assert enough.value == pytest.approx(1.0)
    assert flat.value is None and "no variance" in str(flat.reason)


def test_v1_reports_v2_metrics_as_unsupported_not_zero() -> None:
    queries = ObservabilityQueries(QueryDouble(), _capabilities())  # type: ignore[arg-type]
    assert queries.v2_retrieval(DashboardFilters()) is None
    assert queries.v2_latency_samples(DashboardFilters()) == []
    assert queries.operation_breakdown(DashboardFilters()) == []
    assert queries.evaluation_rows(DashboardFilters()) == []
    assert unsupported_v2_message() == "Available for V2 traces only"


def test_all_filter_combinations_are_parameterized_and_version_aware() -> None:
    database = QueryDouble()
    queries = ObservabilityQueries(
        database, _capabilities(v2=True, evaluations=True)  # type: ignore[arg-type]
    )
    filters = DashboardFilters(
        start=NOW,
        end=NOW,
        trace_schema_version="v2",
        corner="health",
        answer_mode="corpus_grounded",
        response_kind="triage",
        prompt_version="health-v2",
        deployment_version="git-sha",
        evaluator_version="prod-eval-v1",
    )
    queries.generation_choices(filters)
    sql, params = database.calls[-1]
    assert "t.trace_schema_version = %s" in sql
    assert "t.deployment_version = %s" in sql
    assert "prod-eval-v1" not in sql
    assert params == (
        NOW,
        NOW,
        "health",
        "corpus_grounded",
        "triage",
        "health-v2",
        "v2",
        "git-sha",
        250,
    )
    assert_read_only_sql(sql)


def test_missing_optional_tables_and_columns_are_graceful() -> None:
    minimal = DashboardCapabilities(
        columns={"generation_traces": frozenset({"generation_id", "created_at"})}
    )
    queries = ObservabilityQueries(QueryDouble(), minimal)  # type: ignore[arg-type]
    assert not minimal.supports_v2
    assert not minimal.supports_evaluations
    assert not minimal.has_feedback_generation_id
    assert queries.feedback_counts(DashboardFilters())["feedback_total"] == 0
    assert queries.distribution("answer_mode", DashboardFilters()) == []
    assert queries.evaluation_rows(DashboardFilters()) == []


def test_generation_inspector_is_the_only_query_that_loads_raw_content() -> None:
    generation_id = uuid4()
    database = QueryDouble(
        all_results=[[{"generation_id": generation_id, "created_at": NOW, "corner": "health"}]],
        one_results=[
            {
                "generation_id": generation_id,
                "query": "private query",
                "response_text": "private answer",
            },
            None,
        ],
    )
    queries = ObservabilityQueries(database, _capabilities())  # type: ignore[arg-type]
    choices = queries.generation_choices(DashboardFilters())
    assert choices[0]["generation_id"] == generation_id
    choices_sql = database.calls[0][0]
    assert "t.query" not in choices_sql
    assert "response_text" not in choices_sql

    detail = queries.generation_detail(generation_id)
    assert detail is not None and detail["query"] == "private query"
    detail_sql, detail_params = database.calls[1]
    assert "t.query" in detail_sql and "t.response_text" in detail_sql
    assert "WHERE t.generation_id = %s" in detail_sql
    assert detail_params == (generation_id,)
    assert all(
        "t.query" not in query and "response_text" not in query
        for query, _ in database.calls[:1]
    )


def test_generation_detail_requires_a_uuid_at_the_python_boundary() -> None:
    annotation = ObservabilityQueries.generation_detail.__annotations__["generation_id"]
    assert annotation == "UUID"
