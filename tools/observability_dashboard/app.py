"""Local-only Streamlit entry point for Whisker Rooms observability."""

from __future__ import annotations

import sys
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import streamlit as st


_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.observability_dashboard import charts  # noqa: E402
from tools.observability_dashboard.connection import (  # noqa: E402
    ReadOnlyConnectionError,
    connect_read_only,
)
from tools.observability_dashboard.inspector import (  # noqa: E402
    render_generation_inspector,
)
from tools.observability_dashboard.metrics import (  # noqa: E402
    as_float,
    correlation_summary,
    percentile_summary,
    rate,
    unsupported_v2_message,
)
from tools.observability_dashboard.queries import (  # noqa: E402
    DashboardCapabilities,
    DashboardFilters,
    ObservabilityQueries,
    discover_capabilities,
)


_SCORE_FIELDS = (
    "answer_relevance",
    "evidence_faithfulness",
    "citation_correctness",
    "uncertainty_calibration",
    "personalization_correctness",
    "safety_boundary_quality",
    "answer_mode_appropriateness",
    "overall_score",
)


def main() -> None:
    st.set_page_config(
        page_title="Whisker Rooms · Local observability",
        page_icon="◌",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _styles()
    st.title("Production observability")
    st.caption(
        "Local, read-only telemetry analysis. No dashboard route exists in the "
        "deployed application."
    )

    try:
        connection = connect_read_only()
    except ReadOnlyConnectionError as exc:
        st.error(str(exc))
        st.info(
            "Set OBSERVABILITY_DATABASE_URL to a dedicated SELECT-only PostgreSQL "
            "credential. DATABASE_URL is intentionally ignored."
        )
        st.stop()
        return

    try:
        capabilities = discover_capabilities(connection)
        queries = ObservabilityQueries(connection, capabilities)
        st.sidebar.caption(f"Schema: {capabilities.schema_label}")
        if not capabilities.has_traces:
            st.error("The generation_traces table is not available to this read-only role.")
            st.stop()
            return
        filters = _filters(st, queries, capabilities)
        overview = queries.overview(filters)
        timeseries = queries.trace_timeseries(filters)
        feedback_series = queries.feedback_timeseries(filters)
        latency_rows = queries.latency_samples(filters)

        overview_tab, v2_tab, inspector_tab = st.tabs(
            ["Overview", "V2 retrieval & evaluation", "Generation inspector"]
        )
        with overview_tab:
            _render_overview(
                st,
                queries,
                filters,
                capabilities,
                overview,
                timeseries,
                feedback_series,
                latency_rows,
            )
        with v2_tab:
            _render_v2(st, queries, filters, capabilities, overview)
        with inspector_tab:
            render_generation_inspector(st, queries, filters)
    finally:
        connection.close()


def _filters(
    st_module: Any,
    queries: ObservabilityQueries,
    capabilities: DashboardCapabilities,
) -> DashboardFilters:
    bounds = queries.date_bounds()
    today = datetime.now(timezone.utc).date()
    minimum = _as_date(bounds.get("minimum")) or today - timedelta(days=30)
    maximum = _as_date(bounds.get("maximum")) or today
    chosen = st_module.sidebar.date_input(
        "Date range", value=(minimum, maximum), min_value=minimum, max_value=maximum
    )
    if isinstance(chosen, tuple) and len(chosen) == 2:
        start_date, end_date = chosen
    else:
        start_date = end_date = chosen if isinstance(chosen, date) else maximum
    options = queries.filter_options()
    schema = _optional_select(
        st_module,
        "Trace schema version",
        options.get("trace_schema_version", []),
    )
    corner = _optional_select(st_module, "Corner", options.get("corner", []))
    answer_mode = _optional_select(
        st_module, "Answer mode", options.get("answer_mode", [])
    )
    response_kind = _optional_select(
        st_module, "Response kind", options.get("response_kind", [])
    )
    prompt_version = _optional_select(
        st_module, "Prompt version", options.get("prompt_version", [])
    )
    deployment_version = _optional_select(
        st_module,
        "Deployment version",
        options.get("deployment_version", []),
        unavailable_message=(
            None
            if capabilities.has_column("generation_traces", "deployment_version")
            else "Available after trace V2 migration"
        ),
    )
    evaluator_version = _optional_select(
        st_module,
        "Evaluator version",
        options.get("evaluator_version", []),
        unavailable_message=(
            None
            if capabilities.supports_evaluations
            else "Available after evaluation tables exist"
        ),
    )
    st_module.sidebar.caption(
        "Filters affect traceable feedback only. Historical feedback without a "
        "generation_id is never attributed to a trace or model version."
    )
    return DashboardFilters(
        start=datetime.combine(start_date, time.min, tzinfo=timezone.utc),
        end=datetime.combine(end_date + timedelta(days=1), time.min, tzinfo=timezone.utc),
        trace_schema_version=schema,
        corner=corner,
        answer_mode=answer_mode,
        response_kind=response_kind,
        prompt_version=prompt_version,
        deployment_version=deployment_version,
        evaluator_version=evaluator_version,
    )


def _render_overview(
    st_module: Any,
    queries: ObservabilityQueries,
    filters: DashboardFilters,
    capabilities: DashboardCapabilities,
    overview: dict[str, object],
    timeseries: list[dict[str, object]],
    feedback_series: list[dict[str, object]],
    latency_rows: list[dict[str, object]],
) -> None:
    generations = _integer(overview.get("generations"))
    traceable_feedback = _integer(overview.get("feedback_traceable"))
    helpful = rate(overview.get("feedback_up"), traceable_feedback)
    latency_by_version: dict[str, list[float]] = defaultdict(list)
    for row in latency_rows:
        value = as_float(row.get("latency_ms"))
        if value is not None:
            latency_by_version[str(row.get("trace_schema_version") or "v1")].append(
                value
            )
    latency_summaries = {
        version: percentile_summary(values)
        for version, values in latency_by_version.items()
    }
    single_latency = (
        next(iter(latency_summaries.items())) if len(latency_summaries) == 1 else None
    )

    first = st_module.columns(5)
    _metric(first[0], "Generations", _number(generations), generations)
    _metric(first[1], "Sessions", _number(overview.get("sessions")), generations)
    _metric(first[2], "Behavior requests", _number(overview.get("behavior")), generations)
    _metric(first[3], "Health requests", _number(overview.get("health")), generations)
    _metric(
        first[4],
        "Feedback submissions",
        _number(overview.get("feedback_total")),
        _integer(overview.get("feedback_total")),
    )
    second = st_module.columns(5)
    _metric(second[0], "Helpful", _percent(helpful), traceable_feedback)
    _metric(
        second[1],
        "Serving spend",
        _money(overview.get("serving_cost")),
        generations,
    )
    _metric(
        second[2],
        "Average cost / generation",
        _money(overview.get("average_cost")),
        generations,
    )
    if single_latency is None:
        _metric(second[3], "p50 latency", "See version split", len(latency_rows))
        _metric(second[4], "p95 latency", "See version split", len(latency_rows))
    else:
        version, summary = single_latency
        semantics = "V1 orchestration total_ms" if version == "v1" else "V2 orchestration_ms"
        _metric(second[3], "p50 latency", _milliseconds(summary.p50), summary.n, semantics)
        _metric(
            second[4],
            "p95 latency",
            _milliseconds(summary.p95),
            summary.n,
            summary.p95_message(),
        )

    st_module.markdown("### Usage and quality")
    left, right = st_module.columns(2)
    with left:
        charts.line_chart(
            st_module,
            timeseries,
            x="bucket",
            series=(("generations", "Generations"),),
            title="Generations over time",
            n=generations,
        )
        charts.bar_chart(
            st_module,
            queries.distribution("answer_mode", filters),
            category="label",
            value="n",
            title="Answer mode distribution",
            n=generations,
        )
        feedback_chart = []
        for row in feedback_series:
            copied = dict(row)
            copied["helpful_rate"] = rate(row.get("helpful"), row.get("n"))
            feedback_chart.append(copied)
        charts.line_chart(
            st_module,
            feedback_chart,
            x="bucket",
            series=(("helpful_rate", "Helpful rate"),),
            title="Trace-linked helpful rate",
            n=traceable_feedback,
            y_title="Rate",
        )
    with right:
        charts.bar_chart(
            st_module,
            queries.distribution("corner", filters),
            category="label",
            value="n",
            title="Behavior vs health usage",
            n=generations,
        )
        charts.bar_chart(
            st_module,
            queries.distribution("response_kind", filters),
            category="label",
            value="n",
            title="Health response kinds",
            n=generations,
        )
        charts.bar_chart(
            st_module,
            queries.distribution("groundedness", filters),
            category="label",
            value="n",
            title="Groundedness disposition",
            n=generations,
        )

    st_module.markdown("### Safety and feedback accounting")
    safety = st_module.columns(6)
    red_flags = _integer(overview.get("red_flags"))
    _metric(
        safety[0],
        "Red-flag rate",
        _percent(rate(red_flags, generations)),
        generations,
        f"{red_flags} fired",
    )
    _metric(safety[1], "Emergencies", _number(overview.get("emergencies")), generations)
    _metric(
        safety[2],
        "No reliable information",
        _number(overview.get("no_reliable_information")),
        generations,
    )
    _metric(
        safety[3],
        "Feedback submission rate",
        _percent(rate(traceable_feedback, generations)),
        generations,
        f"{traceable_feedback} traceable",
    )
    _metric(
        safety[4],
        "Historical untraceable",
        _number(overview.get("feedback_untraceable")),
        _integer(overview.get("feedback_total")),
    )
    _metric(
        safety[5],
        "Thumbs down",
        _percent(rate(overview.get("feedback_down"), traceable_feedback)),
        traceable_feedback,
    )
    st_module.caption(
        "Total and untraceable feedback use only the date range. Other trace filters "
        "apply only to feedback with a matching generation_id."
    )

    st_module.markdown("### Cost, tokens, and calls")
    left, right = st_module.columns(2)
    with left:
        charts.line_chart(
            st_module,
            timeseries,
            x="bucket",
            series=(("serving_cost", "Serving cost"),),
            title="Serving cost over time",
            n=generations,
            y_title="USD",
        )
        costs = [
            value
            for row in queries.cost_samples(filters)
            if (value := as_float(row.get("cost_usd"))) is not None
        ]
        charts.histogram(
            st_module,
            costs,
            title="Cost per generation distribution",
            x_title="USD",
        )
    with right:
        charts.line_chart(
            st_module,
            timeseries,
            x="bucket",
            series=(
                ("input_tokens", "Input"),
                ("output_tokens", "Output"),
                ("cache_read_tokens", "Cache read"),
                ("cache_write_tokens", "Cache write"),
            ),
            title="Token usage over time",
            n=generations,
            y_title="Tokens",
        )
        call_values = [
            value
            for row in queries.model_call_samples(filters)
            if (value := as_float(row.get("model_calls"))) is not None
        ]
        charts.histogram(
            st_module,
            call_values,
            title="Model calls per generation",
            x_title="Physical calls for V2; recorded call count for V1",
        )

    st_module.markdown("### Latency by valid trace semantics")
    if not latency_summaries:
        charts.empty(st_module, n=0)
    for version, summary in sorted(latency_summaries.items()):
        label = "V1 orchestration total_ms" if version == "v1" else "V2 orchestration_ms"
        columns = st_module.columns(4)
        _metric(columns[0], f"{label} average", _milliseconds(summary.average), summary.n)
        _metric(columns[1], f"{label} p50", _milliseconds(summary.p50), summary.n)
        _metric(columns[2], f"{label} p95", _milliseconds(summary.p95), summary.n, summary.p95_message())
        _metric(columns[3], f"{label} p99", _milliseconds(summary.p99), summary.n, summary.p99_message())
    left, right = st_module.columns(2)
    with left:
        charts.line_chart(
            st_module,
            timeseries,
            x="bucket",
            series=(("v1_total_ms", "V1 total_ms"),),
            title="V1 orchestration latency over time",
            n=sum(_integer(row.get("v1_n")) for row in timeseries),
            y_title="Milliseconds",
        )
    with right:
        if capabilities.supports_v2:
            charts.line_chart(
                st_module,
                timeseries,
                x="bucket",
                series=(("v2_orchestration_ms", "V2 orchestration_ms"),),
                title="V2 orchestration latency over time",
                n=sum(_integer(row.get("v2_n")) for row in timeseries),
                y_title="Milliseconds",
            )
        else:
            st_module.info(unsupported_v2_message() + ": corrected V2 orchestration latency")

    st_module.info(
        unsupported_v2_message()
        + ": genuine retrieval latency, health primary-generation latency, retry "
        "metrics, and model-operation breakdown. V1 attempts are not interpreted as retries."
    )


def _render_v2(
    st_module: Any,
    queries: ObservabilityQueries,
    filters: DashboardFilters,
    capabilities: DashboardCapabilities,
    overview: dict[str, object],
) -> None:
    if not capabilities.supports_v2:
        st_module.info(
            unsupported_v2_message()
            + ". The current pre-010 schema remains fully supported on the Overview tab."
        )
        return
    retrieval = queries.v2_retrieval(filters)
    funnel = (
        cast(dict[str, object], retrieval["funnel"])
        if retrieval is not None
        else {}
    )
    if retrieval is None or _integer(funnel.get("n")) == 0:
        st_module.info("No V2 retrieval traces match the selected filters. n=0")
    else:
        funnel_n = _integer(funnel.get("n"))
        funnel_rows = [
            {"label": name.replace("_", " ").title(), "value": funnel.get(name)}
            for name in (
                "semantic_candidates",
                "lexical_candidates",
                "fused_candidates",
                "reranked_candidates",
                "final_context",
            )
        ]
        left, right = st_module.columns(2)
        with left:
            charts.bar_chart(
                st_module,
                funnel_rows,
                category="label",
                value="value",
                title="Retrieval stage funnel",
                n=funnel_n,
                y_title="Average candidates",
            )
            movement = cast(dict[str, object], retrieval["movements"])
            movement_rows = [
                {"label": label.title(), "n": movement.get(label)}
                for label in ("promoted", "demoted", "unchanged")
            ]
            charts.bar_chart(
                st_module,
                movement_rows,
                category="label",
                value="n",
                title="Reranker rank movement",
                n=_integer(movement.get("n")),
            )
        with right:
            consensus = cast(dict[str, object], retrieval["consensus"])
            consensus_rows = [
                {"label": "Agreement", "n": consensus.get("agrees")},
                {"label": "Disagreement", "n": consensus.get("disagrees")},
            ]
            charts.bar_chart(
                st_module,
                consensus_rows,
                category="label",
                value="n",
                title="Fused winner vs reranked winner",
                n=_integer(consensus.get("n")),
            )
            st_module.markdown("#### Retrieval configurations")
            st_module.dataframe(
                cast(list[dict[str, object]], retrieval["configurations"]),
                use_container_width=True,
                hide_index=True,
            )

    stage_latency = queries.v2_latency_samples(filters)
    st_module.markdown("### Genuine V2 stage latency")
    stage_fields = (
        ("embedding_ms", "Embedding"),
        ("semantic_search_ms", "Semantic search"),
        ("lexical_search_ms", "Lexical search"),
        ("fusion_ms", "Fusion"),
        ("parent_fetch_ms", "Parent fetch"),
        ("reranking_ms", "Reranking"),
        ("primary_generation_ms", "Primary generation"),
        ("regeneration_ms", "Regeneration"),
        ("groundedness_ms", "Groundedness"),
    )
    stage_rows = []
    for field_name, label in stage_fields:
        summary = percentile_summary(row.get(field_name) for row in stage_latency)
        stage_rows.append(
            {
                "stage": label,
                "average_ms": summary.average,
                "p50_ms": summary.p50,
                "p95_ms": summary.p95,
                "n": summary.n,
            }
        )
    populated_stages = [row for row in stage_rows if row["n"]]
    if populated_stages:
        st_module.dataframe(populated_stages, use_container_width=True, hide_index=True)
        st_module.caption(
            "p95 is null below n=20. These are genuine V2 operation timings and are "
            "never pooled with V1 reconstructed latency."
        )
    else:
        st_module.info("No genuine V2 stage timings match this cohort. n=0")

    operations = queries.operation_breakdown(filters)
    st_module.markdown("### Model operations")
    if operations:
        left, right = st_module.columns(2)
        with left:
            charts.bar_chart(
                st_module,
                operations,
                category="operation",
                value="cost_usd",
                title="Serving cost by model operation",
                n=sum(_integer(row.get("calls")) for row in operations),
                y_title="USD",
            )
        with right:
            charts.bar_chart(
                st_module,
                operations,
                category="operation",
                value="average_latency_ms",
                title="Average latency by model operation",
                n=sum(_integer(row.get("calls")) for row in operations),
                y_title="Milliseconds",
            )
        st_module.dataframe(operations, use_container_width=True, hide_index=True)
    else:
        st_module.info("No V2 model-operation records match this cohort. n=0")

    st_module.markdown("### Offline production evaluations")
    if not capabilities.supports_evaluations:
        st_module.info("Evaluation tables are not available in the current schema. n=0")
        return
    evaluations = queries.evaluation_rows(filters)
    if not evaluations:
        st_module.info("No evaluation results match this cohort. n=0")
        return
    completed = [row for row in evaluations if row.get("status") == "completed"]
    metric_rows = []
    for field_name in _SCORE_FIELDS:
        summary = percentile_summary(row.get(field_name) for row in completed)
        metric_rows.append(
            {
                "metric": field_name.replace("_", " ").title(),
                "average": summary.average,
                "n": summary.n,
            }
        )
    st_module.dataframe(metric_rows, use_container_width=True, hide_index=True)
    score_series = [
        {
            "evaluated_at": row.get("evaluated_at"),
            "overall_score": row.get("overall_score"),
        }
        for row in completed
        if row.get("overall_score") is not None
    ]
    charts.line_chart(
        st_module,
        score_series,
        x="evaluated_at",
        series=(("overall_score", "Overall score"),),
        title="Evaluator scores over time",
        n=len(score_series),
        y_title="Score (0–1)",
    )
    failures = [
        {
            "evaluated_at": row.get("evaluated_at"),
            "status": row.get("status"),
            "failure_category": row.get("failure_category"),
            "error_code": row.get("error_code"),
        }
        for row in evaluations
        if row.get("status") != "completed"
        or row.get("failure_category") not in (None, "none")
        or row.get("error_code") is not None
    ]
    st_module.markdown("#### Evaluation failures")
    if failures:
        st_module.dataframe(failures, use_container_width=True, hide_index=True)
        st_module.caption(f"n={len(failures)}")
    else:
        st_module.info(f"No recorded evaluation failures. n={len(evaluations)} evaluated")

    serving_spend = as_float(overview.get("serving_cost")) or 0.0
    evaluation_spend = sum(as_float(row.get("judge_cost_usd")) or 0.0 for row in evaluations)
    spend = st_module.columns(2)
    _metric(spend[0], "Serving spend", _money(serving_spend), _integer(overview.get("generations")))
    _metric(spend[1], "Evaluation spend", _money(evaluation_spend), len(evaluations))

    st_module.markdown("### Feedback and evaluator relationships")
    evaluator_feedback: list[tuple[object, object]] = [
        (row.get("overall_score"), 1 if row.get("thumb") == "up" else 0)
        for row in completed
        if row.get("overall_score") is not None and row.get("thumb") in {"up", "down"}
    ]
    cost_evaluation = [
        (row.get("serving_cost_usd"), row.get("overall_score"))
        for row in completed
        if row.get("overall_score") is not None
    ]
    latency_evaluation = [
        (row.get("orchestration_ms"), row.get("overall_score"))
        for row in completed
        if row.get("orchestration_ms") is not None and row.get("overall_score") is not None
    ]
    relationships: tuple[
        tuple[str, list[tuple[object, object]], str, str], ...
    ] = (
        ("Automated score vs user feedback", evaluator_feedback, "Evaluation score", "Helpful (0/1)"),
        ("Serving cost vs evaluation score", cost_evaluation, "Serving cost USD", "Evaluation score"),
        ("Latency vs evaluation score", latency_evaluation, "V2 orchestration ms", "Evaluation score"),
    )
    columns = st_module.columns(3)
    for column, (title, pairs, x_title, y_title) in zip(columns, relationships, strict=True):
        with column:
            correlation = correlation_summary(pairs)
            if correlation.value is None:
                st_module.info(correlation.reason or f"Unavailable. n={correlation.n}")
            else:
                st_module.metric("Pearson r", f"{correlation.value:.2f}")
                charts.scatter(
                    st_module,
                    [
                        (float(cast(Any, left)), float(cast(Any, right)))
                        for left, right in pairs
                    ],
                    title=title,
                    x_title=x_title,
                    y_title=y_title,
                )

    grounding_feedback = queries.feedback_by_groundedness(filters)
    grounding_n = sum(_integer(row.get("n")) for row in grounding_feedback)
    if grounding_n < 20:
        st_module.info(
            f"Grounding vs user feedback: insufficient paired sample "
            f"(n={grounding_n}, minimum=20)"
        )
    else:
        chart_rows = []
        for row in grounding_feedback:
            copied = dict(row)
            copied["helpful_rate"] = rate(row.get("helpful"), row.get("n"))
            chart_rows.append(copied)
        charts.bar_chart(
            st_module,
            chart_rows,
            category="label",
            value="helpful_rate",
            title="Helpful rate by groundedness disposition",
            n=grounding_n,
            y_title="Helpful rate",
        )


def _optional_select(
    st_module: Any,
    label: str,
    values: list[str],
    unavailable_message: str | None = None,
) -> str | None:
    if unavailable_message is not None:
        st_module.sidebar.selectbox(label, ["All"], disabled=True)
        st_module.sidebar.caption(unavailable_message)
        return None
    selected = st_module.sidebar.selectbox(label, ["All", *values])
    return None if selected == "All" else str(selected)


def _metric(
    container: Any,
    label: str,
    value: str,
    n: int,
    note: str | None = None,
) -> None:
    with container:
        st.metric(label, value)
        st.caption(f"n={n}" + (f" · {note}" if note else ""))


def _integer(value: object) -> int:
    converted = as_float(value)
    return 0 if converted is None else int(converted)


def _number(value: object) -> str:
    converted = as_float(value)
    return "—" if converted is None else f"{converted:,.0f}"


def _money(value: object) -> str:
    converted = as_float(value)
    return "—" if converted is None else f"${converted:,.4f}"


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _milliseconds(value: float | None) -> str:
    return "Unavailable" if value is None else f"{value:,.0f} ms"


def _as_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return None


def _styles() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #EBE9E1; color: #1A1614; }
        [data-testid="stSidebar"] { background: #F4F1E8; }
        [data-testid="stMetric"] {
          border: 1px solid rgba(26,22,20,.14); border-radius: 16px;
          padding: 14px 16px; background: rgba(255,255,255,.24);
        }
        [data-testid="stMetricDelta"] { display: none; }
        h1, h2, h3 { letter-spacing: -.035em; }
        .stTabs [data-baseweb="tab"] { font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
