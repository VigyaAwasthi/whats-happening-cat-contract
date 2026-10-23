"""Opt-in single-generation inspector; raw content is never cached or listed."""

from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from tools.observability_dashboard.queries import (
    DashboardFilters,
    ObservabilityQueries,
)


def render_generation_inspector(
    st: Any, queries: ObservabilityQueries, filters: DashboardFilters
) -> None:
    st.subheader("Generation inspector")
    st.caption(
        "The list contains identifiers, timestamps, and corners only. Raw query and "
        "response text is fetched after you choose one generation and is never cached."
    )
    choices = queries.generation_choices(filters)
    labels = {
        str(row["generation_id"]): (
            f"{row['created_at']} · {row['corner']} · {row['generation_id']}"
        )
        for row in choices
    }
    selected = st.selectbox(
        "Generation",
        options=list(labels),
        index=None,
        format_func=lambda value: labels[value],
        placeholder="Select a generation ID",
    )
    if selected is None:
        st.info(f"Select one generation to inspect raw content. n={len(choices)} available")
        return
    detail = queries.generation_detail(UUID(selected))
    if detail is None:
        st.warning("That generation is no longer available, possibly due to retention.")
        return

    columns = st.columns(4)
    columns[0].metric("Timestamp", _short(detail.get("created_at")))
    columns[1].metric("Corner", _short(detail.get("corner")))
    columns[2].metric(
        "Answer",
        _short(detail.get("answer_mode") or detail.get("response_kind") or "—"),
    )
    columns[3].metric("Grounding", _short(detail.get("groundedness")))

    st.markdown("#### Query")
    st.code(str(detail.get("query") or ""), language=None, wrap_lines=True)
    st.markdown("#### Response")
    st.code(str(detail.get("response_text") or ""), language=None, wrap_lines=True)

    left, right = st.columns(2)
    with left:
        st.markdown("#### Safety and disposition")
        st.json(
            _json_ready(
                {
                    "answer_mode": detail.get("answer_mode"),
                    "response_kind": detail.get("response_kind"),
                    "outcome_reason": detail.get("outcome_reason"),
                    "groundedness": detail.get("groundedness"),
                    "red_flag_fired": detail.get("red_flag_fired"),
                    "red_flag_rules": detail.get("red_flag_rules"),
                    "canned_response_id": detail.get("canned_response_id"),
                    "prompt_version": detail.get("prompt_version"),
                }
            )
        )
    with right:
        st.markdown("#### Usage and cost")
        st.json(
            _json_ready(
                {
                    "model_call_count": detail.get("model_call_count"),
                    "input_tokens": detail.get("total_input_tokens"),
                    "output_tokens": detail.get("total_output_tokens"),
                    "cache_read_tokens": detail.get("cache_read_tokens"),
                    "cache_write_tokens": detail.get("cache_write_tokens"),
                    "cost_usd": detail.get("cost_usd"),
                    "latency": detail.get("latency"),
                }
            )
        )

    with st.expander("Model calls", expanded=False):
        st.json(_json_ready(detail.get("model_calls") or []))
    with st.expander("Feedback", expanded=False):
        st.json(_json_ready(detail.get("feedback")))

    if detail.get("trace_schema_version") == "v2":
        with st.expander("V2 retrieval stages and consensus", expanded=False):
            st.json(
                _json_ready(
                    {
                        "retrieval": detail.get("retrieval"),
                        "consensus": detail.get("consensus"),
                        "retrieval_configuration": detail.get(
                            "retrieval_configuration"
                        ),
                    }
                )
            )
        with st.expander("V2 response and evaluation context", expanded=False):
            st.json(
                _json_ready(
                    {
                        "response_payload": detail.get("response_payload"),
                        "evaluation_context": detail.get("evaluation_context"),
                    }
                )
            )
        with st.expander("Evaluation results", expanded=False):
            st.json(_json_ready(detail.get("evaluations") or []))
    else:
        st.info("Retrieval stages and evaluation context are available for V2 traces only.")


def _short(value: object) -> str:
    if value is None:
        return "—"
    text = str(value)
    return text if len(text) <= 22 else text[:19] + "…"


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, (datetime, date, UUID, Decimal)):
        return str(value)
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)
