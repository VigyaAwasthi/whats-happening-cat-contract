"""Small Plotly renderers for the local Streamlit dashboard."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


_COLORS = ("#E43D12", "#D6536D", "#EFB11D", "#5F72B8", "#1A1614")


def line_chart(
    st: Any,
    rows: Sequence[dict[str, object]],
    *,
    x: str,
    series: Sequence[tuple[str, str]],
    title: str,
    n: int,
    y_title: str = "",
) -> None:
    if not rows or not any(row.get(field) is not None for field, _ in series for row in rows):
        empty(st, n=n)
        return
    import plotly.graph_objects as go

    figure = go.Figure()
    for index, (field, label) in enumerate(series):
        figure.add_trace(
            go.Scatter(
                x=[row.get(x) for row in rows],
                y=[row.get(field) for row in rows],
                mode="lines+markers",
                name=label,
                line={"color": _COLORS[index % len(_COLORS)], "width": 3},
            )
        )
    _finish(figure, title=title, y_title=y_title)
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})
    st.caption(f"n={n}")


def bar_chart(
    st: Any,
    rows: Sequence[dict[str, object]],
    *,
    category: str,
    value: str,
    title: str,
    n: int,
    y_title: str = "",
) -> None:
    if not rows:
        empty(st, n=n)
        return
    import plotly.graph_objects as go

    figure = go.Figure(
        go.Bar(
            x=[row.get(category) for row in rows],
            y=[row.get(value) for row in rows],
            marker_color=[_COLORS[index % len(_COLORS)] for index in range(len(rows))],
            text=[row.get(value) for row in rows],
            textposition="auto",
        )
    )
    _finish(figure, title=title, y_title=y_title)
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})
    st.caption(f"n={n}")


def histogram(
    st: Any,
    values: Sequence[float],
    *,
    title: str,
    x_title: str,
) -> None:
    if not values:
        empty(st, n=0)
        return
    import plotly.graph_objects as go

    figure = go.Figure(
        go.Histogram(x=list(values), marker_color=_COLORS[0], opacity=0.88)
    )
    _finish(figure, title=title, x_title=x_title, y_title="Generations")
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})
    st.caption(f"n={len(values)}")


def scatter(
    st: Any,
    pairs: Sequence[tuple[float, float]],
    *,
    title: str,
    x_title: str,
    y_title: str,
) -> None:
    if not pairs:
        empty(st, n=0)
        return
    import plotly.graph_objects as go

    figure = go.Figure(
        go.Scatter(
            x=[item[0] for item in pairs],
            y=[item[1] for item in pairs],
            mode="markers",
            marker={"color": _COLORS[1], "size": 9, "opacity": 0.72},
        )
    )
    _finish(figure, title=title, x_title=x_title, y_title=y_title)
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})
    st.caption(f"n={len(pairs)} paired observations")


def empty(st: Any, *, n: int, message: str = "No data in this cohort.") -> None:
    st.info(f"{message} n={n}")


def _finish(
    figure: Any,
    *,
    title: str,
    x_title: str = "",
    y_title: str = "",
) -> None:
    figure.update_layout(
        title={"text": title, "font": {"size": 18}},
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=330,
        margin={"l": 24, "r": 18, "t": 54, "b": 28},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, system-ui, sans-serif", "color": "#1A1614"},
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    figure.update_xaxes(gridcolor="rgba(26,22,20,.08)", zeroline=False)
    figure.update_yaxes(gridcolor="rgba(26,22,20,.08)", zeroline=False)
