"""Pure, sample-size-aware dashboard calculations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Iterable, Sequence
from typing import Any, cast


@dataclass(frozen=True)
class PercentileSummary:
    average: float | None
    p50: float | None
    p95: float | None
    p99: float | None
    n: int

    def p95_message(self) -> str:
        if self.p95 is not None:
            return f"p95 available (n={self.n})"
        return f"Insufficient sample for p95 (n={self.n}, minimum=20)"

    def p99_message(self) -> str:
        if self.p99 is not None:
            return f"p99 available (n={self.n})"
        return f"Insufficient sample for p99 (n={self.n}, minimum=100)"


@dataclass(frozen=True)
class CorrelationSummary:
    value: float | None
    n: int
    reason: str | None


def percentile_summary(values: Iterable[object]) -> PercentileSummary:
    ordered = sorted(
        value
        for item in values
        if (value := as_float(item)) is not None and math.isfinite(value)
    )
    n = len(ordered)
    return PercentileSummary(
        average=(sum(ordered) / n if n else None),
        p50=_percentile(ordered, 0.50),
        p95=_percentile(ordered, 0.95) if n >= 20 else None,
        p99=_percentile(ordered, 0.99) if n >= 100 else None,
        n=n,
    )


def correlation_summary(
    pairs: Iterable[tuple[object, object]],
) -> CorrelationSummary:
    usable = [
        (left, right)
        for raw_left, raw_right in pairs
        if (left := as_float(raw_left)) is not None
        and (right := as_float(raw_right)) is not None
        and math.isfinite(left)
        and math.isfinite(right)
    ]
    n = len(usable)
    if n < 20:
        return CorrelationSummary(
            value=None,
            n=n,
            reason=f"Insufficient paired sample (n={n}, minimum=20)",
        )
    xs = [item[0] for item in usable]
    ys = [item[1] for item in usable]
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in usable)
    denominator = math.sqrt(
        sum((x - x_mean) ** 2 for x in xs)
        * sum((y - y_mean) ** 2 for y in ys)
    )
    if denominator == 0:
        return CorrelationSummary(
            value=None,
            n=n,
            reason="Correlation is undefined because one measure has no variance.",
        )
    return CorrelationSummary(value=numerator / denominator, n=n, reason=None)


def rate(numerator: object, denominator: object) -> float | None:
    top = as_float(numerator)
    bottom = as_float(denominator)
    if top is None or bottom is None or bottom <= 0:
        return None
    return top / bottom


def as_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, str)):
        try:
            return float(value)
        except ValueError:
            return None
    try:
        return float(cast(Any, value))  # Decimal and numeric database wrappers
    except (TypeError, ValueError):
        return None


def unsupported_v2_message() -> str:
    return "Available for V2 traces only"


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight
