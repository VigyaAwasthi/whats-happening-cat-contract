"""Persistence for generation traces.

The governing rule, from the hard requirements: **writing a trace must never
fail a user request.** Every public method here is safe to call and swallows its
own failures after logging. Callers do not need a try/except, and must not gate
the response on the result.
"""

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol
from uuid import UUID

from app.db import Database
from app.schemas.trace import GenerationTrace

logger = logging.getLogger(__name__)
_pending_trace_writes: dict[UUID, asyncio.Task[bool]] = {}


async def write_trace_safely(
    repository: "TraceRepository", trace: GenerationTrace
) -> bool:
    """Persist a trace under the guarantee that nothing here can fail a request.

    `PostgresTraceRepository.write` already swallows its own errors, but that is
    one implementation's promise. This wrapper makes the guarantee structural:
    whatever repository is installed — a future backend, a test double, a
    misbehaving stub — a raise here cannot escape into the answer path. The call
    sites in both orchestrators go through this, never through `write` directly.
    """
    try:
        return await repository.write(trace)
    except Exception:
        logger.exception(
            "generation trace write raised; answer unaffected generation_id=%s",
            trace.generation_id,
        )
        return False


def dispatch_trace_write(repository: "TraceRepository", trace: GenerationTrace) -> None:
    """Start best-effort persistence without holding the user response open.

    The exact in-memory development repository is synchronous-in-effect and is
    populated immediately so local exports/tests remain deterministic. Durable
    and custom repositories run in a supervised background task whose failure
    is contained by ``write_trace_safely``.
    """

    if type(repository) is InMemoryTraceRepository:
        repository.traces[trace.generation_id] = trace
        return
    try:
        task = asyncio.create_task(write_trace_safely(repository, trace))
        _pending_trace_writes[trace.generation_id] = task
        task.add_done_callback(
            lambda completed: _pending_trace_writes.pop(trace.generation_id, None)
        )
    except Exception:
        logger.exception(
            "generation trace dispatch failed; answer unaffected generation_id=%s",
            trace.generation_id,
        )


def dispatch_request_timing(
    repository: "TraceRepository", generation_id: UUID, milliseconds: float
) -> None:
    """Persist HTTP-layer server time after response construction, never inline."""

    if type(repository) is InMemoryTraceRepository:
        trace = repository.traces.get(generation_id)
        if trace is not None:
            repository.traces[generation_id] = trace.model_copy(
                update={
                    "latency": trace.latency.model_copy(
                        update={"request_total_ms": max(0.0, milliseconds)}
                    )
                }
            )
        return

    async def persist_after_trace() -> None:
        pending = _pending_trace_writes.get(generation_id)
        if pending is not None:
            await pending
        try:
            await repository.record_request_total(generation_id, milliseconds)
        except Exception:
            logger.debug(
                "request timing persistence unavailable generation_id=%s",
                generation_id,
                exc_info=True,
            )

    try:
        asyncio.create_task(persist_after_trace())
    except Exception:
        logger.debug("request timing dispatch unavailable", exc_info=True)


class TraceRepository(Protocol):
    """Stores generation traces without ever propagating a failure."""

    async def write(self, trace: GenerationTrace) -> bool:
        """Persist one trace. Returns success; never raises."""
        ...

    async def get(self, generation_id: UUID) -> GenerationTrace | None:
        """Read one trace back, or None."""
        ...

    async def for_cats(self, cat_ids: list[UUID]) -> list[GenerationTrace]:
        """Every trace for the given cats, for account export."""
        ...

    async def prune(self, older_than_days: int) -> int:
        """Delete traces past the retention window; returns rows removed."""
        ...

    async def record_request_total(
        self, generation_id: UUID, milliseconds: float
    ) -> None:
        """Best-effort HTTP-layer timing update after response construction."""
        ...


class InMemoryTraceRepository:
    """Development and test store with the same never-raises contract."""

    def __init__(self) -> None:
        self.traces: dict[UUID, GenerationTrace] = {}

    async def write(self, trace: GenerationTrace) -> bool:
        self.traces[trace.generation_id] = trace
        return True

    async def get(self, generation_id: UUID) -> GenerationTrace | None:
        return self.traces.get(generation_id)

    async def for_cats(self, cat_ids: list[UUID]) -> list[GenerationTrace]:
        wanted = set(cat_ids)
        return sorted(
            (trace for trace in self.traces.values() if trace.cat_id in wanted),
            key=lambda trace: trace.created_at,
        )

    async def prune(self, older_than_days: int) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        stale = [
            generation_id
            for generation_id, trace in self.traces.items()
            if trace.created_at < cutoff
        ]
        for generation_id in stale:
            del self.traces[generation_id]
        return len(stale)

    async def record_request_total(
        self, generation_id: UUID, milliseconds: float
    ) -> None:
        trace = self.traces.get(generation_id)
        if trace is not None:
            self.traces[generation_id] = trace.model_copy(
                update={
                    "latency": trace.latency.model_copy(
                        update={"request_total_ms": max(0.0, milliseconds)}
                    )
                }
            )


class PostgresTraceRepository:
    """Durable trace storage. Failures are logged and swallowed, by contract."""

    def __init__(self, database: Database) -> None:
        self._database = database

    async def write(self, trace: GenerationTrace) -> bool:
        started = time.perf_counter()
        try:
            await self._database.execute(
                """
                INSERT INTO generation_traces (
                    generation_id, cat_id, session_id, corner, created_at,
                    trace_schema_version, deployment_version,
                    query, response_text, retrieval, consensus,
                    response_payload, evaluation_context, retrieval_configuration,
                    answer_mode, response_kind, model_calls, prompt_version,
                    outcome_reason,
                    model_call_count, total_input_tokens, total_output_tokens,
                    cache_read_tokens, cache_write_tokens, cost_usd, latency,
                    groundedness, red_flag_fired, red_flag_rules, canned_response_id
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s,
                    %s, %s, %s::jsonb, %s::jsonb,
                    %s::jsonb, %s::jsonb, %s::jsonb,
                    %s, %s, %s::jsonb, %s,
                    %s,
                    %s, %s, %s,
                    %s, %s, %s, %s::jsonb,
                    %s, %s, %s::jsonb, %s
                )
                ON CONFLICT (generation_id) DO NOTHING
                """,
                (
                    trace.generation_id,
                    trace.cat_id,
                    trace.session_id,
                    trace.corner.value,
                    trace.created_at,
                    trace.trace_schema_version.value,
                    trace.deployment_version,
                    trace.query,
                    trace.response_text,
                    json.dumps([row.model_dump(mode="json") for row in trace.retrieval]),
                    json.dumps(trace.consensus.model_dump(mode="json")),
                    (
                        None
                        if trace.response_payload is None
                        else json.dumps(trace.response_payload)
                    ),
                    (
                        None
                        if trace.evaluation_context is None
                        else trace.evaluation_context.model_dump_json()
                    ),
                    (
                        None
                        if trace.retrieval_configuration is None
                        else trace.retrieval_configuration.model_dump_json()
                    ),
                    trace.answer_mode,
                    trace.response_kind,
                    json.dumps([call.model_dump(mode="json") for call in trace.model_calls]),
                    trace.prompt_version,
                    trace.outcome_reason,
                    trace.model_call_count,
                    trace.total_input_tokens,
                    trace.total_output_tokens,
                    trace.cache_read_tokens,
                    trace.cache_write_tokens,
                    trace.cost_usd,
                    json.dumps(trace.latency.model_dump(mode="json")),
                    trace.groundedness.value,
                    trace.red_flag_fired,
                    json.dumps(trace.red_flag_rules),
                    trace.canned_response_id,
                ),
            )
            persistence_ms = (time.perf_counter() - started) * 1000
            try:
                await self._database.execute(
                    """
                    UPDATE generation_traces
                    SET latency = jsonb_set(
                        latency, '{trace_persistence_ms}', to_jsonb(%s::numeric), true
                    )
                    WHERE generation_id = %s
                    """,
                    (persistence_ms, trace.generation_id),
                )
            except Exception:
                logger.debug(
                    "trace persistence timing update unavailable generation_id=%s",
                    trace.generation_id,
                    exc_info=True,
                )
            logger.info(
                "generation_trace_persisted generation_id=%s latency_ms=%.1f",
                trace.generation_id,
                persistence_ms,
            )
            return True
        except Exception:
            # Deliberately swallowed. Losing observability is strictly better
            # than failing an answer the user is waiting for.
            logger.exception(
                "generation trace write failed; answer unaffected generation_id=%s",
                trace.generation_id,
            )
            return False

    async def get(self, generation_id: UUID) -> GenerationTrace | None:
        try:
            row = await self._database.fetch_one(
                "SELECT * FROM generation_traces WHERE generation_id = %s",
                (generation_id,),
            )
            return None if row is None else _to_trace(row)
        except Exception:
            logger.exception("generation trace read failed")
            return None

    async def for_cats(self, cat_ids: list[UUID]) -> list[GenerationTrace]:
        if not cat_ids:
            return []
        try:
            rows = await self._database.fetch_all(
                "SELECT * FROM generation_traces WHERE cat_id = ANY(%s)"
                " ORDER BY created_at",
                (list(cat_ids),),
            )
            return [_to_trace(row) for row in rows]
        except Exception:
            logger.exception("generation trace export read failed")
            return []

    async def prune(self, older_than_days: int) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        return await self._database.execute(
            "DELETE FROM generation_traces WHERE created_at < %s", (cutoff,)
        )

    async def record_request_total(
        self, generation_id: UUID, milliseconds: float
    ) -> None:
        try:
            await self._database.execute(
                """
                UPDATE generation_traces
                SET latency = jsonb_set(
                    latency, '{request_total_ms}', to_jsonb(%s::numeric), true
                )
                WHERE generation_id = %s AND trace_schema_version = 'v2'
                """,
                (max(0.0, milliseconds), generation_id),
            )
        except Exception:
            logger.debug(
                "request timing write failed generation_id=%s",
                generation_id,
                exc_info=True,
            )


def _to_trace(row: dict[str, Any]) -> GenerationTrace:
    """Rebuild the typed record from a row, tolerating text-or-jsonb columns."""

    def decode(value: Any, fallback: Any) -> Any:
        if value is None:
            return fallback
        return json.loads(value) if isinstance(value, str) else value

    return GenerationTrace.model_validate(
        {
            "generation_id": row["generation_id"],
            "cat_id": row["cat_id"],
            "session_id": row["session_id"],
            "corner": row["corner"],
            "created_at": row["created_at"],
            "trace_schema_version": row.get("trace_schema_version") or "v1",
            "deployment_version": row.get("deployment_version"),
            "query": row.get("query") or "",
            "response_text": row.get("response_text") or "",
            "response_payload": decode(row.get("response_payload"), None),
            "evaluation_context": decode(row.get("evaluation_context"), None),
            "retrieval": decode(row.get("retrieval"), []),
            "consensus": decode(row.get("consensus"), {}),
            "retrieval_configuration": decode(
                row.get("retrieval_configuration"), None
            ),
            "answer_mode": row.get("answer_mode"),
            "response_kind": row.get("response_kind"),
            "outcome_reason": row.get("outcome_reason"),
            "model_calls": decode(row.get("model_calls"), []),
            "prompt_version": row.get("prompt_version") or "v1",
            "model_call_count": row.get("model_call_count") or 0,
            "total_input_tokens": row.get("total_input_tokens") or 0,
            "total_output_tokens": row.get("total_output_tokens") or 0,
            "cache_read_tokens": row.get("cache_read_tokens") or 0,
            "cache_write_tokens": row.get("cache_write_tokens") or 0,
            "cost_usd": float(row.get("cost_usd") or 0),
            "latency": decode(row.get("latency"), {}),
            "groundedness": row.get("groundedness") or "not_applicable",
            "red_flag_fired": bool(row.get("red_flag_fired")),
            "red_flag_rules": decode(row.get("red_flag_rules"), []),
            "canned_response_id": row.get("canned_response_id"),
        }
    )
