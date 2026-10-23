"""Fail-closed PostgreSQL access for the local observability dashboard."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, Protocol, cast

import psycopg
from psycopg.rows import dict_row


class ReadOnlyConnectionError(RuntimeError):
    """The dashboard could not prove that its database session is read-only."""


class ReadOnlyQueryError(ValueError):
    """A statement outside the dashboard's strict read-only allowlist was requested."""


class CursorLike(Protocol):
    description: Sequence[object] | None

    def execute(self, query: str, params: Sequence[object] = ()) -> Any: ...

    def fetchone(self) -> object | None: ...

    def fetchall(self) -> list[object]: ...

    def __enter__(self) -> "CursorLike": ...

    def __exit__(self, *args: object) -> None: ...


class ConnectionLike(Protocol):
    def cursor(self) -> CursorLike: ...

    def close(self) -> None: ...


_ALLOWED_FIRST_TOKENS = frozenset({"SELECT", "WITH", "SHOW"})
_MUTATING_TOKENS = frozenset(
    {
        "ALTER",
        "ANALYZE",
        "CALL",
        "COMMENT",
        "COPY",
        "CREATE",
        "DELETE",
        "DISCARD",
        "DO",
        "DROP",
        "EXECUTE",
        "GRANT",
        "INSERT",
        "LISTEN",
        "LOCK",
        "MERGE",
        "NOTIFY",
        "REFRESH",
        "RESET",
        "REVOKE",
        "SET",
        "TRUNCATE",
        "UNLISTEN",
        "UPDATE",
        "VACUUM",
    }
)
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT = re.compile(r"--[^\n]*")
_SINGLE_QUOTED = re.compile(r"'(?:''|[^'])*'")
_DOUBLE_QUOTED = re.compile(r'"(?:""|[^"])*"')
_TOKEN = re.compile(r"[A-Za-z_]+")


def require_observability_database_url(environ: Mapping[str, str] | None = None) -> str:
    """Return the dedicated dashboard DSN without falling back to DATABASE_URL."""

    source = os.environ if environ is None else environ
    value = source.get("OBSERVABILITY_DATABASE_URL", "").strip()
    if not value:
        raise ReadOnlyConnectionError(
            "OBSERVABILITY_DATABASE_URL is required; DATABASE_URL is never used "
            "as a fallback."
        )
    return value


def assert_read_only_sql(query: str) -> None:
    """Reject stacked, non-SELECT, and mutation-bearing CTE statements."""

    normalized = _BLOCK_COMMENT.sub(" ", query)
    normalized = _LINE_COMMENT.sub(" ", normalized)
    normalized = _SINGLE_QUOTED.sub("''", normalized)
    normalized = _DOUBLE_QUOTED.sub('""', normalized)
    statements = [part.strip() for part in normalized.split(";") if part.strip()]
    if len(statements) != 1:
        raise ReadOnlyQueryError("exactly one read-only SQL statement is permitted")
    tokens = [token.upper() for token in _TOKEN.findall(statements[0])]
    if not tokens or tokens[0] not in _ALLOWED_FIRST_TOKENS:
        raise ReadOnlyQueryError("dashboard SQL must begin with SELECT, WITH, or SHOW")
    forbidden = sorted(set(tokens) & _MUTATING_TOKENS)
    if forbidden:
        raise ReadOnlyQueryError(
            "mutating SQL token(s) are forbidden: " + ", ".join(forbidden)
        )


class ReadOnlyConnection:
    """Narrow wrapper that exposes fetches only and validates every statement."""

    def __init__(self, connection: ConnectionLike) -> None:
        self.__connection = connection

    def fetch_all(
        self, query: str, params: Sequence[object] = ()
    ) -> list[dict[str, object]]:
        assert_read_only_sql(query)
        with self.__connection.cursor() as cursor:
            cursor.execute("BEGIN READ ONLY")
            try:
                cursor.execute(query, params)
                rows = cursor.fetchall()
                description = cursor.description
            finally:
                cursor.execute("ROLLBACK")
            return [_mapping(row, description) for row in rows]

    def fetch_one(
        self, query: str, params: Sequence[object] = ()
    ) -> dict[str, object] | None:
        assert_read_only_sql(query)
        with self.__connection.cursor() as cursor:
            cursor.execute("BEGIN READ ONLY")
            try:
                cursor.execute(query, params)
                row = cursor.fetchone()
                description = cursor.description
            finally:
                cursor.execute("ROLLBACK")
            return None if row is None else _mapping(row, description)

    def close(self) -> None:
        self.__connection.close()


ConnectFactory = Callable[..., ConnectionLike]


def connect_read_only(
    database_url: str | None = None,
    *,
    connect_factory: ConnectFactory | None = None,
) -> ReadOnlyConnection:
    """Open and verify both session-default and active-transaction read-only mode."""

    url = database_url or require_observability_database_url()
    factory = connect_factory or cast(ConnectFactory, psycopg.connect)
    connection: ConnectionLike | None = None
    try:
        connection = factory(
            url,
            autocommit=True,
            row_factory=dict_row,
            connect_timeout=10,
            application_name="whisker-observability-local",
        )
        with connection.cursor() as cursor:
            # Bootstrap statements are deliberately internal and never exposed
            # through ReadOnlyConnection.execute/fetch methods.
            cursor.execute("SET default_transaction_read_only = on")
            cursor.execute("SHOW default_transaction_read_only")
            default_value = _setting(cursor.fetchone())
            cursor.execute("BEGIN READ ONLY")
            cursor.execute("SHOW transaction_read_only")
            transaction_value = _setting(cursor.fetchone())
            cursor.execute("ROLLBACK")
        if default_value != "on" or transaction_value != "on":
            raise ReadOnlyConnectionError(
                "PostgreSQL did not confirm read-only session and transaction mode."
            )
        return ReadOnlyConnection(connection)
    except Exception as exc:
        if connection is not None:
            try:
                with connection.cursor() as cursor:
                    cursor.execute("ROLLBACK")
            except Exception:
                pass
            connection.close()
        if isinstance(exc, ReadOnlyConnectionError):
            raise
        raise ReadOnlyConnectionError(
            "Could not establish and verify a read-only observability connection."
        ) from exc


@contextmanager
def read_only_connection(
    database_url: str | None = None,
) -> Iterator[ReadOnlyConnection]:
    connection = connect_read_only(database_url)
    try:
        yield connection
    finally:
        connection.close()


def _setting(row: object | None) -> str:
    if row is None:
        return ""
    if isinstance(row, Mapping):
        return str(next(iter(row.values()), "")).casefold()
    if isinstance(row, Sequence) and not isinstance(row, (str, bytes)):
        return str(row[0] if row else "").casefold()
    return str(row).casefold()


def _mapping(
    row: object, description: Sequence[object] | None
) -> dict[str, object]:
    if isinstance(row, Mapping):
        return {str(key): value for key, value in row.items()}
    if isinstance(row, Sequence) and not isinstance(row, (str, bytes)):
        names = [_column_name(column) for column in (description or ())]
        return dict(zip(names, row, strict=False))
    raise TypeError("database row is neither a mapping nor a sequence")


def _column_name(column: object) -> str:
    name = getattr(column, "name", None)
    if name is not None:
        return str(name)
    if isinstance(column, Sequence) and not isinstance(column, (str, bytes)):
        return str(column[0])
    raise TypeError("database column description has no readable name")
