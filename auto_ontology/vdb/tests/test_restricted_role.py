# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vector store runs under a project role that cannot create extensions.

On Azure Database for PostgreSQL the project role has no database CREATE, and
``vector`` is not a trusted extension, so ``CREATE EXTENSION`` is refused even
with ``IF NOT EXISTS``. These tests pin the statements the store issues so that
an existing schema or extension is never re-created, and so that the table is
written without the library's unconditional ``CREATE EXTENSION`` call.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest
from psycopg import sql

from auto_ontology.vdb import postgres as vdb_postgres
from auto_ontology.vdb.postgres import PostgresVDB

_URL = "postgresql://user:secret@db.example.com:5432/app"


class _ScriptedCursor:
    """Answers ``fetchone`` in the order the store asks, and records statements."""

    def __init__(self, results: list[Optional[tuple[Any, ...]]]) -> None:
        self._results = list(results)
        self.executed: list[str] = []

    def __enter__(self) -> "_ScriptedCursor":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, query: Any, *args: Any) -> None:
        if isinstance(query, sql.Composable):
            self.executed.append(query.as_string(None))
        else:
            self.executed.append(str(query))

    def fetchone(self) -> Optional[tuple[Any, ...]]:
        return self._results.pop(0) if self._results else None


class _ScriptedConnection:
    def __init__(self, cursor: _ScriptedCursor) -> None:
        self._cursor = cursor
        self.committed = False

    def __enter__(self) -> "_ScriptedConnection":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def cursor(self) -> _ScriptedCursor:
        return self._cursor

    def commit(self) -> None:
        self.committed = True


def _script(
    monkeypatch: pytest.MonkeyPatch, results: list[Optional[tuple[Any, ...]]]
) -> _ScriptedCursor:
    cursor = _ScriptedCursor(results)
    monkeypatch.setattr(
        vdb_postgres.psycopg,
        "connect",
        lambda *args, **kwargs: _ScriptedConnection(cursor),
    )
    return cursor


def _store() -> PostgresVDB:
    store = PostgresVDB(connection_string=_URL, vector_size=512)
    # Skip the catalog lookup for the search path; these tests cover statements only.
    store._resolved_search_path = '"auto_ontology"'
    return store


def test_ensure_schema_runs_no_create_when_schema_and_extension_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _script(monkeypatch, [(1,), (1,)])

    _store()._ensure_schema()

    assert not [q for q in cursor.executed if "CREATE" in q]


def test_ensure_schema_creates_the_schema_and_extension_when_both_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _script(monkeypatch, [None, None])

    _store()._ensure_schema()

    assert any("CREATE SCHEMA" in q for q in cursor.executed)
    assert any("CREATE EXTENSION" in q for q in cursor.executed)


def test_ensure_schema_leaves_an_extension_installed_in_another_schema_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _script(monkeypatch, [None, ("issue-flow",)])

    _store()._ensure_schema()

    assert any("CREATE SCHEMA" in q for q in cursor.executed)
    assert not any("CREATE EXTENSION" in q for q in cursor.executed)


def test_create_vector_table_writes_the_library_layout_without_create_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _script(monkeypatch, [])

    _store()._create_vector_table()

    assert len(cursor.executed) == 1
    ddl = cursor.executed[0]
    assert ddl.startswith('CREATE TABLE "auto_ontology"."data_objects_layer"')
    assert "langchain_id UUID PRIMARY KEY" in ddl
    assert "content TEXT NOT NULL" in ddl
    assert "embedding vector(512) NOT NULL" in ddl
    assert '"database_name" VARCHAR(100)' in ddl
    assert '"label" VARCHAR(100)' in ddl
    assert "langchain_metadata JSON" in ddl
    assert "CREATE EXTENSION" not in ddl


def test_get_store_creates_the_table_through_the_store_not_the_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store()
    calls: list[str] = []

    class _EngineThatMustNotCreateTheTable:
        def init_vectorstore_table(self, **kwargs: Any) -> None:
            raise AssertionError("library table init would run CREATE EXTENSION")

    monkeypatch.setattr(
        store, "_get_engine", lambda: _EngineThatMustNotCreateTheTable()
    )
    monkeypatch.setattr(store, "_table_exists", lambda: False)
    monkeypatch.setattr(store, "_ensure_schema", lambda: calls.append("schema"))
    monkeypatch.setattr(store, "_create_vector_table", lambda: calls.append("table"))
    monkeypatch.setattr(store, "_create_vector_index", lambda: calls.append("index"))
    monkeypatch.setattr(
        vdb_postgres.PGVectorStore,
        "create_sync",
        staticmethod(lambda **kwargs: "store"),
    )

    assert store._get_store() == "store"
    assert calls == ["schema", "table", "index"]
