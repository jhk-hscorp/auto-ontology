# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vector store searches only its project schema.

The database is shared, with one schema per project, so the store must not
default to ``public`` and must not resolve names through a search path that
reaches other projects' schemas. The only schema it may add after its own is
the one that holds the pgvector extension, because the vector type and operators
are found through the search path.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest

from auto_ontology.vdb import postgres as vdb_postgres
from auto_ontology.vdb.postgres import DEFAULT_SCHEMA, PostgresVDB

_URL = "postgresql://user:secret@db.example.com:5432/app"


class _FakeCursor:
    def __init__(self, extension_schema: Optional[str]) -> None:
        self._extension_schema = extension_schema
        self.executed: list[str] = []

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, query: Any, *args: Any) -> None:
        self.executed.append(str(query))

    def fetchone(self) -> Optional[tuple[str]]:
        if self._extension_schema is None:
            return None
        return (self._extension_schema,)


class _FakeConnection:
    def __init__(self, extension_schema: Optional[str]) -> None:
        self._cursor = _FakeCursor(extension_schema)

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return self._cursor


def _fake_connect(
    monkeypatch: pytest.MonkeyPatch, extension_schema: Optional[str]
) -> list[dict[str, Any]]:
    """Replace ``psycopg.connect`` in the store module, recording the options."""
    calls: list[dict[str, Any]] = []

    def connect(conninfo: str, **kwargs: Any) -> _FakeConnection:
        calls.append({"conninfo": conninfo, **kwargs})
        return _FakeConnection(extension_schema)

    monkeypatch.setattr(vdb_postgres.psycopg, "connect", connect)
    return calls


def test_the_default_schema_is_the_project_schema_not_public() -> None:
    store = PostgresVDB(connection_string=_URL)

    assert DEFAULT_SCHEMA == "auto_ontology"
    assert store.schema_name == "auto_ontology"


def test_the_search_path_is_the_project_schema_when_the_extension_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_connect(monkeypatch, extension_schema=None)
    store = PostgresVDB(connection_string=_URL)

    assert store._search_path() == '"auto_ontology"'


def test_the_search_path_adds_only_the_extension_schema_when_it_lives_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_connect(monkeypatch, extension_schema="public")
    store = PostgresVDB(connection_string=_URL)

    assert store._search_path() == '"auto_ontology","public"'


def test_the_search_path_does_not_repeat_the_project_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_connect(monkeypatch, extension_schema="auto_ontology")
    store = PostgresVDB(connection_string=_URL)

    assert store._search_path() == '"auto_ontology"'


def test_every_connection_runs_with_the_store_search_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_connect(monkeypatch, extension_schema="public")
    store = PostgresVDB(connection_string=_URL)

    with store._connect():
        pass

    connect_call = calls[-1]
    assert connect_call["conninfo"] == _URL
    assert connect_call["options"] == '-c search_path="auto_ontology","public"'


def test_the_search_path_is_resolved_once_per_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_connect(monkeypatch, extension_schema="public")
    store = PostgresVDB(connection_string=_URL)

    store._search_path()
    store._search_path()
    store._connect()

    # One catalog lookup, plus the connection that _connect opens.
    assert len(calls) == 2


def test_the_async_engine_gets_the_same_search_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_connect(monkeypatch, extension_schema="public")
    captured: dict[str, Any] = {}

    def from_connection_string(url: str, **kwargs: Any) -> object:
        captured.update(kwargs)
        raise RuntimeError("stop before building the engine")

    monkeypatch.setattr(
        vdb_postgres.PGEngine, "from_connection_string", from_connection_string
    )
    store = PostgresVDB(connection_string=_URL)

    with pytest.raises(RuntimeError, match="stop before"):
        store._get_engine()

    assert captured["connect_args"] == {
        "server_settings": {"search_path": '"auto_ontology","public"'}
    }


def test_schema_names_are_quoted_in_the_search_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_connect(monkeypatch, extension_schema=None)
    store = PostgresVDB(connection_string=_URL, schema_name='odd"name')

    assert store._search_path() == '"odd""name"'
