# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the batched vector write, against a fake connection.

No database is needed. The fake records each statement and its parameters and
can drop the connection on demand, so these tests pin the statement shape, the
column mapping, the commit count and the retry rules. Whether the rows read back
correctly is covered by the database tests in ``test_records``.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import psycopg
import pytest
from psycopg import sql

from auto_ontology.vdb import postgres as vdb_postgres
from auto_ontology.vdb.postgres import PostgresVDB, _row_id

_URL = "postgresql://user:secret@localhost:5432/db"


class _Server:
    """What the fake database has seen, and how many more drops to inject."""

    def __init__(self) -> None:
        self.statements: list[tuple[str, list[Any]]] = []
        self.commits = 0
        self.drops_remaining = 0


class _FakeCursor:
    def __init__(self, server: _Server) -> None:
        self._server = server

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, statement: Any, params: Any = None) -> None:
        text = (
            statement.as_string(None)
            if isinstance(statement, sql.Composable)
            else str(statement)
        )
        self._server.statements.append((text, list(params or [])))
        if self._server.drops_remaining > 0:
            self._server.drops_remaining -= 1
            raise psycopg.OperationalError(
                "connection was closed in the middle of operation"
            )


class _FakeConnection:
    def __init__(self, server: _Server) -> None:
        self._server = server

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._server)

    def commit(self) -> None:
        self._server.commits += 1


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> _Server:
    fake = _Server()
    monkeypatch.setattr(
        vdb_postgres.psycopg, "connect", lambda *args, **kwargs: _FakeConnection(fake)
    )
    # The retry delay is real time in production; the tests do not wait for it.
    monkeypatch.setattr(vdb_postgres.time, "sleep", lambda seconds: None)
    return fake


def _vdb() -> PostgresVDB:
    vdb = PostgresVDB(
        connection_string=_URL, collection_name="data_objects_layer", vector_size=8
    )
    # Skip the catalog lookup for the search path and the table creation; these
    # tests cover the statement, not the schema.
    vdb._resolved_search_path = '"auto_ontology"'
    vdb._get_store = lambda: None  # type: ignore[method-assign]
    return vdb


def _record(name: str, **metadata: Any) -> dict[str, Any]:
    row = {
        "id": name,
        "embedding": [0.5] * 8,
        "database_name": "hsnetwork2",
        "label": "Table",
        "table": name.upper(),
    }
    row.update(metadata)
    return {"text": f"text of {name}", "metadata": row, "document_type": "table"}


def test_a_batch_is_one_statement_and_one_commit(server: _Server) -> None:
    written = _vdb().write_to_index(
        [_record("a"), _record("b"), _record("c")], batch_size=2, upsert=True
    )

    assert written == 3
    assert [len(params) for _, params in server.statements] == [12, 6]
    assert server.commits == 2


def test_the_statement_targets_the_collection_and_upserts_by_id(
    server: _Server,
) -> None:
    _vdb().write_to_index([_record("a")], upsert=True)

    text, _ = server.statements[0]
    assert '"auto_ontology"."data_objects_layer"' in text
    assert "ON CONFLICT (langchain_id) DO UPDATE SET" in text
    assert "embedding = EXCLUDED.embedding" in text


def test_a_row_is_laid_out_as_the_store_lays_it_out(server: _Server) -> None:
    _vdb().write_to_index([_record("a")], upsert=True)

    _, params = server.statements[0]
    row_id, content, embedding, database_name, label, extra = params
    assert row_id == _row_id({"id": "a"})
    assert content == "text of a"
    assert embedding == str([0.5] * 8)
    assert database_name == "hsnetwork2"
    assert label == "Table"
    stored = json.loads(extra)
    assert stored["table"] == "A"
    assert stored["document_type"] == "table"
    assert "database_name" not in stored
    assert "label" not in stored
    assert "embedding" not in stored


def test_a_missing_metadata_column_is_null(server: _Server) -> None:
    record = _record("a")
    del record["metadata"]["label"]

    _vdb().write_to_index([record], upsert=True)

    _, params = server.statements[0]
    assert params[4] is None


def test_a_plain_write_gets_fresh_ids_and_no_upsert_clause(server: _Server) -> None:
    _vdb().write_to_index([_record("a")], upsert=False)

    text, params = server.statements[0]
    assert "ON CONFLICT" not in text
    assert uuid.UUID(params[0])
    assert params[0] != _row_id({"id": "a"})


def test_a_repeated_id_in_one_batch_keeps_the_last_row(server: _Server) -> None:
    written = _vdb().write_to_index(
        [_record("a"), _record("a", table="LATER")], upsert=True
    )

    assert written == 1
    _, params = server.statements[0]
    assert json.loads(params[5])["table"] == "LATER"


def test_a_dropped_connection_is_retried_for_an_upsert(server: _Server) -> None:
    server.drops_remaining = 1

    written = _vdb().write_to_index([_record("a"), _record("b")], upsert=True)

    assert written == 2
    assert len(server.statements) == 2
    assert server.commits == 1


def test_a_plain_write_is_attempted_once(server: _Server) -> None:
    server.drops_remaining = 1

    with pytest.raises(psycopg.OperationalError):
        _vdb().write_to_index([_record("a")], upsert=False)

    assert len(server.statements) == 1


def test_an_upsert_gives_up_after_the_last_attempt(server: _Server) -> None:
    server.drops_remaining = 99

    with pytest.raises(psycopg.OperationalError):
        _vdb().write_to_index([_record("a")], upsert=True)

    assert len(server.statements) == vdb_postgres._WRITE_ATTEMPTS
    assert server.commits == 0
