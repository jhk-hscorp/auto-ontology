# SPDX-FileCopyrightText: Copyright (c) 2026 Jeremy Daly
# SPDX-License-Identifier: Apache-2.0

"""Tests for dialect-aware row limits."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from auto_ontology.connectors.registry import CONNECTOR_REGISTRY
from auto_ontology.utils.sql_limits import with_row_limit

_QUERY = 'SELECT DISTINCT "c" FROM "s"."t" WHERE "c" IS NOT NULL ORDER BY "c"'


@pytest.mark.parametrize(
    "dialect",
    ["postgres", "mysql", "sqlite", "duckdb", "snowflake", "clickhouse", "trino"],
)
def test_limit_dialects_keep_the_sql_byte_for_byte(dialect: str) -> None:
    # No round trip through sqlglot, so the SQL these engines run is unchanged.
    assert with_row_limit(_QUERY, 20, dialect) == f"{_QUERY} LIMIT 20"


# Dialects whose row cap is spelled differently. Each one is a deliberate choice,
# pinned by its own test below; the Tibero connector reports "oracle".
_NON_LIMIT_SPELLINGS = {"oracle": "SELECT * FROM (SELECT 1) WHERE ROWNUM <= 5"}


def test_every_registered_connector_keeps_limit() -> None:
    # Guards the claim above for the real connectors, not a hand-kept list: a
    # connector whose dialect spells its row cap differently has to be listed
    # in _NON_LIMIT_SPELLINGS, which makes the change deliberate.
    for connector_cls in set(CONNECTOR_REGISTRY.values()):
        dialect = connector_cls.dialect.fget(MagicMock())
        if not isinstance(dialect, str):
            continue
        expected = _NON_LIMIT_SPELLINGS.get(dialect, "SELECT 1 LIMIT 5")
        assert with_row_limit("SELECT 1", 5, dialect) == expected, (
            connector_cls.__name__
        )


def test_oracle_caps_with_rownum_around_the_whole_query() -> None:
    # Tibero 6 rejects FETCH FIRST. The wrapper keeps the inner ORDER BY ahead of
    # the cap, so the first rows are the ordered ones.
    assert with_row_limit(_QUERY, 20, "oracle") == (
        f"SELECT * FROM ({_QUERY}) WHERE ROWNUM <= 20"
    )


def test_oracle_keeps_unaliased_join_probe_shape() -> None:
    # Oracle rejects ``AS`` before a table alias. The wrapper must leave the inner
    # query exactly as written.
    inner = 'SELECT 1 AS hit FROM "s"."a" s JOIN "s"."b" t ON s."x" = t."y"'
    assert with_row_limit(inner, 1, "oracle") == (
        f"SELECT * FROM ({inner}) WHERE ROWNUM <= 1"
    )


def test_tsql_uses_top() -> None:
    assert (
        with_row_limit("SELECT [c] FROM [t]", 5, "tsql") == "SELECT TOP 5 [c] FROM [t]"
    )


@pytest.mark.parametrize("dialect", [None, "", "not-a-dialect", MagicMock()])
def test_missing_or_unknown_dialect_falls_back_to_limit(dialect: object) -> None:
    assert with_row_limit("SELECT 1", 5, dialect) == "SELECT 1 LIMIT 5"


def test_unparseable_sql_raises_for_a_rewriting_dialect() -> None:
    with pytest.raises(ValueError):
        with_row_limit("SELECT FROM WHERE (", 5, "oracle")
