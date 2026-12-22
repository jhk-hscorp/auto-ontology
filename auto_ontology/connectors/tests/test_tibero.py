# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Tibero JDBC connector.

No Tibero server or driver jar is needed: ``jaydebeapi.connect`` is replaced by a
fake that serves JDBC-shaped objects, so these tests pin the URL and driver
arguments, the connection lifecycle, parameter binding, the statement timeout,
and the mapping from JDBC metadata onto the connector contract. Value conversion
from real JVM objects is not covered here. A live Tibero 6 check covered text
and integer results only.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import pytest
from _pytest.monkeypatch import MonkeyPatch

from auto_ontology.catalog.extract import IncompleteCatalogExtractionError
from auto_ontology.connectors import tibero
from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.registry import (
    CONNECTOR_REGISTRY,
    redact_connection_string,
)
from auto_ontology.connectors.tibero import (
    DRIVER_CLASS,
    JAR_ENV_VAR,
    TiberoDatabase,
    _parse_connection_string,
)

URL = "tibero://tester:not-a-secret@db.example.com:8629/TBSID"


class FakeResultSet:
    """A metadata ResultSet over rows keyed by JDBC column label."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows
        self._index = -1
        self.closed = False

    def next(self) -> bool:
        self._index += 1
        return self._index < len(self._rows)

    def getString(self, label: str) -> str | None:
        value = self._rows[self._index][label]
        return None if value is None else str(value)

    def getInt(self, label: str) -> int:
        return int(self._rows[self._index][label])

    def close(self) -> None:
        self.closed = True


class FakeQueryResult:
    """A ResultSet from user SQL: positional columns read through getObject."""

    def __init__(self, labels: list[str], rows: list[tuple]) -> None:
        self._labels = labels
        self._rows = rows
        self._index = -1

    def next(self) -> bool:
        self._index += 1
        return self._index < len(self._rows)

    def getMetaData(self) -> "FakeQueryResult":
        return self

    def getColumnCount(self) -> int:
        return len(self._labels)

    def getColumnLabel(self, index: int) -> str:
        return self._labels[index - 1]

    def getObject(self, index: int) -> Any:
        return self._rows[self._index][index - 1]

    def close(self) -> None:
        pass


class FakeDriver:
    """The database behind the fake driver: metadata, views and query results."""

    def __init__(self) -> None:
        self.connects: list[dict[str, Any]] = []
        self.connections: list[FakeConnection] = []
        self.statements: list[FakePreparedStatement] = []
        self.tables: list[dict[str, Any]] = []
        self.columns: list[dict[str, Any]] = []
        self.primary_keys: dict[tuple[Any, str], list[dict[str, Any]]] = {}
        self.imported_keys: dict[tuple[Any, str], list[dict[str, Any]]] = {}
        self.views: list[tuple] = []
        self.query_labels: list[str] = []
        self.query_rows: list[tuple] = []
        self.statement_error: Exception | None = None
        # When set, user SQL blocks until the driver is asked to cancel it.
        self.hang = False
        self.executed: list[str] = []


class FakeMetaData:
    def __init__(self, driver: FakeDriver) -> None:
        self._driver = driver

    def getTables(self, catalog: Any, schema: Any, name: Any, types: Any) -> Any:
        assert (catalog, schema, name, types) == (None, None, "%", None)
        return FakeResultSet(self._driver.tables)

    def getColumns(self, catalog: Any, schema: Any, table: Any, column: Any) -> Any:
        assert (catalog, schema, table, column) == (None, None, "%", "%")
        return FakeResultSet(self._driver.columns)

    def getPrimaryKeys(self, catalog: Any, schema: Any, table: str) -> Any:
        return FakeResultSet(self._driver.primary_keys.get((schema, table), []))

    def getImportedKeys(self, catalog: Any, schema: Any, table: str) -> Any:
        return FakeResultSet(self._driver.imported_keys.get((schema, table), []))


class FakeStatement:
    """A plain JDBC Statement, used for the view-definition query."""

    def __init__(self, driver: FakeDriver) -> None:
        self._driver = driver

    def executeQuery(self, sql: str) -> FakeResultSet:
        self._driver.executed.append(sql)
        rows = [
            dict(zip(("OWNER", "VIEW_NAME", "TEXT"), r)) for r in self._driver.views
        ]
        return FakeResultSet(rows)

    def close(self) -> None:
        pass


class FakePreparedStatement:
    """A JDBC PreparedStatement that records what the connector configured."""

    def __init__(self, driver: FakeDriver, sql: str) -> None:
        self._driver = driver
        self.sql = sql
        self.timeout: int | None = None
        self.bound: dict[int, Any] = {}
        self.cancelled = False
        self.closed = False
        self._result: FakeQueryResult | None = None
        self._stop = threading.Event()

    def setQueryTimeout(self, seconds: int) -> None:
        self.timeout = seconds

    def setObject(self, index: int, value: Any) -> None:
        self.bound[index] = value

    def setNull(self, index: int, sql_type: int) -> None:
        self.bound[index] = None

    def execute(self) -> bool:
        self._driver.executed.append(self.sql)
        if self._driver.statement_error is not None:
            raise self._driver.statement_error
        if self._driver.hang:
            self._stop.wait(10)
            # The driver reports a cancelled statement as an ordinary SQL error.
            raise RuntimeError("statement cancelled")
        if not self._driver.query_labels:
            return False
        self._result = FakeQueryResult(
            self._driver.query_labels, self._driver.query_rows
        )
        return True

    def getResultSet(self) -> FakeQueryResult | None:
        return self._result

    def cancel(self) -> None:
        self.cancelled = True
        self._stop.set()

    def close(self) -> None:
        self.closed = True


class FakeJConn:
    def __init__(self, driver: FakeDriver) -> None:
        self._driver = driver

    def getMetaData(self) -> FakeMetaData:
        return FakeMetaData(self._driver)

    def createStatement(self) -> FakeStatement:
        return FakeStatement(self._driver)

    def prepareStatement(self, sql: str) -> FakePreparedStatement:
        statement = FakePreparedStatement(self._driver, sql)
        self._driver.statements.append(statement)
        return statement


class FakeConnection:
    def __init__(self, driver: FakeDriver) -> None:
        self.jconn = FakeJConn(driver)
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def jar(tmp_path: Any, monkeypatch: MonkeyPatch) -> str:
    path = tmp_path / "tibero6-jdbc.jar"
    path.write_bytes(b"")
    monkeypatch.setenv(JAR_ENV_VAR, str(path))
    return str(path)


@pytest.fixture
def driver(jar: str, monkeypatch: MonkeyPatch) -> FakeDriver:
    fake = FakeDriver()

    def connect(
        jclassname: str, url: str, driver_args: Any = None, jars: Any = None
    ) -> FakeConnection:
        fake.connects.append(
            {"class": jclassname, "url": url, "args": driver_args, "jars": jars}
        )
        connection = FakeConnection(fake)
        fake.connections.append(connection)
        return connection

    monkeypatch.setattr(tibero.jaydebeapi, "connect", connect)
    return fake


# ---------------------------------------------------------------------------
# Connection string and driver location
# ---------------------------------------------------------------------------


def test_parses_host_port_sid_and_credentials() -> None:
    assert _parse_connection_string(URL) == {
        "host": "db.example.com",
        "port": 8629,
        "sid": "TBSID",
        "user": "tester",
        "password": "not-a-secret",
    }


def test_port_defaults_to_the_tibero_listener_port() -> None:
    settings = _parse_connection_string(
        "tibero://tester:not-a-secret@db.example.com/TBSID"
    )
    assert settings["port"] == 8629


def test_percent_encoded_credentials_are_decoded() -> None:
    settings = _parse_connection_string("tibero://sc%40tt:p%2Fss%40w@h/SID")
    assert (settings["user"], settings["password"]) == ("sc@tt", "p/ss@w")


@pytest.mark.parametrize(
    ("connection_string", "message"),
    [
        ("mysql://tester:not-a-secret@h:3306/SID", "Not a Tibero connection string"),
        ("tibero://tester:not-a-secret@/SID", "missing a host"),
        ("tibero://tester:not-a-secret@h/", "missing a database"),
        ("tibero://:not-a-secret@h/SID", "missing a user"),
    ],
)
def test_rejects_an_incomplete_connection_string(
    connection_string: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _parse_connection_string(connection_string)


def test_missing_driver_jar_is_reported_when_the_connector_is_built(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.delenv(JAR_ENV_VAR, raising=False)
    with pytest.raises(ValueError, match=JAR_ENV_VAR) as info:
        TiberoDatabase(URL)
    # The message names the variable, never the credentials.
    assert "not-a-secret" not in str(info.value)


def test_driver_jar_that_is_not_a_file_is_reported(
    tmp_path: Any, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setenv(JAR_ENV_VAR, str(tmp_path / "missing.jar"))
    with pytest.raises(ValueError, match="not a file"):
        TiberoDatabase(URL)


# ---------------------------------------------------------------------------
# Connection lifecycle
# ---------------------------------------------------------------------------


def test_connects_with_the_tibero_jdbc_url_driver_and_jar(
    driver: FakeDriver, jar: str
) -> None:
    TiberoDatabase(URL)

    (connect,) = driver.connects
    assert connect["class"] == DRIVER_CLASS == "com.tmax.tibero.jdbc.TbDriver"
    assert connect["url"] == "jdbc:tibero:thin:@db.example.com:8629:TBSID"
    assert connect["args"] == {"user": "tester", "password": "not-a-secret"}
    assert connect["jars"] == jar


def test_construction_pings_and_closes_the_probe_connection(driver: FakeDriver) -> None:
    TiberoDatabase(URL)
    assert len(driver.connections) == 1
    assert driver.connections[0].closed is True


def test_database_name_is_the_sid_and_dialect_is_oracle(driver: FakeDriver) -> None:
    database = TiberoDatabase(URL)
    assert database.database_name == "TBSID"
    assert database.dialect == "oracle"


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def test_execute_returns_rows_under_the_column_labels(driver: FakeDriver) -> None:
    database = TiberoDatabase(URL)
    driver.query_labels = ["ID", "NAME"]
    driver.query_rows = [(1, "a"), (2, "b")]

    frame = database.execute("SELECT ID, NAME FROM T")

    assert list(frame.columns) == ["ID", "NAME"]
    assert frame.values.tolist() == [[1, "a"], [2, "b"]]


def test_statement_without_a_result_set_gives_an_empty_frame(
    driver: FakeDriver,
) -> None:
    database = TiberoDatabase(URL)
    assert database.execute("CREATE TABLE T (ID NUMBER)").empty


def test_parameters_are_bound_by_position_and_none_as_null(driver: FakeDriver) -> None:
    database = TiberoDatabase(URL)

    database.execute("SELECT ?, ?, ?", [7, None, "x"])

    assert driver.statements[-1].bound == {1: 7, 2: None, 3: "x"}


def test_execute_closes_statement_and_connection_when_the_statement_fails(
    driver: FakeDriver,
) -> None:
    database = TiberoDatabase(URL)
    driver.statement_error = RuntimeError("no such table")

    with pytest.raises(RuntimeError, match="no such table"):
        database.execute("SELECT * FROM missing")

    assert driver.statements[-1].closed is True
    assert driver.connections[-1].closed is True


def test_the_connector_declares_statement_timeout_support() -> None:
    # Required by test_statement_timeouts: every registered connector honours
    # execute(..., timeout_s=...).
    assert TiberoDatabase.supports_statement_timeout is True


def test_timeout_is_set_on_the_statement_in_whole_seconds_rounded_up(
    driver: FakeDriver,
) -> None:
    database = TiberoDatabase(URL)

    database.execute("SELECT 1", timeout_s=0.5)
    database.execute("SELECT 2", timeout_s=2.2)
    database.execute("SELECT 3")

    assert [s.timeout for s in driver.statements] == [1, 3, None]


def test_statement_that_outlives_the_cap_is_cancelled_and_reported(
    driver: FakeDriver,
) -> None:
    database = TiberoDatabase(URL)
    driver.hang = True

    with pytest.raises(StatementTimeout):
        database.execute("SELECT slow", timeout_s=0.1)

    statement = driver.statements[-1]
    assert statement.cancelled is True
    assert statement.closed is True


def test_statement_that_finishes_within_the_cap_is_not_cancelled(
    driver: FakeDriver,
) -> None:
    database = TiberoDatabase(URL)
    driver.query_labels = ["N"]
    driver.query_rows = [(1,)]

    frame = database.execute("SELECT 1 AS N", timeout_s=5)

    assert frame["N"].tolist() == [1]
    assert driver.statements[-1].cancelled is False


# ---------------------------------------------------------------------------
# Metadata mapping
# ---------------------------------------------------------------------------


def _described(schema: str, table: str) -> dict[str, Any]:
    """One JDBC column row, enough for the connector to describe the relation."""
    return {
        "TABLE_SCHEM": schema,
        "TABLE_NAME": table,
        "COLUMN_NAME": "ID",
        "TYPE_NAME": "NUMBER",
        "IS_NULLABLE": "NO",
        "ORDINAL_POSITION": 1,
    }


def test_get_tables_maps_jdbc_types_and_drops_system_schemas(
    driver: FakeDriver,
) -> None:
    driver.tables = [
        {"TABLE_SCHEM": "APP", "TABLE_NAME": "ORDERS", "TABLE_TYPE": "TABLE"},
        {"TABLE_SCHEM": "APP", "TABLE_NAME": "V_ORDERS", "TABLE_TYPE": "VIEW"},
        {"TABLE_SCHEM": "APP", "TABLE_NAME": "SYN", "TABLE_TYPE": "SYNONYM"},
        {"TABLE_SCHEM": "SYS", "TABLE_NAME": "DUAL", "TABLE_TYPE": "TABLE"},
        # Tibero's built-in accounts: the data dictionary and the spatial registry.
        {"TABLE_SCHEM": "SYSCAT", "TABLE_NAME": "ALL_TABLES", "TABLE_TYPE": "VIEW"},
        {
            "TABLE_SCHEM": "SYSGIS",
            "TABLE_NAME": "GEOMETRY_COLUMNS_BASE",
            "TABLE_TYPE": "TABLE",
        },
        {
            "TABLE_SCHEM": "SYSGIS",
            "TABLE_NAME": "SPATIAL_REF_SYS",
            "TABLE_TYPE": "VIEW",
        },
    ]
    driver.columns = [_described("APP", "ORDERS"), _described("APP", "V_ORDERS")]

    frame = TiberoDatabase(URL).get_tables()

    assert frame.values.tolist() == [
        ["APP", "ORDERS", "base table"],
        ["APP", "V_ORDERS", "view"],
    ]


def test_get_columns_maps_nullability_to_a_boolean(driver: FakeDriver) -> None:
    driver.columns = [
        {
            "TABLE_SCHEM": "APP",
            "TABLE_NAME": "ORDERS",
            "COLUMN_NAME": "ID",
            "TYPE_NAME": "NUMBER",
            "IS_NULLABLE": "NO",
            "ORDINAL_POSITION": 1,
        },
        {
            "TABLE_SCHEM": "APP",
            "TABLE_NAME": "ORDERS",
            "COLUMN_NAME": "NOTE",
            "TYPE_NAME": "VARCHAR2",
            "IS_NULLABLE": "YES",
            "ORDINAL_POSITION": 2,
        },
        {
            "TABLE_SCHEM": "APP",
            "TABLE_NAME": "ORDERS",
            "COLUMN_NAME": "X",
            "TYPE_NAME": "VARCHAR2",
            "IS_NULLABLE": "",
            "ORDINAL_POSITION": 3,
        },
        {
            "TABLE_SCHEM": "SYS",
            "TABLE_NAME": "DUAL",
            "COLUMN_NAME": "DUMMY",
            "TYPE_NAME": "VARCHAR2",
            "IS_NULLABLE": "YES",
            "ORDINAL_POSITION": 1,
        },
    ]

    frame = TiberoDatabase(URL).get_columns()

    assert list(frame.columns) == [
        "table_schema",
        "table_name",
        "column_name",
        "data_type",
        "is_nullable",
        "ordinal_position",
    ]
    assert frame["column_name"].tolist() == ["ID", "NOTE", "X"]
    assert frame["is_nullable"].tolist() == [False, True, None]


def test_get_pks_reads_each_base_table_and_skips_views(driver: FakeDriver) -> None:
    driver.tables = [
        {"TABLE_SCHEM": "APP", "TABLE_NAME": "ORDERS", "TABLE_TYPE": "TABLE"},
        {"TABLE_SCHEM": "APP", "TABLE_NAME": "V_ORDERS", "TABLE_TYPE": "VIEW"},
    ]
    driver.primary_keys[("APP", "ORDERS")] = [
        {
            "TABLE_SCHEM": "APP",
            "TABLE_NAME": "ORDERS",
            "COLUMN_NAME": "A",
            "KEY_SEQ": 1,
        },
        {
            "TABLE_SCHEM": "APP",
            "TABLE_NAME": "ORDERS",
            "COLUMN_NAME": "B",
            "KEY_SEQ": 2,
        },
    ]

    frame = TiberoDatabase(URL).get_pks()

    assert frame.values.tolist() == [
        ["APP", "ORDERS", "A", 1],
        ["APP", "ORDERS", "B", 2],
    ]


def test_get_fks_maps_imported_keys_onto_the_contract(driver: FakeDriver) -> None:
    driver.tables = [
        {"TABLE_SCHEM": "APP", "TABLE_NAME": "ORDERS", "TABLE_TYPE": "TABLE"},
    ]
    driver.imported_keys[("APP", "ORDERS")] = [
        {
            "FKTABLE_SCHEM": "APP",
            "FKTABLE_NAME": "ORDERS",
            "FKCOLUMN_NAME": "CUST_ID",
            "PKTABLE_SCHEM": "APP",
            "PKTABLE_NAME": "CUSTOMERS",
            "PKCOLUMN_NAME": "ID",
        }
    ]

    frame = TiberoDatabase(URL).get_fks()

    assert frame.values.tolist() == [
        ["APP", "ORDERS", "CUST_ID", "APP", "CUSTOMERS", "ID"],
    ]


def test_get_views_reads_definitions_from_the_dictionary(driver: FakeDriver) -> None:
    driver.tables = [
        {"TABLE_SCHEM": "APP", "TABLE_NAME": "V_ORDERS", "TABLE_TYPE": "VIEW"},
    ]
    driver.views = [
        ("APP", "V_ORDERS", "SELECT ID FROM ORDERS"),
        ("SYS", "X", "SELECT 1"),
    ]
    driver.columns = [_described("APP", "V_ORDERS")]

    frame = TiberoDatabase(URL).get_views()

    assert frame.values.tolist() == [["APP", "V_ORDERS", "SELECT ID FROM ORDERS"]]
    assert any("ALL_VIEWS" in sql for sql in driver.executed)


def test_relations_without_columns_are_dropped_from_tables_and_views(
    driver: FakeDriver, caplog: pytest.LogCaptureFixture
) -> None:
    # V_BROKEN is a view with an invalid definition. The dictionary still lists
    # it, but JDBC returns no columns for it, so it must not reach the catalog.
    driver.tables = [
        {"TABLE_SCHEM": "APP", "TABLE_NAME": "ORDERS", "TABLE_TYPE": "TABLE"},
        {"TABLE_SCHEM": "APP", "TABLE_NAME": "V_ORDERS", "TABLE_TYPE": "VIEW"},
        {"TABLE_SCHEM": "APP", "TABLE_NAME": "V_BROKEN", "TABLE_TYPE": "VIEW"},
    ]
    driver.columns = [_described("APP", "ORDERS"), _described("APP", "V_ORDERS")]
    driver.views = [
        ("APP", "V_ORDERS", "SELECT ID FROM ORDERS"),
        ("APP", "V_BROKEN", "SELECT X FROM GONE"),
    ]

    with caplog.at_level(logging.WARNING, logger="auto_ontology.connectors.tibero"):
        tables = TiberoDatabase(URL).get_tables()
        views = TiberoDatabase(URL).get_views()

    assert tables.values.tolist() == [
        ["APP", "ORDERS", "base table"],
        ["APP", "V_ORDERS", "view"],
    ]
    assert views.values.tolist() == [["APP", "V_ORDERS", "SELECT ID FROM ORDERS"]]
    assert "APP.V_BROKEN" in caplog.text


def test_refuses_to_ingest_when_no_listed_relation_can_be_described(
    driver: FakeDriver,
) -> None:
    # A dead session or a revoked grant fails every column lookup alike. That must
    # not become an empty catalog that looks like a database with nothing in it.
    driver.tables = [
        {"TABLE_SCHEM": "APP", "TABLE_NAME": "V_BROKEN", "TABLE_TYPE": "VIEW"},
    ]
    driver.columns = []

    with pytest.raises(IncompleteCatalogExtractionError, match="could not describe"):
        TiberoDatabase(URL).get_tables()


def test_get_queries_is_empty_because_tibero_history_needs_privileges(
    driver: FakeDriver,
) -> None:
    frame = TiberoDatabase(URL).get_queries()
    assert list(frame.columns) == ["end_time", "query_text"]
    assert frame.empty


# ---------------------------------------------------------------------------
# Wiring: registry, structured connections, redaction
# ---------------------------------------------------------------------------


def test_tibero_is_registered_under_its_scheme() -> None:
    assert CONNECTOR_REGISTRY["tibero"] is TiberoDatabase


def test_structured_connection_builds_a_tibero_url_that_parses_back() -> None:
    connection = {
        "type": "tibero",
        "host": "db.example.com",
        "user": "tester",
        "password": "a@b/c",
        "database": "TBSID",
    }

    built = build_connection_string(connection)

    assert built == "tibero://tester:a%40b%2Fc@db.example.com:8629/TBSID"
    settings = _parse_connection_string(built)
    assert (settings["password"], settings["sid"], settings["port"]) == (
        "a@b/c",
        "TBSID",
        8629,
    )


def test_redaction_masks_the_tibero_password() -> None:
    redacted = redact_connection_string(URL)
    assert "not-a-secret" not in redacted
    assert redacted == "tibero://tester:***@db.example.com:8629/TBSID"
