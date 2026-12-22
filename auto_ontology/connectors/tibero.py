# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tibero connector implementing Auto Ontology's SQLDatabase ABC, over JDBC.

Tibero is reached through its Java driver. JayDeBeApi opens the connection: it
loads the driver into an in-process JVM (through JPype) and calls
``DriverManager.getConnection``. Statements then run through the JDBC API
directly, because JayDeBeApi's cursor cannot set a query timeout before it runs.

The driver jar -- ``tibero6-jdbc.jar`` or ``tibero7-jdbc.jar``, found under
``$TB_HOME/client/lib/jar`` -- is not part of this repository, because Tibero's
licence does not allow redistributing it. Set ``TIBERO_JDBC_JAR`` to the path
where it is mounted in the container. The container also needs a Java runtime
for the JVM; the ``Dockerfile`` installs one.

Connection string::

    tibero://USER:PASSWORD@HOST[:PORT]/SID

The port defaults to 8629. The JDBC URL is built from these parts as
``jdbc:tibero:thin:@HOST:PORT:SID``.

Metadata is read through the JDBC ``DatabaseMetaData`` API rather than by
querying Tibero's data dictionary, because that API is the driver's own contract
and needs no dictionary view or column names. The exception is view definitions,
which JDBC does not expose: those come from ``ALL_VIEWS``.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional
from urllib.parse import unquote, urlparse

import jaydebeapi
import jpype
import pandas as pd

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.catalog.extract import IncompleteCatalogExtractionError
from auto_ontology.connectors.base import SQLDatabase, StatementTimeout

logger = logging.getLogger(__name__)

DRIVER_CLASS = "com.tmax.tibero.jdbc.TbDriver"
DEFAULT_PORT = 8629
JAR_ENV_VAR = "TIBERO_JDBC_JAR"

# Built-in owners to leave out of ingestion. The first group is Oracle's. The
# last two are Tibero's own accounts, found on a live server: SYSCAT holds the
# data dictionary views (ALL_TABLES, ALL_TAB_COMMENTS, ...), and SYSGIS holds the
# spatial metadata registry (GEOMETRY_COLUMNS_BASE, SPATIAL_REF_SYS_BASE). Neither
# holds business data. Other Tibero built-in accounts have not been checked.
_SYSTEM_SCHEMAS = frozenset(
    {
        "SYS",
        "SYSTEM",
        "AUDSYS",
        "APPQOSSYS",
        "CTXSYS",
        "DBSNMP",
        "DVSYS",
        "GSMADMIN_INTERNAL",
        "LBACSYS",
        "MDSYS",
        "OLAPSYS",
        "ORDDATA",
        "ORDSYS",
        "OUTLN",
        "SYSMAN",
        "WMSYS",
        "XDB",
        "SYSCAT",
        "SYSGIS",
    }
)

_VIEWS_SQL = "SELECT OWNER, VIEW_NAME, TEXT FROM ALL_VIEWS"

# java.sql.Types.NULL is 0 by the JDBC specification. Spelled out here so that
# binding a NULL does not need a running JVM.
_JDBC_TYPE_NULL = 0

# JayDeBeApi starts the JVM and sets up its type tables on the first connect,
# without a lock of its own. Serialising connects keeps that first call from
# racing. Queries run outside the lock.
_connect_lock = threading.Lock()


def _parse_connection_string(connection_string: str) -> dict[str, Any]:
    """Split a ``tibero://`` URL into the settings used to open a connection."""
    parsed = urlparse(connection_string)
    if parsed.scheme.split("+", 1)[0].lower() != "tibero":
        raise ValueError("Not a Tibero connection string")
    if not parsed.hostname:
        raise ValueError("Tibero connection string is missing a host")
    sid = unquote(parsed.path.lstrip("/"))
    if not sid:
        raise ValueError("Tibero connection string is missing a database (SID)")
    user = unquote(parsed.username or "")
    if not user:
        raise ValueError("Tibero connection string is missing a user")
    return {
        "host": parsed.hostname,
        "port": parsed.port or DEFAULT_PORT,
        "sid": sid,
        "user": user,
        "password": unquote(parsed.password or ""),
    }


def _driver_jar() -> str:
    """Return the Tibero JDBC jar named by ``TIBERO_JDBC_JAR``.

    Raises:
        ValueError: the variable is unset, or it names no file.
    """
    jar = os.environ.get(JAR_ENV_VAR, "").strip()
    if not jar:
        raise ValueError(
            f"Tibero connections need the Tibero JDBC driver: set {JAR_ENV_VAR} "
            "to the path of tibero6-jdbc.jar (or tibero7-jdbc.jar)."
        )
    if not os.path.isfile(jar):
        raise ValueError(f"{JAR_ENV_VAR} points at {jar!r}, which is not a file")
    return jar


def _visible(schema: Optional[str]) -> bool:
    """Whether *schema* holds user objects rather than the built-in ones."""
    return bool(schema) and schema.upper() not in _SYSTEM_SCHEMAS


def _nullable(value: Optional[str]) -> Optional[bool]:
    """Map JDBC's ``IS_NULLABLE`` text to a boolean; None when undetermined."""
    if not value:
        return None
    return {"YES": True, "NO": False}.get(value.upper())


def _drain(result_set: Any, read: Callable[[Any], tuple]) -> list[tuple]:
    """Read every row of a JDBC ResultSet through *read*, then close it."""
    try:
        rows: list[tuple] = []
        while result_set.next():
            rows.append(read(result_set))
        return rows
    finally:
        result_set.close()


def _expire(statement: Any, expired: threading.Event) -> None:
    """Timer callback: mark the statement overdue and ask the driver to stop it."""
    expired.set()
    try:
        statement.cancel()
    except Exception:
        # The statement may have finished a moment earlier; that is not an error.
        logger.debug("Tibero statement cancel failed", exc_info=True)


def _bind(statement: Any, index: int, value: Any) -> None:
    """Bind one positional parameter (JDBC indexes from 1)."""
    if value is None:
        statement.setNull(index, _JDBC_TYPE_NULL)
    else:
        statement.setObject(index, value)


def _python_value(value: Any) -> Any:
    """Convert one value from ``ResultSet.getObject`` to the Python type pandas expects.

    Numbers follow the rule the other connectors use: a scale-0 decimal is an
    integer, anything else a float. Dates and timestamps keep Java's text form.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, jpype.java.sql.Clob):
        return str(value.getSubString(1, int(value.length())))
    if isinstance(value, jpype.java.sql.Blob):
        return bytes(value.getBytes(1, int(value.length()))).hex()
    if isinstance(value, jpype.java.math.BigDecimal):
        if value.scale() == 0:
            return int(value.toPlainString())
        return float(value.doubleValue())
    if isinstance(
        value,
        (
            jpype.java.lang.Integer,
            jpype.java.lang.Long,
            jpype.java.lang.Short,
            jpype.java.lang.Byte,
        ),
    ):
        return int(value.longValue())
    if isinstance(value, jpype.java.lang.Number):
        return float(value.doubleValue())
    if isinstance(value, jpype.java.lang.Boolean):
        return bool(value.booleanValue())
    if isinstance(value, jpype.JArray):
        return bytes(value).hex()
    return str(value)


def _result_frame(result_set: Any) -> pd.DataFrame:
    """Read a whole JDBC ResultSet into a DataFrame keyed by column label."""
    metadata = result_set.getMetaData()
    width = metadata.getColumnCount()
    columns = [str(metadata.getColumnLabel(i)) for i in range(1, width + 1)]
    rows = []
    while result_set.next():
        rows.append(
            tuple(_python_value(result_set.getObject(i)) for i in range(1, width + 1))
        )
    return pd.DataFrame(rows, columns=columns)


class TiberoDatabase(SQLDatabase):
    """Concrete :class:`SQLDatabase` backed by Tibero's JDBC driver.

    Each call opens its own connection and closes it afterwards, as the MySQL
    connector does, so concurrent queries never share a JDBC session.

    ``execute`` runs statements through the JDBC ``Statement`` API directly
    rather than through JayDeBeApi's cursor, because JayDeBeApi cannot set a
    query timeout before it executes.

    ``supports_read_only`` is not set: whether Tibero honours
    ``SET TRANSACTION READ ONLY`` has not been checked against a live server.
    Give the connection an account whose grants are read-only.
    """

    supports_statement_timeout = True

    def __init__(self, connection_string: str) -> None:
        self._settings = _parse_connection_string(connection_string)
        self.ping()

    @property
    def dialect(self) -> str:
        """Tibero's SQL is Oracle-compatible, so sqlglot's Oracle dialect fits."""
        return "oracle"

    @property
    def database_name(self) -> str:
        return str(self._settings["sid"])

    # ------------------------------------------------------------------
    # Connections
    # ------------------------------------------------------------------

    def _open(self) -> Any:
        """Open a JayDeBeApi connection, starting the JVM on first use."""
        settings = self._settings
        host, port, sid = settings["host"], settings["port"], settings["sid"]
        url = f"jdbc:tibero:thin:@{host}:{port}:{sid}"
        properties = {"user": settings["user"], "password": settings["password"]}
        jar = _driver_jar()
        with _connect_lock:
            return jaydebeapi.connect(DRIVER_CLASS, url, properties, jars=jar)

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        connection = self._open()
        try:
            yield connection
        finally:
            connection.close()

    def ping(self) -> None:
        with self._connection():
            pass

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(
        self,
        sql: str,
        parameters: Optional[list] = None,
        *,
        timeout_s: float | None = None,
    ) -> pd.DataFrame:
        """Run *sql* and return its rows; a statement without rows gives an empty frame.

        With *timeout_s*, the statement is stopped after that many seconds. The
        cap is set twice: ``setQueryTimeout`` asks the driver to enforce it, and a
        timer calls ``Statement.cancel`` in case the driver does not.

        Raises:
            StatementTimeout: the statement was stopped at the cap.
        """
        with self._connection() as connection:
            statement = connection.jconn.prepareStatement(sql)
            expired = threading.Event()
            timer: threading.Timer | None = None
            started = time.monotonic()
            try:
                if timeout_s is not None:
                    # JDBC counts whole seconds, and 0 means "no limit".
                    statement.setQueryTimeout(max(1, math.ceil(timeout_s)))
                    timer = threading.Timer(timeout_s, _expire, (statement, expired))
                    timer.daemon = True
                    timer.start()
                for index, value in enumerate(parameters or [], start=1):
                    _bind(statement, index, value)
                if not statement.execute():
                    return pd.DataFrame()
                result_set = statement.getResultSet()
                try:
                    return _result_frame(result_set)
                finally:
                    result_set.close()
            except Exception as exc:
                # The driver reports a cancelled statement as an ordinary SQL
                # error, so the timer's flag, or the clock, is what identifies it.
                if timeout_s is not None and (
                    expired.is_set() or time.monotonic() - started >= timeout_s
                ):
                    raise StatementTimeout.since(timeout_s, started) from exc
                raise
            finally:
                if timer is not None:
                    timer.cancel()
                statement.close()

    # ------------------------------------------------------------------
    # Schema introspection
    # ------------------------------------------------------------------

    @staticmethod
    def _table_rows(connection: Any) -> list[tuple[str, str, str]]:
        """Return ``(schema, name, jdbc_type)`` for each visible table and view."""
        metadata = connection.jconn.getMetaData()
        rows = _drain(
            metadata.getTables(None, None, "%", None),
            lambda rs: (
                rs.getString("TABLE_SCHEM"),
                rs.getString("TABLE_NAME"),
                rs.getString("TABLE_TYPE"),
            ),
        )
        return sorted(
            (schema, name, kind)
            for schema, name, kind in rows
            if _visible(schema) and name and kind in ("TABLE", "VIEW")
        )

    def _describable_rows(self, connection: Any) -> list[tuple[str, str, str]]:
        """Return the visible relations that JDBC can describe, dropping the rest.

        A relation listed with no columns breaks the contract enforced by
        :func:`auto_ontology.catalog.extract._validate_relation_column_coverage`.
        Tibero produces these for views whose definitions are invalid: the
        dictionary still holds their text, but JDBC returns no columns for them.
        They are dropped here, from tables and views alike, with a warning. If
        every listed relation is undescribable the cause is scope-wide (a dead
        session, a revoked grant), so that is raised instead of ingesting an
        empty catalog, as the Kyuubi connector does.

        Nothing is cached, so this reads the column metadata once per call.
        """
        listed = self._table_rows(connection)
        metadata = connection.jconn.getMetaData()
        described = {
            (schema, name)
            for schema, name in _drain(
                metadata.getColumns(None, None, "%", "%"),
                lambda rs: (rs.getString("TABLE_SCHEM"), rs.getString("TABLE_NAME")),
            )
            if _visible(schema)
        }
        kept = [row for row in listed if (row[0], row[1]) in described]
        skipped = [
            f"{schema}.{name}"
            for schema, name, _kind in listed
            if (schema, name) not in described
        ]
        if skipped and not kept:
            raise IncompleteCatalogExtractionError(
                f"Tibero listed {len(skipped)} relation(s) and could not describe "
                f"any of them: {', '.join(skipped[:10])}"
                f"{'' if len(skipped) <= 10 else f' (+{len(skipped) - 10} more)'}. "
                "Refusing to ingest an empty catalog."
            )
        if skipped:
            logger.warning(
                "Skipped %d Tibero relation(s) whose columns could not be read: %s",
                len(skipped),
                ", ".join(skipped),
            )
        return kept

    def get_tables(self) -> pd.DataFrame:
        with self._connection() as connection:
            rows = [
                (
                    schema,
                    name,
                    TableTypes.VIEW if kind == "VIEW" else TableTypes.BASE_TABLE,
                )
                for schema, name, kind in self._describable_rows(connection)
            ]
        return pd.DataFrame(rows, columns=["table_schema", "table_name", "table_type"])

    def get_columns(self) -> pd.DataFrame:
        with self._connection() as connection:
            metadata = connection.jconn.getMetaData()
            rows = _drain(
                metadata.getColumns(None, None, "%", "%"),
                lambda rs: (
                    rs.getString("TABLE_SCHEM"),
                    rs.getString("TABLE_NAME"),
                    rs.getString("COLUMN_NAME"),
                    rs.getString("TYPE_NAME"),
                    _nullable(rs.getString("IS_NULLABLE")),
                    rs.getInt("ORDINAL_POSITION"),
                ),
            )
        frame = pd.DataFrame(
            [row for row in rows if _visible(row[0])],
            columns=[
                "table_schema",
                "table_name",
                "column_name",
                "data_type",
                "is_nullable",
                "ordinal_position",
            ],
        )
        return frame.sort_values(
            ["table_schema", "table_name", "ordinal_position"]
        ).reset_index(drop=True)

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        # Query history is not read. Schema ingestion does not need it, and the
        # Tibero view that would hold it has not been checked on a live server.
        return pd.DataFrame(columns=["end_time", "query_text"])

    def get_views(self) -> pd.DataFrame:
        with self._connection() as connection:
            kept = {
                (schema, name)
                for schema, name, _kind in self._describable_rows(connection)
            }
            statement = connection.jconn.createStatement()
            try:
                rows = _drain(
                    statement.executeQuery(_VIEWS_SQL),
                    lambda rs: (
                        rs.getString("OWNER"),
                        rs.getString("VIEW_NAME"),
                        rs.getString("TEXT"),
                    ),
                )
            finally:
                statement.close()
        frame = pd.DataFrame(
            [row for row in rows if _visible(row[0]) and (row[0], row[1]) in kept],
            columns=["table_schema", "table_name", "view_definition"],
        )
        return frame.sort_values(["table_schema", "table_name"]).reset_index(drop=True)

    def get_pks(self) -> pd.DataFrame:
        with self._connection() as connection:
            metadata = connection.jconn.getMetaData()
            rows: list[tuple] = []
            for schema, name, kind in self._table_rows(connection):
                if kind != "TABLE":
                    continue
                rows.extend(
                    _drain(
                        metadata.getPrimaryKeys(None, schema, name),
                        lambda rs: (
                            rs.getString("TABLE_SCHEM"),
                            rs.getString("TABLE_NAME"),
                            rs.getString("COLUMN_NAME"),
                            rs.getInt("KEY_SEQ"),
                        ),
                    )
                )
        frame = pd.DataFrame(
            rows,
            columns=["table_schema", "table_name", "column_name", "ordinal_position"],
        )
        return frame.sort_values(
            ["table_schema", "table_name", "ordinal_position"]
        ).reset_index(drop=True)

    def get_fks(self) -> pd.DataFrame:
        with self._connection() as connection:
            metadata = connection.jconn.getMetaData()
            rows: list[tuple] = []
            for schema, name, kind in self._table_rows(connection):
                if kind != "TABLE":
                    continue
                rows.extend(
                    _drain(
                        metadata.getImportedKeys(None, schema, name),
                        lambda rs: (
                            rs.getString("FKTABLE_SCHEM"),
                            rs.getString("FKTABLE_NAME"),
                            rs.getString("FKCOLUMN_NAME"),
                            rs.getString("PKTABLE_SCHEM"),
                            rs.getString("PKTABLE_NAME"),
                            rs.getString("PKCOLUMN_NAME"),
                        ),
                    )
                )
        frame = pd.DataFrame(
            rows,
            columns=[
                "table_schema",
                "table_name",
                "column_name",
                "referenced_schema",
                "referenced_table",
                "referenced_column",
            ],
        )
        return frame.sort_values(
            ["table_schema", "table_name", "column_name"]
        ).reset_index(drop=True)

    def close(self) -> None:
        """No-op: every call owns and closes its own connection."""
