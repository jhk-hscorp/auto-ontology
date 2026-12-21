# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Alembic environment for the Auto Ontology catalog/semantic schema.

**Scoped to one schema, deliberately.** Three systems share this database:
Prisma owns ``frontend`` (and ``prisma db push`` reconciles drift there on every
deploy), ``langchain_postgres`` owns ``vdb``, and this owns ``auto_ontology``.
Without ``include_object`` filtering, autogenerate would see the other two as "not
in my metadata" and cheerfully emit ``DROP TABLE`` for the user table and the
vector store. That is the single most destructive mistake available here, so the
filter is not an optimisation.

The connection URL comes from ``POSTGRES_*`` via the same helper the rest of the
codebase uses, rather than ``alembic.ini`` — one source of truth, and no
credentials in a committed file.
"""

from __future__ import annotations

import logging
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from auto_ontology.dal.schema import METADATA
from auto_ontology.dal.session import sqlalchemy_url
from auto_ontology.env import load_env
from auto_ontology.infra.postgres import APP_SCHEMA
from auto_ontology.vdb import VECTOR_COLLECTIONS

load_env()

config = context.config
# `%` doubled: set_main_option goes through ConfigParser, which applies
# pyformat interpolation, so a password containing a percent sign raises
# "invalid interpolation syntax" and alembic dies before running anything --
# on a password SQLAlchemy itself accepts.
config.set_main_option("sqlalchemy.url", sqlalchemy_url().replace("%", "%%"))

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

logger = logging.getLogger(__name__)

target_metadata = METADATA

#: Sentinel for "this object did not carry a schema at all", distinct from the
#: schema *being* None (which means the default schema, i.e. ours).
_MISSING = object()


def _belongs_to_a_vector_collection(obj, type_: str) -> bool:
    """True for a table, column, index or constraint of a vector collection.

    The collections live in the application schema, so the schema test below
    cannot tell them from the relational tables. Their names can.
    """
    if type_ == "table":
        table_name = getattr(obj, "name", None)
    else:
        parent = getattr(obj, "table", None)
        table_name = (
            parent if isinstance(parent, str) else getattr(parent, "name", None)
        )
    return table_name in VECTOR_COLLECTIONS


def include_object(obj, name, type_, reflected, compare_to) -> bool:
    """Consider only objects in the connection's default schema.

    This is what keeps autogenerate away from the two schemas Auto Ontology does not own:
    Prisma's ``frontend`` and langchain_postgres' ``vdb``. Both are reflected and
    reach this function; without the filter they are tables Alembic can see but
    cannot find in ``METADATA``, and it would faithfully emit ``drop_table`` for
    every one of them.

    The corollary: anything created in ``auto_ontology`` by something other than a
    migration *will* be proposed for deletion, because from here it is
    indistinguishable from a table someone removed from the model. That is the
    intended reading -- ``auto_ontology`` is Auto Ontology's -- but it means a stray
    table is a loaded footgun rather than a curiosity.

    Alembic passes a wide range of objects through here — tables, columns,
    indexes, constraints — and they do not agree on how to reach their schema.
    Some carry ``.schema`` directly; some carry a ``.table`` that is itself a
    ``Table``; and some carry a ``.table`` that is only its *name*, as a string.
    Assuming the second shape raises ``'str' object has no attribute 'schema'``
    on the third.

    The default is to *exclude*: an object whose schema cannot be established is
    not ours, and letting it through risks autogenerate proposing a drop against
    somebody else's tables — the one outcome this filter exists to prevent.
    """
    if _belongs_to_a_vector_collection(obj, type_):
        return False
    # `_MISSING`, not None: None is a *meaningful* schema here -- it is how both
    # SQLAlchemy and Alembic spell "the default schema", which is ours. Using
    # None as the not-found marker too would make an object with no schema at all
    # indistinguishable from one explicitly in the default schema.
    schema = getattr(obj, "schema", _MISSING)
    if schema is _MISSING:
        parent = getattr(obj, "table", None)
        schema = getattr(parent, "schema", _MISSING)
    if schema is _MISSING:
        # Constraints and indexes reached before their parent is resolved fall
        # here. Keep them only if the migration context is already scoped to us.
        return type_ not in {"table", "column"}
    # Both sides spell the default schema as None: the MetaData is unqualified,
    # and Alembic normalises a reflected default-schema table to None too. The
    # schemas Auto Ontology does not own -- `frontend` and `vdb` -- come back named, so
    # this single test is the whole filter.
    return schema is None


def _configure(**kwargs) -> None:
    context.configure(
        target_metadata=target_metadata,
        include_object=include_object,
        include_schemas=True,
        version_table="alembic_version",
        # Deliberately no `version_table_schema`. Naming the default schema while the
        # MetaData is unqualified makes Alembic fail to recognise its own version
        # table during autogenerate -- reflection reports the default schema as
        # None, the configured value says "auto_ontology", they do not match, and the
        # table is treated as drift. The generated migration then contained
        # `op.drop_table('alembic_version')` in *upgrade*, i.e. the migration
        # deletes the record of which migrations have run. Left unset it resolves
        # through the connection's search_path, to the same place the tables go.
        #
        # Without this a changed column type is silently ignored by
        # autogenerate, which is worse than a false positive.
        compare_type=True,
        compare_server_default=True,
        **kwargs,
    )


def run_migrations_offline() -> None:
    _configure(
        url=config.get_main_option("sqlalchemy.url"),
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        # The search_path is pinned on this connection, the same way the DAL
        # engine pins its own (auto_ontology/dal/session.py). It is not set on the
        # role: `ALTER ROLE ... SET` would change the default for every schema the
        # role serves, and this role also owns other projects' schemas here. A
        # pin on the connection needs no privilege, so it cannot fail silently.
        connect_args={"options": f"-c search_path={APP_SCHEMA}"},
    )

    with connectable.connect() as connection:
        # The schema must exist before the first migration runs, because Alembic
        # creates its own `alembic_version` table in the search path's schema
        # before any migration executes. Nothing else creates it on a fresh
        # database.
        #
        # `CREATE SCHEMA IF NOT EXISTS` checks database CREATE privilege even when
        # the schema is already there, and the project role does not have it on
        # Azure, so the statement is run only when the schema is missing.
        present = connection.exec_driver_sql(
            "SELECT 1 FROM pg_namespace WHERE nspname = %(name)s",
            {"name": APP_SCHEMA},
        ).first()
        if present is None:
            connection.exec_driver_sql(f"CREATE SCHEMA IF NOT EXISTS {APP_SCHEMA}")
        connection.commit()

        _configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
