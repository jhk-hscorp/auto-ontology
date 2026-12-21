# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Env-derived Postgres connection config, shared across the codebase.

Not VDB-specific: the server, ingestion service, and dev tools all build the
local Postgres URL from the same ``POSTGRES_*`` env vars via this helper.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import psycopg

#: Schema holding Auto Ontology's own relational tables: the Alembic baseline
#: creates them and the DAL reads and writes them.
#:
#: Not ``public``. The database is shared between projects, one schema each, and
#: ``public`` belongs to no project. The tables are referenced without a schema
#: name, so every connection that serves them must pin its ``search_path`` to
#: this schema: the DAL engine (``auto_ontology.dal.session``), the migration
#: connection (``alembic/env.py``), and any raw connection opened with
#: :func:`connect_app`.
APP_SCHEMA = "auto_ontology"

#: Schema holding the tables Prisma owns (`conversations`, `messages`,
#: `acronyms`, `prompts`, `configurations`, `conversation_analytics`, auth).
#:
#: The backend only ever *reads and writes rows* here -- the shape is Prisma's,
#: declared in `frontend/prisma/schema.prisma`, and Alembic deliberately does not
#: manage it. Every backend statement against these tables must qualify them with
#: this constant.
#:
#: Qualifying is not optional politeness. These tables used to live in `public`
#: and were reached unqualified, which worked only because the role's
#: `search_path` happened to resolve there. When they moved to `frontend` every
#: such statement broke -- and mostly broke *quietly*, because the call sites
#: catch their exceptions: the semantic-compilation flag silently read as
#: disabled, and acronyms and custom prompts silently came back empty. A
#: schema-qualified name cannot fail that way.
FRONTEND_SCHEMA = "auto_ontology_frontend"


def get_postgres_connection_string() -> str:
    """Build the local Postgres URL from ``POSTGRES_*`` env vars.

    ``database`` overrides ``POSTGRES_DATABASE`` when given (useful for
    multi-DB tools that target several databases on the same instance).
    """
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    user = os.environ["POSTGRES_USER"]
    password = os.environ["POSTGRES_PASSWORD"]
    db = os.environ.get("POSTGRES_DATABASE", "auto_ontology")
    url = f"postgresql://{quote(user, safe='')}:{quote(password, safe='')}@{host}:{port}/{db}"
    # Without an explicit mode libpq uses "prefer", which falls back to plaintext
    # when TLS fails. A managed server such as Azure Database for PostgreSQL needs
    # TLS, so set POSTGRES_SSLMODE (for example "require") to make it mandatory.
    sslmode = os.environ.get("POSTGRES_SSLMODE", "").strip()
    if sslmode:
        url += f"?sslmode={quote(sslmode, safe='')}"
    return url


def connect_app(url: str, **kwargs: Any) -> psycopg.Connection:
    """``psycopg.connect`` for Auto Ontology's own tables.

    Pins the connection's ``search_path`` to :data:`APP_SCHEMA`, so unqualified
    table names resolve there and nowhere else. Use this for every raw connection
    that touches the application's tables; a plain ``psycopg.connect`` would fall
    back to the role's default search path, which is not ours.
    """
    kwargs.setdefault("options", f"-c search_path={APP_SCHEMA}")
    return psycopg.connect(url, **kwargs)
