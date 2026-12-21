# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every connection to the application database names its schema.

The application's tables are referenced without a schema name, so a connection
that does not pin ``search_path`` resolves them through the role's default, which
is ``public`` and is shared with other projects. A plain ``psycopg.connect`` would
then miss the tables, and the call sites that catch their own exceptions would
hide that. This is a source-level scan, because the failure needs no database to
happen.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from auto_ontology.infra import postgres as postgres_infra

_PACKAGE = Path(postgres_infra.__file__).resolve().parents[1]

#: Modules that call ``psycopg.connect`` on purpose, without the application pin.
_ALLOWED = {
    # Defines connect_app, the one place the pin is applied.
    "infra/postgres.py",
    # Pins its own search_path: the vector collections and the extension's schema.
    "vdb/postgres.py",
    # Connects to a user's own source database, which is not this application's.
    "connectors/postgres.py",
}


def test_connect_app_pins_the_application_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_connect(url: str, **kwargs: Any) -> str:
        seen["url"] = url
        seen.update(kwargs)
        return "conn"

    monkeypatch.setattr(postgres_infra.psycopg, "connect", fake_connect)

    assert (
        postgres_infra.connect_app("postgresql://u@h/db", connect_timeout=3) == "conn"
    )
    assert seen["url"] == "postgresql://u@h/db"
    assert seen["options"] == f"-c search_path={postgres_infra.APP_SCHEMA}"
    assert seen["connect_timeout"] == 3


def test_the_application_schema_is_not_public() -> None:
    assert postgres_infra.APP_SCHEMA == "auto_ontology"


def test_every_app_database_connection_is_pinned() -> None:
    offenders = []
    for path in sorted(_PACKAGE.rglob("*.py")):
        relative = path.relative_to(_PACKAGE).as_posix()
        if "tests" in path.parts or relative in _ALLOWED:
            continue
        if "psycopg.connect(" in path.read_text(encoding="utf-8"):
            offenders.append(relative)

    assert offenders == [], (
        "these modules open a raw psycopg connection; use connect_app() so the "
        f"search_path is pinned to the application schema: {offenders}"
    )
