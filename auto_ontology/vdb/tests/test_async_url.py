# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The async engine URL must be one asyncpg accepts.

asyncpg takes ``ssl`` where libpq takes ``sslmode``, and an unknown query key
fails at connect time, not at configuration time. These tests pin the rewrite.
"""

from __future__ import annotations

import pytest

from auto_ontology.vdb.postgres import _to_async_url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "postgresql://user:secret@db.example.com:5432/app?sslmode=require",
            "postgresql+asyncpg://user:secret@db.example.com:5432/app?ssl=require",
        ),
        (
            "postgres://user:secret@db.example.com/app?sslmode=verify-full&connect_timeout=5",
            "postgresql+asyncpg://user:secret@db.example.com/app?ssl=verify-full&connect_timeout=5",
        ),
        (
            "postgresql://user:secret@localhost:5432/app",
            "postgresql+asyncpg://user:secret@localhost:5432/app",
        ),
    ],
)
def test_sslmode_becomes_ssl_for_asyncpg(url: str, expected: str) -> None:
    assert _to_async_url(url) == expected


def test_an_encoded_password_is_left_as_it_was() -> None:
    url = "postgresql://user:p%40ss%3Fword%23@db.example.com/app?sslmode=require"

    result = _to_async_url(url)

    assert "p%40ss%3Fword%23" in result
    assert result.endswith("?ssl=require")


def test_a_url_that_already_names_a_driver_is_unchanged() -> None:
    url = "postgresql+asyncpg://user:secret@localhost/app?sslmode=require"

    assert _to_async_url(url) == url
