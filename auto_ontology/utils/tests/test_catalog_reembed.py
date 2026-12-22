# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for refreshing catalog Table/Column vectors after an edit."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from auto_ontology.utils import catalog_reembed

_MODULE = "auto_ontology.utils.catalog_reembed"

_TABLES = pd.DataFrame(
    [{"id": "t1", "table_name": "orders", "table_schema": "main", "description": ""}]
)
_COLUMNS = pd.DataFrame(
    [
        {
            "id": cid,
            "table_name": "orders",
            "table_schema": "main",
            "column_name": name,
            "data_type": "INTEGER",
            "description": "",
            "sample_values": [],
        }
        for cid, name in (("c1", "order_id"), ("c2", "total"))
    ]
)


def test_a_column_alone_is_refreshed_through_its_table() -> None:
    vdb = MagicMock()
    vdb.row_ids_for_node.return_value = ["old-c2"]
    with (
        patch(f"{_MODULE}.fetch_parent_table_id_for_column", return_value="t1"),
        patch(
            f"{_MODULE}.fetch_tables_and_columns_by_node_ids",
            return_value=(_TABLES, _COLUMNS, "db"),
        ) as fetch,
        patch(f"{_MODULE}.get_embed_params"),
        patch(f"{_MODULE}.embed_rows", side_effect=lambda rows, *_, **__: rows),
        patch(f"{_MODULE}.get_data_vdb", return_value=vdb),
        patch(f"{_MODULE}.write_embedded_rows") as write,
    ):
        catalog_reembed.refresh_catalog_embeddings(["c2"])

    fetch.assert_called_once_with(["c2", "t1"])
    vdb.delete_by_id.assert_not_called()
    vdb.delete_superseded.assert_called_once_with({"c2": ["old-c2"]})
    (written,) = write.call_args.args[1:]
    assert [row["metadata"]["id"] for row in written] == ["c2"]
    assert write.call_args.kwargs == {"upsert": True}


def _refresh(vdb: MagicMock, node_ids: list[str]) -> None:
    """Run the refresh with the vector store as *vdb*, and the write going through it."""

    def write(target: MagicMock, rows: list, *, upsert: bool = False) -> None:
        target.run(rows, upsert=upsert)

    with (
        patch(f"{_MODULE}.fetch_parent_table_id_for_column", return_value="t1"),
        patch(
            f"{_MODULE}.fetch_tables_and_columns_by_node_ids",
            return_value=(_TABLES, _COLUMNS, "db"),
        ),
        patch(f"{_MODULE}.get_embed_params"),
        patch(f"{_MODULE}.embed_rows", side_effect=lambda rows, *_, **__: rows),
        patch(f"{_MODULE}.get_data_vdb", return_value=vdb),
        patch(f"{_MODULE}.write_embedded_rows", side_effect=write),
    ):
        catalog_reembed.refresh_catalog_embeddings(node_ids)


def test_the_stored_rows_go_only_after_the_new_row_is_written() -> None:
    vdb = MagicMock()
    vdb.row_ids_for_node.side_effect = lambda node_id: [f"old-{node_id}"]

    _refresh(vdb, ["c2"])

    assert [name for name, *_ in vdb.mock_calls] == [
        "row_ids_for_node",
        "run",
        "delete_superseded",
    ]
    assert vdb.run.call_args.kwargs == {"upsert": True}
    assert vdb.delete_superseded.call_args.args[0] == {"c2": ["old-c2"]}


def test_a_failed_write_leaves_the_stored_rows_in_place() -> None:
    vdb = MagicMock()
    vdb.run.side_effect = RuntimeError("connection dropped mid-write")

    with pytest.raises(RuntimeError):
        _refresh(vdb, ["c2"])

    vdb.delete_superseded.assert_not_called()
    vdb.delete_by_id.assert_not_called()
