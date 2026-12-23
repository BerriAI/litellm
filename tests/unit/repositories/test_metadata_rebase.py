import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import pytest
from pydantic import JsonValue

from litellm.repositories.metadata_rebase import rebase_metadata_update


@dataclass(frozen=True, slots=True)
class _StoredRows:
    rows: Sequence[Mapping[str, JsonValue]]
    locked: list[tuple[str, str]] = field(default_factory=list)

    async def query_raw(self, query: str, row_id: str) -> Sequence[Mapping[str, JsonValue]]:
        self.locked.append((query, row_id))
        return self.rows


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("read", "requested", "stored_now", "written"),
    [
        pytest.param(
            {"a": 1}, {"a": 1, "b": 2}, {"a": 1, "c": 3}, {"a": 1, "b": 2, "c": 3}, id="adds-beside-a-newer-key"
        ),
        pytest.param({"a": 1}, {"a": 2}, {"a": 5, "c": 3}, {"a": 2, "c": 3}, id="its-own-change-wins"),
        pytest.param({"a": 1, "b": 2}, {"a": 1}, {"a": 5, "b": 2}, {"a": 5}, id="removes-only-what-it-removed"),
        pytest.param(None, {"b": 2}, None, {"b": 2}, id="nothing-stored-yet"),
        pytest.param(
            '{"a": 1}', {"a": 1, "b": 2}, '{"a": 1, "c": 3}', {"a": 1, "b": 2, "c": 3}, id="metadata-as-json-text"
        ),
    ],
)
async def test_update_carries_only_the_metadata_keys_it_changed_onto_the_stored_row(
    read: JsonValue, requested: dict[str, JsonValue], stored_now: JsonValue, written: dict[str, JsonValue]
) -> None:
    transaction: Final = _StoredRows(rows=[{"metadata": stored_now}])

    rebased: Final = await rebase_metadata_update(
        transaction, "LiteLLM_TeamTable", "team", read, {"metadata": json.dumps(requested), "tpm_limit": 9}
    )

    assert json.loads(str(rebased["metadata"])) == written
    assert rebased["tpm_limit"] == 9
    assert [(row_id, query.endswith("FOR UPDATE")) for query, row_id in transaction.locked] == [("team", True)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("update", "written"),
    [
        pytest.param({"tpm_limit": 9}, {"tpm_limit": 9}, id="no-metadata-sent"),
        pytest.param({"metadata": '{"a": 1}', "tpm_limit": 9}, {"tpm_limit": 9}, id="metadata-as-it-was-read"),
        pytest.param({"metadata": None}, {"metadata": None}, id="metadata-cleared"),
    ],
)
async def test_update_that_changes_no_metadata_key_does_not_lock_or_rewrite_metadata(
    update: dict[str, JsonValue], written: dict[str, JsonValue]
) -> None:
    transaction: Final = _StoredRows(rows=[{"metadata": {"a": 2}}])

    assert await rebase_metadata_update(transaction, "LiteLLM_TeamTable", "team", {"a": 1}, update) == written
    assert transaction.locked == []
