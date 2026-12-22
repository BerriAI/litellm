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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "requested"),
    [
        pytest.param({"a": 1}, {"a": True}, id="number-to-true"),
        pytest.param({"a": False}, {"a": 0}, id="false-to-number"),
        pytest.param({"a": 1}, {"a": 1.0}, id="integer-to-float"),
        pytest.param({"a": {"b": [1]}}, {"a": {"b": [True]}}, id="nested"),
        pytest.param({"a": 1, "b": 2}, {"a": True, "b": 3}, id="beside-another-change"),
    ],
)
async def test_update_keeps_a_value_that_python_calls_equal_but_json_does_not(
    stored: dict[str, JsonValue], requested: dict[str, JsonValue]
) -> None:
    transaction: Final = _StoredRows(rows=[{"metadata": stored}])

    rebased: Final = await rebase_metadata_update(
        transaction, "LiteLLM_TeamTable", "team", stored, {"metadata": json.dumps(requested)}
    )

    assert json.dumps(json.loads(str(rebased["metadata"]))) == json.dumps(requested)


@pytest.mark.asyncio
async def test_metadata_with_its_keys_in_another_order_is_unchanged() -> None:
    transaction: Final = _StoredRows(rows=[{"metadata": {"a": 1, "b": {"c": 1, "d": 2}}}])

    rebased: Final = await rebase_metadata_update(
        transaction,
        "LiteLLM_TeamTable",
        "team",
        {"a": 1, "b": {"c": 1, "d": 2}},
        {"metadata": '{"b": {"d": 2, "c": 1}, "a": 1}'},
    )

    assert rebased == {}
    assert transaction.locked == []
