import json
from collections.abc import Mapping, Sequence
from typing import Final

import pytest

from litellm.repositories.budget_limits_repository import preserve_reset_record

_STORED: Final = {"closed": "2030-01-01T00:00:00.000", "sig": "a" * 64}
_FORGED: Final = {"closed": "2030-01-01T00:00:00.000", "sig": "0" * 64}


class _LockedRow:
    """A transaction over one row whose metadata currently holds `stored` as its reset record."""

    def __init__(self, stored: object, exists: bool = True) -> None:
        self.stored: Final = stored
        self.exists: Final = exists
        self.locked: list[tuple[str, tuple[object, ...]]] = []

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        self.locked.append((query, args))
        return [{"record": self.stored}] if self.exists else []

    async def execute_raw(self, query: str, *args: object) -> int:
        return 0


@pytest.mark.asyncio
@pytest.mark.parametrize("as_text", [True, False], ids=["json text", "mapping"])
async def test_a_metadata_replacement_keeps_the_stored_record_instead_of_the_callers_copy(as_text: bool) -> None:
    row: Final = _LockedRow(_STORED)
    replacement: Final = {"team": "edited", "litellm_budget_reset": _FORGED}

    written: Final = await preserve_reset_record(
        row,
        "LiteLLM_TeamTable",
        "team-1",
        {"metadata": json.dumps(replacement) if as_text else replacement, "team_alias": "renamed"},
    )

    metadata: Final = written["metadata"]
    assert isinstance(metadata, str) is as_text
    assert (json.loads(metadata) if isinstance(metadata, str) else metadata) == {
        "team": "edited",
        "litellm_budget_reset": _STORED,
    }
    assert written["team_alias"] == "renamed"
    assert [args for _, args in row.locked] == [("team-1",)]
    assert all(query.rstrip().endswith("FOR UPDATE") for query, _ in row.locked)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [_LockedRow(None), _LockedRow(None, exists=False)],
    ids=["row without a record", "row not created yet"],
)
async def test_a_caller_cannot_set_the_record_when_the_row_has_none(row: _LockedRow) -> None:
    written: Final = await preserve_reset_record(
        row, "LiteLLM_UserTable", "user-1", {"metadata": json.dumps({"litellm_budget_reset": _FORGED, "k": 1})}
    )

    assert json.loads(str(written["metadata"])) == {"k": 1}


@pytest.mark.asyncio
async def test_a_record_the_driver_returns_as_json_text_is_kept_as_an_object() -> None:
    written: Final = await preserve_reset_record(
        _LockedRow(json.dumps(_STORED)), "LiteLLM_VerificationToken", "hashed", {"metadata": {"k": 1}}
    )

    assert written["metadata"] == {"k": 1, "litellm_budget_reset": _STORED}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [{"metadata": "[1, 2]"}, {"metadata": "null"}, {"metadata": ["a"]}, {"metadata": "not json"}, {"spend": 1.0}],
    ids=["json list", "json null", "list", "unparseable text", "no metadata"],
)
async def test_a_write_that_does_not_replace_object_metadata_is_left_as_given_without_locking(
    data: Mapping[str, object],
) -> None:
    row: Final = _LockedRow(_STORED)

    written: Final = await preserve_reset_record(row, "LiteLLM_TeamTable", "team-1", data)

    assert written is data
    assert row.locked == []
