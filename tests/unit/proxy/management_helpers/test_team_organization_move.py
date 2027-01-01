from collections.abc import Sequence
from typing import Final

import pytest

from litellm.proxy.management_helpers.team_organization_move import (
    AuthorizedOrganization,
    TeamKeysMoved,
    TeamOrganizationChange,
    TeamOrganizationMoved,
    move_late_team_keys,
    move_team_keys,
)


class _Tx:
    def __init__(self, team_rows: Sequence[object]) -> None:
        self._team_rows: Final = team_rows
        self.key_moves: Final[list[tuple[object, ...]]] = []

    async def query_raw(self, query: str, *args: object) -> Sequence[object]:
        if "SET organization_id" in query:
            self.key_moves.append(args)
            return [{"token": "first"}, {"token": "second"}]
        return self._team_rows if '"LiteLLM_TeamTable"' in query else [{"locked": 1}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("locked", "requested", "authorized_from"),
    (
        pytest.param("old", "new", None, id="proxy-admin"),
        pytest.param("old", "new", AuthorizedOrganization("old"), id="authorized-for-the-locked-organization"),
        pytest.param("old", None, AuthorizedOrganization("old"), id="leaving"),
        pytest.param(None, "new", AuthorizedOrganization(None), id="joining"),
    ),
)
async def test_keys_move_from_the_organization_read_under_the_lock(
    locked: str | None, requested: str | None, authorized_from: AuthorizedOrganization | None
) -> None:
    tx: Final = _Tx([{"organization_id": locked}])

    change: Final = TeamOrganizationChange(requested, authorized_from, auth_cache_ttl_seconds=90)
    assert await move_team_keys(tx, "team", change) == TeamKeysMoved(locked, requested, ("first", "second"))
    assert tx.key_moves == [("team", locked, requested, 90)]


@pytest.mark.asyncio
@pytest.mark.parametrize("locked", (pytest.param("elsewhere", id="another"), pytest.param(None, id="none")))
async def test_a_caller_authorized_for_a_past_organization_moves_nothing(locked: str | None) -> None:
    tx: Final = _Tx([{"organization_id": locked}])

    result: Final = await move_team_keys(
        tx, "team", TeamOrganizationChange("new", AuthorizedOrganization("old"), auth_cache_ttl_seconds=90)
    )

    assert result == TeamOrganizationMoved()
    assert tx.key_moves == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "team_rows",
    (pytest.param([{"organization_id": "new"}], id="already-there"), pytest.param([], id="team-deleted-meanwhile")),
)
async def test_nothing_moves_when_the_team_has_nowhere_to_go(team_rows: Sequence[object]) -> None:
    tx: Final = _Tx(team_rows)

    change: Final = TeamOrganizationChange("new", AuthorizedOrganization("old"), auth_cache_ttl_seconds=90)
    assert await move_team_keys(tx, "team", change) is None
    assert tx.key_moves == []


@pytest.mark.asyncio
@pytest.mark.parametrize("moved_to", (pytest.param("new", id="joining-another"), pytest.param(None, id="leaving")))
async def test_late_keys_move_between_the_same_organizations(moved_to: str | None) -> None:
    db: Final = _Tx([])

    assert await move_late_team_keys(db, "team", TeamKeysMoved("old", moved_to, ())) == ("first", "second")
    assert db.key_moves == [("team", "old", moved_to)]


@pytest.mark.asyncio
async def test_a_team_that_had_no_organization_has_no_late_keys() -> None:
    db: Final = _Tx([])

    assert await move_late_team_keys(db, "team", TeamKeysMoved(None, "new", ("first",))) == ()
    assert db.key_moves == []
