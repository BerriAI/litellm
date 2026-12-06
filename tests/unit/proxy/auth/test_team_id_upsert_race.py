import asyncio
from typing import Final, NoReturn
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from litellm.proxy._types import LiteLLM_TeamTableCachedObj, NewTeamRequest, ProxyErrorTypes, ProxyException
from litellm.proxy.auth.auth_checks import _get_team_db_check
from litellm.proxy.utils import handle_exception_on_proxy
from litellm.repositories.team_repository import TeamRepository


def _team_row(team_id: str) -> LiteLLM_TeamTableCachedObj:
    return LiteLLM_TeamTableCachedObj.model_validate({"team_id": team_id})


def _raise_wrapped_unique_violation() -> NoReturn:
    from prisma.errors import UniqueViolationError

    try:
        raise UniqueViolationError(
            {"error": {"message": "Unique constraint failed on the fields: (`team_id`)", "code": "P2002"}}
        )
    except UniqueViolationError as err:
        raise handle_exception_on_proxy(err)


@pytest.mark.asyncio
async def test_concurrent_team_id_upsert_recovers_winning_team_from_unique_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    winner: Final = _team_row("race-team")
    created_in_db = False
    read_use_writer_calls: list[bool] = []
    winner_in_create = asyncio.Event()
    loser_in_create = asyncio.Event()
    winner_committed = asyncio.Event()

    async def fake_find(self: object, team_id: str, *, use_writer: bool = False) -> LiteLLM_TeamTableCachedObj | None:
        read_use_writer_calls.append(use_writer)
        if created_in_db and use_writer:
            return winner
        return None

    async def fake_new_team(*, data: NewTeamRequest, **kwargs: object) -> dict[str, object]:
        nonlocal created_in_db
        if not winner_in_create.is_set():
            winner_in_create.set()
            await loser_in_create.wait()
            created_in_db = True
            winner_committed.set()
            return {"team_id": data.team_id}
        loser_in_create.set()
        await winner_committed.wait()
        _raise_wrapped_unique_violation()

    monkeypatch.setattr(TeamRepository, "find_with_model_aliases", fake_find)

    async def run_loser() -> LiteLLM_TeamTableCachedObj | None:
        await winner_in_create.wait()
        return await _get_team_db_check(
            team_id="race-team",
            prisma_client=MagicMock(),
            team_id_upsert=True,
            use_writer=False,
        )

    with patch("litellm.proxy.management_endpoints.team_endpoints.new_team", side_effect=fake_new_team):
        results = await asyncio.gather(
            _get_team_db_check(
                team_id="race-team",
                prisma_client=MagicMock(),
                team_id_upsert=True,
                use_writer=False,
            ),
            run_loser(),
        )

    assert [r.team_id if r else None for r in results] == ["race-team", "race-team"]
    assert read_use_writer_calls == [False, False, True]


@pytest.mark.asyncio
async def test_team_id_upsert_recovers_when_new_team_reports_already_exists_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    winner: Final = _team_row("dup-team")
    reads: Final = AsyncMock(side_effect=[None, winner])
    monkeypatch.setattr(TeamRepository, "find_with_model_aliases", reads)

    def raise_already_exists(**kwargs: object) -> dict[str, object]:
        try:
            raise HTTPException(
                status_code=400,
                detail={"error": "Team id = dup-team already exists. Please use a different team id."},
            )
        except HTTPException as err:
            raise handle_exception_on_proxy(err)

    with patch("litellm.proxy.management_endpoints.team_endpoints.new_team", side_effect=raise_already_exists):
        resolved = await _get_team_db_check(
            team_id="dup-team",
            prisma_client=MagicMock(),
            team_id_upsert=True,
            use_writer=False,
        )

    assert resolved is not None and resolved.team_id == "dup-team"
    assert reads.await_args_list[1].kwargs["use_writer"] is True


@pytest.mark.asyncio
async def test_team_id_upsert_reraises_when_writer_reread_finds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: Final = AsyncMock(side_effect=[None, None])
    monkeypatch.setattr(TeamRepository, "find_with_model_aliases", reads)

    def raise_conflict(**kwargs: object) -> dict[str, object]:
        _raise_wrapped_unique_violation()

    with (
        patch("litellm.proxy.management_endpoints.team_endpoints.new_team", side_effect=raise_conflict),
        pytest.raises(ProxyException),
    ):
        await _get_team_db_check(
            team_id="missing-after-race",
            prisma_client=MagicMock(),
            team_id_upsert=True,
        )

    assert reads.await_count == 2


@pytest.mark.asyncio
async def test_team_id_upsert_does_not_swallow_unrelated_400_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: Final = AsyncMock(return_value=None)
    monkeypatch.setattr(TeamRepository, "find_with_model_aliases", reads)
    unrelated_error: Final = ProxyException(
        message="Team id = 'litellm-dashboard' is reserved",
        type=ProxyErrorTypes.bad_request_error.value,
        param=None,
        code=400,
    )

    with (
        patch("litellm.proxy.management_endpoints.team_endpoints.new_team", side_effect=unrelated_error),
        pytest.raises(ProxyException) as exc_info,
    ):
        await _get_team_db_check(
            team_id="other-team",
            prisma_client=MagicMock(),
            team_id_upsert=True,
        )

    assert exc_info.value is unrelated_error
    assert reads.await_count == 1
