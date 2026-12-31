import asyncio
import json
import math
import os
import uuid
from collections.abc import AsyncIterator, Mapping
from datetime import datetime, timedelta, timezone
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
import pytest_asyncio
from fastapi import Request
from prisma.errors import PrismaError

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_endpoints.team_callback_endpoints import disable_team_logging
from litellm.proxy.management_endpoints.team_endpoints import _MaxBudgetGuard, _write_team_update
from litellm.proxy.utils import PrismaClient
from tests.integration._support.client import eventually
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_prisma


@pytest_asyncio.fixture(loop_scope="function")
async def team() -> AsyncIterator[tuple[PrismaClient, str]]:
    team_id: Final = f"integration-tool-block-{uuid.uuid4().hex}"
    try:
        write_rows(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, team_alias, metadata) VALUES (%s, %s, %s::jsonb)',
            (team_id, "before", json.dumps({"region": "us", "blocked_ai_tools": ["copilot"]})),
        )
        async with connected_proxy_prisma() as client:
            yield client, team_id
    finally:
        write_rows('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_since_read", "sent", "kept"),
    [
        (
            {"region": "us", "blocked_ai_tools": ["cursor"]},
            {"region": "eu", "blocked_ai_tools": ["copilot"]},
            {"region": "eu", "blocked_ai_tools": ["cursor"]},
        ),
        (
            {"region": "us", "blocked_ai_tools": ["cursor"]},
            {"region": "eu"},
            {"region": "eu", "blocked_ai_tools": ["cursor"]},
        ),
        ({"region": "us"}, {"region": "eu", "blocked_ai_tools": ["copilot"]}, {"region": "eu"}),
        (
            {"region": "us", "blocked_ai_tools": [1, "cursor", None, {"tool": "codex"}, "copilot"]},
            {"region": "eu"},
            {"region": "eu", "blocked_ai_tools": ["cursor", "copilot"]},
        ),
        ({"region": "us", "blocked_ai_tools": "copilot"}, {"region": "eu"}, {"region": "eu"}),
        ({"region": "us", "blocked_ai_tools": [1, None]}, {"region": "eu"}, {"region": "eu"}),
    ],
    ids=[
        "admin-replaced-the-block",
        "admin-added-the-block",
        "admin-cleared-the-block",
        "only-text-entries-kept",
        "not-a-list-dropped",
        "no-text-entries-dropped",
    ],
)
async def test_team_metadata_write_keeps_the_block_stored_when_the_write_runs(
    team: tuple[PrismaClient, str],
    stored_since_read: Mapping[str, object],
    sent: Mapping[str, object],
    kept: Mapping[str, object],
) -> None:
    client, team_id = team
    write_rows(
        'UPDATE "LiteLLM_TeamTable" SET metadata = %s::jsonb WHERE team_id = %s',
        (json.dumps(stored_since_read), team_id),
    )

    row: Final = await _write_team_update(
        client,
        team_id,
        {"team_id": team_id, "team_alias": "after", "metadata": json.dumps(sent)},
        None,
        None,
        keeps_stored_block=True,
    )

    assert row is not None
    assert (row.team_alias, row.metadata) == ("after", kept)
    assert read_rows('SELECT team_alias, metadata FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,)) == [
        {"team_alias": "after", "metadata": kept}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "metadata", "max_budget_guard"),
    [
        ({"region": "us", "blocked_ai_tools": ["copilot"]}, json.dumps({"owner": "a\u0000b"}), None),
        ({"region": "us"}, None, None),
        (
            {"region": "us", "blocked_ai_tools": ["copilot"]},
            json.dumps({"owner": "a\u0000b"}),
            _MaxBudgetGuard(max_budget=None, organization_id=None),
        ),
    ],
    ids=["nul-character-in-metadata", "null-metadata-on-an-unblocked-team", "with-a-max-budget-guard"],
)
async def test_team_write_whose_metadata_statement_fails_saves_none_of_its_other_fields(
    team: tuple[PrismaClient, str],
    stored: Mapping[str, object],
    metadata: str | None,
    max_budget_guard: _MaxBudgetGuard | None,
) -> None:
    client, team_id = team
    write_rows('UPDATE "LiteLLM_TeamTable" SET metadata = %s::jsonb WHERE team_id = %s', (json.dumps(stored), team_id))

    with pytest.raises(PrismaError):
        await _write_team_update(
            client,
            team_id,
            {"team_id": team_id, "team_alias": "after", "tpm_limit": 77, "metadata": metadata},
            max_budget_guard,
            None,
            keeps_stored_block=True,
        )

    assert read_rows(
        'SELECT team_alias, tpm_limit, metadata FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,)
    ) == [{"team_alias": "before", "tpm_limit": None, "metadata": stored}]


def _in_new_york(database_url: str) -> str:
    parts: Final = urlsplit(database_url)
    session_zone: Final = "options=-c%20TimeZone%3DAmerica%2FNew_York"
    return urlunsplit(parts._replace(query="&".join(filter(None, (parts.query, session_zone)))))


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _down_to_the_millisecond(moment: datetime) -> datetime:
    return moment.replace(microsecond=moment.microsecond // 1000 * 1000)


def _up_to_the_millisecond(moment: datetime) -> datetime:
    return moment.replace(microsecond=0) + timedelta(milliseconds=math.ceil(moment.microsecond / 1000))


@pytest.mark.asyncio
async def test_team_metadata_write_stamps_updated_at_in_utc_when_the_session_is_not_in_utc(
    team: tuple[PrismaClient, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, team_id = team
    database_url: Final = os.environ["DATABASE_URL"]
    monkeypatch.setenv("DATABASE_URL", _in_new_york(database_url))

    async with connected_proxy_prisma() as client:
        assert await client.db.query_raw("SHOW TimeZone") == [{"TimeZone": "America/New_York"}]
        before: Final = _down_to_the_millisecond(_utc_now())
        _ = await _write_team_update(
            client,
            team_id,
            {"team_id": team_id, "metadata": json.dumps({"region": "eu"})},
            None,
            None,
            keeps_stored_block=True,
        )
        after: Final = _up_to_the_millisecond(_utc_now())

    stored: Final = read_rows(
        'SELECT updated_at::text AS updated_at FROM "LiteLLM_TeamTable" WHERE team_id = %s',
        (team_id,),
        database_url=database_url,
    )
    assert before <= datetime.fromisoformat(str(stored[0]["updated_at"])) <= after


def _sessions_blocked_by(blocker_pid: int) -> list[dict[str, object]]:
    return [
        dict(row)
        for row in read_rows(
            "SELECT pid FROM pg_stat_activity WHERE %s::int = ANY(pg_blocking_pids(pid))", (str(blocker_pid),)
        )
    ]


@pytest.mark.asyncio
async def test_team_callback_write_keeps_a_block_an_admin_stored_while_it_waited_for_the_row(
    team: tuple[PrismaClient, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, team_id = team
    monkeypatch.setattr(proxy_server, "prisma_client", client)

    with psycopg.connect(os.environ["DATABASE_URL"]) as admin:
        _ = admin.execute(
            'UPDATE "LiteLLM_TeamTable" SET metadata = metadata || %s::jsonb WHERE team_id = %s',
            (json.dumps({"blocked_ai_tools": ["cursor"]}), team_id),
        )
        disabling: Final = asyncio.create_task(
            disable_team_logging(
                http_request=Request(scope={"type": "http", "method": "POST", "headers": []}),
                team_id=team_id,
                user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
                litellm_changed_by=None,
            )
        )
        _ = await asyncio.to_thread(
            eventually, lambda: _sessions_blocked_by(admin.info.backend_pid), lambda blocked: len(blocked) == 1
        )
        admin.commit()
    _ = await disabling

    stored: Final = read_rows('SELECT metadata FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,))
    metadata: Final = stored[0]["metadata"]
    assert isinstance(metadata, dict)
    assert (metadata["region"], metadata["blocked_ai_tools"], metadata["logging"]) == ("us", ["cursor"], [])
