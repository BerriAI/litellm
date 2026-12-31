import asyncio
import json
import os
import uuid
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
import pytest_asyncio
from prisma.errors import PrismaError

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_endpoints.common_utils import BlockedAiToolsWrite
from litellm.proxy.management_endpoints.internal_user_endpoints import _write_user_update
from litellm.proxy.management_endpoints.scim.scim_v2 import patch_user
from litellm.types.proxy.management_endpoints.scim_v2 import SCIMPatchOp, SCIMPatchOperation
from litellm.proxy.utils import PrismaClient
from tests.integration._support.client import eventually
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_prisma

_ADMIN_WRITE_LEAVING_THE_BLOCK_OUT: Final = BlockedAiToolsWrite(
    UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN), "user", None, False
)
_STORED: Final = {"region": "us", "blocked_ai_tools": ["copilot"]}


@pytest.fixture
def user_id() -> Iterator[str]:
    created: Final = f"integration-tool-block-{uuid.uuid4().hex}"
    database_url: Final = os.environ["DATABASE_URL"]
    try:
        write_rows(
            'INSERT INTO "LiteLLM_UserTable" (user_id, user_alias, metadata) VALUES (%s, %s, %s::jsonb)',
            (created, "before", json.dumps(_STORED)),
            database_url=database_url,
        )
        yield created
    finally:
        write_rows('DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s', (created,), database_url=database_url)


@pytest_asyncio.fixture(loop_scope="function")
async def user(user_id: str) -> AsyncIterator[tuple[PrismaClient, str]]:
    async with connected_proxy_prisma() as client:
        yield client, user_id


def _stored_user(user_id: str, database_url: str | None = None) -> list[dict[str, object]]:
    return [
        dict(row)
        for row in read_rows(
            'SELECT user_alias, max_budget, metadata FROM "LiteLLM_UserTable" WHERE user_id = %s',
            (user_id,),
            database_url=database_url,
        )
    ]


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
async def test_user_metadata_write_keeps_the_block_stored_when_the_write_runs(
    user: tuple[PrismaClient, str],
    stored_since_read: Mapping[str, object],
    sent: Mapping[str, object],
    kept: Mapping[str, object],
) -> None:
    client, user_id = user
    write_rows(
        'UPDATE "LiteLLM_UserTable" SET metadata = %s::jsonb WHERE user_id = %s',
        (json.dumps(stored_since_read), user_id),
    )

    written: Final = await _write_user_update(
        client,
        user_id,
        {"user_id": user_id, "user_alias": "after", "metadata": dict(sent)},
        None,
        _ADMIN_WRITE_LEAVING_THE_BLOCK_OUT,
    )

    assert written is not None
    row: Final = written["data"]
    assert (row.user_alias, row.metadata) == ("after", kept)
    assert _stored_user(user_id) == [{"user_alias": "after", "max_budget": None, "metadata": kept}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "fields"),
    [
        (_STORED, {"user_alias": "after", "metadata": {"owner": "a\u0000b"}}),
        (_STORED, {"user_alias": "after", "max_budget": 5.0, "metadata": {"owner": "a\u0000b"}}),
        ({"region": "us"}, {"user_alias": "after", "metadata": None}),
    ],
    ids=["nul-character-in-metadata", "with-a-budget-field", "null-metadata-on-an-unblocked-user"],
)
async def test_user_write_whose_metadata_statement_fails_saves_none_of_its_other_fields(
    user: tuple[PrismaClient, str], stored: Mapping[str, object], fields: Mapping[str, object]
) -> None:
    client, user_id = user
    write_rows('UPDATE "LiteLLM_UserTable" SET metadata = %s::jsonb WHERE user_id = %s', (json.dumps(stored), user_id))

    with pytest.raises(PrismaError):
        await _write_user_update(
            client, user_id, {"user_id": user_id, **fields}, None, _ADMIN_WRITE_LEAVING_THE_BLOCK_OUT
        )

    assert _stored_user(user_id) == [{"user_alias": "before", "max_budget": None, "metadata": stored}]


def _single_connection(database_url: str) -> str:
    parts: Final = urlsplit(database_url)
    return urlunsplit(
        parts._replace(query="&".join(filter(None, (parts.query, "connection_limit=1&pool_timeout=30"))))
    )


def _wait_until_the_connection_is_held(database_url: str) -> None:
    eventually(
        lambda: read_rows(
            "SELECT pid FROM pg_stat_activity WHERE datname = current_database() AND wait_event = 'PgSleep'",
            (),
            database_url=database_url,
        ),
        lambda sleeping: len(sleeping) == 1,
    )


@pytest.mark.asyncio
async def test_user_write_waits_for_a_busy_connection_instead_of_failing_to_start_a_transaction(
    user_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    monkeypatch.setenv("DATABASE_URL", _single_connection(database_url))
    async with connected_proxy_prisma() as client:
        held: Final = asyncio.create_task(client.db.query_raw("SELECT 1 AS held FROM pg_sleep(6)"))
        await asyncio.to_thread(_wait_until_the_connection_is_held, database_url)

        written: Final = await _write_user_update(
            client,
            user_id,
            {"user_id": user_id, "user_alias": "after", "metadata": {"region": "eu"}},
            None,
            _ADMIN_WRITE_LEAVING_THE_BLOCK_OUT,
        )
        await held

    assert written is not None
    assert _stored_user(user_id, database_url) == [
        {"user_alias": "after", "max_budget": None, "metadata": {"region": "eu", "blocked_ai_tools": ["copilot"]}}
    ]


def _sessions_blocked_by(blocker_pid: int) -> list[dict[str, object]]:
    return [
        dict(row)
        for row in read_rows(
            "SELECT pid FROM pg_stat_activity WHERE %s::int = ANY(pg_blocking_pids(pid))", (str(blocker_pid),)
        )
    ]


@pytest.mark.asyncio
async def test_scim_user_patch_keeps_a_block_an_admin_stored_while_it_waited_for_the_row(
    user: tuple[PrismaClient, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, user_id = user
    monkeypatch.setattr(proxy_server, "prisma_client", client)

    with psycopg.connect(os.environ["DATABASE_URL"]) as admin:
        _ = admin.execute(
            'UPDATE "LiteLLM_UserTable" SET metadata = metadata || %s::jsonb WHERE user_id = %s',
            (json.dumps({"blocked_ai_tools": ["cursor"]}), user_id),
        )
        patching: Final = asyncio.create_task(
            patch_user(
                user_id=user_id,
                patch_ops=SCIMPatchOp(Operations=[SCIMPatchOperation(op="replace", path="displayName", value="after")]),
            )
        )
        _ = await asyncio.to_thread(
            eventually, lambda: _sessions_blocked_by(admin.info.backend_pid), lambda blocked: len(blocked) == 1
        )
        admin.commit()
    _ = await patching

    assert _stored_user(user_id) == [
        {
            "user_alias": "after",
            "max_budget": None,
            "metadata": {"region": "us", "scim_metadata": {}, "blocked_ai_tools": ["cursor"]},
        }
    ]
