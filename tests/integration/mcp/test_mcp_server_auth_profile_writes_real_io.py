import asyncio
import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Final

import psycopg
import pytest
from fastapi import HTTPException
from redis import Redis

from litellm.caching.redis_cache import RedisCache
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UpdateMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.common_utils.config_sync_pubsub import config_sync_channel, parse_config_change
from litellm.proxy.management_endpoints.mcp_management_endpoints import edit_mcp_server
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.utils import PrismaClient
from litellm.types.mcp_server.auth_profile import StaticAuthProfile
from tests.integration._support.client import eventually
from tests.integration._support.mcp_profile_database import (
    PROFILES,
    create_servers,
    profile_rows,
    server_request,
    store_profiles,
)
from tests.integration._support.redis_process import owned_redis

_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
_REDACTED: Final = tuple(
    {key: value for key, value in profile.items() if "secret" not in key and "token" not in key and key != "client_id"}
    for profile in PROFILES
)


def _stored(profile_database_url: str, server_id: str = "tickets") -> object:
    with psycopg.connect(profile_database_url) as db:
        row = db.execute(
            'SELECT additional_auth FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (server_id,)
        ).fetchone()
    assert row is not None
    return row[0]


def _row(profile_database_url: str, column: str, server_id: str = "tickets") -> object:
    with psycopg.connect(profile_database_url) as db:
        row = db.execute(f'SELECT {column} FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (server_id,)).fetchone()
    assert row is not None
    return row[0]


async def _edit(**fields: object) -> object:  # kwargs-ok: test helper
    return await edit_mcp_server(
        payload=UpdateMCPServerRequest.model_validate({"server_id": "tickets", **fields}),
        user_api_key_dict=_ADMIN,
    )


async def _refused(**fields: object) -> HTTPException:  # kwargs-ok: test helper
    with pytest.raises(HTTPException) as refused:
        await _edit(**fields)
    return refused.value


def _grant(profile_database_url: str, profile: str) -> None:
    with psycopg.connect(profile_database_url, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_auth_profiles) VALUES (%s, %s::jsonb)',
            ("p1", json.dumps({"tickets": profile})),
        )
        db.execute(
            'INSERT INTO "LiteLLM_VerificationToken" (token, key_alias, object_permission_id) VALUES (%s, %s, %s)',
            ("hashed", "billing", "p1"),
        )


@pytest.mark.asyncio
async def test_a_submitted_set_is_stored_encrypted_and_read_back_without_secrets(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))

    response: Final = await _edit(additional_auth=list(PROFILES), description="edited")

    stored: Final = _stored(profile_database_url)
    assert [profile["id"] for profile in stored] == ["bots", "ops"]
    for secret in ("bots-token", "ops-client", "ops-secret"):
        assert secret not in json.dumps(stored)
        assert secret not in response.model_dump_json()
    assert _row(profile_database_url, "description") == "edited"


@pytest.mark.asyncio
async def test_an_edit_that_names_a_profile_without_its_secrets_keeps_the_stored_ciphertext(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))
    before: Final = _stored(profile_database_url)

    await _edit(additional_auth=[{**_REDACTED[0], "id": "BOTS"}, _REDACTED[1]])

    after: Final = _stored(profile_database_url)
    assert [profile["authentication_token"] for profile in after[:1]] == [before[0]["authentication_token"]]
    assert after[1]["client_secret"] == before[1]["client_secret"]


@pytest.mark.asyncio
async def test_leaving_additional_auth_out_keeps_the_set_and_an_empty_list_removes_it(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))
    before: Final = _stored(profile_database_url)

    await _edit(description="no profiles in this edit")
    assert _stored(profile_database_url) == before

    await _edit(additional_auth=[])
    assert _stored(profile_database_url) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("submitted", "complaint"),
    [
        ([{"id": "fresh", "auth_type": "bearer_token"}], "requires authentication_token"),
        (
            [
                {"id": "bots", "auth_type": "bearer_token", "authentication_token": "SECRET-X"},
                {"id": "BOTS", "auth_type": "bearer_token", "authentication_token": "SECRET-X"},
            ],
            "repeats profile id",
        ),
        ([{"id": "default", "auth_type": "bearer_token", "authentication_token": "SECRET-X"}], "default"),
        ([{"id": "bots", "auth_type": "nope", "authentication_token": "SECRET-X"}], "Unknown auth type"),
    ],
    ids=["no-credential", "repeated-id", "reserved-id", "unknown-type"],
)
async def test_an_invalid_set_answers_400_without_its_secrets_and_changes_nothing(
    profile_prisma: PrismaClient, profile_database_url: str, submitted: list[Mapping[str, str]], complaint: str
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))
    before: Final = _stored(profile_database_url)

    refused: Final = await _refused(additional_auth=submitted, description="must not land")

    assert refused.status_code == 400 and complaint in refused.detail["error"]
    assert "SECRET-X" not in json.dumps(refused.detail)
    assert _stored(profile_database_url) == before
    assert _row(profile_database_url, "description") is None


@pytest.mark.asyncio
async def test_removing_a_granted_profile_is_refused_and_removing_an_ungranted_one_is_not(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))
    _grant(profile_database_url, "Bots")
    before: Final = _stored(profile_database_url)

    refused: Final = await _refused(additional_auth=[_REDACTED[1]], description="must not land")
    assert refused.status_code == 409
    assert refused.detail["grants"] == [{"kind": "key", "name": "billing"}]
    assert _stored(profile_database_url) == before and _row(profile_database_url, "description") is None

    await _edit(additional_auth=[_REDACTED[0]])
    assert [profile["id"] for profile in _stored(profile_database_url)] == ["bots"]


@pytest.mark.asyncio
async def test_an_edit_waiting_on_a_busy_server_row_answers_409_and_changes_nothing(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))
    before: Final = _stored(profile_database_url)

    with psycopg.connect(profile_database_url) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        busy = await _refused(additional_auth=[_REDACTED[0]])

    assert (busy.status_code, busy.detail) == (
        409,
        {"error": "Another request is changing this MCP server. Retry in a few seconds."},
    )
    assert _stored(profile_database_url) == before


def _lock_waiters(url: str) -> int:
    with psycopg.connect(url) as db:
        row: Final = db.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND datname = current_database()"
        ).fetchone()
    return 0 if row is None else int(row[0])


@pytest.mark.asyncio
async def test_an_edit_reads_the_stored_set_only_after_it_holds_the_row(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    """A profile added and granted while the edit waits for the row is part of what the edit may not remove."""
    await create_servers(profile_prisma, server_request("tickets"))
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES[:1]))
    both: Final = profile_rows("tickets", PROFILES)

    with psycopg.connect(profile_database_url) as writer:
        writer.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        edit: Final = asyncio.create_task(_refused(additional_auth=[_REDACTED[0]]))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(profile_database_url), lambda waiting: waiting == 1)
        writer.execute(
            'UPDATE "LiteLLM_MCPServerTable" SET additional_auth = %s::jsonb WHERE server_id = %s',
            (json.dumps(both), "tickets"),
        )
        writer.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_auth_profiles) VALUES (%s, %s::jsonb)',
            ("p1", json.dumps({"tickets": "ops"})),
        )
        writer.execute(
            'INSERT INTO "LiteLLM_VerificationToken" (token, key_alias, object_permission_id) VALUES (%s, %s, %s)',
            ("hashed", "billing", "p1"),
        )
        writer.commit()

    refused: Final = await edit
    assert refused.status_code == 409 and refused.detail["grants"] == [{"kind": "key", "name": "billing"}]
    assert [profile["id"] for profile in _stored(profile_database_url)] == ["bots", "ops"]


@pytest.mark.asyncio
async def test_an_edit_on_one_worker_reaches_another_through_the_catalog_revision(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    other: Final = MCPServerManager()
    async with other.catalog.operation() as before:
        assert before.servers["tickets"].additional_auth is None

    await _edit(additional_auth=list(PROFILES))

    async with other.catalog.operation() as after:
        profiles: Final = after.servers["tickets"].additional_auth or ()
    assert [profile.id for profile in profiles] == ["bots", "ops"]
    bots: Final = profiles[0]
    assert isinstance(bots, StaticAuthProfile) and bots.authentication_token is not None
    assert bots.authentication_token.get_secret_value() == "bots-token"


@pytest.fixture
def config_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], tuple[str, ...]]]:
    """The object types of the config-sync messages published since the last call."""
    with owned_redis(tmp_path) as served, Redis(host=served.host, port=served.port) as client:
        cache: Final = RedisCache(host=served.host, port=served.port)
        monkeypatch.setattr(proxy_server, "redis_usage_cache", cache)
        subscription: Final = client.pubsub(ignore_subscribe_messages=True)
        subscription.subscribe(config_sync_channel(cache))

        def published() -> tuple[str, ...]:
            messages: Final = iter(lambda: subscription.get_message(timeout=0.5), None)
            changes: Final = (parse_config_change(message) for message in messages)
            return tuple(change.object_type for change in changes if change is not None)

        published()
        yield published
        subscription.close()


@pytest.mark.asyncio
async def test_a_profile_edit_publishes_one_config_change(
    profile_prisma: PrismaClient, config_changes: Callable[[], tuple[str, ...]]
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    config_changes()

    await _edit(additional_auth=list(PROFILES))

    assert config_changes() == ("litellm_mcpservertable",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unreadable", "kept_ids"),
    [((), ["bots"]), (({"id": "legacy", "auth_type": "no-such-type"},), ["BOTS"])],
    ids=["readable-set-keeps-the-stored-id", "unreadable-set-takes-the-submitted-id"],
)
async def test_renaming_a_granted_profile_by_case_only_is_not_a_removal(
    profile_prisma: PrismaClient,
    profile_database_url: str,
    unreadable: tuple[Mapping[str, str], ...],
    kept_ids: list[str],
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    store_profiles(profile_database_url, "tickets", [*profile_rows("tickets", PROFILES[:1]), *unreadable])
    _grant(profile_database_url, "bots")

    await _edit(additional_auth=[{**PROFILES[0], "id": "BOTS"}])

    assert [profile["id"] for profile in _stored(profile_database_url)] == kept_ids
