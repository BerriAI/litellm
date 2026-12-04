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
from litellm.proxy._types import LitellmUserRoles, RejectMCPServerRequest, UpdateMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.common_utils.config_sync_pubsub import config_sync_channel, parse_config_change
from litellm.proxy.management_endpoints.mcp_management_endpoints import (
    add_mcp_server,
    approve_mcp_server_submission,
    edit_mcp_server,
    get_mcp_server_submissions,
    register_mcp_server,
    reject_mcp_server_submission,
)
from litellm.proxy.mcp_server.db import McpIdentifierConflict, update_mcp_server
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.utils import PrismaClient
from litellm.repositories.mcp_auth_profile_grant_repository import GRANT_LOCK_WAIT
from litellm.types.mcp_server.auth_profile import StaticAuthProfile
from tests.integration._support.client import eventually
from tests.integration._support.mcp_profile_database import (
    PROFILES,
    create_servers,
    drop_profile_column,
    loaded,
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
async def test_the_response_to_an_edit_lists_the_profiles_and_none_when_the_set_is_removed(
    profile_prisma: PrismaClient,
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))

    stored: Final = (await _edit(additional_auth=list(PROFILES))).model_dump(mode="json")
    removed: Final = (await _edit(additional_auth=[])).model_dump(mode="json")

    assert [profile["id"] for profile in stored["additional_auth"]] == ["bots", "ops"]
    assert stored["additional_auth"][1]["token_url"] == "https://issuer.example/token"
    for secret in ("bots-token", "ops-client", "ops-secret"):
        assert secret not in json.dumps(stored)
    assert "additional_auth" not in removed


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
@pytest.mark.parametrize(
    "host",
    [
        {"transport": "stdio", "command": "python3", "args": ["-m", "server"]},
        {"spec_path": "/spec.json"},
        {"is_byok": True},
    ],
    ids=["stdio", "openapi", "byok"],
)
async def test_a_host_that_takes_no_profiles_is_refused_for_new_and_for_stored_sets(
    profile_prisma: PrismaClient, profile_database_url: str, host: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
    await create_servers(profile_prisma, server_request("tickets"), server_request("plain"))

    assert (await _refused(additional_auth=list(PROFILES), **host)).status_code == 400
    assert _stored(profile_database_url) is None

    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))
    moved: Final = await _refused(**host)
    assert moved.status_code == 400 and "stdio, BYOK or OpenAPI" in moved.detail["error"]
    assert _row(profile_database_url, "transport") == "http" and _row(profile_database_url, "is_byok") is False

    moved_plain: Final = await update_mcp_server(
        profile_prisma, UpdateMCPServerRequest.model_validate({"server_id": "plain", **host}), touched_by="admin"
    )
    assert moved_plain is not None and not isinstance(moved_plain, McpIdentifierConflict)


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
@pytest.mark.parametrize("host", [{"is_byok": True}, {"spec_path": "/spec.json"}], ids=["byok", "openapi"])
async def test_a_host_edit_waiting_on_the_row_is_refused_by_a_set_stored_meanwhile(
    profile_prisma: PrismaClient, profile_database_url: str, host: Mapping[str, object]
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))

    with psycopg.connect(profile_database_url) as writer:
        writer.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        edit: Final = asyncio.create_task(_refused(**host))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(profile_database_url), lambda waiting: waiting == 1)
        writer.execute(
            'UPDATE "LiteLLM_MCPServerTable" SET additional_auth = %s::jsonb WHERE server_id = %s',
            (json.dumps(profile_rows("tickets", PROFILES)), "tickets"),
        )
        writer.commit()

    refused: Final = await edit
    assert refused.status_code == 400 and "stdio, BYOK or OpenAPI" in refused.detail["error"]
    assert (_row(profile_database_url, "is_byok"), _row(profile_database_url, "spec_path")) == (False, None)
    assert [profile["id"] for profile in _stored(profile_database_url)] == ["bots", "ops"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host", [{"is_byok": True}, {"is_byok": False}, {"spec_path": "/spec.json"}], ids=["byok", "not-byok", "openapi"]
)
async def test_a_host_edit_of_a_server_without_profiles_waits_out_a_held_row_and_publishes_once(
    profile_prisma: PrismaClient,
    profile_database_url: str,
    config_changes: Callable[[], tuple[str, ...]],
    host: Mapping[str, object],
) -> None:
    """The server is already of the host kind the edit resends, as the dashboard resends it on every edit."""
    await create_servers(profile_prisma, server_request("tickets"))
    ((field, value),) = host.items()
    with psycopg.connect(profile_database_url, autocommit=True) as db:
        db.execute(f'UPDATE "LiteLLM_MCPServerTable" SET {field} = %s WHERE server_id = %s', (value, "tickets"))
    config_changes()

    with psycopg.connect(profile_database_url) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        edit: Final = asyncio.create_task(
            update_mcp_server(
                profile_prisma, UpdateMCPServerRequest.model_validate({"server_id": "tickets", **host}), "admin"
            )
        )
        await asyncio.sleep(GRANT_LOCK_WAIT.total_seconds() + 1)
        assert not edit.done()

    written: Final = await edit
    assert getattr(written, field) == value and _row(profile_database_url, field) == value
    assert config_changes() == ("litellm_mcpservertable",)


@pytest.mark.asyncio
async def test_a_host_edit_that_takes_the_profile_transaction_publishes_one_config_change(
    profile_prisma: PrismaClient, profile_database_url: str, config_changes: Callable[[], tuple[str, ...]]
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    store_profiles(profile_database_url, "tickets", {"not": "a list"})
    config_changes()

    written: Final = await update_mcp_server(
        profile_prisma, UpdateMCPServerRequest.model_validate({"server_id": "tickets", "is_byok": True}), "admin"
    )

    assert getattr(written, "is_byok") is True and _row(profile_database_url, "is_byok") is True
    assert config_changes() == ("litellm_mcpservertable",)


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


_TEAM_MEMBER: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="alice", team_id="team-1")


def _count(database_url: str, server_id: str = "tickets") -> int:
    with psycopg.connect(database_url) as db:
        row = db.execute('SELECT count(*) FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (server_id,)).fetchone()
    assert row is not None
    return int(row[0])


async def _create(**fields: object) -> object:  # kwargs-ok: test helper
    return await add_mcp_server(payload=server_request("tickets", **fields), user_api_key_dict=_ADMIN)


async def _refused_create(**fields: object) -> HTTPException:  # kwargs-ok: test helper
    with pytest.raises(HTTPException) as refused:
        await _create(**fields)
    return refused.value


@pytest.mark.asyncio
async def test_a_new_server_and_its_profiles_are_stored_together_and_loaded(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    other: Final = MCPServerManager()

    response: Final = (await _create(additional_auth=list(PROFILES))).model_dump(mode="json")

    stored: Final = _stored(profile_database_url)
    assert [profile["id"] for profile in stored] == ["bots", "ops"]
    for secret in ("bots-token", "ops-client", "ops-secret"):
        assert secret not in json.dumps(stored)
        assert secret not in json.dumps(response)
    assert [profile["id"] for profile in response["additional_auth"]] == ["bots", "ops"]
    async with other.catalog.operation() as snapshot:
        (bots, _) = snapshot.servers["tickets"].additional_auth or ()
    assert isinstance(bots, StaticAuthProfile) and bots.authentication_token is not None
    assert bots.authentication_token.get_secret_value() == "bots-token"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "complaint"),
    [
        ({"additional_auth": [{"id": "bots", "auth_type": "bearer_token"}]}, "requires authentication_token"),
        ({"additional_auth": [{"id": "default", "auth_type": "bearer_token", "auth_value": "x"}]}, "default"),
        ({"additional_auth": list(PROFILES), "is_byok": True}, "stdio, BYOK or OpenAPI"),
        ({"additional_auth": list(PROFILES), "spec_path": "/spec.json"}, "stdio, BYOK or OpenAPI"),
    ],
    ids=["no-credential", "reserved-id", "byok", "openapi"],
)
async def test_a_refused_profile_leaves_no_server_row(
    profile_prisma: PrismaClient, profile_database_url: str, fields: Mapping[str, object], complaint: str
) -> None:
    refused: Final = await _refused_create(**fields)

    assert refused.status_code == 400 and complaint in refused.detail["error"]
    assert _count(profile_database_url) == 0


@pytest.mark.asyncio
async def test_a_profile_write_that_fails_after_the_row_insert_rolls_the_row_back(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    drop_profile_column(profile_database_url)

    failed: Final = await _refused_create(additional_auth=list(PROFILES))

    assert failed.status_code == 500
    assert _count(profile_database_url) == 0


@pytest.mark.asyncio
async def test_a_name_conflict_refuses_the_new_server_and_keeps_the_stored_profiles_of_the_owner(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    await create_servers(profile_prisma, server_request("tickets"))
    store_profiles(profile_database_url, "tickets", profile_rows("tickets", PROFILES))
    before: Final = _stored(profile_database_url)

    with pytest.raises(HTTPException) as refused:
        await add_mcp_server(
            payload=server_request("copy", alias="tickets", additional_auth=list(PROFILES[:1])),
            user_api_key_dict=_ADMIN,
        )

    assert refused.value.status_code == 400
    assert _count(profile_database_url, "copy") == 0 and _stored(profile_database_url) == before


@pytest.mark.asyncio
async def test_a_submission_keeps_its_profiles_while_pending_and_through_approval_and_rejection(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    submitted: Final = await register_mcp_server(
        payload=server_request("tickets", additional_auth=list(PROFILES)), user_api_key_dict=_TEAM_MEMBER
    )
    pending: Final = _stored(profile_database_url)
    assert submitted.approval_status == "pending_review" and [profile["id"] for profile in pending] == ["bots", "ops"]
    assert "tickets" not in await loaded(MCPServerManager())

    approved: Final = await approve_mcp_server_submission(server_id="tickets", user_api_key_dict=_ADMIN)

    assert approved.approval_status == "active" and _stored(profile_database_url) == pending
    registry: Final = await loaded(MCPServerManager())
    assert [profile.id for profile in registry["tickets"].additional_auth or ()] == ["bots", "ops"]

    await register_mcp_server(
        payload=server_request("second", additional_auth=list(PROFILES[:1])), user_api_key_dict=_TEAM_MEMBER
    )
    second: Final = _stored(profile_database_url, "second")
    await reject_mcp_server_submission(server_id="second", payload=RejectMCPServerRequest(), user_api_key_dict=_ADMIN)
    assert _stored(profile_database_url, "second") == second


@pytest.mark.asyncio
async def test_a_reviewer_sees_the_profile_ids_and_types_of_a_submission_without_its_secrets(
    profile_prisma: PrismaClient, profile_database_url: str
) -> None:
    submitted: Final = await register_mcp_server(
        payload=server_request("tickets", additional_auth=list(PROFILES)), user_api_key_dict=_TEAM_MEMBER
    )
    await register_mcp_server(payload=server_request("broken"), user_api_key_dict=_TEAM_MEMBER)
    store_profiles(profile_database_url, "broken", [{"id": "bots", "auth_type": "no-such-type"}])
    await register_mcp_server(payload=server_request("plain"), user_api_key_dict=_TEAM_MEMBER)

    queue: Final = (await get_mcp_server_submissions(user_api_key_dict=_ADMIN)).model_dump(mode="json")

    views: Final = [
        {"id": "bots", "auth_type": "bearer_token"},
        {
            "id": "ops",
            "auth_type": "oauth2",
            "oauth2_flow": "client_credentials",
            "token_url": "https://issuer.example/token",
        },
    ]
    items: Final = {item["server_id"]: item for item in queue["items"]}
    assert submitted.model_dump(mode="json")["additional_auth"] == views
    assert items["tickets"]["additional_auth"] == views
    assert items["broken"]["auth_profiles_unreadable"] is True and "additional_auth" not in items["broken"]
    assert {"additional_auth", "auth_profiles_unreadable"}.isdisjoint(items["plain"])
    for secret in ("bots-token", "ops-client", "ops-secret"):
        assert secret not in json.dumps(queue) and secret not in submitted.model_dump_json()
