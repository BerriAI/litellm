"""Checking, saving and reading account maps through ``holder_permissions``, on real Postgres."""

import json
import os
import uuid
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Final

import psycopg
import pytest
from fastapi import HTTPException
from integration._support.agent_database import migrated_database
from integration._support.auth_profiles import (
    SIGNING_VALUE,
    Pod,
    bearer_profile,
    local_pod,
    machine_profile,
    store_profiles,
    stored_server,
    write_additional_auth,
)
from integration._support.database import write_rows
from integration._support.database_relay import plaintext_database_url, statement_counting_relay
from prisma.errors import PrismaError

from litellm.models.object_permission import StoredProfileGrantError
from litellm.proxy._types import LiteLLM_ObjectPermissionBase, LitellmUserRoles
from litellm.proxy.management_helpers.holder_permissions import (
    PermissionHolder,
    plan_permission_edit,
    save_new_accounts,
    save_permission_edit,
    show_accounts,
)
from litellm.proxy.management_helpers.mcp_auth_assignment_types import (
    AssignmentNotSaved,
    ClearAssignment,
    KeepAssignment,
    ReplaceAssignment,
    UnknownServer,
    UnlistedServer,
    refusal_error,
    requested_assignment,
)
from litellm.proxy.mcp_server.auth_profile_selection import (
    IncompleteProfile,
    MissingProfile,
    UnreadableProfiles,
    UnsupportedProfileHost,
    unusable_profile_detail,
)
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.management_endpoints.request_base import PermissionWithAccounts

_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
_MEMBER: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER)
_PERMISSION: Final = (
    'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers, mcp_auth_profiles) '
    "VALUES (%s, %s, %s::jsonb)"
)


@pytest.fixture(scope="module")
def writer_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture(scope="module")
def lagging_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def database(writer_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", writer_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL_READ_REPLICA", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", SIGNING_VALUE)
    return writer_database


def _permission(grants: object, servers: Sequence[str] = (), *, database_url: str | None = None) -> str:
    identity: Final = f"permission-{uuid.uuid4().hex}"
    stored: Final = None if grants is None else json.dumps(grants)
    write_rows(_PERMISSION, (identity, list(servers), stored), database_url=database_url)
    return identity


@asynccontextmanager
async def _server(pod: Pod, *accounts: str, **fields: object) -> AsyncIterator[str]:
    async with stored_server(pod, **fields) as server:
        if accounts:
            store_profiles(server, tuple(bearer_profile(name) for name in accounts), SIGNING_VALUE)
        yield server


async def _check(
    pod: Pod,
    grants: Mapping[str, str] | None,
    servers: Sequence[str] | None,
    *,
    caller: UserAPIKeyAuth = _ADMIN,
    stored: str | None = None,
) -> Mapping[str, str] | None:
    """The map an edit of the ``stored`` row would write when it sends ``grants``; None when it writes none."""
    edit: Final = await plan_permission_edit(
        pod.client,
        caller,
        PermissionHolder("key", permission_id=stored),
        {} if servers is None else {"mcp_servers": list(servers)},
        PermissionWithAccounts(mcp_auth_profiles=grants),
    )
    assert edit is not None
    return edit.accounts


async def _refusal(
    pod: Pod,
    grants: Mapping[str, str],
    servers: Sequence[str] | None,
    *,
    caller: UserAPIKeyAuth = _ADMIN,
    stored: str | None = None,
    status: int = 400,
) -> str:
    with pytest.raises(HTTPException) as refused:
        await _check(pod, grants, servers, caller=caller, stored=stored)
    assert refused.value.status_code == status, refused.value.detail
    return str(refused.value.detail)


async def _shown(pod: Pod, permission: str) -> object:
    """The map a proxy admin is shown for the row, None when it has none."""
    (holder,) = await show_accounts(
        pod.client, _ADMIN, ({"object_permission_id": permission, "object_permission": {}},)
    )
    found: Final = holder["object_permission"]
    assert isinstance(found, Mapping)
    return found.get("mcp_auth_profiles")


def _meanings() -> None:
    grants: Final = {"server": "build"}
    for unchanged in (None, {}, {"mcp_servers": ["server"]}, LiteLLM_ObjectPermissionBase(mcp_servers=["server"])):
        assert requested_assignment(unchanged) == KeepAssignment(), unchanged
    for emptied in ({"mcp_auth_profiles": None}, {"mcp_auth_profiles": {}}):
        assert requested_assignment(emptied) == ClearAssignment(), emptied
    assert requested_assignment({"mcp_auth_profiles": grants}) == ReplaceAssignment(grants)
    assert requested_assignment(PermissionWithAccounts(mcp_auth_profiles=grants)) == ReplaceAssignment(grants)
    assert requested_assignment(PermissionWithAccounts(mcp_auth_profiles=None)) == ClearAssignment()
    assert requested_assignment(PermissionWithAccounts(mcp_servers=["server"])) == KeepAssignment()


@pytest.mark.asyncio
async def test_check(database: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _meanings()
    shared: Final = f"shared-{uuid.uuid4().hex}"
    configured: Final = f"configured-{uuid.uuid4().hex}"
    yaml_servers: Final = {
        identity.replace("-", "_"): {
            "server_id": identity,
            "url": "https://upstream.invalid/mcp",
            "transport": "http",
            "auth_type": "oauth2",
            "oauth2_flow": "client_credentials",
            "client_id": "ordinary",
            "client_secret": "stub-secret",
            "token_url": "https://issuer.invalid/token",
            "additional_auth": [machine_profile("yaml-only")],
        }
        for identity in (shared, configured)
    }
    async with local_pod(monkeypatch) as pod:
        try:
            await global_mcp_server_manager.load_servers_from_config(yaml_servers)
            async with (
                _server(pod, "build", "other", alias="listed-alias") as server,
                _server(pod) as bare,
                _server(pod, "build", transport="stdio", command="python3") as stdio,
                _server(pod, "build", approval_status="pending_review") as pending,
                _server(pod, "db-only", server_id=shared),
            ):
                record: Final = await pod.client.db.litellm_mcpservertable.find_unique(where={"server_id": server})
                assert record is not None and record.server_name is not None
                for listed in (server, record.server_name, "listed-alias", "all-proxy-mcpservers"):
                    assert await _check(pod, {server: "build"}, (listed,)) == {server: "build"}
                kept: Final = _permission(None, (server,))
                assert await _check(pod, {server: "build"}, None, stored=kept) == {server: "build"}
                assert await _check(pod, {server: "BUILD"}, (server,)) == {server: "build"}
                assert await _check(pod, {server: "default"}, (server,)) == {server: "default"}
                assert await _check(pod, {shared: "db-only"}, (shared,)) == {shared: "db-only"}
                assert await _check(pod, {configured: "yaml-only"}, (configured,)) == {configured: "yaml-only"}

                assert await _refusal(pod, {shared: "yaml-only"}, (shared,)) == unusable_profile_detail(
                    MissingProfile(shared, "yaml-only")
                )
                for unknown in ("no-such-server", pending):
                    assert await _refusal(pod, {unknown: "build"}, (unknown,)) == str(
                        refusal_error(UnknownServer(unknown)).detail
                    )
                unlisted: Final = await _refusal(pod, {server: "build"}, (bare,))
                assert unlisted == str(refusal_error(UnlistedServer(server)).detail) and "mcp_servers" in unlisted
                assert await _refusal(pod, {stdio: "build"}, (stdio,)) == unusable_profile_detail(
                    UnsupportedProfileHost(stdio, "build")
                )
                assert await _check(pod, {stdio: "default"}, (stdio,)) == {stdio: "default"}
                assert await _refusal(pod, {server: "nobody"}, (server,)) == unusable_profile_detail(
                    MissingProfile(server, "nobody")
                )
                write_additional_auth(bare, json.dumps([bearer_profile("broken", "not-a-ciphertext")]))
                assert await _refusal(pod, {bare: "broken"}, (bare,)) == unusable_profile_detail(
                    IncompleteProfile(bare, "broken")
                )
                write_additional_auth(bare, json.dumps({"not": "a list"}))
                assert await _refusal(pod, {bare: "broken"}, (bare,)) == unusable_profile_detail(
                    UnreadableProfiles(bare, "broken")
                )
                await _refusal(pod, {server: "nobody", "no-such-server": "build"}, (server,))

                await _refusal(pod, {server: "other"}, (server,), caller=_MEMBER, status=403)
                same: Final = _permission({server: "build"}, (server,))
                nothing: Final = _permission(None)
                unparsed: Final = _permission([])
                left_out: Final = await plan_permission_edit(
                    pod.client, _ADMIN, PermissionHolder("key", permission_id=same), {}, PermissionWithAccounts()
                )
                assert left_out is not None and left_out.accounts is None
                assert await _check(pod, None, None, stored=same) == {}
                assert await _check(pod, None, None, stored=nothing) is None
                assert await _check(pod, None, None, stored="no-such-permission") is None
                assert await _check(pod, None, None) is None
                assert await _check(pod, None, None, stored=unparsed) == {}
                assert await _check(pod, {server: "build"}, None, caller=_MEMBER, stored=same) is None
        finally:
            global_mcp_server_manager.config_mcp_servers.clear()


@pytest.mark.asyncio
async def test_check_reads_the_writer(database: str, lagging_database: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL_READ_REPLICA", lagging_database)
    async with local_pod(monkeypatch) as pod, _server(pod, "a", "b") as server:
        permission: Final = _permission({server: "b"}, (server,))
        write_rows(_PERMISSION, (permission, [server], json.dumps({server: "a"})), database_url=lagging_database)
        try:
            assert await _check(pod, {server: "b"}, None, stored=permission) is None
            back: Final = await plan_permission_edit(
                pod.client,
                _ADMIN,
                PermissionHolder("key", permission_id=permission),
                {},
                PermissionWithAccounts(mcp_auth_profiles={server: "a"}),
            )
            assert back is not None and back.accounts == {server: "a"}
            async with pod.client.tx() as tx:
                await save_permission_edit(tx, back)
            assert await _shown(pod, permission) == {server: "a"}
            assert await _check(pod, {server: "a"}, None, stored=permission) is None
        finally:
            write_rows(
                'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
                (permission,),
                database_url=lagging_database,
            )


@pytest.mark.asyncio
async def test_unchanged_entries(database: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async with local_pod(monkeypatch) as pod, _server(pod, "kept") as server, _server(pod, "added") as other:
        stored: Final = _permission({server: "removed-since"}, (server, other))
        assert await _check(pod, {server: "removed-since"}, None, stored=stored, caller=_MEMBER) is None
        assert await _check(pod, {server: "removed-since"}, (other,), stored=stored) is None
        grown: Final = {server: "removed-since", other: "added"}
        assert await _check(pod, grown, None, stored=stored) == grown
        assert await _refusal(pod, {server: "also-gone"}, None, stored=stored) == unusable_profile_detail(
            MissingProfile(server, "also-gone")
        )


async def _save(pod: Pod, permission: str, account: str) -> None:
    """One save in its own transaction, giving up on a locked row after a second."""
    async with pod.client.tx() as tx:
        await tx.execute_raw("SET LOCAL lock_timeout = '1s'")
        await save_new_accounts(tx, permission, {"server": account})


@pytest.mark.asyncio
async def test_save_changes_one_row(database: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async with local_pod(monkeypatch) as pod:
        permission: Final = _permission(None)
        async with pod.client.tx() as tx:
            await save_new_accounts(tx, permission, {"server": "build"})
        assert await _shown(pod, permission) == {"server": "build"}
        async with pod.client.tx() as tx:
            await save_new_accounts(tx, permission, {})
        assert await _shown(pod, permission) is None

        with pytest.raises(AssignmentNotSaved) as missing:
            await _save(pod, "no-such-permission", "build")
        assert missing.value.status_code == 409

        with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
            holder.execute(
                'SELECT 1 FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s FOR UPDATE',
                (permission,),
            )
            with pytest.raises(PrismaError):
                await _save(pod, permission, "other")

    with migrated_database() as broken:
        monkeypatch.setenv("DATABASE_URL", broken)
        write_rows('ALTER TABLE "LiteLLM_ObjectPermissionTable" DROP COLUMN mcp_auth_profiles', ())
        async with local_pod(monkeypatch) as pod:
            with pytest.raises(PrismaError):
                await _save(pod, permission, "build")
            assert await _shown(pod, permission) == StoredProfileGrantError.UNAVAILABLE


@pytest.mark.asyncio
async def test_batched_read(database: str, monkeypatch: pytest.MonkeyPatch) -> None:
    identities: Final = tuple(_permission({"server": f"account-{number}"}) for number in range(99))
    unreadable: Final = _permission([])
    without: Final = _permission(None)
    with statement_counting_relay(plaintext_database_url(database)) as (relay, relayed):
        monkeypatch.setenv("DATABASE_URL", relayed)
        async with local_pod(monkeypatch) as pod:

            async def shown(permissions: Sequence[str]) -> Mapping[str, object]:
                holders: Final = await show_accounts(
                    pod.client,
                    _ADMIN,
                    tuple({"object_permission_id": identity, "object_permission": {}} for identity in permissions),
                )
                return {
                    str(holder["object_permission_id"]): found["mcp_auth_profiles"]
                    for holder in holders
                    if isinstance(found := holder["object_permission"], Mapping) and "mcp_auth_profiles" in found
                }

            await shown(identities[:1])
            start: Final = relay.statements
            await shown(identities[:1])
            one: Final = relay.statements - start
            found: Final = await shown((*identities, unreadable, without))
            assert relay.statements - start - one == one, "reading 101 rows cost more than reading one"

    assert found == {
        **{identity: {"server": f"account-{number}"} for number, identity in enumerate(identities)},
        unreadable: StoredProfileGrantError.UNREADABLE,
    }


