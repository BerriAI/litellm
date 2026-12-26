"""The stored accounts of one server under ``replace_auth_profiles``, on real Postgres."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Final

import pytest
from integration._support.auth_profiles import (
    SIGNING_VALUE,
    Pod,
    bearer_profile,
    local_pod,
    machine_profile,
    stored_profiles,
    stored_server,
    write_additional_auth,
)
from integration._support.database import write_rows
from pydantic import JsonValue, TypeAdapter

from litellm.models.mcp_server import AssignedHolders, Holder, ProfileView
from litellm.proxy.mcp_server.auth_profile_store import (
    MalformedProfileSet,
    MissingServer,
    ReplacedProfiles,
    UndecryptableSecrets,
    read_assigned_holders,
    read_auth_profiles,
    replace_auth_profiles,
    replace_refusal_error,
)
from litellm.proxy.mcp_server.auth_profiles import InvalidAuthProfiles
from litellm.proxy.mcp_server.stored_auth_profiles import (
    MissingSigningKey,
    ProfileEncryptionFailed,
    decrypt_auth_profiles,
)
from litellm.types.mcp import MCPAuth


async def _replace(pod: Pod, server_id: str, submitted: JsonValue) -> object:
    async with pod.client.tx() as tx:
        return await replace_auth_profiles(tx, server_id, submitted, signing_key=SIGNING_VALUE)


@asynccontextmanager
async def _server(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[Pod, str]]:
    async with local_pod(monkeypatch) as pod, stored_server(pod) as server:
        yield pod, server


def _rows(server_id: str) -> Mapping[str, Mapping[str, JsonValue]]:
    rows: Final = TypeAdapter(list[dict[str, JsonValue]]).validate_python(stored_profiles(server_id) or [])
    return {str(row["id"]): row for row in rows}


def _secrets(server_id: str) -> dict[str, str | None]:
    """Each account's token or client secret, decrypted."""
    profiles: Final = decrypt_auth_profiles(server_id, stored_profiles(server_id), signing_key=SIGNING_VALUE)
    assert isinstance(profiles, tuple), profiles
    return {
        profile.id: secret.get_secret_value() if secret else None
        for profile in profiles
        for secret in (profile.authentication_token if profile.auth_type == "bearer_token" else profile.client_secret,)
    }


@pytest.mark.asyncio
async def test_omitted_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    other: Final = bearer_profile("other", None)
    async with _server(monkeypatch) as (pod, server):
        first: Final = [machine_profile("robot"), bearer_profile("other", "other-token")]
        assert await _replace(pod, server, first) == ReplacedProfiles(())
        written: Final = json.dumps(stored_profiles(server))
        assert not any(secret in written for secret in ("stub-client", "stub-secret", "other-token"))

        kept: Final = await _replace(pod, server, [machine_profile("robot", client_secret=None), other])
        assert kept == ReplacedProfiles(())
        assert _secrets(server) == {"robot": "stub-secret", "other": "other-token"}

        before: Final = stored_profiles(server)
        for changed in (
            machine_profile("robot", "https://elsewhere.invalid/token", client_secret=None),
            bearer_profile("robot", None),
        ):
            refused = await _replace(pod, server, [changed, other])
            assert isinstance(refused, InvalidAuthProfiles) and "robot" in refused.message, refused
            assert stored_profiles(server) == before

        healthy: Final = _rows(server)["other"]
        damaged_rows: Final = [healthy, *(bearer_profile(name, "not-a-ciphertext") for name in ("bad", "worse"))]
        write_additional_auth(server, json.dumps(damaged_rows))
        damaged: Final = stored_profiles(server)
        sent: Final = [other, bearer_profile("bad", None), bearer_profile("worse", None)]
        unreadable: Final = await _replace(pod, server, sent)
        assert isinstance(unreadable, UndecryptableSecrets), unreadable
        assert unreadable.account_ids == ("bad", "worse")
        assert "bad" in unreadable.message and "worse" in unreadable.message
        error: Final = replace_refusal_error(unreadable)
        assert (error.status_code, error.detail) == (
            400,
            {"error": unreadable.message, "unreadable_accounts": ["bad", "worse"]},
        )
        assert stored_profiles(server) == damaged

        replaced: Final = [other, bearer_profile("bad", "bad-token")]
        assert await _replace(pod, server, replaced) == ReplacedProfiles(("worse",))
        assert _secrets(server) == {"other": "other-token", "bad": "bad-token"}


@pytest.mark.asyncio
async def test_refused_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _server(monkeypatch) as (pod, server):
        assert await _replace(pod, server, [bearer_profile("build", "build-token")]) == ReplacedProfiles(())
        before: Final = stored_profiles(server)
        refused_lists: Final[tuple[JsonValue, ...]] = (
            [bearer_profile("bad id")],
            [bearer_profile("default")],
            [bearer_profile("one"), bearer_profile("ONE")],
            [bearer_profile(f"p{number}") for number in range(257)],
            [bearer_profile("unsecret", None)],
            {"not": "a list"},
        )
        for submitted in refused_lists:
            refused = await _replace(pod, server, submitted)
            assert isinstance(refused, InvalidAuthProfiles), refused
            assert stored_profiles(server) == before
        assert await _replace(pod, server, [bearer_profile(f"p{number}") for number in range(256)]) == (
            ReplacedProfiles(("build",))
        )

        for emptied in (None, []):
            write_additional_auth(server, '{"not": "a list"}')
            assert await _replace(pod, server, [bearer_profile("build")]) == MalformedProfileSet(server)
            assert stored_profiles(server) == {"not": "a list"}
            assert await _replace(pod, server, emptied) == ReplacedProfiles(())
            assert stored_profiles(server) in (None, [])


@pytest.mark.asyncio
async def test_overlapping_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _server(monkeypatch) as (pod, server):
        assert isinstance(await _replace(pod, server, [bearer_profile("shared", "seed-token")]), ReplacedProfiles)
        for round_number in range(5):
            names = tuple(f"r{round_number}w{writer}" for writer in range(4))
            lists: tuple[list[JsonValue], ...] = tuple(
                [bearer_profile("shared", None), bearer_profile(name, f"{name}-token")] for name in names
            )
            results = await asyncio.gather(
                *(_replace(pod, server, submitted) for submitted in lists),
                pod.client.db.litellm_mcpservertable.update(
                    where={"server_id": server}, data={"description": f"round {round_number}"}
                ),
            )
            assert all(isinstance(result, ReplacedProfiles) for result in results[: len(lists)]), results
            kept = _secrets(server)
            assert kept in tuple({"shared": "seed-token", name: f"{name}-token"} for name in names), kept
            record = await pod.client.db.litellm_mcpservertable.find_unique(where={"server_id": server})
            assert record is not None and record.description == f"round {round_number}"


@pytest.mark.asyncio
async def test_reads_show_no_secret_and_can_be_sent_back(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _server(monkeypatch) as (pod, server), stored_server(pod) as plain:
        sent: Final = [bearer_profile("build", "build-token"), machine_profile("robot")]
        assert await _replace(pod, server, sent) == ReplacedProfiles(())
        shown: Final = await read_auth_profiles(pod.client, (server, plain, "unknown-server"))
        assert shown == {
            server: (
                ProfileView(id="build", auth_type=MCPAuth.bearer_token),
                ProfileView(
                    id="robot",
                    auth_type=MCPAuth.oauth2,
                    oauth2_flow="client_credentials",
                    token_url="https://issuer.invalid/token",
                ),
            )
        }
        read_back: Final = TypeAdapter(tuple[ProfileView, ...]).dump_python(shown[server], mode="json")
        assert await _replace(pod, server, list(read_back)) == ReplacedProfiles(())
        assert _secrets(server) == {"build": "build-token", "robot": "stub-secret"}
        assert await _replace(pod, server, [read_back[0]]) == ReplacedProfiles(("robot",))

        write_additional_auth(server, '{"not": "a list"}')
        assert await read_auth_profiles(pod.client, (server,)) == {server: "unreadable"}
        assert await _replace(pod, server, []) == ReplacedProfiles(())
        assert await read_auth_profiles(pod.client, (server,)) == {server: ()}


@pytest.mark.asyncio
async def test_refusals_that_write_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _server(monkeypatch) as (pod, server):
        assert await _replace(pod, "unknown-server", []) == MissingServer("unknown-server")
        async with pod.client.tx() as tx:
            unsigned: Final = await replace_auth_profiles(tx, server, [bearer_profile("build")], signing_key="")
        assert unsigned == MissingSigningKey()
        assert stored_profiles(server) is None

        damaged: Final = json.dumps([bearer_profile("bad", "not-a-ciphertext")])
        write_additional_auth(server, damaged)
        for submitted in (
            [bearer_profile("bad", None), bearer_profile("BAD", None)],
            [bearer_profile("new", None)],
        ):
            refused = await _replace(pod, server, submitted)
            assert isinstance(refused, InvalidAuthProfiles), refused
        both: Final = await _replace(pod, server, [bearer_profile("new", None), bearer_profile("BAD", None)])
        assert isinstance(both, UndecryptableSecrets) and both.account_ids == ("bad",), both
        assert stored_profiles(server) == json.loads(damaged)

        write_additional_auth(server, '["not an account"]')
        junk: Final = await _replace(pod, server, [bearer_profile("new", None)])
        assert isinstance(junk, InvalidAuthProfiles), junk
        assert stored_profiles(server) == ["not an account"]


def test_every_refusal_has_its_status() -> None:
    refusals: Final = (
        InvalidAuthProfiles("no"),
        MissingServer("gone"),
        MalformedProfileSet("odd"),
        MissingSigningKey(),
        ProfileEncryptionFailed(),
    )
    assert [replace_refusal_error(refusal).status_code for refusal in refusals] == [400, 404, 409, 500, 500]


async def test_assigned_holders(monkeypatch: pytest.MonkeyPatch) -> None:
    server: Final = f"server-{uuid.uuid4().hex}"
    suffix: Final = uuid.uuid4().hex
    assigned: Final = f"assigned-{suffix}"
    for permission, account in ((assigned, "Build"), (f"elsewhere-{suffix}", "other")):
        write_rows(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers, mcp_auth_profiles) '
            "VALUES (%s, ARRAY[%s], %s::jsonb)",
            (permission, server, json.dumps({server: account})),
        )
    write_rows(
        'INSERT INTO "LiteLLM_VerificationToken" (token, object_permission_id) VALUES (%s, %s), (%s, %s)',
        (f"key-{suffix}", assigned, f"other-{suffix}", f"elsewhere-{suffix}"),
    )
    write_rows(
        'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id) VALUES (%s, %s)', (f"team-{suffix}", assigned)
    )
    write_rows(
        'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, object_permission_id, '
        "created_by, updated_by) VALUES (%s, %s, '{}', %s, 'test', 'test')",
        (f"agent-{suffix}", f"agent-{suffix}", assigned),
    )
    holders: Final = (
        Holder("agent", f"agent-{suffix}"),
        Holder("key", f"key-{suffix}"),
        Holder("team", f"team-{suffix}"),
    )
    async with local_pod(monkeypatch) as pod:
        assert await read_assigned_holders(pod.client, server, ("build",)) == AssignedHolders(holders, 3)
        assert await read_assigned_holders(pod.client, server, ("build",), limit=2) == AssignedHolders(holders[:2], 3)
        assert await read_assigned_holders(pod.client, server, ("unused",)) == AssignedHolders((), 0)
