import json
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Final

import pytest
from integration._support.mcp import McpPeer, mcp_peer, openapi_peer
from integration._support.mcp_profile_matrix import (
    ProfileRig,
    bearer_profile,
    create_server,
    created_server,
    credential_after,
    granted_key,
    new_name,
    oauth_profile,
    profile_rig,
    profile_view,
    server_row_count,
    stored_profile_ids,
    stored_profile_rows,
    team_key,
)
from integration._support.mcp_profile_writers import CREATES, WRITERS, Attempt, WriterKind, stored_grants, submit, write
from integration._support.mcp_profile_writers import prepare as prepare_owner
from pydantic import JsonValue

TOKEN_URL: Final = "http://127.0.0.1:9/token"
ROUNDS: Final = 6
STDIO: Final = {"transport": "stdio", "command": "python3", "args": ["-m", "matrix_stdio_server"]}


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ProfileRig]:
    with profile_rig(tmp_path_factory.mktemp("matrix-writes")) as value:
        yield value


@pytest.fixture(scope="module")
def peer() -> Iterator[McpPeer]:
    with mcp_peer() as value:
        yield value


@pytest.fixture(scope="module")
def spec_path() -> Iterator[str]:
    with openapi_peer() as value:
        assert value.spec_path is not None
        yield str(value.spec_path)


def _profiled(rig: ProfileRig, peer: McpPeer | None = None) -> tuple[str, list[dict[str, JsonValue]]]:
    profiles: Final = [bearer_profile(rig.ledger, "bots"), oauth_profile(rig.ledger, "ops", TOKEN_URL)]
    return created_server(rig, new_name("srv"), peer, profiles=profiles), profiles


def _remove(rig: ProfileRig, server_id: str, keep: list[dict[str, JsonValue]]) -> None:
    response: Final = rig.request(
        "PUT", "/v1/mcp/server", {"server_id": server_id, "additional_auth": [profile_view(p) for p in keep]}
    )
    assert response.status_code == 202, response.text


@dataclass(frozen=True, slots=True)
class Scene:
    reach: tuple[str, ...]
    grants: dict[str, str]
    status: int
    fragment: str
    canonical: dict[str, str]


def _valid(rig: ProfileRig) -> Scene:
    server, _ = _profiled(rig)
    return Scene((server,), {server: "BOTS"}, 200, "", {server: "bots"})


def _out_of_reach(rig: ProfileRig) -> Scene:
    server, _ = _profiled(rig)
    other: Final = created_server(rig, new_name("oth"))
    return Scene((other,), {server: "bots"}, 400, "cannot reach", {})


def _removed_profile(rig: ProfileRig) -> Scene:
    server, profiles = _profiled(rig)
    _remove(rig, server, profiles[1:])
    return Scene((server,), {server: "bots"}, 400, "does not define", {})


def _server_without_profiles(rig: ProfileRig) -> Scene:
    server: Final = created_server(rig, new_name("http"))
    return Scene((server,), {server: "bots"}, 400, "does not define", {})


def _nonexistent(rig: ProfileRig) -> Scene:
    ghost: Final = new_name("ghost")
    return Scene((ghost,), {ghost: "bots"}, 400, "does not exist", {})


def _pending_submission(rig: ProfileRig) -> Scene:
    submitted: Final = new_name("sub")
    response: Final = rig.request(
        "POST",
        "/v1/mcp/server/register",
        {
            "server_id": submitted,
            "server_name": submitted,
            "alias": submitted,
            "transport": "http",
            "url": "http://127.0.0.1:9/mcp",
            "additional_auth": [bearer_profile(rig.ledger, "bots")],
        },
        key=team_key(rig, new_name("subteam")),
    )
    assert response.status_code == 201, response.text
    return Scene((submitted,), {submitted: "bots"}, 400, "does not exist", {})


SCENES: Final[dict[str, Callable[[ProfileRig], Scene]]] = {
    "valid": _valid,
    "out-of-reach": _out_of_reach,
    "removed-profile": _removed_profile,
    "server-without-profiles": _server_without_profiles,
    "unknown-server": _nonexistent,
    "pending-submission": _pending_submission,
}
CELLS: Final = [pytest.param(writer, scene, id=f"{writer}:{scene}") for writer in WRITERS for scene in SCENES]


@pytest.mark.parametrize(("writer", "scene"), CELLS)
def test_a_grant_write_stores_what_admission_allows_and_refuses_everything_else_without_a_trace(
    rig: ProfileRig, spec_path: str, writer: WriterKind, scene: str
) -> None:
    planned: Final = SCENES[scene](rig)
    label: Final = new_name("own")

    attempt: Final = write(rig, writer, label, planned.reach, planned.grants)

    stored: Final = stored_grants(rig, writer, label)
    if planned.status == 200:
        assert attempt.status == 200, attempt.text
        assert stored == planned.canonical
        return
    assert attempt.status == 400 and planned.fragment in attempt.text, attempt.text
    assert stored == (None if writer in CREATES else {})


@pytest.mark.parametrize("writer", ("key-update", "key-bulk", "team-update", "agent-put", "agent-patch"))
def test_a_grant_the_owner_already_holds_survives_a_refused_update(
    rig: ProfileRig, spec_path: str, writer: WriterKind
) -> None:
    server, _ = _profiled(rig)
    label: Final = new_name("own")
    handle: Final = prepare_owner(rig, writer, label, (server,))
    assert submit(rig, handle, {server: "bots"}).status == 200

    refused: Final = submit(rig, handle, {server: "missing"})

    assert refused.status == 400 and "does not define" in refused.text
    assert stored_grants(rig, writer, label) == {server: "bots"}


def test_regenerating_a_key_refuses_grants_and_keeps_the_ones_it_holds(rig: ProfileRig) -> None:
    server, _ = _profiled(rig)
    key: Final = granted_key(rig, server, "bots")
    label_rows: Final = rig.rows(
        'SELECT o.key_alias FROM "LiteLLM_VerificationToken" o JOIN "LiteLLM_ObjectPermissionTable" p '
        "ON p.object_permission_id = o.object_permission_id WHERE p.mcp_auth_profiles ? %s",
        (server,),
    )
    assert len(label_rows) == 1

    refused: Final = rig.request(
        "POST",
        "/key/regenerate",
        {"key": key, "object_permission": {"mcp_servers": [server], "mcp_auth_profiles": {server: "ops"}}},
    )

    assert refused.status_code == 400 and "mcp_auth_profiles" in refused.text
    held: Final = rig.rows(
        'SELECT p.mcp_auth_profiles FROM "LiteLLM_VerificationToken" o JOIN "LiteLLM_ObjectPermissionTable" p '
        "ON p.object_permission_id = o.object_permission_id WHERE p.mcp_auth_profiles ? %s",
        (server,),
    )
    assert [row["mcp_auth_profiles"] for row in held] == [{server: "bots"}]


def test_a_created_server_stores_every_secret_encrypted_and_answers_without_them(rig: ProfileRig) -> None:
    profiles: Final = [bearer_profile(rig.ledger, "bots"), oauth_profile(rig.ledger, "ops", TOKEN_URL)]
    name: Final = new_name("srv")

    response: Final = create_server(rig, name, profiles=profiles)

    assert response.status_code == 201, response.text
    assert response.json()["additional_auth"] == [profile_view(profile) for profile in profiles]
    plaintext: Final = {
        value
        for profile in profiles
        for key, value in profile.items()
        if key.endswith(("token", "secret", "client_id"))
    }
    at_rest: Final = rig.rows(
        'SELECT additional_auth::text AS profiles, credentials::text AS credentials FROM "LiteLLM_MCPServerTable" '
        "WHERE server_id = %s",
        (name,),
    )[0]
    stored_text: Final = json.dumps(at_rest)
    assert all(str(secret) not in stored_text for secret in plaintext)
    assert [entry["id"] for entry in stored_profile_rows(rig, name)] == ["bots", "ops"]


@pytest.mark.parametrize("host", ("stdio", "openapi", "byok"))
def test_a_server_that_takes_no_profiles_is_refused_when_created_with_them(
    rig: ProfileRig, spec_path: str, host: str
) -> None:
    name: Final = new_name("srv")

    response: Final = create_server(
        rig, name, profiles=[bearer_profile(rig.ledger, "bots")], host=host, spec_path=spec_path
    )

    assert response.status_code == 400 and "stdio, BYOK or OpenAPI" in response.text
    assert server_row_count(rig, name) == 0


@pytest.mark.parametrize("host", ("stdio", "openapi", "byok"))
def test_a_server_cannot_move_to_a_host_that_takes_no_profiles_while_it_holds_them(
    rig: ProfileRig, spec_path: str, host: str
) -> None:
    server, _ = _profiled(rig)
    fields: Final = {"stdio": STDIO, "openapi": {"spec_path": spec_path}, "byok": {"is_byok": True}}

    moved: Final = rig.request("PUT", "/v1/mcp/server", {"server_id": server, **fields[host]})

    assert moved.status_code == 400 and "stdio, BYOK or OpenAPI" in moved.text
    assert stored_profile_ids(rig, server) == ("bots", "ops")


@pytest.mark.parametrize("host", ("stdio", "openapi", "byok"))
def test_profiles_cannot_be_added_to_a_server_on_a_host_that_takes_none(
    rig: ProfileRig, spec_path: str, host: str
) -> None:
    server: Final = created_server(rig, new_name(host), host=host, spec_path=spec_path)

    added: Final = rig.request(
        "PUT", "/v1/mcp/server", {"server_id": server, "additional_auth": [bearer_profile(rig.ledger, "bots")]}
    )

    assert added.status_code == 400 and "stdio, BYOK or OpenAPI" in added.text
    assert stored_profile_ids(rig, server) == ()


@pytest.mark.parametrize("host", ("stdio", "openapi", "byok"))
def test_a_submission_with_profiles_on_a_host_that_takes_none_is_refused(
    rig: ProfileRig, spec_path: str, host: str
) -> None:
    name: Final = new_name("sub")
    submitted: Final = rig.request(
        "POST",
        "/v1/mcp/server/register",
        {
            "server_id": name,
            "server_name": name,
            "alias": name,
            **{
                "stdio": STDIO,
                "openapi": {"url": "http://127.0.0.1:9", "spec_path": spec_path},
                "byok": {"url": "http://127.0.0.1:9/mcp", "is_byok": True},
            }[host],
            "additional_auth": [bearer_profile(rig.ledger, "bots")],
        },
        key=team_key(rig, new_name("subteam")),
    )

    refusal: Final = "cannot be submitted" if host == "stdio" else "stdio, BYOK or OpenAPI"
    assert submitted.status_code == 400 and refusal in submitted.text
    assert server_row_count(rig, name) == 0


def test_a_submission_keeps_its_profiles_encrypted_through_approval_and_answers_without_secrets(
    rig: ProfileRig,
) -> None:
    name: Final = new_name("sub")
    profiles: Final = [bearer_profile(rig.ledger, "bots"), oauth_profile(rig.ledger, "ops", TOKEN_URL)]

    submitted: Final = rig.request(
        "POST",
        "/v1/mcp/server/register",
        {
            "server_id": name,
            "server_name": name,
            "alias": name,
            "transport": "http",
            "url": "http://127.0.0.1:9/mcp",
            "additional_auth": profiles,
        },
        key=team_key(rig, new_name("subteam")),
    )

    assert submitted.status_code == 201, submitted.text
    assert submitted.json()["additional_auth"] == [profile_view(profile) for profile in profiles]
    pending: Final = stored_profile_rows(rig, name)
    assert [entry["id"] for entry in pending] == ["bots", "ops"]
    assert profiles[0]["authentication_token"] not in json.dumps(pending)
    listed: Final = rig.request("GET", "/v1/mcp/server/submissions")
    assert listed.status_code == 200
    approved: Final = rig.request("PUT", f"/v1/mcp/server/{name}/approve")
    assert approved.status_code == 200, approved.text
    assert stored_profile_rows(rig, name) == pending


@pytest.mark.parametrize("path", ("create", "put"))
def test_a_literal_run_of_asterisks_is_stored_as_the_secret_and_sent_upstream_as_is(
    rig: ProfileRig, peer: McpPeer, path: str
) -> None:
    name: Final = new_name("srv")
    redacted: Final = {"id": "bots", "auth_type": "bearer_token", "authentication_token": "********"}
    if path == "create":
        created_server(rig, name, peer, profiles=[redacted])
    else:
        created_server(rig, name, peer, profiles=[bearer_profile(rig.ledger, "bots")])
        edit = rig.request("PUT", "/v1/mcp/server", {"server_id": name, "additional_auth": [redacted]})
        assert edit.status_code == 202, edit.text

    key: Final = granted_key(rig, name, "bots")

    assert credential_after(rig, peer, key, name, "Bearer ********") == "Bearer ********"
    assert "********" not in json.dumps(stored_profile_rows(rig, name))


def test_an_edit_that_leaves_a_secret_out_keeps_the_stored_one_and_new_requests_still_use_it(
    rig: ProfileRig, peer: McpPeer
) -> None:
    profiles: Final = [bearer_profile(rig.ledger, "bots")]
    name: Final = created_server(rig, new_name("srv"), peer, profiles=profiles)
    key: Final = granted_key(rig, name, "bots")
    before: Final = stored_profile_rows(rig, name)

    edit: Final = rig.request(
        "PUT",
        "/v1/mcp/server",
        {"server_id": name, "additional_auth": [profile_view(profiles[0])], "description": "edited"},
    )

    assert edit.status_code == 202, edit.text
    assert stored_profile_rows(rig, name) == before
    expected: Final = "Bearer " + str(profiles[0]["authentication_token"])
    assert credential_after(rig, peer, key, name, expected) == expected


def test_an_edit_that_names_a_new_secret_replaces_it_for_new_requests(rig: ProfileRig, peer: McpPeer) -> None:
    name: Final = created_server(rig, new_name("srv"), peer, profiles=[bearer_profile(rig.ledger, "bots")])
    key: Final = granted_key(rig, name, "bots")
    rotated: Final = bearer_profile(rig.ledger, "bots")

    edit: Final = rig.request("PUT", "/v1/mcp/server", {"server_id": name, "additional_auth": [rotated]})

    assert edit.status_code == 202, edit.text
    expected: Final = "Bearer " + str(rotated["authentication_token"])
    assert credential_after(rig, peer, key, name, expected) == expected


def test_a_submission_with_a_literal_run_of_asterisks_stores_it_as_the_secret(rig: ProfileRig, peer: McpPeer) -> None:
    name: Final = new_name("sub")
    submitted: Final = rig.request(
        "POST",
        "/v1/mcp/server/register",
        {
            "server_id": name,
            "server_name": name,
            "alias": name,
            "transport": "http",
            "url": peer.url,
            "additional_auth": [{"id": "bots", "auth_type": "bearer_token", "authentication_token": "********"}],
        },
        key=team_key(rig, new_name("subteam")),
    )
    assert submitted.status_code == 201, submitted.text
    assert rig.request("PUT", f"/v1/mcp/server/{name}/approve").status_code == 200

    key: Final = granted_key(rig, name, "bots")

    assert credential_after(rig, peer, key, name, "Bearer ********") == "Bearer ********"


OWNERS: Final[tuple[WriterKind, ...]] = ("key-create", "team-create", "agent-create")


@pytest.mark.parametrize("owner", OWNERS)
@pytest.mark.parametrize("removal", ("remove-profile", "delete-server"))
def test_removing_what_a_grant_names_is_refused_with_409_naming_the_grant_and_changes_nothing(
    rig: ProfileRig, owner: WriterKind, removal: str
) -> None:
    server, profiles = _profiled(rig)
    label: Final = new_name("own")
    assert write(rig, owner, label, (server,), {server: "bots"}).status == 200
    before: Final = stored_profile_rows(rig, server)

    refused: Final = (
        rig.request("PUT", "/v1/mcp/server", {"server_id": server, "additional_auth": [profile_view(profiles[1])]})
        if removal == "remove-profile"
        else rig.request("DELETE", f"/v1/mcp/server/{server}")
    )

    assert refused.status_code == 409, refused.text
    assert refused.json()["detail"]["grants"] == [{"kind": owner.split("-")[0], "name": label}]
    assert stored_profile_rows(rig, server) == before
    assert stored_grants(rig, owner, label) == {server: "bots"}


@pytest.mark.parametrize("removal", ("remove-profile", "delete-server"))
def test_removing_a_profile_or_server_no_grant_names_succeeds(rig: ProfileRig, removal: str) -> None:
    server, profiles = _profiled(rig)
    assert write(rig, "key-create", new_name("own"), (server,), {server: "ops"}).status == 200

    if removal == "remove-profile":
        response = rig.request(
            "PUT", "/v1/mcp/server", {"server_id": server, "additional_auth": [profile_view(profiles[1])]}
        )
        assert response.status_code == 202, response.text
        assert stored_profile_ids(rig, server) == ("ops",)
    else:
        spare: Final = created_server(rig, new_name("spare"), profiles=[bearer_profile(rig.ledger, "bots")])
        response = rig.request("DELETE", f"/v1/mcp/server/{spare}")
        assert response.status_code == 202, response.text
        assert server_row_count(rig, spare) == 0


def test_a_removal_goes_through_once_the_grant_is_cleared(rig: ProfileRig) -> None:
    server, profiles = _profiled(rig)
    label: Final = new_name("own")
    handle: Final = prepare_owner(rig, "key-update", label, (server,))
    assert submit(rig, handle, {server: "bots"}).status == 200
    assert (
        rig.request(
            "PUT", "/v1/mcp/server", {"server_id": server, "additional_auth": [profile_view(profiles[1])]}
        ).status_code
        == 409
    )

    assert submit(rig, handle, {}).status == 200

    removal: Final = rig.request(
        "PUT", "/v1/mcp/server", {"server_id": server, "additional_auth": [profile_view(profiles[1])]}
    )
    assert removal.status_code == 202, removal.text
    assert stored_profile_ids(rig, server) == ("ops",)


def _race(
    first: Callable[[], Attempt | int], second: Callable[[], Attempt | int]
) -> tuple[Attempt | int, Attempt | int]:
    barrier: Final = threading.Barrier(2)

    def synchronized(action: Callable[[], Attempt | int]) -> Callable[[], Attempt | int]:
        def run() -> Attempt | int:
            barrier.wait(timeout=10)
            return action()

        return run

    with ThreadPoolExecutor(max_workers=2) as pool:
        left: Final = pool.submit(synchronized(first))
        right: Final = pool.submit(synchronized(second))
        return left.result(timeout=60), right.result(timeout=60)


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("removal", ("remove-profile", "delete-server"))
def test_a_grant_and_the_removal_of_its_profile_never_both_land(
    rig: ProfileRig, writer: WriterKind, removal: str
) -> None:
    for _ in range(ROUNDS):
        server, profiles = _profiled(rig)
        label: Final = new_name("own")
        handle: Final = prepare_owner(rig, writer, label, (server,))

        def grant(target_handle: object = handle, target_server: str = server) -> Attempt:
            return submit(rig, target_handle, {target_server: "bots"})

        def remove(
            target_server: str = server,
            target_profiles: tuple[dict[str, object], ...] = profiles,
        ) -> int:
            if removal == "remove-profile":
                return rig.request(
                    "PUT",
                    "/v1/mcp/server",
                    {"server_id": target_server, "additional_auth": [profile_view(target_profiles[1])]},
                ).status_code
            return rig.request("DELETE", f"/v1/mcp/server/{target_server}").status_code

        granted, removed = _race(grant, remove)

        assert isinstance(granted, Attempt) and isinstance(removed, int)
        assert removed in (202, 409, 404), removed
        assert granted.status in (200, 400, 409, 404), granted
        assert not (granted.status == 200 and removed == 202)
        holds: Final = (stored_grants(rig, writer, label) or {}).get(server) == "bots"
        server_exists: Final = server_row_count(rig, server) == 1
        profile_defined: Final = server_exists and "bots" in stored_profile_ids(rig, server)
        assert not holds or profile_defined
