from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.database import scratch_database
from integration._support.mcp import McpPeer, mcp_peer, tool_calls
from integration._support.mcp_profile_matrix import (
    Ledger,
    ProfileRig,
    bearer_profile,
    created_server,
    credential_after,
    granted_key,
    mcp_call,
    new_name,
    profile_rig,
    profile_view,
    rest_call,
    stored_profile_ids,
)
from integration._support.process import refused_boot_log
from pydantic import JsonValue

from litellm.proxy.mcp_server.auth_profile_selection import MissingProfile, unusable_profile_detail

SERVER_ID: Final = "tickets_prod"
TOOL: Final = "tickets-add"
BASE_CONFIG: Final = Path("tests/integration/proxy_config.yaml")


def _config(directory: Path, peer: McpPeer, default: str, profiles: Sequence[Mapping[str, JsonValue]]) -> Path:
    config: Final = yaml.safe_load(BASE_CONFIG.read_text())
    config["mcp_servers"] = {
        "tickets": {
            "server_id": SERVER_ID,
            "url": peer.url,
            "transport": "http",
            "auth_type": "bearer_token",
            "authentication_token": default,
            **({"additional_auth": [dict(profile) for profile in profiles]} if profiles else {}),
        }
    }
    directory.mkdir(parents=True, exist_ok=True)
    path: Final = directory / f"config-{len(list(directory.glob('config-*.yaml')))}.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def peer() -> Iterator[McpPeer]:
    with mcp_peer() as value:
        yield value


@pytest.fixture(scope="module")
def db_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ProfileRig]:
    with profile_rig(tmp_path_factory.mktemp("matrix-storage-db")) as value:
        yield value


def _put(rig: ProfileRig, server: str, profiles: Sequence[Mapping[str, JsonValue]]) -> int:
    return rig.request("PUT", "/v1/mcp/server", {"server_id": server, "additional_auth": list(profiles)}).status_code


def test_a_profile_added_to_a_stored_server_becomes_grantable_and_is_used_by_new_requests(
    db_rig: ProfileRig, peer: McpPeer
) -> None:
    server: Final = created_server(db_rig, new_name("srv"), peer)
    before: Final = db_rig.request(
        "POST",
        "/key/generate",
        {"object_permission": {"mcp_servers": [server], "mcp_auth_profiles": {server: "bots"}}},
    )
    assert before.status_code == 400
    added: Final = bearer_profile(db_rig.ledger, "bots")

    assert _put(db_rig, server, [added]) == 202

    key: Final = granted_key(db_rig, server, "BOTS")
    expected = "Bearer " + str(added["authentication_token"])
    assert credential_after(db_rig, peer, key, server, expected) == expected


def test_a_profile_edited_on_a_stored_server_reaches_new_requests(db_rig: ProfileRig, peer: McpPeer) -> None:
    first: Final = bearer_profile(db_rig.ledger, "bots")
    server: Final = created_server(db_rig, new_name("srv"), peer, profiles=[first])
    key: Final = granted_key(db_rig, server, "bots")
    expected = "Bearer " + str(first["authentication_token"])
    assert credential_after(db_rig, peer, key, server, expected) == expected
    rotated: Final = bearer_profile(db_rig.ledger, "bots")

    assert _put(db_rig, server, [rotated]) == 202

    expected = "Bearer " + str(rotated["authentication_token"])
    assert credential_after(db_rig, peer, key, server, expected) == expected


def test_a_profile_removed_from_a_stored_server_leaves_the_other_grants_served(
    db_rig: ProfileRig, peer: McpPeer
) -> None:
    bots: Final = bearer_profile(db_rig.ledger, "bots")
    ops: Final = bearer_profile(db_rig.ledger, "ops")
    server: Final = created_server(db_rig, new_name("srv"), peer, profiles=[bots, ops])
    key: Final = granted_key(db_rig, server, "ops")

    assert _put(db_rig, server, [profile_view(ops)]) == 202

    assert stored_profile_ids(db_rig, server) == ("ops",)
    expected = "Bearer " + str(ops["authentication_token"])
    assert credential_after(db_rig, peer, key, server, expected) == expected


def test_a_stored_profile_a_grant_names_cannot_be_removed_and_keeps_being_served(
    db_rig: ProfileRig, peer: McpPeer
) -> None:
    bots: Final = bearer_profile(db_rig.ledger, "bots")
    ops: Final = bearer_profile(db_rig.ledger, "ops")
    server: Final = created_server(db_rig, new_name("srv"), peer, profiles=[bots, ops])
    key: Final = granted_key(db_rig, server, "bots")

    assert _put(db_rig, server, [profile_view(ops)]) == 409

    assert stored_profile_ids(db_rig, server) == ("bots", "ops")
    expected = "Bearer " + str(bots["authentication_token"])
    assert credential_after(db_rig, peer, key, server, expected) == expected


@contextmanager
def _boot(
    directory: Path, peer: McpPeer, ledger: Ledger, database_url: str, profiles: Sequence[Mapping[str, JsonValue]]
) -> Iterator[ProfileRig]:
    config: Final = _config(directory, peer, ledger.seed("default"), profiles)
    with profile_rig(directory, config=config, database_url=database_url, ledger=ledger) as rig:
        yield rig


@pytest.fixture(scope="module")
def yaml_rig(tmp_path_factory: pytest.TempPathFactory, peer: McpPeer) -> Iterator[tuple[ProfileRig, Mapping[str, str]]]:
    ledger: Final = Ledger()
    profiles: Final = [bearer_profile(ledger, "bots"), bearer_profile(ledger, "ops")]
    directory: Final = tmp_path_factory.mktemp("matrix-storage-yaml")
    with scratch_database("matrix_yaml") as url, _boot(directory, peer, ledger, url, profiles) as rig:
        yield rig, {str(profile["id"]): str(profile["authentication_token"]) for profile in profiles}


def test_a_profile_declared_in_config_yaml_is_grantable_and_used_from_the_first_boot(
    yaml_rig: tuple[ProfileRig, Mapping[str, str]], peer: McpPeer
) -> None:
    rig, secrets = yaml_rig

    key: Final = granted_key(rig, SERVER_ID, "BOTS")

    expected = "Bearer " + secrets["bots"]
    assert credential_after(rig, peer, key, SERVER_ID, expected, TOOL) == expected
    assert rig.rows('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (SERVER_ID,)) == []


@pytest.mark.parametrize(
    ("server", "complaint"),
    [
        ({"url": "http://127.0.0.1:9/mcp", "transport": "http"}, "pinned server_id"),
        (
            {"server_id": SERVER_ID, "transport": "stdio", "command": "python3", "args": ["-m", "x"]},
            "stdio, BYOK or OpenAPI",
        ),
    ],
    ids=["unpinned-server-id", "stdio-host"],
)
def test_config_yaml_profiles_that_cannot_be_served_stop_the_boot_naming_the_server(
    tmp_path: Path, server: Mapping[str, JsonValue], complaint: str
) -> None:
    from integration._support.client import gateway_from_environment

    config: Final = yaml.safe_load(BASE_CONFIG.read_text())
    secret: Final = "s1-refused-secret"
    config["mcp_servers"] = {
        "tickets": {
            **server,
            "additional_auth": [{"id": "bots", "auth_type": "bearer_token", "authentication_token": secret}],
        }
    }
    path: Final = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with gateway_from_environment() as seed, scratch_database("matrix_refused") as url:
        log: Final = refused_boot_log(
            seed, tmp_path, {"DATABASE_URL": url, "LITELLM_ENABLE_MCP_STDIO": "true"}, config=path
        )

    assert "tickets" in log and complaint in log
    assert secret not in log


def _grant_then_restart(
    tmp_path: Path,
    peer: McpPeer,
    database_url: str,
    ledger: Ledger,
    before: Sequence[Mapping[str, JsonValue]],
    profile: str,
) -> str:
    with _boot(tmp_path / "boot-1", peer, ledger, database_url, before) as first:
        return granted_key(first, SERVER_ID, profile)


def _seeded(ledger: Ledger, *names: str) -> list[dict[str, JsonValue]]:
    return [bearer_profile(ledger, name) for name in names]


def test_a_profile_added_to_config_yaml_after_a_restart_becomes_grantable(tmp_path: Path, peer: McpPeer) -> None:
    ledger: Final = Ledger()
    declared: Final = _seeded(ledger, "bots")
    with scratch_database("matrix_restart") as url:
        with _boot(tmp_path / "boot-1", peer, ledger, url, []) as first:
            refused = first.request(
                "POST",
                "/key/generate",
                {"object_permission": {"mcp_servers": [SERVER_ID], "mcp_auth_profiles": {SERVER_ID: "bots"}}},
            )
            assert refused.status_code == 400
        with _boot(tmp_path / "boot-2", peer, ledger, url, declared) as second:
            key = granted_key(second, SERVER_ID, "bots")
            expected = "Bearer " + str(declared[0]["authentication_token"])
            assert credential_after(second, peer, key, SERVER_ID, expected, TOOL) == expected


def test_a_profile_edited_in_config_yaml_reaches_requests_after_a_restart_and_the_grant_survives(
    tmp_path: Path, peer: McpPeer
) -> None:
    ledger: Final = Ledger()
    original: Final = _seeded(ledger, "bots")
    rotated: Final = _seeded(ledger, "bots")
    with scratch_database("matrix_restart") as url:
        key: Final = _grant_then_restart(tmp_path, peer, url, ledger, original, "bots")
        with _boot(tmp_path / "boot-2", peer, ledger, url, rotated) as second:
            expected = "Bearer " + str(rotated[0]["authentication_token"])
            assert credential_after(second, peer, key, SERVER_ID, expected, TOOL) == expected


def test_removing_an_ungranted_profile_from_config_yaml_leaves_the_granted_one_served(
    tmp_path: Path, peer: McpPeer
) -> None:
    ledger: Final = Ledger()
    both: Final = _seeded(ledger, "bots", "ops")
    with scratch_database("matrix_restart") as url:
        key: Final = _grant_then_restart(tmp_path, peer, url, ledger, both, "ops")
        with _boot(tmp_path / "boot-2", peer, ledger, url, both[1:]) as second:
            expected = "Bearer " + str(both[1]["authentication_token"])
            assert credential_after(second, peer, key, SERVER_ID, expected, TOOL) == expected


@pytest.mark.parametrize("entry", ("rest", "mcp"))
def test_a_grant_naming_a_profile_removed_from_config_yaml_is_refused_until_the_profile_returns(
    tmp_path: Path, peer: McpPeer, entry: str
) -> None:
    ledger: Final = Ledger()
    both: Final = _seeded(ledger, "bots", "ops")
    with scratch_database("matrix_restart") as url:
        key: Final = _grant_then_restart(tmp_path, peer, url, ledger, both, "bots")
        with _boot(tmp_path / "boot-2", peer, ledger, url, both[1:]) as removed:
            peer.drain()
            expected_detail = unusable_profile_detail(MissingProfile(SERVER_ID, "bots"))
            if entry == "rest":
                refused = rest_call(removed, key, SERVER_ID, TOOL)
                assert (refused.status_code, refused.json()["detail"]) == (500, expected_detail)
            else:
                called = mcp_call(removed, key, TOOL)
                assert (called.status, called.error is not None) == (200, True)
                assert expected_detail in (called.text or "")
            seen = peer.drain()
            assert tool_calls(seen) == ()
            sent = repr([request["headers"] for request in seen])
            assert all(str(profile["authentication_token"]) not in sent for profile in both)
            held = removed.request("GET", "/key/info", params={"key": key})
            assert held.json()["info"]["object_permission"]["mcp_auth_profiles"] == {SERVER_ID: "bots"}
        with _boot(tmp_path / "boot-3", peer, ledger, url, both) as restored:
            expected = "Bearer " + str(both[0]["authentication_token"])
            assert credential_after(restored, peer, key, SERVER_ID, expected, TOOL) == expected
