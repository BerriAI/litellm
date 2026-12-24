"""A request that carries an account map merges the stored permission as the writer holds it."""

import subprocess
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import pytest
from integration._support.auth_accounts import (
    Cluster,
    Holder,
    account_cluster,
    grants_of,
    joined_pod,
    key_holder,
    permission_id,
    permission_of,
    tickets_server,
    use_cluster_database,
)
from integration._support.client import string_value
from integration._support.database import read_rows, scratch_database, write_rows
from integration._support.database_relay import (
    StatementFault,
    plaintext_database_url,
    statement_fault_relay,
)
from pydantic import JsonValue


@pytest.fixture(scope="module")
def cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    with account_cluster(tmp_path_factory.mktemp("assignment-writer-reads")) as value:
        yield value


_STORES: Final = 'SELECT vector_stores FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s'


def _plain(database_url: str) -> str:
    return urlunsplit(urlsplit(database_url)._replace(query=""))


def _copy_database(source: str, target: str) -> None:
    dump: Final = subprocess.run(["pg_dump", "--no-owner", _plain(source)], capture_output=True, check=True)
    subprocess.run(
        ["psql", "-q", "-v", "ON_ERROR_STOP=1", _plain(target)], input=dump.stdout, capture_output=True, check=True
    )


def test_maps_merge_over_the_writer(cluster: Cluster, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_cluster_database(cluster, monkeypatch)
    with cluster.pod.scenario() as scenario, tickets_server(scenario, "build", "other") as tickets:
        server: Final = tickets.server
        granted: Final[dict[str, JsonValue]] = {"mcp_servers": [server]}
        keys: Final = tuple(scenario.key(object_permission=granted) for _ in range(2))
        teams: Final = tuple(scenario.team(object_permission=granted) for _ in range(2))
        name: Final = f"agent-{uuid.uuid4().hex[:10]}"
        card: Final[dict[str, JsonValue]] = {
            "protocolVersion": "0.3.0",
            "name": name,
            "description": "integration",
            "url": "https://agent.invalid",
            "version": "1",
            "capabilities": {},
            "defaultInputModes": ["text"],
            "defaultOutputModes": ["text"],
            "skills": [],
        }
        agent: Final = string_value(
            cluster.pod.post(
                "/v1/agents", {"agent_name": name, "agent_card_params": card, "object_permission": granted}
            )["agent_id"]
        )
        scenario.cleanups.callback(cluster.pod.request, "DELETE", f"/v1/agents/{agent}")
        change: Final[dict[str, JsonValue]] = {"object_permission": {"mcp_auth_profiles": {server: "other"}}}
        edits: Final = (
            (key_holder(keys[0]), "POST", "/key/update", {"key": keys[0], **change}),
            (key_holder(keys[1]), "POST", "/key/bulk_update", {"keys": [{"key": keys[1], **change}]}),
            (Holder("team", teams[0]), "POST", "/team/update", {"team_id": teams[0], **change}),
            (Holder("team", teams[1]), "PATCH", f"/team/{teams[1]}", change),
            (Holder("agent", agent), "PATCH", f"/v1/agents/{agent}", change),
        )
        with scratch_database("lagging") as replica:
            _copy_database(cluster.database_url, replica)
            for holder, *_ in edits:
                write_rows(
                    "UPDATE \"LiteLLM_ObjectPermissionTable\" SET vector_stores = ARRAY['newer'] "
                    "WHERE object_permission_id = %s",
                    (permission_id(holder),),
                )
            with joined_pod(cluster, tmp_path, {"DATABASE_URL_READ_REPLICA": replica}) as pod:
                for holder, method, path, body in edits:
                    response = pod.request(method, path, body)
                    assert response.status_code == 200, f"{path}: {response.text}"
                    stored = permission_of(holder)
                    assert stored is not None
                    assert stored["mcp_auth_profiles"] == {server: "other"}, path
                    assert read_rows(_STORES, (stored["object_permission_id"],))[0]["vector_stores"] == ["newer"], (
                        f"{path} merged over the replica's row"
                    )


def test_a_new_permission_row_is_read_from_the_writer(
    cluster: Cluster, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_cluster_database(cluster, monkeypatch)
    with cluster.pod.scenario() as scenario, tickets_server(scenario, "build") as tickets:
        server: Final = tickets.server
        team: Final = scenario.team()
        with scratch_database("behind") as replica:
            _copy_database(cluster.database_url, replica)
            with joined_pod(cluster, tmp_path, {"DATABASE_URL_READ_REPLICA": replica}) as pod:
                response: Final = pod.request(
                    "POST",
                    "/team/update",
                    {
                        "team_id": team,
                        "object_permission": {"mcp_servers": [server], "mcp_auth_profiles": {server: "build"}},
                    },
                )

    assert response.status_code == 200, response.text
    assert response.json()["data"]["object_permission"]["mcp_auth_profiles"] == {server: "build"}


_MAP_WRITE: Final = b'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles'
_MAP_READ: Final = b"mcp_auth_profiles FROM"
_TEAM_ROWS: Final = b'."object_permission_id" IN ('


def test_an_unreadable_map_never_fails_a_team_answer(
    cluster: Cluster, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_cluster_database(cluster, monkeypatch)
    with cluster.pod.scenario() as scenario, tickets_server(scenario, "build", "other") as tickets:
        server: Final = tickets.server
        team: Final = scenario.team(object_permission={"mcp_servers": [server]})
        cluster.pod.post(
            "/team/update", {"team_id": team, "object_permission": {"mcp_auth_profiles": {server: "build"}}}
        )
        change: Final[dict[str, JsonValue]] = {"object_permission": {"mcp_auth_profiles": {server: "other"}}}
        with statement_fault_relay(plaintext_database_url(cluster.database_url)) as (relay, url):
            with joined_pod(cluster, tmp_path, {"DATABASE_URL": url}) as pod:
                for method, path, body, earlier in (
                    ("GET", f"/team/info?team_id={team}", None, ()),
                    ("GET", "/team/list", None, ()),
                    ("POST", "/team/update", {"team_id": team, **change}, (_MAP_WRITE,)),
                ):
                    relay.arm(StatementFault((*earlier, _MAP_READ)), StatementFault((_TEAM_ROWS,)))
                    response = pod.request(method, path, body)
                    relay.wait()
                    relay.wait()
                    assert response.status_code == 200, f"{path}: {response.text}"

        assert grants_of(Holder("team", team)) == {server: "other"}
