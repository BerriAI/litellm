"""A request that carries an account map merges the stored permission as the writer holds it."""

import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import pytest
from integration._support.auth_accounts import (
    Cluster,
    account_cluster,
    joined_pod,
    key_holder,
    permission_id,
    permission_of,
    tickets_server,
    use_cluster_database,
)
from integration._support.database import read_rows, scratch_database, write_rows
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
        change: Final[dict[str, JsonValue]] = {"object_permission": {"mcp_auth_profiles": {server: "other"}}}
        edits: Final = (
            (key_holder(keys[0]), "POST", "/key/update", {"key": keys[0], **change}),
            (key_holder(keys[1]), "POST", "/key/bulk_update", {"keys": [{"key": keys[1], **change}]}),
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
