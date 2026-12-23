"""``object_permission.mcp_auth_profiles`` on key create and key reads."""

import json
import uuid
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final

import pytest
from integration._support.auth_accounts import (
    Cluster,
    Tickets,
    account_cluster,
    key_hash,
    key_holder,
    shown_grants,
    tickets_server,
    use_cluster_database,
    user_key,
    write_grants,
)
from integration._support.auth_profiles import local_pod
from integration._support.client import (
    Gateway,
    Scenario,
    list_value,
    object_value,
)
from integration._support.database import read_rows, write_rows
from integration._support.database_relay import database_relay, dropped_connection_relay, plaintext_database_url
from integration._support.process import owned_proxy
from pydantic import JsonValue

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.management_endpoints.key_management_endpoints import (
    list_key_helper,
)

_KEYS: Final = "LiteLLM_VerificationToken"

_CONFIGURED: Final = "configured-tickets"


@pytest.fixture(scope="module")
def cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    configured: Final = {"url": "https://upstream.invalid/mcp", "transport": "http", "server_id": _CONFIGURED}
    sections: Final = {
        "mcp_servers": {"configured": configured},
        "general_settings": {"user_url_allowed_hosts": ["127.0.0.1"]},
    }
    with account_cluster(tmp_path_factory.mktemp("key-assignments"), sections=sections) as value:
        yield value


@pytest.fixture
def pod(cluster: Cluster, monkeypatch: pytest.MonkeyPatch) -> Gateway:
    use_cluster_database(cluster, monkeypatch)
    return cluster.pod


@pytest.fixture
def scenario(pod: Gateway) -> Iterator[Scenario]:
    with pod.scenario() as value:
        yield value


@pytest.fixture
def tickets(scenario: Scenario) -> Iterator[Tickets]:
    with tickets_server(scenario, "build", "other") as value:
        yield value


def _permission(server: str, account: str | None) -> dict[str, JsonValue]:
    grants: Final[dict[str, JsonValue]] = {} if account is None else {"mcp_auth_profiles": {server: account}}
    return {"mcp_servers": [server], **grants}


def _assigned_key(scenario: Scenario, server: str, account: str = "build", **fields: JsonValue) -> str:
    key: Final = scenario.key(object_permission={"mcp_servers": [server]}, **fields)
    write_grants(key_holder(key), {server: account})
    return key


def _ok(pod: Gateway, path: str, body: Mapping[str, JsonValue], *, key: str | None = None) -> dict[str, JsonValue]:
    response: Final = pod.request("POST", path, body, key=key)
    assert response.status_code == 200, f"{path}: {response.text}"
    return object_value(response.json())


def _read_everywhere(pod: Gateway, key: str, caller: str | None = None) -> tuple[Mapping[str, JsonValue], ...]:
    """The key as /key/info, /v2/key/info and /key/list answer it. /v2/key/info carries no permission."""
    one: Final = pod.request("GET", "/key/info", key=caller, params={"key": key})
    many: Final = _ok(pod, "/v2/key/info", {"keys": [key]}, key=caller)
    listed: Final = pod.request(
        "GET", "/key/list", key=caller, params={"return_full_object": "true", "key_hash": key_hash(key)}
    )
    assert (one.status_code, listed.status_code) == (200, 200), f"{one.text} {listed.text}"
    (info,) = list_value(many["info"])
    (entry,) = list_value(listed.json()["keys"])
    return object_value(one.json()["info"]), object_value(info), object_value(entry)


def _shows(answers: tuple[Mapping[str, object], ...], expected: str) -> None:
    one, batched, listed_entry = answers
    assert [shown_grants(shown.get("object_permission")) for shown in (one, listed_entry)] == [expected] * 2
    assert batched.get("object_permission") is None


@pytest.mark.asyncio
async def test_reads(pod: Gateway, scenario: Scenario, tickets: Tickets, monkeypatch: pytest.MonkeyPatch) -> None:
    server: Final = tickets.server
    owner: Final = scenario.user(user_role="internal_user")
    key: Final = _assigned_key(scenario, server, "build", user_id=owner)
    bare: Final = scenario.key(user_id=owner)
    viewer: Final = user_key(scenario, "proxy_admin_viewer")

    for admin in (pod.key, viewer):
        one, batched, listed_entry = _read_everywhere(pod, key, admin)
        assert [shown_grants(shown.get("object_permission")) for shown in (one, listed_entry)] == [
            {server: "build"}
        ] * 2
        assert batched.get("object_permission") is None
    for hidden in _read_everywhere(pod, key, key):
        assert "mcp_auth_profiles" not in json.dumps(hidden.get("object_permission"))
    assert "object_permission" not in {name for name, value in _read_everywhere(pod, bare)[1].items() if value}

    async with local_pod(monkeypatch) as worker:
        listed: Final = await list_key_helper(
            worker.client,
            page=1,
            size=10,
            user_id=None,
            team_id=None,
            organization_id=None,
            key_alias=None,
            key_hash=key_hash(key),
            return_full_object=True,
        )
    assert listed["total_count"] == 1
    assert "build" not in str(listed["keys"])

    column: Final = 'ALTER TABLE "LiteLLM_ObjectPermissionTable" RENAME COLUMN {} TO {}'
    write_rows(column.format("mcp_auth_profiles", "mcp_auth_profiles_away"), ())
    try:
        _shows(_read_everywhere(pod, key), "unavailable")
    finally:
        write_rows(column.format("mcp_auth_profiles_away", "mcp_auth_profiles"), ())
    write_grants(key_holder(key), [])
    _shows(_read_everywhere(pod, key), "unreadable")


def _shown(pod: Gateway, key: str) -> tuple[object, ...]:
    """The account map as /key/info and /key/list show it."""
    one, _, listed = _read_everywhere(pod, key)
    return tuple(object_value(entry["object_permission"]).get("mcp_auth_profiles") for entry in (one, listed))


def test_reads_show_accounts_from_the_replica_while_the_writer_is_down(
    cluster: Cluster, scenario: Scenario, tickets: Tickets, tmp_path: Path
) -> None:
    key: Final = _assigned_key(scenario, tickets.server)
    replica: Final = plaintext_database_url(cluster.database_url)
    cut: Final = f"cut-the-writer-{uuid.uuid4().hex}"
    with (
        database_relay(replica, cut.encode(), outage_seconds=None) as (relay, writer),
        owned_proxy(
            cluster.pod,
            tmp_path,
            {
                **cluster.environment,
                "DATABASE_URL": plaintext_database_url(writer),
                "DATABASE_URL_READ_REPLICA": replica,
            },
        ) as split,
    ):
        relay.arm()
        split.request("POST", "/key/update", {"key": key, "key_alias": cut})
        assert relay.tripped.is_set(), "the write never reached the writer"

        assert _shown(split, key) == ({tickets.server: "build"},) * 2


def test_a_dropped_map_read_shows_unavailable_and_keeps_the_page(
    cluster: Cluster, scenario: Scenario, tickets: Tickets, tmp_path: Path
) -> None:
    key: Final = _assigned_key(scenario, tickets.server)
    database: Final = plaintext_database_url(cluster.database_url)
    with (
        dropped_connection_relay(database, b"jsonb_array_elements_text") as (relay, url),
        owned_proxy(
            cluster.pod,
            tmp_path,
            {**cluster.environment, "DATABASE_URL": plaintext_database_url(url) + "&statement_cache_size=0"},
        ) as pod,
    ):
        relay.arm()

        assert _shown(pod, key) == ("unavailable",) * 2
        assert relay.dropped.is_set()


# The cases below need a license the runner may not have. They drive the same endpoint functions in this process
# against the cluster's database, with only the license check faked.
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="account-admin", api_key="stub-admin")


@asynccontextmanager
async def _licensed_worker(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm, "store_audit_logs", True)
    async with local_pod(monkeypatch):
        yield


def _audited(key: str, action: str) -> object:
    rows: Final = read_rows(
        'SELECT updated_values FROM "LiteLLM_AuditLog" WHERE object_id = %s AND action = %s ORDER BY updated_at',
        (key_hash(key), action),
    )
    if not rows:
        return "no row"
    values: Final = object_value(rows[-1]["updated_values"])
    permission: Final = values.get("object_permission")
    return object_value(permission).get("mcp_auth_profiles", "absent") if permission else "absent"
