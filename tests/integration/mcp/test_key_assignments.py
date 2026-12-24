"""``object_permission.mcp_auth_profiles`` on key create and key reads."""

import asyncio
import json
import os
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Final

import pytest
from integration._support.auth_accounts import (
    Cluster,
    Tickets,
    account_cluster,
    grants_of,
    key_hash,
    key_holder,
    refused_writes,
    row_of,
    shown_grants,
    tickets_server,
    use_cluster_database,
    user_key,
    write_grants,
)
from integration._support.auth_profiles import local_pod, until
from integration._support.client import (
    Gateway,
    Scenario,
    eventually,
    list_value,
    object_value,
)
from integration._support.database import read_rows, write_rows
from integration._support.database_relay import database_relay, dropped_connection_relay, plaintext_database_url
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from psycopg import sql
from pydantic import JsonValue

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    GenerateKeyRequest,
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.management_endpoints.key_management_endpoints import (
    generate_key_fn,
    list_key_helper,
)
from litellm.proxy.management_helpers.holder_permissions import PermissionHolder, plan_permission_edit
from litellm.proxy.management_helpers.mcp_auth_profile_key_grants import GrantedKeyWriter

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


def test_create_refused(pod: Gateway, tickets: Tickets) -> None:
    alias: Final = f"refused-{uuid.uuid4().hex}"
    body: Final[dict[str, JsonValue]] = {
        "key_alias": alias,
        "object_permission": _permission(tickets.server, "missing"),
    }

    response: Final = pod.request("POST", "/key/generate", body)

    assert response.status_code == 400, response.text
    assert read_rows('SELECT token FROM "LiteLLM_VerificationToken" WHERE key_alias = %s', (alias,)) == []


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


def _accept_alert(request: Request) -> Reply:
    return Reply(body=b"ok", content_type="text/plain")


def test_access_groups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    alerting: Final = {
        "general_settings": {"alerting": ["slack"], "alert_types": ["db_exceptions"]},
        "mcp_servers": {
            "configured": {"url": "https://upstream.invalid/mcp", "transport": "http", "server_id": _CONFIGURED}
        },
    }
    with wire_server(_accept_alert) as alerts:
        environment: Final = {"SLACK_WEBHOOK_URL": alerts.url, "DEFAULT_FLUSH_INTERVAL_SECONDS": "1"}
        with account_cluster(tmp_path, environment, sections=alerting) as alerting_cluster:
            use_cluster_database(alerting_cluster, monkeypatch)
            _access_groups(alerting_cluster.pod, lambda: tuple(request.body for request in alerts.drain()))


def _access_groups(pod: Gateway, drain: Callable[[], tuple[bytes, ...]]) -> None:
    key: Final = f"sk-{uuid.uuid4().hex}"
    group: Final = f"group-{uuid.uuid4().hex}"
    write_rows(
        'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name, assigned_key_ids) '
        "VALUES (%s, %s, %s)",
        (group, group, [key_hash(key)]),
    )
    permission: Final[dict[str, JsonValue]] = _permission(_CONFIGURED, "default")
    sent: Final[dict[str, JsonValue]] = {"key": key, "access_group_ids": [group], "object_permission": permission}
    _ok(pod, "/key/generate", sent)
    (stored,) = read_rows(
        'SELECT assigned_key_ids FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = %s', (group,)
    )
    assert stored["assigned_key_ids"] == [key_hash(key)]
    assert row_of(key_holder(key))["access_group_ids"] == [group]
    assert grants_of(key_holder(key)) == {_CONFIGURED: "default"}

    absent: Final = f"absent-{uuid.uuid4().hex}"
    alias: Final = f"refused-{uuid.uuid4().hex}"
    refused: Final = pod.request(
        "POST", "/key/generate", {"key_alias": alias, "access_group_ids": [absent], "object_permission": permission}
    )
    assert refused.status_code == 400 and absent in refused.text, refused.text
    assert not read_rows('SELECT token FROM "LiteLLM_VerificationToken" WHERE key_alias = %s', (alias,))

    # Alerts leave in order, so once this later one arrives, an alert for the refusal would have arrived too.
    control: Final = f"control-{uuid.uuid4().hex}"
    with refused_writes(_KEYS, sql.SQL("NEW.key_alias = {}").format(sql.Literal(control))):
        failed: Final = pod.request("POST", "/key/generate", {"key_alias": control})
    assert failed.status_code >= 400, failed.text
    seen: Final[list[bytes]] = []
    eventually(lambda: seen.extend(drain()) or b"".join(seen), lambda text: b"injected write failure" in text, 40)
    assert absent.encode() not in b"".join(seen) and b"Access group" not in b"".join(seen)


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


@pytest.mark.asyncio
async def test_licensed_audit_rows_name_a_new_keys_map(
    pod: Gateway, scenario: Scenario, tickets: Tickets, monkeypatch: pytest.MonkeyPatch
) -> None:
    server: Final = tickets.server

    async with _licensed_worker(monkeypatch):
        created: Final = await generate_key_fn(
            data=GenerateKeyRequest.model_validate({"object_permission": _permission(server, "build")}),
            user_api_key_dict=_ADMIN,
            litellm_changed_by=None,
            key_writer=None,
        )
        assert created is not None
        key: Final = created.key
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [key]})
        await until(lambda: asyncio.to_thread(_audited, key, "created"), {server: "build"})

        plain: Final = await generate_key_fn(
            data=GenerateKeyRequest.model_validate({"object_permission": {"mcp_servers": [server]}}),
            user_api_key_dict=_ADMIN,
            litellm_changed_by=None,
            key_writer=None,
        )
        assert plain is not None
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [plain.key]})
        await until(lambda: asyncio.to_thread(_audited, plain.key, "created"), "absent")


@pytest.mark.asyncio
async def test_a_granted_key_waits_for_a_busy_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """Creates arriving together queue for a connection longer than the two seconds a transaction gets by default."""
    token: Final = uuid.uuid4().hex
    database_url: Final = os.environ["DATABASE_URL"]
    monkeypatch.setenv("DATABASE_URL", database_url + ("&" if "?" in database_url else "?") + "connection_limit=2")
    async with local_pod(monkeypatch) as pod:
        monkeypatch.setenv("DATABASE_URL", database_url)
        edit: Final = await plan_permission_edit(pod.client, _ADMIN, PermissionHolder("key"), {"mcp_servers": []}, None)
        assert edit is not None
        permission: Final = edit.write.object_permission_id
        writer: Final = GrantedKeyWriter(pod.client, edit, None, ())
        try:
            held: Final = timedelta(seconds=10)
            async with pod.client.tx(timeout=held) as first, pod.client.tx(timeout=held):
                saving: Final = asyncio.create_task(writer({"token": token}))
                await first.query_raw("SELECT pg_sleep(3)::text")
            assert (await saving).object_permission_id == permission
        finally:
            write_rows('DELETE FROM "LiteLLM_VerificationToken" WHERE token = %s', (token,))
            write_rows('DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s', (permission,))
