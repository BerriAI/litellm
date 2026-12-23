"""``object_permission.mcp_auth_profiles`` on key update, bulk update and regenerate."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final

import pytest
from integration._support.auth_accounts import (
    LICENSED,
    Cluster,
    Tickets,
    account_cluster,
    bearer,
    created_by_its_owner,
    delete_row,
    grants_of,
    key_hash,
    key_holder,
    permission_id,
    permission_of,
    refused_writes,
    row_of,
    shown_grants,
    tickets_server,
    use_cluster_database,
    user_key,
    while_row_is_locked,
    write_grants,
)
from integration._support.auth_profiles import local_pod, until
from integration._support.client import (
    Gateway,
    Scenario,
    eventually,
    list_value,
    object_value,
    string_value,
)
from integration._support.database import read_rows, write_rows
from psycopg import sql
from pydantic import JsonValue
from starlette.requests import Request as HTTPRequest

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LitellmUserRoles,
    ProxyException,
    RegenerateKeyRequest,
    UpdateKeyRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.management_endpoints.key_management_endpoints import (
    bulk_update_keys,
    regenerate_key_fn,
    update_key_fn,
)
from litellm.types.proxy.management_endpoints.key_management_endpoints import BulkUpdateKeyRequest
from litellm.types.proxy.management_endpoints.request_base import PermissionWithAccounts

_KEYS: Final = "LiteLLM_VerificationToken"

_PERMISSIONS: Final = "LiteLLM_ObjectPermissionTable"

_CONFIGURED: Final = "configured-tickets"

_REGENERATE: Final = pytest.param("regenerate", marks=LICENSED)

_HOOK: Final = """import json
import os


async def refuse_maps(data):
    if data.key_alias == "hook-control":
        return {"decision": False, "message": "hook control"}
    permission = data.object_permission
    if permission is None or "mcp_auth_profiles" not in permission.model_fields_set:
        return {"decision": True}
    return {"decision": False, "message": "hook saw " + json.dumps(permission.mcp_auth_profiles)}
"""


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


def _replaceable_key(pod: Gateway, scenario: Scenario, server: str, **fields: JsonValue) -> str:
    """An assigned key that a test may regenerate or lose, so its cleanup accepts a 404."""
    body: Final[dict[str, JsonValue]] = {"object_permission": {"mcp_servers": [server]}, **fields}
    key: Final = string_value(_ok(pod, "/key/generate", body)["key"])
    scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [key]})
    write_grants(key_holder(key), {server: "build"})
    return key


def _ok(pod: Gateway, path: str, body: Mapping[str, JsonValue], *, key: str | None = None) -> dict[str, JsonValue]:
    response: Final = pod.request("POST", path, body, key=key)
    assert response.status_code == 200, f"{path}: {response.text}"
    return object_value(response.json())


@pytest.mark.parametrize("named_by", ("key", "key_alias"))
def test_update_meanings(pod: Gateway, scenario: Scenario, tickets: Tickets, named_by: str) -> None:
    with tickets_server(scenario, "build") as second:
        first, other = tickets.server, second.server
        alias: Final = f"alias-{uuid.uuid4().hex}"
        key: Final = scenario.key(key_alias=alias, object_permission={"mcp_servers": [first, other]})
        name: Final[dict[str, JsonValue]] = {"key": key} if named_by == "key" else {"key_alias": alias}
        whole: Final[dict[str, JsonValue]] = {first: "build", other: "build"}

        def update(permission: JsonValue) -> dict[str, JsonValue]:
            return _ok(pod, "/key/update", {**name, "object_permission": permission})

        def saved(permission: JsonValue, expected: object) -> None:
            assert shown_grants(update(permission).get("object_permission")) == expected
            assert grants_of(key_holder(key)) == expected

        saved({"mcp_auth_profiles": whole}, whole)
        update({"mcp_servers": [first, other]})
        assert grants_of(key_holder(key)) == whole
        update(None)
        assert grants_of(key_holder(key)) in (whole, None)
        _ok(pod, "/key/update", {**name, "object_permission": {"mcp_servers": [first, other]}})
        write_grants(key_holder(key), whole)

        for emptied in (None, {}):
            saved({"mcp_auth_profiles": whole}, whole)
            update({"mcp_auth_profiles": emptied})
            assert not grants_of(key_holder(key))
        saved({"mcp_auth_profiles": whole}, whole)
        saved({"mcp_auth_profiles": {first: "other"}}, {first: "other"})
        second.settles((pod,), key, (200, b"Bearer default-bearer"))
        saved({"mcp_auth_profiles": {first: "default"}}, {first: "default"})
        tickets.settles((pod,), key, (200, b"Bearer default-bearer"))


def _send_change(pod: Gateway, path: str, key: str, permission: Mapping[str, JsonValue]) -> tuple[int, str]:
    """Send the map with a budget. A refused bulk item reads as its status in ``failed_updates``."""
    change: Final[dict[str, JsonValue]] = {"key": key, "max_budget": 7.25, "object_permission": dict(permission)}
    match path:
        case "update":
            response = pod.request("POST", "/key/update", change)
        case "regenerate":
            response = pod.request("POST", "/key/regenerate", change)
        case _:
            response = pod.request("POST", "/key/bulk_update", {"keys": [change]})
    if path == "bulk" and response.status_code == 200 and response.json()["failed_updates"]:
        return 400, response.text
    return response.status_code, response.text


_LOST_RACES: Final = (
    *(
        pytest.param(path, failing, marks=LICENSED if path == "regenerate" else (), id=f"{path}-{failing}")
        for failing in ("map-write", "key-row", "commit", "deleted", "rotated")
        for path in ("update", "regenerate", "bulk")
    ),
    pytest.param("update", "project", marks=LICENSED, id="update-project"),
)


def _lose_the_project_race(pod: Gateway, scenario: Scenario, server: str) -> None:
    """The key row changes while a map and a project assignment wait to be written."""
    team: Final = scenario.team(object_permission={"mcp_servers": [server]})
    key: Final = scenario.key(team_id=team, object_permission={"mcp_servers": [server]})
    project: Final = f"project-{uuid.uuid4().hex}"
    write_rows(
        'INSERT INTO "LiteLLM_ProjectTable" (project_id, team_id, created_by, updated_by) VALUES (%s, %s, %s, %s)',
        (project, team, "account-admin", "account-admin"),
    )
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_ProjectTable" WHERE project_id = %s', (project,))
    holder: Final = key_holder(key)
    write_grants(holder, {server: "build"})
    permission: Final = permission_id(holder)
    before: Final = permission_of(holder)
    changed: Final = sql.SQL('UPDATE "LiteLLM_VerificationToken" SET max_budget = 1 WHERE token = {}').format(
        sql.Literal(holder.id)
    )
    sent: Final[dict[str, JsonValue]] = {
        "key": key,
        "project_id": project,
        "object_permission": _permission(server, "other"),
    }

    def send() -> tuple[int, str]:
        response: Final = pod.request("POST", "/key/update", sent)
        return response.status_code, response.text

    status, text = while_row_is_locked(_KEYS, "token", holder.id, send, changed)

    assert status == 400, text
    assert "Project assignment failed because the key was updated concurrently" in text, text
    assert permission_of(holder) == before
    assert row_of(holder)["project_id"] is None


@pytest.mark.parametrize(("path", "failing"), _LOST_RACES)
def test_all_or_nothing(pod: Gateway, scenario: Scenario, tickets: Tickets, path: str, failing: str) -> None:
    server: Final = tickets.server
    if failing == "project":
        _lose_the_project_race(pod, scenario, server)
        return
    # The lost-key cases leave nothing to delete, so this cleanup accepts a 404.
    key: Final = string_value(_ok(pod, "/key/generate", {"object_permission": {"mcp_servers": [server]}})["key"])
    scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [key]})
    holder: Final = key_holder(key)
    write_grants(holder, {server: "build"})
    permission: Final = permission_id(holder)
    before: Final = (row_of(holder), permission_of(holder))
    change: Final = _permission(server, "other")

    def send() -> tuple[int, str]:
        return _send_change(pod, path, key, change)

    if failing in ("deleted", "rotated"):
        lost: Final = (
            delete_row(_KEYS, "token", holder.id)
            if failing == "deleted"
            else sql.SQL('UPDATE "LiteLLM_VerificationToken" SET token = {} WHERE token = {}').format(
                sql.Literal(f"rotated-{uuid.uuid4().hex}"), sql.Literal(holder.id)
            )
        )
        status, text = while_row_is_locked(_KEYS, "token", holder.id, send, lost)
        assert status == (400 if path == "bulk" else 404), text
        (stored,) = read_rows(
            'SELECT mcp_auth_profiles FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
            (permission,),
        )
        assert stored["mcp_auth_profiles"] == {server: "build"}
        return

    new_map: Final = sql.SQL("NEW.mcp_auth_profiles ->> {} = 'other'").format(sql.Literal(server))
    table, condition = (_KEYS, sql.SQL("NEW.max_budget = 7.25")) if failing == "key-row" else (_PERMISSIONS, new_map)
    with refused_writes(table, condition, at_commit=failing == "commit"):
        status, text = send()
    assert status >= 400, text
    assert (row_of(holder), permission_of(holder)) == before

    status, text = send()
    assert status == 200, text
    if path != "regenerate":
        assert grants_of(holder) == {server: "other"}
        assert row_of(holder)["max_budget"] == 7.25


def test_bulk(pod: Gateway, scenario: Scenario, tickets: Tickets) -> None:
    server: Final = tickets.server
    keys: Final = tuple(scenario.key(object_permission={"mcp_servers": [server]}) for _ in range(3))
    items: Final = (
        {"key": keys[0], "object_permission": {"mcp_auth_profiles": {server: "build"}}},
        {"key": keys[1], "max_budget": 9.0, "object_permission": {"mcp_auth_profiles": {server: "nobody"}}},
        {"key": keys[2], "object_permission": {"mcp_auth_profiles": {"not-listed": "build"}}},
    )
    untouched: Final = tuple(row_of(key_holder(key)) for key in keys[1:])

    answer: Final = _ok(pod, "/key/bulk_update", {"keys": list(items)})

    assert [object_value(item)["key"] for item in list_value(answer["successful_updates"])] == [keys[0]]
    assert [object_value(item)["key"] for item in list_value(answer["failed_updates"])] == list(keys[1:])
    assert tuple(grants_of(key_holder(key)) for key in keys) == ({server: "build"}, None, None)
    assert tuple(row_of(key_holder(key)) for key in keys[1:]) == untouched

    wrong: Final = pod.request(
        "POST",
        "/key/bulk_update",
        {"keys": [items[0], {"key": keys[1], "object_permission": {"mcp_auth_profiles": 5}}]},
    )
    assert wrong.status_code == 422, wrong.text


@LICENSED
def test_regenerate(pod: Gateway, scenario: Scenario, tickets: Tickets) -> None:
    server: Final = tickets.server
    current = _replaceable_key(pod, scenario, server)

    def regenerate(**fields: JsonValue) -> str:
        new: Final = string_value(_ok(pod, "/key/regenerate", {"key": current, **fields})["key"])
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [new]})
        return new

    current = regenerate()
    assert grants_of(key_holder(current)) == {server: "build"}
    current = regenerate(object_permission={"mcp_auth_profiles": {server: "other"}})
    assert grants_of(key_holder(current)) == {server: "other"}
    old: Final = current
    current = regenerate(grace_period="1h", object_permission={"mcp_auth_profiles": {server: "build"}})
    tickets.settles((pod,), current, bearer("build-token"))
    tickets.settles((pod,), old, bearer("build-token"))
    current = regenerate(object_permission={"mcp_auth_profiles": None})
    assert not grants_of(key_holder(current))


def test_requests_without_the_field(pod: Gateway, scenario: Scenario, tickets: Tickets) -> None:
    server: Final = tickets.server
    team: Final = scenario.team(object_permission={"mcp_servers": [server]})
    owner: Final = scenario.user(user_role="internal_user")
    key: Final = _assigned_key(scenario, server, "build", team_id=team, user_id=owner)
    own: Final = scenario.key(user_id=owner)
    created_by_its_owner(own, owner)

    for body, caller in (
        ({"key_alias": f"renamed-{uuid.uuid4().hex}"}, None),
        ({"max_budget": 4.0}, None),
        ({"object_permission": {"mcp_servers": [server]}}, None),
        ({"object_permission": None}, None),
        ({"key_alias": f"owned-{uuid.uuid4().hex}"}, own),
    ):
        target = own if caller is own else key
        _ok(pod, "/key/update", {"key": target, **body}, key=caller)
    _ok(pod, "/team/key/bulk_update", {"team_id": team, "all_keys_in_team": True, "update_fields": {"max_budget": 3.0}})
    permission: Final = permission_of(key_holder(key))
    assert permission is None or permission["mcp_auth_profiles"] == {server: "build"}


@LICENSED
def test_rotation_keeps_the_assignment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rotation: Final = {"LITELLM_KEY_ROTATION_ENABLED": "true", "LITELLM_KEY_ROTATION_CHECK_INTERVAL_SECONDS": "2"}
    with account_cluster(tmp_path, rotation) as rotating:
        use_cluster_database(rotating, monkeypatch)
        with rotating.pod.scenario() as scenario, tickets_server(scenario, "build") as tickets:
            key: Final = _replaceable_key(
                rotating.pod, scenario, tickets.server, auto_rotate=True, rotation_interval="3s"
            )
            permission: Final = permission_id(key_holder(key))
            rows: Final = eventually(
                lambda: read_rows(
                    'SELECT token FROM "LiteLLM_VerificationToken" WHERE object_permission_id = %s', (permission,)
                ),
                lambda found: bool(found) and found[0]["token"] != key_hash(key),
                seconds=60,
            )
            assert len(rows) == 1
            (stored,) = read_rows(
                'SELECT mcp_auth_profiles FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
                (permission,),
            )
            assert stored["mcp_auth_profiles"] == {tickets.server: "build"}


def test_who(pod: Gateway, scenario: Scenario, tickets: Tickets) -> None:
    server: Final = tickets.server
    owner: Final = scenario.user(user_role="internal_user")
    key: Final = _assigned_key(scenario, server, "build", user_id=owner)
    created_by_its_owner(key, owner)
    member: Final = scenario.key(user_id=owner)
    viewer: Final = user_key(scenario, "proxy_admin_viewer")
    changed: Final[dict[str, JsonValue]] = {"key": key, "object_permission": {"mcp_auth_profiles": {server: "other"}}}
    same: Final[dict[str, JsonValue]] = {"key": key, "object_permission": {"mcp_auth_profiles": {server: "build"}}}

    anonymous: Final = pod.client.post("/key/update", json=changed)
    assert anonymous.status_code == 401, anonymous.text
    for body, caller, status in ((changed, member, 403), (same, member, 200), (changed, viewer, 403)):
        response = pod.request("POST", "/key/update", body, key=caller)
        assert response.status_code == status, response.text
        assert grants_of(key_holder(key)) == {server: "build"}


def test_overlap(pod: Gateway, scenario: Scenario, tickets: Tickets) -> None:
    server: Final = tickets.server
    key: Final = _assigned_key(scenario, server, "build")

    def send(permission: Mapping[str, JsonValue]) -> int:
        return pod.request("POST", "/key/update", {"key": key, "object_permission": dict(permission)}).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        for round_number in range(8):
            account = "other" if round_number % 2 == 0 else "build"
            plain = pool.submit(send, {"mcp_servers": [server]})
            mapped = pool.submit(send, {"mcp_auth_profiles": {server: account}})
            assert (plain.result(), mapped.result()) == (200, 200)
            assert grants_of(key_holder(key)) == {server: account}


@pytest.mark.parametrize("path", ("update", "bulk", _REGENERATE))
def test_policies_see_the_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    (tmp_path / "auth_map_hook.py").write_text(_HOOK)
    settings: Final = {"general_settings": {"custom_key_update": "auth_map_hook.refuse_maps"}}
    with account_cluster(tmp_path, sections=settings) as hooked:
        use_cluster_database(hooked, monkeypatch)
        with hooked.pod.scenario() as scenario, tickets_server(scenario, "build", "other") as tickets:
            server: Final = tickets.server
            key: Final = _assigned_key(scenario, server, "build")
            control: Final = hooked.pod.request("POST", "/key/update", {"key": key, "key_alias": "hook-control"})
            assert control.status_code == 403 and "hook control" in control.text, control.text
            for grants in ({server: "other"}, None):
                status, text = _send_change(hooked.pod, path, key, {"mcp_auth_profiles": grants})
                assert status >= 400, text
                assert "hook saw " in text and ("other" if grants else "null") in text.split("hook saw ", 1)[1]
                assert grants_of(key_holder(key)) == {server: "build"}


# The cases below need a license the runner may not have. They drive the same endpoint functions in this process
# against the cluster's database, with only the license check faked.
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="account-admin", api_key="stub-admin")


@asynccontextmanager
async def _licensed_worker(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm, "store_audit_logs", True)
    async with local_pod(monkeypatch):
        yield


async def _regenerate(key: str, **fields: JsonValue) -> str:
    request: Final = RegenerateKeyRequest.model_validate({"key": key, **fields})
    response: Final = await regenerate_key_fn(key=None, data=request, user_api_key_dict=_ADMIN, litellm_changed_by=None)
    assert response is not None
    return response.key


@pytest.mark.parametrize("failing", ("map-write", "key-row", "commit", "deleted", "rotated"))
@pytest.mark.asyncio
async def test_licensed_regenerate_all_or_nothing(
    pod: Gateway, scenario: Scenario, tickets: Tickets, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    server: Final = tickets.server
    key: Final = _replaceable_key(pod, scenario, server)
    holder: Final = key_holder(key)
    permission: Final = permission_id(holder)
    before: Final = (row_of(holder), permission_of(holder))

    async def send() -> str:
        return await _regenerate(key, max_budget=7.25, object_permission={"mcp_auth_profiles": {server: "other"}})

    async with _licensed_worker(monkeypatch):
        if failing in ("deleted", "rotated"):
            lost: Final = (
                delete_row(_KEYS, "token", holder.id)
                if failing == "deleted"
                else sql.SQL('UPDATE "LiteLLM_VerificationToken" SET token = {} WHERE token = {}').format(
                    sql.Literal(f"rotated-{uuid.uuid4().hex}"), sql.Literal(holder.id)
                )
            )
            loop: Final = asyncio.get_running_loop()
            with pytest.raises(ProxyException) as refused:
                await asyncio.to_thread(
                    while_row_is_locked,
                    _KEYS,
                    "token",
                    holder.id,
                    lambda: asyncio.run_coroutine_threadsafe(send(), loop).result(),
                    lost,
                )
            assert str(refused.value.code) == "404"
        else:
            new_map: Final = sql.SQL("NEW.mcp_auth_profiles ->> {} = 'other'").format(sql.Literal(server))
            table, condition = (
                (_KEYS, sql.SQL("NEW.max_budget = 7.25")) if failing == "key-row" else (_PERMISSIONS, new_map)
            )
            with refused_writes(table, condition, at_commit=failing == "commit"), pytest.raises(ProxyException):
                await send()
            assert (row_of(holder), permission_of(holder)) == before
    (stored,) = read_rows(
        'SELECT mcp_auth_profiles FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
        (permission,),
    )
    assert stored["mcp_auth_profiles"] == {server: "build"}


@pytest.mark.asyncio
async def test_licensed_regenerate_policy_sees_the_map(
    scenario: Scenario, tickets: Tickets, monkeypatch: pytest.MonkeyPatch
) -> None:
    server: Final = tickets.server
    key: Final = _assigned_key(scenario, server, "build")

    async def refuse_maps(data: UpdateKeyRequest) -> dict[str, object]:
        permission: Final = data.object_permission
        assert permission is not None
        assert isinstance(permission, PermissionWithAccounts)
        return {"decision": False, "message": "hook saw " + json.dumps(permission.mcp_auth_profiles)}

    async with _licensed_worker(monkeypatch):
        monkeypatch.setattr(proxy_server, "user_custom_key_update", refuse_maps)
        for grants, shown in (({server: "other"}, "other"), (None, "null")):
            with pytest.raises(ProxyException) as refused:
                await _regenerate(key, object_permission={"mcp_auth_profiles": grants})
            assert shown in refused.value.message.split("hook saw ", 1)[1]
            assert grants_of(key_holder(key)) == {server: "build"}


@pytest.mark.parametrize("soft_budget", (None, 3.0))
@pytest.mark.asyncio
async def test_licensed_project_assignment(
    scenario: Scenario, tickets: Tickets, monkeypatch: pytest.MonkeyPatch, soft_budget: float | None
) -> None:
    server: Final = tickets.server
    team: Final = scenario.team(object_permission={"mcp_servers": [server]})
    key: Final = scenario.key(team_id=team, object_permission={"mcp_servers": [server]})
    project: Final = f"project-{uuid.uuid4().hex}"
    write_rows(
        'INSERT INTO "LiteLLM_ProjectTable" (project_id, team_id, created_by, updated_by) VALUES (%s, %s, %s, %s)',
        (project, team, "account-admin", "account-admin"),
    )
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_ProjectTable" WHERE project_id = %s', (project,))
    extra: Final = {} if soft_budget is None else {"soft_budget": soft_budget}

    async with _licensed_worker(monkeypatch):
        sent: Final = UpdateKeyRequest.model_validate(
            {"key": key, "project_id": project, "object_permission": _permission(server, "build"), **extra}
        )
        http: Final = HTTPRequest({"type": "http", "method": "POST", "path": "/key/update", "headers": []})
        answer: Final = await update_key_fn(request=http, data=sent, user_api_key_dict=_ADMIN, litellm_changed_by=None)

    assert isinstance(answer, dict)
    assert shown_grants(answer["object_permission"]) == {server: "build"}
    assert grants_of(key_holder(key)) == {server: "build"}
    assert row_of(key_holder(key))["project_id"] == project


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
async def test_licensed_audit_rows_name_the_changed_map(
    pod: Gateway, scenario: Scenario, tickets: Tickets, monkeypatch: pytest.MonkeyPatch
) -> None:
    server: Final = tickets.server

    key: Final = _replaceable_key(pod, scenario, server)

    async with _licensed_worker(monkeypatch):
        await bulk_update_keys(
            data=BulkUpdateKeyRequest.model_validate(
                {"keys": [{"key": key, "object_permission": {"mcp_auth_profiles": {server: "other"}}}]}
            ),
            user_api_key_dict=_ADMIN,
            litellm_changed_by=None,
        )
        assert grants_of(key_holder(key)) == {server: "other"}
        await until(lambda: asyncio.to_thread(_audited, key, "updated"), {server: "other"})

        rotated: Final = await _regenerate(key, object_permission={"mcp_auth_profiles": None})
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [rotated]})
        await until(lambda: asyncio.to_thread(_audited, key, "rotated"), None)
