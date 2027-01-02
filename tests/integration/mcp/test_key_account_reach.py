"""Setting a key's account picks a login. It never changes which MCP servers the key reaches."""

import json
import os
import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import psycopg
import pytest
from integration._support.auth_accounts import (
    LICENSED,
    Cluster,
    Tickets,
    account_cluster,
    bearer,
    joined_pod,
    key_hash,
    key_holder,
    permission_of,
    tickets_server,
    use_cluster_database,
)
from integration._support.auth_profiles import local_pod
from integration._support.client import Gateway, Scenario, eventually, object_value, string_value
from integration._support.database import write_rows
from integration._support.mcp import McpCaller, mcp_peer, tool_calls
from psycopg.types.json import Jsonb
from pydantic import JsonValue, TypeAdapter

from litellm.proxy.management_helpers.object_permission_utils import has_own_mcp_scope
from litellm.repositories.object_permission_repository import ObjectPermissionRepository

_HEADERS: Final = TypeAdapter(dict[bytes, bytes])
_DEFAULT: Final = bearer("default-bearer")[1].decode()
_READ_ONLY: Final = bearer("read-only-token")[1].decode()
_REFUSED: Final = None


@pytest.fixture(scope="module")
def cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    sections: Final = {"general_settings": {"user_url_allowed_hosts": ["127.0.0.1"]}}
    with account_cluster(tmp_path_factory.mktemp("account-reach"), sections=sections) as value:
        yield value


@pytest.fixture
def pod(cluster: Cluster, monkeypatch: pytest.MonkeyPatch) -> Gateway:
    use_cluster_database(cluster, monkeypatch)
    return cluster.pod


@pytest.fixture
def scenario(pod: Gateway) -> Iterator[Scenario]:
    with pod.scenario() as value:
        yield value


@dataclass(frozen=True, slots=True)
class Fleet:
    """Three servers a team grants and one it doesn't, each with a default login and two accounts."""

    github: Tickets
    slack: Tickets
    linear: Tickets
    jira: Tickets
    team: str
    group: str  # the MCP access group ``github`` is in

    def servers(self) -> tuple[Tickets, ...]:
        return self.github, self.slack, self.linear, self.jira

    def granted(self, *servers: Tickets) -> dict[str, JsonValue]:
        return {"mcp_servers": [one.server for one in servers]}

    def reach(self, pod: Gateway, key: str) -> tuple[Mapping[str, tuple[str | None, str | None]], tuple[object, ...]]:
        """The login each server is called with over REST and /mcp, and what each of the two lists."""
        rest: Final = McpCaller(pod, key, "rest")
        rpc: Final = McpCaller(pod, key, "mcp")

        def login(server: Tickets) -> str | None:
            calls: Final = tool_calls(server.peer.drain())
            if not calls:
                return _REFUSED
            return _HEADERS.validate_python(calls[0]["headers"])[b"authorization"].decode()

        def both(server: Tickets) -> tuple[str | None, str | None]:
            server.peer.drain()
            rest.call("add", {"a": 2, "b": 3}, server_id=server.server)
            over_rest: Final = login(server)
            rpc.call(f"{server.alias}-add", {"a": 2, "b": 3})
            return over_rest, login(server)

        logins: Final = {one.server: both(one) for one in self.servers()}
        return logins, tuple(tuple(sorted(caller.list_tools().tools)) for caller in (rest, rpc))


@contextmanager
def _fleet(scenario: Scenario) -> Iterator[Fleet]:
    group: Final = f"scope-{uuid.uuid4().hex[:8]}"
    with (
        tickets_server(scenario, "read-only", "ops", mcp_access_groups=[group]) as github,
        tickets_server(scenario, "read-only") as slack,
        tickets_server(scenario, "read-only") as linear,
        tickets_server(scenario, "read-only") as jira,
    ):
        granted: Final[list[JsonValue]] = [github.server, slack.server, linear.server]
        team: Final = scenario.team(object_permission={"mcp_servers": granted})
        yield Fleet(github, slack, linear, jira, team, group)


@pytest.fixture
def fleet(scenario: Scenario) -> Iterator[Fleet]:
    with _fleet(scenario) as value:
        yield value


def _ok(pod: Gateway, path: str, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    response: Final = pod.request("POST", path, body)
    assert response.status_code == 200, f"{path}: {response.text}"
    return object_value(response.json())


def _set(pod: Gateway, path: str, key: str, fields: Mapping[str, JsonValue], grants: Mapping[str, JsonValue]) -> str:
    """Send only the account map. ``fields`` are what the key was generated with. Returns the key to use now."""
    return _send(pod, path, key, fields, {"mcp_auth_profiles": dict(grants)})


def _send(
    pod: Gateway, path: str, key: str, fields: Mapping[str, JsonValue], permission: Mapping[str, JsonValue]
) -> str:
    match path:
        case "update":
            _ok(pod, "/key/update", {"key": key, "object_permission": permission})
        case "bulk":
            answer: Final = _ok(pod, "/key/bulk_update", {"keys": [{"key": key, "object_permission": permission}]})
            assert answer["failed_updates"] == [], answer
        case "regenerate":
            return string_value(_ok(pod, "/key/regenerate", {"key": key, "object_permission": permission})["key"])
        case _:
            own: Final = fields.get("object_permission")
            merged: Final[dict[str, JsonValue]] = {**(object_value(own) if own else {}), **permission}
            return string_value(_ok(pod, "/key/generate", {**fields, "object_permission": merged})["key"])
    return key


def _with(logins: Mapping[str, tuple[str | None, str | None]], server: Tickets, account: str) -> Mapping[str, object]:
    before: Final = logins[server.server]
    return {
        **logins,
        server.server: tuple(None if one is None else bearer(f"{account}-token")[1].decode() for one in before),
    }


_UNLISTED: Final = (  # holders whose key starts with no permission row
    "team",
    "team-member",
    "submitter-in-team",
    "no-team",
    "member-without-team",
    "submitter",
    "admin-owner",
    "user-grants",
    "organization",
    "access-group",
)
_LISTED_KINDS: Final = ("empty-list", "no-mcp-servers", "all-proxy", "own-list")


def _fields(pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str) -> dict[str, JsonValue]:
    two: Final = fleet.granted(fleet.github, fleet.slack)
    match kind:
        case "user-grants":
            return {"user_id": scenario.user(object_permission=two)}
        case "team-member":
            return {"user_id": scenario.member(fleet.team), "team_id": fleet.team}
        case "organization":
            return {"organization_id": scenario.organization(object_permission=two)}
        case "access-group":
            name: Final = f"reach-{uuid.uuid4().hex[:8]}"
            made: Final = pod.request(
                "POST", "/v1/access_group", {"access_group_name": name, "access_mcp_server_ids": two["mcp_servers"]}
            )
            assert made.status_code == 201, made.text
            identity: Final = string_value(object_value(made.json())["access_group_id"])
            scenario.cleanups.callback(pod.request, "DELETE", f"/v1/access_group/{identity}")
            return {"access_group_ids": [identity]}
        case "no-mcp-servers":
            return {"team_id": fleet.team, "object_permission": {"mcp_servers": ["no-mcp-servers"]}}
        case "all-proxy":
            return {"team_id": fleet.team, "object_permission": {"mcp_servers": ["all-proxy-mcpservers"]}}
        case "own-list":
            return {"team_id": fleet.team, "object_permission": two}
        case "empty-list":
            return {"team_id": fleet.team, "object_permission": {"mcp_servers": []}}
        case "team":
            return {"team_id": fleet.team}
        case "admin-owner":
            return {"user_id": scenario.user(user_role="proxy_admin")}
        case "member-without-team":
            return {"user_id": scenario.member(fleet.team)}
        case "submitter":
            return {"user_id": _submitter(pod, scenario, fleet)}
        case "submitter-in-team":
            return {"user_id": _submitter(pod, scenario, fleet), "team_id": fleet.team}
        case _:
            return {}


def _listed(pod: Gateway, key: str) -> tuple[object, ...]:
    return tuple(tuple(sorted(McpCaller(pod, key, one).list_tools().tools)) for one in ("rest", "mcp"))


def _retirable(pod: Gateway, scenario: Scenario, **fields: JsonValue) -> str:
    """A new key that a test may regenerate: its cleanup accepts a 404."""
    key: Final = string_value(_ok(pod, "/key/generate", fields)["key"])
    scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [key]})
    return key


def _stored_list(key: str) -> object:
    """``mcp_servers`` as the row has it, or "no row"."""
    row: Final = permission_of(key_holder(key))
    return "no row" if row is None else row["mcp_servers"]


def _assert_account_changes_only_the_login(
    pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str, path: str
) -> None:
    fields: Final = _fields(pod, scenario, fleet, kind)
    account: Final[dict[str, JsonValue]] = {fleet.github.server: "read-only"}
    if path == "generate":
        plain: Final = _retirable(pod, scenario, **fields)
        if fleet.github.credential(pod, plain)[0] != 200:
            pytest.skip("a new key takes accounts only for servers it reaches")
        key, logins, listed = plain, *fleet.reach(pod, plain)
        before: object = _stored_list(plain)
        now = _set(pod, path, key, fields, account)
    else:
        key = _retirable(pod, scenario, **fields)
        logins, listed = fleet.reach(pod, key)
        before = _stored_list(key)
        now = _set(pod, path, key, fields, account)
    if now != key:
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [now]})

    reachable: Final = any(one is not None for one in logins[fleet.github.server])
    assert fleet.reach(pod, now) == (_with(logins, fleet.github, "read-only") if reachable else logins, listed)
    assert _stored_list(now) == (None if before == "no row" else before)


_PATHS: Final = ("update", "bulk", pytest.param("regenerate", marks=LICENSED), "generate")


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("kind", (*_UNLISTED, *_LISTED_KINDS))
def test_setting_an_account_never_changes_reach(
    pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str, path: str
) -> None:
    _assert_account_changes_only_the_login(pod, scenario, fleet, kind, path)


_SCOPES: Final = ("access-group", "toolset", "tool-permissions", "vector-stores")


def _toolset(pod: Gateway, scenario: Scenario, fleet: Fleet) -> str:
    body: Final[dict[str, JsonValue]] = {
        "toolset_name": f"scope-{uuid.uuid4().hex[:8]}",
        "tools": [{"server_id": fleet.github.server, "tool_name": "add"}],
    }
    made: Final = pod.request("POST", "/v1/mcp/toolset", body)
    assert made.status_code == 201, made.text
    identity: Final = string_value(object_value(made.json())["toolset_id"])
    scenario.cleanups.callback(pod.request, "DELETE", f"/v1/mcp/toolset/{identity}")
    return identity


def _scoped_holder(
    pod: Gateway, scenario: Scenario, fleet: Fleet, holder: str, scope: str
) -> tuple[Mapping[str, JsonValue], Mapping[str, JsonValue]]:
    """A holder's key fields, and a permission naming ``scope``, which its team, when it has one, allows."""
    toolset: Final = _toolset(pod, scenario, fleet) if scope == "toolset" else None
    named: Final[dict[str, JsonValue]] = {
        "access-group": {"mcp_access_groups": [fleet.group]},
        "toolset": {"mcp_toolsets": [toolset]},
        "tool-permissions": {"mcp_tool_permissions": {fleet.github.server: ["add"]}},
        "vector-stores": {"vector_stores": ["kept"]},
    }[scope]
    if holder == "admin-owner":
        return {"user_id": scenario.user(user_role="proxy_admin")}, named
    grant: Final[dict[str, JsonValue]] = {
        **fleet.granted(fleet.github, fleet.slack, fleet.linear),
        **{name: value for name, value in named.items() if name in ("mcp_access_groups", "mcp_toolsets")},
    }
    team: Final = scenario.team(object_permission=grant)
    return {"user_id": _submitter(pod, scenario, fleet, team=team), "team_id": team}, named


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("order", ("one-request", "later-edit"))
@pytest.mark.parametrize("scope", _SCOPES)
@pytest.mark.parametrize("holder", ("admin-owner", "submitter-in-team"))
def test_a_key_scoped_with_an_account_reaches_what_its_twin_without_one_does(
    pod: Gateway, scenario: Scenario, fleet: Fleet, holder: str, scope: str, order: str, path: str
) -> None:
    fields, named = _scoped_holder(pod, scenario, fleet, holder, scope)
    account: Final[dict[str, JsonValue]] = {"mcp_auth_profiles": {fleet.github.server: "read-only"}}

    def sent(*permissions: Mapping[str, JsonValue]) -> str:
        """A new key sent each of ``permissions`` in turn over ``path``. A later edit of a generated key updates it."""
        key = _retirable(pod, scenario, **fields)
        for index, permission in enumerate(permissions):
            key = _send(pod, "update" if index and path == "generate" else path, key, fields, permission)
            scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [key]})
        return key

    before: Final = _listed(pod, _retirable(pod, scenario, **fields))
    key: Final = sent({**account, **named}) if order == "one-request" else sent(account, named)

    if scope == "vector-stores":
        assert _listed(pod, key) == before
    else:
        assert _listed(pod, key) == _listed(pod, sent(named)) != before
        assert _stored_list(key) is None


def test_a_new_key_is_checked_against_the_scope_it_will_store(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    fields: Final = _fields(pod, scenario, fleet, "admin-owner")
    permission: Final = {
        "mcp_access_groups": [fleet.group],
        "mcp_auth_profiles": {fleet.slack.server: "read-only"},
    }

    refused: Final = pod.request("POST", "/key/generate", {**fields, "object_permission": permission})

    assert refused.status_code == 400, refused.text


_SETTINGS: Final[Mapping[str, Mapping[str, JsonValue]]] = MappingProxyType(
    {
        "allow-all-respects-scope": {"mcp_allow_all_keys_respects_mcp_scope": True},
        "key-access-must-be-defined": {"require_key_mcp_access_defined": True},
        "additive": {"mcp_user_permissions_mode": "additive"},
    }
)


@pytest.fixture(scope="module", params=tuple(_SETTINGS))
def setting_cluster(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    general: Final = {"user_url_allowed_hosts": ["127.0.0.1"], **_SETTINGS[request.param]}
    with account_cluster(tmp_path_factory.mktemp("account-reach-set"), sections={"general_settings": general}) as value:
        yield value


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("kind", ("team", "submitter-in-team", "no-team", "admin-owner", "empty-list"))
def test_an_account_keeps_reach_under_every_setting(
    setting_cluster: Cluster, monkeypatch: pytest.MonkeyPatch, kind: str, path: str
) -> None:
    use_cluster_database(setting_cluster, monkeypatch)
    pod: Final = setting_cluster.pod
    with pod.scenario() as scenario, _fleet(scenario) as fleet, tickets_server(scenario, allow_all_keys=True):
        _assert_account_changes_only_the_login(pod, scenario, fleet, kind, path)


def test_another_pod_reads_no_server_list_from_the_shared_cache(
    cluster: Cluster, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_cluster_database(cluster, monkeypatch)
    pod: Final = cluster.pod
    with joined_pod(cluster, tmp_path) as other, pod.scenario() as scenario, _fleet(scenario) as fleet:
        key: Final = scenario.key(user_id=_submitter(pod, scenario, fleet), team_id=fleet.team)
        listed: Final = eventually(lambda: _listed(other, key), lambda found: found == _listed(pod, key), seconds=45)

        _set(pod, "update", key, {}, {fleet.github.server: "read-only"})
        fleet.github.settles((pod, other), key, bearer("read-only-token"))

        assert (_listed(pod, key), _listed(other, key), _listed(other, key)) == (listed, listed, listed)


def test_an_account_never_opens_a_server(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    key: Final = scenario.key(team_id=fleet.team)
    logins, listed = fleet.reach(pod, key)
    grants: Final[dict[str, JsonValue]] = {fleet.jira.server: "read-only"}

    _set(pod, "update", key, {}, grants)

    assert fleet.reach(pod, key) == (logins, listed)
    refused: Final = pod.request(
        "POST", "/key/generate", {"team_id": fleet.team, "object_permission": {"mcp_auth_profiles": grants}}
    )
    assert refused.status_code == 400, refused.text


def test_change_and_clear_take_one_request(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    key: Final = scenario.key(team_id=fleet.team)
    logins, listed = fleet.reach(pod, key)
    _set(pod, "update", key, {}, {fleet.github.server: "read-only"})

    _set(pod, "update", key, {}, {fleet.github.server: "ops"})
    assert fleet.reach(pod, key) == (_with(logins, fleet.github, "ops"), listed)

    _set(pod, "update", key, {}, {})
    assert fleet.reach(pod, key) == (logins, listed)
    assert _stored_list(key) is None


def test_a_server_submitted_after_the_account_is_set_is_reached(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    user: Final = scenario.member(fleet.team)
    key: Final = scenario.key(team_id=fleet.team, user_id=user)
    plain: Final = scenario.key(team_id=fleet.team, user_id=user)
    _set(pod, "update", key, {}, {fleet.github.server: "read-only"})
    before: Final = _listed(pod, key)

    _submitter(pod, scenario, fleet, user=user)

    after: Final = eventually(lambda: _listed(pod, key), lambda found: found != before, seconds=45)
    assert after == _listed(pod, plain)


def test_a_key_that_leaves_its_team_reaches_what_one_without_an_account_does(
    pod: Gateway, scenario: Scenario, fleet: Fleet
) -> None:
    admin: Final = scenario.user(user_role="proxy_admin")
    key: Final = scenario.key(team_id=fleet.team, user_id=admin)
    plain: Final = scenario.key(team_id=fleet.team, user_id=admin)
    _set(pod, "update", key, {}, {fleet.github.server: "read-only"})

    for one in (key, plain):
        _ok(pod, "/key/update", {"key": one, "team_id": None})

    assert _listed(pod, key) == _listed(pod, plain)


def test_only_a_sent_server_list_narrows_the_key(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    owner: Final = _submitter(pod, scenario, fleet)
    key: Final = scenario.key(team_id=fleet.team, user_id=owner)
    narrowed: Final = scenario.key(team_id=fleet.team, user_id=owner, object_permission={"mcp_servers": []})
    before: Final = fleet.reach(pod, key)
    _set(pod, "update", key, {}, {fleet.github.server: "read-only"})

    _ok(pod, "/key/update", {"key": key, "object_permission": {"vector_stores": ["kept"]}})
    assert _stored_list(key) is None
    assert fleet.reach(pod, key)[1] == before[1]

    _ok(pod, "/key/update", {"key": key, "object_permission": {"mcp_servers": []}})
    assert _stored_list(key) == []
    assert _listed(pod, key) == _listed(pod, narrowed) != before[1]


def test_overlapping_edits_that_name_no_servers_store_none(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    key: Final = scenario.key(team_id=fleet.team)
    _set(pod, "update", key, {}, {fleet.github.server: "read-only"})
    edits: Final[tuple[dict[str, JsonValue], ...]] = (
        {"vector_stores": ["kept"]},
        {"mcp_auth_profiles": {fleet.github.server: "ops"}},
    )
    with ThreadPoolExecutor(2) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE', (key_holder(key).id,))
        waiting: Final = tuple(
            pool.submit(pod.request, "POST", "/key/update", {"key": key, "object_permission": edit}) for edit in edits
        )
        eventually(lambda: _blocked(os.environ["DATABASE_URL"]), lambda found: found == 2, seconds=30)
        holder.commit()
        answers: Final = [one.result(timeout=60) for one in waiting]

    assert [one.status_code for one in answers] == [200, 200], [one.text for one in answers]
    saved: Final = permission_of(key_holder(key))
    assert saved is not None
    assert (saved["mcp_servers"], saved["mcp_auth_profiles"]) == (None, {fleet.github.server: "ops"})


def _shown(pod: Gateway, key: str, caller: str | None = None) -> dict[str, JsonValue]:
    """The key's ``object_permission`` as ``/key/info`` shows it to ``caller``, the proxy admin by default."""
    response: Final = pod.request("GET", "/key/info", params={"key": key}, key=caller)
    assert response.status_code == 200, response.text
    return object_value(object_value(object_value(response.json())["info"])["object_permission"])


@pytest.mark.parametrize("path", ("update", "bulk", pytest.param("regenerate", marks=LICENSED)))
@pytest.mark.parametrize("kind", ("submitter-in-team", "submitter", "no-team", "admin-owner"))
def test_sending_a_read_permission_back_keeps_reach(
    pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str, path: str
) -> None:
    fields: Final = _fields(pod, scenario, fleet, kind)
    key: str = _retirable(pod, scenario, **fields)
    logins, listed = fleet.reach(pod, key)
    _set(pod, "update", key, {}, {fleet.github.server: "read-only"})

    for account in ("ops", "read-only"):
        read = _shown(pod, key)
        assert read["mcp_servers"] is None, read
        key = _send(pod, path, key, {}, {**read, "mcp_auth_profiles": {fleet.github.server: account}})
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [key]})

        reachable: Final = any(one is not None for one in logins[fleet.github.server])
        assert fleet.reach(pod, key) == (_with(logins, fleet.github, account) if reachable else logins, listed)
        assert _stored_list(key) is None


def test_a_team_admin_sends_a_read_permission_back_while_editing_another_field(
    pod: Gateway, scenario: Scenario, fleet: Fleet
) -> None:
    owner: Final = _submitter(pod, scenario, fleet, user=scenario.member(fleet.team, role="admin"))
    key: Final = scenario.key(team_id=fleet.team, user_id=owner)
    admin: Final = scenario.key(team_id=fleet.team, user_id=owner)  # a team admin may send one only on their own key
    _set(pod, "update", key, {}, {fleet.github.server: "read-only"})
    reach: Final = fleet.reach(pod, key)

    read: Final = _shown(pod, key, admin)
    assert read["mcp_servers"] is None and read.get("mcp_auth_profiles") is None, read
    answer: Final = pod.request(
        "POST", "/key/update", {"key": key, "metadata": {"seen": True}, "object_permission": read}, key=admin
    )

    assert answer.status_code == 200, answer.text
    assert object_value(object_value(answer.json())["object_permission"])["mcp_servers"] is None
    assert (fleet.reach(pod, key), _stored_list(key)) == (reach, None)


def test_a_deliberate_empty_list_is_shown_and_kept(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    key: Final = scenario.key(team_id=fleet.team, object_permission={"mcp_servers": []})
    reach: Final = fleet.reach(pod, key)

    read: Final = _shown(pod, key)
    assert read["mcp_servers"] == []
    _ok(pod, "/key/update", {"key": key, "object_permission": read})

    assert (fleet.reach(pod, key), _stored_list(key)) == (reach, [])


@pytest.mark.parametrize("path", ("update", "bulk", pytest.param("regenerate", marks=LICENSED)))
@pytest.mark.parametrize("kind", ("team", "empty-list", "own-list", "unset"))
def test_a_null_server_list_is_a_list_left_out(
    pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str, path: str
) -> None:
    fields: Final = _fields(pod, scenario, fleet, "team" if kind == "unset" else kind)
    key: Final = _retirable(pod, scenario, **fields)
    if kind == "unset":
        _set(pod, "update", key, {}, {fleet.github.server: "read-only"})
    reach: Final = fleet.reach(pod, key)
    before: Final = _stored_list(key)

    now: Final = _send(pod, path, key, {}, {"mcp_servers": None})
    scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [now]})

    assert fleet.reach(pod, now) == reach
    assert _stored_list(now) == (None if before == "no row" else before)


@pytest.mark.parametrize("viewer", ("proxy-admin", "owner"))
def test_a_key_list_shows_each_key_its_own_server_list(
    pod: Gateway, scenario: Scenario, fleet: Fleet, viewer: str
) -> None:
    user: Final = scenario.member(fleet.team)
    wanted: Final = {
        "unset": (scenario.key(team_id=fleet.team, user_id=user), None),
        "empty": (scenario.key(team_id=fleet.team, user_id=user, object_permission={"mcp_servers": []}), []),
        "own": (
            scenario.key(team_id=fleet.team, user_id=user, object_permission=fleet.granted(fleet.slack)),
            [fleet.slack.server],
        ),
    }
    _set(pod, "update", wanted["unset"][0], {}, {fleet.github.server: "read-only"})

    response: Final = pod.request(
        "GET",
        "/key/list",
        params={"user_id": user, "return_full_object": "true", "size": "50"},
        key=None if viewer == "proxy-admin" else wanted["own"][0],
    )

    assert response.status_code == 200, response.text
    listed: Final = {
        string_value(object_value(one)["token"]): object_value(object_value(one)["object_permission"] or {})
        for one in object_value(response.json())["keys"]
        if object_value(one)["object_permission"] is not None
    }
    assert {name: listed[key_hash(key)]["mcp_servers"] for name, (key, _) in wanted.items()} == {
        name: servers for name, (_, servers) in wanted.items()
    }


def _submitter(pod: Gateway, scenario: Scenario, fleet: Fleet, team: str | None = None, user: str | None = None) -> str:
    """A team member who registered a server that an admin then approved."""
    owner: Final = user or scenario.member(team or fleet.team)
    key: Final = scenario.key(team_id=team or fleet.team, user_id=owner)
    peers: Final = mcp_peer()
    peer: Final = peers.__enter__()
    scenario.cleanups.callback(peers.__exit__, None, None, None)
    alias: Final = "submitted" + uuid.uuid4().hex[:8]
    body: Final = {"server_name": alias, "alias": alias, **object_value(peer.registration())}
    made: Final = pod.client.post("/v1/mcp/server/register", json=body, headers={"x-litellm-api-key": key})
    assert made.status_code == 201, made.text
    server: Final = string_value(object_value(made.json())["server_id"])
    scenario.cleanups.callback(pod.request, "DELETE", f"/v1/mcp/server/{server}")
    approved: Final = pod.request("PUT", f"/v1/mcp/server/{server}/approve")
    assert approved.status_code == 200, approved.text
    return owner


def test_a_first_row_made_while_the_save_waits_is_kept(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    key: Final = scenario.key(team_id=fleet.team)
    servers: Final = [fleet.github.server, fleet.slack.server]
    grants: Final[dict[str, JsonValue]] = {"mcp_auth_profiles": {fleet.github.server: "read-only"}}
    with ThreadPoolExecutor(1) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE', (key_holder(key).id,))
        waiting: Final = pool.submit(pod.request, "POST", "/key/update", {"key": key, "object_permission": grants})
        eventually(lambda: _blocked(os.environ["DATABASE_URL"]), bool, seconds=30)
        row: Final = str(uuid.uuid4())
        holder.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES (%s, %s)',
            (row, servers),
        )
        holder.execute(
            'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = %s WHERE token = %s',
            (row, key_holder(key).id),
        )
        holder.commit()
        answer: Final = waiting.result(timeout=60)

    assert answer.status_code == 200, answer.text
    after: Final = permission_of(key_holder(key))
    assert after is not None
    assert (after["mcp_servers"], after["mcp_auth_profiles"]) == (servers, grants["mcp_auth_profiles"])


def _blocked(database_url: str) -> int:
    with psycopg.connect(database_url) as connection:
        found: Final = connection.execute(
            "SELECT 1 FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND query LIKE '%FOR UPDATE' "
            "AND datname = current_database()"
        ).fetchall()
    return len(found)


@pytest.fixture(scope="module")
def scoping_cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    sections: Final = {
        "general_settings": {"user_url_allowed_hosts": ["127.0.0.1"], "mcp_allow_all_keys_respects_mcp_scope": True}
    }
    with account_cluster(tmp_path_factory.mktemp("account-reach-scoped"), sections=sections) as value:
        yield value


def _moving(pod: Gateway, scenario: Scenario, fleet: Fleet, move: str) -> tuple[str, Mapping[str, JsonValue]]:
    """A key with no permission row, and the fields that move it."""
    # An admin's team key, so that leaving the team leaves it with the admin view.
    admin: Final = scenario.user(user_role="proxy_admin")
    match move:
        case "leaves-team":
            return _retirable(pod, scenario, team_id=fleet.team, user_id=admin), {"team_id": None}
        case "other-team":
            return _retirable(pod, scenario, team_id=fleet.team), {
                "team_id": scenario.team(object_permission=fleet.granted(fleet.github, fleet.slack))
            }
        case _:
            member: Final = scenario.member(fleet.team)
            return _retirable(pod, scenario, team_id=fleet.team, user_id=member), {
                "user_id": _submitter(pod, scenario, fleet)
            }


@pytest.mark.parametrize("path", ("update", "bulk", pytest.param("regenerate", marks=LICENSED)))
@pytest.mark.parametrize("move", ("leaves-team", "other-team", "new-owner"))
def test_a_move_reaches_the_same_with_and_without_an_account(
    pod: Gateway, scenario: Scenario, fleet: Fleet, move: str, path: str
) -> None:
    key, change = _moving(pod, scenario, fleet, move)
    account: Final[dict[str, JsonValue]] = {"mcp_auth_profiles": {fleet.github.server: "read-only"}}
    plain: Final = _retirable(pod, scenario, **{**_key_fields(pod, key), **change})
    body: Final[dict[str, JsonValue]] = {"key": key, **change, "object_permission": account}

    response: Final = pod.request(
        "POST",
        "/key/bulk_update" if path == "bulk" else f"/key/{path}",
        {"keys": [body]} if path == "bulk" else body,
    )

    assert response.status_code == 200, response.text
    answer: Final = object_value(response.json())
    assert not answer.get("failed_updates"), response.text
    now: Final = string_value(answer["key"]) if path == "regenerate" else key
    if now != key:
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [now]})
    assert _listed(pod, now) == _listed(pod, plain)
    assert _stored_list(now) is None


def _key_fields(pod: Gateway, key: str) -> Mapping[str, JsonValue]:
    info: Final = object_value(_ok_info(pod, key)["info"])
    return {name: info[name] for name in ("team_id", "user_id") if info.get(name) is not None}


_DEFAULT_TEAM: Final = "account-reach-default-team"


@pytest.fixture(scope="module")
def defaulting_cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    sections: Final = {
        "general_settings": {"user_url_allowed_hosts": ["127.0.0.1"]},
        "litellm_settings": {"default_key_generate_params": {"team_id": _DEFAULT_TEAM}},
    }
    with account_cluster(tmp_path_factory.mktemp("account-reach-default"), sections=sections) as value:
        yield value


def test_a_new_key_is_checked_against_its_default_team(
    defaulting_cluster: Cluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_cluster_database(defaulting_cluster, monkeypatch)
    pod: Final = defaulting_cluster.pod
    with pod.scenario() as scenario, _fleet(scenario) as fleet:
        scenario.team(team_id=_DEFAULT_TEAM, object_permission=fleet.granted(fleet.github, fleet.slack))
        accounts: Final[dict[str, JsonValue]] = {"mcp_auth_profiles": {fleet.github.server: "read-only"}}

        key: Final = scenario.key(object_permission=accounts)

        logins, _ = fleet.reach(pod, key)
        assert logins[fleet.github.server] == (_READ_ONLY, _READ_ONLY)
        assert logins[fleet.slack.server] == (_DEFAULT, _DEFAULT)
        user: Final = _submitter(pod, scenario, fleet, _DEFAULT_TEAM)
        owned: Final = scenario.key(user_id=user, object_permission=accounts)
        assert _listed(pod, owned) == _listed(pod, scenario.key(user_id=user))
        assert _stored_list(owned) is None


@pytest.mark.parametrize("path", ("update", "bulk", pytest.param("regenerate", marks=LICENSED)))
@pytest.mark.parametrize(
    ("kind", "setting"), (("admin-owner", "off"), ("submitter", "off"), ("no-team", "off"), ("no-team", "on"))
)
def test_clearing_an_account_on_a_key_with_no_permission_row_keeps_reach(
    cluster: Cluster,
    scoping_cluster: Cluster,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    kind: str,
    setting: str,
) -> None:
    chosen: Final = scoping_cluster if setting == "on" else cluster
    use_cluster_database(chosen, monkeypatch)
    pod: Final = chosen.pod
    with pod.scenario() as scenario, _fleet(scenario) as fleet:
        key: Final = _retirable(pod, scenario, **_fields(pod, scenario, fleet, kind))
        before: Final = _listed(pod, key)

        now: Final = _send(pod, path, key, {}, {"mcp_auth_profiles": None})
        if now != key:
            scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [now]})

        assert (_listed(pod, now), _stored_list(now)) == (before, None)


def _ok_info(pod: Gateway, key: str) -> dict[str, JsonValue]:
    response: Final = pod.request("GET", f"/key/info?key={key}")
    assert response.status_code == 200, response.text
    return object_value(response.json())


@pytest.mark.parametrize("path", ("update", "bulk", pytest.param("regenerate", marks=LICENSED)))
def test_an_empty_map_alone_never_narrows_a_key_without_a_team(
    pod: Gateway, scenario: Scenario, fleet: Fleet, path: str
) -> None:
    key: Final = _retirable(pod, scenario)
    before: Final = _listed(pod, key)

    now: Final = _set(pod, path, key, {}, {})
    if now != key:
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [now]})

    assert (_listed(pod, now), _stored_list(now)) == (before, None)


def _unlisted_row(scopes: Mapping[str, JsonValue]) -> str:
    """A permission row with no server list that carries ``scopes``, as a writer that leaves the NULL stores it."""
    row: Final = str(uuid.uuid4())
    tools: Final = scopes.get("mcp_tool_permissions")
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        connection.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" '
            "(object_permission_id, mcp_servers, mcp_access_groups, mcp_toolsets, mcp_tool_permissions) "
            "VALUES (%s, NULL, %s, %s, %s)",
            (
                row,
                scopes.get("mcp_access_groups", []),
                scopes.get("mcp_toolsets", []),
                None if tools is None else Jsonb(tools),
            ),
        )
    return row


@pytest.fixture(scope="module", params=("redis", "no-redis"))
def old_writer_cluster(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    uncached: Final = {"litellm_settings": {"enable_redis_auth_cache": False, "cache": False}}
    sections: Final = {
        "general_settings": {"user_url_allowed_hosts": ["127.0.0.1"]},
        **(uncached if request.param == "no-redis" else {}),
    }
    with account_cluster(tmp_path_factory.mktemp("account-reach-old"), sections=sections) as value:
        yield value


@pytest.mark.parametrize("scope", ("access-group", "toolset", "tool-permissions"))
@pytest.mark.parametrize("holder", ("admin-owner", "submitter-in-team"))
def test_a_scope_added_to_a_row_with_no_server_list_narrows_as_an_empty_list_does(
    old_writer_cluster: Cluster, monkeypatch: pytest.MonkeyPatch, holder: str, scope: str
) -> None:
    use_cluster_database(old_writer_cluster, monkeypatch)
    pod: Final = old_writer_cluster.pod
    with pod.scenario() as scenario, _fleet(scenario) as fleet:
        fields, named = _scoped_holder(pod, scenario, fleet, holder, scope)
        twin: Final = _retirable(pod, scenario, **fields, object_permission=dict(named))
        key: Final = _retirable(pod, scenario, **fields)
        write_rows(
            'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = %s WHERE token = %s',
            (_unlisted_row(named), key_holder(key).id),
        )

        eventually(lambda: _listed(pod, key), lambda found: found == _listed(pod, twin), seconds=90)
        reach: Final = fleet.reach(pod, key)
        assert reach == fleet.reach(pod, twin)

        _ok(pod, "/key/update", {"key": key, "object_permission": _shown(pod, key)})

        assert (fleet.reach(pod, key), _stored_list(key)) == (reach, [])


@pytest.mark.parametrize(
    "scopes",
    (
        {},
        {"mcp_access_groups": []},
        {"mcp_access_groups": ["group"]},
        {"mcp_toolsets": ["toolset"]},
        {"mcp_tool_permissions": {}},
        {"mcp_tool_permissions": {"server": ["tool"]}},
    ),
    ids=json.dumps,
)
@pytest.mark.asyncio
async def test_a_new_row_is_checked_with_the_server_list_a_stored_one_reads_with(
    pod: Gateway, monkeypatch: pytest.MonkeyPatch, scopes: Mapping[str, JsonValue]
) -> None:
    """The create check builds its row in Python; a stored row is read in Rust."""
    row: Final = _unlisted_row(scopes)
    async with local_pod(monkeypatch) as worker:
        read: Final = await ObjectPermissionRepository(worker.client).find_by_object_permission_id(row)
    write_rows('DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s', (row,))

    assert read is not None
    assert read.mcp_servers == ([] if has_own_mcp_scope(scopes) else None)


_CLEARED: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"mcp_access_groups": [], "mcp_toolsets": [], "mcp_tool_permissions": {}}
)


def _without(named: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """The edit that removes what ``named`` added."""
    return {name: _CLEARED[name] for name in named}


@pytest.mark.parametrize("path", ("update", "bulk", pytest.param("regenerate", marks=LICENSED)))
@pytest.mark.parametrize("added_by", ("edit", "database"))
@pytest.mark.parametrize("scope", ("access-group", "toolset", "tool-permissions"))
@pytest.mark.parametrize("holder", ("admin-owner", "submitter-in-team"))
def test_removing_the_last_scope_reaches_what_it_does_without_an_account(
    pod: Gateway, scenario: Scenario, fleet: Fleet, holder: str, scope: str, added_by: str, path: str
) -> None:
    fields, named = _scoped_holder(pod, scenario, fleet, holder, scope)

    def edited(key: str, permission: Mapping[str, JsonValue]) -> str:
        now: Final = _send(pod, path, key, fields, permission)
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [now]})
        return now

    twin: Final = edited(edited(_retirable(pod, scenario, **fields), named), _without(named))
    key: str = _retirable(pod, scenario, **fields)  # rebind-ok: regenerate replaces it
    if added_by == "edit":
        key = edited(edited(key, {"mcp_auth_profiles": {fleet.github.server: "read-only"}}), named)
    else:
        write_rows(
            'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = %s WHERE token = %s',
            (_unlisted_row(named), key_holder(key).id),
        )

    key = edited(key, _without(named))

    assert _listed(pod, key) == _listed(pod, twin)
    assert _stored_list(key) == []
