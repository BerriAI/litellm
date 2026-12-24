"""``object_permission.mcp_auth_profiles`` on the agent endpoints and agent reads."""

import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

import pytest
from integration._support.auth_accounts import (
    Cluster,
    Holder,
    Tickets,
    account_cluster,
    delete_row,
    grants_of,
    joined_pod,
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
from integration._support.auth_profiles import local_pod
from integration._support.client import Gateway, Scenario, list_value, object_value, string_value
from integration._support.database import read_rows, write_rows
from integration._support.database_relay import database_relay, held_statement_relay, plaintext_database_url
from psycopg import sql
from pydantic import JsonValue

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, ProxyException, RegenerateKeyRequest, UserAPIKeyAuth
from litellm.proxy.auth.litellm_license import LicenseCheck
from litellm.proxy.management_endpoints.key_management_endpoints import regenerate_key_fn
from litellm.proxy.management_helpers.bulk_user_creation import bulk_create_users
from litellm.types.proxy.management_endpoints.internal_user_endpoints import BulkNewUserItem

_AGENTS: Final = "LiteLLM_AgentsTable"
_PERMISSIONS: Final = "LiteLLM_ObjectPermissionTable"
_YAML_AGENT: Final = "configured-agent"


def _card(name: str, description: str = "integration") -> dict[str, JsonValue]:
    return {
        "protocolVersion": "0.3.0",
        "name": name,
        "description": description,
        "url": "https://agent.invalid",
        "version": "1",
        "capabilities": {},
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "skills": [],
    }


@pytest.fixture(scope="module")
def cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    agents: Final = [{"agent_name": _YAML_AGENT, "agent_card_params": _card(_YAML_AGENT)}]
    with account_cluster(tmp_path_factory.mktemp("agent-assignments"), sections={"agent_list": agents}) as value:
        yield value


@pytest.fixture(scope="module")
def reviewed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    """A cluster with agent change requests on."""
    with account_cluster(
        tmp_path_factory.mktemp("reviewed-agents"), sections={"general_settings": {"enable_change_requests": True}}
    ) as value:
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


def _agent(scenario: Scenario, permission: JsonValue) -> str:
    name: Final = f"agent-{uuid.uuid4().hex[:10]}"
    granted: Final[dict[str, JsonValue]] = {} if permission is None else {"object_permission": permission}
    created: Final = scenario.gateway.post(
        "/v1/agents", {"agent_name": name, "agent_card_params": _card(name), **granted}
    )
    agent: Final = string_value(created["agent_id"])
    scenario.cleanups.callback(scenario.gateway.request, "DELETE", f"/v1/agents/{agent}")
    return agent


def _edit(pod: Gateway, shape: str, agent: str, fields: Mapping[str, JsonValue]) -> tuple[int, str]:
    name: Final = f"agent-{uuid.uuid4().hex[:10]}"
    replaced: Final[Mapping[str, dict[str, JsonValue]]] = {
        "PUT-card": {"agent_name": name, "agent_card_params": _card(name)},
        "PUT": {"agent_name": name},
        "PATCH": {},
    }
    method: Final = "PATCH" if shape == "PATCH" else "PUT"
    response: Final = pod.request(method, f"/v1/agents/{agent}", {**replaced[shape], **fields})
    return response.status_code, response.text


@pytest.mark.parametrize("shape", ("PUT-card", "PUT", "PATCH"))
def test_meanings(pod: Gateway, scenario: Scenario, tickets: Tickets, shape: str) -> None:
    with tickets_server(scenario, "build") as second:
        first, other = tickets.server, second.server
        both: Final[list[JsonValue]] = [first, other]
        whole: Final[dict[str, JsonValue]] = {first: "build", other: "build"}
        for sent, expected in ((whole, whole), (None, None), ({}, None)):
            created = _agent(scenario, {"mcp_servers": both, "mcp_auth_profiles": sent})
            assert (grants_of(Holder("agent", created)) or None) == expected
        agent: Final = _agent(scenario, {"mcp_servers": both})
        holder: Final = Holder("agent", agent)

        def send(permission: JsonValue) -> None:
            status, text = _edit(pod, shape, agent, {"object_permission": permission})
            assert status == 200, text

        send({"mcp_auth_profiles": whole})
        assert grants_of(holder) == whole
        send({"mcp_servers": both})
        assert grants_of(holder) == whole
        for emptied in (None, {}):
            send({"mcp_auth_profiles": whole})
            send({"mcp_auth_profiles": emptied})
            assert not grants_of(holder)
        send({"mcp_auth_profiles": whole})
        send({"mcp_auth_profiles": {first: "other"}})
        assert grants_of(holder) == {first: "other"}
        send({"mcp_auth_profiles": {first: "default"}})
        assert grants_of(holder) == {first: "default"}
        status, text = _edit(pod, shape, agent, {"object_permission": {"mcp_auth_profiles": {first: "unknown"}}})
        assert status == 400 and first in text, text
        assert grants_of(holder) == {first: "default"}
        status, text = _edit(pod, shape, agent, {"object_permission": None})
        assert status == 422, text
        assert grants_of(holder) == {first: "default"}
        name: Final = f"agent-{uuid.uuid4().hex[:10]}"
        refused: Final = pod.request(
            "POST", "/v1/agents", {"agent_name": name, "agent_card_params": _card(name), "object_permission": None}
        )
        assert refused.status_code == 422, refused.text


def _deleted_before_write(
    cluster: Cluster, directory: Path, agent: str, fields: Mapping[str, JsonValue]
) -> tuple[int, str]:
    """A PUT on a pod with change requests on, with the agent deleted after the pod found it and before it writes."""
    with (
        held_statement_relay(plaintext_database_url(cluster.database_url), _TAKE_TURN, armed=False) as (relay, url),
        joined_pod(cluster, directory, {"DATABASE_URL": plaintext_database_url(url)}, config=cluster.config) as pod,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        relay.arm()
        sent: Final = pool.submit(_edit, pod, "PUT-card", agent, fields)
        assert relay.held.wait(10), "the save never reached the database"
        write_rows('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent,))
        relay.release()
        return sent.result(timeout=30)


def _stored_map(permission: str) -> JsonValue:
    (stored,) = read_rows(
        'SELECT mcp_auth_profiles FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s', (permission,)
    )
    return stored["mcp_auth_profiles"]


_AGENT_FAILURES: Final = tuple(
    (mode, failing) for mode in ("off", "on") for failing in ("map-write", "agent-row", "commit", "deleted")
)
# The first statement of a save with change requests on, sent before it reads or locks the agent.
_TAKE_TURN: Final = b"'litellm_agent'"


@pytest.mark.parametrize(("change_requests", "failing"), _AGENT_FAILURES)
def test_all_or_nothing(
    cluster: Cluster,
    reviewed: Cluster,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    change_requests: str,
    failing: str,
) -> None:
    chosen: Final = reviewed if change_requests == "on" else cluster
    use_cluster_database(chosen, monkeypatch)
    with chosen.pod.scenario() as scenario, tickets_server(scenario, "build", "other") as tickets:
        server: Final = tickets.server
        agent: Final = _agent(scenario, {"mcp_servers": [server]})
        holder: Final = Holder("agent", agent)
        write_grants(holder, {server: "build"})
        permission: Final = permission_id(holder)
        before: Final = (row_of(holder), permission_of(holder))

        fields: Final[dict[str, JsonValue]] = {"object_permission": {"mcp_auth_profiles": {server: "other"}}}

        def send() -> tuple[int, str]:
            return _edit(chosen.pod, "PUT-card", agent, fields)

        if failing == "deleted":
            status, text = (
                _deleted_before_write(chosen, tmp_path, agent, fields)
                if change_requests == "on"
                else while_row_is_locked(_AGENTS, "agent_id", agent, send, delete_row(_AGENTS, "agent_id", agent))
            )
            assert status == 404, text
            assert read_rows('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent,)) == []
            assert _stored_map(permission) == {server: "build"}
            survivor: Final = _agent(scenario, {"mcp_servers": [server]})
            status, text = _edit(
                chosen.pod, "PATCH", survivor, {"object_permission": {"mcp_auth_profiles": {server: "other"}}}
            )
            assert status == 200, text
            assert grants_of(Holder("agent", survivor)) == {server: "other"}
            return

        new_map: Final = sql.SQL("NEW.mcp_auth_profiles ->> {} = 'other'").format(sql.Literal(server))
        table, condition = (
            (_AGENTS, sql.SQL("NEW.agent_id = {}").format(sql.Literal(agent)))
            if failing == "agent-row"
            else (_PERMISSIONS, new_map)
        )
        with refused_writes(table, condition, at_commit=failing == "commit"):
            status, text = send()
        assert status >= 400, text
        assert (row_of(holder), permission_of(holder)) == before

        status, text = send()
        assert status == 200, text
        assert grants_of(holder) == {server: "other"}


@pytest.mark.parametrize("change_requests", ("off", "on"))
def test_create_is_all_or_nothing(
    cluster: Cluster, reviewed: Cluster, monkeypatch: pytest.MonkeyPatch, change_requests: str
) -> None:
    chosen: Final = reviewed if change_requests == "on" else cluster
    use_cluster_database(chosen, monkeypatch)
    with chosen.pod.scenario() as scenario, tickets_server(scenario, "other") as tickets:
        server: Final = tickets.server
        name: Final = f"agent-{uuid.uuid4().hex[:10]}"
        body: Final[dict[str, JsonValue]] = {
            "agent_name": name,
            "agent_card_params": _card(name),
            "object_permission": {"mcp_servers": [server], "mcp_auth_profiles": {server: "other"}},
        }
        new_map: Final = sql.SQL("NEW.mcp_auth_profiles ->> {} = 'other'").format(sql.Literal(server))

        with refused_writes(_PERMISSIONS, new_map):
            refused: Final = chosen.pod.request("POST", "/v1/agents", body)

        assert refused.status_code >= 400 and refused.status_code != 404, refused.text
        assert read_rows('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', (name,)) == []
        created: Final = scenario.gateway.post("/v1/agents", body)
        agent: Final = string_value(created["agent_id"])
        scenario.cleanups.callback(scenario.gateway.request, "DELETE", f"/v1/agents/{agent}")
        assert shown_grants(created["object_permission"]) == {server: "other"}
        assert grants_of(Holder("agent", agent)) == {server: "other"}


def test_database_cut(cluster: Cluster, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_cluster_database(cluster, monkeypatch)
    with cluster.pod.scenario() as scenario, tickets_server(scenario, "build", "other") as tickets:
        server: Final = tickets.server
        agent: Final = _agent(scenario, {"mcp_servers": [server]})
        write_grants(Holder("agent", agent), {server: "build"})
        relayed: Final = plaintext_database_url(cluster.database_url)
        with (
            database_relay(relayed, b"SET mcp_auth_profiles", outage_seconds=None) as (relay, url),
            joined_pod(cluster, tmp_path, {"DATABASE_URL": plaintext_database_url(url)}) as pod,
        ):
            relay.arm()
            status, text = _edit(pod, "PATCH", agent, {"object_permission": {"mcp_auth_profiles": {server: "other"}}})
            assert relay.tripped.is_set(), "the save never wrote the map"
        assert status == 503, text
        assert grants_of(Holder("agent", agent)) == {server: "build"}


def test_requests_without_the_field(pod: Gateway, scenario: Scenario, tickets: Tickets) -> None:
    server: Final = tickets.server
    agent: Final = _agent(scenario, {"mcp_servers": [server]})
    holder: Final = Holder("agent", agent)
    write_grants(holder, {server: "build"})
    for shape in ("PUT-card", "PATCH"):
        fields: Final[dict[str, JsonValue]] = (
            {} if shape == "PUT-card" else {"agent_name": f"renamed-{uuid.uuid4().hex[:8]}"}
        )
        status, text = _edit(pod, shape, agent, fields)
        assert status == 200, text
    status, text = _edit(pod, "PATCH", agent, {"object_permission": {"mcp_servers": [server]}})
    assert status == 200, text
    assert grants_of(holder) == {server: "build"}

    listed: Final = pod.request("GET", "/v1/agents")
    assert listed.status_code == 200, listed.text
    (configured,) = [
        object_value(item) for item in list_value(listed.json()) if object_value(item)["agent_name"] == _YAML_AGENT
    ]
    rename: Final[dict[str, JsonValue]] = {"agent_name": f"renamed-{uuid.uuid4().hex[:8]}"}
    for missing in (string_value(configured["agent_id"]), str(uuid.uuid4())):
        status, text = _edit(pod, "PATCH", missing, rename)
        assert status == 404, text
    member: Final = user_key(scenario, "internal_user")
    forbidden: Final = pod.request("PATCH", f"/v1/agents/{agent}", rename, key=member)
    assert forbidden.status_code == 403, forbidden.text


_ADMINS_ONLY: Final = "Only proxy admins can put a key on an agent that has an MCP account"


def _keys_on(agent: str) -> int:
    return len(read_rows('SELECT token FROM "LiteLLM_VerificationToken" WHERE agent_id = %s', (agent,)))


def test_only_a_proxy_admin_puts_a_key_on_an_agent_with_an_account(
    pod: Gateway, scenario: Scenario, tickets: Tickets
) -> None:
    server: Final = tickets.server
    agent: Final = _agent(scenario, {"mcp_servers": [server], "mcp_auth_profiles": {server: "build"}})
    plain: Final = _agent(scenario, {"mcp_servers": [server]})
    user: Final = scenario.user(user_role="internal_user")
    team: Final = scenario.team(
        object_permission={"mcp_servers": [server]},
        team_member_permissions=["/key/generate", "/key/update", "/key/service-account/generate"],
        members_with_roles=[{"role": "user", "user_id": user}],
    )
    member: Final = scenario.key(user_id=user, team_id=team)
    own: Final = scenario.key(user_id=user, team_id=team)
    tickets.settles((pod,), own, (200, b"Bearer default-bearer"))

    def refused(path: str, body: Mapping[str, JsonValue], status: int = 403) -> None:
        response: Final = pod.request("POST", path, dict(body), key=member)
        assert response.status_code == status and _ADMINS_ONLY in response.text, (path, response.text)

    refused("/key/generate", {"team_id": team, "agent_id": agent})
    refused("/key/service-account/generate", {"team_id": team, "agent_id": agent, "key_alias": uuid.uuid4().hex})
    before: Final = row_of(key_holder(own))
    refused("/key/update", {"key": own, "agent_id": agent, "key_alias": uuid.uuid4().hex})
    assert row_of(key_holder(own)) == before
    assert _keys_on(agent) == 0
    tickets.settles((pod,), own, (200, b"Bearer default-bearer"))

    for allowed in (plain, "no-such-agent"):
        moved = pod.request("POST", "/key/update", {"key": own, "agent_id": allowed}, key=member)
        assert moved.status_code == 200, moved.text

    scenario.gateway.post("/key/update", {"key": own, "agent_id": agent})
    assert row_of(key_holder(own))["agent_id"] == agent
    resent: Final = pod.request(
        "POST", "/key/update", {"key": own, "agent_id": agent, "key_alias": uuid.uuid4().hex}, key=member
    )
    assert resent.status_code == 200, resent.text


def _org_admin(scenario: Scenario) -> tuple[str, str]:
    """An organization and its admin's key, written as rows: the organization endpoints need a license."""
    organization: Final = f"organization-{uuid.uuid4().hex}"
    budget: Final = f"budget-{uuid.uuid4().hex}"
    user: Final = scenario.user(user_role="internal_user")
    cleanup: Final = scenario.cleanups.callback
    write_rows(
        'INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES (%s, %s, %s)',
        (budget, user, user),
    )
    cleanup(write_rows, 'DELETE FROM "LiteLLM_BudgetTable" WHERE budget_id = %s', (budget,))
    write_rows(
        'INSERT INTO "LiteLLM_OrganizationTable" (organization_id, organization_alias, budget_id, models, '
        "created_by, updated_by) VALUES (%s, %s, %s, '{}', %s, %s)",
        (organization, organization, budget, user, user),
    )
    cleanup(write_rows, 'DELETE FROM "LiteLLM_OrganizationTable" WHERE organization_id = %s', (organization,))
    write_rows(
        'INSERT INTO "LiteLLM_OrganizationMembership" (user_id, organization_id, user_role) '
        "VALUES (%s, %s, 'org_admin')",
        (user, organization),
    )
    cleanup(write_rows, 'DELETE FROM "LiteLLM_OrganizationMembership" WHERE organization_id = %s', (organization,))
    return organization, scenario.key(user_id=user)


def test_an_org_admin_cannot_put_a_new_users_key_on_an_agent_with_an_account(
    pod: Gateway, scenario: Scenario, tickets: Tickets
) -> None:
    server: Final = tickets.server
    agent: Final = _agent(scenario, {"mcp_servers": [server], "mcp_auth_profiles": {server: "build"}})
    organization, admin = _org_admin(scenario)
    user: Final[dict[str, JsonValue]] = {
        "organizations": [organization],
        "agent_id": agent,
        "user_role": "internal_user",
    }

    one: Final = pod.request("POST", "/user/new", {**user, "user_email": f"{uuid.uuid4().hex}@berri.ai"}, key=admin)
    assert one.status_code == 403 and _ADMINS_ONLY in one.text, one.text
    bulk: Final = pod.request(
        "POST", "/management/v1/users/bulk", {"users": [{**user, "auto_create_key": True}]}, key=admin
    )
    assert bulk.status_code in (401, 403), bulk.text
    edit: Final = pod.request("POST", "/key/bulk_update", {"keys": [{"key": admin, "agent_id": agent}]}, key=admin)
    assert edit.status_code in (401, 403), edit.text
    assert _keys_on(agent) == 0


@pytest.mark.asyncio
async def test_a_non_admin_bulk_row_and_regenerate_refuse_the_agent_account(
    pod: Gateway, scenario: Scenario, tickets: Tickets, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No non-admin request reaches the bulk route, and regenerate needs a license, so both are called directly."""
    server: Final = tickets.server
    agent: Final = _agent(scenario, {"mcp_servers": [server], "mcp_auth_profiles": {server: "build"}})
    plain: Final = _agent(scenario, {"mcp_servers": [server]})
    user: Final = scenario.user(user_role="internal_user")
    own: Final = scenario.key(user_id=user)
    caller: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id=user, api_key=key_hash(own))
    refused_user: Final = f"integration-{uuid.uuid4().hex}"
    created_user: Final = f"integration-{uuid.uuid4().hex}"
    before: Final = row_of(key_holder(own))

    async with local_pod(monkeypatch) as worker:
        monkeypatch.setattr(proxy_server, "premium_user", True)
        answer: Final = await bulk_create_users(
            users=[
                BulkNewUserItem(user_id=refused_user, agent_id=agent, auto_create_key=True),
                BulkNewUserItem(user_id=created_user, agent_id=plain, auto_create_key=True),
            ],
            user_api_key_dict=caller,
            prisma_client=worker.client,
            license_check=LicenseCheck(),
            litellm_proxy_admin_name="default_user_id",
            user_api_key_cache=worker.cache,
        )
        scenario.cleanups.callback(scenario.delete_user, created_user)
        with pytest.raises(ProxyException) as refused:
            await regenerate_key_fn(
                key=None,
                data=RegenerateKeyRequest(key=own, agent_id=agent),
                user_api_key_dict=caller,
                litellm_changed_by=None,
            )

    (first, second) = answer.data
    assert not first.success and _ADMINS_ONLY in str(first.error), first
    assert second.success and second.key is not None, second
    assert read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = %s', (refused_user,)) == []
    assert refused.value.code == "403" and _ADMINS_ONLY in refused.value.message
    assert row_of(key_holder(own)) == before
    assert _keys_on(agent) == 0
    assert _keys_on(plain) == 1


def test_an_unreadable_agent_permission_refuses_the_key(pod: Gateway, scenario: Scenario, tickets: Tickets) -> None:
    server: Final = tickets.server
    agent: Final = _agent(scenario, {"mcp_servers": [server]})
    member: Final = user_key(scenario, "internal_user")
    write_rows(
        'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles = \'"not a map"\'::jsonb '
        "WHERE object_permission_id = %s",
        (permission_id(Holder("agent", agent)),),
    )

    response: Final = pod.request("POST", "/key/generate", {"agent_id": agent}, key=member)

    assert response.status_code == 503, response.text
    assert _keys_on(agent) == 0
