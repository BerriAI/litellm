"""``object_permission.mcp_auth_profiles`` on the team endpoints and team reads."""

import asyncio
import json
import os
import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from types import MappingProxyType
from typing import Final

import psycopg
import pytest
from integration._support.auth_accounts import (
    Cluster,
    Holder,
    Tickets,
    account_cluster,
    delete_row,
    grants_of,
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
from integration._support.client import Gateway, Scenario, eventually, list_value, object_value, string_value
from integration._support.database import read_rows, write_rows
from integration._support.prisma_clients import connected_proxy_prisma
from psycopg import sql
from pydantic import JsonValue

from litellm.proxy import proxy_server
from litellm.proxy._types import ProxyException
from litellm.proxy.auth.auth_checks import _get_team_db_check  # pyright: ignore[reportPrivateUsage]  # JWT sign-in
from litellm.proxy.common_utils.ldap_directory import DirectoryGroup
from litellm.proxy.common_utils.ldap_sync import LDAPSync
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
from litellm.proxy.management_endpoints.scim.scim_v2 import create_group
from litellm.proxy.management_endpoints.ui_sso import SSOAuthenticationHandler
from litellm.proxy.utils import PrismaClient
from litellm.repositories.database import Database
from litellm.types.proxy.ldap_sync import LDAPSyncSettings
from litellm.types.proxy.management_endpoints.scim_v2 import SCIMGroup

_TEAMS: Final = "LiteLLM_TeamTable"
_SCIM_SCHEMA: Final = "urn:ietf:params:scim:schemas:core:2.0:Group"
_PERMISSIONS: Final = "LiteLLM_ObjectPermissionTable"
_ORGANIZATION: Final = """WITH budget AS (
    INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES (%s, 'test', 'test')
    RETURNING budget_id
), permission AS (
    INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES (%s, %s)
    RETURNING object_permission_id
)
INSERT INTO "LiteLLM_OrganizationTable"
    (organization_id, organization_alias, budget_id, object_permission_id, created_by, updated_by)
SELECT %s, %s, budget_id, object_permission_id, 'test', 'test' FROM budget, permission"""
_MEMBERSHIPS: Final = (
    'INSERT INTO "LiteLLM_OrganizationMembership" (user_id, organization_id, user_role) '
    "VALUES (%s, %s, %s), (%s, %s, %s)"
)
_ALIASES: Final = 'SELECT m.aliases FROM "LiteLLM_ModelTable" m JOIN "LiteLLM_TeamTable" t ON t.model_id = m.id '


@pytest.fixture(scope="module")
def cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    with account_cluster(tmp_path_factory.mktemp("team-assignments")) as value:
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


def _ok(pod: Gateway, method: str, path: str, body: Mapping[str, JsonValue] | None = None) -> dict[str, JsonValue]:
    response: Final = pod.request(method, path, body)
    assert response.status_code == 200, f"{method} {path}: {response.text}"
    return object_value(response.json())


def _assigned_team(scenario: Scenario, server: str, **fields: JsonValue) -> str:
    team: Final = scenario.team(object_permission={"mcp_servers": [server]}, **fields)
    write_grants(Holder("team", team), {server: "build"})
    return team


def _aliases(team: str) -> JsonValue:
    found: Final = read_rows(_ALIASES + "WHERE t.team_id = %s", (team,))
    return found[0]["aliases"] if found else None


def _state(team: str) -> tuple[object, object, object]:
    holder: Final = Holder("team", team)
    return row_of(holder), permission_of(holder), _aliases(team)


def _update(pod: Gateway, method: str, team: str, fields: Mapping[str, JsonValue]) -> tuple[int, str]:
    if method == "PATCH":
        response = pod.request("PATCH", f"/team/{team}", dict(fields))
    else:
        response = pod.request("POST", "/team/update", {"team_id": team, **fields})
    return response.status_code, response.text


@pytest.mark.parametrize("method", ("POST", "PATCH"))
def test_meanings(pod: Gateway, scenario: Scenario, tickets: Tickets, method: str) -> None:
    with tickets_server(scenario, "build") as second:
        first, other = tickets.server, second.server
        both: Final[list[JsonValue]] = [first, other]
        whole: Final[dict[str, JsonValue]] = {first: "build", other: "build"}
        for sent, expected in ((whole, whole), (None, None), ({}, None)):
            created = scenario.team(object_permission={"mcp_servers": both, "mcp_auth_profiles": sent})
            assert (grants_of(Holder("team", created)) or None) == expected
        team: Final = scenario.team(object_permission={"mcp_servers": both})
        holder: Final = Holder("team", team)

        def send(permission: JsonValue, **fields: JsonValue) -> None:
            status, text = _update(pod, method, team, {"object_permission": permission, **fields})
            assert status == 200, text

        send({"mcp_auth_profiles": whole}, max_budget=5.0, model_aliases={"short": "fake-model"})
        assert grants_of(holder) == whole
        assert row_of(holder)["max_budget"] == 5.0
        assert "short" in json.dumps(_aliases(team))
        status, text = _update(pod, method, team, {"team_alias": f"renamed-{uuid.uuid4().hex}"})
        assert status == 200, text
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
        send(None)
        assert grants_of(holder) in ({first: "default"}, None)


@pytest.mark.parametrize("failing", ("map-write", "team-row", "aliases", "commit", "deleted"))
@pytest.mark.parametrize("method", ("POST", "PATCH"))
def test_all_or_nothing(pod: Gateway, scenario: Scenario, tickets: Tickets, method: str, failing: str) -> None:
    server: Final = tickets.server
    # The deleted case leaves nothing to delete, so this cleanup accepts a 404.
    created: Final = _ok(
        pod,
        "POST",
        "/team/new",
        {"object_permission": {"mcp_servers": [server]}, "model_aliases": {"old": "fake-model"}},
    )
    team: Final = string_value(created["team_id"])
    scenario.cleanups.callback(pod.request, "POST", "/team/delete", {"team_ids": [team]})
    write_grants(Holder("team", team), {server: "build"})
    permission: Final = permission_id(Holder("team", team))
    before: Final = _state(team)
    change: Final[dict[str, JsonValue]] = {
        "max_budget": 7.25,
        "model_aliases": {"new-alias": "fake-model"},
        "object_permission": {"mcp_auth_profiles": {server: "other"}},
    }

    def send() -> tuple[int, str]:
        return _update(pod, method, team, change)

    if failing == "deleted":
        status, text = while_row_is_locked(_TEAMS, "team_id", team, send, delete_row(_TEAMS, "team_id", team))
        assert status == 400, text
        (stored,) = read_rows(
            'SELECT mcp_auth_profiles FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
            (permission,),
        )
        assert stored["mcp_auth_profiles"] == {server: "build"}
        survivor: Final = _assigned_team(scenario, server)
        status, text = _update(pod, method, survivor, change)
        assert status == 200, text
        assert grants_of(Holder("team", survivor)) == {server: "other"}
        return

    new_map: Final = sql.SQL("NEW.mcp_auth_profiles ->> {} = 'other'").format(sql.Literal(server))
    table, condition = {
        "map-write": (_PERMISSIONS, new_map),
        "commit": (_PERMISSIONS, new_map),
        "team-row": (_TEAMS, sql.SQL("NEW.max_budget = 7.25")),
        "aliases": ("LiteLLM_ModelTable", sql.SQL("NEW.aliases::text LIKE '%%new-alias%%'")),
    }[failing]
    with refused_writes(table, condition, at_commit=failing == "commit"):
        status, text = send()
    assert status >= 400, text
    assert _state(team) == before

    status, text = send()
    assert status == 200, text
    assert grants_of(Holder("team", team)) == {server: "other"}
    assert row_of(Holder("team", team))["max_budget"] == 7.25


def test_new_team_is_all_or_nothing(pod: Gateway, scenario: Scenario, tickets: Tickets) -> None:
    server: Final = tickets.server
    team: Final = f"team-{uuid.uuid4().hex}"
    scenario.cleanups.callback(pod.request, "POST", "/team/delete", {"team_ids": [team]})
    body: Final[dict[str, JsonValue]] = {
        "team_id": team,
        "object_permission": {"mcp_servers": [server], "mcp_auth_profiles": {server: "build"}},
    }
    condition: Final = sql.SQL("jsonb_exists(NEW.mcp_auth_profiles, {})").format(sql.Literal(server))
    with refused_writes(_PERMISSIONS, condition):
        refused: Final = pod.request("POST", "/team/new", body)
    assert refused.status_code >= 400, refused.text
    assert not read_rows('SELECT team_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team,))
    _ok(pod, "POST", "/team/new", body)
    assert grants_of(Holder("team", team)) == {server: "build"}


async def _by_sso(client: PrismaClient, team: str) -> None:
    await SSOAuthenticationHandler.create_litellm_team_from_sso_group(team, f"sso-{team}")


async def _by_scim(client: PrismaClient, team: str) -> None:
    group: Final = SCIMGroup(schemas=[_SCIM_SCHEMA], id=team, displayName=f"scim-{team}")
    if read_rows('SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team,)):
        with pytest.raises(ProxyException, match="already exists"):
            await create_group(group)
    else:
        await create_group(group)


async def _by_ldap(client: PrismaClient, team: str) -> None:
    sync: Final = LDAPSync(LDAPSyncSettings(), client, PodLockManager(), UserApiKeyCache(), None)
    await sync.sync_group(DirectoryGroup(team, f"ldap-{team}", ()), asyncio.get_running_loop().time() + 60)


async def _by_jwt(client: PrismaClient, team: str) -> None:
    assert await _get_team_db_check(team, client, team_id_upsert=True) is not None


_SIGN_INS: Final[Mapping[str, Callable[[PrismaClient, str], Awaitable[None]]]] = MappingProxyType(
    {"sso": _by_sso, "scim": _by_scim, "ldap": _by_ldap, "jwt": _by_jwt}
)


async def _sign_in(cluster: Cluster, maker: str, teams: tuple[str, ...]) -> None:
    """Run the sign-in's team function in this process, which needs no license or directory server."""
    url: Final = cluster.database_url
    async with connected_proxy_prisma(url) as client:
        database: Final = await Database.open(client, url, None, writer_connections=2, reader_connections=0)
        try:
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(proxy_server, "prisma_client", client)
                for team in teams:
                    await _SIGN_INS[maker](client, team)
        finally:
            await database.aclose()


def _through_sign_in(cluster: Cluster, scenario: Scenario, maker: str, assigned: str) -> None:
    made: Final = f"{maker}-{uuid.uuid4().hex}"
    scenario.cleanups.callback(scenario.gateway.request, "POST", "/team/delete", {"team_ids": [made]})
    asyncio.run(_sign_in(cluster, maker, (made, assigned)))
    assert permission_of(Holder("team", made)) is None
    assert row_of(Holder("team", made))["team_id"] == made


def _through_customer_teams(pod: Gateway, scenario: Scenario) -> None:
    organization, team = f"org-{uuid.uuid4().hex}", f"customer-{uuid.uuid4().hex}"
    for collection, identity, body in (
        ("customer_organizations", organization, {"customer_org_id": organization}),
        ("customer_teams", team, {"customer_team_id": team, "parent_org_id": organization}),
    ):
        created = pod.request("POST", f"/management/v1/{collection}", body)
        scenario.cleanups.callback(pod.request, "DELETE", f"/management/v1/{collection}/{identity}")
        assert created.status_code == 201, created.text
    renamed: Final = pod.request("PATCH", f"/management/v1/customer_teams/{team}", {"alias": "renamed"})
    assert renamed.status_code == 200, renamed.text


def _through_default_budget(pod: Gateway, scenario: Scenario, team: str) -> None:
    scenario.cleanups.callback(pod.request, "PATCH", "/update/internal_user_settings", {"teams": []})
    saved: Final = pod.request(
        "PATCH", "/update/internal_user_settings", {"teams": [{"team_id": team, "max_budget_in_team": 3.0}]}
    )
    assert saved.status_code == 200, saved.text
    assert "team_member_budget_id" in object_value(row_of(Holder("team", team))["metadata"])


@pytest.mark.parametrize("through", ("team-endpoints", *_SIGN_INS, "customer-teams", "default-member-budget"))
def test_requests_without_the_field(
    cluster: Cluster, pod: Gateway, scenario: Scenario, tickets: Tickets, through: str
) -> None:
    server: Final = tickets.server
    team: Final = _assigned_team(scenario, server)
    if through in _SIGN_INS:
        _through_sign_in(cluster, scenario, through, team)
    elif through == "customer-teams":
        _through_customer_teams(pod, scenario)
    elif through == "default-member-budget":
        _through_default_budget(pod, scenario, team)
    else:
        for method, fields in (
            ("POST", {"team_alias": f"renamed-{uuid.uuid4().hex}"}),
            ("POST", {"max_budget": 4.0}),
            ("PATCH", {"max_budget": 6.0}),
            ("POST", {"object_permission": {"mcp_servers": [server]}}),
            ("POST", {"team_member_budget": 2.0}),
        ):
            status, text = _update(pod, method, team, fields)
            assert status == 200, text
            assert grants_of(Holder("team", team)) == {server: "build"}, (method, fields)
    assert grants_of(Holder("team", team)) == {server: "build"}


def _listed(pod: Gateway, team: str, caller: str) -> tuple[object, ...]:
    """The team's permission as /team/info, /team/list and /v2/team/list show it to ``caller``."""
    info: Final = pod.request("GET", "/team/info", key=caller, params={"team_id": team})
    every: Final = pod.request("GET", "/team/list", key=caller)
    paged: Final = pod.request("GET", "/v2/team/list", key=caller)
    assert info.status_code == 200, info.text
    entries: Final = (
        object_value(info.json()["team_info"]),
        *(
            object_value(item)
            for response, field in ((every, None), (paged, "teams"))
            if response.status_code == 200
            for item in list_value(response.json() if field is None else response.json()[field])
            if object_value(item)["team_id"] == team
        ),
    )
    return tuple(entry.get("object_permission") for entry in entries)


def test_who(pod: Gateway, scenario: Scenario, tickets: Tickets) -> None:
    server: Final = tickets.server
    organization: Final = f"org-{uuid.uuid4().hex}"
    org_admin: Final = scenario.user(user_role="internal_user")
    team_admin: Final = scenario.user(user_role="internal_user")
    write_rows(_ORGANIZATION, (f"budget-{organization}", f"scope-{organization}", [server], organization, organization))
    write_rows(_MEMBERSHIPS, (org_admin, organization, "org_admin", team_admin, organization, "internal_user"))
    team: Final = _assigned_team(scenario, server, organization_id=organization)
    write_rows(
        'UPDATE "LiteLLM_TeamTable" SET members_with_roles = %s::jsonb WHERE team_id = %s',
        (json.dumps([{"user_id": team_admin, "role": "admin"}]), team),
    )
    write_rows('UPDATE "LiteLLM_UserTable" SET teams = %s WHERE user_id = %s', ([team], team_admin))
    admins: Final = string_value(pod.post("/key/generate", {"user_id": team_admin})["key"])
    orgs: Final = string_value(pod.post("/key/generate", {"user_id": org_admin})["key"])
    scenario.cleanups.callback(scenario.delete_key, admins)
    scenario.cleanups.callback(scenario.delete_key, orgs)

    for caller, account, status in ((admins, "other", 403), (admins, "build", 403), (orgs, "other", 403)):
        response = pod.request(
            "POST",
            "/team/update",
            {"team_id": team, "object_permission": {"mcp_auth_profiles": {server: account}}},
            key=caller,
        )
        assert response.status_code == status, response.text
    unchanged: Final = pod.request(
        "POST",
        "/team/update",
        {"team_id": team, "object_permission": {"mcp_auth_profiles": {server: "build"}}},
        key=orgs,
    )
    assert unchanged.status_code == 200, unchanged.text
    assert grants_of(Holder("team", team)) == {server: "build"}

    for hidden in (admins, orgs):
        assert "mcp_auth_profiles" not in json.dumps(_listed(pod, team, hidden))
    for admin in (pod.key, user_key(scenario, "proxy_admin_viewer")):
        shown = _listed(pod, team, admin)
        assert len(shown) == 3
        assert [shown_grants(permission) for permission in shown] == [{server: "build"}] * 3


@pytest.mark.parametrize("method", ("POST", "PATCH"))
def test_a_refused_permission_leaves_nothing_behind(
    pod: Gateway, scenario: Scenario, tickets: Tickets, method: str
) -> None:
    server: Final = tickets.server
    team: Final = _assigned_team(scenario, server)
    before: Final = _state(team)
    status, text = _update(
        pod,
        method,
        team,
        {"team_member_budget": 2.0, "object_permission": {"mcp_auth_profiles": {server: "nobody"}}},
    )
    assert status == 400, text
    assert _state(team) == before
    assert "team_member_budget_id" not in json.dumps(row_of(Holder("team", team))["metadata"])


def test_a_null_permission_keeps_the_team_one(pod: Gateway, scenario: Scenario, tickets: Tickets) -> None:
    team: Final = _assigned_team(scenario, tickets.server)
    response: Final = pod.request("POST", "/team/update", {"team_id": team, "object_permission": None})
    assert response.status_code == 200, response.text
    assert grants_of(Holder("team", team)) == {tickets.server: "build"}


_QUEUED: Final = (
    "SELECT count(*) FROM pg_stat_activity "
    "WHERE datname = current_database() AND cardinality(pg_blocking_pids(pid)) > 0"
)


def _queued() -> int:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as observer:
        found: Final = observer.execute(_QUEUED).fetchone()
    return 0 if found is None else found[0]


def _overlapping(
    held: str, first: Callable[[], tuple[int, str]], second: Callable[[], tuple[int, str]]
) -> tuple[tuple[int, str], tuple[int, str]]:
    """Both updates read before either stores: the first waits at its write on ``held``'s row, then the second."""
    locked: Final = 'SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = %s FOR UPDATE'
    with ThreadPoolExecutor(max_workers=2) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as holder:
        assert holder.execute(locked, (held,)).fetchone() is not None
        one: Final[Future[tuple[int, str]]] = pool.submit(first)
        eventually(_queued, lambda waiting: waiting >= 1, seconds=10)
        two: Final[Future[tuple[int, str]]] = pool.submit(second)
        eventually(lambda: (_queued(), two.done()), lambda state: state[0] >= 2 or state[1], seconds=10)
        holder.commit()
        return one.result(timeout=30), two.result(timeout=30)


@pytest.mark.parametrize("other_field", ("permission", "team-column"))
def test_overlapping_updates_keep_both_changes(
    pod: Gateway, scenario: Scenario, tickets: Tickets, other_field: str
) -> None:
    server: Final = tickets.server
    team: Final = _assigned_team(scenario, server)
    unmapped: Final[dict[str, JsonValue]] = (
        {"object_permission": {"vector_stores": ["kept-store"]}} if other_field == "permission" else {"max_budget": 9.0}
    )
    first, second = _overlapping(
        team,
        lambda: _update(pod, "POST", team, {"object_permission": {"mcp_auth_profiles": {server: "other"}}}),
        lambda: _update(pod, "POST", team, unmapped),
    )

    assert (first[0], second[0]) == (200, 200), (first[1], second[1])
    assert grants_of(Holder("team", team)) == {server: "other"}
    if other_field == "permission":
        (stored,) = read_rows(
            'SELECT vector_stores FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
            (permission_id(Holder("team", team)),),
        )
        assert stored["vector_stores"] == ["kept-store"]
    else:
        assert row_of(Holder("team", team))["max_budget"] == 9.0


def test_an_edit_waits_for_a_team_held_longer_than_a_default_transaction(
    pod: Gateway, scenario: Scenario, tickets: Tickets
) -> None:
    team: Final = _assigned_team(scenario, tickets.server)

    status, text = while_row_is_locked(
        "LiteLLM_TeamTable",
        "team_id",
        team,
        lambda: _update(pod, "POST", team, {"object_permission": {"vector_stores": ["new"]}}),
        sql.SQL("SELECT pg_sleep(7)"),  # past the 5 s a transaction gets by default
    )

    assert status == 200, text


def test_an_update_with_accounts_holds_the_organization_allocation(
    pod: Gateway, scenario: Scenario, tickets: Tickets
) -> None:
    """The org guarantees 1000 TPM and its teams hold 600 and 300: raising both to 690 and 400 must refuse one."""
    organization: Final = f"org-{uuid.uuid4().hex}"
    server: Final = tickets.server
    write_rows(_ORGANIZATION, (f"budget-{organization}", f"scope-{organization}", [server], organization, organization))
    write_rows('UPDATE "LiteLLM_BudgetTable" SET tpm_limit = 1000 WHERE budget_id = %s', (f"budget-{organization}",))
    guaranteed: Final[dict[str, JsonValue]] = {"metadata": {"tpm_limit_type": "guaranteed_throughput"}}
    first_team: Final = _assigned_team(scenario, server, organization_id=organization, tpm_limit=600, **guaranteed)
    second_team: Final = _assigned_team(scenario, server, organization_id=organization, tpm_limit=300, **guaranteed)

    first, second = _overlapping(
        first_team,
        lambda: _update(
            pod,
            "POST",
            first_team,
            {"tpm_limit": 690, "object_permission": {"mcp_auth_profiles": {server: "other"}}, **guaranteed},
        ),
        lambda: _update(pod, "POST", second_team, {"tpm_limit": 400, **guaranteed}),
    )

    assert (first[0], second[0]) == (200, 400), (first[1], second[1])
    assert "greater than organization TPM limit=1000" in second[1]
    assert [row_of(Holder("team", team))["tpm_limit"] for team in (first_team, second_team)] == [690, 300]
    assert grants_of(Holder("team", first_team)) == {server: "other"}


def _create_ten_mapped_teams_while_the_admin_user_is_missing(pod: Gateway, server: str) -> None:
    with pod.scenario() as scenario:
        user: Final = scenario.user()
        pod.request("POST", "/user/delete", {"user_ids": ["default_user_id"]})
        body: Final[dict[str, JsonValue]] = {
            "members_with_roles": [{"role": "user", "user_id": user}],
            "object_permission": {"mcp_servers": [server], "mcp_auth_profiles": {server: "build"}},
        }
        with ThreadPoolExecutor(max_workers=10) as pool:
            created: Final = tuple(pool.map(lambda _: pod.request("POST", "/team/new", body), range(10)))
        teams: Final = tuple(
            string_value(object_value(response.json())["team_id"])
            for response in created
            if response.status_code == 200
        )
        for team in teams:
            scenario.cleanups.callback(scenario.delete_team, team)
        assert [response.text for response in created if response.status_code != 200] == []
        assert [grants_of(Holder("team", team)) for team in teams] == [{server: "build"}] * 10


def test_concurrent_team_creation_with_accounts_does_not_deadlock(pod: Gateway, tickets: Tickets) -> None:
    for _ in range(20):
        _create_ten_mapped_teams_while_the_admin_user_is_missing(pod, tickets.server)
