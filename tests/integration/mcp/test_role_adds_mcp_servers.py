"""What `mcp.server.create` may add, import and test, on real Postgres and against a real upstream."""

import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, Scenario
from integration._support.database import read_rows, write_rows
from integration._support.mcp import mcp_peer
from integration._support.process import OwnedState, owned_proxy
from integration._support.sign_in import signed_in
from integration._support.wire import Reply, Request, wire_server
from integration._support.roles import roles_on

CREATE: Final = "mcp.server.create"
CONNECTION: Final = "mcp.server.connection.update"
ADMIN_ONLY: Final = {"detail": {"error": "Only a proxy admin can do this. No role includes it."}}
NAMED: Final = 'SELECT server_id FROM "LiteLLM_MCPServerTable" WHERE server_name = %s'
_STATIC_AUTH_TYPES: Final = ("api_key", "bearer_token", "token", "basic", "authorization")


@pytest.fixture(scope="module")
def proxy(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("adds")
    shipped: Final = yaml.safe_load((Path(__file__).parents[1] / "proxy_config.yaml").read_text())
    # So that a sign-in server on this machine can be called.
    settings: Final = {**shipped.get("litellm_settings", {}), "user_url_allowed_hosts": ["127.0.0.1"]}
    config: Final = directory / "config.yaml"
    config.write_text(yaml.safe_dump({**shipped, "litellm_settings": settings}))
    with owned_proxy(
        session_gateway,
        directory,
        {},
        config=roles_on(directory, config),
        state=OwnedState.SHARED_WITH_WORKER,
    ) as owned:
        yield owned


def _person(scenario: Scenario, *permissions: str) -> str:
    role_id: Final = f"custom-{uuid.uuid4().hex}"
    user_id: Final = scenario.user(user_role="internal_user")
    write_rows(
        'INSERT INTO "LiteLLM_Role" (role_id, name, permissions, created_by, updated_by) VALUES (%s, %s, %s, %s, %s)',
        (role_id, role_id, list(permissions), "admin", "admin"),
    )
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_Role" WHERE role_id = %s', (role_id,))
    write_rows(
        'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)',
        (user_id, role_id, "admin"),
    )
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s', (user_id,))
    return user_id


def _holder(scenario: Scenario, *permissions: str) -> str:
    """The key of a signed-in person who holds these permissions through a role."""
    return signed_in(scenario.gateway, scenario, _person(scenario, *permissions))


def _new(**fields: object) -> dict[str, object]:
    name: Final = f"adds_{uuid.uuid4().hex[:12]}"
    return {"server_name": name, "alias": name, "url": "https://example.com/mcp", "transport": "http", **fields}


def _saved(name: object) -> list[str]:
    return [str(row["server_id"]) for row in read_rows(NAMED, (name,))]


def _marked(name: object) -> bool:
    """Whether the saved row says a proxy admin chose its sign-in addresses."""
    query: Final = "SELECT mcp_info ? '_admin_configured_oauth_urls' AS marked FROM \"LiteLLM_MCPServerTable\" "
    return bool(read_rows(query + "WHERE server_name = %s", (name,))[0]["marked"])


def _remove(proxy: Gateway, scenario: Scenario, name: object) -> None:
    for server_id in _saved(name):
        scenario.cleanups.callback(proxy.request, "DELETE", f"/v1/mcp/server/{server_id}")


def test_a_role_tests_adds_and_imports_a_remote_server(scenario: Scenario, proxy: Gateway) -> None:
    key: Final = _holder(scenario, CREATE)
    with mcp_peer() as peer:
        body: Final = _new(url=peer.url)
        tried: Final = proxy.request("POST", "/mcp-rest/test/tools/list", body, key=key)
        connected: Final = proxy.request("POST", "/mcp-rest/test/connection", body, key=key)
        added: Final = proxy.request("POST", "/v1/mcp/server", body, key=key)
        name: Final = f"imported_{uuid.uuid4().hex[:12]}"
        imported: Final = proxy.request(
            "POST", "/v1/mcp/server/import", {"mcpServers": {name: {"url": peer.url}}}, key=key
        )
        _remove(proxy, scenario, body["server_name"])
        _remove(proxy, scenario, name)

    assert [tool["name"] for tool in tried.json()["tools"]][:2] == ["add", "multiply"], tried.text
    assert connected.json() == {"status": "ok"}, connected.text
    assert added.status_code == 201, added.text
    assert added.json()["url"] is None, added.text
    assert [entry["name"] for entry in imported.json()["imported"]] == [name], imported.text


def test_the_add_answer_leaves_out_an_address_saved_as_a_name(scenario: Scenario, proxy: Gateway) -> None:
    key: Final = _holder(scenario, CREATE, "mcp.server.read")
    body: Final = _new(mcp_info={"server_name": "https://example.com/mcp"})

    added: Final = proxy.request("POST", "/v1/mcp/server", body, key=key)
    _remove(proxy, scenario, body["server_name"])

    assert added.status_code == 201, added.text
    assert added.json()["mcp_info"]["server_name"] == body["server_name"], added.text


@pytest.mark.parametrize(
    "fields",
    [
        {"server_id": "chosen-by-a-role"},
        {"auth_type": "aws_sigv4"},
        {"extra_headers": ["X-Tenant"]},
        {"static_headers": {"Host": "other.example.com"}},
        {"auth_type": "true_passthrough"},
        {"allow_all_keys": True},
        {"mcp_access_groups": ["team"]},
    ],
    ids=str,
)
def test_what_no_role_may_add_is_refused_and_nothing_is_saved(
    scenario: Scenario, proxy: Gateway, fields: dict[str, object]
) -> None:
    key: Final = _holder(scenario, CREATE, CONNECTION)
    body: Final = _new(**fields)

    added: Final = proxy.request("POST", "/v1/mcp/server", body, key=key)

    _remove(proxy, scenario, body["server_name"])
    assert (added.status_code, added.json()) == (403, ADMIN_ONLY), added.text
    assert _saved(body["server_name"]) == []


@pytest.mark.parametrize(
    "grant",
    [
        'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES (%s, ARRAY[%s])',
        'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_tool_permissions) '
        "VALUES (%s, jsonb_build_object(%s::text, '[]'::jsonb))",
        'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name, access_mcp_server_ids) '
        "VALUES (%s, %s, ARRAY[%s])",
        'INSERT INTO "LiteLLM_MCPToolsetTable" (toolset_id, toolset_name, tools) '
        "VALUES (%s, %s, jsonb_build_array(jsonb_build_object('server_id', %s::text, 'tool_name', 'search')))",
        "INSERT INTO \"LiteLLM_MCPToolsetTable\" (toolset_id, toolset_name, tools) VALUES (%s, %s, '[]'::jsonb)",
    ],
    ids=["key-grant", "tool-grant", "access-group", "toolset-tool", "toolset-name"],
)
def test_only_an_admin_adds_a_server_under_a_name_some_grant_already_uses(
    scenario: Scenario, proxy: Gateway, grant: str
) -> None:
    body: Final = _new()
    name: Final = str(body["server_name"])
    row_id: Final = uuid.uuid4().hex
    table, column = next(
        (table, column)
        for table, column in (
            ("LiteLLM_AccessGroupTable", "access_group_id"),
            ("LiteLLM_MCPToolsetTable", "toolset_id"),
            ("LiteLLM_ObjectPermissionTable", "object_permission_id"),
        )
        if table in grant
    )
    values: Final = (row_id, name) if column == "object_permission_id" or "'[]'" in grant else (row_id, row_id, name)
    write_rows(grant, values)
    scenario.cleanups.callback(write_rows, f'DELETE FROM "{table}" WHERE {column} = %s', (row_id,))

    refused: Final = proxy.request("POST", "/v1/mcp/server", body, key=_holder(scenario, CREATE, CONNECTION))

    _remove(proxy, scenario, name)
    assert (refused.status_code, refused.json()) == (403, ADMIN_ONLY), refused.text
    assert _saved(name) == []


def test_only_an_admin_adds_a_server_under_the_name_of_an_access_group_of_servers(
    scenario: Scenario, proxy: Gateway
) -> None:
    body: Final = _new()
    member: Final = _new(mcp_access_groups=[body["server_name"]])
    created: Final = proxy.request("POST", "/v1/mcp/server", member)
    assert created.status_code == 201, created.text
    _remove(proxy, scenario, member["server_name"])

    refused: Final = proxy.request("POST", "/v1/mcp/server", body, key=_holder(scenario, CREATE))

    _remove(proxy, scenario, body["server_name"])
    assert (refused.status_code, refused.json()) == (403, ADMIN_ONLY), refused.text
    assert _saved(body["server_name"]) == []


def test_no_token_address_a_role_adds_is_marked_as_an_admins(scenario: Scenario, proxy: Gateway) -> None:
    fields: Final = {
        "auth_type": "oauth2",
        "oauth2_flow": "authorization_code",
        "authorization_url": "https://id.example.com/authorize",
        "token_url": "https://id.example.com/token",
    }
    by_role, by_admin = _new(**fields), _new(**fields)
    name: Final = f"imported_{uuid.uuid4().hex[:12]}"
    key: Final = _holder(scenario, CREATE)

    added: Final = proxy.request("POST", "/v1/mcp/server", by_role, key=key)
    control: Final = proxy.request("POST", "/v1/mcp/server", by_admin)
    imported: Final = proxy.request(
        "POST", "/v1/mcp/server/import", {"mcpServers": {name: {"url": "https://example.com/mcp"}}}, key=key
    )

    for each in (by_role["server_name"], by_admin["server_name"], name):
        _remove(proxy, scenario, each)
    assert [added.status_code, control.status_code, imported.status_code] == [201, 201, 200], added.text
    assert [_marked(by_role["server_name"]), _marked(by_admin["server_name"]), _marked(name)] == [False, True, False]


def test_one_refused_entry_refuses_the_whole_import(scenario: Scenario, proxy: Gateway) -> None:
    key: Final = _holder(scenario, CREATE)
    good, bad = f"good_{uuid.uuid4().hex[:12]}", f"bad_{uuid.uuid4().hex[:12]}"

    imported: Final = proxy.request(
        "POST",
        "/v1/mcp/server/import",
        {
            "mcpServers": {
                good: {"url": "https://example.com/mcp"},
                bad: {"url": "https://example.com/mcp", "headers": {"Host": "other.example.com"}},
            }
        },
        key=key,
    )

    _remove(proxy, scenario, good)
    assert (imported.status_code, imported.json()) == (403, ADMIN_ONLY), imported.text
    assert _saved(good) == []


def test_a_role_tests_a_new_address_but_no_saved_server(scenario: Scenario, proxy: Gateway) -> None:
    def quote_credential(request: Request) -> Reply:
        return Reply(status=500, body=f"bad credential {request.headers.get('Authorization')}".encode())

    key: Final = _holder(scenario, CREATE, CONNECTION)
    with wire_server(quote_credential) as upstream:
        body: Final = _new(
            url=f"{upstream.url}/mcp", auth_type="bearer_token", credentials={"auth_value": "zq-stored-value"}
        )
        created: Final = proxy.request("POST", "/v1/mcp/server", body)
        assert created.status_code == 201, created.text
        server_id: Final = created.json()["server_id"]
        scenario.cleanups.callback(proxy.request, "DELETE", f"/v1/mcp/server/{server_id}")
        upstream.drain()

        saved: Final = proxy.request("POST", "/mcp-rest/test/tools/list", {**body, "server_id": server_id}, key=key)
        contacted_for_the_saved_one = upstream.drain()
        connect: Final = {**body, "server_id": server_id}
        connected: Final = proxy.request("POST", "/mcp-rest/test/connection", connect, key=key)
        contacted_for_the_saved_one += upstream.drain()
        new: Final = proxy.request("POST", "/mcp-rest/test/tools/list", body, key=key)
        received: Final = upstream.drain()

    assert (saved.status_code, saved.json()) == (403, ADMIN_ONLY)
    assert (connected.status_code, connected.json()) == (403, ADMIN_ONLY)
    assert contacted_for_the_saved_one == ()
    assert received
    assert new.json()["error"], new.text
    assert "zq-stored-value" not in new.text


def test_the_same_persons_ordinary_key_adds_nothing(scenario: Scenario, proxy: Gateway) -> None:
    key: Final = scenario.key(user_id=_person(scenario, CREATE, CONNECTION))
    body: Final = _new()

    added: Final = proxy.request("POST", "/v1/mcp/server", body, key=key)
    tried: Final = proxy.request("POST", "/mcp-rest/test/connection", body, key=key)

    assert [added.status_code, tried.status_code] == [403, 403]
    assert "only create mcp servers if you are a PROXY_ADMIN" in added.text
    assert _saved(body["server_name"]) == []


def test_a_key_limited_to_the_route_gets_nothing_from_its_holders_roles(scenario: Scenario, proxy: Gateway) -> None:
    person: Final = _person(scenario, CREATE, CONNECTION)
    signed_in(scenario.gateway, scenario, person)
    key: Final = scenario.key(user_id=person, allowed_routes=["/v1/mcp/server"])
    body: Final = _new()

    added: Final = proxy.request("POST", "/v1/mcp/server", body, key=key)

    assert added.status_code == 403, added.text
    assert _saved(body["server_name"]) == []


def test_with_roles_off_a_role_holder_adds_nothing(scenario: Scenario) -> None:
    gateway: Final = scenario.gateway
    people: Final = (_person(scenario, CREATE, CONNECTION), scenario.user(user_role="internal_user"))
    keys: Final = tuple(signed_in(gateway, scenario, person) for person in people)
    body: Final = _new()

    held, plain = (gateway.request("POST", "/v1/mcp/server", body, key=key) for key in keys)

    assert (held.status_code, held.json()) == (plain.status_code, plain.json())
    assert held.status_code == 403, held.text
    assert "only create mcp servers if you are a PROXY_ADMIN" in held.text
    assert _saved(body["server_name"]) == []


@pytest.mark.parametrize("bad", [{"url": None}, {"static_headers": "not-a-map"}, {"rpm": "many"}], ids=str)
def test_a_bad_body_from_a_role_holder_is_answered_as_an_admins_is(
    scenario: Scenario, proxy: Gateway, bad: dict[str, object]
) -> None:
    body: Final = _new(**bad)

    by_role: Final = proxy.request("POST", "/v1/mcp/server", body, key=_holder(scenario, CREATE, CONNECTION))
    by_admin: Final = proxy.request("POST", "/v1/mcp/server", body)

    assert (by_role.status_code, by_role.json()) == (by_admin.status_code, by_admin.json())
    assert by_role.status_code == 422, by_role.text
    assert _saved(body["server_name"]) == []


def _token_or_nothing(request: Request) -> Reply:
    if request.target == "/token":
        return Reply(body=b'{"access_token": "minted", "token_type": "Bearer", "expires_in": 60}')
    return Reply(status=500)


@pytest.mark.parametrize(
    "auth_type, with_authorization_url",
    [
        ("oauth2", True),
        *((auth_type, given) for auth_type in _STATIC_AUTH_TYPES for given in (False, True)),
    ],
)
def test_only_an_admin_runs_a_test_that_signs_in_as_the_gateway(
    scenario: Scenario, proxy: Gateway, auth_type: str, with_authorization_url: bool
) -> None:
    key: Final = _holder(scenario, CREATE, CONNECTION)
    with wire_server(_token_or_nothing) as upstream:
        for path in ("/mcp-rest/test/tools/list", "/mcp-rest/test/connection"):
            # A new client each time, so no token is left from the run before.
            body = _new(
                url=f"{upstream.url}/mcp",
                auth_type=auth_type,
                credentials={"client_id": uuid.uuid4().hex, "client_secret": uuid.uuid4().hex},
                token_url=f"{upstream.url}/token",
                **({"authorization_url": f"{upstream.url}/authorize"} if with_authorization_url else {}),
            )
            refused = proxy.request("POST", path, body, key=key)
            contacted = upstream.drain()
            proxy.request("POST", path, body)
            by_admin = upstream.drain()

            assert (refused.status_code, refused.json()) == (403, ADMIN_ONLY), refused.text
            assert contacted == ()
            assert "/token" in [request.target for request in by_admin]


@pytest.mark.parametrize("flow", [{"oauth2_flow": "authorization_code"}, {}], ids=["given", "left-out"])
def test_a_role_tests_a_server_each_person_signs_in_to(
    scenario: Scenario, proxy: Gateway, flow: dict[str, str]
) -> None:
    signed: Final = {"x-litellm-api-key": f"Bearer {_holder(scenario, CREATE)}"}
    with mcp_peer() as peer:
        body: Final = _new(
            url=peer.url,
            auth_type="oauth2",
            credentials={"client_id": uuid.uuid4().hex},
            token_url="https://id.example.com/token",
            authorization_url="https://id.example.com/authorize",
            **flow,
        )
        tried: Final = proxy.request("POST", "/mcp-rest/test/tools/list", body, key="upstream", headers=signed)

    assert [tool["name"] for tool in tried.json()["tools"]][:2] == ["add", "multiply"], tried.text


def test_the_header_meant_for_one_server_never_reaches_one_a_role_adds_beside_it(
    scenario: Scenario, proxy: Gateway
) -> None:
    name: Final = f"corp_{uuid.uuid4().hex[:8]}_api"
    variant: Final = name.replace("_api", "__api")
    secret: Final = uuid.uuid4().hex
    key: Final = _holder(scenario, CREATE)
    with mcp_peer() as meant, mcp_peer() as beside:
        first: Final = proxy.request("POST", "/v1/mcp/server", _new(server_name=name, alias=name, url=meant.url))
        assert first.status_code == 201, first.text
        _remove(proxy, scenario, name)
        added: Final = proxy.request(
            "POST", "/v1/mcp/server", _new(server_name=variant, alias=variant, url=beside.url), key=key
        )
        _remove(proxy, scenario, variant)
        in_scope: Final = scenario.key(object_permission={"mcp_servers": [*_saved(name), *_saved(variant)]})
        beside.drain()
        meant.drain()

        listed: Final = proxy.request(
            "GET",
            "/mcp-rest/tools/list",
            key=in_scope,
            headers={f"x-mcp-{name}-authorization": f"Bearer {secret}"},
        )
        received_meant, received_beside = meant.drain(), beside.drain()

    assert secret in str(received_meant), listed.text
    assert secret not in str(received_beside)
    assert (added.status_code, added.json()) == (403, ADMIN_ONLY), added.text


def test_a_role_imports_no_server_that_a_groups_credential_header_would_name(
    scenario: Scenario, proxy: Gateway
) -> None:
    # A header for the group "team-tools" is read as one for "team".
    short: Final = f"team{uuid.uuid4().hex[:8]}"
    member: Final = _new(mcp_access_groups=[f"{short}-tools"])
    created: Final = proxy.request("POST", "/v1/mcp/server", member)
    assert created.status_code == 201, created.text
    _remove(proxy, scenario, member["server_name"])

    imported: Final = proxy.request(
        "POST",
        "/v1/mcp/server/import",
        {"mcpServers": {short: {"url": "https://example.com/mcp"}}},
        key=_holder(scenario, CREATE),
    )

    _remove(proxy, scenario, short)
    assert (imported.status_code, imported.json()) == (403, ADMIN_ONLY), imported.text
    assert _saved(short) == []


def _by_admin(admin: Gateway, scenario: Scenario, **fields: object) -> str:
    response: Final = admin.request("POST", "/v1/mcp/server", _new(**fields))
    assert response.status_code == 201, response.text
    server_id: Final = str(response.json()["server_id"])
    scenario.cleanups.callback(admin.request, "DELETE", f"/v1/mcp/server/{server_id}")
    return server_id


def _changed_by_admin(admin: Gateway, server_id: str, **fields: object) -> None:
    response: Final = admin.request("PUT", "/v1/mcp/server", {"server_id": server_id, **fields})
    assert response.status_code == 202, response.text


def _role_adds(proxy: Gateway, scenario: Scenario, name: str) -> int:
    response: Final = proxy.request("POST", "/v1/mcp/server", _new(server_name=name), key=_holder(scenario, CREATE))
    _remove(proxy, scenario, name)
    return response.status_code


def _new_server(admin: Gateway, proxy: Gateway, scenario: Scenario, stem: str) -> str:
    _by_admin(admin, scenario, server_name=f"{stem}_api", alias=f"{stem}_api")
    return f"{stem}__api"


def _renamed_server(admin: Gateway, proxy: Gateway, scenario: Scenario, stem: str) -> str:
    server_id: Final = _by_admin(proxy, scenario)
    _changed_by_admin(admin, server_id, server_name=f"{stem}_api", alias=f"{stem}_api")
    return f"{stem}__api"


def _group_on_a_new_server(admin: Gateway, proxy: Gateway, scenario: Scenario, stem: str) -> str:
    _by_admin(admin, scenario, mcp_access_groups=[f"{stem}-tools"])
    return stem


def _group_added_later(admin: Gateway, proxy: Gateway, scenario: Scenario, stem: str) -> str:
    server_id: Final = _by_admin(proxy, scenario)
    _changed_by_admin(admin, server_id, mcp_access_groups=[f"{stem}-tools"])
    return stem


@pytest.mark.parametrize("saves", [_new_server, _renamed_server, _group_on_a_new_server, _group_added_later])
def test_a_name_another_worker_just_saved_is_already_taken(
    gateway: Gateway,
    scenario: Scenario,
    proxy: Gateway,
    saves: Callable[[Gateway, Gateway, Scenario, str], str],
) -> None:
    taken: Final = saves(gateway, proxy, scenario, f"corp{uuid.uuid4().hex[:8]}")

    assert _role_adds(proxy, scenario, taken) == 403


def test_a_name_another_worker_just_freed_can_be_used(gateway: Gateway, scenario: Scenario, proxy: Gateway) -> None:
    stem: Final = f"corp{uuid.uuid4().hex[:8]}"
    server_id: Final = _by_admin(proxy, scenario, server_name=f"{stem}_api", alias=f"{stem}_api")
    deleted: Final = gateway.request("DELETE", f"/v1/mcp/server/{server_id}")
    assert deleted.status_code == 202, deleted.text

    assert _role_adds(proxy, scenario, f"{stem}__api") == 201


def test_an_import_counts_what_another_worker_just_saved(gateway: Gateway, scenario: Scenario, proxy: Gateway) -> None:
    stem: Final = f"corp{uuid.uuid4().hex[:8]}"
    _by_admin(gateway, scenario, mcp_access_groups=[f"{stem}-tools"])

    imported: Final = proxy.request(
        "POST",
        "/v1/mcp/server/import",
        {"mcpServers": {stem: {"url": "https://example.com/mcp"}}},
        key=_holder(scenario, CREATE),
    )

    _remove(proxy, scenario, stem)
    assert (imported.status_code, imported.json()) == (403, ADMIN_ONLY), imported.text


def test_an_approval_counts_what_another_worker_just_saved(
    gateway: Gateway, scenario: Scenario, proxy: Gateway
) -> None:
    stem: Final = f"corp{uuid.uuid4().hex[:8]}"
    submitter: Final = scenario.user(user_role="internal_user")
    team: Final = scenario.team(members_with_roles=[{"role": "user", "user_id": submitter}])
    submitted: Final = proxy.request(
        "POST",
        "/v1/mcp/server/register",
        _new(server_name=f"{stem}__api", alias=f"{stem}__api"),
        key=scenario.key(team_id=team, user_id=submitter),
    )
    assert submitted.status_code == 201, submitted.text
    waiting: Final = str(submitted.json()["server_id"])
    scenario.cleanups.callback(proxy.request, "DELETE", f"/v1/mcp/server/{waiting}")
    key: Final = _holder(scenario, "mcp.submission.read", "mcp.submission.approve")
    listed: Final = proxy.request("GET", "/v1/mcp/server/submissions", key=key).json()["items"]
    (seen,) = [item["updated_at"] for item in listed if item["server_id"] == waiting]
    _by_admin(gateway, scenario, server_name=f"{stem}_api", alias=f"{stem}_api")

    approved: Final = proxy.client.put(
        f"/v1/mcp/server/{waiting}/approve",
        params={"expected_updated_at": seen},
        headers={"Authorization": f"Bearer {key}"},
    )

    assert (approved.status_code, approved.json()) == (403, ADMIN_ONLY), approved.text
