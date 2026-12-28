"""What the permissions to edit an MCP server may change on a saved one."""

import os
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import psycopg
import pytest
from integration._support.auth_profiles import bearer_profile, stored_profiles
from integration._support.client import Gateway, Scenario, eventually, object_value
from integration._support.database import read_rows, write_rows
from integration._support.process import OwnedState, owned_proxy
from integration._support.sign_in import signed_in
from integration._support.roles import roles_on

ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
CREATE_ROLE: Final = (
    'INSERT INTO "LiteLLM_Role" (role_id, name, permissions, created_by, updated_by) VALUES (%s, %s, %s, %s, %s)'
)
LIMITS: Final = "mcp.server.limits.update"
METADATA: Final = "mcp.server.metadata.update"
READ: Final = "mcp.server.read"
CONNECTION: Final = "mcp.server.connection.update"
CONFIG: Final = "mcp.server.config.read"
ACCOUNT_SECRET: Final = "zq-account"
ADMIN_ONLY: Final = {"detail": {"error": "Only a proxy admin can do this. No role includes it."}}
CHANGED_MEANWHILE: Final = {
    "detail": {"error": "This server changed while you were editing it. Reload it and try again."}
}
STORED: Final = 'SELECT to_jsonb(s) AS stored FROM "LiteLLM_MCPServerTable" s WHERE server_id = %s'
INFO: Final = {
    "description": "old",
    "logo_url": "https://example.com/old.png",
    "mcp_server_cost_info": {"default_cost_per_query": 0.5},
}


@pytest.fixture(scope="module")
def two_proxies(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, ...]]:
    with (
        owned_proxy(
            session_gateway,
            tmp_path_factory.mktemp("first"),
            {},
            config=roles_on(tmp_path_factory.mktemp("config")),
            state=OwnedState.SHARED_WITH_WORKER,
        ) as first,
        owned_proxy(
            session_gateway,
            tmp_path_factory.mktemp("second"),
            {},
            config=roles_on(tmp_path_factory.mktemp("config")),
            state=OwnedState.SHARED_WITH_WORKER,
        ) as second,
    ):
        yield first, second


def _server(proxy: Gateway, scenario: Scenario, **fields: object) -> str:
    name: Final = f"edits_{uuid.uuid4().hex[:12]}"
    body: Final = {
        "server_name": name,
        "alias": name,
        "url": "https://example.com/mcp?key=zq-stored",
        "transport": "http",
        "static_headers": {"X-Token": "zq-header"},
        "mcp_info": INFO,
        **fields,
    }
    response: Final = proxy.request("POST", "/v1/mcp/server", body)
    assert response.status_code == 201, response.text
    server_id: Final = str(response.json()["server_id"])
    scenario.cleanups.callback(proxy.request, "DELETE", f"/v1/mcp/server/{server_id}")
    return server_id


def _waiting_for_a_lock() -> int:
    return len(
        read_rows(
            "SELECT 1 AS found FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'",
            (),
        )
    )


def _person(scenario: Scenario, *permissions: str, user_role: str = "internal_user") -> str:
    role_id: Final = f"custom-{uuid.uuid4().hex}"
    user_id: Final = scenario.user(user_role=user_role)
    write_rows(CREATE_ROLE, (role_id, role_id, list(permissions), "admin", "admin"))
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_Role" WHERE role_id = %s', (role_id,))
    write_rows(ASSIGN, (user_id, role_id, "admin"))
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s', (user_id,))
    return user_id


def _holder(scenario: Scenario, *permissions: str) -> str:
    """The key of a signed-in person who holds these permissions through a role."""
    return signed_in(scenario.gateway, scenario, _person(scenario, *permissions))


def _row(server_id: str) -> dict[str, object]:
    (row,) = read_rows(STORED, (server_id,))
    return object_value(row["stored"])


def _changed(before: dict[str, object], after: dict[str, object]) -> set[str]:
    return {name for name in before if before[name] != after[name]} - {"updated_at", "updated_by"}


def test_each_permission_saves_its_own_fields_and_nothing_else(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    limits, metadata = _holder(scenario, LIMITS), _holder(scenario, METADATA, READ)
    before: Final = _row(server_id)

    limited: Final = second.request(
        "PUT", "/v1/mcp/server", {"server_id": server_id, "rpm": 7, "max_concurrent_requests": 3}, key=limits
    )
    between: Final = _row(server_id)
    described: Final = second.request(
        "PUT",
        "/v1/mcp/server",
        {
            "server_id": server_id,
            "description": "new",
            "tool_name_to_description": {"search": "finds"},
            "mcp_info": {**INFO, "description": "new", "logo_url": "https://example.com/new.png"},
        },
        key=metadata,
    )
    after: Final = _row(server_id)

    assert limited.status_code == 202, limited.text
    assert described.status_code == 202, described.text
    assert _changed(before, between) == {"rpm", "max_concurrent_requests"}
    assert _changed(between, after) == {"description", "tool_name_to_description", "mcp_info"}
    assert after["mcp_info"] == {**before["mcp_info"], "description": "new", "logo_url": "https://example.com/new.png"}


@pytest.mark.parametrize(
    "permissions, sent, refusal",
    [
        ((LIMITS,), {"rpm": 7, "description": "new"}, f"Missing: {METADATA}"),
        ((METADATA,), {"rpm": 7, "description": "new"}, f"Missing: {LIMITS}"),
        ((LIMITS,), {"mcp_info": {"description": "new"}}, f"Missing: {METADATA}"),
        ((LIMITS,), {"mcp_info": {**INFO, "description": "new"}}, None),
        ((METADATA,), {"mcp_info": {**INFO, "mcp_server_cost_info": {"default_cost_per_query": 9}}}, None),
        ((METADATA,), {"mcp_info": INFO}, None),
    ],
)
def test_a_refused_edit_names_what_is_missing_and_writes_nothing(
    scenario: Scenario,
    two_proxies: tuple[Gateway, ...],
    permissions: tuple[str, ...],
    sent: dict[str, object],
    refusal: str | None,
) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    key: Final = _holder(scenario, *permissions)
    before: Final = _row(server_id)

    response: Final = second.request("PUT", "/v1/mcp/server", {"server_id": server_id, **sent}, key=key)

    expected: Final = (
        ADMIN_ONLY if refusal is None else {"detail": {"error": f"Your roles do not include this. {refusal}"}}
    )
    assert (response.status_code, response.json()) == (403, expected)
    assert _row(server_id) == before


@pytest.mark.parametrize(
    "sent, named",
    [
        ({"url": "https://elsewhere.example.com/mcp", "transport": "http"}, "transport, url"),
        ({"static_headers": {"X-Token": "new"}}, "static_headers"),
        ({"credentials": {"audience": "new"}}, "credentials"),
    ],
    ids=str,
)
def test_what_only_an_admin_changes_is_refused_by_name(
    scenario: Scenario, two_proxies: tuple[Gateway, ...], sent: dict[str, object], named: str
) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    key: Final = _holder(scenario, LIMITS, METADATA, CONNECTION)
    before: Final = _row(server_id)

    response: Final = second.request("PUT", "/v1/mcp/server", {"server_id": server_id, **sent}, key=key)

    refusal: Final = f"Only a proxy admin can change {named}. No role includes it."
    assert (response.status_code, response.json()) == (403, {"detail": {"error": refusal}})
    assert _row(server_id) == before


def test_the_connection_permission_changes_only_the_tools_and_settings_sent(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    before: Final = _row(server_id)
    sent: Final = {"allowed_tools": ["search"], "instructions": "new", "timeout": 9}

    response: Final = second.request(
        "PUT", "/v1/mcp/server", {"server_id": server_id, **sent}, key=_holder(scenario, CONNECTION)
    )

    assert response.status_code == 202, response.text
    assert "zq-" not in response.text
    assert _changed(before, _row(server_id)) == set(sent)


def test_the_edit_permissions_open_no_other_write(scenario: Scenario, two_proxies: tuple[Gateway, ...]) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    key: Final = _holder(scenario, LIMITS, METADATA, READ)
    before: Final = _row(server_id)
    another: Final = {
        "server_name": f"role_{uuid.uuid4().hex[:12]}",
        "url": "https://example.com/mcp",
        "transport": "http",
    }

    added: Final = second.request("POST", "/v1/mcp/server", another, key=key)
    removed: Final = second.request("DELETE", f"/v1/mcp/server/{server_id}", key=key)

    assert [added.status_code, removed.status_code] == [403, 403], [added.text, removed.text]
    assert _row(server_id) == before


def test_a_description_change_on_a_command_server_leaves_its_environment(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    server_id: Final = str(uuid.uuid4())
    name: Final = f"command_{uuid.uuid4().hex[:12]}"
    write_rows(
        'INSERT INTO "LiteLLM_MCPServerTable" (server_id, server_name, alias, transport, command, args, env)'
        " VALUES (%s, %s, %s, 'stdio', 'npx', ARRAY['-y'], '{\"TOKEN\": \"zq-env\"}'::jsonb)",
        (server_id, name, name),
    )
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (server_id,))
    before: Final = _row(server_id)

    response: Final = second.request(
        "PUT", "/v1/mcp/server", {"server_id": server_id, "description": "new"}, key=_holder(scenario, METADATA)
    )

    assert response.status_code == 202, response.text
    assert _changed(before, _row(server_id)) == {"description"}


def test_the_answer_holds_what_the_role_may_see(scenario: Scenario, two_proxies: tuple[Gateway, ...]) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    sent: Final = {"server_id": server_id, "rpm": 7}

    blind: Final = second.request("PUT", "/v1/mcp/server", sent, key=_holder(scenario, LIMITS))
    reader: Final = second.request("PUT", "/v1/mcp/server", sent, key=_holder(scenario, LIMITS, READ))

    filled: Final = {name for name, value in blind.json().items() if value not in (None, [], {}, False)}
    assert filled <= {"server_id", "transport", "approval_status", "available_on_public_internet", "status"}, (
        blind.json()
    )
    assert (blind.json()["rpm"], blind.json()["server_name"]) == (None, None)
    assert (reader.json()["rpm"], reader.json()["url"]) == (7, None)
    assert "zq-" not in blind.text + reader.text


def test_the_edit_answer_leaves_out_an_address_saved_as_a_name(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    address: Final = "https://example.com/mcp?key=zq-stored"
    server_id: Final = _server(first, scenario, mcp_info={**INFO, "server_name": address})
    key: Final = _holder(scenario, METADATA, READ)

    changed: Final = second.request("PUT", "/v1/mcp/server", {"server_id": server_id, "description": "new"}, key=key)

    assert changed.status_code == 202, changed.text
    assert changed.json()["mcp_info"]["server_name"] == changed.json()["server_name"], changed.text
    assert "zq-stored" not in changed.text
    assert first.request("GET", f"/v1/mcp/server/{server_id}").json()["mcp_info"]["server_name"] == address


def test_a_role_saves_only_text_where_the_server_lists_expect_text(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    key: Final = _holder(scenario, METADATA, READ)
    before: Final = _row(server_id)

    answers: Final = [
        second.request("PUT", "/v1/mcp/server", {"server_id": server_id, "mcp_info": {name: value}}, key=key)
        for name in ("server_name", "description", "logo_url")
        for value in (7, ["a"], {"a": "b"})
    ]
    listed: Final = first.request("GET", "/v1/mcp/server")

    assert [answer.status_code for answer in answers] == [400] * 9, [answer.text for answer in answers]
    assert _row(server_id) == before
    assert listed.status_code == 200, listed.text


def test_a_server_read_and_sent_back_changes_only_what_was_edited(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    describer, limiter = _holder(scenario, METADATA, READ), _holder(scenario, LIMITS, READ)
    before: Final = _row(server_id)
    path: Final = f"/v1/mcp/server/{server_id}"

    shown: Final = first.request("GET", path, key=describer).json()["mcp_info"]  # the second proxy saves it unseen
    echoed: Final = second.request("PUT", "/v1/mcp/server", {"server_id": server_id, "mcp_info": shown}, key=limiter)
    after_echo: Final = _row(server_id)
    edited: Final = second.request(
        "PUT", "/v1/mcp/server", {"server_id": server_id, "mcp_info": {**shown, "description": "new"}}, key=describer
    )
    after: Final = _row(server_id)

    assert "is_public" in shown
    assert echoed.status_code == 202, echoed.text
    assert after_echo == before
    assert edited.status_code == 202, edited.text
    assert after["mcp_info"] == {**object_value(before["mcp_info"]), "description": "new"}


@pytest.mark.parametrize("meanwhile", ["saved", "deleted"])
def test_a_change_made_between_the_read_and_the_save_answers_409(
    scenario: Scenario, two_proxies: tuple[Gateway, ...], meanwhile: str
) -> None:
    """The row is held locked, so the role's save waits at its write after its decision."""
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    key: Final = _holder(scenario, LIMITS)
    theirs: Final = (
        "UPDATE \"LiteLLM_MCPServerTable\" SET description = 'theirs', updated_at = now() WHERE server_id = %s"
        if meanwhile == "saved"
        else 'DELETE FROM "LiteLLM_MCPServerTable" WHERE server_id = %s'
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
            holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', (server_id,))
            edit = pool.submit(second.request, "PUT", "/v1/mcp/server", {"server_id": server_id, "rpm": 7}, key=key)
            eventually(_waiting_for_a_lock, lambda found: found >= 1, seconds=8)
            holder.execute(theirs, (server_id,))
        response: Final = edit.result()

    assert (response.status_code, response.json()) == (
        409,
        CHANGED_MEANWHILE,
    )
    left: Final = read_rows(STORED, (server_id,))
    if meanwhile == "saved":
        assert (_row(server_id)["description"], _row(server_id)["rpm"]) == ("theirs", None)
    else:
        assert left == []


def test_a_view_only_admin_sends_back_what_they_read(scenario: Scenario, two_proxies: tuple[Gateway, ...]) -> None:
    """They read the server without ``mcp.server.read``, and a browser writes 1.0 back as 1."""
    first, second = two_proxies
    server_id: Final = _server(first, scenario, mcp_info={**INFO, "mcp_server_cost_info": {"per_query": 1.0}})
    person: Final = _person(scenario, LIMITS, METADATA, user_role="proxy_admin_viewer")
    key: Final = signed_in(scenario.gateway, scenario, person)
    before: Final = _row(server_id)

    shown: Final = first.request("GET", f"/v1/mcp/server/{server_id}", key=key).json()["mcp_info"]
    sent: Final = {**shown, "mcp_server_cost_info": {"per_query": 1}}
    echoed: Final = second.request("PUT", "/v1/mcp/server", {"server_id": server_id, "mcp_info": sent}, key=key)
    after_echo: Final = _row(server_id)
    edited: Final = second.request(
        "PUT", "/v1/mcp/server", {"server_id": server_id, "mcp_info": {**sent, "description": "new"}}, key=key
    )

    assert echoed.status_code == 202, echoed.text
    assert after_echo == before
    assert edited.status_code == 202, edited.text
    assert _row(server_id)["mcp_info"] == {**object_value(before["mcp_info"]), "description": "new"}


def test_a_save_that_lands_while_the_role_is_being_judged_answers_409(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    """The role's save has read the row and waits for the server list while another save lands."""
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    key: Final = _holder(scenario, METADATA, READ)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
            holder.execute('LOCK TABLE "LiteLLM_Config" IN ACCESS EXCLUSIVE MODE')
            sent: Final = {"server_id": server_id, "mcp_info": {"description": "mine"}}
            edit = pool.submit(second.request, "PUT", "/v1/mcp/server", sent, key=key)
            eventually(_waiting_for_a_lock, lambda found: found >= 1, seconds=8)
            holder.execute(
                'UPDATE "LiteLLM_MCPServerTable" SET mcp_info = %s::jsonb, updated_at = now() WHERE server_id = %s',
                ('{"private_note": "theirs"}', server_id),
            )
        response: Final = edit.result()

    assert (response.status_code, response.json()) == (409, CHANGED_MEANWHILE)
    assert _row(server_id)["mcp_info"] == {"private_note": "theirs"}


def test_the_same_persons_ordinary_key_gets_nothing_from_the_role(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    key: Final = scenario.key(user_id=_person(scenario, LIMITS))
    before: Final = _row(server_id)

    response: Final = second.request("PUT", "/v1/mcp/server", {"server_id": server_id, "rpm": 7}, key=key)

    assert response.status_code == 403, response.text
    assert "User is not a proxy admin" in response.text, response.text
    assert _row(server_id) == before


def test_with_roles_off_a_role_holder_edits_nothing(scenario: Scenario, two_proxies: tuple[Gateway, ...]) -> None:
    first, _ = two_proxies
    server_id: Final = _server(first, scenario)
    gateway: Final = scenario.gateway
    people: Final = (
        _person(scenario, LIMITS, METADATA, CONNECTION),
        scenario.user(user_role="internal_user"),
    )
    keys: Final = tuple(signed_in(gateway, scenario, person) for person in people)
    before: Final = _row(server_id)
    sent: Final = {"server_id": server_id, "rpm": 7}

    held, plain = (gateway.request("PUT", "/v1/mcp/server", sent, key=key) for key in keys)

    assert (held.status_code, held.json()) == (plain.status_code, plain.json())
    assert held.status_code == 403, held.text
    assert _row(server_id) == before


@pytest.mark.parametrize("sent", [{"allowed_tools": []}, {"timeout": 9}, {"instructions": "new"}], ids=str)
def test_only_an_admin_changes_the_tools_or_settings_of_a_server_with_the_gateways_power(
    scenario: Scenario, two_proxies: tuple[Gateway, ...], sent: dict[str, object]
) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    write_rows("UPDATE \"LiteLLM_MCPServerTable\" SET auth_type = 'aws_sigv4' WHERE server_id = %s", (server_id,))
    key: Final = _holder(scenario, CONNECTION, LIMITS)
    before: Final = _row(server_id)

    refused: Final = second.request("PUT", "/v1/mcp/server", {"server_id": server_id, **sent}, key=key)
    unchanged: Final = _row(server_id)
    limited: Final = second.request("PUT", "/v1/mcp/server", {"server_id": server_id, "rpm": 7}, key=key)

    assert (refused.status_code, refused.json()) == (403, ADMIN_ONLY), refused.text
    assert unchanged == before
    assert limited.status_code == 202, limited.text


@pytest.mark.parametrize(
    "accounts",
    [
        [bearer_profile("build", ACCOUNT_SECRET), bearer_profile("added", ACCOUNT_SECRET)],
        [bearer_profile("build", "zq-changed")],
        [],
        None,
    ],
    ids=["add", "change", "remove", "null"],
)
def test_a_role_cannot_change_accounts(
    scenario: Scenario, two_proxies: tuple[Gateway, ...], accounts: list[object] | None
) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario, additional_auth=[bearer_profile("build", ACCOUNT_SECRET)])
    key: Final = _holder(scenario, LIMITS, METADATA, CONNECTION, READ, CONFIG)
    before: Final = (_row(server_id), stored_profiles(server_id))

    response: Final = second.request(
        "PUT", "/v1/mcp/server", {"server_id": server_id, "rpm": 7, "additional_auth": accounts}, key=key
    )

    refusal: Final = "Only a proxy admin can change additional_auth. No role includes it."
    assert (response.status_code, response.json()) == (403, {"detail": {"error": refusal}}), response.text
    assert (_row(server_id), stored_profiles(server_id)) == before


def test_a_role_is_never_shown_accounts(scenario: Scenario, two_proxies: tuple[Gateway, ...]) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario, additional_auth=[bearer_profile("build", ACCOUNT_SECRET)])
    key: Final = _holder(scenario, LIMITS, READ, CONFIG)

    edited: Final = second.request("PUT", "/v1/mcp/server", {"server_id": server_id, "rpm": 7}, key=key)
    one: Final = second.request("GET", f"/v1/mcp/server/{server_id}", key=key)
    every: Final = second.request("GET", "/v1/mcp/server", key=key)

    assert (edited.status_code, one.status_code, every.status_code) == (202, 200, 200), edited.text + one.text
    (listed,) = [entry for entry in every.json() if entry["server_id"] == server_id]
    assert [view.get("additional_auth") for view in (edited.json(), one.json(), listed)] == [None, None, None]
    assert ACCOUNT_SECRET not in edited.text + one.text + every.text


def test_a_saved_account_keeps_a_servers_tools_for_an_admin(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    server_id: Final = _server(first, scenario)
    key: Final = _holder(scenario, CONNECTION)
    sent: Final = {"server_id": server_id, "allowed_tools": ["search"]}

    before: Final = second.request("PUT", "/v1/mcp/server", {**sent, "allowed_tools": []}, key=key)
    saved: Final = first.request(
        "PUT", "/v1/mcp/server", {"server_id": server_id, "additional_auth": [bearer_profile("build", ACCOUNT_SECRET)]}
    )
    after: Final = second.request("PUT", "/v1/mcp/server", sent, key=key)

    assert (before.status_code, saved.status_code) == (202, 202), before.text + saved.text
    assert (after.status_code, after.json()) == (403, ADMIN_ONLY), after.text
    assert _row(server_id)["allowed_tools"] == []
