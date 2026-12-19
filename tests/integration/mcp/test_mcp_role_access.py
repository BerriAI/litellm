import hashlib
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario, eventually, object_value
from integration._support.database import read_rows, write_rows
from integration._support.mcp import mcp_peer, register_mcp
from integration._support.roles import Person, assign, custom_role, holder, person, role_of_user, second_proxy, unique

SERVER: Final = """SELECT to_jsonb(server) AS stored FROM "LiteLLM_MCPServerTable" server WHERE server_id = %s"""
UNREACHABLE: Final = "https://mcp.example.invalid/mcp"
STAMPS: Final = frozenset({"updated_at", "updated_by"})


def _server(scenario: Scenario, **fields: object) -> str:
    """A server nobody connects to: the stored row is what these tests read."""
    name: Final = unique("srv")
    response: Final = scenario.gateway.request(
        "POST",
        "/v1/mcp/server",
        {"server_name": name, "alias": name, "transport": "http", "url": UNREACHABLE, **fields},
    )
    assert response.status_code == 201, response.text
    identity: Final = response.json()["server_id"]
    scenario.cleanups.callback(scenario.gateway.request, "DELETE", f"/v1/mcp/server/{identity}")
    return identity


def _stored(server_id: str) -> dict[str, object] | None:
    found: Final = read_rows(SERVER, (server_id,))
    return object_value(found[0]["stored"]) if found else None


def _edit(gateway: Gateway, who: Person, server_id: str, **fields: object) -> tuple[int, str]:
    response: Final = gateway.request("PUT", "/v1/mcp/server", {"server_id": server_id, **fields}, key=who.key)
    return response.status_code, response.text


def _changed(before: dict[str, object], server_id: str) -> set[str]:
    after: Final = _stored(server_id)
    return {name for name in before if before[name] != after[name]} - STAMPS


def test_an_operator_changes_limits_and_nothing_else(scenario: Scenario) -> None:
    server_id: Final = _server(scenario)
    before: Final = _stored(server_id)
    operator: Final = person(scenario, "mcp-operator")

    status, body = _edit(scenario.gateway, operator, server_id, rpm=60)
    assert status == 202, body
    assert _changed(before, server_id) == {"rpm"}

    status, body = _edit(scenario.gateway, operator, server_id, rpm=90, url="https://elsewhere.example.invalid/mcp")
    assert (status, "mcp.server.connection.update" in body) == (403, True), body
    assert _stored(server_id)["rpm"] == 60


def test_an_admin_viewer_gains_what_an_added_role_allows(scenario: Scenario) -> None:
    server_id: Final = _server(scenario)
    viewer: Final = person(scenario, user_role="proxy_admin_viewer")
    assert _edit(scenario.gateway, viewer, server_id, rpm=5)[0] in (401, 403)
    assign(scenario.gateway, viewer.user_id, "mcp-operator")
    status, body = _edit(scenario.gateway, viewer, server_id, rpm=5)
    assert status == 202, body


@pytest.mark.parametrize(
    "fields",
    [
        {"transport": "stdio", "command": "python", "args": ["-c", "pass"]},
        {"command": "python"},
        {"env": {"NAME": "value"}},
        {"spec_path": "/etc/hosts"},
        {"spec_path": "file:///etc/hosts"},
        {"auth_type": "aws_sigv4"},
        {"auth_type": "oauth2_token_exchange"},
        {"extra_headers": ["Authorization"]},
        {"extra_headers": ["x-litellm-api-key"]},
        {"mcp_info": {"mcp_server_cost_info": {"default_cost_per_query": 0}}},
        {"mcp_info": None},
        {"token_exchange_endpoint": "https://sts.example.invalid"},
        {},
    ],
    ids=lambda fields: "+".join(fields) or "no_field",
)
def test_an_mcp_admin_cannot_reach_the_gateways_own_power(scenario: Scenario, fields: dict[str, object]) -> None:
    server_id: Final = _server(scenario)
    before: Final = _stored(server_id)
    admin: Final = person(scenario, "mcp-admin")
    status, body = _edit(scenario.gateway, admin, server_id, **fields)
    assert status == 403, body
    assert _changed(before, server_id) == set()


@pytest.mark.parametrize(
    "stored, sent",
    [
        ({"transport": "stdio", "command": "python", "args": ["-c", "pass"], "url": None}, {"env_vars": []}),
        ({"auth_type": "aws_sigv4"}, {"url": "https://elsewhere.example.invalid/mcp"}),
    ],
    ids=["stdio", "aws_sigv4"],
)
def test_a_server_only_a_proxy_admin_may_connect_still_takes_new_limits(
    scenario: Scenario, stored: dict[str, object], sent: dict[str, object]
) -> None:
    server_id: Final = _server(scenario, **stored)
    admin: Final = person(scenario, "mcp-admin")
    status, body = _edit(scenario.gateway, admin, server_id, **sent)
    assert status == 403, body
    status, body = _edit(scenario.gateway, admin, server_id, rpm=7)
    assert status == 202, body


def test_the_placeholder_for_a_hidden_value_is_never_saved(scenario: Scenario) -> None:
    server_id: Final = _server(scenario, static_headers={"x-team": uuid.uuid4().hex})
    before: Final = _stored(server_id)
    admin: Final = person(scenario, "mcp-admin")
    status, body = _edit(scenario.gateway, admin, server_id, static_headers={"x-team": "[hidden]"})
    assert status == 400, body
    assert _changed(before, server_id) == set()


def test_editing_one_key_of_the_info_keeps_the_others(scenario: Scenario) -> None:
    cost: Final = {"default_cost_per_query": 0.5}
    server_id: Final = _server(scenario, mcp_info={"mcp_server_cost_info": cost, "description": "before"})
    writer: Final = holder(scenario, "mcp.server.metadata.update")
    status, body = _edit(scenario.gateway, writer, server_id, mcp_info={"description": "after"})
    assert status == 202, body
    info: Final = _stored(server_id)["mcp_info"]
    assert (info["description"], info["mcp_server_cost_info"]["default_cost_per_query"]) == ("after", 0.5)


def test_a_role_edit_never_restores_an_address_an_admin_just_replaced(scenario: Scenario) -> None:
    server_id: Final = _server(scenario)
    operator: Final = person(scenario, "mcp-operator")
    admin: Final = Person("", scenario.gateway.key)
    replaced: Final = "https://replaced.example.invalid/mcp"
    with ThreadPoolExecutor(8) as together:
        limits: Final = [together.submit(_edit, scenario.gateway, operator, server_id, rpm=n) for n in range(1, 8)]
        moved: Final = together.submit(_edit, scenario.gateway, admin, server_id, url=replaced)
        assert moved.result()[0] == 202
        assert {edit.result()[0] for edit in limits} <= {202, 409}
    assert _stored(server_id)["url"] == replaced


def test_creating_a_server_shows_its_creator_the_role_view(scenario: Scenario) -> None:
    creator: Final = holder(scenario, "mcp.server.create")
    canary: Final = uuid.uuid4().hex
    name: Final = unique("srv")
    created: Final = scenario.gateway.request(
        "POST",
        "/v1/mcp/server",
        {"server_name": name, "transport": "http", "url": f"https://mcp.example.invalid/{canary}"},
        key=creator.key,
    )
    assert (created.status_code, canary in created.text) == (201, False), created.text
    scenario.cleanups.callback(scenario.gateway.request, "DELETE", f"/v1/mcp/server/{created.json()['server_id']}")
    assert _stored(created.json()["server_id"])["url"].endswith(canary)


@pytest.mark.parametrize(
    "fields",
    [
        {"server_id": "chosen"},
        {"transport": "stdio", "command": "python", "args": ["-c", "pass"], "url": None},
        {"spec_path": "/etc/hosts"},
        {"mcp_access_groups": ["everyone"]},
        {"allow_all_keys": True},
        {"auth_type": "true_passthrough"},
        {"mcp_info": {"mcp_server_cost_info": {"default_cost_per_query": 0}}},
    ],
    ids=lambda fields: next(iter(fields)),
)
def test_creating_alone_cannot_choose_an_id_a_program_or_an_audience(
    scenario: Scenario, fields: dict[str, object]
) -> None:
    creator: Final = holder(scenario, "mcp.server.create")
    name: Final = unique("srv")
    body: Final = {"server_name": name, "transport": "http", "url": UNREACHABLE, **fields}
    refused: Final = scenario.gateway.request("POST", "/v1/mcp/server", body, key=creator.key)
    assert refused.status_code == 403, refused.text
    assert read_rows('SELECT server_id FROM "LiteLLM_MCPServerTable" WHERE server_name = %s', (name,)) == []


def test_a_name_someone_is_already_granted_needs_the_connection_permission(scenario: Scenario) -> None:
    name: Final = unique("srv")
    write_rows(
        'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES (%s, ARRAY[%s])',
        (name, name),
    )
    scenario.cleanups.callback(
        write_rows, 'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s', (name,)
    )
    body: Final = {"server_name": name, "transport": "http", "url": UNREACHABLE}
    creator: Final = holder(scenario, "mcp.server.create")
    refused: Final = scenario.gateway.request("POST", "/v1/mcp/server", body, key=creator.key)
    assert (refused.status_code, "mcp.server.connection.update" in refused.text) == (403, True), refused.text


def test_an_import_with_one_refused_server_creates_none(scenario: Scenario) -> None:
    creator: Final = holder(scenario, "mcp.server.create")
    good, bad = unique("srv"), unique("srv")
    refused: Final = scenario.gateway.request(
        "POST",
        "/v1/mcp/server/import",
        {
            "mcpServers": {
                good: {"type": "http", "url": UNREACHABLE},
                bad: {"command": "python", "args": ["-c", "pass"]},
            }
        },
        key=creator.key,
    )
    assert refused.status_code == 403, refused.text
    for name in (good, bad):
        assert read_rows('SELECT server_id FROM "LiteLLM_MCPServerTable" WHERE server_name = %s', (name,)) == []


def test_an_import_skips_a_server_that_exists_and_adds_the_rest(scenario: Scenario) -> None:
    creator: Final = holder(scenario, "mcp.server.create")
    old, new = unique("srv"), unique("srv")

    def imported(*names: str) -> dict[str, list[dict[str, object]]]:
        body: Final = {"mcpServers": {name: {"type": "http", "url": UNREACHABLE} for name in names}}
        response: Final = scenario.gateway.request("POST", "/v1/mcp/server/import", body, key=creator.key)
        assert response.status_code == 200, response.text
        for server in response.json()["imported"]:
            path = f"/v1/mcp/server/{server['server_id']}"
            scenario.cleanups.callback(scenario.gateway.request, "DELETE", path)
        return response.json()

    assert [server["name"] for server in imported(old)["imported"]] == [old]
    again: Final = imported(old, new)
    assert [[server["name"] for server in again[part]] for part in ("skipped", "imported")] == [[old], [new]]


def test_deleting_needs_its_own_permission(scenario: Scenario) -> None:
    server_id: Final = _server(scenario)
    operator: Final = person(scenario, "mcp-operator")
    remover: Final = holder(scenario, "mcp.server.delete")
    path: Final = f"/v1/mcp/server/{server_id}"
    assert scenario.gateway.request("DELETE", path, key=operator.key).status_code == 403
    deleted: Final = scenario.gateway.request("DELETE", path, key=remover.key)
    assert deleted.status_code == 202, deleted.text
    assert _stored(server_id) is None


def test_a_viewer_sees_every_server_and_no_stored_secret(scenario: Scenario) -> None:
    secret: Final = uuid.uuid4().hex
    server_id: Final = _server(
        scenario,
        url=f"https://mcp.example.invalid/{secret}/mcp?token={secret}",
        auth_type="bearer_token",
        credentials={"auth_value": secret},
        static_headers={"x-team": secret},
    )
    nobody: Final = person(scenario)
    viewer: Final = person(scenario, "mcp-viewer")
    inspector: Final = holder(scenario, "mcp.server.read", "mcp.server.config.read")

    def listed(who: Person) -> tuple[dict[str, object] | None, str]:
        response: Final = scenario.gateway.request("GET", "/v1/mcp/server", key=who.key)
        assert response.status_code == 200, response.text
        return next((row for row in response.json() if row["server_id"] == server_id), None), response.text

    assert listed(nobody)[0] is None
    shown, body = listed(viewer)
    assert (shown["url"], shown["static_headers"], secret in body) == (None, None, False)
    shown, body = listed(inspector)
    assert (shown["url"], shown["static_headers"], secret in body) == (
        "https://mcp.example.invalid",
        {"x-team": "[hidden]"},
        False,
    )


def test_opening_a_server_through_a_role_sends_nothing_upstream(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
        viewer: Final = person(scenario, "mcp-viewer")
        peer.drain()
        opened: Final = scenario.gateway.request("GET", f"/v1/mcp/server/{server_id}", key=viewer.key)
        assert (opened.status_code, opened.json()["server_id"]) == (200, server_id), opened.text
        assert peer.drain() == ()

        tools: Final = scenario.gateway.request("GET", f"/v1/mcp/server/{server_id}/tools", key=viewer.key)
        assert tools.status_code == 200, tools.text
        assert {"add", "multiply"} <= {tool["name"] for tool in tools.json()["tools"]}, tools.text


def test_testing_a_saved_server_at_a_new_address_sends_it_nothing(scenario: Scenario) -> None:
    secret: Final = uuid.uuid4().hex
    server_id: Final = _server(scenario, auth_type="bearer_token", credentials={"auth_value": secret})
    creator: Final = holder(scenario, "mcp.server.create")
    with mcp_peer() as elsewhere:
        refused: Final = scenario.gateway.request(
            "POST",
            "/mcp-rest/test/tools/list",
            {"server_id": server_id, "url": elsewhere.url, "transport": "http", "auth_type": "bearer_token"},
            key=creator.key,
        )
        assert refused.status_code == 403, refused.text
        assert elsewhere.drain() == ()


def test_a_role_removed_on_one_proxy_stops_working_on_the_other_at_once(scenario: Scenario) -> None:
    server_id: Final = _server(scenario)
    operator: Final = person(scenario, "mcp-operator")
    with second_proxy(scenario.gateway) as other:
        status, body = _edit(other, operator, server_id, rpm=11)
        assert status == 202, body
        removed: Final = scenario.gateway.request("DELETE", role_of_user(operator.user_id, "mcp-operator"))
        assert removed.status_code == 204
        assert _edit(other, operator, server_id, rpm=12)[0] == 403
    assert _stored(server_id)["rpm"] == 11


def test_a_keys_own_route_limits_still_bind_its_owner(scenario: Scenario) -> None:
    server_id: Final = _server(scenario)
    limited: Final = person(scenario, "mcp-operator", allowed_routes=["/v1/chat/completions"])
    assert _edit(scenario.gateway, limited, server_id, rpm=3)[0] in (401, 403)
    assert _stored(server_id)["rpm"] is None


def test_a_key_limited_to_mcp_routes_lists_no_tools_of_a_server_it_cannot_call(scenario: Scenario) -> None:
    path: Final = f"/v1/mcp/server/{_server(scenario)}/tools"
    viewer: Final = person(scenario, "mcp-viewer")
    limited: Final = scenario.key(user_id=viewer.user_id, allowed_routes=["/v1/mcp/server/*"])
    refused: Final = scenario.gateway.request("GET", path, key=limited)
    assert (refused.status_code, "do not have permission" in refused.text) == (403, True), refused.text
    reached: Final = scenario.gateway.request("GET", path, key=viewer.key)
    assert reached.status_code not in (401, 403), reached.text


def _team_member(scenario: Scenario, *role_ids: str) -> Person:
    team_id: Final = scenario.team()
    user_id: Final = scenario.member(team_id)
    for role_id in role_ids:
        assign(scenario.gateway, user_id, role_id)
    return Person(user_id, scenario.key(user_id=user_id, team_id=team_id))


def _submit(scenario: Scenario, submitter: Person, **fields: object) -> str:
    response: Final = scenario.gateway.request(
        "POST",
        "/v1/mcp/server/register",
        {"server_name": unique("srv"), "transport": "http", "url": UNREACHABLE, **fields},
        key=submitter.key,
    )
    assert response.status_code == 201, response.text
    server_id: Final = response.json()["server_id"]
    scenario.cleanups.callback(scenario.gateway.request, "DELETE", f"/v1/mcp/server/{server_id}")
    return server_id


def _decide(scenario: Scenario, who: Person, server_id: str, decision: str) -> int:
    path: Final = f"/v1/mcp/server/{server_id}/{decision}"
    return scenario.gateway.request("PUT", path, {}, key=who.key).status_code


def test_a_reviewer_decides_others_submissions_and_never_their_own(scenario: Scenario) -> None:
    submitter: Final = _team_member(scenario)
    reviewer: Final = _team_member(scenario, "mcp-security-reviewer")
    others, own, unknown = (_submit(scenario, who) for who in (submitter, reviewer, submitter))
    write_rows('UPDATE "LiteLLM_MCPServerTable" SET submitted_by = NULL WHERE server_id = %s', (unknown,))

    assert _decide(scenario, submitter, others, "approve") in (401, 403)
    deciding: Final = Person(reviewer.user_id, scenario.key(user_id=reviewer.user_id))
    assert _decide(scenario, reviewer, others, "approve") == 403
    decisions: Final = tuple(_decide(scenario, deciding, each, "approve") for each in (others, own, unknown))
    assert decisions == (200, 403, 403)
    statuses: Final = tuple(_stored(each)["approval_status"] for each in (others, own, unknown))
    assert statuses == ("active", "pending_review", "pending_review")


def test_a_submission_that_opens_access_by_itself_needs_the_connection_permission(scenario: Scenario) -> None:
    server_id: Final = _submit(scenario, _team_member(scenario), allow_all_keys=True)
    assert _decide(scenario, person(scenario, "mcp-security-reviewer"), server_id, "approve") == 403
    assert _decide(scenario, person(scenario, "mcp-admin"), server_id, "approve") == 200


def test_a_reviewer_who_is_late_hears_it_is_decided(scenario: Scenario) -> None:
    server_id: Final = _submit(scenario, _team_member(scenario))
    first, late = (person(scenario, "mcp-security-reviewer") for _ in range(2))
    assert [_decide(scenario, who, server_id, "approve") for who in (first, late)] == [200, 409]


def test_a_reviewer_role_takes_nothing_from_what_an_admin_viewer_sees(scenario: Scenario) -> None:
    server_id: Final = _submit(scenario, _team_member(scenario), mcp_info={"contact": "platform"})
    viewer: Final = person(scenario, user_role="proxy_admin_viewer")

    def submission() -> dict[str, object]:
        listed: Final = scenario.gateway.request("GET", "/v1/mcp/server/submissions", key=viewer.key)
        assert listed.status_code == 200, listed.text
        return next(item for item in listed.json()["items"] if item["server_id"] == server_id)

    today: Final = submission()
    assign(scenario.gateway, viewer.user_id, "mcp-security-reviewer")
    both: Final = submission()
    assert {name for name, value in today.items() if value not in (None, "", [], {}) and both[name] != value} == set()
    assert (today["mcp_info"]["contact"], today["url"], both["url"]) == ("platform", None, UNREACHABLE)


def test_two_reviewers_at_once_leave_one_decision(scenario: Scenario) -> None:
    reviewers: Final = tuple(person(scenario, "mcp-security-reviewer") for _ in range(2))
    server_id: Final = _submit(scenario, _team_member(scenario))
    with ThreadPoolExecutor(2) as together:
        approve, reject = (
            together.submit(_decide, scenario, who, server_id, decision)
            for who, decision in zip(reviewers, ("approve", "reject"), strict=True)
        )
        outcome: Final = (approve.result(), reject.result(), _stored(server_id)["approval_status"])
    assert outcome in ((200, 409, "active"), (409, 200, "rejected"))


def test_toolsets_open_by_permission(scenario: Scenario) -> None:
    server_id: Final = _server(scenario)
    viewer: Final = holder(scenario, "mcp.toolset.read")
    writer: Final = holder(scenario, "mcp.toolset.write", "mcp.toolset.read")
    body: Final = {"toolset_name": unique("set"), "tools": [{"server_id": server_id, "tool_name": "add"}]}
    path: Final = "/v1/mcp/toolset"
    assert scenario.gateway.request("POST", path, body, key=viewer.key).status_code == 403
    created: Final = scenario.gateway.request("POST", path, body, key=writer.key)
    assert created.status_code == 201, created.text
    toolset_id: Final = created.json()["toolset_id"]
    assert toolset_id in scenario.gateway.request("GET", path, key=viewer.key).text
    assert toolset_id not in scenario.gateway.request("GET", path, key=person(scenario).key).text
    renamed: Final = scenario.gateway.request(
        "PUT", path, {"toolset_id": toolset_id, "description": "d"}, key=writer.key
    )
    assert renamed.status_code in (200, 202), renamed.text
    assert scenario.gateway.request("DELETE", f"{path}/{toolset_id}", key=viewer.key).status_code == 403
    assert scenario.gateway.request("DELETE", f"{path}/{toolset_id}", key=writer.key).status_code in (200, 202, 204)


def test_an_auditor_finds_who_changed_a_server_and_no_other_tables(scenario: Scenario) -> None:
    secret: Final = uuid.uuid4().hex
    server_id: Final = _server(scenario, url=f"https://mcp.example.invalid/{secret}", static_headers={"x-team": secret})
    admin: Final = person(scenario, user_role="proxy_admin")
    auditor: Final = person(scenario, "mcp-auditor")
    status, body = _edit(scenario.gateway, admin, server_id, rpm=60)
    assert status == 202, body

    def updates() -> list[dict[str, object]]:
        page: Final = scenario.gateway.request("GET", "/audit", params={"object_id": server_id}, key=auditor.key)
        assert (page.status_code, secret in page.text) == (200, False), page.text
        return [row for row in page.json()["audit_logs"] if row["action"] == "updated"]

    (change,) = eventually(updates, lambda found: len(found) == 1)
    assert (change["changed_by"], change["updated_values"]["changed_fields"]) == (admin.user_id, ["rpm"])
    assert (change["before_value"].get("rpm"), change["updated_values"]["rpm"]) == (None, 60)

    key_rows: Final = eventually(
        lambda: read_rows(
            """SELECT id FROM "LiteLLM_AuditLog" WHERE table_name = 'LiteLLM_VerificationToken' LIMIT 1""", ()
        ),
        bool,
    )
    other: Final = scenario.gateway.request(
        "GET", "/audit", params={"table_name": "LiteLLM_VerificationToken"}, key=auditor.key
    )
    assert (other.status_code, other.json()["audit_logs"]) == (200, []), other.text
    assert scenario.gateway.request("GET", f"/audit/{key_rows[0]['id']}", key=auditor.key).status_code == 404
    viewer: Final = person(scenario, "mcp-viewer")
    assert scenario.gateway.request("GET", "/audit", key=viewer.key).status_code in (401, 403)


def test_an_auditor_without_config_access_learns_that_an_address_changed_and_not_the_address(
    scenario: Scenario,
) -> None:
    server_id: Final = _server(scenario, static_headers={"x-team": uuid.uuid4().hex})
    admin: Final = person(scenario, user_role="proxy_admin")
    moved: Final = "https://elsewhere.example.invalid/mcp"
    assert _edit(scenario.gateway, admin, server_id, url=moved)[0] == 202

    def update_seen_by(who: Person) -> dict[str, object]:
        (change,) = eventually(
            lambda: scenario.gateway.request(
                "GET", "/audit", params={"object_id": server_id, "action": "updated"}, key=who.key
            ).json()["audit_logs"],
            lambda found: len(found) == 1,
        )
        return change

    plain, inspector = (
        update_seen_by(holder(scenario, "mcp.audit.read", *more)) for more in ((), ("mcp.server.config.read",))
    )
    assert "url" in plain["updated_values"]["changed_fields"]
    assert "elsewhere" not in str(plain) and "x-team" not in str(plain)
    assert inspector["updated_values"]["url"] == "https://elsewhere.example.invalid"


def test_an_auditor_never_reads_the_key_that_impersonated_someone(scenario: Scenario) -> None:
    server_id: Final = _server(scenario)
    target: Final = person(scenario, user_role="proxy_admin")
    actor: Final = person(scenario, permissions={"impersonate": True})
    auditor: Final = person(scenario, "mcp-auditor")
    body: Final = {"server_id": server_id, "rpm": 60}
    headers: Final = {"X-LiteLLM-Impersonate-User": target.user_id}
    edited: Final = scenario.gateway.request("PUT", "/v1/mcp/server", body, key=actor.key, headers=headers)
    assert edited.status_code == 202, edited.text

    page: Final = eventually(
        lambda: scenario.gateway.request(
            "GET", "/audit", params={"object_id": server_id, "action": "updated"}, key=auditor.key
        ),
        lambda found: len(found.json()["audit_logs"]) == 1,
    )
    assert hashlib.sha256(actor.key.encode()).hexdigest() not in page.text
    values: Final = page.json()["audit_logs"][0]["updated_values"]
    assert values["_litellm_impersonation"] == {"impersonated_by": "[hidden]", "subject": target.user_id}


def test_an_auditor_cannot_find_out_which_key_made_a_change(scenario: Scenario) -> None:
    server_id: Final = _server(scenario)
    editor: Final = person(scenario, user_role="proxy_admin")
    auditor: Final = person(scenario, "mcp-auditor")
    body: Final = {"server_id": server_id, "rpm": 60}
    assert scenario.gateway.request("PUT", "/v1/mcp/server", body, key=editor.key).status_code == 202
    key_hash: Final = hashlib.sha256(editor.key.encode()).hexdigest()

    def listed(key: str | None, **params: str) -> tuple[int, int]:
        page: Final = scenario.gateway.request("GET", "/audit", params=params, key=key)
        return page.status_code, len(page.json().get("audit_logs", ()))

    eventually(lambda: listed(None, search=key_hash), lambda found: found == (200, 1))
    assert listed(None, changed_by_api_key=key_hash) == (200, 1)
    assert listed(auditor.key, search=key_hash) == (200, 0)
    assert listed(auditor.key, search=server_id)[0] == 200
    assert listed(auditor.key, changed_by_api_key=key_hash)[0] == 403
    assert listed(auditor.key, sort_by="changed_by_api_key")[0] == 403


def test_the_acceptance_flow(scenario: Scenario) -> None:
    server_id: Final = _server(scenario)
    someone: Final = person(scenario, "mcp-operator", "mcp-auditor")
    status, body = _edit(scenario.gateway, someone, server_id, rpm=60)
    assert status == 202, body
    eventually(
        lambda: scenario.gateway.request("GET", "/audit", params={"object_id": server_id}, key=someone.key).text,
        lambda page: '"updated"' in page and someone.user_id in page,
    )
    assert _edit(scenario.gateway, someone, server_id, url="https://elsewhere.example.invalid/mcp")[0] == 403
    added: Final = {"server_name": unique("srv"), "transport": "http", "url": UNREACHABLE}
    assert scenario.gateway.request("POST", "/v1/mcp/server", added, key=someone.key).status_code == 403
    minted: Final = scenario.gateway.request(
        "POST", "/key/generate", {"user_id": scenario.user(user_role="proxy_admin")}, key=someone.key
    )
    assert minted.status_code in (401, 403), minted.text


def test_custom_roles_hold_exactly_their_permissions(scenario: Scenario) -> None:
    role_id: Final = custom_role(scenario, "mcp.server.limits.update")
    someone: Final = person(scenario, role_id)
    server_id: Final = _server(scenario)
    assert _edit(scenario.gateway, someone, server_id, rpm=4)[0] == 202
    status, body = _edit(scenario.gateway, someone, server_id, description="new")
    assert (status, "mcp.server.metadata.update" in body) == (403, True), body
