import hashlib
import uuid
from typing import Final

from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import read_rows
from integration._support.roles import Person, holder, person, unique

UNREACHABLE: Final = "https://mcp.example.invalid/mcp"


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


def _edit(gateway: Gateway, who: Person, server_id: str, **fields: object) -> tuple[int, str]:
    response: Final = gateway.request("PUT", "/v1/mcp/server", {"server_id": server_id, **fields}, key=who.key)
    return response.status_code, response.text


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
