import asyncio
from typing import Final

import httpx2 as httpx
import pytest
from starlette.requests import Request
from starlette.types import Message, Scope

from litellm.proxy.control_plane.auth.rbac import (
    EDITOR_ROLE,
    USAGE_VIEWER_ROLE,
    VIEWER_ROLE,
    build_principal,
)
from litellm.proxy.control_plane.common.exceptions import ControlPlaneException
from litellm.proxy.control_plane.container import build_container
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient, RetryPolicy
from litellm.proxy.control_plane.dataplanes.credentials import Caller
from litellm.proxy.control_plane.dataplanes.dependencies import get_dataplane_client
from litellm.proxy.control_plane.proxy.router import _forward
from litellm.proxy.control_plane.settings import ControlPlaneSettings
from tests.unit.proxy.control_plane.support import (
    DATAPLANES,
    MASTER_KEY,
    RoutedTransport,
    no_exchange,
    response,
    rig,
)

EU = "https://eu.test"


def test_get_is_forwarded_as_the_caller_with_query_and_the_dataplane_status_comes_back() -> None:
    client, transport, minter = rig({f"{EU}/key/list": [response(200, {"keys": ["k1"], "total_count": 1})]})
    reply: Final = client.get("/api/v1/dataplanes/eu/proxy/key/list?page=2&size=5", headers=minter.headers("eu"))
    assert (reply.status_code, reply.json()) == (200, {"keys": ["k1"], "total_count": 1})
    assert reply.headers["X-LiteLLM-Dataplane"] == "eu"
    url, params, headers = transport.calls[0]
    assert (url, params) == (f"{EU}/key/list", (("page", "2"), ("size", "5")))
    assert headers is not None and headers["X-LiteLLM-Impersonate-User"] == "alice"


def test_get_with_a_trailing_slash_reaches_the_dataplane_without_it() -> None:
    client, transport, minter = rig({f"{EU}/key/list": [response(200, {"keys": ["k1"], "total_count": 1})]})

    reply: Final = client.get("/api/v1/dataplanes/eu/proxy/key/list/", headers=minter.headers("eu"))

    assert (reply.status_code, reply.json()) == (200, {"keys": ["k1"], "total_count": 1})
    assert transport.calls[0][0] == f"{EU}/key/list"


@pytest.mark.parametrize(
    "path",
    (
        "/get/default_team_settings",
        "/project/list",
        "/project/info",
        "/v1/agents",
        "/v1/agents/example",
        "/v1/agents/example/identity",
        "/v1/agents/identity/providers",
        "/v1/agents/identity/providers/okta",
        "/public/agents/fields",
        "/v1/mcp/toolset",
        "/v1/mcp/access_groups",
        "/v1/access_group",
        "/v1/access_group/example",
    ),
)
def test_dashboard_management_reads_require_read_scope_and_forward(path: str) -> None:
    client, transport, minter = rig({f"{EU}{path}": [response(200, [])]})
    url: Final = f"/api/v1/dataplanes/eu/proxy{path}"
    assert client.get(url, headers=minter.headers("eu", role=USAGE_VIEWER_ROLE)).status_code == 403
    result: Final = client.get(url, headers=minter.headers("eu", role=VIEWER_ROLE))
    assert (result.status_code, result.json()) == (200, [])
    assert result.headers["X-LiteLLM-Dataplane"] == "eu"
    assert [call[0] for call in transport.calls] == [f"{EU}{path}"]


@pytest.mark.parametrize(
    ("method", "path"),
    (
        ("POST", "/project/new"),
        ("POST", "/project/update"),
        ("POST", "/auto_router/availability"),
        ("POST", "/auto_router/validate_complexity_router_config"),
        ("POST", "/v1/agents"),
        ("PATCH", "/v1/agents/example"),
        ("DELETE", "/v1/agents/example"),
        ("POST", "/v1/agents/example/kill_switch"),
        ("POST", "/v1/access_group"),
        ("PUT", "/v1/access_group/example"),
        ("DELETE", "/v1/access_group/example"),
        ("POST", "/v1/mcp/server/install"),
    ),
)
def test_dashboard_management_writes_require_write_scope_and_forward(method: str, path: str) -> None:
    client, transport, minter = rig({f"{EU}{path}": [response(200, {})]})
    url: Final = f"/api/v1/dataplanes/eu/proxy{path}"
    assert client.request(method, url, headers=minter.headers("eu", role=VIEWER_ROLE)).status_code == 403
    result: Final = client.request(method, url, headers=minter.headers("eu", role=EDITOR_ROLE))
    assert (result.status_code, result.json()) == (200, {})
    assert result.headers["X-LiteLLM-Dataplane"] == "eu"
    assert [call[0] for call in transport.calls] == [f"{EU}{path}"]


@pytest.mark.parametrize(
    ("method", "path"),
    (
        ("POST", "/get/default_team_settings"),
        ("POST", "/v1/mcp/toolset"),
        ("DELETE", "/v1/mcp/toolset/example"),
        ("POST", "/v1/mcp/access_groups"),
        ("GET", "/v1/agents/example/unrelated"),
        ("POST", "/v1/agents/make_public"),
        ("GET", "/mcp-rest/tools/list"),
    ),
)
def test_dashboard_management_does_not_enable_other_operations(method: str, path: str) -> None:
    client, transport, minter = rig({})
    result: Final = client.request(method, f"/api/v1/dataplanes/eu/proxy{path}", headers=minter.headers("eu"))
    assert result.status_code == 403
    assert not transport.calls


@pytest.mark.parametrize(
    ("path", "catalog"),
    [
        ("/public/providers/fields", [{"provider": "openai", "provider_display_name": "OpenAI"}]),
        ("/public/litellm_model_cost_map?catalog_only=true", {"gpt-4o": {"litellm_provider": "openai"}}),
    ],
)
def test_model_catalog_can_be_read_but_cannot_be_written_through_the_dataplane(path: str, catalog: object) -> None:
    route, _, query = path.partition("?")
    client, transport, minter = rig({f"{EU}{route}": [response(200, catalog)]})
    proxy_path: Final = f"/api/v1/dataplanes/eu/proxy{path}"

    read: Final = client.get(proxy_path, headers=minter.headers("eu", role=VIEWER_ROLE))
    write: Final = client.post(proxy_path, headers=minter.headers("eu", role=EDITOR_ROLE))

    assert (read.status_code, read.json()) == (200, catalog)
    assert read.headers["X-LiteLLM-Dataplane"] == "eu"
    assert write.status_code == 403
    expected_query: Final = (("catalog_only", "true"),) if query else ()
    assert [(url, params) for url, params, _ in transport.calls] == [(f"{EU}{route}", expected_query)]


def test_oversized_dataplane_response_is_a_control_plane_bad_gateway() -> None:
    client, transport, minter = rig({f"{EU}/key/list": [response(200, {"oversized": "body"})]})
    client.app.dependency_overrides[get_dataplane_client] = lambda: DataplaneClient(
        transport, timeout_seconds=1, max_response_bytes=4, retry=RetryPolicy(attempts=1)
    )

    reply: Final = client.get("/api/v1/dataplanes/eu/proxy/key/list", headers=minter.headers("eu"))

    assert reply.status_code == 502
    assert reply.json()["type"].endswith("dataplane-response-too-large")


def test_scope_denied_passthrough_reads_and_writes_are_audited() -> None:
    client, transport, minter = rig({})
    headers: Final = minter.headers("eu", role=USAGE_VIEWER_ROLE)

    read: Final = client.get("/api/v1/dataplanes/eu/proxy/key/sk-live-secret/info", headers=headers)
    write: Final = client.post("/api/v1/dataplanes/eu/proxy/key/sk-live-secret/regenerate", headers=headers)

    assert (read.status_code, write.status_code) == (403, 403)
    assert transport.calls == []
    trail: Final = client.get("/api/v1/audit", headers=minter.headers(role="admin")).json()["items"]
    assert {
        (event["actor"], event["dataplane_id"], event["method"], event["path"], event["decision"]) for event in trail
    } == {
        ("alice", "eu", "GET", "/key/sk-[redacted]", "denied"),
        ("alice", "eu", "POST", "/key/sk-[redacted]/regenerate", "denied"),
    }
    assert {event["detail"] for event in trail} == {"missing scope: proxy:read", "missing scope: proxy:write"}


def test_get_preserves_repeated_query_parameters_in_order() -> None:
    client, transport, minter = rig({f"{EU}/key/list": [response(200, {})]})
    reply: Final = client.get(
        "/api/v1/dataplanes/eu/proxy/key/list?team_id=first&team_id=second",
        headers=minter.headers("eu"),
    )
    assert reply.status_code == 200
    assert transport.calls[0][1] == (("team_id", "first"), ("team_id", "second"))


def test_writes_need_proxy_write_go_out_once_and_are_audited() -> None:
    client, transport, minter = rig(
        {
            f"{EU}/key/generate": [response(200, {"key": "sk-new", "token_id": "t1"})],
            f"{EU}/team/update": [httpx.ReadTimeout("slow")],
            f"{EU}/key/delete": [response(400, {"error": {"message": "no such key"}})],
        }
    )
    viewer: Final = minter.headers("eu", role=VIEWER_ROLE)
    editor: Final = minter.headers("eu", role=EDITOR_ROLE)
    denied: Final = client.post("/api/v1/dataplanes/eu/proxy/key/generate", json={"key_alias": "x"}, headers=viewer)
    assert denied.status_code == 403 and "proxy:write" in denied.json()["detail"]
    created: Final = client.post("/api/v1/dataplanes/eu/proxy/key/generate", json={"key_alias": "x"}, headers=editor)
    assert (created.status_code, created.json()["token_id"]) == (200, "t1")
    assert transport.writes == [("POST", f"{EU}/key/generate", {"key_alias": "x"})]
    forwarded_headers: Final = transport.calls[0][2]
    assert forwarded_headers is not None and forwarded_headers["X-LiteLLM-Impersonate-User"] == "alice"
    timed_out: Final = client.post("/api/v1/dataplanes/eu/proxy/team/update", json={"team_id": "t"}, headers=editor)
    assert timed_out.status_code == 502 and "1 attempt" in timed_out.json()["detail"]
    failed: Final = client.post("/api/v1/dataplanes/eu/proxy/key/delete", json={"keys": ["k"]}, headers=editor)
    assert (failed.status_code, failed.json()) == (400, {"error": {"message": "no such key"}})
    trail: Final = client.get("/api/v1/audit?dataplane=eu", headers=minter.headers(role="admin")).json()["items"]
    assert [(e["method"], e["path"], e["decision"], e["status"]) for e in trail] == [
        ("POST", "/key/delete", "allowed", 400),
        ("POST", "/team/update", "unreachable", None),
        ("POST", "/key/generate", "allowed", 200),
        ("POST", "/key/generate", "denied", 403),
    ]
    assert trail[2]["actor"] == "alice" and trail[2]["credential"] == "service_token"


def test_passthrough_write_accepts_a_200_kilobyte_body() -> None:
    client, transport, minter = rig({f"{EU}/key/generate": [response(200, {"accepted": True})]})
    payload: Final = {"key_alias": "x" * (200 * 1024)}

    reply: Final = client.post(
        "/api/v1/dataplanes/eu/proxy/key/generate",
        json=payload,
        headers=minter.headers("eu", role=EDITOR_ROLE),
    )

    assert (reply.status_code, reply.json()) == (200, {"accepted": True})
    assert transport.writes == [("POST", f"{EU}/key/generate", payload)]


_SWITCHED_CALLS: Final = (
    ("GET", "/v1/change_requests"),
    ("POST", "/v1/change_requests"),
    ("POST", "/v1/agents/agent-1/rollback"),
)


@pytest.mark.parametrize(("method", "path"), _SWITCHED_CALLS)
@pytest.mark.parametrize(
    "settings",
    (
        response(200, {"change_requests_own_route_only": False}),
        # A dataplane from before the switch was reported leaves the field out.
        response(200, {"values": {}}),
        # One that has the feature on but would hand a call to a pass-through once it is off reports only this.
        response(200, {"enable_change_requests": True}),
        response(200, {"change_requests_own_route_only": "true"}),
        response(200, ["change_requests_own_route_only"]),
        response(404, {"change_requests_own_route_only": True}),
        httpx.ConnectError("down"),
    ),
)
def test_a_change_request_call_is_403_and_never_reaches_a_dataplane_that_does_not_report_the_switch_on(
    method: str, path: str, settings: httpx.Response | Exception
) -> None:
    # While the switch is off the dataplane hands these paths to a customer's pass-through.
    client, transport, minter = rig({f"{EU}/get/ui_settings": [settings] * 3, f"{EU}{path}": [response(200, {})]})

    result: Final = client.request(
        method, f"/api/v1/dataplanes/eu/proxy{path}", headers=minter.headers("eu", role=EDITOR_ROLE)
    )

    assert result.status_code == 403 and "serves no route" in result.json()["detail"]
    assert {call[0] for call in transport.calls} == {f"{EU}/get/ui_settings"}
    assert transport.writes == []
    trail: Final = client.get("/api/v1/audit?dataplane=eu", headers=minter.headers(role="admin")).json()["items"]
    assert [(e["path"], e["decision"]) for e in trail] == [(path, "denied")]


@pytest.mark.parametrize(("method", "path"), _SWITCHED_CALLS)
def test_a_change_request_call_is_forwarded_to_a_dataplane_that_reports_the_switch_on(method: str, path: str) -> None:
    client, transport, minter = rig(
        {
            f"{EU}/get/ui_settings": [response(200, {"change_requests_own_route_only": True})],
            f"{EU}{path}": [response(200, {"items": []})],
        }
    )

    result: Final = client.request(
        method, f"/api/v1/dataplanes/eu/proxy{path}", headers=minter.headers("eu", role=EDITOR_ROLE)
    )

    assert (result.status_code, result.json()) == (200, {"items": []})
    assert [call[0] for call in transport.calls] == [f"{EU}/get/ui_settings", f"{EU}{path}"]
    # The switch can turn off after it was read, and then the dataplane must refuse rather than hand over the path.
    forwarded_headers: Final = transport.calls[1][2]
    assert forwarded_headers is not None and forwarded_headers["x-litellm-own-route-only"] == "true"


@pytest.mark.parametrize(("reported", "status"), [(True, 200), (False, 403), ("true", 403), (None, 403)])
def test_a_roles_call_is_forwarded_only_to_a_dataplane_that_reports_roles_on(reported: object, status: int) -> None:
    path: Final = "/management/v1/users/me/permissions"
    client, transport, minter = rig(
        {
            f"{EU}/get/ui_settings": [response(200, {"enable_custom_roles": reported})] * 3,
            f"{EU}{path}": [response(200, {})],
        }
    )

    result: Final = client.get(f"/api/v1/dataplanes/eu/proxy{path}", headers=minter.headers("eu", role=EDITOR_ROLE))

    assert result.status_code == status
    assert [call[0] for call in transport.calls][-1] == (f"{EU}{path}" if status == 200 else f"{EU}/get/ui_settings")


def test_a_route_without_a_switch_is_forwarded_without_the_own_route_only_header() -> None:
    client, transport, minter = rig({f"{EU}/key/list": [response(200, {"keys": []})]})

    assert client.get("/api/v1/dataplanes/eu/proxy/key/list", headers=minter.headers("eu")).status_code == 200
    forwarded_headers: Final = transport.calls[0][2]
    assert forwarded_headers is not None and "x-litellm-own-route-only" not in forwarded_headers


def test_denied_paths_are_403_audited_and_never_reach_the_dataplane() -> None:
    client, transport, minter = rig({})
    blocked: Final = client.post(
        "/api/v1/dataplanes/eu/proxy/v1/chat/completions",
        content=b"[",
        headers={**minter.headers(role=EDITOR_ROLE), "Content-Type": "application/json"},
    )
    assert blocked.status_code == 403 and "inference" in blocked.json()["detail"]
    assert transport.calls == []
    trail: Final = client.get("/api/v1/audit?dataplane=eu", headers=minter.headers(role="admin")).json()["items"]
    assert [(e["path"], e["decision"]) for e in trail] == [("/v1/chat/completions", "denied")]


def test_a_non_object_body_is_400_and_unbound_dataplane_is_403() -> None:
    client, _, minter = rig({})
    bad: Final = client.post(
        "/api/v1/dataplanes/eu/proxy/key/generate",
        content=b"[1,2]",
        headers={**minter.headers(role=EDITOR_ROLE), "Content-Type": "application/json"},
    )
    assert bad.status_code == 400
    unbound: Final = client.get("/api/v1/dataplanes/us/proxy/key/list", headers=minter.headers("eu"))
    assert unbound.status_code == 403
    trail: Final = client.get("/api/v1/audit", headers=minter.headers(role="admin")).json()["items"]
    assert [(event["method"], event["path"], event["decision"], event["status"]) for event in trail] == [
        ("GET", "/key/list", "denied", 403),
        ("POST", "/key/generate", "denied", 400),
    ]


def test_audit_read_needs_its_scope_and_filters_by_actor() -> None:
    client, _, minter = rig({f"{EU}/key/list": [response(200, {})]})
    client.get("/api/v1/dataplanes/eu/proxy/key/list", headers=minter.headers("eu"))
    assert client.get("/api/v1/audit", headers=minter.headers(role=EDITOR_ROLE)).status_code == 403
    assert client.get("/api/v1/audit?actor=bob", headers=minter.headers(role="admin")).json()["items"] == []
    assert (
        len(client.get("/api/v1/audit?actor=alice&dataplane=eu", headers=minter.headers(role="admin")).json()["items"])
        == 1
    )


def test_audit_reads_are_clamped_to_the_callers_dataplane_binding() -> None:
    client, _, minter = rig({f"{EU}/key/list": [response(200, {})], "https://us.test/key/list": [response(200, {})]})
    client.get("/api/v1/dataplanes/eu/proxy/key/list", headers=minter.headers("eu"))
    client.get("/api/v1/dataplanes/us/proxy/key/list", headers=minter.headers("us"))
    eu_auditor: Final = minter.headers("eu", role="admin")
    unfiltered: Final = client.get("/api/v1/audit", headers=eu_auditor).json()["items"]
    assert [e["dataplane_id"] for e in unfiltered] == ["eu"]
    assert client.get("/api/v1/audit?dataplane=us", headers=eu_auditor).status_code == 403
    assert len(client.get("/api/v1/audit?dataplane=eu", headers=eu_auditor).json()["items"]) == 1
    fleet: Final = client.get("/api/v1/audit", headers=minter.headers(role="admin")).json()["items"]
    assert sorted(e["dataplane_id"] for e in fleet) == ["eu", "us"]


def test_a_redirecting_dataplane_is_a_502_and_the_redirect_is_never_followed() -> None:
    client, transport, minter = rig(
        {f"{EU}/v1/mcp/server": [httpx.Response(302, headers={"Location": "http://127.0.0.1:9/"})]}
    )
    reply: Final = client.get("/api/v1/dataplanes/eu/proxy/v1/mcp/server", headers=minter.headers("eu"))
    assert reply.status_code == 502 and "redirect" in reply.json()["detail"]
    assert [url for url, _, _ in transport.calls] == [f"{EU}/v1/mcp/server"]
    trail: Final = client.get("/api/v1/audit", headers=minter.headers(role="admin")).json()["items"]
    assert (trail[0]["decision"], trail[0]["status"]) == ("denied", 302)


def test_key_bearing_paths_are_redacted_in_the_audit_trail() -> None:
    client, _, minter = rig({f"{EU}/key/sk-live-123/reset_spend": [response(200, {})]})
    assert (
        client.post(
            "/api/v1/dataplanes/eu/proxy/key/sk-live-123/reset_spend",
            json={},
            headers=minter.headers("eu", role=EDITOR_ROLE),
        ).status_code
        == 200
    )
    trail: Final = client.get("/api/v1/audit", headers=minter.headers(role="admin")).json()["items"]
    assert trail[0]["path"] == "/key/sk-[redacted]/reset_spend"


def test_a_denied_key_bearing_path_is_redacted_in_the_403_too() -> None:
    client, _, minter = rig({})
    denied: Final = client.get("/api/v1/dataplanes/eu/proxy/key/sk-live-123/x%25y", headers=minter.headers("eu"))
    assert denied.status_code == 403 and "sk-live-123" not in denied.text and "sk-[redacted]" in denied.text


def test_non_json_management_replies_preserve_the_body_and_headers() -> None:
    content: Final = b"user_id,email\nu1,user@example.com\n"
    reply: Final = httpx.Response(
        200,
        content=content,
        headers={
            "Content-Type": "text/csv; charset=utf-8",
            "Content-Disposition": 'attachment; filename="users.csv"',
            "Cache-Control": "private, max-age=0",
        },
        request=httpx.Request("GET", f"{EU}/user/list"),
    )
    client, _, minter = rig({f"{EU}/user/list": [reply]})

    response: Final = client.get("/api/v1/dataplanes/eu/proxy/user/list", headers=minter.headers("eu"))

    assert response.status_code == 200
    assert response.content == content
    assert response.headers["content-type"] == "text/csv; charset=utf-8"
    assert response.headers["content-disposition"] == 'attachment; filename="users.csv"'
    assert response.headers["cache-control"] == "private, max-age=0"
    assert response.headers["X-LiteLLM-Dataplane"] == "eu"


def test_empty_management_replies_without_content_type_preserve_status_and_headers() -> None:
    reply: Final = httpx.Response(
        202,
        content=b"",
        headers={"Cache-Control": "private, max-age=0"},
        request=httpx.Request("GET", f"{EU}/user/list"),
    )
    client, _, minter = rig({f"{EU}/user/list": [reply]})

    response: Final = client.get("/api/v1/dataplanes/eu/proxy/user/list", headers=minter.headers("eu"))

    assert (response.status_code, response.content) == (202, b"")
    assert response.headers["cache-control"] == "private, max-age=0"
    assert response.headers["X-LiteLLM-Dataplane"] == "eu"


def test_empty_json_management_reply_preserves_empty_body_and_content_type() -> None:
    reply: Final = httpx.Response(
        200,
        content=b"",
        headers={"Content-Type": "application/json"},
        request=httpx.Request("GET", f"{EU}/user/list"),
    )
    client, _, minter = rig({f"{EU}/user/list": [reply]})

    response: Final = client.get("/api/v1/dataplanes/eu/proxy/user/list", headers=minter.headers("eu"))

    assert (response.status_code, response.content, response.headers["content-type"]) == (
        200,
        b"",
        "application/json",
    )


def test_invalid_json_management_reply_preserves_exact_body_and_content_type() -> None:
    content: Final = b'{"invalid":'
    reply: Final = httpx.Response(
        200,
        content=content,
        headers={"Content-Type": "application/json"},
        request=httpx.Request("GET", f"{EU}/user/list"),
    )
    client, _, minter = rig({f"{EU}/user/list": [reply]})

    response: Final = client.get("/api/v1/dataplanes/eu/proxy/user/list", headers=minter.headers("eu"))

    assert (response.status_code, response.content, response.headers["content-type"]) == (
        200,
        content,
        "application/json",
    )


def test_json_management_replies_forward_cache_control() -> None:
    reply: Final = httpx.Response(
        200,
        json={"users": []},
        headers={"Cache-Control": "private, max-age=0"},
        request=httpx.Request("GET", f"{EU}/user/list"),
    )
    client, _, minter = rig({f"{EU}/user/list": [reply]})

    response: Final = client.get("/api/v1/dataplanes/eu/proxy/user/list", headers=minter.headers("eu"))

    assert response.json() == {"users": []}
    assert response.headers["cache-control"] == "private, max-age=0"


def test_json_management_replies_forward_content_disposition() -> None:
    reply: Final = httpx.Response(
        200,
        json={"users": []},
        headers={"Content-Disposition": 'attachment; filename="users.json"'},
        request=httpx.Request("GET", f"{EU}/user/list"),
    )
    client, _, minter = rig({f"{EU}/user/list": [reply]})

    response: Final = client.get("/api/v1/dataplanes/eu/proxy/user/list", headers=minter.headers("eu"))

    assert response.json() == {"users": []}
    assert response.headers["content-disposition"] == 'attachment; filename="users.json"'


def test_head_is_forwarded_as_a_read_and_returns_no_body() -> None:
    reply: Final = httpx.Response(200, request=httpx.Request("HEAD", f"{EU}/key/list"))
    client, transport, minter = rig({f"{EU}/key/list": [reply]})

    response: Final = client.head("/api/v1/dataplanes/eu/proxy/key/list", headers=minter.headers("eu"))

    assert (response.status_code, response.content) == (200, b"")
    assert transport.writes == []
    trail: Final = client.get("/api/v1/audit", headers=minter.headers(role="admin")).json()["items"]
    assert (trail[0]["method"], trail[0]["decision"]) == ("HEAD", "allowed")


def test_guardrail_apply_is_denied_even_under_a_management_prefix() -> None:
    client, transport, minter = rig({})

    reply: Final = client.post(
        "/api/v1/dataplanes/eu/proxy/guardrails/apply_guardrail",
        json={},
        headers=minter.headers("eu", role=EDITOR_ROLE),
    )

    assert reply.status_code == 403 and "guardrail apply" in reply.json()["detail"]
    assert transport.calls == []


@pytest.mark.asyncio
async def test_pending_request_body_does_not_hold_a_strict_audit_reservation() -> None:
    settings: Final = ControlPlaneSettings.model_validate(
        {
            "LITELLM_MASTER_KEY": MASTER_KEY,
            "dataplanes": DATAPLANES,
            "audit_queue_size": 2,
            "audit_strict": True,
        }
    )
    transport: Final = RoutedTransport({f"{EU}/key/generate": iter([response(200, {"token_id": "t1"})])})
    container: Final = build_container(settings, transport=transport, exchanger=no_exchange)
    principal: Final = build_principal(
        container.policy,
        "alice",
        "alice@x.test",
        frozenset({EDITOR_ROLE}),
        None,
        frozenset({"eu"}),
        "session",
    )
    caller: Final = Caller(principal, "session-token")
    dataplane: Final = container.registry.get("eu")
    assert dataplane is not None
    body_started: Final = asyncio.Event()
    release_body: Final = asyncio.Event()

    async def receive() -> Message:
        body_started.set()
        await release_body.wait()
        return {"type": "http.request", "body": b'{"key_alias":"x"}', "more_body": False}

    scope: Final[Scope] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/key/generate",
        "raw_path": b"/key/generate",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("testclient", 123),
        "server": ("testserver", 80),
    }
    request: Final = Request(scope, receive)
    write: Final = asyncio.create_task(
        _forward(
            request,
            "key/generate",
            principal,
            dataplane,
            caller,
            container.dataplane_client,
            container.audit_log,
        )
    )
    await body_started.wait()
    await asyncio.sleep(0)
    try:
        first: Final = container.audit_log.reserve()
        second: Final = container.audit_log.reserve()
        assert first is not None and second is not None
        first.release()
        second.release()
    finally:
        release_body.set()
        reply: Final = await write
    assert reply.status_code == 200
    assert [(event.path, event.decision) for event in container.audit_log.recent(1)] == [("/key/generate", "allowed")]


@pytest.mark.asyncio
async def test_malformed_write_body_uses_its_strict_audit_reservation() -> None:
    settings: Final = ControlPlaneSettings.model_validate(
        {
            "LITELLM_MASTER_KEY": MASTER_KEY,
            "dataplanes": DATAPLANES,
            "audit_queue_size": 2,
            "audit_strict": True,
        }
    )
    transport: Final = RoutedTransport({})
    container: Final = build_container(settings, transport=transport, exchanger=no_exchange)
    principal: Final = build_principal(
        container.policy,
        "alice",
        "alice@x.test",
        frozenset({EDITOR_ROLE}),
        None,
        frozenset({"eu"}),
        "session",
    )
    dataplane: Final = container.registry.get("eu")
    assert dataplane is not None

    async def receive() -> Message:
        return {"type": "http.request", "body": b"[", "more_body": False}

    scope: Final[Scope] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/key/generate",
        "raw_path": b"/key/generate",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("testclient", 123),
        "server": ("testserver", 80),
    }
    request: Final = Request(scope, receive)

    with pytest.raises(ControlPlaneException) as raised:
        await _forward(
            request,
            "key/generate",
            principal,
            dataplane,
            Caller(principal, "session-token"),
            container.dataplane_client,
            container.audit_log,
        )

    assert raised.value.body.status == 400
    assert container.audit_log.pipeline.workers[0].queue.qsize() == 1
    assert container.audit_log.pipeline.workers[0].queue.get_nowait().event.path == "/key/generate"


@pytest.mark.asyncio
async def test_denied_path_precedes_a_full_strict_audit_reservation() -> None:
    settings: Final = ControlPlaneSettings.model_validate(
        {
            "LITELLM_MASTER_KEY": MASTER_KEY,
            "dataplanes": DATAPLANES,
            "audit_queue_size": 2,
            "audit_strict": True,
        }
    )
    container: Final = build_container(settings, transport=RoutedTransport({}), exchanger=no_exchange)
    principal: Final = build_principal(
        container.policy,
        "alice",
        "alice@x.test",
        frozenset({EDITOR_ROLE}),
        None,
        frozenset({"eu"}),
        "session",
    )
    dataplane: Final = container.registry.get("eu")
    assert dataplane is not None
    container.audit_log.record("alice", None, "eu", "POST", "/occupied", "allowed", 200)
    container.audit_log.record("alice", None, "eu", "POST", "/occupied", "allowed", 200)
    assert container.audit_log.pipeline.workers[0].queue.full()

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    scope: Final[Scope] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/mcp/server/oauth/id/register",
        "raw_path": b"/v1/mcp/server/oauth/id/register",
        "query_string": b"",
        "headers": [],
        "client": ("testclient", 123),
        "server": ("testserver", 80),
    }

    with pytest.raises(ControlPlaneException) as raised:
        await _forward(
            Request(scope, receive),
            "v1/mcp/server/oauth/id/register",
            principal,
            dataplane,
            Caller(principal, "session-token"),
            container.dataplane_client,
            container.audit_log,
        )

    assert raised.value.body.status == 403
    assert [(event.path, event.decision) for event in container.audit_log.recent(1)] == [
        ("/v1/mcp/server/oauth/id/register", "denied")
    ]
