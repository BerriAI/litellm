import json

import httpx
import pytest
from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import Receive, Scope, Send

import litellm
from litellm.proxy.auth.connected_app_admission import (
    ConnectedAppBoundary,
    ConnectedRoute,
    admit_connected_request,
    connected_admission_error,
    connected_route,
    is_connected_attempt,
)
from litellm.proxy.auth.connected_app_oauth import resource_error
from litellm.proxy.db.connected_app_tokens import InvalidGrant


def _request(method, path, *headers, root_path=""):
    return Request({"type": "http", "method": method, "path": path, "headers": headers, "root_path": root_path})


@pytest.mark.parametrize("budget_status", [422, 429])
def test_connected_budget_denial_is_not_a_rate_limit(monkeypatch, budget_status):
    monkeypatch.setattr(litellm, "budget_exceeded_status_code", budget_status)
    budget = connected_admission_error(litellm.BudgetExceededError(current_cost=3, max_budget=2))
    rate = connected_admission_error(HTTPException(429, "Rate limit exceeded"))
    assert budget is not None and rate is not None
    response = resource_error(_request("POST", "/v1/chat/completions"), budget.error, budget.status)
    assert response.status_code == budget_status
    assert json.loads(response.body)["error"] == {
        "code": "budget_exceeded",
        "message": "budget exceeded",
        "retryable": False,
    }
    assert (rate.status, rate.error) == (429, "rate_limit_exceeded")


@pytest.mark.parametrize(
    "method, path, route",
    [
        ("POST", "/v1/responses", ConnectedRoute.RESPONSES),
        ("POST", "/v1/responses/compact", ConnectedRoute.COMPACT),
        ("GET", "/v1/responses/compact", None),
        ("POST", "/responses/compact", None),
        ("POST", "/v1/responses/compact/", None),
        ("GET", "/spend/logs/v2", None),
        ("GET", "/skill-hub/skills", ConnectedRoute.SKILLS),
        ("GET", "/skill-hub/skills/notes", ConnectedRoute.SKILL),
        ("GET", "/skill-hub/skills/notes/archive", ConnectedRoute.SKILL_ARCHIVE),
        ("GET", "/skill-hub/skills/notes/versions", None),
        ("POST", "/skill-hub/skills/notes/archive", None),
        ("GET", "/mcp-rest/tools/list", ConnectedRoute.MCP_LIST),
        ("POST", "/mcp-rest/tools/call", ConnectedRoute.MCP_CALL),
        ("POST", "/mcp", None),
        ("GET", "/v1/agents", ConnectedRoute.AGENTS),
        ("GET", "/a2a/id/.well-known/agent-card.json", ConnectedRoute.AGENT_CARD),
        ("GET", "/a2a/id/.well-known/agent.json", ConnectedRoute.AGENT_LEGACY_CARD),
        ("POST", "/a2a/id", ConnectedRoute.AGENT_SEND),
        ("POST", "/a2a/id/message/send", ConnectedRoute.AGENT_MESSAGE_SEND),
        ("POST", "/v1/a2a/id/message/send", ConnectedRoute.AGENT_V1_MESSAGE_SEND),
        ("POST", "/v1/a2a/id/message/stream", None),
    ],
)
def test_connected_resource_requires_exact_method_and_path_under_mount(method, path, route):
    assert connected_route(_request(method, "/gateway" + path, root_path="/gateway")) is route


@pytest.mark.parametrize(
    "headers, expected",
    [
        ([(b"authorization", b"Bearer native-key")], False),
        ([(b"authorization", b"DPoP invalid")], True),
        ([(b"x-custom-key", b"Bearer llmca_at_invalid")], True),
        ([(b"authorization", b"Bearer native-key"), (b"x-api-key", b"llmca_at_invalid")], True),
    ],
)
def test_raw_connected_attempt_does_not_depend_on_which_credential_legacy_auth_prefers(headers, expected):
    assert is_connected_attempt(_request("GET", "/v1/models", *headers), "x-custom-key") is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("alternate", [b"authorization", b"x-api-key", b"x-custom-key"])
async def test_connected_admission_rejects_alternate_or_duplicate_credentials_before_database_lookup(alternate):
    request = _request(
        "GET",
        "/connected_apps/me",
        (b"authorization", b"DPoP llmca_at_test"),
        (alternate, b"another-credential"),
        (b"dpop", b"proof"),
    )
    with pytest.raises(InvalidGrant, match="Exactly one Authorization credential"):
        await admit_connected_request(request, ConnectedRoute.IDENTITY, "x-custom-key")


@pytest.mark.asyncio
async def test_connected_credentials_never_fall_through_to_native_auth_on_an_unsupported_path():
    async def native(scope: Scope, receive: Receive, send: Send) -> None:
        await Response("native response")(scope, receive, send)

    transport = httpx.ASGITransport(app=ConnectedAppBoundary(native, lambda: "x-custom-key"))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.example") as client:
        native_response = await client.post("/responses/compact", headers={"Authorization": "Bearer legacy"})
        connected_response = await client.post(
            "/responses/compact",
            headers={"Authorization": "Bearer legacy, Bearer llmca_at_test", "X-Custom-Key": "legacy"},
        )
    assert (native_response.status_code, native_response.text) == (200, "native response")
    assert (connected_response.status_code, connected_response.headers["x-litellm-connected-app-admission"]) == (
        404,
        "denied",
    )


@pytest.mark.asyncio
async def test_response_boundary_strips_untrusted_challenges_and_restores_gateway_admission_challenge():
    async def inner(scope: Scope, receive: Receive, send: Send) -> None:
        request = Request(scope)
        headers = {
            "www-authenticate": 'Bearer realm="provider", DPoP error="use_dpop_nonce"',
            "dpop-nonce": "provider-nonce",
            "x-litellm-connected-app-admission": "denied",
            "x-request-id": "provider-request-id",
        }
        if request.query_params:
            denied = resource_error(request, "reauthorization_required", 401, 'DPoP error="invalid_token"')
            denied.headers.update(headers)
            await denied(scope, receive, send)
            return
        await Response(status_code=401, headers=headers)(scope, receive, send)

    transport = httpx.ASGITransport(app=ConnectedAppBoundary(inner, lambda: None))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.example") as client:
        headers = {"Authorization": "DPoP llmca_at_test"}
        rejected_by_provider = await client.get("/connected_apps/me", headers=headers)
        rejected_by_gateway = await client.get("/connected_apps/me?deny=1", headers=headers)
    assert set(rejected_by_provider.headers) == {"content-length", "x-request-id"}
    assert rejected_by_gateway.headers.get_list("www-authenticate") == ['DPoP error="invalid_token"']
    assert rejected_by_gateway.headers["x-litellm-connected-app-admission"] == "denied"
    assert "dpop-nonce" not in rejected_by_gateway.headers
