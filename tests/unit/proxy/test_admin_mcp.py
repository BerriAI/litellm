import asyncio
import json
import sys
from types import SimpleNamespace
from typing import Final

import httpx2
import pytest
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.routing import APIRoute
from pydantic import BaseModel
from starlette.testclient import TestClient

from litellm.constants import STANDARD_CUSTOMER_ID_HEADERS
from litellm.proxy import proxy_server
from litellm.proxy._lazy_features import attach_lazy_features
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, ProxyException, SpecialHeaders, UserAPIKeyAuth
from litellm.proxy.admin_mcp import (
    _authorize_hosted_caller,  # pyright: ignore[reportPrivateUsage]  # the in-process hosted auth path has no public entry
    admin_mcp_lifespan,
    get_admin_mcp_permissions,
    select_hosted_tools,
)
from litellm.proxy.admin_mcp_connector_names import CONNECTOR_TOOL_ROUTES
from litellm.proxy.auth.user_api_key_auth import get_api_key, get_api_key_from_custom_header, user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_endpoints import internal_user_endpoints, team_callback_endpoints
from litellm.proxy.middleware.admission_control_middleware import (
    AdmissionControlMiddleware,
    AdmissionControlSettings,
    AdmissionControlState,
    AdmissionControlStats,
)
from litellm.proxy.middleware.per_request_root_path_middleware import PerRequestRootPathMiddleware
from litellm.proxy.route_metadata import RouteCategory, include_router, route_category
from litellm.redis.stores.auth_cache import AuthObject


class KeyRequest(BaseModel):
    key_alias: str


def _native_credential(request: Request) -> str:
    key, _ = get_api_key(
        custom_litellm_key_header=request.headers.get("x-litellm-api-key"),
        api_key=request.headers.get("authorization", ""),
        azure_api_key_header=request.headers.get("api-key"),
        anthropic_api_key_header=request.headers.get("x-api-key"),
        google_ai_studio_api_key_header=request.headers.get("x-goog-api-key"),
        azure_apim_header=request.headers.get("ocp-apim-subscription-key"),
        pass_through_endpoints=None, route=request.url.path, request=request,
    )
    configured: Final = proxy_server.general_settings.get("litellm_key_header_name")
    return get_api_key_from_custom_header(request, configured) if configured is not None else key


@pytest.fixture
def management_app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setenv("LITELLM_ENABLE_ADMIN_MCP", "true")
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", "list_keys")
    for name in (
        "PROXY_BASE_URL", "LITELLM_MCP_PUBLIC_URL", "LITELLM_ADMIN_READ_ONLY",
        "LITELLM_ADMIN_RESPONSE_VIEW", "LITELLM_ADMIN_SCHEMA_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    app: Final = FastAPI(lifespan=admin_mcp_lifespan)

    @app.get("/user/info")
    async def user_info(request: Request) -> dict[str, object]:
        await asyncio.sleep(0)
        credential: Final = _native_credential(request)
        if credential == "team-key":
            raise HTTPException(status_code=404, detail="User None not found")
        if credential not in {"admin-a", "admin-b", "admin-b-limited", "admin-budget-rows", "member", "viewer"}:
            raise HTTPException(status_code=401)
        user_id: Final = "admin-b" if credential == "admin-b-limited" else credential
        role: Final = {"member": LitellmUserRoles.INTERNAL_USER, "viewer": LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY}.get(
            user_id, LitellmUserRoles.PROXY_ADMIN
        )
        auth: Final = UserAPIKeyAuth(
            user_id=user_id, user_role=role,
            allowed_routes={"admin-b-limited": ["/user/info"], "admin-budget-rows": ["/user/info", "/budget/list"]}.get(
                credential
            ),
        )
        permissions: Final = await get_admin_mcp_permissions(
            auth, request, request.query_params.get("mcp_tool"), request.query_params.get("mcp_path")
        )
        return {
            "user_id": user_id,
            "user_info": {
                "user_id": user_id,
                "user_role": role.value,
            },
            "admin_mcp_permissions": permissions.model_dump(mode="json"),
        }

    @app.get("/key/list", operation_id="list_keys_key_list_get", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def list_keys(request: Request, large: bool = False) -> dict[str, object]:
        credential: Final = _native_credential(request)
        if credential == "admin-b-limited":
            raise HTTPException(403, "This key cannot list keys")
        if large:
            return {"keys": [{"key_alias": ("a" if credential == "admin-a" else "b") * 20000}]}
        return {
            "keys": ["owned-by-a" if credential == "admin-a" else "owned-by-b"],
            "client": request.client.host if request.client else None,
            "scheme": request.url.scheme,
            "forwarded_for": request.headers.get("x-forwarded-for"),
            "cookie": request.headers.get("cookie"),
            "caller_is_changed_by": request.headers.get("litellm-changed-by")
            == credential,
            "policy_team": request.headers.get("x-litellm-team-id"),
            "alternate_credentials_absent": not any(
                name in request.headers
                for name in SpecialHeaders.litellm_credential_header_names() - {"authorization"}
            ),
        }

    app.state.created_aliases = []

    @app.post("/key/generate", operation_id="generate_key_fn_key_generate_post", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def create_key(payload: KeyRequest) -> dict[str, str]:
        app.state.created_aliases.append(payload.key_alias)
        if payload.key_alias == "fail-after-write":
            raise HTTPException(status_code=500)
        return {"key": "sk-new-key", "key_alias": payload.key_alias}

    @app.post("/mcp")
    async def existing_mcp() -> dict[str, str]:
        return {"server": "existing"}

    @app.post("/{server_name}/mcp")
    async def existing_namespace(server_name: str) -> dict[str, str]:
        return {"server": server_name}

    return app


@pytest.mark.parametrize("enabled", [None, "false", "0", "off", "No"])
def test_disabled_preserves_existing_admin_namespace(monkeypatch: pytest.MonkeyPatch, enabled: str | None) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", False)
    monkeypatch.setitem(sys.modules, "fastmcp", None)
    if enabled is None:
        monkeypatch.delenv("LITELLM_ENABLE_ADMIN_MCP", raising=False)
    else:
        monkeypatch.setenv("LITELLM_ENABLE_ADMIN_MCP", enabled)
    app: Final = FastAPI(lifespan=admin_mcp_lifespan)

    @app.post("/{server_name}/mcp")
    async def namespace(server_name: str) -> dict[str, str]:
        return {"server": server_name}

    with TestClient(app) as client:
        response: Final = client.post("/admin/mcp")
    assert response.status_code == 200
    assert response.json() == {"server": "admin"}


def test_enabled_without_connector_explains_installation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setenv("LITELLM_ENABLE_ADMIN_MCP", "true")
    monkeypatch.setitem(sys.modules, "fastmcp", None)
    with pytest.raises(RuntimeError, match="admin-mcp dependency group"):
        with TestClient(FastAPI(lifespan=admin_mcp_lifespan)):
            pytest.fail("Enabling the connector without its dependency must fail startup")


@pytest.mark.parametrize("enabled", ["true", "Yes", "on"])
def test_unlicensed_opt_in_fails_before_loading_connector(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch, enabled: str
) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", False)
    monkeypatch.setenv("LITELLM_ENABLE_ADMIN_MCP", enabled)
    monkeypatch.setitem(sys.modules, "fastmcp", None)
    with pytest.raises(HTTPException) as exc:
        with TestClient(management_app):
            pytest.fail("An unlicensed deployment must not serve the hosted admin connector")
    assert exc.value.status_code == 403
    assert "LITELLM_LICENSE" in str(exc.value.detail)
    assert all(route.name != "admin_mcp" for route in management_app.routes)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_losing_enterprise_status_blocks_admin_tool_calls(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", "create_key")
    headers: Final = {"Authorization": "Bearer admin-a", "Accept": "application/json, text/event-stream"}
    payload: Final = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "create_key", "arguments": {"body": {"key_alias": "licensed-write"}}},
    }
    with TestClient(management_app, base_url="http://localhost:4000") as client:
        licensed: Final = client.post("/admin/mcp", headers=headers, json=payload)
        assert licensed.status_code == 200, licensed.text
        assert licensed.json()["result"]["isError"] is False
        monkeypatch.setattr(proxy_server, "premium_user", False)
        denied: Final = client.post("/admin/mcp", headers=headers, json=payload)
    assert denied.status_code == 403, denied.text
    assert "LITELLM_LICENSE" in denied.text
    assert management_app.state.created_aliases == ["licensed-write"]


def test_invalid_flag_fails_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_ADMIN_MCP", "treu")
    with pytest.raises(ValueError, match="LITELLM_ENABLE_ADMIN_MCP"):
        with TestClient(FastAPI(lifespan=admin_mcp_lifespan)):
            pytest.fail("Invalid flag must fail startup")


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize(
    "authorization,status",
    [(None, 401), ("Bearer invalid", 401), ("Bearer member", 403), ("Bearer viewer", 403), ("Bearer team-key", 403)],
)
def test_admin_endpoint_rejects_unauthorized_callers(
    management_app: FastAPI, authorization: str | None, status: int
) -> None:
    headers: Final = {
        **({"Authorization": authorization} if authorization else {}),
        "x-litellm-api-key": "Bearer admin-a",
    }
    with TestClient(management_app, base_url="http://localhost:4000") as client:
        response: Final = client.post("/admin/mcp", headers=headers, json={})
    assert response.status_code == status
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize(
    "master_key,settings,caller,status",
    [
        ("member", {}, "member", 403),
        ("admin-a", {}, "admin-a", 200),
        ("unused", {"enable_oauth2_auth": True}, "member", 403),
        ("unused", {"enable_oauth2_auth": True}, "admin-a", 200),
    ],
)
def test_profile_authorization_needs_a_proxy_admin_user_row_with_a_master_key_or_oauth2_auth(
    management_app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    master_key: str,
    settings: dict[str, object],
    caller: str,
    status: int,
) -> None:
    monkeypatch.setattr(proxy_server, "master_key", master_key)
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    with TestClient(management_app, base_url="http://localhost:4000") as client:
        response: Final = client.post(
            "/admin/mcp",
            headers={"Authorization": "Bearer " + caller, "Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
    assert response.status_code == status, response.text


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_mount_keeps_existing_mcp_and_manages_restart(management_app: FastAPI) -> None:
    for _ in range(2):
        with TestClient(management_app, base_url="http://localhost:4000") as client:
            assert client.post("/mcp").json() == {"server": "existing"}
            assert client.post("/tools/mcp").json() == {"server": "tools"}
            response: Final = client.post(
                "/admin/mcp",
                headers={"Authorization": "Bearer admin-a", "Accept": "application/json, text/event-stream"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            assert response.status_code == 200, response.text
            assert {tool["name"] for tool in response.json()["result"]["tools"]} == {
                "list_keys",
                "describe_admin_tool",
                "read_admin_result",
            }
        assert all(route.name != "admin_mcp" for route in management_app.routes)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize("root_path", ["", "/gateway"])
@pytest.mark.parametrize("prefix_mode", ["ingress", "scalar", "multiple"])
async def test_concurrent_calls_preserve_identity_network_context_and_strip_cookies(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch, root_path: str, prefix_mode: str
) -> None:
    monkeypatch.setenv("PROXY_BASE_URL", "https://gateway.example.com" + root_path)
    monkeypatch.setenv("LITELLM_BASE_URL", "https://must-not-call.example.com")
    monkeypatch.setenv("LITELLM_API_KEY", "must-not-use-shared-credential")
    if prefix_mode == "scalar":
        management_app.root_path = root_path
    elif prefix_mode == "multiple":
        management_app.add_middleware(PerRequestRootPathMiddleware, root_paths=("/other", root_path))

    async def call(credential: str) -> dict[str, object]:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(
                app=management_app,
                root_path=root_path if prefix_mode == "ingress" else "",
                client=("198.51.100.7", 4567),
            ),
            base_url="https://gateway.example.com",
        ) as client:
            response: Final = await client.post(
                root_path + "/admin/mcp",
                headers={
                    **{
                        name: "Bearer member"
                        for name in SpecialHeaders.litellm_credential_header_names() - {"authorization"}
                    },
                    "Authorization": "Bearer " + credential,
                    "Accept": "application/json, text/event-stream",
                    "X-Forwarded-For": "203.0.113.8",
                    "Cookie": "session=must-not-forward",
                    "litellm-changed-by": "forged-actor",
                    "x-litellm-team-id": "policy-team",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_keys"}},
            )
            assert response.status_code == 200, response.text
            return response.json()

    async with management_app.router.lifespan_context(management_app):
        results: Final = await asyncio.gather(call("admin-a"), call("admin-b"))

    for credential, result in zip(("admin-a", "admin-b"), results):
        assert json.loads(result["result"]["content"][0]["text"]) == {
            "keys": ["owned-by-a" if credential == "admin-a" else "owned-by-b"],
            "client": "198.51.100.7",
            "scheme": "https",
            "forwarded_for": "203.0.113.8",
            "cookie": "",
            "caller_is_changed_by": True,
            "policy_team": "policy-team",
            "alternate_credentials_absent": True,
        }


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize("header_name", ["X-Custom-Key", "Authorization", "x-litellm-api-key"])
@pytest.mark.parametrize("caller_value", [None, "Bearer member"])
def test_configured_key_header_uses_mcp_bearer_after_settings_change(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch, header_name: str, caller_value: str | None
) -> None:
    with TestClient(management_app, base_url="http://localhost:4000") as client:
        monkeypatch.setitem(proxy_server.general_settings, "litellm_key_header_name", header_name)
        response: Final = client.post(
            "/admin/mcp",
            headers={
                **({header_name: caller_value} if caller_value else {}),
                "Authorization": "Bearer admin-a",
                "Accept": "application/json, text/event-stream",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_keys"}},
        )
    assert response.status_code == 200, response.text
    assert json.loads(response.json()["result"]["content"][0]["text"])["keys"] == ["owned-by-a"]


@pytest.mark.parametrize("header_name", [
    "", "bad name", "x-ключ", 7, "Cookie", "litellm-changed-by",
    "Content-Type", "Host", "X-Forwarded-For", "x-litellm-team-id",
    *STANDARD_CUSTOMER_ID_HEADERS,
])
def test_configured_key_header_rejects_invalid_or_reserved_names(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch, header_name: object
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "litellm_key_header_name", header_name)
    with pytest.raises(ValueError, match="litellm_key_header_name"):
        with TestClient(management_app):
            pytest.fail("An ambiguous or malformed credential header must fail startup")


@pytest.mark.parametrize("policy", [
    {"user_header_name": "X-Custom-Key"},
    {"user_header_mappings": {"header_name": "X-Custom-Key", "litellm_user_role": "customer"}},
    {"user_header_mappings": [{"header_name": "X-Custom-Key", "litellm_user_role": "internal_user"}]},
    {"enable_oauth2_proxy_auth": True, "oauth2_config_mappings": {"user_id": "X-Custom-Key"}},
    {"mcp_client_id_header": "X-Custom-Key"},
])
def test_configured_key_header_cannot_replace_configured_identity(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch, policy: dict[str, object]
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {**policy, "litellm_key_header_name": "x-custom-key"})
    with pytest.raises(ValueError, match="litellm_key_header_name"):
        with TestClient(management_app):
            pytest.fail("A credential header must not replace a configured identity header")


@pytest.mark.parametrize("policy", [
    {"user_header_name": "x-api-key"},
    {"user_header_mappings": {"header_name": "Cookie", "litellm_user_role": "customer"}},
    {"enable_oauth2_proxy_auth": True, "oauth2_config_mappings": {"user_id": "x-litellm-api-key"}},
])
def test_policy_headers_cannot_share_overwritten_slots_without_a_custom_key(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch, policy: dict[str, object]
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", policy)
    with pytest.raises(ValueError, match="configured identity headers"):
        with TestClient(management_app):
            pytest.fail("Native credentials must not overwrite configured policy headers")


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_compact_results_bind_to_bearer_despite_conflicting_alternate_keys(management_app: FastAPI) -> None:
    headers: Final = {
        "Authorization": "Bearer admin-a", "x-litellm-api-key": "Bearer admin-b",
        "Accept": "application/json, text/event-stream",
    }
    with TestClient(management_app, base_url="http://localhost:4000") as client:
        saved: Final = client.post(
            "/admin/mcp", headers=headers,
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                "name": "list_keys", "arguments": {"query": {"large": True}, "response": {"view": "compact"}},
            }},
        )
        assert saved.status_code == 200, saved.text
        result_id: Final = json.loads(saved.json()["result"]["content"][0]["text"])["result_id"]
        read_payload: Final = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "read_admin_result", "arguments": {"result_id": result_id, "view": "full"},
        }}
        replayed: Final = client.post(
            "/admin/mcp", headers={**headers, "x-litellm-api-key": "Bearer admin-b-limited"}, json=read_payload,
        )
        other_bearer: Final = client.post(
            "/admin/mcp", headers={**headers, "Authorization": "Bearer admin-b"}, json=read_payload,
        )
        limited: Final = client.post(
            "/admin/mcp",
            headers={"Authorization": "Bearer admin-b-limited", "Accept": headers["Accept"]},
            json={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_keys"}},
        )
    assert replayed.status_code == 200, replayed.text
    assert json.loads(replayed.json()["result"]["content"][0]["text"]) == {"keys": [{"key_alias": "a" * 20000}]}
    assert other_bearer.status_code == 200, other_bearer.text
    assert other_bearer.json()["result"]["isError"] is True
    assert limited.status_code == 200, limited.text
    assert limited.json()["result"]["isError"] is True


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize("public_url", ["gateway.example.com", "https:/broken", "http://gateway.example.com"])
def test_invalid_public_origin_fails_startup(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch, public_url: str
) -> None:
    monkeypatch.setenv("LITELLM_MCP_PUBLIC_URL", public_url)
    with pytest.raises(ValueError, match="HTTPS gateway origin"):
        with TestClient(management_app):
            pytest.fail("An invalid trusted public origin must fail startup")


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_loopback_http_public_origin_starts(management_app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_MCP_PUBLIC_URL", "http://localhost:4000")
    with TestClient(management_app, base_url="http://localhost:4000") as client:
        response: Final = client.post(
            "/admin/mcp",
            headers={
                "Authorization": "Bearer " + "admin-a",
                "Accept": "application/json, text/event-stream",
                "Origin": "http://localhost:4000",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
    assert response.status_code == 200, response.text


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize(
    "configured,listed", [(None, {"list_keys", "gadgets"}), ("*", {"list_keys", "widgets", "gadgets"})]
)
def test_hosted_server_lists_the_connector_tools_unless_told_to_list_all(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch, configured: str | None, listed: set[str]
) -> None:
    monkeypatch.delenv("LITELLM_ADMIN_TOOLS")
    if configured is not None:
        monkeypatch.setenv("LITELLM_ADMIN_TOOLS", configured)

    @management_app.get("/widgets", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def widgets() -> dict[str, str]:
        return {}

    @management_app.get(
        "/gadgets", openapi_extra={**route_category(RouteCategory.MANAGEMENT), "x-litellm-admin-mcp": True}
    )
    async def gadgets() -> dict[str, str]:
        return {}

    with TestClient(management_app, base_url="http://localhost:4000") as client:
        response: Final = client.post(
            "/admin/mcp",
            headers={"Authorization": "Bearer " + "admin-a", "Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
    assert response.status_code == 200, response.text
    assert {tool["name"] for tool in response.json()["result"]["tools"]} & {"list_keys", "widgets", "gadgets"} == listed


def _hosted_tool_names(app: FastAPI, credential: str) -> set[str]:
    with TestClient(app, base_url="http://localhost:4000") as client:
        response: Final = client.post(
            "/admin/mcp",
            headers={"Authorization": "Bearer " + credential, "Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
    assert response.status_code == 200, response.text
    return {tool["name"] for tool in response.json()["result"]["tools"]}


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_hosted_server_tool_list_accepts_the_connector_names_operators_saved(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", "get_key")

    @management_app.get("/key/info", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def info_key_fn() -> dict[str, str]:
        return {}

    names: Final = _hosted_tool_names(management_app, "admin-a")
    assert "info_key_fn" in names
    assert "list_keys" not in names


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_hosted_server_never_lists_a_tool_by_a_connector_name_that_means_another_route(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", "*")

    @management_app.get("/budget/list", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def budget_rows() -> list[str]:
        return []

    @management_app.get("/management/v1/budgets", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def list_budgets() -> list[str]:
        return []

    names: Final = _hosted_tool_names(management_app, "admin-budget-rows")
    assert "budget_rows" in names
    assert "list_budgets" not in names


@pytest.mark.asyncio
@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
async def test_in_process_hosted_authorization_never_grants_a_tool_by_a_connector_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server import bridge_token_flow

    app: Final = FastAPI()

    @app.get("/budget/list", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def budget_rows() -> list[str]:
        return []

    @app.get("/management/v1/budgets", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def list_budgets() -> list[str]:
        return []

    caller: Final = UserAPIKeyAuth(
        user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN, allowed_routes=["/budget/list"]
    )

    async def resolved(request: Request, write_route: str | None = None, *, report_outages: bool = False) -> UserAPIKeyAuth:
        return caller

    monkeypatch.setattr(bridge_token_flow, "resolve_mcp_request_auth", resolved)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/admin/mcp",
            "headers": [],
            "query_string": b"",
            "client": ("127.0.0.1", 50000),
            "app": app,
        }
    )
    authorization: Final = await _authorize_hosted_caller(request, "caller-key", None, None)
    assert "budget_rows" in authorization.tools
    assert "list_budgets" not in authorization.tools


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_public_host_and_origin_are_checked(management_app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROXY_BASE_URL", "https://gateway.example.com")
    headers: Final = {"Authorization": "Bearer admin-a", "Accept": "application/json, text/event-stream"}
    with TestClient(management_app, base_url="https://gateway.example.com") as client:
        hostile_host: Final = client.post("/admin/mcp", headers={**headers, "Host": "hostile.example.com"}, json={})
        hostile_origin: Final = client.post(
            "/admin/mcp", headers={**headers, "Origin": "https://hostile.example.com"}, json={}
        )
    assert hostile_host.status_code == 421
    assert hostile_origin.status_code == 403


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize("read_only,alias", [(False, "created"), (False, "fail-after-write"), (True, "denied")])
def test_writes_respect_read_only_and_are_never_retried(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch, read_only: bool, alias: str
) -> None:
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", "list_keys,create_key")
    monkeypatch.setenv("LITELLM_ADMIN_READ_ONLY", str(read_only).lower())
    with TestClient(management_app, base_url="http://localhost:4000") as client:
        response: Final = client.post(
            "/admin/mcp",
            headers={"Authorization": "Bearer admin-a", "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "create_key", "arguments": {"body": {"key_alias": alias}}},
            },
        )
    assert response.status_code == 200, response.text
    assert management_app.state.created_aliases == ([] if read_only else [alias])
    assert response.json()["result"]["isError"] == (read_only or alias == "fail-after-write")
    if alias == "created":
        assert json.loads(response.json()["result"]["content"][0]["text"]) == {"key": "sk-new-key", "key_alias": alias}


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_full_results_do_not_require_worker_affinity(management_app: FastAPI) -> None:
    with TestClient(management_app, base_url="http://localhost:4000") as client:
        response: Final = client.post(
            "/admin/mcp",
            headers={"Authorization": "Bearer admin-a", "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "list_keys", "arguments": {"query": {"large": True}}},
            },
        )
    assert response.status_code == 200, response.text
    assert json.loads(response.json()["result"]["content"][0]["text"]) == {"keys": [{"key_alias": "a" * 20000}]}


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_nested_management_calls_share_one_admission_slot(management_app: FastAPI) -> None:
    def no_metrics() -> None:
        return None

    def single_slot() -> AdmissionControlSettings:
        return AdmissionControlSettings(1, 0, 1.0)

    state: Final = AdmissionControlState(no_metrics)
    management_app.add_middleware(
        AdmissionControlMiddleware,
        get_settings=single_slot,
        state=state,
    )
    with TestClient(management_app, base_url="http://localhost:4000") as client:
        response: Final = client.post(
            "/admin/mcp",
            headers={"Authorization": "Bearer admin-a", "Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_keys"}},
        )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["isError"] is False
    assert json.loads(response.json()["result"]["content"][0]["text"])["keys"] == ["owned-by-a"]
    assert state.get_stats() == AdmissionControlStats(0, 0, 0)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_oversized_mcp_body_is_rejected_before_a_write(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", "create_key")
    with TestClient(management_app, base_url="http://localhost:4000") as client:
        response: Final = client.post(
            "/admin/mcp",
            headers={"Authorization": "Bearer admin-a", "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "create_key", "arguments": {"body": {"key_alias": "x" * 300_000}}},
            },
        )
    assert response.status_code == 413, response.text
    assert management_app.state.created_aliases == []


@pytest.mark.asyncio
@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize("peer,mapped_user,bearer,status", [
    ("10.0.0.8", "admin-a", "member", 200),
    ("10.0.0.8", "member", "admin-a", 403),
    ("203.0.113.8", "admin-a", "admin-a", 401),
])
async def test_oauth2_proxy_auth_preserves_native_identity_and_peer_trust(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch,
    peer: str, mapped_user: str, bearer: str, status: int,
) -> None:
    users: Final = {
        user_id: LiteLLM_UserTable(user_id=user_id, user_role=role, teams=[])
        for user_id, role in (("admin-a", "proxy_admin"), ("member", "internal_user"))
    }

    class EmptyTable:
        async def find_many(self, **_: object) -> list[object]:
            return []

    class DatabaseTables:
        litellm_teamtable: Final = EmptyTable()
        litellm_teammembership: Final = EmptyTable()

        async def query_raw(self, *_: object) -> list[object]:
            return []

    class UserInfoDatabase:
        db: Final = DatabaseTables()

        async def get_data(
            self, *, user_id: str | None = None, table_name: str | None = None, **_: object
        ) -> LiteLLM_UserTable | list[object] | None:
            return users.get(user_id) if user_id is not None and table_name is None else []

    cache: Final = UserApiKeyCache()
    for user_id, user in users.items():
        cache.set_cache(AuthObject.user(user_id), user)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "prisma_client", UserInfoDatabase())
    monkeypatch.setattr(proxy_server, "general_settings", {
        "enable_oauth2_proxy_auth": True,
        "trusted_proxy_ranges": ["10.0.0.0/24"],
        "oauth2_config_mappings": {"user_id": "X-Authenticated-User"},
    })
    management_app.router.routes[:] = [
        route for route in management_app.router.routes
        if not (isinstance(route, APIRoute) and route.path == "/user/info")
    ]
    management_app.add_api_route("/user/info", internal_user_endpoints.user_info, methods=["GET"])
    management_app.add_exception_handler(ProxyException, proxy_server.openai_exception_handler)

    async with management_app.router.lifespan_context(management_app):
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=management_app, client=(peer, 12345)),
            base_url="http://localhost:4000",
        ) as client:
            response: Final = await client.post(
                "/admin/mcp",
                headers={
                    "Authorization": "Bearer " + bearer,
                    "X-Authenticated-User": mapped_user,
                    "X-Forwarded-For": "10.0.0.8",
                    "Accept": "application/json, text/event-stream",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
    assert response.status_code == status, response.text
    if status == 200:
        assert "list_keys" in {tool["name"] for tool in response.json()["result"]["tools"]}


@pytest.fixture
def user_info_http_app(monkeypatch: pytest.MonkeyPatch, grant: str) -> FastAPI:
    class EmptyDatabase:
        async def query_raw(self, _: str) -> tuple[dict[str, None], ...]:
            return ({"teams": None, "keys": None},)

    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=EmptyDatabase()))
    auth: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, allowed_routes=["/user/info", grant])
    app: Final = FastAPI()
    app.include_router(internal_user_endpoints.router)
    include_router(app, team_callback_endpoints.router, RouteCategory.MANAGEMENT)
    app.dependency_overrides[user_api_key_auth] = lambda: auth
    return app


@pytest.fixture
def permissions_request() -> Request:
    return Request({"type": "http", "method": "GET", "path": "/user/info", "headers": [], "app": proxy_server.app})


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize("tool", ["get_fallback", "delete_fallback"])
async def test_fallback_permission_checks_the_full_qualified_name(tool: str, permissions_request: Request) -> None:
    auth: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, allowed_routes=["/user/info", "/fallback/provider/model"]
    )
    own: Final = await get_admin_mcp_permissions(auth, permissions_request, tool, "/fallback/provider%2Fmodel")
    other: Final = await get_admin_mcp_permissions(auth, permissions_request, tool, "/fallback/provider%2Fother")
    assert tool in own.tools
    assert own.action_allowed is True
    assert other.action_allowed is False
    assert "update_router_settings" not in own.tools


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize(
    "routes,session,can_write",
    [
        (None, False, True),
        ([], False, True),
        (["management_routes"], False, True),
        (["info_routes"], False, False),
        (["llm_api_routes"], False, False),
        (None, True, True),
        (["info_routes"], True, False),
    ],
)
async def test_admin_mcp_uses_credential_routes_without_removing_full_access(
    routes: list[str] | None, session: bool, can_write: bool, permissions_request: Request
) -> None:
    auth: Final = UserAPIKeyAuth(
        user_id="admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        allowed_routes=routes,
        is_session_token=session,
    )
    permissions: Final = await get_admin_mcp_permissions(auth, permissions_request, "generate_key_fn", "/key/generate")
    assert permissions.action_allowed is can_write
    assert ("generate_key_fn" in permissions.tools) is can_write


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize(
    "team_id,grant",
    [
        ("team-a", "/team/team-a/callback"),
        ("team-a", "/team/team-a/*"),
        ("org/team-a", "/team/org/team-a/callback"),
        ("org/team-a", "/team/org/team-a/*"),
        ("org/team-a", "/team/org/team-a/call*"),
    ],
)
async def test_admin_mcp_checks_the_concrete_resource_even_when_the_tool_is_visible(
    team_id: str, grant: str, permissions_request: Request
) -> None:
    auth: Final = UserAPIKeyAuth(
        user_id="admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        allowed_routes=["/user/info", grant],
        metadata={"is_session_token": True, "user_role": "proxy_admin"},
    )
    own: Final = await get_admin_mcp_permissions(auth, permissions_request, "get_team_callbacks", f"/team/{team_id}/callback")
    other: Final = await get_admin_mcp_permissions(auth, permissions_request, "get_team_callbacks", "/team/other/callback")
    wrong_route: Final = await get_admin_mcp_permissions(auth, permissions_request, "get_team_callbacks", "/key/generate")
    assert "get_team_callbacks" in own.tools
    assert own.action_allowed is True
    assert other.action_allowed is False
    assert wrong_route.action_allowed is False


@pytest.mark.asyncio
@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize(
    "grant,path,allowed",
    [
        ("/team/team a/callback", "/team/team%20a/callback", True),
        ("/team/org/team-a/callback", "/team/org%2Fteam-a/callback", True),
        ("/team/team%2Fa/callback", "/team/team%252Fa/callback", True),
        ("/team/team+a/callback", "/team/team+a/callback", True),
        ("/team/team-é/callback", "/team/team-%C3%A9/callback", True),
        ("/team/team/a/callback", "/team/team%252Fa/callback", False),
        ("/team/team a/callback", "/team/team+a/callback", False),
        ("/team/team%41/callback", "/team/team%2541/callback", True),
    ],
)
async def test_user_info_decodes_mcp_path_after_query_parsing(
    user_info_http_app: FastAPI,
    path: str,
    allowed: bool,
) -> None:
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=user_info_http_app),
        base_url="http://testserver",
        params={"admin_mcp": "true", "mcp_tool": "get_team_callbacks"},
    ) as client:
        own: Final = await client.get("/user/info", params={"mcp_path": path})
        sibling: Final = await client.get("/user/info", params={"mcp_path": "/team/other/callback"})
    assert own.status_code == 200, own.text
    assert sibling.status_code == 200, sibling.text
    assert "get_team_callbacks" in own.json()["admin_mcp_permissions"]["tools"]
    assert own.json()["admin_mcp_permissions"]["action_allowed"] is allowed
    assert sibling.json()["admin_mcp_permissions"]["action_allowed"] is False


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize("grant", ["/te?m/*", "/[t]eam/*", "/te*m/*"])
async def test_admin_mcp_does_not_invent_glob_permissions(grant: str, permissions_request: Request) -> None:
    auth: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, allowed_routes=["/user/info", grant])
    permissions: Final = await get_admin_mcp_permissions(
        auth, permissions_request, "get_team_callbacks", "/team/team-a/callback"
    )
    assert "get_team_callbacks" not in permissions.tools
    assert permissions.action_allowed is False


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
async def test_admin_mcp_discovery_respects_disabled_management_routes(
    permissions_request: Request, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setenv("DISABLE_ADMIN_ENDPOINTS", "true")
    auth: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, allowed_routes=["/user/info", "/key/key-a/reset_spend"]
    )
    permissions: Final = await get_admin_mcp_permissions(
        auth, permissions_request, "reset_key_spend_fn", "/key/key-a/reset_spend"
    )
    assert permissions.tools == ()
    assert permissions.action_allowed is False


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
async def test_admin_mcp_preserves_http_prefix_grants(permissions_request: Request) -> None:
    auth: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, allowed_routes=["/user/info", "/key/list"])
    own: Final = await get_admin_mcp_permissions(auth, permissions_request, "reset_key_spend_fn", "/key/list/reset_spend")
    other: Final = await get_admin_mcp_permissions(auth, permissions_request, "reset_key_spend_fn", "/key/other/reset_spend")
    assert "reset_key_spend_fn" in own.tools
    assert own.action_allowed is True
    assert other.action_allowed is False


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize(
    "tool,path",
    [
        ("create_key", "/key/generate"),
        ("create_team", "/team/new"),
        ("get_user", "/user/info"),
        ("list_budgets", "/budget/list"),
        ("create_service_account_key", "/key/service-account/generate"),
        ("list_mcp_connections", "/v1/mcp/user-credentials"),
        ("upload_skill", "/skill-hub/skills/upload"),
    ],
)
async def test_standalone_connector_tool_names_stay_authorized(
    tool: str, path: str, permissions_request: Request
) -> None:
    auth: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    own: Final = await get_admin_mcp_permissions(auth, permissions_request, tool, path)
    other: Final = await get_admin_mcp_permissions(auth, permissions_request, tool, "/model/new")
    assert tool in own.tools
    assert own.action_allowed is True
    assert other.action_allowed is False


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
async def test_standalone_connector_lists_every_connector_tool_for_a_proxy_admin(permissions_request: Request) -> None:
    auth: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    permissions: Final = await get_admin_mcp_permissions(auth, permissions_request)
    assert set(CONNECTOR_TOOL_ROUTES) - set(permissions.tools) == set()


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
async def test_hosted_server_offers_the_connector_tools_that_take_json(permissions_request: Request) -> None:
    auth: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    hosted: Final = await get_admin_mcp_permissions(auth, permissions_request, connector_names=False)
    assert {
        "generate_service_account_key_fn",
        "get_mcp_oauth_user_credential_status",
        "list_mcp_user_credentials",
    } <= set(hosted.tools)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
async def test_the_gateways_default_hosted_tool_list_keeps_the_marked_tools_and_fits_the_tool_limit(
    permissions_request: Request,
) -> None:
    await get_admin_mcp_permissions(UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN), permissions_request)
    tools: Final = {op.name for op in select_hosted_tools(proxy_server.app, frozenset(), writable=True).values()}
    assert {
        "update_router_settings",
        "get_router_settings",
        "create_fallback",
        "get_fallback",
        "delete_fallback",
        "generate_service_account_key_fn",
        "list_mcp_user_credentials",
    } <= tools
    # OpenAI Chat Completions answers 400 for more than 128 tools (seen 2026-12-30), and the server adds two helpers
    assert len(tools) <= 126


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize(
    "saved,listed", [("list_budgets", {"list_budgets"}), ("get_key", {"info_key_fn"}), ("list_teams,list_team", {"list_team"})]
)
async def test_a_saved_tool_name_picks_one_hosted_tool(permissions_request: Request, saved: str, listed: set[str]) -> None:
    await get_admin_mcp_permissions(UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN), permissions_request)
    tools: Final = select_hosted_tools(proxy_server.app, frozenset(saved.split(",")), writable=True)
    assert {op.name for op in tools.values()} == listed


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
async def test_standalone_connector_tool_names_follow_the_route_grant(permissions_request: Request) -> None:
    auth: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, allowed_routes=["/user/info", "/team/new"])
    permissions: Final = await get_admin_mcp_permissions(auth, permissions_request, "create_key", "/key/generate")
    assert {"create_team", "new_team"} <= set(permissions.tools)
    assert "create_key" not in permissions.tools
    assert permissions.action_allowed is False


@pytest.mark.asyncio
@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
async def test_hosted_server_lists_only_its_own_tool_names(permissions_request: Request) -> None:
    auth: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, allowed_routes=["/budget/list"])
    hosted_query: Final = Request({**permissions_request.scope, "query_string": b"admin_mcp=true&mcp_names=native"})
    connector: Final = await get_admin_mcp_permissions(auth, permissions_request)
    in_process: Final = await get_admin_mcp_permissions(auth, permissions_request, connector_names=False)
    over_http: Final = await get_admin_mcp_permissions(auth, hosted_query)
    assert "list_budgets" in connector.tools
    assert "list_budgets" not in in_process.tools
    assert in_process.tools == over_http.tools


@pytest.mark.asyncio
async def test_permissions_available_without_mcp_server(permissions_request: Request, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fastmcp", None)
    auth: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    permissions: Final = await get_admin_mcp_permissions(auth, permissions_request)
    assert {"generate_key_fn", "list_keys", "team_info", "create_fallback", "update_router_settings"} <= set(permissions.tools)


@pytest.mark.asyncio
@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize(
    "grant,visible",
    [
        ("/v1/mcp/server", {"add_mcp_server"}),
        ("/skill-hub/skills/upload", {"upload_skill"}),
        ("/guardrails/list", {"list_guardrails"}),
        ("/key/list", set()),
    ],
)
async def test_first_admin_mcp_discovery_respects_route_grants_on_a_cold_worker(
    user_info_http_app: FastAPI, visible: set[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LITELLM_DISABLE_LAZY_ROUTES", raising=False)
    attach_lazy_features(user_info_http_app)
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=user_info_http_app), base_url="https://gateway.example.org"
    ) as client:
        response: Final = await client.get("/user/info", params={"admin_mcp": "true"})
    assert response.status_code == 200, response.text
    tools: Final = response.json()["admin_mcp_permissions"]["tools"]
    assert {"add_mcp_server", "upload_skill", "list_guardrails"}.intersection(tools) == visible


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
async def test_new_management_route_uses_the_same_discovery_and_resource_permissions() -> None:
    app: Final = FastAPI()

    @app.get("/key/list", openapi_extra=route_category(RouteCategory.INFERENCE))
    @app.post("/key/generate")
    @app.get("/widgets", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    @app.get("/hidden", include_in_schema=False, openapi_extra=route_category(RouteCategory.MANAGEMENT))
    @app.get("/inference", tags=["management"], openapi_extra=route_category(RouteCategory.INFERENCE))
    async def widgets() -> str:
        return "ok"

    request: Final = Request({"type": "http", "method": "GET", "path": "/user/info", "headers": [], "app": app})
    auth: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    allowed: Final = await get_admin_mcp_permissions(auth, request, "widgets", "/widgets", connector_names=False)
    denied: Final = await get_admin_mcp_permissions(auth, request, "widgets", "/inference", connector_names=False)
    connector: Final = await get_admin_mcp_permissions(auth, request)
    assert allowed.tools == ("widgets",)
    assert allowed.action_allowed is True
    assert denied.action_allowed is False
    assert set(connector.tools) == {"widgets", "list_keys", "create_key"}


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_embedded_management_tool_dispatch(management_app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", "get_fallback,create_fallback,search")

    @management_app.get("/search", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def search(query: str) -> dict[str, object]:
        return {"query": query, "items": [{"api_key": "private"}]}

    @management_app.get("/fallback/{model:path}", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def get_fallback(model: str, fallback_type: str) -> dict[str, str]:
        return {"model": model, "type": fallback_type}

    @management_app.post("/fallback", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def create_fallback(payload: KeyRequest, request: Request) -> dict[str, str]:
        assert _native_credential(request) == "admin-a"
        assert request.headers["litellm-changed-by"] == "admin-a"
        return {"model": payload.key_alias, "api_key": "private"}

    with TestClient(management_app, base_url="http://localhost:4000") as client:
        def invoke(name: str, arguments: dict[str, object]) -> dict[str, object]:
            response: Final = client.post(
                "/admin/mcp", headers={"Authorization": "Bearer " + "admin-a", "Accept": "application/json, text/event-stream"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
            )
            assert response.status_code == 200, response.text
            result: Final = response.json()["result"]
            assert not result["isError"], result
            return json.loads(result["content"][0]["text"])

        assert invoke("create_fallback", {"key_alias": "primary"}) == {"model": "primary", "api_key": "[redacted]"}
        assert invoke("get_fallback", {"model": "provider/model", "fallback_type": "general"}) == {
            "model": "provider/model", "type": "general",
        }
        assert invoke("search", {"query": "github"}) == {"query": "github", "items": [{"api_key": "[redacted]"}]}


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_hosted_results_keep_identifiers_and_prices_and_hide_stored_server_settings(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", "key_details,model_details,list_servers")
    key_id: Final = "ab" * 32

    def with_login(path: str) -> str:
        return "https://" + ":".join(("user", "private")) + "@example.com" + path

    @management_app.get("/key/details", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def key_details() -> dict[str, object]:
        return {"token": key_id, "api_key": key_id, "access_token": key_id, "token_count": 3, "password": "private"}

    @management_app.get("/model/details", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def model_details() -> dict[str, object]:
        return {
            "model_info": {"input_cost_per_token": 0.25, "id": "m-1"},
            "litellm_params": {"model": "provider/model", "litellm_credential_name": "shared", "api_key": "private"},
            "url": with_login("/v1"),
        }

    @management_app.get("/v1/mcp/server", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def list_servers() -> list[dict[str, object]]:
        return [
            {
                "server_id": "s-1",
                "url": with_login("/mcp"),
                "spec_path": "https://example.com/spec?sig=private",
                "authorization_url": "https://example.com/authorize",
                "auth_value": "private",
                "env": {"UPSTREAM": "private"},
                "args": ["--flag=private"],
                "command": "npx",
                "static_headers": {"X-Upstream": "private"},
                "health_check_error": "401 for private",
            }
        ]

    with TestClient(management_app, base_url="http://localhost:4000") as client:

        def invoke(name: str) -> object:
            response: Final = client.post(
                "/admin/mcp",
                headers={"Authorization": "Bearer " + "admin-a", "Accept": "application/json, text/event-stream"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": {}}},
            )
            assert response.status_code == 200, response.text
            result: Final = response.json()["result"]
            assert not result["isError"], result
            return json.loads(result["content"][0]["text"])

        assert invoke("key_details") == {
            "token": key_id,
            "api_key": key_id,
            "access_token": "[redacted]",
            "token_count": 3,
            "password": "[redacted]",
        }
        assert invoke("model_details") == {
            "model_info": {"input_cost_per_token": 0.25, "id": "m-1"},
            "litellm_params": {"model": "provider/model", "litellm_credential_name": "shared"},
            "url": with_login("/v1"),
        }
        assert invoke("list_servers") == {
            "result": [
                {
                    "server_id": "s-1",
                    "url": "[redacted]",
                    "spec_path": "[redacted]",
                    "authorization_url": "https://example.com/authorize",
                    "auth_value": "[redacted]",
                    "env": "[redacted]",
                    "args": "[redacted]",
                    "command": "[redacted]",
                    "static_headers": "[redacted]",
                    "health_check_error": "[redacted]",
                }
            ]
        }


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_hosted_tool_listing_shows_parameter_definitions_named_like_stored_server_settings(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", "list_tools")
    definitions: Final = {
        "command": {"type": "string"},
        "args": {"type": "array", "items": {"type": "string"}},
        "env": {"type": "object", "properties": {"env": {"type": "string"}}},
        "nullable": {"type": ["object", "null"], "properties": {"command": {"type": "string"}}},
        "untyped": {"properties": {"args": {"type": "array"}}},
    }

    @management_app.get("/v1/mcp/tools", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def list_tools() -> dict[str, object]:
        return {
            "tools": [
                {
                    "name": "run_job",
                    "inputSchema": {"type": "object", "properties": definitions, "required": ["command"]},
                    "env": {"UPSTREAM": "private"},
                },
                {"name": "stored", "type": "stdio", "properties": {"command": {"path": "private"}}},
                {"name": "value", "inputSchema": {"type": "object", "properties": {"command": "private"}}},
            ]
        }

    with TestClient(management_app, base_url="http://localhost:4000") as client:
        response: Final = client.post(
            "/admin/mcp",
            headers={"Authorization": "Bearer " + "admin-a", "Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_tools", "arguments": {}}},
        )
    assert response.status_code == 200, response.text
    result: Final = response.json()["result"]
    assert not result["isError"], result
    assert json.loads(result["content"][0]["text"]) == {
        "tools": [
            {
                "name": "run_job",
                "inputSchema": {"type": "object", "properties": definitions, "required": ["command"]},
                "env": "[redacted]",
            },
            {"name": "stored", "type": "stdio", "properties": {"command": "[redacted]"}},
            {"name": "value", "inputSchema": {"type": "object", "properties": {"command": "[redacted]"}}},
        ]
    }


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_management_tool_runs_native_route_dependency(management_app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", "widgets")

    def require_owner(request: Request) -> None:
        if _native_credential(request) != "admin-a":
            raise HTTPException(status_code=403, detail="not the resource owner")

    @management_app.get("/widgets", dependencies=[Depends(require_owner)], openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def widgets() -> dict[str, bool]:
        return {"available": True}

    with TestClient(management_app, base_url="http://localhost:4000") as client:
        for caller, expected in (("admin-a", 200), ("admin-b", 403)):
            headers: Final = {"Authorization": "Bearer " + caller, "Accept": "application/json, text/event-stream"}
            assert client.get("/widgets", headers=headers).status_code == expected
            result: Final = client.post("/admin/mcp", headers=headers, json={
                "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "widgets"},
            }).json()["result"]
            assert result["isError"] is (expected == 403)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize(
    "tools,read_only,blocked",
    [("list_keys", False, True), ("create_fallback", True, True), ("create_fallback", False, False)],
)
def test_direct_generated_write_respects_tool_policy(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch, tools: str, read_only: bool, blocked: bool
) -> None:
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", tools)
    monkeypatch.setenv("LITELLM_ADMIN_READ_ONLY", str(read_only))

    @management_app.post("/fallback", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def create_fallback(payload: KeyRequest) -> dict[str, str]:
        management_app.state.created_aliases.append(payload.key_alias)
        return {"model": payload.key_alias}

    with TestClient(management_app, base_url="http://localhost:4000") as client:
        response: Final = client.post(
            "/admin/mcp",
            headers={"Authorization": "Bearer " + "admin-a", "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "create_fallback", "arguments": {"key_alias": "primary"}},
            },
        )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["isError"] is blocked
    assert management_app.state.created_aliases == ([] if blocked else ["primary"])


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
def test_admin_mcp_dispatched_requests_ignore_rbac_roles(
    management_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import AsyncIterator, Mapping, Sequence
    from contextlib import asynccontextmanager

    from litellm.proxy.management.roles.authorize import permissions_from_roles
    from litellm.proxy.management.roles.permissions import Permission
    from tests.unit.proxy.management.roles.role_switch import switch_roles

    class _RoleDatabase:
        @property
        def writer_db(self) -> "_RoleDatabase":
            return self

        @asynccontextmanager
        async def tx(self, **limits: object) -> AsyncIterator["_RoleDatabase"]:
            yield self

        async def execute_raw(self, _query: str) -> int:
            return 0

        async def query_raw(self, _query: str, user_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
            return [{"role_id": "viewer", "permissions": [Permission.MCP_SERVER_READ.value], "user_id": user_ids[0]}]

    switch_roles(monkeypatch, True)
    monkeypatch.setattr(proxy_server, "prisma_client", _RoleDatabase())
    monkeypatch.setenv("LITELLM_ADMIN_TOOLS", "check_roles")

    caller: Final = UserAPIKeyAuth(user_id="admin-a", is_session_token=True)

    @management_app.get("/check-roles", openapi_extra=route_category(RouteCategory.MANAGEMENT))
    async def check_roles(request: Request) -> dict[str, list[str]]:
        granted: Final = await permissions_from_roles(request, caller)
        return {"permissions": sorted(permission.value for permission in granted)}

    headers: Final = {"Authorization": "Bearer " + "admin-a", "Accept": "application/json, text/event-stream"}
    with TestClient(management_app, base_url="http://localhost:4000") as client:
        direct: Final = client.get("/check-roles", headers=headers)
        assert direct.status_code == 200, direct.text
        assert direct.json() == {"permissions": [Permission.MCP_SERVER_READ.value]}

        via_mcp: Final = client.post(
            "/admin/mcp",
            headers=headers,
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "check_roles"}},
        )
        assert via_mcp.status_code == 200, via_mcp.text
        result: Final = via_mcp.json()["result"]
        assert not result["isError"], result
        assert json.loads(result["content"][0]["text"]) == {"permissions": []}
