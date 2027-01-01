# What is this?
## Unit tests for user_api_key_auth helper functions


import base64
import contextlib
import json
import logging
import time
import uuid
import warnings
from typing import Dict, Final, List, Mapping, Optional
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Depends, FastAPI, HTTPException, WebSocket, status
from fastapi import Request as FastAPIRequest
from pydantic import PydanticDeprecatedSince20
from starlette.datastructures import URL
from starlette.requests import Request as StarletteRequest
from starlette.types import Message

import litellm
import litellm.proxy
import litellm.proxy.proxy_server
from litellm._logging import verbose_proxy_logger
from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.proxy._types import (
    LiteLLM_AccessGroupTable,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_JWTAuth,
    LiteLLM_UserTable,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
)
from litellm.proxy.auth import auth_checks
from litellm.proxy.auth import user_api_key_auth as auth_module
from litellm.proxy.auth.customer_hierarchy_auth import (
    CustomerBudgetExceededError,
    resolve_customer_hierarchy,
)
from litellm.proxy.auth.impersonation import IMPERSONATE_USER_HEADER
from litellm.proxy.auth.user_api_key_auth import (
    UserAPIKeyAuth,
    _authorize_authenticated_request,
    get_api_key,
    get_api_key_from_custom_header,
    is_model_allowed_for_key,
    pass_through_key,
    user_api_key_auth,
    user_api_key_auth_builder,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.proxy_server import hash_token
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_ENDPOINT_MARKER
from litellm.types.proxy.auth.customer_hierarchy import (
    CustomerHierarchyAuth,
    CustomerRequestIdentity,
    CustomerScopeAuth,
)
from tests._master_key import MASTER_KEY
from tests.unit.proxy._prisma import prisma_with_empty_config
from tests.unit.proxy.auth._user_table import UserTable, prisma_over, user_row
from tests.unit.proxy.auth.test_auth_checks import _TEAM_B_INTERNAL_NAME, _router_where_team_b_shares_access_groups
from tests.unit.proxy.rust_auth_stores import (
    FakeTeamMembershipStore,
    FakeTeamStore,
    RustAuthStores,
    install_rust_auth_stores,
)
from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters


@pytest.fixture
def rust_auth_stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "denial,code,header",
    (
        ("scope", "403", "X-User-ID"),
        ("mismatch", "403", "X-Tenant-ID"),
        ("unknown", "403", "X-User-ID"),
        ("model", "403", None),
        ("model_budget", "403", None),
        ("budget", "422", None),
    ),
)
async def test_customer_identity_is_retained_only_after_ownership_authorization(
    monkeypatch: pytest.MonkeyPatch, denial: str, code: str, header: str | None
) -> None:
    server: Final = litellm.proxy.proxy_server
    cache: Final = UserApiKeyCache()
    hierarchy: Final = CustomerHierarchyAuth(
        customer_org_id="customer-org-b",
        customer_org_alias="customer-b",
        customer_team_id="customer-team-b",
        customer_member_id="customer-member-b",
        scopes=(
            CustomerScopeAuth(
                key="customer_org",
                entity_id="customer-org-b",
                spend=1,
                max_budget=10 if denial == "model" else 0,
                allowed_models=("other-model",) if denial in ("model", "model_budget") else (),
            ),
        ),
    )
    await cache.async_set_cache(key=AuthObject.customer_member("customer-member-b"), value=hierarchy)
    await cache.async_set_cache(
        key=AuthObject.customer_org_alias("customer-a"),
        value=CustomerHierarchyAuth(customer_org_id="customer-org-a", customer_org_alias="customer-a", scopes=()),
    )
    database: Final = MagicMock()
    database.db.litellm_customerorganizationtable.find_many = AsyncMock(return_value=[])
    monkeypatch.setattr(server, "prisma_client", database)
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(
        server,
        "general_settings",
        {"customer_member_id_header": "X-User-ID", "customer_org_alias_header": "X-Tenant-ID"},
    )
    identity: Final = UserAPIKeyAuth(
        token="verified-customer-key",
        metadata={
            "customer_org_id": "customer-org-b" if denial in ("budget", "model", "model_budget") else "customer-org-a"
        },
        customer_hierarchy=hierarchy,
    )
    headers: Final = ((b"x-user-id", b"customer-member-b"),) + (
        ((b"x-tenant-id", b"customer-a" if denial == "mismatch" else b"unknown-customer"),)
        if denial in ("mismatch", "unknown")
        else ()
    )
    request: Final = StarletteRequest({"type": "http", "method": "POST", "path": "/v1/responses", "headers": headers})
    with pytest.raises(ProxyException) as denied:
        await _authorize_authenticated_request(
            user_api_key_auth_obj=identity,
            request=request,
            request_data={"model": "qa-model", "input": "Hello"},
            route="/v1/responses",
            api_key="verified-customer-key",
        )
    assert denied.value.code == code
    assert header is None or denied.value.param == header
    assert identity.customer_hierarchy == (hierarchy if denial == "budget" else None)


@pytest.mark.asyncio
async def test_customer_admission_refuses_a_teamless_key_another_teams_deployment_through_a_levels_access_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server: Final = litellm.proxy.proxy_server
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.customer_member("customer-member-b"),
        value=CustomerHierarchyAuth(
            customer_org_id="customer-org-b",
            customer_member_id="customer-member-b",
            scopes=(
                CustomerScopeAuth(
                    key="customer_org",
                    entity_id="customer-org-b",
                    spend=1,
                    max_budget=10,
                    allowed_models=("nova-group",),
                ),
            ),
        ),
    )
    database: Final = MagicMock()
    database.db.litellm_customerorganizationtable.find_many = AsyncMock(return_value=[])
    monkeypatch.setattr(server, "prisma_client", database)
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "llm_router", _router_where_team_b_shares_access_groups())
    monkeypatch.setattr(server, "general_settings", {})
    request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": ((b"x-litellm-customer-member-id", b"customer-member-b"),),
        }
    )

    with pytest.raises(ProxyException) as denied:
        await _authorize_authenticated_request(
            UserAPIKeyAuth(token="verified-customer-key", metadata={"customer_org_id": "customer-org-b"}),
            request,
            {"model": _TEAM_B_INTERNAL_NAME, "input": "Hello"},
            "/v1/responses",
            "verified-customer-key",
        )

    assert (denied.value.code, denied.value.type) == ("403", ProxyErrorTypes.customer_model_access_denied)


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "allowed"), [("nova", True), (_TEAM_B_INTERNAL_NAME, False)])
async def test_a_teamless_personal_keys_owner_group_reaches_only_deployments_no_team_owns(
    monkeypatch: pytest.MonkeyPatch, model: str, allowed: bool
) -> None:
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user("key-owner"), value=LiteLLM_UserTable(user_id="key-owner", models=["nova-group"])
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", cache)

    may_call: Final = await is_model_allowed_for_key(
        model,
        UserAPIKeyAuth(api_key="hashed-key", models=[], user_id="key-owner"),
        _router_where_team_b_shares_access_groups(),
    )

    assert may_call is allowed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting", "configured_header", "expected_header"),
    (
        ("customer_member_id_header", "X-User-ID", "X-User-ID"),
        ("customer_org_alias_header", "X-Tenant-ID", "X-Tenant-ID"),
        ("customer_member_id_header", None, "x-litellm-customer-member-id"),
        ("customer_org_alias_header", None, "x-litellm-customer-org-alias"),
    ),
)
async def test_registration_denial_names_the_header_that_identifies_the_unknown_customer(
    monkeypatch: pytest.MonkeyPatch, setting: str, configured_header: str | None, expected_header: str
) -> None:
    server: Final = litellm.proxy.proxy_server
    database: Final = MagicMock()
    database.db.litellm_config.find_unique = AsyncMock(
        return_value=MagicMock(model_dump=lambda: {"param_value": {"auto_create_customers_without_app": False}})
    )
    database.db.litellm_customerorganizationtable.find_many = AsyncMock(return_value=[])
    database.db.litellm_customermembertable.find_unique = AsyncMock(return_value=None)
    monkeypatch.setattr(server, "prisma_client", database)
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "general_settings", {setting: configured_header} if configured_header else {})
    request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": ((expected_header.lower().encode(), b"unknown-customer"),),
        }
    )
    with pytest.raises(ProxyException) as denied:
        await _authorize_authenticated_request(
            UserAPIKeyAuth(token="verified-customer-key"),
            request,
            {"model": "qa-model", "input": "Hello"},
            "/v1/responses",
            "verified-customer-key",
        )
    assert (denied.value.code, denied.value.param, denied.value.message) == (
        "403",
        expected_header,
        f"Unknown customer in {expected_header}. Requests that belong to no app may not create customers.",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ("/v1/responses", "/v1/chat/completions", "/v1/messages"))
async def test_budget_denial_persists_the_hierarchy_used_by_the_common_resolver(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    server: Final = litellm.proxy.proxy_server
    cache: Final = UserApiKeyCache()
    hierarchy: Final = CustomerHierarchyAuth(
        customer_org_id="customer-org-b",
        customer_member_id="customer-member-b",
        scopes=(CustomerScopeAuth(key="customer_org", entity_id="customer-org-b", spend=1, max_budget=0.5),),
    )
    await cache.async_set_cache(key=AuthObject.customer_member("customer-member-b"), value=hierarchy)
    store: Final = FakeSpendCounters().store()
    await store.increment("spend:customer_org:customer-org-b:lifetime", 2)
    database: Final = MagicMock()
    monkeypatch.setattr(server, "prisma_client", database)
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "spend_counter_store", store)
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "general_settings", {})
    with pytest.raises(CustomerBudgetExceededError) as resolved:
        await resolve_customer_hierarchy(
            CustomerRequestIdentity(customer_member_id="customer-member-b"), database, cache, None, "qa-model", route
        )
    identity: Final = UserAPIKeyAuth(token="verified-customer-key")
    request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": route,
            "headers": ((b"x-litellm-customer-member-id", b"customer-member-b"),),
        }
    )
    with pytest.raises(ProxyException) as denied:
        await _authorize_authenticated_request(
            identity, request, {"model": "qa-model", "input": "Hello"}, route, "verified-customer-key"
        )
    assert denied.value.code == "422"
    assert identity.customer_hierarchy == resolved.value.customer_hierarchy


@pytest.mark.asyncio
@pytest.mark.parametrize("denied_scope", ("app_customer_org", "app_customer_member"))
async def test_app_budget_denial_retains_trusted_app_identity_for_failure_callbacks(
    monkeypatch: pytest.MonkeyPatch, denied_scope: str
) -> None:
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
    from litellm.proxy.management_helpers.apps import AppStore
    from litellm.types.proxy.management_endpoints.apps import (
        App,
        AppCreate,
        AppDefinition,
        AppOrganizationPut,
        AppResourceType,
    )
    from litellm.types.proxy.management_endpoints.customer_hierarchy import Budget
    from tests.unit.proxy.management_helpers.test_apps import AppDatabase, seed_resources

    server: Final = litellm.proxy.proxy_server
    database: Final = AppDatabase()
    store: Final = AppStore(database)
    await seed_resources(database)
    await store.put_definition(AppDefinition(resource_type=AppResourceType.TEAM))
    await database.litellm_customerorganizationtable.create({"customer_org_id": "org"})
    app: Final = await store.create(AppCreate(resource_id="chat"), "admin")
    assert isinstance(app, App)
    await store.put_organization(
        app.app_id,
        "org",
        AppOrganizationPut(
            budget_override=Budget(max_budget=0) if denied_scope == "app_customer_org" else None,
            customer_member_budget=Budget(max_budget=0) if denied_scope == "app_customer_member" else None,
        ),
        "admin",
    )
    hierarchy: Final = CustomerHierarchyAuth(
        customer_org_id="org",
        customer_member_id="member",
        scopes=(CustomerScopeAuth(key="customer_org", entity_id="org", spend=4, max_budget=100),),
    )
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(key=AuthObject.customer_member("member"), value=hierarchy)
    failure_hook: Final = AsyncMock(return_value=None)
    common_checks: Final = AsyncMock()
    monkeypatch.setattr(server, "prisma_client", MagicMock(db=database))
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "spend_counter_store", FakeSpendCounters().store())
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server.proxy_logging_obj, "post_call_failure_hook", failure_hook)
    monkeypatch.setattr(auth_module, "run_centralized_common_checks", common_checks)
    identity: Final = UserAPIKeyAuth(token="verified-customer-key", team_id="chat")
    request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": ((b"x-litellm-customer-member-id", b"member"),),
        }
    )
    with pytest.raises(ProxyException) as denied:
        await _authorize_authenticated_request(
            identity,
            request,
            {"model": "qa-model", "messages": []},
            "/v1/chat/completions",
            "verified-customer-key",
        )
    assert denied.value.code == "422"
    common_checks.assert_not_awaited()
    failure_hook.assert_awaited_once()
    assert failure_hook.await_args is not None
    callback_auth: Final = failure_hook.await_args.kwargs["user_api_key_dict"]
    assert isinstance(callback_auth, UserAPIKeyAuth)
    callback_hierarchy: Final = callback_auth.customer_hierarchy
    assert callback_hierarchy is not None and callback_hierarchy.app_id == app.app_id
    assert callback_hierarchy.customer_org_id == "org" and callback_hierarchy.customer_member_id == "member"
    assert any(scope.key == denied_scope and scope.max_budget == 0 for scope in callback_hierarchy.scopes)
    metadata: Final = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(callback_auth)
    assert metadata.get("user_api_key_app_id") == app.app_id
    assert all(row.model_dump().get("spend", 0) == 0 for row in database.litellm_appcustomerorgtable.rows.values())
    assert all(row.model_dump().get("spend", 0) == 0 for row in database.litellm_appcustomermembertable.rows.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("resource_type", ("team", "project", "virtual_key"))
@pytest.mark.parametrize("configured", (False, True))
async def test_overall_app_budget_applies_without_customer_or_app_headers(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    resource_type: str,
    configured: bool,
) -> None:
    from fastapi import Depends, FastAPI
    from fastapi.responses import JSONResponse

    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj
    from litellm.proxy.management_helpers.apps import AppStore
    from litellm.types.proxy.management_endpoints.apps import App, AppCreate, AppDefinition, AppResourceType
    from litellm.types.proxy.management_endpoints.customer_hierarchy import Budget
    from tests.unit.proxy.management_helpers.test_apps import AppDatabase, seed_resources

    server: Final = litellm.proxy.proxy_server
    key: Final = "sk-app-budget-bound"
    token: Final = hash_token(key)
    database: Final = AppDatabase()
    store: Final = AppStore(database)
    await seed_resources(database)
    await database.litellm_verificationtoken.update(where={"token": "token-a"}, data={"token": token})
    selected_type: Final = AppResourceType(resource_type)
    resource: Final = (await store.resources(0, 100, selected_type))[0]
    if configured:
        await store.put_definition(AppDefinition(resource_type=selected_type))
        binding: Final = await store.create(
            AppCreate(resource_id=resource.resource_id, budget=Budget(max_budget=0)), "admin"
        )
        assert isinstance(binding, App)
    rust_auth_stores.key.rows[token] = {"token": token, "team_id": "chat", "project_id": "project"}
    cache: Final = UserApiKeyCache()
    cache.set_cache(AuthObject.team("chat"), LiteLLM_TeamTableCachedObj(team_id="chat"))
    cache.set_cache(AuthObject.project("project"), LiteLLM_ProjectTableCachedObj(project_id="project", team_id="chat"))
    common_checks: Final = AsyncMock()
    monkeypatch.setattr(server, "master_key", MASTER_KEY)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "prisma_client", MagicMock(db=database))
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "user_custom_auth", None)
    monkeypatch.setattr(server, "spend_counter_store", FakeSpendCounters().store())
    monkeypatch.setattr(server.proxy_logging_obj, "post_call_failure_hook", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_module, "run_centralized_common_checks", common_checks)
    app: Final = FastAPI()

    @app.post("/chat/completions")
    async def endpoint(auth: UserAPIKeyAuth = Depends(user_api_key_auth)) -> dict[str, object]:
        return {"app_id": auth.customer_hierarchy.app_id if auth.customer_hierarchy is not None else None}

    async def budget_error(request: FastAPIRequest, error: Exception) -> JSONResponse:
        assert isinstance(error, ProxyException)
        return JSONResponse(status_code=int(error.code), content={"error": error.message})

    app.add_exception_handler(ProxyException, budget_error)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as http:
        response: Final = await http.post(
            "/chat/completions",
            json={"model": "qa-model", "messages": []},
            headers={"Authorization": f"Bearer {key}"},
        )
    if configured:
        assert response.status_code == 422
        assert "ExceededBudget: app=" in response.json()["error"]
        common_checks.assert_not_awaited()
    else:
        assert response.status_code == 200 and response.json() == {"app_id": None}
        common_checks.assert_awaited_once()
    assert rust_auth_stores.key.lookups == [(token, False)]
    assert not database.litellm_appcustomerorgtable.rows and not database.litellm_appcustomermembertable.rows


class Request:
    def __init__(self, client_ip: Optional[str] = None, headers: Optional[dict] = None):
        self.client = MagicMock()
        self.client.host = client_ip
        self.headers: Dict[str, str] = {}


def test_custom_header_auth_logs_names_without_provider_or_gateway_credentials(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway: Final = "test-gateway-credential"
    provider: Final = "test-cursor-credential"
    request: Final = StarletteRequest(
        {
            "type": "http",
            "headers": [
                (b"x-litellm-api-key", f"Bearer {gateway}".encode()),
                (b"authorization", f"Bearer {provider}".encode()),
            ],
        }
    )
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    with caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name):
        assert get_api_key_from_custom_header(request, "x-litellm-api-key") == gateway
    assert "header_names" in caplog.text
    assert provider not in caplog.text
    assert gateway not in caplog.text


JWKS_URL: Final = "https://idp.example/jwks"
JWT_SIGNING_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class _Jwks:
    async def get(self, url: str, params: object = None, headers: object = None) -> httpx.Response:
        key: Final = jwt.algorithms.RSAAlgorithm.to_jwk(JWT_SIGNING_KEY.public_key(), as_dict=True)
        return httpx.Response(200, json={"keys": [{**key, "kid": "k1"}]}, request=httpx.Request("GET", url))


def _signed_jwt(claims: dict[str, object]) -> str:
    return jwt.encode(
        {"exp": int(time.time()) + 600, **claims}, JWT_SIGNING_KEY, algorithm="RS256", headers={"kid": "k1"}
    )


def _serve_jwks(monkeypatch: pytest.MonkeyPatch, litellm_jwtauth: LiteLLM_JWTAuth) -> None:
    monkeypatch.setenv("JWT_PUBLIC_KEY_URL", JWKS_URL)
    server: Final = litellm.proxy.proxy_server
    monkeypatch.setattr(server, "jwt_http_handler", _Jwks())
    monkeypatch.setattr(server, "litellm_jwtauth", litellm_jwtauth)
    monkeypatch.setattr(server, "general_settings", {"enable_jwt_auth": True})
    monkeypatch.setattr(server, "premium_user", True)
    monkeypatch.setattr(server, "prisma_client", None)


@pytest.mark.asyncio
async def test_configured_authorization_jwt_reaches_copilot_token_exchange(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.microsoft_365_copilot.chat.handler import completion
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
    from litellm.types.utils import ModelResponse

    server: Final = litellm.proxy.proxy_server
    _serve_jwks(monkeypatch, LiteLLM_JWTAuth(admin_jwt_scope="proxy-admin", admin_allowed_routes=["openai_routes"]))
    settings: Final = {"enable_jwt_auth": True, "litellm_key_header_name": "Authorization"}
    monkeypatch.setattr(server, "general_settings", settings)
    token: Final = _signed_jwt({"sub": "copilot-caller", "scope": "proxy-admin"})
    request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"authorization", f"Bearer {token}".encode())],
        }
    )
    auth: Final = await user_api_key_auth_builder(
        request=request,
        api_key=None,
        azure_api_key_header="",
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        request_data={},
    )
    assert auth_module.is_iap_authenticated(request)
    data: Final = await add_litellm_data_to_request(
        data={"model": "copilot", "messages": []},
        request=request,
        user_api_key_dict=auth,
        proxy_config=server.proxy_config,
        general_settings=settings,
    )
    graph_token: Final = uuid.uuid4().hex

    def upstream(call: httpx.Request) -> httpx.Response:
        if call.url.host == "idp.example":
            assert parse_qs(call.content.decode())["assertion"] == [token]
            return httpx.Response(200, json={"access_token": graph_token, "expires_in": 3600})
        assert call.headers["authorization"] == f"Bearer {graph_token}"
        if call.url.path == "/beta/copilot/conversations":
            return httpx.Response(201, json={"id": "test-conversation"})
        return httpx.Response(200, json={"messages": [{"text": "Copilot reply"}]})

    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        response: Final = completion(
            model="microsoft_365_copilot/chat",
            messages=[{"role": "user", "content": "Hello"}],
            api_key=None,
            litellm_params={
                "token_exchange_endpoint": "https://idp.example/token",
                "token_exchange_profile": "jwt_bearer_obo",
                "client_id": "integration-client",
                "client_secret": uuid.uuid4().hex,
            },
            optional_params={},
            secret_fields=data["secret_fields"],
            client=HTTPHandler(client=client),
        )
    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "Copilot reply"


@pytest.mark.asyncio
@pytest.mark.parametrize("team_source", ("claim", "header", "alias"))
async def test_unknown_jwt_team_returns_generic_auth_error(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores, team_source: str
) -> None:
    server: Final = litellm.proxy.proxy_server
    unknown_team: Final = "unknown-credential-team"
    _serve_jwks(
        monkeypatch,
        LiteLLM_JWTAuth(
            team_id_jwt_field="cid" if team_source != "alias" else None,
            team_alias_jwt_field="team_alias" if team_source == "alias" else None,
        ),
    )
    monkeypatch.setattr(server, "master_key", MASTER_KEY)
    monkeypatch.setattr(server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    token: Final = _signed_jwt({"team_alias" if team_source == "alias" else "cid": unknown_team})
    app: Final = FastAPI()
    app.add_exception_handler(ProxyException, server.openai_exception_handler)

    @app.post("/v1/chat/completions")
    async def endpoint(auth: UserAPIKeyAuth = Depends(user_api_key_auth)) -> dict[str, object]:
        return {"team_id": auth.team_id}

    headers: Final = {
        "Authorization": f"Bearer {token}",
        **({"x-litellm-team-id": unknown_team} if team_source == "header" else {}),
    }
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
        response: Final = await client.post("/v1/chat/completions", json={"model": "qa-model"}, headers=headers)

    assert response.status_code == 401, response.text
    assert response.json()["error"]["type"] == "auth_error", response.text
    assert response.json()["error"]["message"] == "Authentication Error, invalid credentials", response.text
    assert "doesn't exist" not in response.text
    assert unknown_team not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,fallbacks,allowed", (("model-a", [], True), ("model-b", [], False), ("model-a", ["model-b"], False))
)
async def test_virtual_key_model_policy_on_first_lookup_and_cache_hit(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    model: str,
    fallbacks: list[str],
    allowed: bool,
) -> None:
    server: Final = litellm.proxy.proxy_server
    cache: Final = UserApiKeyCache()
    key: Final = "sk-central-model-check"
    rust_auth_stores.key.rows[server.hash_token(key)] = {"token": server.hash_token(key), "models": ["model-a"]}
    monkeypatch.setattr(server, "master_key", MASTER_KEY)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "user_custom_auth", None)
    for _ in range(2):
        request: Final = StarletteRequest(
            {"type": "http", "method": "POST", "path": "/chat/completions", "headers": []},
            receive=AsyncMock(
                return_value={
                    "type": "http.request",
                    "body": json.dumps({"model": model, "fallbacks": fallbacks}).encode(),
                    "more_body": False,
                }
            ),
        )
        if allowed:
            identity: Final = await user_api_key_auth(request=request, api_key=f"Bearer {key}")
            assert identity.models == ["model-a"]
        else:
            with pytest.raises(ProxyException) as denied:
                await user_api_key_auth(request=request, api_key=f"Bearer {key}")
            assert denied.value.code == "403"
            assert "model-b" in denied.value.message
    assert rust_auth_stores.key.lookups == [(server.hash_token(key), False)]


@pytest.mark.asyncio
async def test_the_endpoint_reads_the_auth_its_dependency_resolved(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    from fastapi import Depends, FastAPI

    from litellm.proxy.request_auth_context import REQUEST_AUTH

    server: Final = litellm.proxy.proxy_server
    key: Final = "sk-request-auth"
    rust_auth_stores.key.rows[server.hash_token(key)] = {"token": server.hash_token(key), "key_alias": "alias-a"}
    monkeypatch.setattr(server, "master_key", MASTER_KEY)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "user_custom_auth", None)
    app: Final = FastAPI()

    @app.post("/chat/completions")
    async def endpoint(auth: UserAPIKeyAuth = Depends(user_api_key_auth)) -> dict[str, object]:
        bound: Final = REQUEST_AUTH.get()
        return {"same": bound is auth, "key_alias": None if bound is None else bound.key_alias}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
        response: Final = await client.post(
            "/chat/completions", json={"model": "m"}, headers={"Authorization": f"Bearer {key}"}
        )
    assert response.json() == {"same": True, "key_alias": "alias-a"}


@pytest.mark.asyncio
async def test_scim_deactivation_precedes_central_key_model_denial(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    server: Final = litellm.proxy.proxy_server
    key: Final = "sk-deactivated-owner"
    cache: Final = UserApiKeyCache()
    rust_auth_stores.key.rows[server.hash_token(key)] = {
        "token": server.hash_token(key),
        "models": ["model-a"],
        "user_id": "inactive-owner",
    }
    cache.set_cache(
        AuthObject.user("inactive-owner"),
        LiteLLM_UserTable(user_id="inactive-owner", metadata={"scim_active": False}),
        model_type=LiteLLM_UserTable,
    )
    monkeypatch.setattr(server, "master_key", MASTER_KEY)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "user_custom_auth", None)
    request: Final = StarletteRequest(
        {"type": "http", "method": "POST", "path": "/chat/completions", "headers": []},
        receive=AsyncMock(return_value={"type": "http.request", "body": b'{"model":"model-b"}'}),
    )
    with pytest.raises(ProxyException) as denied:
        await user_api_key_auth(request=request, api_key=f"Bearer {key}")
    assert denied.value.code == "401"
    assert "deactivated via SCIM" in denied.value.message


@pytest.mark.asyncio
async def test_restricted_key_model_list_denial_names_the_denied_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server: Final = litellm.proxy.proxy_server
    cache: Final = UserApiKeyCache()
    group: Final = LiteLLM_AccessGroupTable(
        access_group_id="science-id", access_group_name="science", access_model_names=["model-a"]
    )
    cache.set_cache(AuthObject.access_group_rule_name("science"), group, model_type=LiteLLM_AccessGroupTable)
    cache.set_cache(AuthObject.access_group("science-id"), group, model_type=LiteLLM_AccessGroupTable)
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(
        server,
        "general_settings",
        {"access_group_rules": [{"attribute": "user_id", "equals": "science", "access_group": "science"}]},
    )
    monkeypatch.setattr(server, "llm_router", None)
    identity: Final = UserAPIKeyAuth(user_id="science", models=["model-a"])
    request: Final = StarletteRequest({"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    with pytest.raises(ProxyException) as denied:
        await _authorize_authenticated_request(
            identity,
            request,
            {"model": ["model-a", "model-b"]},
            "/chat/completions",
            "synthetic",
            force_virtual_key_checks=True,
        )
    assert denied.value.code == "403"
    assert "model-b" in denied.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,enabled,allowed",
    (("group-model", True, True), ("outside", True, False), ("group-model", False, False), ("explicit", False, True)),
)
async def test_user_access_group_rules_are_enforced_at_central_authorization(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    enabled: bool,
    allowed: bool,
) -> None:
    server: Final = litellm.proxy.proxy_server
    cache: Final = UserApiKeyCache()
    group: Final = LiteLLM_AccessGroupTable(
        access_group_id="science-id", access_group_name="science", access_model_names=["group-model"]
    )
    cache.set_cache(AuthObject.access_group_rule_name("science"), group, model_type=LiteLLM_AccessGroupTable)
    cache.set_cache(AuthObject.access_group("science-id"), group, model_type=LiteLLM_AccessGroupTable)
    cache.set_cache(AuthObject.user("science"), LiteLLM_UserTable(user_id="science"), model_type=LiteLLM_UserTable)
    monkeypatch.setattr(
        server,
        "general_settings",
        {"access_group_rules": [{"attribute": "user_id", "equals": "science", "access_group": "science"}]}
        if enabled
        else {},
    )
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "user_custom_auth", None)
    principal: Final = UserAPIKeyAuth(models=["explicit"], user_id="science")
    request: Final = StarletteRequest({"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    if allowed:
        assert (
            await _authorize_authenticated_request(
                principal, request, {"model": model}, "/chat/completions", "synthetic", force_virtual_key_checks=True
            )
            is None
        )
        assert principal.access_group_ids == (["science-id"] if enabled else None)
    else:
        with pytest.raises(ProxyException, match="model"):
            await _authorize_authenticated_request(
                principal, request, {"model": model}, "/chat/completions", "synthetic", force_virtual_key_checks=True
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("rule_matches", (True, False))
async def test_access_group_rule_grants_keep_the_team_aliases_of_an_identity_without_a_key(
    monkeypatch: pytest.MonkeyPatch, rule_matches: bool
) -> None:
    server: Final = litellm.proxy.proxy_server
    cache: Final = UserApiKeyCache()
    group: Final = LiteLLM_AccessGroupTable(
        access_group_id="science-id", access_group_name="science", access_model_names=["model-x"]
    )
    cache.set_cache(AuthObject.access_group_rule_name("science"), group, model_type=LiteLLM_AccessGroupTable)
    cache.set_cache(AuthObject.access_group("science-id"), group, model_type=LiteLLM_AccessGroupTable)
    cache.set_cache(AuthObject.user("science"), LiteLLM_UserTable(user_id="science"), model_type=LiteLLM_UserTable)
    monkeypatch.setattr(
        server,
        "general_settings",
        {
            "access_group_rules": [
                {"attribute": "user_id", "equals": "science" if rule_matches else "other", "access_group": "science"}
            ]
        },
    )
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(
        server,
        "llm_router",
        litellm.Router(
            model_list=[
                {"model_name": name, "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "test-api-key"}}
                for name in ("model-x", "model-a")
            ]
        ),
    )
    monkeypatch.setattr(server, "user_custom_auth", None)
    principal: Final = UserAPIKeyAuth(
        user_id="science", team_id="team-1", team_models=["model-x"], team_model_aliases={"team-alias": "model-a"}
    )
    request: Final = StarletteRequest({"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})

    assert (
        await _authorize_authenticated_request(
            principal, request, {"model": "team-alias"}, "/chat/completions", "synthetic"
        )
        is None
    )


@pytest.mark.parametrize(
    "allowed_ips, client_ip, expected_result",
    [
        (None, "127.0.0.1", True),  # No IP restrictions, should be allowed
        (["127.0.0.1"], "127.0.0.1", True),  # IP in allowed list
        (["192.168.1.1"], "127.0.0.1", False),  # IP not in allowed list
        ([], "127.0.0.1", False),  # Empty allowed list, no IP should be allowed
        (["192.168.1.1", "10.0.0.1"], "10.0.0.1", True),  # IP in allowed list
        (
            ["192.168.1.1"],
            None,
            False,
        ),  # Request with no client IP should not be allowed
    ],
)
def test_check_valid_ip(allowed_ips: Optional[List[str]], client_ip: Optional[str], expected_result: bool):
    from litellm.proxy.auth.auth_utils import _check_valid_ip

    request = Request(client_ip)

    assert _check_valid_ip(allowed_ips, request)[0] == expected_result  # type: ignore


# test x-forwarder for is used when user has opted in


@pytest.mark.parametrize(
    "allowed_ips, client_ip, expected_result",
    [
        (None, "127.0.0.1", True),  # No IP restrictions, should be allowed
        (["127.0.0.1"], "127.0.0.1", True),  # IP in allowed list
        (["192.168.1.1"], "127.0.0.1", False),  # IP not in allowed list
        ([], "127.0.0.1", False),  # Empty allowed list, no IP should be allowed
        (["192.168.1.1", "10.0.0.1"], "10.0.0.1", True),  # IP in allowed list
        (
            ["192.168.1.1"],
            None,
            False,
        ),  # Request with no client IP should not be allowed
    ],
)
def test_check_valid_ip_sent_with_x_forwarded_for(
    allowed_ips: Optional[List[str]], client_ip: Optional[str], expected_result: bool
):
    from litellm.proxy.auth.auth_utils import _check_valid_ip

    request = Request(client_ip, headers={"X-Forwarded-For": client_ip})

    assert _check_valid_ip(allowed_ips, request, use_x_forwarded_for=True)[0] == expected_result  # type: ignore


@pytest.mark.asyncio
async def test_check_blocked_team():
    """
    cached valid_token obj has team_blocked = true

    cached team obj has team_blocked = false

    assert team is not blocked
    """
    import asyncio
    import time

    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import (
        LiteLLM_TeamTable,
        LiteLLM_TeamTableCachedObj,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    _team_id = "1234"
    user_key = "sk-98765678"

    valid_token = UserAPIKeyAuth(
        team_id=_team_id,
        team_blocked=True,
        token=hash_token(user_key),
        last_refreshed_at=time.time(),
    )
    await asyncio.sleep(1)
    team_obj = LiteLLM_TeamTableCachedObj(team_id=_team_id, blocked=False, tpm_limit=123, last_refreshed_at=time.time())
    hashed_token = hash_token(user_key)
    print(f"STORING TOKEN UNDER KEY={hashed_token}")
    user_api_key_cache.set_cache(key=AuthObject.virtual_key(hashed_token), value=valid_token)
    user_api_key_cache.set_cache(key=AuthObject.team(_team_id), value=team_obj)

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())

    request = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    request._url = URL(url="/chat/completions")

    with warnings.catch_warnings():
        warnings.simplefilter("error", PydanticDeprecatedSince20)
        result = await user_api_key_auth(request=request, api_key="Bearer " + user_key)

    assert result.team_blocked is False
    assert result.team_tpm_limit == 123


@pytest.mark.asyncio
async def test_team_object_has_object_permission_id(monkeypatch):
    """
    Ensure the team object passed into common_checks contains the team's object_permission_id.
    """
    import asyncio
    import time

    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    team_id = "team-vector"
    permission_id = "perm-vector-123"
    user_key = "sk-98765678"
    hashed_key = hash_token(user_key)

    valid_token = UserAPIKeyAuth(
        team_id=team_id,
        token=hashed_key,
        last_refreshed_at=time.time(),
        team_object_permission_id=permission_id,
        team_models=["gpt-4o"],
    )
    user_api_key_cache.set_cache(key=AuthObject.virtual_key(hashed_key), value=valid_token)
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            team=FakeTeamStore(
                rows={team_id: {"team_id": team_id, "object_permission_id": permission_id, "models": ["gpt-4o"]}}
            )
        ),
    )

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())

    request = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    request._url = URL(url="/chat/completions")

    with patch("litellm.proxy.auth.user_api_key_auth.common_checks", new_callable=AsyncMock) as mock_common_checks:
        mock_common_checks.return_value = True
        await user_api_key_auth(request=request, api_key="Bearer " + user_key)

        assert mock_common_checks.await_args is not None
        team_object = mock_common_checks.await_args.kwargs.get("team_object")
        assert team_object is not None
        assert team_object.object_permission_id == permission_id


@pytest.mark.parametrize(
    "user_role, expected_role",
    [
        ("app_user", "internal_user"),
        ("internal_user", "internal_user"),
        ("proxy_admin_viewer", "proxy_admin_viewer"),
    ],
)
@pytest.mark.asyncio
async def test_returned_user_api_key_auth(user_role, expected_role):
    from datetime import datetime

    from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles
    from litellm.proxy.auth.user_api_key_auth import return_user_api_key_auth_obj

    new_obj = await return_user_api_key_auth_obj(
        user_obj=LiteLLM_UserTable(user_role=user_role, user_id="", max_budget=None, user_email=""),
        api_key="hello-world",
        parent_otel_span=None,
        valid_token_dict={},
        route="/chat/completion",
        start_time=datetime.now(),
    )

    assert new_obj.user_role == expected_role


class _NoMembershipRowPrisma:
    """A connected client whose only Prisma read is the empty gateway config: team and membership rows come
    from the Rust store fakes, which find no membership row."""

    def __init__(self) -> None:
        self.db: Final = prisma_with_empty_config().db


@pytest.mark.parametrize("key_ownership", ["user_key", "team_key"])
@pytest.mark.asyncio
async def test_aaauser_personal_budgets(key_ownership, monkeypatch):
    """
    Set a personal budget on a user

    - have it only apply when key belongs to user -> raises BudgetExceededError
    - if key belongs to team, have key respect team budget -> allows call to go through
    """
    import asyncio
    import time

    from fastapi import Request
    from starlette.datastructures import URL

    import litellm
    from litellm.proxy._types import (
        LiteLLM_UserTable,
        ProxyErrorTypes,
        ProxyException,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    _user_id = "1234"
    user_key = "sk-98765678"

    if key_ownership == "user_key":
        valid_token = UserAPIKeyAuth(
            token=hash_token(user_key),
            last_refreshed_at=time.time(),
            user_id=_user_id,
            spend=20,
        )
    elif key_ownership == "team_key":
        valid_token = UserAPIKeyAuth(
            token=hash_token(user_key),
            last_refreshed_at=time.time(),
            user_id=_user_id,
            team_id="my-special-team",
            team_max_budget=100,
            team_models=["gpt-4o"],
            spend=20,
        )

    user_obj = LiteLLM_UserTable(user_id=_user_id, spend=11, max_budget=10, user_email="")
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            team=FakeTeamStore(
                rows={"my-special-team": {"team_id": "my-special-team", "max_budget": 100, "models": ["gpt-4o"]}}
            )
        ),
    )
    user_api_key_cache.set_cache(key=AuthObject.virtual_key(hash_token(user_key)), value=valid_token)
    user_api_key_cache.set_cache(key=AuthObject.user(_user_id), value=user_obj)

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", _NoMembershipRowPrisma())

    request = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    request._url = URL(url="/chat/completions")

    test_user_cache = getattr(litellm.proxy.proxy_server, "user_api_key_cache")

    assert (
        test_user_cache.get_cache(key=AuthObject.virtual_key(hash_token(user_key)), model_type=UserAPIKeyAuth)
        == valid_token
    )

    if key_ownership == "user_key":
        with pytest.raises(ProxyException) as exc_info:
            await user_api_key_auth(request=request, api_key="Bearer " + user_key)
        assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
    else:
        await user_api_key_auth(request=request, api_key="Bearer " + user_key)


async def _key_auth_outcome(request: StarletteRequest, api_key: str) -> UserAPIKeyAuth | ProxyException:
    try:
        return await user_api_key_auth(request=request, api_key=api_key)
    except ProxyException as denied:
        return denied


@pytest.mark.parametrize(
    ("general_settings", "mapped_owner_spend", "expected"),
    [
        ({"strip_user_id_affixes": [{"suffix": "_example"}]}, 11, ProxyErrorTypes.budget_exceeded),
        ({"strip_user_id_affixes": [{"suffix": "_example"}]}, 1, ("a1", "a1_example")),
        ({}, 11, ("a1_example", None)),
    ],
    ids=["rule_set_hits_the_mapped_users_budget", "rule_set_charges_the_mapped_user", "rule_unset_keeps_the_owner"],
)
@pytest.mark.asyncio
async def test_a_key_owned_by_an_affixed_user_id_is_budgeted_and_charged_as_the_user_the_rule_maps_it_to(
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, object],
    mapped_owner_spend: float,
    expected: ProxyErrorTypes | tuple[str, str | None],
) -> None:
    from litellm.proxy import proxy_server

    key: Final = "sk-affixed-owner"
    cache: Final = UserApiKeyCache()
    cache.set_cache(
        key=AuthObject.virtual_key(hash_token(key)),
        value=UserAPIKeyAuth(token=hash_token(key), last_refreshed_at=time.time(), user_id="a1_example"),
    )
    cache.set_cache(
        key=AuthObject.user("a1"),
        value=LiteLLM_UserTable(user_id="a1", spend=mapped_owner_spend, max_budget=10, user_email=""),
    )
    cache.set_cache(
        key=AuthObject.user("a1_example"),
        value=LiteLLM_UserTable(user_id="a1_example", spend=0, max_budget=10, user_email=""),
    )
    install_rust_auth_stores(monkeypatch)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "prisma_client", _NoMembershipRowPrisma())
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    request: Final = StarletteRequest(
        scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []}
    )

    outcome: Final = await _key_auth_outcome(request, f"Bearer {key}")

    assert (
        outcome.type if isinstance(outcome, ProxyException) else (outcome.user_id, outcome.original_user_id)
    ) == expected


def _membership(user_id: str, spend: float, rpm_limit: int, tpm_limit: int) -> Mapping[str, object]:
    return {
        "user_id": user_id,
        "team_id": "t1",
        "spend": spend,
        "budget_id": f"budget-{user_id}",
        "litellm_budget_table": {"max_budget": 10, "rpm_limit": rpm_limit, "tpm_limit": tpm_limit},
    }


@pytest.mark.parametrize(
    ("general_settings", "mapped_spend", "stored_spend", "expected"),
    [
        ({"strip_user_id_affixes": [{"suffix": "_example"}]}, 1, 11, ("a1", 1, 7, 70)),
        ({"strip_user_id_affixes": [{"suffix": "_example"}]}, 11, 1, ProxyErrorTypes.budget_exceeded),
        ({}, 11, 1, ("a1_example", 1, 3, 30)),
    ],
    ids=["rule_set_takes_the_mapped_users_limits", "rule_set_hits_the_mapped_users_budget", "rule_unset_keeps_the_owners"],
)
@pytest.mark.asyncio
async def test_a_team_key_owned_by_an_affixed_user_id_is_held_to_the_mapped_users_team_membership(
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, object],
    mapped_spend: float,
    stored_spend: float,
    expected: ProxyErrorTypes | tuple[str, float, int, int],
) -> None:
    from litellm.proxy import proxy_server

    key: Final = "sk-affixed-team-owner"
    cache: Final = UserApiKeyCache()
    cache.set_cache(
        key=AuthObject.virtual_key(hash_token(key)),
        value=UserAPIKeyAuth(
            token=hash_token(key),
            last_refreshed_at=time.time(),
            user_id="a1_example",
            team_id="t1",
            team_member_spend=stored_spend,
            team_member_rpm_limit=3,
            team_member_tpm_limit=30,
        ),
    )
    for user_id in ("a1", "a1_example"):
        cache.set_cache(
            key=AuthObject.user(user_id),
            value=LiteLLM_UserTable(user_id=user_id, spend=0, max_budget=100, user_email=""),
        )
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            team=FakeTeamStore(
                rows={
                    "t1": {
                        "team_id": "t1",
                        "members_with_roles": [{"user_id": "a1", "role": "user"}, {"user_id": "a1_example", "role": "user"}],
                    }
                }
            ),
            team_membership=FakeTeamMembershipStore(
                rows={
                    ("a1", "t1"): _membership("a1", mapped_spend, 7, 70),
                    ("a1_example", "t1"): _membership("a1_example", stored_spend, 3, 30),
                }
            ),
        ),
    )
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "prisma_client", _NoMembershipRowPrisma())
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    loaded: Final = proxy_server.ProxyConfig()
    loaded._load_yaml_settings_stores({"general_settings": general_settings})
    monkeypatch.setattr(proxy_server, "proxy_config", loaded)
    request: Final = StarletteRequest(
        scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []}
    )

    outcome: Final = await _key_auth_outcome(request, f"Bearer {key}")

    assert (
        outcome.type
        if isinstance(outcome, ProxyException)
        else (
            outcome.user_id,
            outcome.team_member_spend,
            outcome.team_member_rpm_limit,
            outcome.team_member_tpm_limit,
        )
    ) == expected


@pytest.mark.parametrize(
    ("sent_as_active", "expected"),
    [(True, "a1"), (False, ProxyErrorTypes.auth_error)],
    ids=["sent_as_id_active", "sent_as_id_deactivated"],
)
@pytest.mark.asyncio
async def test_a_session_token_minted_for_a_mapped_user_is_refused_once_the_id_it_was_sent_as_is_deactivated(
    monkeypatch: pytest.MonkeyPatch,
    sent_as_active: bool,
    expected: ProxyErrorTypes | str,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

    rule: Final = {"strip_user_id_affixes": [{"suffix": "_example"}]}
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-mapped-session")
    session: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        user_info=LiteLLM_UserTable(user_id="a1", user_role=LitellmUserRoles.INTERNAL_USER.value),
        original_user_id="a1_example",
    )
    cache: Final = UserApiKeyCache()
    cache.set_cache(key=AuthObject.user("a1"), value=LiteLLM_UserTable(user_id="a1", spend=0, user_email=""))
    cache.set_cache(
        key=AuthObject.user("a1_example"),
        value=LiteLLM_UserTable(user_id="a1_example", spend=0, user_email="", metadata={"scim_active": sent_as_active}),
    )
    install_rust_auth_stores(monkeypatch)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "prisma_client", _NoMembershipRowPrisma())
    monkeypatch.setattr(proxy_server, "general_settings", rule)
    loaded: Final = proxy_server.ProxyConfig()
    loaded._load_yaml_settings_stores({"general_settings": rule})
    monkeypatch.setattr(proxy_server, "proxy_config", loaded)
    request: Final = StarletteRequest(
        scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []}
    )

    outcome: Final = await _key_auth_outcome(request, f"Bearer {session}")

    assert (outcome.type if isinstance(outcome, ProxyException) else outcome.user_id) == expected


@pytest.mark.parametrize(
    ("session_user_id", "sent_as", "expected"),
    [("ext-a1", "ext-a1_example", "ext-a1"), ("a1", "ext-a1", ProxyErrorTypes.budget_exceeded)],
    ids=["mapped_to_an_id_another_rule_still_matches", "mapped_to_the_user_over_budget"],
)
@pytest.mark.asyncio
async def test_a_session_token_minted_for_a_mapped_user_is_held_to_that_users_own_per_model_budget(
    monkeypatch: pytest.MonkeyPatch,
    session_user_id: str,
    sent_as: str,
    expected: ProxyErrorTypes | str,
) -> None:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy._types import Litellm_EntityType
    from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
    from litellm.proxy.hooks.model_max_budget_limiter import (
        PROXY_VirtualKeyModelMaxBudgetLimiter,
        model_budget_spend_cache_key,
    )

    rules: Final = {"strip_user_id_affixes": [{"suffix": "_example"}, {"prefix": "ext-"}]}
    budget: Final = {"gpt-4o": {"budget_limit": 1.0, "time_period": "1d"}}
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-mapped-session-budget")
    session: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        user_info=LiteLLM_UserTable(user_id=session_user_id, user_role=LitellmUserRoles.INTERNAL_USER.value),
        original_user_id=sent_as,
    )
    cache: Final = UserApiKeyCache()
    for user_id in ("a1", "ext-a1", "ext-a1_example"):
        cache.set_cache(
            key=AuthObject.user(user_id),
            value=LiteLLM_UserTable(user_id=user_id, spend=0, user_email="", model_max_budget=budget),
        )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    await limiter.dual_cache.async_set_cache(
        key=model_budget_spend_cache_key(Litellm_EntityType.USER, "a1", "gpt-4o", "1d"), value=5.0
    )
    install_rust_auth_stores(monkeypatch)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "prisma_client", _NoMembershipRowPrisma())
    monkeypatch.setattr(proxy_server, "general_settings", rules)
    monkeypatch.setattr(proxy_server, "model_max_budget_limiter", limiter)
    loaded: Final = proxy_server.ProxyConfig()
    loaded._load_yaml_settings_stores({"general_settings": rules})
    monkeypatch.setattr(proxy_server, "proxy_config", loaded)
    body: Final = json.dumps({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}).encode()

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    request: Final = StarletteRequest(
        scope={
            "type": "http",
            "method": "POST",
            "path": "/chat/completions",
            "headers": [(b"content-type", b"application/json")],
        },
        receive=receive,
    )

    outcome: Final = await _key_auth_outcome(request, f"Bearer {session}")

    assert (outcome.type if isinstance(outcome, ProxyException) else outcome.user_id) == expected


@pytest.mark.parametrize(
    "general_settings",
    [{"strip_user_id_affixes": [{"suffix": "_example"}]}, {}],
    ids=["rule_set", "rule_unset"],
)
@pytest.mark.asyncio
async def test_a_key_stays_charged_to_its_owner_when_the_owner_id_reads_back_another_users_row(
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, object],
) -> None:
    from litellm.proxy import proxy_server

    key: Final = "sk-owner-read-as-email-row"
    cache: Final = UserApiKeyCache()
    cache.set_cache(
        key=AuthObject.virtual_key(hash_token(key)),
        value=UserAPIKeyAuth(token=hash_token(key), last_refreshed_at=time.time(), user_id="s0"),
    )
    cache.set_cache(
        key=AuthObject.user("s0"),
        value=LiteLLM_UserTable(user_id="r0", spend=0, max_budget=10, user_email="e0@example.com"),
    )
    install_rust_auth_stores(monkeypatch)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "prisma_client", _NoMembershipRowPrisma())
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    request: Final = StarletteRequest(
        scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []}
    )

    outcome: Final = await _key_auth_outcome(request, f"Bearer {key}")

    assert not isinstance(outcome, ProxyException)
    assert (outcome.user_id, outcome.original_user_id) == ("s0", None)


@pytest.mark.parametrize(
    ("owner", "general_settings", "expected"),
    [
        (
            "a1_example",
            {"strip_user_id_affixes": [{"suffix": "_example"}]},
            (ProxyErrorTypes.budget_exceeded, ("a1", "a1_example")),
        ),
        ("a1", {"strip_user_id_affixes": [{"suffix": "_example"}]}, (ProxyErrorTypes.budget_exceeded, ("a1", None))),
        ("a1_example", {}, ("a1_example", None)),
    ],
    ids=["rule_set_affixed_owner", "rule_set_mapped_owner", "rule_unset_affixed_owner"],
)
@pytest.mark.asyncio
async def test_a_key_owned_by_an_affixed_user_id_is_held_to_the_mapped_users_per_model_budget_and_refused_as_them(
    monkeypatch: pytest.MonkeyPatch,
    owner: str,
    general_settings: dict[str, object],
    expected: tuple[ProxyErrorTypes | str, tuple[str | None, str | None] | None],
) -> None:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy._types import Litellm_EntityType
    from litellm.proxy.hooks.model_max_budget_limiter import (
        PROXY_VirtualKeyModelMaxBudgetLimiter,
        model_budget_spend_cache_key,
    )
    from litellm.rust_bridge._rust import RustUserIdAffixes

    budget: Final = {"gpt-4o": {"budget_limit": 1.0, "time_period": "1d"}}
    key: Final = f"sk-model-budget-{owner}"
    cache: Final = UserApiKeyCache()
    cache.set_cache(
        key=AuthObject.virtual_key(hash_token(key)),
        value=UserAPIKeyAuth(token=hash_token(key), last_refreshed_at=time.time(), user_id=owner),
    )
    cache.set_cache(
        key=AuthObject.user("a1"),
        value=LiteLLM_UserTable(user_id="a1", spend=0, user_email="", model_max_budget=budget),
    )
    cache.set_cache(
        key=AuthObject.user("a1_example"), value=LiteLLM_UserTable(user_id="a1_example", spend=0, user_email="")
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    await limiter.dual_cache.async_set_cache(
        key=model_budget_spend_cache_key(Litellm_EntityType.USER, "a1", "gpt-4o", "1d"), value=5.0
    )
    install_rust_auth_stores(monkeypatch)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "prisma_client", _NoMembershipRowPrisma())
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    monkeypatch.setattr(proxy_server, "model_max_budget_limiter", limiter)
    monkeypatch.setattr(
        proxy_server.proxy_config,
        "user_id_affixes",
        RustUserIdAffixes([{"suffix": "_example"}]) if general_settings else None,
    )
    failure_hook: Final = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_call_failure_hook", failure_hook)
    body: Final = json.dumps({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}).encode()

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    request: Final = StarletteRequest(
        scope={
            "type": "http",
            "method": "POST",
            "path": "/chat/completions",
            "headers": [(b"content-type", b"application/json")],
        },
        receive=receive,
    )

    outcome: Final = await _key_auth_outcome(request, f"Bearer {key}")

    refused_as: Final = (
        None if failure_hook.await_args is None else failure_hook.await_args.kwargs["user_api_key_dict"]
    )
    assert (
        outcome.type if isinstance(outcome, ProxyException) else outcome.user_id,
        None if refused_as is None else (refused_as.user_id, refused_as.original_user_id),
    ) == expected


@pytest.mark.parametrize(
    ("general_settings", "expected"),
    [({"strip_user_id_affixes": [{"suffix": "_example"}]}, ("a1", "a1_example")), ({}, ("a1_example", None))],
    ids=["rule_set", "rule_unset"],
)
@pytest.mark.asyncio
async def test_a_blocked_key_owned_by_an_affixed_user_id_is_refused_as_the_user_the_rule_maps_it_to(
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, object],
    expected: tuple[str, str | None],
) -> None:
    from litellm.proxy import proxy_server
    from litellm.rust_bridge._rust import RustUserIdAffixes

    key: Final = "sk-blocked-affixed-owner"
    cache: Final = UserApiKeyCache()
    cache.set_cache(
        key=AuthObject.virtual_key(hash_token(key)),
        value=UserAPIKeyAuth(token=hash_token(key), last_refreshed_at=time.time(), user_id="a1_example", blocked=True),
    )
    install_rust_auth_stores(monkeypatch)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "prisma_client", _NoMembershipRowPrisma())
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    monkeypatch.setattr(
        proxy_server.proxy_config,
        "user_id_affixes",
        RustUserIdAffixes([{"suffix": "_example"}]) if general_settings else None,
    )
    failure_hook: Final = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_call_failure_hook", failure_hook)
    request: Final = StarletteRequest(
        scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []}
    )

    outcome: Final = await _key_auth_outcome(request, f"Bearer {key}")

    assert isinstance(outcome, ProxyException) and failure_hook.await_args is not None
    refused_as: Final = failure_hook.await_args.kwargs["user_api_key_dict"]
    assert (refused_as.user_id, refused_as.original_user_id) == expected


@pytest.mark.parametrize(
    ("general_settings", "expected"),
    [({"strip_user_id_affixes": [{"suffix": "_example"}]}, ("a1", "a1_example")), ({}, ("a1_example", None))],
    ids=["rule_set", "rule_unset"],
)
@pytest.mark.asyncio
async def test_a_rate_limited_key_owned_by_an_affixed_user_id_is_refused_as_the_user_the_rule_maps_it_to(
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, object],
    expected: tuple[str, str | None],
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import InternalUsageCache
    from litellm.rust_bridge._rust import RustUserIdAffixes
    from tests._support.rust_parallel_request_limiter import PROXY_MaxParallelRequestsHandler_v3

    key: Final = "sk-rate-limited-affixed-owner"
    stored: Final = UserAPIKeyAuth(
        token=hash_token(key), api_key=hash_token(key), last_refreshed_at=time.time(), user_id="a1_example", rpm_limit=1
    )
    cache: Final = UserApiKeyCache()
    cache.set_cache(key=AuthObject.virtual_key(hash_token(key)), value=stored)
    usage: Final = DualCache()
    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(usage))
    await limiter.async_pre_call_hook(stored, usage, {"model": "gpt-5.6", "messages": []}, "acompletion")
    install_rust_auth_stores(monkeypatch)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "prisma_client", _NoMembershipRowPrisma())
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    monkeypatch.setattr(
        proxy_server.proxy_config,
        "user_id_affixes",
        RustUserIdAffixes([{"suffix": "_example"}]) if general_settings else None,
    )
    monkeypatch.setattr(
        proxy_server.proxy_logging_obj,
        "get_proxy_hook",
        lambda name: limiter if name == "parallel_request_limiter" else None,
    )
    failure_hook: Final = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_call_failure_hook", failure_hook)
    request: Final = StarletteRequest(
        scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []}
    )

    await _key_auth_outcome(request, f"Bearer {key}")

    assert failure_hook.await_args is not None
    refused_as: Final = failure_hook.await_args.kwargs["user_api_key_dict"]
    assert (refused_as.user_id, refused_as.original_user_id) == expected


@pytest.mark.asyncio
async def test_a_key_owned_by_an_affixed_user_id_is_not_refused_before_the_body_on_its_stored_owners_team_member_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import InternalUsageCache
    from litellm.rust_bridge._rust import RustUserIdAffixes
    from tests._support.rust_parallel_request_limiter import PROXY_MaxParallelRequestsHandler_v3

    key: Final = "sk-affixed-owner-team-member-limit"
    stored: Final = UserAPIKeyAuth(
        token=hash_token(key),
        api_key=hash_token(key),
        last_refreshed_at=time.time(),
        user_id="a1_example",
        team_id="t1",
        team_member_rpm_limit=1,
    )
    cache: Final = UserApiKeyCache()
    cache.set_cache(key=AuthObject.virtual_key(hash_token(key)), value=stored)
    usage: Final = DualCache()
    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(usage))
    mapped_users_call: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-mapped-user"), user_id="a1", team_id="t1", team_member_rpm_limit=1
    )
    await limiter.async_pre_call_hook(mapped_users_call, usage, {"model": "gpt-5.6", "messages": []}, "acompletion")
    install_rust_auth_stores(monkeypatch)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "prisma_client", _NoMembershipRowPrisma())
    monkeypatch.setattr(proxy_server, "general_settings", {"strip_user_id_affixes": [{"suffix": "_example"}]})
    monkeypatch.setattr(proxy_server.proxy_config, "user_id_affixes", RustUserIdAffixes([{"suffix": "_example"}]))
    monkeypatch.setattr(
        proxy_server.proxy_logging_obj,
        "get_proxy_hook",
        lambda name: limiter if name == "parallel_request_limiter" else None,
    )
    request: Final = StarletteRequest(
        scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []}
    )

    outcome: Final = await _key_auth_outcome(request, f"Bearer {key}")

    assert not (isinstance(outcome, ProxyException) and outcome.code == "429"), outcome


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "headers"),
    [
        ({"metadata": {"user.id": "named-caller"}}, []),
        ({"user": "named-caller"}, []),
        ({}, [(b"x-litellm-customer-id", b"named-caller")]),
    ],
    ids=["metadata", "user-field", "customer-header"],
)
async def test_auth_names_the_caller_for_the_spans_of_the_request(
    monkeypatch: pytest.MonkeyPatch, body: dict[str, object], headers: list[tuple[bytes, bytes]]
) -> None:
    from fastapi import Request

    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.integrations.otel.plumbing.context import request_user_id
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    is_otel_v2_enabled.cache_clear()
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", None)
    request: Final = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": headers})
    request._url = URL(url="/chat/completions")
    request._body = json.dumps(body).encode()

    await user_api_key_auth(request=request, api_key="Bearer " + MASTER_KEY)
    is_otel_v2_enabled.cache_clear()

    assert request_user_id() == "named-caller"


@pytest.mark.asyncio
@pytest.mark.parametrize("oauth", [False, True])
@pytest.mark.parametrize("spend,expect_refusal", [(5.0, True), (1.0, True), (0.5, False)])
async def test_virtual_key_max_budget_decides_a_queued_chat_call(monkeypatch, spend, expect_refusal, oauth):
    import time

    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    route: Final = "/v1/messages" if oauth else "/queue/chat/completions"
    key: Final = "sk-queued-chat-budget"
    user_api_key_cache.set_cache(
        key=AuthObject.virtual_key(hash_token(key)),
        value=UserAPIKeyAuth(
            token=hash_token(key),
            last_refreshed_at=time.time(),
            allowed_routes=[route],
            max_budget=1.0,
            spend=spend,
        ),
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", _NoMembershipRowPrisma())

    headers: Final = [(b"authorization", b"Bearer sk-ant-oat-test"), (b"x-litellm-api-key", key.encode())] if oauth else []
    request: Final = Request(scope={"type": "http", "method": "POST", "path": route, "headers": headers})
    request._url = URL(url=route)

    if not expect_refusal:
        served: Final = await user_api_key_auth(request=request, api_key="Bearer " + key)
        assert served.token == hash_token(key)
        return
    with pytest.raises(ProxyException) as exc_info:
        await user_api_key_auth(request=request, api_key="Bearer " + key)
    assert exc_info.value.type == ProxyErrorTypes.budget_exceeded


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_limits", "body", "refusal"),
    [
        pytest.param({"max_budget": 1.0, "spend": 5.0}, None, "budget_exceeded", id="key over its budget"),
        pytest.param({"models": ["gpt-allowed"]}, {"model": "gpt-other"}, "key_model_access_denied", id="model"),
    ],
)
async def test_a_request_refused_after_authentication_still_names_its_caller_for_the_access_log(
    monkeypatch, rust_auth_stores: RustAuthStores, key_limits, body, refusal
):
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import ProxyErrorTypes, ProxyException
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.middleware.access_log_middleware import stored_key_hash
    from litellm.proxy.proxy_server import hash_token
    from litellm.proxy.request_auth_context import REQUEST_AUTH, RequestAuthSlot, capture_request_auth

    route: Final = "/queue/chat/completions"
    key: Final = "-".join(("sk", "refused", "caller"))
    rust_auth_stores.key.rows[hash_token(key)] = {
        "token": hash_token(key),
        "key_alias": "refused-key",
        "allowed_routes": [route],
        **key_limits,
    }
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", _NoMembershipRowPrisma())
    request: Final = Request(scope={"type": "http", "method": "POST", "path": route, "headers": []})
    request._url = URL(url=route)
    if body is not None:
        request._body = json.dumps(body).encode()
    slot: Final = RequestAuthSlot()

    with capture_request_auth(slot):
        with pytest.raises(ProxyException) as exc_info:
            await user_api_key_auth(request=request, api_key="Bearer " + key)
        assert REQUEST_AUTH.get() is None, "a refused request must not seed the pre-call request identity"

    assert exc_info.value.type == ProxyErrorTypes(refusal)
    assert slot.auth is not None and slot.auth.key_alias == "refused-key"
    assert stored_key_hash(slot.auth) == hash_token(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("prohibited_param", ["api_base", "base_url"])
async def test_user_api_key_auth_fails_with_prohibited_params(prohibited_param):
    """
    Relevant issue: https://huntr.com/bounties/4001e1a2-7b7a-4776-a3ae-e6692ec3d997
    """
    import json

    from fastapi import Request

    # Setup
    user_key = MASTER_KEY

    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)

    # Create request with prohibited parameter in body
    request = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    request._url = URL(url="/chat/completions")

    async def return_body():
        body = {prohibited_param: "https://custom-api.com"}
        return bytes(json.dumps(body), "utf-8")

    request.body = return_body
    with pytest.raises(Exception, match="is not allowed in request body") as exc_info:
        await user_api_key_auth(request=request, api_key="Bearer " + user_key)
    error_message = str(exc_info.value.message)
    print("error message=", error_message)
    assert "is not allowed in request body" in error_message


async def _authenticate_with_body(body: Mapping[str, object]) -> UserAPIKeyAuth:
    from fastapi import Request

    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    request: Final = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    request._url = URL(url="/chat/completions")

    async def return_body() -> bytes:
        return bytes(json.dumps(body), "utf-8")

    request.body = return_body
    return await user_api_key_auth(request=request, api_key="Bearer " + MASTER_KEY)


@pytest.mark.asyncio
@pytest.mark.parametrize("routing", [{"model": "sap/gpt-4o"}, {"model": "model-a"}, {"model": None}, {}])
async def test_user_api_key_auth_refuses_a_service_key_document_in_the_body_api_key(
    routing: Mapping[str, object],
) -> None:
    from litellm.proxy._types import ProxyException

    document: Final = json.dumps({"url": "http://auth.invalid", "clientid": "c", "clientsecret": "s"})

    with pytest.raises(ProxyException) as exc_info:
        await _authenticate_with_body({**routing, "api_key": document})

    assert exc_info.value.code == "401"
    assert "api_key is not allowed in request body" in exc_info.value.message


@pytest.mark.asyncio
async def test_user_api_key_auth_accepts_a_plain_key_in_the_body_api_key() -> None:
    result: Final = await _authenticate_with_body({"model": "sap-grp", "api_key": "PLAIN_KEY_STUB"})

    assert result.user_role == LitellmUserRoles.PROXY_ADMIN


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    "route, should_raise_error",
    [
        ("/embeddings", False),
        ("/chat/completions", True),
        ("/completions", True),
        ("/models", True),
        ("/v1/embeddings", True),
    ],
)
async def test_auth_with_allowed_routes(route, should_raise_error):
    # Setup
    user_key = MASTER_KEY

    general_settings = {"allowed_routes": ["/embeddings"]}
    from fastapi import Request

    from litellm.proxy import proxy_server

    initial_general_settings = getattr(proxy_server, "general_settings")

    setattr(proxy_server, "master_key", MASTER_KEY)
    setattr(proxy_server, "general_settings", general_settings)

    request = Request(scope={"type": "http", "method": "POST", "path": route, "headers": []})
    request._url = URL(url=route)

    if should_raise_error:
        try:
            await user_api_key_auth(request=request, api_key="Bearer " + user_key)
            pytest.fail("Expected this call to fail. User is over limit.")
        except Exception as e:
            print("error str=", str(e.message))
            error_str = str(e.message)
            assert "Route" in error_str and "not allowed" in error_str
            pass
    else:
        await user_api_key_auth(request=request, api_key="Bearer " + user_key)

    setattr(proxy_server, "general_settings", initial_general_settings)


@pytest.mark.parametrize(
    "route, user_role, should_be_allowed",
    [
        # Admin can access everything
        ("/config/update", "proxy_admin", True),
        ("/global/spend/logs", "proxy_admin", True),
        ("/global/activity/cache_hits", "proxy_admin", True),
        # Internal User - allowed read-only routes
        ("/spend/logs/ui", "internal_user", True),
        ("/global/activity/cache_hits", "internal_user", True),
        ("/health/services", "internal_user", True),
        # Internal User - BLOCKED from admin routes (security fix)
        ("/config/update", "internal_user", False),
        ("/config/pass_through_endpoint", "internal_user", False),
        ("/config/field/update", "internal_user", False),
        ("/organization/member_add", "internal_user", False),
        # Internal User - BLOCKED from proxy-wide spend routes
        ("/global/spend/logs", "internal_user", False),
        # Internal User Viewer - allowed spend routes only
        ("/spend/logs/ui", "internal_user_viewer", True),
        # Internal User Viewer - BLOCKED from proxy-wide spend routes
        ("/global/spend/all_tag_names", "internal_user_viewer", False),
        # Internal User Viewer - blocked from admin routes
        ("/config/update", "internal_user_viewer", False),
        ("/key/generate", "internal_user_viewer", False),
    ],
)
def test_ui_token_route_access(route, user_role, should_be_allowed):
    """
    Verify that UI tokens (team_id=litellm-dashboard) go through the same
    RBAC checks as API tokens. Non-admin dashboard users must not be able
    to access admin-only routes like /config/update.
    """
    from litellm.proxy._types import LiteLLM_UserTable, UserAPIKeyAuth
    from litellm.proxy.auth.auth_checks import _is_api_route_allowed

    user_obj = LiteLLM_UserTable(
        user_id="3b803c0e-666e-4e99-bd5c-6e534c07e297",
        max_budget=None,
        spend=0.0,
        model_max_budget={},
        model_spend={},
        user_email="my-test-email@1234.com",
        models=[],
        tpm_limit=None,
        rpm_limit=None,
        user_role=user_role,
        organization_memberships=[],
    )

    valid_token = UserAPIKeyAuth(
        user_id="3b803c0e-666e-4e99-bd5c-6e534c07e297",
        team_id="litellm-dashboard",
        user_role=user_role,
    )

    from fastapi import Request
    from starlette.datastructures import URL

    request = Request(scope={"type": "http", "method": "POST", "path": route, "headers": []})
    request._url = URL(url=route)

    if should_be_allowed:
        result = _is_api_route_allowed(
            route=route,
            request=request,
            request_data={},
            valid_token=valid_token,
            user_obj=user_obj,
        )
        assert result is True
    else:
        with pytest.raises(Exception, match="Only proxy admin can be used to generate"):
            _is_api_route_allowed(
                route=route,
                request=request,
                request_data={},
                valid_token=valid_token,
                user_obj=user_obj,
            )


@pytest.mark.parametrize(
    "route, user_role, expected_result",
    [
        ("/key/generate", "internal_user_viewer", False),
    ],
)
def test_is_api_route_allowed(route, user_role, expected_result):
    from litellm.proxy._types import LiteLLM_UserTable
    from litellm.proxy.auth.auth_checks import _is_api_route_allowed

    user_obj = LiteLLM_UserTable(
        user_id="3b803c0e-666e-4e99-bd5c-6e534c07e297",
        max_budget=None,
        spend=0.0,
        model_max_budget={},
        model_spend={},
        user_email="my-test-email@1234.com",
        models=[],
        tpm_limit=None,
        rpm_limit=None,
        user_role=user_role,
        organization_memberships=[],
    )

    received_args: dict = {
        "route": route,
        "user_obj": user_obj,
    }
    try:
        assert _is_api_route_allowed(**received_args) == expected_result
    except Exception as e:
        # If expected result is False, we expect an error
        if expected_result is False:
            pass
        else:
            raise e


@pytest.mark.asyncio
async def test_auth_not_connected_to_db(monkeypatch: pytest.MonkeyPatch):
    """
    ensure requests don't fail when a configured database is not connected
    """
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    user_key = "sk-98765678"

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", None)
    monkeypatch.setattr(litellm.proxy.proxy_server, "database_url_configured", True)
    setattr(
        litellm.proxy.proxy_server,
        "general_settings",
        {"allow_requests_on_db_unavailable": True},
    )

    request = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    request._url = URL(url="/chat/completions")

    valid_token = await user_api_key_auth(request=request, api_key="Bearer " + user_key)
    print("got valid token", valid_token)
    assert valid_token.key_name == "failed-to-connect-to-db"
    assert valid_token.token == "failed-to-connect-to-db"

    monkeypatch.setattr(litellm.proxy.proxy_server, "database_url_configured", False)
    with pytest.raises(ProxyException) as no_database:
        await user_api_key_auth(request=request, api_key="Bearer " + user_key)
    assert (no_database.value.code, no_database.value.type) == ("401", ProxyErrorTypes.auth_error)


def _assert_api_key_from_custom_header(headers, custom_header_name, expected_api_key):
    verbose_proxy_logger.setLevel(logging.DEBUG)
    request = MagicMock(spec=Request)
    request.headers = headers
    api_key = get_api_key_from_custom_header(request=request, custom_litellm_key_header_name=custom_header_name)
    assert api_key == expected_api_key


def _built_in_route_handler() -> None:
    return None


def _configured_pass_through_handler() -> None:
    return None


setattr(_configured_pass_through_handler, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)


def _request_served_by(handler: object, route: str, headers: list[tuple[bytes, bytes]]) -> StarletteRequest:
    return StarletteRequest(
        scope={"type": "http", "method": "GET", "path": route, "headers": headers, "endpoint": handler}
    )


@pytest.mark.parametrize(
    ("handler", "expected_key"),
    [(_built_in_route_handler, ""), (_configured_pass_through_handler, "key-from-entry-header")],
    ids=["built-in route", "configured pass-through"],
)
def test_an_entry_key_header_is_read_only_where_its_own_handler_serves(handler: object, expected_key: str) -> None:
    entry: Final = {
        "path": "/v1/models",
        "target": "https://upstream.example/v1/models",
        "auth": True,
        "headers": {"litellm_user_api_key": "x-alt-key"},
    }

    api_key, _ = get_api_key(
        custom_litellm_key_header=None,
        api_key="",
        azure_api_key_header=None,
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        pass_through_endpoints=[entry],
        route="/v1/models",
        request=_request_served_by(handler, "/v1/models", [(b"x-alt-key", b"key-from-entry-header")]),
    )

    assert api_key == expected_key


@pytest.mark.parametrize(
    ("handler", "sent_key", "expected_key"),
    [
        (_built_in_route_handler, "key-sent-as-bearer", "key-sent-as-bearer"),
        (
            _configured_pass_through_handler,
            "Basic " + base64.b64encode(b"langfuse-public-key:langfuse-secret").decode(),
            "langfuse-public-key",
        ),
    ],
    ids=["built-in route", "configured pass-through"],
)
def test_an_entry_langfuse_key_parser_applies_only_where_its_own_handler_serves(
    handler: object, sent_key: str, expected_key: str
) -> None:
    entry: Final = {
        "path": "/models",
        "target": "https://upstream.example/v1/models",
        "auth": True,
        "custom_auth_parser": "langfuse",
    }

    assert pass_through_key(_request_served_by(handler, "/models", []), "/models", [entry], sent_key) == expected_key


def test_get_api_key_from_custom_header_bearer_token():
    token = "sk-" + "1" * 8
    _assert_api_key_from_custom_header(
        headers={"x-custom-api-key": f"Bearer {token}"},
        custom_header_name="x-custom-api-key",
        expected_api_key=token,
    )


def test_get_api_key_from_custom_header_empty_value():
    _assert_api_key_from_custom_header(
        headers={"x-custom-api-key": ""},
        custom_header_name="x-custom-api-key",
        expected_api_key="",
    )


def test_get_api_key_from_custom_header_missing_header():
    _assert_api_key_from_custom_header(
        headers={},
        custom_header_name="X-Custom-API-Key",
        expected_api_key="",
    )


def test_get_api_key_from_custom_header_different_casing():
    token = "sk-" + "1" * 8
    _assert_api_key_from_custom_header(
        headers={"X-CUSTOM-API-KEY": f"Bearer {token}"},
        custom_header_name="X-Custom-API-Key",
        expected_api_key=token,
    )


@pytest.mark.parametrize(
    ("enable_jwt_auth", "is_jwt", "accepted"), [(True, True, True), (False, True, False), (True, False, False)]
)
def test_custom_auth_header_accepts_only_raw_jwts_and_only_with_jwt_auth(
    enable_jwt_auth: bool, is_jwt: bool, accepted: bool
) -> None:
    value: Final = jwt.encode({"sub": "caller"}, JWT_SIGNING_KEY, algorithm="RS256") if is_jwt else "raw-key"
    request: Final = StarletteRequest({"type": "http", "headers": [(b"x-iap-assertion", value.encode())]})

    assert get_api_key_from_custom_header(request, "X-Iap-Assertion", jwt_auth_enabled=enable_jwt_auth) == (
        value if accepted else ""
    )


@pytest.mark.parametrize(
    "user_role, auth_user_id, requested_user_id, expected_result",
    [
        (LitellmUserRoles.PROXY_ADMIN, "1234", None, True),
        (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, None, "1234", True),
        (LitellmUserRoles.TEAM, "1234", None, False),
        (LitellmUserRoles.TEAM, None, None, False),
        (LitellmUserRoles.TEAM, "1234", "1234", True),
    ],
)
def test_allowed_route_inside_route(user_role, auth_user_id, requested_user_id, expected_result):
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.auth.auth_checks import allowed_route_check_inside_route

    assert (
        allowed_route_check_inside_route(
            user_api_key_dict=UserAPIKeyAuth(user_role=user_role, user_id=auth_user_id),
            requested_user_id=requested_user_id,
        )
        == expected_result
    )


@pytest.mark.asyncio
async def test_auth_with_form_data_and_model():
    """
    Test user_api_key_auth when:
    1. Request has form data instead of JSON body
    2. Virtual key has a model set
    """
    from fastapi import Request
    from starlette.datastructures import URL, FormData

    from litellm.proxy.proxy_server import (
        hash_token,
        user_api_key_auth,
        user_api_key_cache,
    )

    # Setup
    user_key = "sk-98765678"

    # Create a virtual key with a specific model
    valid_token = UserAPIKeyAuth(
        token=hash_token(user_key),
        models=["gpt-4"],
    )

    # Store the virtual key in cache
    user_api_key_cache.set_cache(key=AuthObject.virtual_key(hash_token(user_key)), value=valid_token)

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())

    # Create request with form data
    request = Request(
        scope={
            "type": "http",
            "method": "POST",
            "headers": [(b"content-type", b"application/x-www-form-urlencoded")],
        }
    )
    request._url = URL(url="/chat/completions")

    # Mock form data
    form_data = FormData([("key1", "value1"), ("key2", "value2")])

    async def return_form_data():
        return form_data

    request.form = return_form_data

    # Test user_api_key_auth with form data request
    response = await user_api_key_auth(request=request, api_key="Bearer " + user_key)
    assert response.models == ["gpt-4"], "Model from virtual key should be preserved"


@pytest.mark.asyncio
async def test_soft_budget_alert():
    """
    Test that when a token's spend exceeds soft_budget, it triggers a budget alert but allows the request
    """
    import asyncio
    import time

    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    # Setup
    user_key = "sk-98765"
    soft_budget = 10
    current_spend = 15  # Spend exceeds soft budget

    # Create a valid token with soft budget
    valid_token = UserAPIKeyAuth(
        token=hash_token(user_key),
        soft_budget=soft_budget,
        spend=current_spend,
        last_refreshed_at=time.time(),
    )

    # Store in cache
    user_api_key_cache.set_cache(key=AuthObject.virtual_key(hash_token(user_key)), value=valid_token)

    # Mock proxy server settings
    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())

    # Create request
    request = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    request._url = URL(url="/chat/completions")

    # Track if budget_alerts was called
    alert_called = False
    original_budget_alerts = litellm.proxy.proxy_server.proxy_logging_obj.budget_alerts

    async def mock_budget_alerts(*args, **kwargs):
        nonlocal alert_called
        if kwargs.get("type") == "soft_budget":
            alert_called = True
        return await original_budget_alerts(*args, **kwargs)

    # Patch the budget_alerts method
    setattr(
        litellm.proxy.proxy_server.proxy_logging_obj,
        "budget_alerts",
        mock_budget_alerts,
    )

    try:
        # Call user_api_key_auth
        response = await user_api_key_auth(request=request, api_key="Bearer " + user_key)

        # Assert the request was allowed (no exception raised)
        assert response is not None
        # Assert the alert was triggered
        await asyncio.sleep(3)
        assert alert_called == True, "Soft budget alert should have been triggered"

    finally:
        # Restore original budget_alerts
        setattr(
            litellm.proxy.proxy_server.proxy_logging_obj,
            "budget_alerts",
            original_budget_alerts,
        )


def test_is_allowed_route():
    import datetime

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.auth_checks import _is_api_route_allowed

    request = MagicMock()

    args = {
        "route": "/embeddings",
        "request": request,
        "request_data": {"input": ["hello world"], "model": "embedding-small"},
        "valid_token": UserAPIKeyAuth(
            token="sk-test-mock-token-101",
            key_name="sk-...CJjQ",
            key_alias=None,
            spend=0.0,
            max_budget=None,
            expires=None,
            models=[],
            aliases={},
            config={},
            user_id=None,
            team_id=None,
            max_parallel_requests=None,
            metadata={},
            tpm_limit=None,
            rpm_limit=None,
            budget_duration=None,
            budget_reset_at=None,
            allowed_cache_controls=[],
            permissions={},
            model_spend={},
            model_max_budget={},
            soft_budget_cooldown=False,
            blocked=None,
            litellm_budget_table=None,
            org_id=None,
            created_at=MagicMock(),
            updated_at=MagicMock(),
            team_spend=None,
            team_alias=None,
            team_tpm_limit=None,
            team_rpm_limit=None,
            team_max_budget=None,
            team_models=[],
            team_blocked=False,
            soft_budget=None,
            team_model_aliases=None,
            team_member_spend=None,
            team_member=None,
            team_metadata=None,
            end_user_id=None,
            end_user_tpm_limit=None,
            end_user_rpm_limit=None,
            end_user_max_budget=None,
            last_refreshed_at=1736990277.432638,
            api_key=None,
            user_role=None,
            allowed_model_region=None,
            parent_otel_span=None,
            rpm_limit_per_model=None,
            tpm_limit_per_model=None,
            user_tpm_limit=None,
            user_rpm_limit=None,
        ),
        "user_obj": None,
    }

    assert _is_api_route_allowed(**args)


@pytest.mark.parametrize(
    "user_obj, expected_result",
    [
        (None, False),  # Case 1: user_obj is None
        (
            LiteLLM_UserTable(
                user_role=LitellmUserRoles.PROXY_ADMIN.value,
                user_id="1234",
                user_email="test@test.com",
                max_budget=None,
                spend=0.0,
            ),
            True,
        ),  # Case 2: user_role is PROXY_ADMIN
        (
            LiteLLM_UserTable(
                user_role="OTHER_ROLE",
                user_id="1234",
                user_email="test@test.com",
                max_budget=None,
                spend=0.0,
            ),
            False,
        ),  # Case 3: user_role is not PROXY_ADMIN
    ],
)
def test_is_user_proxy_admin(user_obj, expected_result):
    from litellm.proxy.auth.auth_checks import is_user_proxy_admin

    assert is_user_proxy_admin(user_obj) == expected_result


@pytest.mark.parametrize(
    "user_obj, expected_role",
    [
        (None, None),  # Case 1: user_obj is None (should return None)
        (
            LiteLLM_UserTable(
                user_role=LitellmUserRoles.PROXY_ADMIN.value,
                user_id="1234",
                user_email="test@test.com",
                max_budget=None,
                spend=0.0,
            ),
            LitellmUserRoles.PROXY_ADMIN,
        ),  # Case 2: user_role is PROXY_ADMIN (should return LitellmUserRoles.PROXY_ADMIN)
        (
            LiteLLM_UserTable(
                user_role="OTHER_ROLE",
                user_id="1234",
                user_email="test@test.com",
                max_budget=None,
                spend=0.0,
            ),
            LitellmUserRoles.INTERNAL_USER,
        ),  # Case 3: invalid user_role (should return LitellmUserRoles.INTERNAL_USER)
    ],
)
def test_get_user_role(user_obj, expected_role):
    from litellm.proxy.auth.auth_checks import get_user_role

    assert get_user_role(user_obj) == expected_role


def _user_with_role(user_role: str | None) -> LiteLLM_UserTable:
    return LiteLLM_UserTable(
        user_role=user_role,
        user_id="1234",
        user_email="test@test.com",
        max_budget=None,
        spend=0.0,
    )


@pytest.mark.parametrize(
    "stored_role, default_params, expected_role",
    [
        (None, None, LitellmUserRoles.INTERNAL_USER),
        (None, {}, LitellmUserRoles.INTERNAL_USER),
        (None, {"user_role": "internal_user_viewer"}, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY),
        (None, {"user_role": LitellmUserRoles.INTERNAL_USER_VIEW_ONLY}, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY),
        (None, {"user_role": "internal_user"}, LitellmUserRoles.INTERNAL_USER),
        (None, {"user_role": "proxy_admin"}, LitellmUserRoles.INTERNAL_USER),
        (None, {"user_role": "proxy_admin_viewer"}, LitellmUserRoles.INTERNAL_USER),
        ("OTHER_ROLE", None, LitellmUserRoles.INTERNAL_USER),
        ("OTHER_ROLE", {"user_role": "internal_user_viewer"}, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY),
        ("internal_user", {"user_role": "internal_user_viewer"}, LitellmUserRoles.INTERNAL_USER),
        ("proxy_admin", {"user_role": "internal_user_viewer"}, LitellmUserRoles.PROXY_ADMIN),
    ],
    ids=[
        "null_role_no_default_stays_internal_user",
        "null_role_empty_default_stays_internal_user",
        "null_role_viewer_default_is_view_only",
        "null_role_viewer_enum_default_is_view_only",
        "null_role_internal_default_is_internal_user",
        "null_role_admin_default_is_not_promoted",
        "null_role_admin_viewer_default_is_not_promoted",
        "invalid_role_no_default_stays_internal_user",
        "invalid_role_viewer_default_is_view_only",
        "explicit_internal_user_ignores_viewer_default",
        "explicit_proxy_admin_ignores_viewer_default",
    ],
)
def test_get_user_role_for_unset_or_invalid_stored_role(
    monkeypatch: pytest.MonkeyPatch,
    stored_role: str | None,
    default_params: dict[str, object] | None,
    expected_role: LitellmUserRoles,
) -> None:
    from litellm.proxy.auth.auth_checks import get_user_role

    monkeypatch.setattr(litellm, "default_internal_user_params", default_params)

    assert get_user_role(_user_with_role(stored_role)) == expected_role


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "default_params, expected_role",
    [
        (None, LitellmUserRoles.INTERNAL_USER),
        ({"user_role": "internal_user_viewer"}, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY),
    ],
    ids=["no_default_configured", "viewer_default_configured"],
)
async def test_auth_object_role_for_user_with_null_stored_role(
    monkeypatch: pytest.MonkeyPatch,
    default_params: dict[str, object] | None,
    expected_role: LitellmUserRoles,
) -> None:
    from datetime import datetime

    from litellm.proxy.auth.user_api_key_auth import return_user_api_key_auth_obj

    monkeypatch.setattr(litellm, "default_internal_user_params", default_params)

    auth_obj: Final = await return_user_api_key_auth_obj(
        user_obj=_user_with_role(None),
        api_key="test-api-key",
        parent_otel_span=None,
        valid_token_dict={"token": "hash"},
        route="/key/generate",
        start_time=datetime.now(),
    )

    assert auth_obj.user_role == expected_role


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [2, None])
async def test_auth_object_carries_the_key_owners_parallel_request_cap(cap: int | None) -> None:
    from datetime import datetime

    from litellm.proxy.auth.user_api_key_auth import return_user_api_key_auth_obj

    auth_obj: Final = await return_user_api_key_auth_obj(
        user_obj=LiteLLM_UserTable(user_id="1234", user_role="internal_user", max_parallel_requests=cap),
        api_key="test-api-key",
        parent_otel_span=None,
        valid_token_dict={"token": "hash", "max_parallel_requests": 7},
        route="/chat/completions",
        start_time=datetime.now(),
    )

    assert (auth_obj.user_max_parallel_requests, auth_obj.max_parallel_requests) == (cap, 7)


@pytest.mark.asyncio
async def test_user_api_key_auth_websocket():
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket

    # Prepare a mock WebSocket object
    mock_websocket = MagicMock(spec=WebSocket)
    mock_websocket.query_params = {"model": "some_model"}
    mock_websocket.headers = {"authorization": "Bearer some_api_key"}
    # Mock the scope attribute that user_api_key_auth_websocket accesses
    mock_websocket.scope = {"headers": [(b"authorization", b"Bearer some_api_key")]}
    # Mock the url attribute
    mock_websocket.url = URL(url="/ws")

    # Mock the return value of `user_api_key_auth` when it's called within the `user_api_key_auth_websocket` function
    with patch("litellm.proxy.auth.user_api_key_auth.user_api_key_auth", autospec=True) as mock_user_api_key_auth:
        # Make the call to the WebSocket function
        await user_api_key_auth_websocket(mock_websocket)

        # Assert that `user_api_key_auth` was called with the correct parameters
        mock_user_api_key_auth.assert_called_once()

        # Get the request object that was passed to user_api_key_auth
        request_arg = mock_user_api_key_auth.call_args.kwargs["request"]

        # Verify that the request has headers set
        assert hasattr(request_arg, "headers"), "Request object should have headers attribute"
        assert "authorization" in request_arg.headers, "Request headers should contain authorization"
        assert request_arg.headers["authorization"] == "Bearer some_api_key"

        assert mock_user_api_key_auth.call_args.kwargs["api_key"] == "Bearer some_api_key"


def _websocket_with_authorization(
    sent: list[Message], authorization: str, client: tuple[str, int] | None = None
) -> WebSocket:
    async def receive() -> Message:
        return {"type": "websocket.connect"}

    async def send(message: Message) -> None:
        sent.append(message)

    return WebSocket(
        {
            "type": "websocket",
            "path": "/v1/responses",
            "query_string": b"model=gpt-5.4",
            "headers": [(b"authorization", authorization.encode())],
            "client": client,
        },
        receive,
        send,
    )


@pytest.mark.asyncio
async def test_websocket_uses_the_configured_proxy_auth_header(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket

    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "general_settings", {"litellm_key_header_name": "X-Iap-Assertion"}
    )
    sent: Final[list[Message]] = []
    websocket: Final = _websocket_with_authorization(sent, "Basic provider-credential")
    websocket.scope["headers"].append((b"x-iap-assertion", f"Bearer {MASTER_KEY}".encode()))

    identity: Final = await user_api_key_auth_websocket(websocket)

    assert identity.api_key == LITELLM_PROXY_MASTER_KEY_ALIAS
    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origin", "allowed"),
    [
        (None, True),
        ("https://proxy.example.test", True),
        ("https://allowed.example.test", True),
        ("https://other.example.test", False),
        ("http://proxy.example.test", False),
        ("null", False),
    ],
)
async def test_iap_websocket_only_accepts_same_or_explicitly_allowed_origins(
    origin: str | None, allowed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket

    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "general_settings",
        {"enable_jwt_auth": True, "litellm_key_header_name": "x-iap-assertion"},
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "origins", ["*", "https://allowed.example.test"])
    assertion: Final = jwt.encode({"sub": "iap-user"}, "websocket-test-signing-secret", algorithm="HS256")
    sent: Final[list[Message]] = []
    websocket: Final = _websocket_with_authorization(sent, "Basic provider-credential")
    websocket.scope["scheme"] = "wss"
    websocket.scope["headers"].extend([(b"host", b"proxy.example.test"), (b"x-iap-assertion", assertion.encode())])
    if origin is not None:
        websocket.scope["headers"].append((b"origin", origin.encode()))
    admission: Final = AsyncMock(return_value=UserAPIKeyAuth(user_id="iap-user"))
    with patch("litellm.proxy.auth.user_api_key_auth.user_api_key_auth", admission):
        if allowed:
            assert (await user_api_key_auth_websocket(websocket)).user_id == "iap-user"
            admission.assert_awaited_once()
            assert sent == []
        else:
            with pytest.raises(HTTPException) as refused:
                await user_api_key_auth_websocket(websocket)
            assert refused.value.status_code == 403
            assert sent[0]["type"] == "websocket.close"
            admission.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("coalesced", [False, True])
async def test_iap_rejects_multiple_assertion_values(coalesced: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.auth.user_api_key_auth import _reject_disallowed_iap_origin, has_iap_jwt

    settings: Final = {"enable_jwt_auth": True, "litellm_key_header_name": "X-Iap-Assertion"}
    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", settings)
    assertion: Final = jwt.encode({"sub": "caller"}, JWT_SIGNING_KEY, algorithm="RS256").encode()
    values: Final = [b"not-a-jwt, " + assertion] if coalesced else [b"not-a-jwt", assertion]
    request: Final = FastAPIRequest({
        "type": "http",
        "method": "GET",
        "path": "/user/info",
        "headers": [(b"x-iap-assertion", value) for value in values],
    })

    with pytest.raises(HTTPException) as detection:
        has_iap_jwt(request, settings)
    assert detection.value.status_code == 401
    with pytest.raises(HTTPException) as origin:
        _reject_disallowed_iap_origin(request, settings)
    assert origin.value.status_code == 401
    with pytest.raises(ProxyException) as authentication:
        await user_api_key_auth(request=request, api_key="")
    assert (authentication.value.code, authentication.value.message) == (
        "401", "Multiple values for the configured proxy auth header"
    )


@pytest.mark.parametrize(
    ("configured_url", "trusted_peer", "allowed"),
    [(True, False, True), (False, True, True), (False, False, False)],
    ids=["public-url", "trusted-forwarding", "untrusted-forwarding"],
)
def test_iap_origin_matches_the_external_tls_endpoint(
    configured_url: bool, trusted_peer: bool, allowed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from secrets import token_bytes

    from litellm.proxy.auth.user_api_key_auth import _reject_disallowed_iap_origin

    if configured_url:
        monkeypatch.setenv("PROXY_BASE_URL", "https://proxy.example.test/root")
    else:
        monkeypatch.delenv("PROXY_BASE_URL", raising=False)
    settings: Final = {
        "enable_jwt_auth": True,
        "litellm_key_header_name": "x-iap-assertion",
        "use_x_forwarded_for": True,
        "mcp_trusted_proxy_ranges": ["127.0.0.1/32"],
    }
    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", settings)
    monkeypatch.setattr(litellm.proxy.proxy_server, "origins", ["*"])
    assertion: Final = jwt.encode({"sub": "iap-user"}, token_bytes(32), algorithm="HS256")
    request: Final = FastAPIRequest({
        "type": "http",
        "scheme": "http",
        "path": "/user/info",
        "client": ("127.0.0.1" if trusted_peer else "192.0.2.10", 4000),
        "headers": [
            (b"host", b"internal.example.test"),
            (b"x-forwarded-proto", b"https"),
            (b"x-forwarded-host", b"proxy.example.test"),
            (b"origin", b"https://proxy.example.test"),
            (b"x-iap-assertion", assertion.encode()),
        ],
    })
    if allowed:
        _reject_disallowed_iap_origin(request, settings)
    else:
        with pytest.raises(HTTPException, match="Invalid Origin header"):
            _reject_disallowed_iap_origin(request, settings)


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", ["bearer {key}", "BEARER {key}", "bEaReR {key}", "bearer  {key} "])
async def test_user_api_key_auth_websocket_accepts_a_non_canonical_case_of_the_bearer_scheme(
    authorization: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket

    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", {})
    sent: Final[list[Message]] = []

    authorized: Final = await user_api_key_auth_websocket(
        _websocket_with_authorization(sent, authorization.format(key=MASTER_KEY))
    )

    assert authorized.user_role == LitellmUserRoles.PROXY_ADMIN
    assert authorized.api_key == LITELLM_PROXY_MASTER_KEY_ALIAS
    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("peer", "allowed"), [("192.0.2.9", True), ("198.51.100.9", False)])
async def test_websocket_checks_the_virtual_keys_ip_allowlist_against_the_peer(
    monkeypatch: pytest.MonkeyPatch, peer: str, allowed: bool
) -> None:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket

    server: Final = litellm.proxy.proxy_server
    key: Final = "sk-" + "websocket-allowlist-test"
    token: Final = hash_token(key)
    cache: Final = UserApiKeyCache()
    cache.set_cache(AuthObject.virtual_key(token), UserAPIKeyAuth(token=token, allowed_ips=["192.0.2.0/24"]))
    monkeypatch.setattr(server, "user_api_key_cache", cache)
    monkeypatch.setattr(server, "master_key", MASTER_KEY)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "prisma_client", _NoMembershipRowPrisma())
    sent: Final[list[Message]] = []
    websocket: Final = _websocket_with_authorization(sent, f"Bearer {key}", client=(peer, 8000))

    if allowed:
        auth: Final = await user_api_key_auth_websocket(websocket)
        assert auth.token == token and sent == []
        return
    with pytest.raises(HTTPException) as rejected:
        await user_api_key_auth_websocket(websocket)
    assert rejected.value.status_code == 403
    assert "Client IP is not allowed" in rejected.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", ["Basic {key}", "Bearer{key}", "bearer", "NotBearer {key}", "Token {key}"])
async def test_user_api_key_auth_websocket_rejects_a_non_bearer_authorization_header(
    authorization: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket

    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", {})
    sent: Final[list[Message]] = []

    with pytest.raises(HTTPException) as rejection:
        await user_api_key_auth_websocket(_websocket_with_authorization(sent, authorization.format(key=MASTER_KEY)))

    assert rejection.value.status_code == 403
    assert rejection.value.detail == "Invalid Authorization header format"
    assert sent == [{"type": "websocket.close", "code": status.WS_1008_POLICY_VIOLATION, "reason": ""}]


@pytest.mark.asyncio
async def test_user_api_key_auth_websocket_carries_asgi_path():
    """
    The synthetic Request must carry the ASGI scope's ``path`` so
    ``get_request_route`` returns the real WebSocket path, not a value
    reconstructed from the (Host-poisonable) ``websocket.url``.
    """
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket

    mock_websocket = MagicMock(spec=WebSocket)
    mock_websocket.query_params = {"model": "some_model"}
    mock_websocket.headers = {"authorization": "Bearer some_api_key"}
    mock_websocket.scope = {
        "type": "websocket",
        "path": "/v1/realtime",
        "root_path": "",
        "headers": [(b"authorization", b"Bearer some_api_key")],
    }
    mock_websocket.url = URL(url="/v1/realtime")

    with patch("litellm.proxy.auth.user_api_key_auth.user_api_key_auth", autospec=True) as mock_user_api_key_auth:
        await user_api_key_auth_websocket(mock_websocket)

        request_arg = mock_user_api_key_auth.call_args.kwargs["request"]
        assert request_arg.scope.get("path") == "/v1/realtime"
        assert request_arg.scope.get("root_path") == ""


@pytest.mark.asyncio
async def test_user_api_key_auth_live_websocket_ignores_query_model():
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_live_websocket

    mock_websocket = MagicMock(spec=WebSocket)
    mock_websocket.query_params = {"model": "gpt-realtime"}
    mock_websocket.headers = {"authorization": "Bearer some_api_key"}
    mock_websocket.scope = {"headers": [(b"authorization", b"Bearer some_api_key")]}
    mock_websocket.url = URL(url="/v1/live/sessions?model=gpt-realtime")

    with patch("litellm.proxy.auth.user_api_key_auth.user_api_key_auth", autospec=True) as mock_user_api_key_auth:
        await user_api_key_auth_live_websocket(mock_websocket)

    request_arg = mock_user_api_key_auth.call_args.kwargs["request"]
    assert json.loads(await request_arg.body()) == {"model": ""}
    mock_user_api_key_auth.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth_name", "path"),
    [("user_api_key_auth_websocket", "/v1/responses"), ("user_api_key_auth_realtime_websocket", "/v1/realtime")],
)
async def test_websocket_without_a_model_is_refused_for_a_role_limited_to_other_models(
    auth_name: str, path: str
) -> None:
    from litellm.proxy.auth import user_api_key_auth as auth_module

    async def role_limited_auth(request, api_key: str) -> UserAPIKeyAuth:
        if json.loads(await request.body())["model"] not in ("chat",):
            raise HTTPException(status_code=403, detail="role may only call chat")
        return UserAPIKeyAuth(api_key=api_key)

    websocket: Final = MagicMock(spec=WebSocket)
    websocket.query_params = {}
    websocket.headers = {"authorization": "Bearer some_api_key"}
    websocket.scope = {"type": "websocket", "path": path, "headers": [(b"authorization", b"Bearer some_api_key")]}
    websocket.url = URL(url=path)
    websocket.close = AsyncMock()

    with patch("litellm.proxy.auth.user_api_key_auth.user_api_key_auth", side_effect=role_limited_auth):
        with pytest.raises(HTTPException) as raised:
            await getattr(auth_module, auth_name)(websocket)

    assert raised.value.status_code == 403
    websocket.close.assert_awaited_once_with(code=status.WS_1008_POLICY_VIOLATION)


@pytest.mark.asyncio
async def test_accepted_websocket_reauthorizes_the_frame_model_without_closing():
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_accepted_websocket_for_model

    mock_websocket = MagicMock(spec=WebSocket)
    mock_websocket.query_params = {}
    mock_websocket.headers = {"authorization": "Bearer some_api_key"}
    mock_websocket.scope = {
        "type": "websocket",
        "path": "/v1/live/sessions",
        "headers": [(b"authorization", b"Bearer some_api_key")],
    }
    mock_websocket.url = URL(url="/v1/live/sessions")
    denial = ProxyException("denied", "user_model_access_denied", "model", 403)

    with patch(
        "litellm.proxy.auth.user_api_key_auth.user_api_key_auth", autospec=True, side_effect=denial
    ) as mock_user_api_key_auth:
        with pytest.raises(ProxyException) as raised:
            await user_api_key_auth_accepted_websocket_for_model(mock_websocket, "gpt-live-1")

    assert raised.value is denial
    request_arg = mock_user_api_key_auth.call_args.kwargs["request"]
    assert json.loads(await request_arg.body()) == {"model": "gpt-live-1"}
    assert request_arg.scope.get("path") == "/v1/live/sessions"
    assert mock_user_api_key_auth.call_args.kwargs["api_key"] == "Bearer some_api_key"
    mock_websocket.close.assert_not_called()


@pytest.mark.parametrize("enforce_rbac", [True, False])
@pytest.mark.asyncio
async def test_jwt_without_a_role_is_refused_only_when_rbac_is_enforced(
    enforce_rbac: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.auth import core
    from litellm.proxy.auth import jwt as proxy_jwt

    _serve_jwks(
        monkeypatch,
        LiteLLM_JWTAuth(
            admin_jwt_scope="litellm_proxy_endpoints_access",
            admin_allowed_routes=["openai_routes", "info_routes"],
            enforce_rbac=enforce_rbac,
        ),
    )
    token: Final = _signed_jwt({"sub": "44a87a63-ab55-4785-b2af-3369eec8e139"})

    if enforce_rbac:
        with pytest.raises(HTTPException):
            await proxy_jwt.authorize(core.proxy_settings(), token, "/v1/chat/completions", "POST", provisioning=True)
    else:
        result: Final = await proxy_jwt.authorize(
            core.proxy_settings(), token, "/v1/chat/completions", "POST", provisioning=True
        )
        assert result["is_proxy_admin"] is False


@pytest.mark.asyncio
async def test_a_pass_through_route_registered_after_startup_joins_openai_routes_for_jwt_admins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LiteLLMRoutes
    from litellm.proxy.auth import core
    from litellm.proxy.auth import jwt as proxy_jwt

    _serve_jwks(
        monkeypatch,
        LiteLLM_JWTAuth(admin_jwt_scope="litellm_proxy_endpoints_access", admin_allowed_routes=["openai_routes"]),
    )
    token: Final = _signed_jwt(
        {"sub": "44a87a63-ab55-4785-b2af-3369eec8e139", "scope": "litellm_proxy_endpoints_access"}
    )
    route: Final = "/registered-after-startup"

    with pytest.raises(Exception, match="Admin not allowed to access this route"):
        await proxy_jwt.authorize(core.proxy_settings(), token, route, "POST", provisioning=True)

    LiteLLMRoutes.openai_routes.value.append(route)
    try:
        result: Final = await proxy_jwt.authorize(core.proxy_settings(), token, route, "POST", provisioning=True)
    finally:
        LiteLLMRoutes.openai_routes.value.remove(route)

    assert result["is_proxy_admin"] is True


@pytest.mark.parametrize("method", ["GET", "DELETE"])
@pytest.mark.asyncio
async def test_a_jwt_route_list_gets_nothing_from_a_route_group_scoped_by_http_method(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A JWT route list matches by path alone, so a group that grants a path for one HTTP method is
    not one it can name: naming the Skills Hub reading group opens no route, the delete on a
    skill's path included."""
    from litellm.proxy.auth import core
    from litellm.proxy.auth import jwt as proxy_jwt

    _serve_jwks(
        monkeypatch,
        LiteLLM_JWTAuth(
            admin_jwt_scope="litellm_proxy_endpoints_access", admin_allowed_routes=["skill_hub_catalog_routes"]
        ),
    )
    token: Final = _signed_jwt(
        {"sub": "44a87a63-ab55-4785-b2af-3369eec8e139", "scope": "litellm_proxy_endpoints_access"}
    )

    with pytest.raises(Exception, match="Admin not allowed to access this route"):
        await proxy_jwt.authorize(
            core.proxy_settings(), token, "/skill-hub/skills/release-notes", method, provisioning=True
        )


def test_user_api_key_auth_end_user_str():
    from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth

    user_api_key_args = {
        "api_key": MASTER_KEY,
        "parent_otel_span": None,
        "user_role": LitellmUserRoles.PROXY_ADMIN,
        "end_user_id": "1",
        "user_id": "default_user_id",
    }

    user_api_key_auth = UserAPIKeyAuth(**user_api_key_args)
    assert user_api_key_auth.end_user_id == "1"


@pytest.mark.parametrize(
    "route, request_data, expected_model",
    [
        ("/v1/chat/completions", {"model": "gpt-4"}, "gpt-4"),
        ("/v1/completions", {"model": "gpt-4"}, "gpt-4"),
        ("/v1/chat/completions", {}, None),
        ("/v1/completions", {}, None),
        ("/openai/deployments/gpt-4", {}, "gpt-4"),
        ("/openai/deployments/gpt-4", {"model": "gpt-4o"}, "gpt-4o"),
    ],
)
def test_get_model_from_request(route, request_data, expected_model):
    from litellm.proxy.auth.user_api_key_auth import get_model_from_request

    assert get_model_from_request(request_data, route) == expected_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route_template",
    [
        "/v1beta/models/{model}:generateContent",
        "/models/{model}:streamGenerateContent",
        "/openai/deployments/{model}/images/generations",
        "/openai/deployments/{model}/images/edits",
    ],
)
@pytest.mark.parametrize("body", [{"model": "cheap-model"}, {"target_model_names": ["cheap-model"]}])
async def test_key_model_allowlist_applies_to_the_model_selected_by_the_url(
    monkeypatch: pytest.MonkeyPatch, route_template: str, body: dict[str, object]
) -> None:
    from litellm.proxy._types import ProxyErrorTypes
    from litellm.proxy.auth.user_api_key_auth import enforce_key_and_fallback_model_access

    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", None)
    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", {})
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_model", None)
    router: Final = litellm.Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": f"openai/{name}", "api_key": "sk-fake"}}
            for name in ("cheap-model", "premium-model")
        ]
    )
    token: Final = UserAPIKeyAuth(models=["cheap-model"])

    async def authorize(url_model: str) -> None:
        route: Final = route_template.format(model=url_model)
        request: Final = StarletteRequest(
            {"type": "http", "method": "POST", "path": route, "headers": [], "query_string": b""}
        )
        await enforce_key_and_fallback_model_access(
            valid_token=token,
            request_data=dict(body),
            route=route,
            request=request,
            llm_model_list=list(router.model_list),
            llm_router=router,
        )

    await authorize("cheap-model")
    with pytest.raises(ProxyException) as exc_info:
        await authorize("premium-model")
    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied


@pytest.mark.asyncio
async def test_jwt_non_admin_team_route_access(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_jwks(monkeypatch, LiteLLM_JWTAuth())
    token: Final = _signed_jwt({"sub": "not-an-admin"})
    request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/team/new",
            "headers": [(b"authorization", f"Bearer {token}".encode())],
        }
    )

    with pytest.raises(ProxyException) as exc_info:
        await user_api_key_auth(request=request, api_key=f"Bearer {token}")

    assert "Only proxy admin can be used to generate" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_x_litellm_api_key():
    """
    Check if auth can pick up x-litellm-api-key header, even if Bearer token is provided.

    On a master-key match, ``UserAPIKeyAuth.api_key`` (and the derived
    ``token``) are now the stable alias ``LITELLM_PROXY_MASTER_KEY_ALIAS``
    rather than ``hash_token(master_key)`` — the master key (or its hash)
    must not propagate into spend logs / metrics / audit trails.
    """
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
    from litellm.proxy._types import (
        LiteLLM_TeamTable,
        LiteLLM_TeamTableCachedObj,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    master_key = MASTER_KEY

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", master_key)
    setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())

    ignored_key = "aj12445"

    # Create request with headers as bytes
    request = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    request._url = URL(url="/chat/completions")

    valid_token = await user_api_key_auth(
        request=request,
        api_key="Bearer " + ignored_key,
        custom_litellm_key_header=master_key,
    )
    assert valid_token.token == LITELLM_PROXY_MASTER_KEY_ALIAS
    assert valid_token.token != hash_token(master_key)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "api_key", "custom_litellm_key_header"),
    [
        ({"Authorization": "Bearer sk-lit9211-master"}, "Bearer sk-lit9211-master", None),
        ({"x-litellm-api-key": "Bearer sk-lit9211-master"}, "", "Bearer sk-lit9211-master"),
        (
            {"X-Custom-Key": "Bearer sk-lit9211-master", "Authorization": "Bearer sk-wrong"},
            "Bearer sk-wrong",
            None,
        ),
    ],
)
async def test_auth_custom_key_header_precedence_and_fallback(
    headers: dict[str, str],
    api_key: str,
    custom_litellm_key_header: str | None,
    monkeypatch: pytest.MonkeyPatch,
):
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "master_key", "sk-lit9211-master")
    monkeypatch.setattr(proxy_server, "general_settings", {"litellm_key_header_name": "X-Custom-Key"})

    request_headers = [(name.lower().encode(), value.encode()) for name, value in headers.items()]
    request = Request(
        scope={
            "type": "http",
            "method": "POST",
            "path": "/chat/completions",
            "headers": request_headers,
        },
        receive=AsyncMock(return_value={"type": "http.request", "body": b"", "more_body": False}),
    )
    request._url = URL(url="/chat/completions")

    valid_token = await user_api_key_auth(
        request=request,
        api_key=api_key,
        custom_litellm_key_header=custom_litellm_key_header,
    )

    assert valid_token.user_role == LitellmUserRoles.PROXY_ADMIN
    assert valid_token.api_key == LITELLM_PROXY_MASTER_KEY_ALIAS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("master_key", "presented"),
    [
        pytest.param("BEARER example-admin-secret", "BEARER example-admin-secret", id="raw_uppercase_master_key"),
        pytest.param("bEaReR example-admin-secret", "bEaReR example-admin-secret", id="raw_mixed_case_master_key"),
        pytest.param("example-admin-secret", "BEARER example-admin-secret", id="uppercase_scheme_then_master_key"),
    ],
)
async def test_litellm_key_header_authenticates_a_raw_master_key_that_starts_with_a_bearer_scheme(
    master_key: str, presented: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", master_key)
    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", {})
    request: Final = FastAPIRequest(
        scope={
            "type": "http",
            "method": "GET",
            "path": "/v1/models",
            "headers": [(b"x-litellm-api-key", presented.encode())],
        },
        receive=AsyncMock(return_value={"type": "http.request", "body": b"", "more_body": False}),
    )

    authorized: Final = await user_api_key_auth(request=request, api_key="", custom_litellm_key_header=presented)

    assert authorized.user_role == LitellmUserRoles.PROXY_ADMIN
    assert authorized.api_key == LITELLM_PROXY_MASTER_KEY_ALIAS


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_header_value", [b"Bearer sk-wrong", b""])
async def test_auth_rejects_wrong_or_empty_present_custom_header(
    custom_header_value: bytes, monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
):
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy import proxy_server
    from litellm.proxy._types import ProxyException

    monkeypatch.setattr(proxy_server, "master_key", "sk-lit9211-master")
    monkeypatch.setattr(proxy_server, "general_settings", {"litellm_key_header_name": "X-Custom-Key"})
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_with_empty_config())

    request = Request(
        scope={
            "type": "http",
            "method": "POST",
            "path": "/chat/completions",
            "headers": [
                (b"x-custom-key", custom_header_value),
                (b"authorization", b"Bearer sk-lit9211-master"),
            ],
        },
        receive=AsyncMock(return_value={"type": "http.request", "body": b"", "more_body": False}),
    )
    request._url = URL(url="/chat/completions")

    with pytest.raises(ProxyException) as exc_info:
        await user_api_key_auth(request=request, api_key="Bearer sk-lit9211-master")

    assert exc_info.value.code == "401"


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", [None, ""], ids=["no_key", "no_bearer_prefix"])
async def test_auth_rejection_without_a_usable_key_has_a_json_null_param(
    api_key: str | None, monkeypatch: pytest.MonkeyPatch
):
    from fastapi import Request

    from litellm.proxy import proxy_server
    from litellm.proxy._types import ProxyErrorTypes, ProxyException

    monkeypatch.setattr(proxy_server, "master_key", "sk-test-master")
    monkeypatch.setattr(proxy_server, "general_settings", {})
    request = Request(
        scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []},
        receive=AsyncMock(return_value={"type": "http.request", "body": b"", "more_body": False}),
    )
    request._url = URL(url="/chat/completions")

    with pytest.raises(ProxyException) as exc_info:
        await user_api_key_auth(request=request, api_key=api_key)

    body = json.loads(json.dumps({"error": exc_info.value.to_dict()}))
    assert body["error"]["code"] == "401"
    assert body["error"]["type"] == ProxyErrorTypes.auth_error.value
    assert body["error"]["param"] is None


@pytest.mark.asyncio
async def test_user_api_key_from_query_param():
    """Ensure user_api_key_auth reads API key from `key` query parameter."""
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    user_key = "sk-query-1234"
    user_api_key_cache.set_cache(
        key=AuthObject.virtual_key(hash_token(user_key)), value=UserAPIKeyAuth(token=hash_token(user_key))
    )

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())

    request = Request(
        scope={
            "type": "http",
            "path": "/v1beta/models/gemini:streamGenerateContent",
            "query_string": f"alt=sse&key={user_key}".encode(),
            "headers": [],
        }
    )
    request._url = URL(url=f"/v1beta/models/gemini:streamGenerateContent?alt=sse&key={user_key}")

    async def return_body():
        return b"{}"

    request.body = return_body

    valid_token = await user_api_key_auth(request=request, api_key="")
    assert valid_token.token == hash_token(user_key)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_id,user_model_max_budget,expected_calls",
    [
        ("u-1", {"gpt-4": {"budget_limit": 1.0, "time_period": "1mo"}}, 1),
        ("u-1", {}, 0),
        ("u-1", None, 0),
        (None, {"gpt-4": {"budget_limit": 1.0, "time_period": "1mo"}}, 0),
    ],
    ids=["enforced", "empty_budget", "no_budget", "no_user_id"],
)
async def test_check_user_model_budget(user_id, user_model_max_budget, expected_calls):
    """
    An internal user's model_max_budget must reach the limiter. Before this it was
    stored on LiteLLM_UserTable, accepted by /user/new and /user/update, and read
    by nothing, so a user-level per-model budget never blocked anything.
    """
    from litellm.proxy.auth.user_api_key_auth import check_user_model_budget

    calls = []

    class _Limiter:
        async def is_user_within_model_budget(
            self, user_id: str, user_model_max_budget: Mapping[str, object], model: str, team_id: str | None = None
        ) -> bool:
            calls.append((user_id, user_model_max_budget, model))
            return True

    valid_token = UserAPIKeyAuth(
        token="hash",
        user_id=user_id,
        user_model_max_budget=user_model_max_budget,
    )
    await check_user_model_budget(
        valid_token=valid_token,
        model_max_budget_limiter=_Limiter(),
        models=["gpt-4"],
    )
    assert len(calls) == expected_calls
    if expected_calls:
        assert calls[0] == ("u-1", user_model_max_budget, "gpt-4")


@pytest.mark.asyncio
async def test_user_model_max_budget_is_threaded_onto_the_auth_object():
    """
    The limiter can only enforce what auth carries. Regression for the user row's
    model_max_budget being dropped on the way into UserAPIKeyAuth.
    """
    from datetime import datetime

    from litellm.proxy.auth.user_api_key_auth import return_user_api_key_auth_obj

    budget = {"gpt-4": {"budget_limit": 1.0, "time_period": "1mo"}}
    user_obj = LiteLLM_UserTable(
        user_id="u-1",
        max_budget=None,
        spend=0.0,
        user_email=None,
        models=[],
        model_max_budget=budget,
    )

    auth_obj = await return_user_api_key_auth_obj(
        user_obj=user_obj,
        api_key=MASTER_KEY,
        parent_otel_span=None,
        valid_token_dict={"token": "hash"},
        route="/chat/completions",
        start_time=datetime.now(),
        user_role=LitellmUserRoles.INTERNAL_USER,
    )
    assert auth_obj.user_model_max_budget == budget


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "over_budget,expect_refusal",
    [(True, True), (False, False)],
    ids=["over_budget_is_refused", "under_budget_is_served"],
)
async def test_user_model_budget_is_enforced_through_user_api_key_auth(over_budget, expect_refusal):
    """
    Drive the real auth entry point, not the helper.

    The user's model_max_budget lives on the user row, and the joint
    verification-token view auth builds its token from does not carry it. A test
    that only exercises the helper passes while the whole path is inert, so this
    one goes through user_api_key_auth with a key that has no per-model budget of
    its own and asserts the USER's budget decides the outcome.
    """
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import Litellm_EntityType, LiteLLM_UserTable, UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.hooks.model_max_budget_limiter import model_budget_spend_cache_key
    from litellm.proxy.proxy_server import (
        hash_token,
        model_max_budget_limiter,
        user_api_key_cache,
    )

    user_id = "user-model-budget"
    model = "gpt-4o"
    key = "sk-user-model-budget"
    hashed = hash_token(key)
    user_model_max_budget = {model: {"budget_limit": 1.0, "time_period": "1mo"}}

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())

    await user_api_key_cache.async_set_cache(
        key=AuthObject.virtual_key(hashed),
        value=UserAPIKeyAuth(token=hashed, user_id=user_id, models=[], model_max_budget={}),
        model_type=UserAPIKeyAuth,
    )
    await model_max_budget_limiter.dual_cache.async_set_cache(
        key=model_budget_spend_cache_key(
            entity_type=Litellm_EntityType.USER,
            entity_id=user_id,
            budget_model=model,
            budget_duration="1mo",
        ),
        value=5.0 if over_budget else 0.25,
        ttl=600,
    )

    request = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    request._url = URL(url="/chat/completions")

    async def return_body():
        return f'{{"model": "{model}"}}'.encode()

    request.body = return_body

    async def fake_get_user_object(**kwargs):
        return LiteLLM_UserTable(
            user_id=user_id,
            max_budget=None,
            spend=0.0,
            user_email=None,
            models=[],
            model_max_budget=user_model_max_budget,
        )

    with patch(
        "litellm.proxy.auth.host.python.get_user_object",
        new=fake_get_user_object,
    ):
        if expect_refusal:
            with pytest.raises(Exception, match=r"(?i)budget") as exc:
                await user_api_key_auth(request=request, api_key="Bearer " + key)
            assert user_id in str(exc.value)
        else:
            result = await user_api_key_auth(request=request, api_key="Bearer " + key)
            # The budget must also reach the token, or the post-call increment
            # has nothing to charge and the counter never grows.
            assert result.user_model_max_budget == user_model_max_budget


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "over_budget,expect_refusal",
    [(True, True), (False, False)],
    ids=["over_budget_is_refused", "under_budget_is_served"],
)
async def test_jwt_user_model_budget_is_enforced_before_the_jwt_path_returns(over_budget, expect_refusal):
    """
    JWT auth returns its own token instead of falling through to the
    virtual-key budget checks, so the user's per-model budget has to be enforced
    on that path explicitly.

    The dangerous shape is not "no tracking": the post-call increment charges the
    JWT user's counter either way, so without this check the counter grows and
    nothing ever reads it, which looks enforced and is not.
    """
    from litellm.proxy._types import Litellm_EntityType, UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import check_user_model_budget
    from litellm.proxy.hooks.model_max_budget_limiter import model_budget_spend_cache_key
    from litellm.proxy.proxy_server import model_max_budget_limiter

    user_id = "jwt-user-model-budget"
    model = "gpt-4o"
    user_model_max_budget = {model: {"budget_limit": 1.0, "time_period": "1mo"}}

    await model_max_budget_limiter.dual_cache.async_set_cache(
        key=model_budget_spend_cache_key(
            entity_type=Litellm_EntityType.USER,
            entity_id=user_id,
            budget_model=model,
            budget_duration="1mo",
        ),
        value=5.0 if over_budget else 0.25,
        ttl=600,
    )

    # The token the JWT branch builds and returns.
    valid_token = UserAPIKeyAuth(
        api_key=None,
        user_id=user_id,
        user_model_max_budget=user_model_max_budget,
    )

    if expect_refusal:
        with pytest.raises(litellm.BudgetExceededError) as exc:
            await check_user_model_budget(
                valid_token=valid_token,
                model_max_budget_limiter=model_max_budget_limiter,
                models=[model],
            )
        assert exc.value.entity_type == Litellm_EntityType.USER.value
    else:
        await check_user_model_budget(
            valid_token=valid_token,
            model_max_budget_limiter=model_max_budget_limiter,
            models=[model],
        )


@pytest.mark.asyncio
async def test_user_budget_lookup_tolerates_an_unreadable_user():
    """
    `get_user_object(user_id_upsert=False)` raises a bare Exception when the row
    is simply ABSENT, which is the ordinary state for a custom-auth deployment
    that never writes users to the proxy DB. Refusing on that exception would
    turn "no user row" into a 4xx for every such request, and a transient DB
    blip into a full outage.

    The virtual-key path makes the same call and swallows the same exception
    ("Unable to get user from db/cache. Setting user_obj to None"), so this is
    the established contract, not a shortcut. There is also nothing to enforce:
    the budget being looked up lives on the row that could not be read.
    """
    from litellm.proxy.auth.user_api_key_auth import _read_user_model_max_budget

    prisma_client = MagicMock()

    with patch(
        "litellm.proxy.auth.user_api_key_auth.get_user_object",
        new=AsyncMock(side_effect=Exception("No user table row")),
    ):
        budget = await _read_user_model_max_budget(
            user_id="user-with-no-row",
            prisma_client=prisma_client,
            user_api_key_cache=UserApiKeyCache(),
            parent_otel_span=None,
            proxy_logging_obj=MagicMock(),
        )

    assert budget is None


@pytest.mark.asyncio
async def test_user_budget_lookup_is_also_unenforced_when_the_database_is_down():
    """
    KNOWN LIMITATION, pinned deliberately rather than discovered later.

    `get_user_object` lets a connection-level outage propagate as-is and rewrites
    every other read failure (a query-level Prisma error, a malformed row) into
    the same `ValueError("User doesn't exist in db...")` as an absent row, and
    `_read_user_model_max_budget` swallows every exception either way.

    So tolerating the absent case, which the test above requires, also
    tolerates an outage, and a user who DOES have a per-model budget goes
    unenforced while the DB is unreachable. This is pre-existing behaviour of
    the virtual-key path; it is not introduced here. Distinguishing them needs
    `_read_user_model_max_budget` to let an outage through the way the JWT
    path does.
    """
    from litellm.proxy.auth.user_api_key_auth import _read_user_model_max_budget

    db_down = ValueError("User doesn't exist in db. 'user_id'=u-1. Got error - Connection refused")

    with patch(
        "litellm.proxy.auth.user_api_key_auth.get_user_object",
        new=AsyncMock(side_effect=db_down),
    ):
        budget = await _read_user_model_max_budget(
            user_id="u-1",
            prisma_client=MagicMock(),
            user_api_key_cache=UserApiKeyCache(),
            parent_otel_span=None,
            proxy_logging_obj=MagicMock(),
        )

    assert budget is None


@pytest.mark.asyncio
async def test_user_budget_lookup_returns_the_budget_when_the_row_reads():
    """Positive control: the tolerance above must not be swallowing every result."""
    from litellm.proxy.auth.user_api_key_auth import _read_user_model_max_budget

    stored = {"claude-opus-4-8": {"budget_limit": 1.0, "time_period": "18h"}}
    user_obj = MagicMock()
    user_obj.model_max_budget = stored

    with patch(
        "litellm.proxy.auth.user_api_key_auth.get_user_object",
        new=AsyncMock(return_value=user_obj),
    ):
        budget = await _read_user_model_max_budget(
            user_id="user-1",
            prisma_client=MagicMock(),
            user_api_key_cache=UserApiKeyCache(),
            parent_otel_span=None,
            proxy_logging_obj=MagicMock(),
        )

    assert budget == stored


def test_custom_auth_also_skips_budget_checks_for_zero_cost_models():
    """
    The custom-auth helper runs its own key, user and end-user per-model budget
    checks. If it does not honour the zero-cost skip that the JWT and
    virtual-key paths honour, the same free request is refused under one auth
    method and served under the others.

    Asserted structurally, on the same reasoning as the sibling test: the defect
    is a check sitting outside a guard, and it must hold for checks added later
    rather than only for whichever request a behavioural test happened to drive.
    """
    import ast
    import inspect
    import textwrap

    from litellm.proxy.auth import user_api_key_auth as auth_module

    src = textwrap.dedent(inspect.getsource(auth_module._run_post_custom_auth_checks))
    tree = ast.parse(src)

    assert "skip_budget_checks" in src, "the custom-auth path never computes the zero-cost skip flag"

    budget_calls = (
        "check_key_model_budget_with_fallback",
        "check_user_model_budget",
        "is_end_user_within_model_budget",
    )

    def guarding_ifs(target: ast.AST) -> list[ast.If]:
        return [
            node for node in ast.walk(tree) if isinstance(node, ast.If) and any(sub is target for sub in ast.walk(node))
        ]

    def mentions_skip(node: ast.If) -> bool:
        return any(isinstance(sub, ast.Name) and sub.id == "skip_budget_checks" for sub in ast.walk(node.test))

    for call_name in budget_calls:
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Name) and node.func.id == call_name)
                or (isinstance(node.func, ast.Attribute) and node.func.attr == call_name)
            )
        ]
        assert calls, f"{call_name} is no longer called here; update this invariant"
        for call in calls:
            assert any(mentions_skip(node) for node in guarding_ifs(call)), (
                f"{call_name} runs even for a zero-cost model, so custom auth refuses "
                "requests the JWT and virtual-key paths serve"
            )


def test_custom_auth_attaches_the_user_budget_even_when_it_does_not_enforce():
    """
    The post-call spend hook reads `user_model_max_budget` off the token, so the
    attach has to happen whether or not THIS request was enforceable. Gating it
    on the same condition as the check leaves the user's counter uncharged for
    every request with no resolvable model or a zero-cost one, which is exactly
    the untracked-spend defect this PR fixes.

    Structural, because the failure is an assignment sitting inside a guard.
    """
    import ast
    import inspect
    import textwrap

    from litellm.proxy.auth import user_api_key_auth as auth_module

    tree = ast.parse(textwrap.dedent(inspect.getsource(auth_module._run_post_custom_auth_checks)))

    attaches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Attribute) and t.attr == "user_model_max_budget" for t in node.targets)
    ]
    assert attaches, "custom auth no longer attaches the user budget at all"

    for attach in attaches:
        enclosing_ifs = [
            node for node in ast.walk(tree) if isinstance(node, ast.If) and any(sub is attach for sub in ast.walk(node))
        ]
        assert not enclosing_ifs, (
            "the user budget is attached inside a conditional, so the spend hook "
            "cannot charge the user counter whenever that condition is false"
        )


def _rejected_websocket(sent: list[Message], bearer: str) -> WebSocket:
    return _websocket_with_authorization(sent, f"Bearer {bearer}")


def _serve_virtual_key(monkeypatch: pytest.MonkeyPatch, user_key: str, token: UserAPIKeyAuth) -> None:
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    user_api_key_cache.set_cache(key=AuthObject.virtual_key(hash_token(user_key)), value=token)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(litellm, "log_client_error_tracebacks", False)
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)


@pytest.mark.asyncio
async def test_user_api_key_auth_websocket_logs_a_model_access_denial_as_one_warning_without_a_traceback(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket
    from litellm.proxy.proxy_server import hash_token

    user_key: Final = "sk-websocket-key-limited-to-mini"
    _serve_virtual_key(
        monkeypatch,
        user_key,
        UserAPIKeyAuth(token=hash_token(user_key), models=["gpt-5.4-mini"]),
    )
    sent: Final[list[Message]] = []
    with (
        caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name),
        pytest.raises(HTTPException) as rejection,
    ):
        await user_api_key_auth_websocket(_rejected_websocket(sent, user_key))

    assert rejection.value.status_code == 403
    assert sent == [{"type": "websocket.close", "code": status.WS_1008_POLICY_VIOLATION, "reason": ""}]
    proxy_records: Final = [record for record in caplog.records if record.name == verbose_proxy_logger.name]
    assert [record.getMessage() for record in proxy_records if record.exc_info is not None] == []
    assert [record.getMessage() for record in proxy_records if record.levelno == logging.WARNING] == [
        "key not allowed to access model. This key can only access models=['gpt-5.4-mini']. Tried to access gpt-5.4"
    ]


@pytest.mark.asyncio
async def test_user_api_key_auth_websocket_rejection_adds_no_traceback_for_other_auth_errors(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket
    from litellm.proxy.proxy_server import hash_token

    user_key: Final = "sk-websocket-key-expired-in-2020"
    expired_in_2020: Final = "2020-01-01T00:00:00+00:00"
    _serve_virtual_key(
        monkeypatch,
        user_key,
        UserAPIKeyAuth(token=hash_token(user_key), expires=expired_in_2020),
    )
    sent: Final[list[Message]] = []
    with (
        caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name),
        pytest.raises(HTTPException) as rejection,
    ):
        await user_api_key_auth_websocket(_rejected_websocket(sent, user_key))

    assert rejection.value.status_code == 403
    assert "expired key" in str(rejection.value.detail).lower()
    assert sent == [{"type": "websocket.close", "code": status.WS_1008_POLICY_VIOLATION, "reason": ""}]
    proxy_records: Final = [record for record in caplog.records if record.name.startswith(verbose_proxy_logger.name)]
    assert [record.getMessage() for record in proxy_records if record.exc_info is not None] == []
    assert [record.levelno for record in proxy_records if record.levelno >= logging.WARNING] == [logging.WARNING]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_data, expect_user_model_budget_check",
    [
        ({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, False),
        ({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, False),
        ({"jsonrpc": "2.0", "id": 1, "method": "tools/call"}, True),
    ],
)
async def test_jwt_path_skips_user_model_budget_only_for_zero_spend_mcp_methods(
    monkeypatch: pytest.MonkeyPatch,
    request_data: dict[str, object],
    expect_user_model_budget_check: bool,
) -> None:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    monkeypatch.setattr(  # test-quality-ok: the registry is a module singleton read by the budget check; no injection seam
        global_mcp_server_manager,
        "config_mcp_servers",
        {
            "paid-id": MCPServer(
                server_id="paid-id",
                name="paid_tools",
                alias="paid_tools",
                url="https://example.invalid/mcp",
                transport=MCPTransport.http,
                mcp_info={"server_name": "paid_tools", "mcp_server_cost_info": {"default_cost_per_query": 0.5}},
            )
        },
    )

    await litellm.proxy.proxy_server.user_api_key_cache.async_set_cache(
        key=AuthObject.user("jwt-user"),
        value=LiteLLM_UserTable(
            user_id="jwt-user", model_max_budget={"gpt-4o": {"budget_limit": 1.0, "time_period": "1d"}}
        ),
        model_type=LiteLLM_UserTable,
    )
    _serve_jwks(monkeypatch, LiteLLM_JWTAuth(user_id_jwt_field="sub"))
    token: Final = _signed_jwt({"sub": "jwt-user"})
    request: Final = StarletteRequest(
        {"type": "http", "method": "POST", "path": "/mcp", "headers": [(b"authorization", f"Bearer {token}".encode())]}
    )
    user_model_budget_check: Final = AsyncMock()

    with patch("litellm.proxy.auth.host.steps.budgets.enforce_user_model_budget", user_model_budget_check):
        result: Final = await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {token}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data=request_data,
        )

    assert result.user_id == "jwt-user"
    assert user_model_budget_check.await_count == (1 if expect_user_model_budget_check else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_type, body",
    [
        pytest.param(
            "Multipart/Form-data; boundary=x",
            b'{"model": "model-a", "api_base": "http://other-host"}',
            id="mixed-case-form-label",
        ),
        pytest.param(
            "application/json",
            '{"model": "model-a", "api_base": "http://other-host"}'.encode("utf-16"),
            id="utf-16-json",
        ),
        pytest.param(
            "application/x-protobuf",
            b'{"model": "model-a", "api_base": "http://other-host", "score": NaN}',
            id="nan-json-under-x-protobuf",
        ),
    ],
)
async def test_user_api_key_auth_refuses_api_base_however_the_body_is_labelled_or_encoded(
    content_type: str, body: bytes
) -> None:
    from fastapi import Request

    from litellm.proxy._types import ProxyException

    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    chunks: Final = iter((body,))

    async def receive() -> Message:
        return {"type": "http.request", "body": next(chunks, b""), "more_body": False}

    request: Final = Request(
        scope={
            "type": "http",
            "method": "POST",
            "path": "/v1/rerank",
            "headers": [(b"content-type", content_type.encode())],
            "query_string": b"",
        },
        receive=receive,
    )
    request._url = URL(url="/v1/rerank")

    with pytest.raises(ProxyException) as exc_info:
        await user_api_key_auth(request=request, api_key="Bearer " + MASTER_KEY)
    assert "is not allowed in request body" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [{}, {"scope": "litellm_proxy_admin"}])
@pytest.mark.parametrize(
    "verified, email_verified", [({"email_verified": False}, False), ({"email_verified": "false"}, False), ({}, None)]
)
async def test_jwt_passes_whether_the_token_marks_its_email_unverified_to_the_sign_in(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    scope: dict[str, object],
    verified: dict[str, object],
    email_verified: bool | None,
) -> None:
    auth_checks.last_db_access_time.clear()
    table: Final = UserTable(user_row("owner", "owner@example.com"))
    _serve_jwks(
        monkeypatch,
        LiteLLM_JWTAuth(user_id_jwt_field="sub", user_email_jwt_field="email", admin_jwt_scope="litellm_proxy_admin"),
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", prisma_over(table))
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", UserApiKeyCache())
    token: Final = _signed_jwt({"sub": "idp-new", "email": "owner@example.com", **scope, **verified})
    request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "GET",
            "path": "/key/info",
            "headers": [(b"authorization", f"Bearer {token}".encode())],
        }
    )

    with contextlib.suppress(ProxyException):
        await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {token}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={},
        )

    assert [(sign_in["user_email"], sign_in["email_verified"]) for sign_in, _ in rust_auth_stores.user.sign_ins] == [
        ("owner@example.com", email_verified)
    ]


def _qa_websocket(messages):
    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        messages.append(message)

    return WebSocket(
        {
            "type": "websocket",
            "path": "/v1/responses",
            "scheme": "ws",
            "server": ("localhost", 4000),
            "query_string": b"model=qa-model",
            "headers": [(b"authorization", b"Bearer qa-key")],
        },
        receive=receive,
        send=send,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("close_on_auth_error", [True, False])
async def test_websocket_inference_is_denied_when_a_required_baggage_mapping_is_configured(close_on_auth_error):
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket_for_model

    messages = []
    with (
        patch.dict(
            litellm.proxy.proxy_server.general_settings,
            {
                "request_tag_mappings": [
                    {"key": "region", "tag_prefix": "region:"},
                    {"key": "service", "tag_prefix": "app:", "required": True},
                ]
            },
        ),
        patch(
            "litellm.proxy.auth.user_api_key_auth.user_api_key_auth",
            new=AsyncMock(return_value=UserAPIKeyAuth(api_key="qa-key")),
        ),
    ):
        with pytest.raises(HTTPException, match="WebSocket inference is disabled") as error:
            await user_api_key_auth_websocket_for_model(
                _qa_websocket(messages), "qa-model", close_on_auth_error=close_on_auth_error
            )
    assert error.value.status_code == 403
    assert messages == ([{"type": "websocket.close", "code": 1008, "reason": ""}] if close_on_auth_error else [])


@pytest.mark.asyncio
async def test_websocket_invalid_key_is_rejected_before_the_required_baggage_mapping_denial():
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket_for_model

    with (
        patch.dict(
            litellm.proxy.proxy_server.general_settings,
            {"request_tag_mappings": [{"key": "service", "tag_prefix": "app:", "required": True}]},
        ),
        patch(
            "litellm.proxy.auth.user_api_key_auth.user_api_key_auth",
            new=AsyncMock(side_effect=HTTPException(status_code=401, detail="Invalid proxy server token passed")),
        ),
    ):
        with pytest.raises(HTTPException) as error:
            await user_api_key_auth_websocket_for_model(_qa_websocket([]), "qa-model", close_on_auth_error=False)
    assert error.value.status_code == 401


@pytest.mark.asyncio
async def test_websocket_inference_is_allowed_when_no_baggage_mapping_is_required():
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket_for_model

    messages = []
    authorized = UserAPIKeyAuth(api_key="qa-key")
    with (
        patch.dict(
            litellm.proxy.proxy_server.general_settings,
            {"request_tag_mappings": [{"key": "service", "tag_prefix": "app:", "require_budgeted_tag": True}]},
        ),
        patch(
            "litellm.proxy.auth.user_api_key_auth.user_api_key_auth", new=AsyncMock(return_value=authorized)
        ) as http_auth,
    ):
        result = await user_api_key_auth_websocket_for_model(_qa_websocket(messages), "qa-model")
    assert result is authorized
    assert http_auth.await_args.kwargs["api_key"] == "Bearer qa-key"
    assert messages == []


async def _auth_then_serve_chat(monkeypatch, general_settings, body, headers):
    import copy

    from fastapi import Request as FastAPIRequest
    from fastapi import Response

    from litellm.proxy.common_utils.http_parsing_utils import read_request_body
    from litellm.proxy.proxy_server import chat_completion

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4o", "tags": ["app:a"], "mock_response": "hi"},
                "model_info": {"id": "app-deployment"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4o-mini", "tags": ["default"], "mock_response": "hi"},
                "model_info": {"id": "default-deployment"},
            },
        ],
        enable_tag_filtering=True,
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", None)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", general_settings)

    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode()}

    request = FastAPIRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/chat/completions",
            "scheme": "http",
            "server": ("localhost", 4000),
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), *headers],
        },
        receive,
    )
    auth = await user_api_key_auth(request=request, api_key=f"Bearer {MASTER_KEY}")
    cached_body = copy.deepcopy(await read_request_body(request))
    response = Response()
    await chat_completion(request=request, fastapi_response=response, user_api_key_dict=auth)
    return cached_body, response.headers["x-litellm-model-id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "general_settings",
    [{}, {"request_tag_mappings": [{"key": "region", "tag_prefix": "region:"}]}],
    ids=["no_mappings", "mapped_baggage"],
)
async def test_auth_header_tag_merge_keeps_json_string_metadata_tags_routable(monkeypatch, general_settings):
    body = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": json.dumps({"tags": ["app:a"]}),
    }
    cached_body, served_by = await _auth_then_serve_chat(
        monkeypatch,
        general_settings,
        body,
        [(b"x-litellm-tags", b"other"), (b"baggage", b"region=sg")],
    )
    assert served_by == "app-deployment"
    assert cached_body["metadata"] == {"tags": ["app:a", "other"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("client_metadata", ["run-123", 42, ["x"]])
@pytest.mark.parametrize(
    "baggage",
    [[], [(b"baggage", b"region=sg")], [(b"baggage", b"service=a")]],
    ids=["no_baggage", "unmapped_baggage", "mapped_baggage"],
)
async def test_non_object_metadata_is_served_like_unset_mappings_whatever_the_baggage_maps(
    monkeypatch, client_metadata, baggage
):
    body = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}], "metadata": client_metadata}
    headers = [(b"x-litellm-tags", b"app:a"), *baggage]
    unset = await _auth_then_serve_chat(monkeypatch, {}, body, headers)
    mapped = await _auth_then_serve_chat(
        monkeypatch,
        {"request_tag_mappings": [{"key": "service", "tag_prefix": "app:"}]},
        body,
        headers,
    )
    assert mapped == unset
    assert mapped[1] == "app-deployment"


_AWS_BEARER: Final = (
    "AWS4-HMAC-SHA256 Credential=Bearer sk-1/20240101/us-east-1/bedrock/aws4_request, SignedHeaders=host, Signature=abc"
)
_AWS_PLAIN: Final = "AWS4-HMAC-SHA256 Credential=AKIA1/20240101/us-east-1/bedrock/aws4_request, Signature=abc"


async def _presented_key(pairs: tuple[tuple[str, str], ...]) -> str | None:
    request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(name.encode(), value.encode()) for name, value in pairs],
            "query_string": b"",
        }
    )
    key, _ = get_api_key(
        custom_litellm_key_header=await auth_module.custom_litellm_key_header(request),
        api_key=await auth_module.api_key_header(request),
        azure_api_key_header=await auth_module.azure_api_key_header(request),
        anthropic_api_key_header=await auth_module.anthropic_api_key_header(request),
        google_ai_studio_api_key_header=await auth_module.google_ai_studio_api_key_header(request),
        azure_apim_header=await auth_module.azure_apim_header(request),
        pass_through_endpoints=None,
        route="/v1/chat/completions",
        request=request,
    )
    return key


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        pytest.param((("authorization", "Bearer sk-1"),), "sk-1", id="bearer"),
        pytest.param((("authorization", "bearer sk-1"),), "sk-1", id="lowercase_bearer"),
        pytest.param((("authorization", "BEARER sk-1"),), "sk-1", id="uppercase_bearer"),
        pytest.param((("authorization", "bEaReR sk-1"),), "sk-1", id="mixed_case_bearer"),
        pytest.param((("authorization", "Bearer Bearer sk-1"),), "sk-1", id="doubled_scheme"),
        pytest.param((("authorization", "bearer bearer sk-1"),), "sk-1", id="doubled_lowercase_scheme"),
        pytest.param((("authorization", "BEARER"),), "", id="scheme_without_credential"),
        pytest.param((("authorization", "BEARERsk-1"),), "", id="scheme_glued_to_credential"),
        pytest.param((("authorization", "BEARER\tsk-1"),), "", id="tab_is_not_a_separator"),
        pytest.param((("authorization", "Basic sk-1"),), "sk-1", id="basic"),
        pytest.param((("authorization", "Bearer sk-Bearer 1"),), "sk-1", id="every_occurrence_stripped"),
        pytest.param((("authorization", "Token sk-1"),), "", id="unknown_scheme_is_no_key"),
        pytest.param((("authorization", _AWS_BEARER),), "sk-1", id="aws_bearer"),
        pytest.param((("authorization", _AWS_PLAIN),), "AKIA1", id="aws_credential"),
        pytest.param((("authorization", "AWS4-HMAC-SHA256 Signature=abc"),), "", id="aws_without_credential"),
        pytest.param((("x-litellm-api-key", "Bearer sk-1"),), "sk-1", id="litellm_header_bearer"),
        pytest.param((("x-litellm-api-key", "sk-1"),), "sk-1", id="litellm_header_raw"),
        pytest.param((("x-litellm-api-key", "BEARER sk-1"),), "sk-1", id="litellm_header_uppercase_bearer"),
        pytest.param((("x-litellm-api-key", "Bearer Bearer sk-1"),), "sk-1", id="litellm_header_doubled_scheme"),
        pytest.param(
            (("x-litellm-api-key", "AWS4-HMAC-SHA256 x"),),
            "AWS4-HMAC-SHA256 x",
            id="litellm_header_aws_without_credential",
        ),
        pytest.param((("api-key", "sk-1"),), "sk-1", id="azure"),
        pytest.param((("x-api-key", "sk-1"),), "sk-1", id="anthropic"),
        pytest.param((("x-goog-api-key", "sk-1"),), "sk-1", id="google"),
        pytest.param((("ocp-apim-subscription-key", "sk-1"),), "sk-1", id="apim"),
        pytest.param((("x-api-key", "Bearer sk-1"),), "Bearer sk-1", id="raw_keeps_scheme"),
        pytest.param(
            (("authorization", "Bearer sk-2"), ("x-litellm-api-key", "sk-1")), "sk-1", id="litellm_header_wins"
        ),
        pytest.param((("x-api-key", "sk-2"), ("authorization", "Bearer sk-1")), "sk-1", id="authorization_before_raw"),
        pytest.param((("x-api-key", "sk-2"), ("api-key", "sk-1")), "sk-1", id="azure_before_anthropic"),
        pytest.param((("authorization", ""), ("x-api-key", "sk-1")), "sk-1", id="empty_header_is_absent"),
        pytest.param(
            (("authorization", "Bearer sk-1"), ("authorization", "Bearer sk-2")), "sk-1", id="first_of_duplicates"
        ),
        pytest.param((("content-type", "application/json"),), None, id="missing"),
    ],
)
async def test_presented_key_matches_the_gateway_api_key_contract(
    pairs: tuple[tuple[str, str], ...], expected: str | None
) -> None:
    """The same cases as `reads_the_key_python_reads` in litellm-rust/crates/gateway-auth/src/api_key.rs, where
    `None` is `ApiKey::Missing`."""
    assert await _presented_key(pairs) == expected


@pytest.mark.asyncio
async def test_a_request_without_a_key_is_told_no_key_was_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    server: Final = litellm.proxy.proxy_server
    monkeypatch.setattr(server, "master_key", MASTER_KEY)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "prisma_client", None)
    monkeypatch.setattr(server, "user_custom_auth", None)
    request: Final = StarletteRequest(
        {"type": "http", "method": "POST", "path": "/chat/completions", "headers": []},
        receive=AsyncMock(return_value={"type": "http.request", "body": b"{}", "more_body": False}),
    )
    with pytest.raises(ProxyException) as denied:
        await user_api_key_auth(request=request, api_key=None)
    assert denied.value.code == "401"
    assert "No api key passed in" in denied.value.message


@pytest.mark.asyncio
async def test_customer_hierarchy_survives_virtual_key_auth_without_legacy_end_user(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    from litellm.proxy.auth import customer_hierarchy_auth as hierarchy_module
    from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth, CustomerScopeAuth

    server: Final = litellm.proxy.proxy_server
    key: Final = "sk-hierarchy-member"
    rust_auth_stores.key.rows[server.hash_token(key)] = {"token": server.hash_token(key)}
    hierarchy: Final = CustomerHierarchyAuth(
        customer_member_id="m1",
        customer_team_id="t1",
        customer_org_id="o1",
        scopes=(CustomerScopeAuth(key="customer_member", entity_id="m1", rpm_limit=1),),
    )
    loader: Final = AsyncMock(return_value=hierarchy)
    database: Final = MagicMock()
    database.db.litellm_config.find_unique = AsyncMock(return_value=None)
    monkeypatch.setattr(hierarchy_module, "get_customer_hierarchy", loader)
    monkeypatch.setattr(server, "master_key", MASTER_KEY)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(server, "prisma_client", database)
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "user_custom_auth", None)
    request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/chat/completions",
            "headers": [(b"x-litellm-customer-member-id", b"m1")],
        },
        receive=AsyncMock(
            return_value={
                "type": "http.request",
                "body": json.dumps({"model": "gpt-4o-mini", "messages": []}).encode(),
                "more_body": False,
            }
        ),
    )
    identity: Final = await user_api_key_auth(request=request, api_key=f"Bearer {key}")
    assert identity.customer_hierarchy == hierarchy
    assert identity.end_user_id is None
    assert loader.await_args is not None and loader.await_args.args[0] == "m1"


@pytest.mark.asyncio
@pytest.mark.parametrize("key_org,allowed", (("o1", True), ("o2", False), (None, True)))
async def test_a_key_pinned_to_a_customer_org_only_serves_that_orgs_members(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores, key_org: str | None, allowed: bool
) -> None:
    from litellm.proxy.auth import customer_hierarchy_auth as hierarchy_module
    from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth, CustomerScopeAuth

    server: Final = litellm.proxy.proxy_server
    key: Final = "sk-hierarchy-scoped"
    metadata: Final = {"customer_org_id": key_org} if key_org is not None else {}
    rust_auth_stores.key.rows[server.hash_token(key)] = {"token": server.hash_token(key), "metadata": metadata}
    hierarchy: Final = CustomerHierarchyAuth(
        customer_member_id="m1",
        customer_team_id="t1",
        customer_org_id="o1",
        scopes=(CustomerScopeAuth(key="customer_member", entity_id="m1"),),
    )
    database: Final = MagicMock()
    database.db.litellm_config.find_unique = AsyncMock(return_value=None)
    monkeypatch.setattr(hierarchy_module, "get_customer_hierarchy", AsyncMock(return_value=hierarchy))
    monkeypatch.setattr(server, "master_key", MASTER_KEY)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(server, "prisma_client", database)
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "user_custom_auth", None)
    request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/chat/completions",
            "headers": [(b"x-litellm-customer-member-id", b"m1")],
        },
        receive=AsyncMock(
            return_value={
                "type": "http.request",
                "body": json.dumps({"model": "gpt-4o-mini", "messages": []}).encode(),
                "more_body": False,
            }
        ),
    )
    if allowed:
        identity: Final = await user_api_key_auth(request=request, api_key=f"Bearer {key}")
        assert identity.customer_hierarchy == hierarchy
    else:
        with pytest.raises(ProxyException) as denied:
            await user_api_key_auth(request=request, api_key=f"Bearer {key}")
        assert denied.value.code == "403"


@pytest.mark.asyncio
async def test_customer_model_access_is_checked_against_the_model_the_route_serves(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    from litellm.proxy.auth import customer_hierarchy_auth as hierarchy_module
    from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth, CustomerScopeAuth

    server: Final = litellm.proxy.proxy_server
    key: Final = "sk-hierarchy-route-model"
    rust_auth_stores.key.rows[server.hash_token(key)] = {"token": server.hash_token(key)}
    hierarchy: Final = CustomerHierarchyAuth(
        customer_member_id="m1",
        customer_team_id="t1",
        customer_org_id="o1",
        scopes=(CustomerScopeAuth(key="customer_member", entity_id="m1", allowed_models=("allowed",)),),
    )
    monkeypatch.setattr(hierarchy_module, "get_customer_hierarchy", AsyncMock(return_value=hierarchy))
    monkeypatch.setattr(server, "master_key", MASTER_KEY)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "user_custom_auth", None)
    request: Final = StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai/deployments/blocked/chat/completions",
            "headers": [(b"x-litellm-customer-member-id", b"m1")],
        },
        receive=AsyncMock(
            return_value={
                "type": "http.request",
                "body": json.dumps({"messages": []}).encode(),
                "more_body": False,
            }
        ),
    )
    with pytest.raises(ProxyException) as denied:
        await user_api_key_auth(request=request, api_key=f"Bearer {key}")
    assert denied.value.code == "403"
    assert "blocked" in denied.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("cached_team", [False, True])
@pytest.mark.parametrize("last_refreshed_at", [None, 1])
async def test_cached_admin_service_key_applies_impersonation_header(
    monkeypatch: pytest.MonkeyPatch, blocked: bool, cached_team: bool, last_refreshed_at: float | None
) -> None:
    from litellm.proxy.middleware.access_log_middleware import stored_key_hash
    from litellm.proxy.request_auth_context import RequestAuthSlot, capture_request_auth

    key: Final = "sk-cached-service-impersonation"
    subject_id: Final = "cached-impersonated-user"
    token: Final = hash_token(key)
    actor: Final = UserAPIKeyAuth(
        token=token,
        user_id="service-key-owner",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        key_alias="cached-service",
        permissions={"impersonate": True},
        team_id=f"impersonation-admin-team-{blocked}-{cached_team}-{last_refreshed_at}",
        team_blocked=not blocked,
        last_refreshed_at=last_refreshed_at,
    )
    subject: Final = LiteLLM_UserTable(
        user_id=subject_id,
        user_email="subject@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
    )
    cache: Final = UserApiKeyCache()
    team: Final = LiteLLM_TeamTableCachedObj(team_id=actor.team_id, blocked=blocked, last_refreshed_at=2)
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(team=FakeTeamStore(rows={team.team_id: {"team_id": team.team_id, "blocked": blocked}})),
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", "sk-cached-service-master")
    await cache.async_set_cache(key=AuthObject.virtual_key(token), value=actor, model_type=UserAPIKeyAuth)
    await cache.async_set_cache(key=AuthObject.user(subject_id), value=subject, model_type=LiteLLM_UserTable)
    if cached_team:
        await cache.async_set_cache(
            key=AuthObject.team(team.team_id), value=team, model_type=LiteLLM_TeamTableCachedObj
        )

    request: Final = FastAPIRequest(
        scope={
            "type": "http",
            "method": "GET",
            "path": "/user/info",
            "headers": [(IMPERSONATE_USER_HEADER.lower().encode(), subject_id.encode())],
        }
    )
    request._url = URL(url="/user/info")

    async def authenticate() -> UserAPIKeyAuth:
        return await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={},
        )

    if blocked:
        slot: Final = RequestAuthSlot()
        with capture_request_auth(slot), pytest.raises(ProxyException) as denied:
            await authenticate()
        assert denied.value.code == "403"
        assert slot.auth is not None
        assert (slot.auth.key_alias, slot.auth.user_id, slot.auth.team_id, stored_key_hash(slot.auth)) == (
            "cached-service",
            "service-key-owner",
            actor.team_id,
            token,
        )
    else:
        result: Final = await authenticate()
        assert (result.user_id, result.impersonated_by) == (subject_id, "cached-service")


@pytest.mark.asyncio
async def test_master_key_impersonates_on_uncached_and_cached_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    key: Final = MASTER_KEY
    subject_id: Final = "master-key-impersonated-user"
    token: Final = hash_token(key)
    subject: Final = LiteLLM_UserTable(
        user_id=subject_id,
        user_email="subject@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
    )
    cache: Final = litellm.proxy.proxy_server.user_api_key_cache
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", key)
    await cache.async_delete_cache(key=token)
    await cache.async_set_cache(key=AuthObject.user(subject_id), value=subject, model_type=LiteLLM_UserTable)

    async def authenticate() -> UserAPIKeyAuth:
        request: Final = FastAPIRequest(
            scope={
                "type": "http",
                "method": "GET",
                "path": "/user/info",
                "headers": [(IMPERSONATE_USER_HEADER.lower().encode(), subject_id.encode())],
            }
        )
        request._url = URL(url="/user/info")
        return await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={},
        )

    first: Final = await authenticate()
    second: Final = await authenticate()
    assert (first.user_id, first.impersonated_by) == (subject_id, "litellm_proxy_master_key")
    assert (second.user_id, second.impersonated_by) == (subject_id, "litellm_proxy_master_key")


def _request_matched_to(template: str, path: str) -> StarletteRequest:
    from starlette.routing import Route

    return StarletteRequest(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": (),
            "route": Route(template, endpoint=lambda request: None),
        }
    )


_ROUTES_A_TEAMLESS_GROUP_GRANT_IS_CHECKED_ON: Final = [
    ("/openai/{endpoint:path}", "/openai/v1/chat/completions", True),
    ("/openai_passthrough/{endpoint:path}", "/openai_passthrough/v1/responses", True),
    ("/anthropic/{endpoint:path}", "/anthropic/v1/messages", True),
    ("/v1/containers", "/v1/containers", True),
    ("/openai/v1/responses", "/openai/v1/responses", False),
    ("/openai/deployments/{model:path}/chat/completions", "/openai/deployments/x/chat/completions", False),
    ("/v1/chat/completions", "/v1/chat/completions", False),
    ("/v1/messages", "/v1/messages", False),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("template", "path", "allowed"), _ROUTES_A_TEAMLESS_GROUP_GRANT_IS_CHECKED_ON)
async def test_a_teamless_group_key_keeps_routes_that_select_no_deployment(
    template: str, path: str, allowed: bool
) -> None:
    from litellm.proxy.auth.user_api_key_auth import enforce_key_and_fallback_model_access

    async def run_key_check() -> None:
        await enforce_key_and_fallback_model_access(
            valid_token=UserAPIKeyAuth(api_key="hashed-key", models=["nova-group"]),
            request_data={"model": _TEAM_B_INTERNAL_NAME},
            route=path,
            request=_request_matched_to(template, path),
            llm_model_list=None,
            llm_router=_router_where_team_b_shares_access_groups(),
        )

    if allowed:
        await run_key_check()
        return
    with pytest.raises(ProxyException) as refused:
        await run_key_check()
    assert refused.value.code == "403"


@pytest.mark.parametrize(("template", "path", "allowed"), _ROUTES_A_TEAMLESS_GROUP_GRANT_IS_CHECKED_ON)
def test_a_teamless_keys_end_user_group_keeps_routes_that_select_no_deployment(
    template: str, path: str, allowed: bool
) -> None:
    from litellm.proxy._types import LiteLLM_EndUserTable
    from litellm.proxy.auth.auth_checks import can_customer_access_model

    def run_end_user_check() -> bool:
        return can_customer_access_model(
            model=_TEAM_B_INTERNAL_NAME,
            end_user_object=LiteLLM_EndUserTable(user_id="end-user", blocked=False, models=["nova-group"]),
            llm_router=_router_where_team_b_shares_access_groups(),
            valid_token=UserAPIKeyAuth(api_key="hashed-key"),
            request=_request_matched_to(template, path),
        )

    if allowed:
        assert run_end_user_check() is True
        return
    with pytest.raises(ProxyException) as refused:
        run_end_user_check()
    assert refused.value.code == "403"
