# What is this?
## Tests if 'get_end_user_object' works as expected

import asyncio
import hashlib
import uuid

from dotenv import load_dotenv

load_dotenv()

from collections import UserDict
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import reduce
from types import SimpleNamespace
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Request, status

import litellm
from litellm._service_logger import ServiceTypes
from litellm.caching.caching import DualCache
from litellm.proxy._types import (
    LiteLLM_BudgetTable,
    LiteLLM_EndUserTable,
    Litellm_EntityType,
    LiteLLM_OrganizationTable,
    LiteLLM_ProjectTableCachedObj,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import (
    _team_soft_budget_check,
    can_agent_call_model,
    can_customer_access_model,
    can_key_call_model,
    can_team_access_model,
    check_opaque_inference_controls,
    common_checks,
    delete_cache_key_objects,
    get_end_user_object,
    get_org_object,
    get_user_object,
    is_model_cost_zero,
    virtual_key_soft_budget_check,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.utils import CallInfo, InternalUsageCache, PrismaClient, ProxyLogging
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.cache_invalidation import CacheInvalidation
from litellm.router_api import RouterRegistry
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_ENDPOINT_MARKER
from tests.unit.proxy.rust_auth_stores import RustAuthStores
from tests.unit.redis.stores.auth_cache_double import FakeAuthCache, shared_cache
from tests.unit.redis.stores.cache_invalidation_double import FakeChannel


@pytest.mark.parametrize("container", ["mapping", "list"])
@pytest.mark.parametrize("at_limit", [False, True])
def test_opaque_controls_reject_unchecked_nesting(container: str, at_limit: bool) -> None:
    from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH

    def wrap(value: object, _: int) -> object:
        return {"metadata": value} if container == "mapping" else [value]

    depth: Final = DEFAULT_MAX_RECURSE_DEPTH if at_limit else DEFAULT_MAX_RECURSE_DEPTH - 1
    controls: Final = reduce(wrap, range(depth), "unrestricted")
    if not at_limit:
        assert check_opaque_inference_controls(controls) is None
        return
    with pytest.raises(HTTPException) as denied:
        check_opaque_inference_controls(controls)
    assert denied.value.status_code == 403
    assert "nesting" in denied.value.detail


@pytest.mark.parametrize(
    "control", [{"models": ["restricted-model"]}, {"guardrails": ["required-guardrail"]}, {"max_budget": 0}]
)
def test_opaque_controls_reject_restrictions_nested_in_lists_and_mappings(control: dict[str, object]) -> None:
    with pytest.raises(HTTPException) as denied:
        check_opaque_inference_controls({"metadata": [{"budget": control}]})
    assert denied.value.status_code == 403
    assert "cannot enforce" in denied.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope,expected",
    [("project", "model restrictions"), ("user", "model restrictions"), ("member", "model restrictions"),
     ("missing-user", "owner"), ("missing-project", "inherited policies"), ("personal-key", "personal-key"),
     ("member-model-budget", "model_max_budget")],
)
async def test_cursor_opaque_admission_rejects_inherited_model_scopes(
    monkeypatch: pytest.MonkeyPatch, scope: str, expected: str
) -> None:
    from litellm.proxy import proxy_server

    cache: Final = UserApiKeyCache()
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", scope == "personal-key")
    membership: Final = LiteLLM_TeamMembership(
        user_id="opaque-user",
        team_id="opaque-team",
        litellm_budget_table=LiteLLM_BudgetTable(budget_id="opaque-budget", allowed_models=["scoped-model"]),
    )
    await cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="opaque-user", team_id="opaque-team"),
        value=membership,
        model_type=LiteLLM_TeamMembership,
    )
    route: Final = "/cursor-cli/agent.v1.AgentService/RunSSE"
    request: Final = Request({"type": "http", "method": "POST", "path": route, "headers": [], "query_string": b""})
    project: Final = (
        LiteLLM_ProjectTableCachedObj(project_id="opaque-project", models=["scoped-model"])
        if scope == "project"
        else None
    )
    user: Final = LiteLLM_UserTable(
        user_id="opaque-user", models=["scoped-model"] if scope == "user" else [],
        teams=["restricted-owner-team"] if scope == "personal-key" else [], user_role=LitellmUserRoles.PROXY_ADMIN
    )
    identity: Final = UserAPIKeyAuth(
        user_id="opaque-user" if scope in {"member", "missing-user", "personal-key"} else None,
        project_id="missing-project" if scope == "missing-project" else None,
        team_member_model_max_budget={"restricted-model": {"max_budget": 10}}
        if scope == "member-model-budget"
        else None,
    )
    with pytest.raises(HTTPException) as denied:
        await common_checks(
            request_body={},
            team_object=LiteLLM_TeamTable(team_id="opaque-team") if scope == "member" else None,
            user_object=None if scope == "missing-user" else user,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=route,
            llm_router=None,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=cache),
            valid_token=identity,
            request=request,
            skip_budget_checks=True,
            project_object=project,
        )
    assert denied.value.status_code == 403
    assert expected in denied.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [
    "owner-budget", "customer-model", "customer-tokens", "customer-budget",
    "customer_org_id", "customer_team_id", "customer_member_id", "resolved-customer-model",
])
async def test_opaque_admission_checks_tuple_backed_inherited_controls(scope: str) -> None:
    from litellm.models.budget import BudgetLimit
    from litellm.models.team import BudgetLimitEntry
    from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth, CustomerScopeAuth

    customer_scope: Final = CustomerScopeAuth(
        key="customer_org", entity_id="restricted-customer",
        allowed_models=("restricted-model",) if scope == "customer-model" else None,
        tpm_limit=1000 if scope == "customer-tokens" else None,
        budget_limits=(BudgetLimit(budget_duration="1mo", max_budget=10),) if scope == "customer-budget" else (),
    )
    identity: Final = UserAPIKeyAuth(
        customer_hierarchy=CustomerHierarchyAuth(customer_org_id="restricted-customer", scopes=(customer_scope,)),
        metadata={scope: "bound-customer"} if scope.endswith("_id") else {},
    ).with_customer_model_scopes((("restricted-model",),) if scope == "resolved-customer-model" else ())
    user: Final = LiteLLM_UserTable(
        user_id="restricted-owner", user_role=LitellmUserRoles.PROXY_ADMIN,
        budget_limits=(BudgetLimitEntry(budget_duration="1d", max_budget=10),) if scope == "owner-budget" else None,
    )
    route: Final = "/cursor-cli/agent.v1.AgentService/RunSSE"
    with pytest.raises(HTTPException) as denied:
        await common_checks(
            request_body={}, team_object=None, user_object=user, end_user_object=None,
            global_proxy_spend=None, general_settings={}, route=route, llm_router=None,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()), valid_token=identity,
            request=Request({"type": "http", "method": "POST", "path": route, "headers": [], "query_string": b""}),
            skip_budget_checks=True,
        )
    assert denied.value.status_code == 403
    assert "cannot enforce" in denied.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("lookup_error", [False, True])
async def test_opaque_member_budget_lookup_fails_closed_when_budget_checks_are_skipped(
    monkeypatch: pytest.MonkeyPatch, lookup_error: bool
) -> None:
    from litellm.proxy import proxy_server

    database: Final = MagicMock()
    database.db.litellm_budgettable.find_unique = AsyncMock(
        return_value=None, side_effect=ConnectionError("budget unavailable") if lookup_error else None
    )
    cache: Final = UserApiKeyCache()
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    await cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="member", team_id="team"),
        value=LiteLLM_TeamMembership(user_id="member", team_id="team"),
        model_type=LiteLLM_TeamMembership,
    )
    route: Final = "/cursor-cli/agent.v1.AgentService/RunSSE"
    with pytest.raises(HTTPException) as denied:
        await common_checks(
            request_body={},
            team_object=LiteLLM_TeamTable(team_id="team", metadata={"team_member_budget_id": "member-budget"}),
            user_object=LiteLLM_UserTable(user_id="member", user_role=LitellmUserRoles.PROXY_ADMIN),
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=route,
            llm_router=None,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=cache),
            valid_token=UserAPIKeyAuth(user_id="member", team_id="team"),
            request=Request({"type": "http", "method": "POST", "path": route, "headers": [], "query_string": b""}),
            skip_budget_checks=True,
        )
    assert denied.value.status_code == 403
    assert "member" in denied.value.detail


async def _run_team_trace_id_check(
    *,
    route: str,
    method: str = "POST",
    request_body: dict[str, object] | None = None,
    headers: Mapping[str, str] | None = None,
    team_metadata: Mapping[str, object] | None = None,
    team_object: LiteLLM_TeamTable | None = None,
    registered_pass_through_endpoint: bool = False,
) -> bool:
    request_payload: Final[dict[str, object]] = {} if request_body is None else request_body
    raw_headers: Final = tuple(
        (name.lower().encode("latin-1"), value.encode("latin-1"))
        for name, value in (() if headers is None else headers.items())
    )
    request: Final = Request(
        {
            "type": "http",
            "method": method,
            "path": route,
            "headers": raw_headers,
            "query_string": b"",
        }
    )
    if registered_pass_through_endpoint:
        endpoint: Final = SimpleNamespace()
        setattr(endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)
        request.scope["endpoint"] = endpoint
    team: Final = (
        team_object
        if team_object is not None
        else LiteLLM_TeamTable(
            team_id="trace-id-team",
            metadata=None if team_metadata is None else dict(team_metadata),
        )
    )
    valid_token: Final = UserAPIKeyAuth(token="test-token", team_id=team.team_id)
    user: Final = LiteLLM_UserTable(user_id="trace-id-admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    return await common_checks(
        request_body=request_payload,
        team_object=team,
        user_object=user,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings={},
        route=route,
        llm_router=None,
        proxy_logging_obj=MagicMock(spec=ProxyLogging),
        valid_token=valid_token,
        request=request,
        skip_budget_checks=True,
    )


@pytest.mark.parametrize(
    "route",
    ["/chat/completions", "/queue/chat/completions", "/v1/messages", "/mcp/", "/a2a/my-agent"],
)
@pytest.mark.asyncio
async def test_team_require_trace_id_rejects_llm_mcp_and_agent_requests(route: str) -> None:
    request_body: Final[dict[str, object]] = {"metadata": {"source": "unit-test"}}
    original_body: Final = deepcopy(request_body)
    exc_info: Final[pytest.ExceptionInfo[ProxyException]]
    with pytest.raises(ProxyException) as exc_info:
        await _run_team_trace_id_check(
            route=route,
            request_body=request_body,
            team_metadata={"require_trace_id": True},
        )
    assert exc_info.value.code == str(status.HTTP_400_BAD_REQUEST)
    assert exc_info.value.param == "trace_id"
    assert exc_info.value.message == (
        "Team 'trace-id-team' requires a trace ID on every LLM, MCP and agent request. "
        "Send an x-litellm-trace-id header. "
        "LLM requests can also send a W3C traceparent header or set metadata.trace_id in the body."
    )
    assert request_body == original_body


@pytest.mark.parametrize(
    ("headers", "request_body"),
    [
        ({"x-litellm-trace-id": "trace-123"}, {}),
        ({"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}, {}),
        ({}, {"metadata": {"trace_id": "trace-123"}}),
        ({}, {"litellm_metadata": {"trace_id": "trace-123"}}),
        ({}, {"litellm_trace_id": "trace-123"}),
        ({}, {"litellm_trace_id": "", "metadata": {"trace_id": "trace-123"}}),
        ({}, {"litellm_trace_id": None, "metadata": {"trace_id": "trace-123"}}),
    ],
)
@pytest.mark.asyncio
async def test_team_require_trace_id_accepts_supported_trace_carriers(
    headers: Mapping[str, str],
    request_body: dict[str, object],
) -> None:
    original_body: Final = deepcopy(request_body)
    await _run_team_trace_id_check(
        route="/chat/completions",
        headers=headers,
        request_body=request_body,
        team_metadata={"require_trace_id": True},
    )
    assert request_body == original_body


@pytest.mark.parametrize("route", ["/v1/traces", "/v1/logs", "/v1/traces/query"])
@pytest.mark.asyncio
async def test_team_require_trace_id_accepts_trace_telemetry_routes(route: str) -> None:
    assert (
        await _run_team_trace_id_check(
            route=route,
            method="POST",
            request_body={},
            team_metadata={"require_trace_id": True},
        )
        is True
    )


@pytest.mark.asyncio
async def test_team_require_trace_id_rejects_overridden_body_metadata_on_chat() -> None:
    request_body: Final[dict[str, object]] = {
        "metadata": {"trace_id": ""},
        "litellm_metadata": {"trace_id": "trace-123"},
    }
    exc_info: Final[pytest.ExceptionInfo[ProxyException]]
    with pytest.raises(ProxyException) as exc_info:
        await _run_team_trace_id_check(
            route="/chat/completions",
            request_body=request_body,
            team_metadata={"require_trace_id": True},
        )
    assert exc_info.value.code == str(status.HTTP_400_BAD_REQUEST)
    assert exc_info.value.param == "trace_id"


@pytest.mark.parametrize(
    "request_body",
    [
        {"litellm_metadata": {"trace_id": "trace-123"}},
        {"metadata": {"trace_id": "trace-123"}},
    ],
    ids=["selected-litellm-metadata", "promoted-requester-metadata"],
)
@pytest.mark.asyncio
async def test_team_require_trace_id_accepts_effective_metadata_on_responses_route(
    request_body: dict[str, object],
) -> None:
    assert (
        await _run_team_trace_id_check(
            route="/v1/responses",
            request_body=request_body,
            team_metadata={"require_trace_id": True},
        )
        is True
    )


@pytest.mark.parametrize(
    ("headers", "request_body"),
    [
        (
            {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
            {"litellm_trace_id": ""},
        ),
        (
            {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
            {"litellm_trace_id": None},
        ),
    ],
    ids=[
        "traceparent-with-empty-top-level",
        "traceparent-with-null-top-level",
    ],
)
@pytest.mark.asyncio
async def test_team_require_trace_id_rejects_fallback_carriers_when_litellm_trace_id_is_explicit(
    headers: Mapping[str, str],
    request_body: dict[str, object],
) -> None:
    exc_info: Final[pytest.ExceptionInfo[ProxyException]]
    with pytest.raises(ProxyException) as exc_info:
        await _run_team_trace_id_check(
            route="/chat/completions",
            headers=headers,
            request_body=request_body,
            team_metadata={"require_trace_id": True},
        )
    assert exc_info.value.code == str(status.HTTP_400_BAD_REQUEST)
    assert exc_info.value.param == "trace_id"


@pytest.mark.asyncio
async def test_team_require_trace_id_accepts_header_on_mcp_with_empty_body() -> None:
    assert (
        await _run_team_trace_id_check(
            route="/mcp/",
            request_body={},
            headers={"x-litellm-trace-id": "trace-mcp-123"},
            team_metadata={"require_trace_id": True},
        )
        is True
    )


@pytest.mark.parametrize(
    ("headers", "request_body"),
    [
        (
            {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
            {},
        ),
        ({}, {"metadata": {"trace_id": "trace-body-123"}}),
    ],
    ids=["traceparent", "body-metadata"],
)
@pytest.mark.asyncio
async def test_team_require_trace_id_rejects_nonheader_carriers_on_pass_through_routes(
    headers: Mapping[str, str],
    request_body: dict[str, object],
) -> None:
    exc_info: Final[pytest.ExceptionInfo[ProxyException]]
    with pytest.raises(ProxyException) as exc_info:
        await _run_team_trace_id_check(
            route="/anthropic/v1/messages",
            headers=headers,
            request_body=request_body,
            team_metadata={"require_trace_id": True},
        )
    assert exc_info.value.code == str(status.HTTP_400_BAD_REQUEST)
    assert exc_info.value.param == "trace_id"


@pytest.mark.asyncio
async def test_team_require_trace_id_accepts_header_on_pass_through_route() -> None:
    assert (
        await _run_team_trace_id_check(
            route="/anthropic/v1/messages",
            request_body={},
            headers={"x-litellm-trace-id": "trace-provider-123"},
            team_metadata={"require_trace_id": True},
        )
        is True
    )


@pytest.mark.parametrize(
    ("headers", "request_body"),
    [
        (
            {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
            {},
        ),
        ({}, {"metadata": {"trace_id": "trace-body-123"}}),
    ],
    ids=["traceparent", "body-metadata"],
)
@pytest.mark.asyncio
async def test_team_require_trace_id_rejects_nonheader_carriers_on_registered_pass_through_routes(
    headers: Mapping[str, str],
    request_body: dict[str, object],
) -> None:
    exc_info: Final[pytest.ExceptionInfo[ProxyException]]
    with pytest.raises(ProxyException) as exc_info:
        await _run_team_trace_id_check(
            route="/configured-passthrough/infer",
            headers=headers,
            request_body=request_body,
            team_metadata={"require_trace_id": True},
            registered_pass_through_endpoint=True,
        )
    assert exc_info.value.code == str(status.HTTP_400_BAD_REQUEST)
    assert exc_info.value.param == "trace_id"


@pytest.mark.parametrize(
    ("route", "request_body"),
    [
        ("/mcp/", {}),
        (
            "/mcp-rest/tools/call",
            {"server_id": "math", "name": "add", "arguments": {"left": 2, "right": 3}},
        ),
        (
            "/a2a/my-agent",
            {
                "jsonrpc": "2.0",
                "id": "1",
                "method": "message/send",
                "params": {
                    "message": {"messageId": "msg-1", "role": "user", "parts": [{"type": "text", "text": "hi"}]}
                },
            },
        ),
    ],
    ids=["streamable-mcp", "mcp-rest", "a2a"],
)
@pytest.mark.asyncio
async def test_team_require_trace_id_rejects_traceparent_on_mcp_and_agent_routes(
    route: str,
    request_body: dict[str, object],
) -> None:
    exc_info: Final[pytest.ExceptionInfo[ProxyException]]
    with pytest.raises(ProxyException) as exc_info:
        await _run_team_trace_id_check(
            route=route,
            headers={"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
            request_body=request_body,
            team_metadata={"require_trace_id": True},
        )
    assert exc_info.value.code == str(status.HTTP_400_BAD_REQUEST)
    assert exc_info.value.param == "trace_id"


@pytest.mark.parametrize(
    ("route", "request_body"),
    [
        (
            "/mcp-rest/tools/call",
            {
                "server_id": "math",
                "name": "add",
                "arguments": {"left": 2, "right": 3},
                "metadata": {"trace_id": "trace-body-123"},
            },
        ),
        (
            "/a2a/my-agent",
            {
                "jsonrpc": "2.0",
                "id": "1",
                "method": "message/send",
                "params": {
                    "message": {"messageId": "msg-1", "role": "user", "parts": [{"type": "text", "text": "hi"}]}
                },
                "metadata": {"trace_id": "trace-body-123"},
            },
        ),
    ],
    ids=["mcp-rest", "a2a"],
)
@pytest.mark.asyncio
async def test_team_require_trace_id_rejects_body_metadata_on_mcp_and_agent_routes(
    route: str,
    request_body: dict[str, object],
) -> None:
    exc_info: Final[pytest.ExceptionInfo[ProxyException]]
    with pytest.raises(ProxyException) as exc_info:
        await _run_team_trace_id_check(
            route=route,
            request_body=request_body,
            team_metadata={"require_trace_id": True},
        )
    assert exc_info.value.code == str(status.HTTP_400_BAD_REQUEST)
    assert exc_info.value.param == "trace_id"


@pytest.mark.parametrize(
    ("headers", "request_body"),
    [
        ({"traceparent": "invalid"}, {}),
        ({}, {"metadata": {"trace_id": ""}}),
    ],
)
@pytest.mark.asyncio
async def test_team_require_trace_id_rejects_invalid_trace_carriers(
    headers: Mapping[str, str],
    request_body: dict[str, object],
) -> None:
    original_body: Final = deepcopy(request_body)
    exc_info: Final[pytest.ExceptionInfo[ProxyException]]
    with pytest.raises(ProxyException) as exc_info:
        await _run_team_trace_id_check(
            route="/chat/completions",
            headers=headers,
            request_body=request_body,
            team_metadata={"require_trace_id": True},
        )
    assert exc_info.value.code == str(status.HTTP_400_BAD_REQUEST)
    assert exc_info.value.param == "trace_id"
    assert request_body == original_body


@pytest.mark.parametrize(
    ("route", "method", "team_metadata"),
    [
        ("/v1/models", "GET", {"require_trace_id": True}),
        ("/chat/completions", "POST", None),
        ("/chat/completions", "POST", {"require_trace_id": False}),
        ("/key/generate", "POST", {"require_trace_id": True}),
    ],
)
@pytest.mark.asyncio
async def test_team_require_trace_id_exempts_methods_routes_and_disabled_teams(
    route: str,
    method: str,
    team_metadata: Mapping[str, object] | None,
) -> None:
    assert await _run_team_trace_id_check(route=route, method=method, team_metadata=team_metadata) is True


@pytest.mark.asyncio
async def test_team_require_trace_id_skips_non_dict_team_metadata() -> None:
    team: Final[LiteLLM_TeamTable] = LiteLLM_TeamTable.model_construct(
        team_id="trace-id-team",
        metadata="not a mapping",
    )
    assert await _run_team_trace_id_check(route="/v1/chat/completions", team_object=team) is True


@pytest.mark.parametrize(
    ("route", "registered_pass_through_endpoint"),
    [("/anthropic/v1/messages", False), ("/configured-passthrough/infer", True)],
    ids=["provider-pass-through", "registered-pass-through"],
)
@pytest.mark.parametrize("with_header", [False, True])
@pytest.mark.asyncio
async def test_team_required_customer_headers_apply_to_pass_through_routes(
    route: str, registered_pass_through_endpoint: bool, with_header: bool
) -> None:
    run: Final = _run_team_trace_id_check(
        route=route,
        request_body={},
        headers={"X-Tenant-ID": "tenant"} if with_header else {},
        team_metadata={"required_customer_headers": ["X-Tenant-ID"]},
        registered_pass_through_endpoint=registered_pass_through_endpoint,
    )
    if with_header:
        assert await run is True
        return
    exc_info: Final[pytest.ExceptionInfo[ProxyException]]
    with pytest.raises(ProxyException) as exc_info:
        await run
    assert (exc_info.value.code, exc_info.value.param) == (str(status.HTTP_403_FORBIDDEN), "X-Tenant-ID")


class _ReadCountingHeaders(UserDict[str, str]):
    reads = 0

    def __getitem__(self, key: str) -> str:
        self.reads += 1
        return super().__getitem__(key)


def test_duplicate_required_customer_headers_do_not_multiply_header_reads_or_admit_a_blank_header() -> None:
    from litellm.proxy.auth.auth_checks import _missing_customer_header

    headers: Final = _ReadCountingHeaders(
        {**{f"x-extra-{index}": "value" for index in range(100)}, "hOsT": "gateway", "X-Tenant-ID": " \t "}
    )
    assert _missing_customer_header(headers, (*("Host" for _ in range(1000)), "X-Tenant-ID")) == "X-Tenant-ID"
    assert headers.reads <= len(headers)


@pytest.mark.parametrize("route", ("/lens/datasets", "/lens/tracing/keys"))
def test_lens_management_does_not_require_an_inference_user_parameter(route: str) -> None:
    from starlette.requests import Request

    from litellm.proxy.auth.auth_checks import _enforce_user_param_check

    request: Final = Request({"type": "http", "method": "POST", "path": route})
    _enforce_user_param_check({"enforce_user_param": True}, request, {}, route)
    with pytest.raises(Exception, match="'user' param not passed"):
        _enforce_user_param_check({"enforce_user_param": True}, request, {}, "/v1/chat/completions")


@pytest.mark.parametrize("customer_spend, customer_budget", [(0, 10), (10, 0)])
@pytest.mark.asyncio
async def test_get_end_user_object(customer_spend, customer_budget):
    """
    Scenario 1: normal - get_end_user_object returns the cached user
    Scenario 2: user over budget - NOTE: budget enforcement now happens in
                common_checks() via _check_end_user_budget(), not in get_end_user_object()

    This test verifies that get_end_user_object correctly retrieves the end user
    from cache. Budget enforcement is tested separately in test_check_end_user_budget().
    """
    end_user_id = "my-test-customer"
    _budget = LiteLLM_BudgetTable(max_budget=customer_budget)
    end_user_obj = LiteLLM_EndUserTable(
        user_id=end_user_id,
        spend=customer_spend,
        litellm_budget_table=_budget,
        blocked=False,
    )
    # UserApiKeyCache applies model_type on get/set; plain DualCache returns raw dicts
    # and breaks get_end_user_object's typed async_get_cache path.
    _cache = UserApiKeyCache()
    _key = f"end_user_id:{end_user_id}"
    await _cache.async_set_cache(
        key=AuthObject.end_user(end_user_id),
        value=end_user_obj,
        model_type=LiteLLM_EndUserTable,
    )
    # get_end_user_object only fetches data - it no longer enforces budget
    # Budget enforcement happens in common_checks() via _check_end_user_budget()
    result = await get_end_user_object(
        end_user_id=end_user_id,
        prisma_client="RANDOM VALUE",  # type: ignore
        user_api_key_cache=_cache,
        route="/v1/chat/completions",
    )
    assert result is not None
    assert result.user_id == end_user_id


@pytest.mark.parametrize("customer_spend, customer_budget", [(0, 10), (10, 0)])
@pytest.mark.asyncio
async def test_check_end_user_budget(customer_spend, customer_budget):
    """
    Test _check_end_user_budget enforcement:
    - Scenario 1: customer_spend=0, customer_budget=10 - should pass (under budget)
    - Scenario 2: customer_spend=10, customer_budget=0 - should fail (over budget)

    Note: Budget enforcement for end users happens in common_checks() via
    _check_end_user_budget(), not in get_end_user_object().
    """
    from litellm.proxy.auth.auth_checks import check_end_user_budget

    _budget = LiteLLM_BudgetTable(max_budget=customer_budget)
    end_user_obj = LiteLLM_EndUserTable(
        user_id="my-test-customer",
        spend=customer_spend,
        litellm_budget_table=_budget,
        blocked=False,
    )

    should_exceed = customer_spend > customer_budget

    if not should_exceed:
        await check_end_user_budget(
            end_user_obj=end_user_obj,
            route="/v1/chat/completions",
        )
        return

    with pytest.raises(litellm.BudgetExceededError) as exc_info:
        await check_end_user_budget(
            end_user_obj=end_user_obj,
            route="/v1/chat/completions",
        )
    # Verify the error has correct info
    assert exc_info.value.current_cost == customer_spend
    assert exc_info.value.max_budget == customer_budget


@pytest.mark.parametrize(
    "model, expect_to_work",
    [
        ("openai/gpt-4o-mini", True),
        ("openai/gpt-4o", False),
    ],
)
@pytest.mark.asyncio
async def test_can_key_call_model(model, expect_to_work):
    """
    If wildcard model + specific model is used, choose the specific model settings
    """

    from litellm.proxy.auth.auth_checks import can_key_call_model

    llm_model_list = [
        {
            "model_name": "openai/*",
            "litellm_params": {
                "model": "openai/*",
                "api_key": "test-api-key",
            },
            "model_info": {
                "id": "e6e7006f83029df40ebc02ddd068890253f4cd3092bcb203d3d8e6f6f606f30f",
                "db_model": False,
                "access_groups": ["public-openai-models"],
            },
        },
        {
            "model_name": "openai/gpt-4o",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_key": "test-api-key",
            },
            "model_info": {
                "id": "0cfcd87f2cb12a783a466888d05c6c89df66db23e01cecd75ec0b83aed73c9ad",
                "db_model": False,
                "access_groups": ["private-openai-models"],
            },
        },
    ]
    router = litellm.Router(model_list=llm_model_list)
    args = {
        "model": model,
        "llm_model_list": llm_model_list,
        "valid_token": UserAPIKeyAuth(
            models=["public-openai-models"],
        ),
        "llm_router": router,
    }
    if expect_to_work:
        await can_key_call_model(**args)
    else:
        with pytest.raises(Exception, match="is not available for this API key") as e:
            await can_key_call_model(**args)

        print(e)




@pytest.mark.parametrize(
    "key_models, model, expect_to_work",
    [
        (["openai/*"], "openai/gpt-4o", True),
        (["openai/*"], "openai/gpt-4o-mini", True),
        (["openai/*"], "openaiz/gpt-4o-mini", False),
        (["bedrock/*"], "bedrock/anthropic.claude-3-5-sonnet-20240620", True),
        (["bedrock/*"], "bedrockz/anthropic.claude-3-5-sonnet-20240620", False),
        (["bedrock/us.*"], "bedrock/us.amazon.nova-micro-v1:0", True),
        (["openai/*"], "ft:gpt-4-0613", True),
        (["openai/*"], "bedrockz/ft:gpt-4-0613", False),
    ],
)
@pytest.mark.asyncio
async def test_can_key_call_model_wildcard_access(key_models, model, expect_to_work):
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import can_key_call_model

    llm_model_list = [
        {
            "model_name": "openai/*",
            "litellm_params": {
                "model": "openai/*",
                "api_key": "test-api-key",
            },
            "model_info": {
                "id": "e6e7006f83029df40ebc02ddd068890253f4cd3092bcb203d3d8e6f6f606f30f",
                "db_model": False,
            },
        },
        {
            "model_name": "bedrock/*",
            "litellm_params": {
                "model": "bedrock/*",
                "api_key": "test-api-key",
            },
            "model_info": {
                "id": "e6e7006f83029df40ebc02ddd068890253f4cd3092bcb203d3d8e6f6f606f30f",
                "db_model": False,
            },
        },
        {
            "model_name": "openai/gpt-4o",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_key": "test-api-key",
            },
            "model_info": {
                "id": "0cfcd87f2cb12a783a466888d05c6c89df66db23e01cecd75ec0b83aed73c9ad",
                "db_model": False,
            },
        },
    ]
    router = litellm.Router(model_list=llm_model_list)

    user_api_key_object = UserAPIKeyAuth(
        models=key_models,
    )

    if expect_to_work:
        await can_key_call_model(
            model=model,
            llm_model_list=llm_model_list,
            valid_token=user_api_key_object,
            llm_router=router,
        )
    else:
        with pytest.raises(ProxyException):
            await can_key_call_model(
                model=model,
                llm_model_list=llm_model_list,
                valid_token=user_api_key_object,
                llm_router=router,
            )


@pytest.fixture
def shipped_routing_rules() -> Iterator[None]:
    from litellm.litellm_core_utils.fallback_generalizations import (
        get_fallback_generalization_rules,
        set_fallback_generalizations,
    )
    from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap

    previous_rules: Final = list(get_fallback_generalization_rules())
    set_fallback_generalizations(GetModelCostMap.load_local_model_cost_map()["fallback_generalizations"]["rules"])
    yield
    set_fallback_generalizations(previous_rules)


@pytest.mark.parametrize("object_type", ["team", "project"])
@pytest.mark.parametrize(
    "allowed_models, model, expect_to_work",
    [
        (["typesafe/*"], "jev-latest", True),
        (["typesafe/*"], "jev-1.14.0", True),
        (["typesafe/*"], "jev-1.16.0", True),
        (["jev-latest"], "jev-latest", True),
        (["openai/*"], "jev-latest", False),
        (["typesafe/*"], "foo/jev-latest", False),
        (["typesafe/*"], "jev-internal-router", False),
        (["typesafe/*"], "jev-2.0-internal", False),
        (["typesafe/*"], "jev-1.0", False),
    ],
)
def test_typesafe_provider_wildcard_covers_bare_jev_model(
    shipped_routing_rules: None,
    object_type: Literal["team", "project"],
    allowed_models: list[str],
    model: str,
    expect_to_work: bool,
) -> None:
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import can_object_call_model

    if expect_to_work:
        assert can_object_call_model(model=model, llm_router=None, models=allowed_models, object_type=object_type)
        return
    with pytest.raises(ProxyException):
        can_object_call_model(model=model, llm_router=None, models=allowed_models, object_type=object_type)


@pytest.mark.parametrize(
    "key_models, model, expect_to_work",
    [
        # After a cost-map reload, add_known_models() updates anthropic_models so
        # the anthropic/* wildcard can match a newly-added Anthropic model.
        (["anthropic/*"], "claude-brand-new-model-reload-test", True),
        # Wrong provider wildcard must still be denied even after reload.
        (["openai/*"], "claude-brand-new-model-reload-test", False),
    ],
)
@pytest.mark.asyncio
async def test_wildcard_access_after_cost_map_reload(key_models, model, expect_to_work):
    """
    Regression test: after a cost-map hot-reload, calling
    add_known_models(model_cost_map=new_map) must update litellm.anthropic_models
    so that the anthropic/* wildcard correctly grants (or denies) access to
    newly-added models.

    Root cause: both reload paths in proxy_server.py only updated
    litellm.model_cost but never re-ran add_known_models(), so the provider sets
    stayed stale and wildcard matching failed for new models.

    Fix: each reload now calls litellm.add_known_models(model_cost_map=new_map)
    with the fetched map passed explicitly to avoid any reference ambiguity.
    """
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import can_key_call_model

    # Build a new cost map that includes the brand-new model — exactly what
    # proxy_server.py receives from get_model_cost_map() during a reload.
    new_cost_map = dict(litellm.model_cost)
    new_cost_map[model] = {
        "litellm_provider": "anthropic",
        "max_tokens": 8192,
        "input_cost_per_token": 0.000003,
        "output_cost_per_token": 0.000015,
    }

    original_model_cost = litellm.model_cost
    litellm.model_cost = new_cost_map

    # Confirm the model is NOT yet in the provider set before reload propagation.
    assert model not in litellm.anthropic_models

    # Simulate what proxy_server.py now does after every reload.
    litellm.add_known_models(model_cost_map=new_cost_map)

    # After add_known_models(), the model must be in the set.
    assert model in litellm.anthropic_models

    llm_model_list = [
        {
            "model_name": "anthropic/*",
            "litellm_params": {"model": "anthropic/*", "api_key": "test-api-key"},
            "model_info": {"id": "test-id-anthropic-wildcard", "db_model": False},
        },
        {
            "model_name": "openai/*",
            "litellm_params": {"model": "openai/*", "api_key": "test-api-key"},
            "model_info": {"id": "test-id-openai-wildcard", "db_model": False},
        },
    ]
    router = litellm.Router(model_list=llm_model_list)
    user_api_key_object = UserAPIKeyAuth(models=key_models)

    try:
        if expect_to_work:
            await can_key_call_model(
                model=model,
                llm_model_list=llm_model_list,
                valid_token=user_api_key_object,
                llm_router=router,
            )
        else:
            with pytest.raises(ProxyException):
                await can_key_call_model(
                    model=model,
                    llm_model_list=llm_model_list,
                    valid_token=user_api_key_object,
                    llm_router=router,
                )
    finally:
        litellm.model_cost = original_model_cost
        litellm.anthropic_models.discard(model)


@pytest.mark.asyncio
async def test_add_known_models_explicit_map_updates_provider_sets():
    """
    Regression test: after a cost-map hot-reload, calling
    add_known_models(model_cost_map=new_map) with the new map passed explicitly
    must add any new provider models to the correct provider sets so that
    wildcard access checks (anthropic/*, openai/*, …) work immediately.

    This covers the proxy_server.py fix where both reload paths now call
    litellm.add_known_models(model_cost_map=new_model_cost_map) instead of
    relying on the module-level model_cost being up to date.
    """
    fake_new_model = "claude-brand-new-explicit-map-test"

    # Baseline: the model must not be in the sets before we do anything.
    assert fake_new_model not in litellm.anthropic_models

    new_cost_map = dict(litellm.model_cost)
    new_cost_map[fake_new_model] = {
        "litellm_provider": "anthropic",
        "max_tokens": 8192,
        "input_cost_per_token": 0.000003,
        "output_cost_per_token": 0.000015,
    }

    # Simulate what proxy_server.py does on reload.
    original_model_cost = litellm.model_cost
    litellm.model_cost = new_cost_map
    litellm.add_known_models(model_cost_map=new_cost_map)

    try:
        assert fake_new_model in litellm.anthropic_models, (
            "add_known_models(model_cost_map=...) did not add the new model to "
            "litellm.anthropic_models — wildcard access checks would fail."
        )
    finally:
        # Clean up: restore original state.
        litellm.model_cost = original_model_cost
        litellm.anthropic_models.discard(fake_new_model)


@pytest.mark.asyncio
async def test_is_valid_fallback_model():
    from litellm import Router
    from litellm.proxy.auth.auth_checks import is_valid_fallback_model

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "openai/gpt-3.5-turbo"},
            }
        ]
    )

    try:
        await is_valid_fallback_model(model="gpt-3.5-turbo", llm_router=router, user_model=None)
    except Exception as e:
        pytest.fail(f"Expected is_valid_fallback_model to work, got exception: {e}")

    with pytest.raises(Exception, match="Invalid") as exc_info:
        await is_valid_fallback_model(model="gpt-4o", llm_router=router, user_model=None)
    e = exc_info.value
    assert "Invalid" in str(e)


@pytest.mark.parametrize(
    "token_spend, max_budget, expect_budget_error",
    [
        (5.0, 10.0, False),  # Under budget
        (10.0, 10.0, True),  # At budget limit
        (15.0, 10.0, True),  # Over budget
    ],
)
@pytest.mark.asyncio
async def test_virtual_key_max_budget_check(token_spend, max_budget, expect_budget_error):
    """
    Test if virtual key budget checks work as expected:
    1. Triggers budget alert for all cases
    2. Raises BudgetExceededError when spend >= max_budget
    """
    from litellm.proxy.auth.auth_checks import virtual_key_max_budget_check

    # Setup test data
    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=token_spend,
        max_budget=max_budget,
        user_id="test-user",
        key_alias="test-key",
    )

    user_obj = LiteLLM_UserTable(
        user_id="test-user",
        user_email="test@email.com",
        max_budget=None,
    )

    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=None,
    )

    # Track if budget alert was called
    alert_called = False

    async def mock_budget_alert(*args, **kwargs):
        nonlocal alert_called
        alert_called = True

    proxy_logging_obj.budget_alerts = mock_budget_alert

    if expect_budget_error:
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await virtual_key_max_budget_check(
                valid_token=valid_token,
                proxy_logging_obj=proxy_logging_obj,
                user_obj=user_obj,
            )
        assert exc_info.value.current_cost == token_spend
        assert exc_info.value.max_budget == max_budget
    else:
        await virtual_key_max_budget_check(
            valid_token=valid_token,
            proxy_logging_obj=proxy_logging_obj,
            user_obj=user_obj,
        )

    await asyncio.sleep(1)

    # Verify budget alert was triggered
    assert alert_called, "Budget alert should be triggered"


@pytest.mark.parametrize(
    "model, team_models, expect_to_work",
    [
        ("gpt-4", ["gpt-4"], True),  # exact match
        ("gpt-4", ["all-proxy-models"], True),  # all-proxy-models access
        ("gpt-4", ["*"], True),  # wildcard access
        ("gpt-4", ["openai/*"], True),  # openai wildcard access
        (
            "bedrock/anthropic.claude-3-5-sonnet-20240620",
            ["bedrock/*"],
            True,
        ),  # wildcard access
        (
            "bedrockz/anthropic.claude-3-5-sonnet-20240620",
            ["bedrock/*"],
            False,
        ),  # non-match wildcard access
        ("bedrock/very_new_model", ["bedrock/*"], True),  # bedrock wildcard access
        (
            "bedrock/claude-3-5-sonnet-20240620",
            ["bedrock/claude-*"],
            True,
        ),  # match on pattern
        (
            "bedrock/claude-3-6-sonnet-20240620",
            ["bedrock/claude-3-5-*"],
            False,
        ),  # don't match on pattern
        ("openai/gpt-4o", ["openai/*"], True),  # openai wildcard access
        ("gpt-4", ["gpt-3.5-turbo"], False),  # model not in allowed list
        ("claude-3", [], True),  # empty model list (allows all)
    ],
)
@pytest.mark.asyncio
async def test_can_team_access_model(model, team_models, expect_to_work):
    """
    Test cases for can_team_access_model:
    1. Exact model match
    2. all-proxy-models access
    3. Wildcard (*) access
    4. OpenAI wildcard access
    5. Model not in allowed list
    6. Empty model list
    7. None model list
    """
    try:
        team_object = LiteLLM_TeamTable(
            team_id="test-team",
            models=team_models,
        )
        result = await can_team_access_model(
            model=model,
            team_object=team_object,
            llm_router=None,
            team_model_aliases=None,
        )
        if not expect_to_work:
            pytest.fail(f"Expected model access check to fail for model={model}, team_models={team_models}")
    except Exception as e:
        if expect_to_work:
            pytest.fail(
                f"Expected model access check to work for model={model}, team_models={team_models}. Got error: {e!s}"
            )


@pytest.mark.parametrize(
    "spend, soft_budget, expect_alert",
    [
        (100, 50, True),  # Over soft budget
        (50, 50, True),  # At soft budget
        (25, 50, False),  # Under soft budget
        (100, None, False),  # No soft budget set
    ],
)
@pytest.mark.asyncio
async def test_virtual_key_soft_budget_check(spend, soft_budget, expect_alert):
    """
    Test cases for _virtual_key_soft_budget_check:
    1. Spend over soft budget
    2. Spend at soft budget
    3. Spend under soft budget
    4. No soft budget set
    """
    alert_triggered = False

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered
            alert_triggered = True
            assert type == "soft_budget"
            assert isinstance(user_info, CallInfo)

    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=spend,
        soft_budget=soft_budget,
        user_id="test-user",
        team_id="test-team",
        key_alias="test-key",
    )

    proxy_logging_obj = MockProxyLogging()

    await virtual_key_soft_budget_check(
        valid_token=valid_token,
        proxy_logging_obj=proxy_logging_obj,
    )

    await asyncio.sleep(0.1)  # Allow time for the alert task to complete

    assert alert_triggered == expect_alert, (
        f"Expected alert_triggered to be {expect_alert} for spend={spend}, soft_budget={soft_budget}"
    )


@pytest.mark.parametrize(
    "spend, soft_budget, expect_alert, metadata, expected_alert_emails",
    [
        (
            100,
            50,
            False,
            None,
            None,
        ),  # Over soft budget, no metadata - no alert_emails configured, so no alert
        (
            50,
            50,
            False,
            None,
            None,
        ),  # At soft budget, no metadata - no alert_emails configured, so no alert
        (25, 50, False, None, None),  # Under soft budget
        (100, None, False, None, None),  # No soft budget set
        (
            100,
            50,
            True,
            {"soft_budget_alerting_emails": ["team1@example.com", "team2@example.com"]},
            ["team1@example.com", "team2@example.com"],
        ),  # Over soft budget with list of emails
        (
            100,
            50,
            True,
            {"soft_budget_alerting_emails": "team1@example.com,team2@example.com"},
            ["team1@example.com", "team2@example.com"],
        ),  # Over soft budget with comma-separated emails
        (
            100,
            50,
            True,
            {
                "soft_budget_alerting_emails": [
                    "team1@example.com",
                    "",
                    "  ",
                    "team2@example.com",
                ]
            },
            ["team1@example.com", "team2@example.com"],
        ),  # Over soft budget with empty strings filtered
    ],
)
@pytest.mark.asyncio
async def test_team_soft_budget_check(spend, soft_budget, expect_alert, metadata, expected_alert_emails):
    """
    Test cases for _team_soft_budget_check:
    1. Spend over soft budget, no alert_emails configured - should NOT trigger alert (alerts only sent when alert_emails configured)
    2. Spend at soft budget, no alert_emails configured - should NOT trigger alert (alerts only sent when alert_emails configured)
    3. Spend under soft budget - should not trigger alert
    4. No soft budget set - should not trigger alert
    5. Team with alert emails in metadata (list) - should include alert_emails in CallInfo
    6. Team with alert emails in metadata (comma-separated string) - should parse and include alert_emails
    7. Team with alert emails containing empty strings - should filter them out
    """
    alert_triggered = False
    captured_call_info = None

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered, captured_call_info
            alert_triggered = True
            captured_call_info = user_info
            assert type == "soft_budget"
            assert isinstance(user_info, CallInfo)

    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="test-user",
        team_id="test-team",
        team_alias="test-team-alias",
        key_alias="test-key",
    )

    team_object = LiteLLM_TeamTable(
        team_id="test-team",
        spend=spend,
        soft_budget=soft_budget,
        max_budget=100.0,
        metadata=metadata,
    )

    proxy_logging_obj = MockProxyLogging()

    await _team_soft_budget_check(
        team_object=team_object,
        valid_token=valid_token,
        proxy_logging_obj=proxy_logging_obj,
    )

    await asyncio.sleep(0.1)  # Allow time for the alert task to complete

    assert alert_triggered == expect_alert, (
        f"Expected alert_triggered to be {expect_alert} for spend={spend}, soft_budget={soft_budget}"
    )

    if expect_alert:
        assert captured_call_info is not None
        assert captured_call_info.team_id == "test-team"
        assert captured_call_info.spend == spend
        assert captured_call_info.soft_budget == soft_budget
        assert captured_call_info.event_group == Litellm_EntityType.TEAM
        # Verify alert_emails if expected
        if expected_alert_emails is not None:
            assert captured_call_info.alert_emails == expected_alert_emails
        else:
            assert captured_call_info.alert_emails is None or captured_call_info.alert_emails == []


@pytest.mark.asyncio
async def test_can_user_call_model():
    from litellm import Router
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import can_user_call_model

    router = Router(
        model_list=[
            {
                "model_name": "anthropic-claude",
                "litellm_params": {"model": "anthropic/anthropic-claude"},
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "gpt-3.5-turbo", "api_key": "test-api-key"},
            },
        ]
    )

    args = {
        "model": "anthropic-claude",
        "llm_router": router,
        "user_object": LiteLLM_UserTable(
            user_id="testuser21@mycompany.com",
            max_budget=None,
            spend=0.0042295,
            model_max_budget={},
            model_spend={},
            user_email="testuser@mycompany.com",
            models=["gpt-3.5-turbo"],
        ),
    }

    with pytest.raises(ProxyException) as e:
        await can_user_call_model(**args)

    args["model"] = "gpt-3.5-turbo"
    await can_user_call_model(**args)


@pytest.mark.asyncio
async def test_can_user_call_model_with_no_default_models():
    from unittest.mock import MagicMock

    from litellm.proxy._types import ProxyException, SpecialModelNames
    from litellm.proxy.auth.auth_checks import can_user_call_model

    args = {
        "model": "anthropic-claude",
        "llm_router": MagicMock(),
        "user_object": LiteLLM_UserTable(
            user_id="testuser21@mycompany.com",
            max_budget=None,
            spend=0.0042295,
            model_max_budget={},
            model_spend={},
            user_email="testuser@mycompany.com",
            models=[SpecialModelNames.no_default_models.value],
        ),
    }

    with pytest.raises(ProxyException) as e:
        await can_user_call_model(**args)


@pytest.mark.parametrize(
    "model, alias_map, expect_to_work",
    [
        ("gpt-4", {"gpt-4": "gpt-4-team1"}, True),  # model matches alias value
        ("gpt-5", {"gpt-4": "gpt-4-team1"}, False),
    ],
)
@pytest.mark.asyncio
async def test_can_key_call_model_with_aliases(model, alias_map, expect_to_work):
    """
    Test if can_key_call_model correctly handles model aliases in the token
    """
    from litellm.proxy.auth.auth_checks import can_key_call_model

    llm_model_list = [
        {
            "model_name": "gpt-4-team1",
            "litellm_params": {
                "model": "gpt-4",
                "api_key": "test-api-key",
            },
        }
    ]
    router = litellm.Router(model_list=llm_model_list)

    user_api_key_object = UserAPIKeyAuth(
        models=[
            "gpt-4-team1",
        ],
        team_model_aliases=alias_map,
    )

    if expect_to_work:
        await can_key_call_model(
            model=model,
            llm_model_list=llm_model_list,
            valid_token=user_api_key_object,
            llm_router=router,
        )
    else:
        with pytest.raises(Exception, match="is not available for this API key") as e:
            await can_key_call_model(
                model=model,
                llm_model_list=llm_model_list,
                valid_token=user_api_key_object,
                llm_router=router,
            )


_TEAM_ALIAS: Final = "team-alias"
_TEAM_ALIAS_TARGET: Final = "openai/model-a"
_TEAM_MODELS: Final = ("model-x", _TEAM_ALIAS_TARGET)


def _deployment(model_name: str, model_info: Mapping[str, object] | None = None) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "test-api-key"},
        "model_info": dict(model_info or {}),
    }


def _team_alias_router(
    extra_deployments: Sequence[dict[str, object]] = (), model_group_alias: Mapping[str, str] | None = None
) -> litellm.Router:
    return litellm.Router(
        model_list=[
            _deployment("model-x"),
            _deployment(_TEAM_ALIAS_TARGET, {"access_groups": ["group-a"]}),
            *extra_deployments,
        ],
        model_group_alias=dict(model_group_alias or {}),
    )


def _team_key(
    models: Sequence[str],
    team_models: Sequence[str] = _TEAM_MODELS,
    team_alias_target: str = _TEAM_ALIAS_TARGET,
    access_group_ids: Sequence[str] = (),
) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        token="test-token",
        team_id="team-1",
        models=list(models),
        team_models=list(team_models),
        team_model_aliases={_TEAM_ALIAS: team_alias_target},
        access_group_ids=list(access_group_ids),
    )


async def _key_denial(model: str | list[str], key: UserAPIKeyAuth, router: litellm.Router) -> tuple[object, object]:
    from litellm.proxy.auth.auth_checks import can_key_call_model

    with pytest.raises(ProxyException) as exc_info:
        await can_key_call_model(model=model, llm_model_list=None, valid_token=key, llm_router=router)
    return exc_info.value.type, exc_info.value.code


@pytest.mark.asyncio
async def test_can_key_call_model_denies_a_team_alias_like_its_target_when_the_key_models_exclude_both():
    from litellm.proxy._types import ProxyErrorTypes

    router: Final = _team_alias_router()
    key: Final = _team_key(models=["model-x"])

    alias_denial: Final = await _key_denial(_TEAM_ALIAS, key, router)

    assert alias_denial == await _key_denial(_TEAM_ALIAS_TARGET, key, router)
    assert alias_denial[0] == ProxyErrorTypes.key_model_access_denied


@pytest.mark.asyncio
async def test_can_key_call_model_denies_a_model_list_naming_a_team_alias_outside_the_key_models():
    from litellm.proxy._types import ProxyErrorTypes

    denial: Final = await _key_denial(["model-x", _TEAM_ALIAS], _team_key(models=["model-x"]), _team_alias_router())

    assert denial[0] == ProxyErrorTypes.key_model_access_denied


@pytest.mark.parametrize(
    ("key_models", "team_models"),
    [
        ([_TEAM_ALIAS_TARGET], _TEAM_MODELS),
        ([_TEAM_ALIAS], _TEAM_MODELS),
        ([], _TEAM_MODELS),
        (["all-team-models"], ("model-x",)),
        (["openai/*"], _TEAM_MODELS),
        (["group-a"], _TEAM_MODELS),
        (["all-proxy-models"], _TEAM_MODELS),
    ],
    ids=["target", "alias-name", "empty", "all-team-models", "wildcard", "access-group", "all-proxy-models"],
)
@pytest.mark.asyncio
async def test_can_key_call_model_allows_a_team_alias_the_key_models_cover(
    key_models: list[str], team_models: tuple[str, ...]
):
    from litellm.proxy.auth.auth_checks import can_key_call_model

    assert (
        await can_key_call_model(
            model=_TEAM_ALIAS,
            llm_model_list=None,
            valid_token=_team_key(models=key_models, team_models=team_models),
            llm_router=_team_alias_router(),
        )
        is True
    )


@pytest.mark.parametrize(
    ("extra_deployments", "model_group_alias", "team_alias_target", "allowed_key_models"),
    [
        (
            [_deployment("model_name_team-1_abc", {"team_id": "team-1", "team_public_model_name": "team-model"})],
            {},
            "model_name_team-1_abc",
            ["team-model"],
        ),
        ([], {"group-alias": _TEAM_ALIAS_TARGET}, "group-alias", [_TEAM_ALIAS_TARGET]),
        ([], {}, "model_name_team-1_deleted", [_TEAM_ALIAS]),
    ],
    ids=["team-deployment-target", "router-alias-target", "deleted-team-deployment-target"],
)
@pytest.mark.asyncio
async def test_can_key_call_model_checks_the_team_alias_where_it_dispatches(
    extra_deployments: list[dict[str, object]],
    model_group_alias: dict[str, str],
    team_alias_target: str,
    allowed_key_models: list[str],
):
    from litellm.proxy.auth.auth_checks import can_key_call_model

    router: Final = _team_alias_router(extra_deployments, model_group_alias)
    allowed_key: Final = _team_key(models=allowed_key_models, team_alias_target=team_alias_target)
    denied_key: Final = _team_key(models=["model-x"], team_alias_target=team_alias_target)

    assert (
        await can_key_call_model(model=_TEAM_ALIAS, llm_model_list=None, valid_token=allowed_key, llm_router=router)
        is True
    )
    with pytest.raises(ProxyException):
        await can_key_call_model(model=_TEAM_ALIAS, llm_model_list=None, valid_token=denied_key, llm_router=router)


def _sibling_alias_key(models: Sequence[str]) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        token="test-token",
        team_id="team-1",
        models=list(models),
        team_models=list(_TEAM_MODELS),
        team_model_aliases={"alias-1": "model_name_team-1_abc", "alias-2": "model_name_team-1_abc"},
    )


def _sibling_alias_router() -> litellm.Router:
    return _team_alias_router(
        [_deployment("model_name_team-1_abc", {"team_id": "team-1", "team_public_model_name": "team-model"})]
    )


@pytest.mark.parametrize("key_models", [["alias-1"], ["team-model"], ["model_name_team-1_abc"]])
@pytest.mark.asyncio
async def test_can_key_call_model_allows_a_team_alias_by_its_own_name_or_its_target(key_models: list[str]):
    from litellm.proxy.auth.auth_checks import can_key_call_model

    assert (
        await can_key_call_model(
            model="alias-1",
            llm_model_list=None,
            valid_token=_sibling_alias_key(key_models),
            llm_router=_sibling_alias_router(),
        )
        is True
    )


@pytest.mark.asyncio
async def test_can_key_call_model_does_not_accept_a_sibling_team_alias_for_the_requested_one():
    from litellm.proxy._types import ProxyErrorTypes

    denial: Final = await _key_denial("alias-1", _sibling_alias_key(["alias-2"]), _sibling_alias_router())

    assert denial[0] == ProxyErrorTypes.key_model_access_denied


@pytest.mark.parametrize(
    ("model_group_alias", "model_alias_map"),
    [({_TEAM_ALIAS: "model-x"}, {}), ({}, {_TEAM_ALIAS: "model-x"})],
    ids=["router-alias", "global-alias"],
)
@pytest.mark.asyncio
async def test_can_key_call_model_ignores_a_proxy_wide_alias_the_team_alias_overrides(
    monkeypatch: pytest.MonkeyPatch, model_group_alias: dict[str, str], model_alias_map: dict[str, str]
):
    from litellm.proxy._types import ProxyErrorTypes

    monkeypatch.setattr(litellm, "model_alias_map", model_alias_map)

    denial: Final = await _key_denial(
        _TEAM_ALIAS, _team_key(models=["model-x"]), _team_alias_router(model_group_alias=model_group_alias)
    )

    assert denial[0] == ProxyErrorTypes.key_model_access_denied


@pytest.mark.parametrize(
    ("model_group_alias", "model_alias_map"),
    [({_TEAM_ALIAS: _TEAM_ALIAS_TARGET}, {}), ({}, {_TEAM_ALIAS: _TEAM_ALIAS_TARGET})],
    ids=["router-alias", "global-alias"],
)
@pytest.mark.asyncio
async def test_can_key_call_model_checks_the_proxy_wide_alias_a_deleted_team_alias_falls_back_to(
    monkeypatch: pytest.MonkeyPatch, model_group_alias: dict[str, str], model_alias_map: dict[str, str]
):
    from litellm.proxy.auth.auth_checks import can_key_call_model

    monkeypatch.setattr(litellm, "model_alias_map", model_alias_map)
    router: Final = _team_alias_router(model_group_alias=model_group_alias)

    assert (
        await can_key_call_model(
            model=_TEAM_ALIAS,
            llm_model_list=None,
            valid_token=_team_key(models=[_TEAM_ALIAS_TARGET], team_alias_target="model_name_team-1_deleted"),
            llm_router=router,
        )
        is True
    )
    with pytest.raises(ProxyException):
        await can_key_call_model(
            model=_TEAM_ALIAS,
            llm_model_list=None,
            valid_token=_team_key(models=["model-x"], team_alias_target="model_name_team-1_deleted"),
            llm_router=router,
        )


@pytest.mark.parametrize(("group_models", "allowed"), [([_TEAM_ALIAS_TARGET], True), (["model-y"], False)])
@pytest.mark.asyncio
async def test_can_key_call_model_access_group_fallback_bounds_a_team_alias(group_models: list[str], allowed: bool):
    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import cache_access_object, can_key_call_model, delete_cache_access_object
    from litellm.proxy.proxy_server import user_api_key_cache

    group_id: Final = f"ag-{uuid.uuid4()}"
    await cache_access_object(
        access_group_id=group_id,
        access_group_table=LiteLLM_AccessGroupTable(
            access_group_id=group_id, access_group_name=group_id, access_model_names=group_models
        ),
        user_api_key_cache=user_api_key_cache,
    )
    key: Final = _team_key(models=["model-x"], access_group_ids=[group_id])
    try:
        if allowed:
            assert (
                await can_key_call_model(
                    model=_TEAM_ALIAS,
                    llm_model_list=None,
                    valid_token=key,
                    llm_router=_team_alias_router(),
                    prisma_client=MagicMock(spec=PrismaClient),
                )
                is True
            )
        else:
            with pytest.raises(ProxyException):
                await can_key_call_model(
                    model=_TEAM_ALIAS,
                    llm_model_list=None,
                    valid_token=key,
                    llm_router=_team_alias_router(),
                    prisma_client=MagicMock(spec=PrismaClient),
                )
    finally:
        await delete_cache_access_object(access_group_id=group_id, user_api_key_cache=user_api_key_cache)


_OUTSIDE_TARGET: Final = "claude-outside"
_INSIDE_TARGET: Final = "openai/gpt-inside"


def _openai_latest_name() -> str:
    from litellm.litellm_core_utils.model_latest_aliases import get_model_latest_aliases

    return min(get_model_latest_aliases()["openai"])


def _rerouting_router(model_group_alias: Mapping[str, str]) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": _OUTSIDE_TARGET,
                "litellm_params": {"model": "anthropic/claude-haiku-5-5", "api_key": "test-api-key"},
            },
            _deployment(_INSIDE_TARGET),
            _deployment("prod-gpt"),
            _deployment("gpt-4o"),
            {
                "model_name": "prod-claude",
                "litellm_params": {"model": "anthropic/claude-haiku-5-5", "api_key": "test-api-key"},
            },
            {"model_name": "azure-gpt", "litellm_params": {"model": "azure/gpt-4o", "api_key": "test-api-key"}},
            {
                "model_name": "provider-set-gpt",
                "litellm_params": {"model": "gpt-4o", "custom_llm_provider": "azure", "api_key": "test-api-key"},
            },
            {
                "model_name": "azure-ai-claude",
                "litellm_params": {"model": "azure_ai/claude-haiku-4-5", "api_key": "test-api-key"},
            },
            {
                "model_name": "vertex-claude",
                "litellm_params": {"model": "vertex_ai/claude-haiku-4-5@20251001", "vertex_project": "test-project"},
            },
            _deployment("mixed-group"),
            {
                "model_name": "mixed-group",
                "litellm_params": {"model": "anthropic/claude-haiku-5-5", "api_key": "test-api-key"},
            },
        ],
        model_group_alias=dict(model_group_alias),
    )


async def _can_call(requested: str, key: UserAPIKeyAuth, router: litellm.Router) -> bool:
    from litellm.proxy.auth.auth_checks import can_key_call_model

    try:
        return await can_key_call_model(model=requested, llm_model_list=None, valid_token=key, llm_router=router)
    except ProxyException:
        return False


async def _key_may_call(
    monkeypatch: pytest.MonkeyPatch, alias_kind: str, requested: str, target: str, key: UserAPIKeyAuth
) -> bool:
    monkeypatch.setattr(litellm, "model_alias_map", {requested: target} if alias_kind == "global" else {})
    router: Final = _rerouting_router({requested: target} if alias_kind == "router" else {})
    return await _can_call(requested, key, router)


@pytest.mark.parametrize("alias_kind", ["global", "router"])
@pytest.mark.parametrize(
    ("requested", "key_models"),
    [
        ("gpt-4", ["openai/*"]),
        ("openai/gpt-fast", ["openai/gpt-*"]),
        ("openai/gpt-fast", ["openai/*"]),
        (None, ["openai/*"]),
    ],
    ids=["bare-name", "prefixed-name-partial-wildcard", "prefixed-name-provider-wildcard", "latest-name"],
)
@pytest.mark.asyncio
async def test_a_provider_wildcard_does_not_grant_a_name_an_alias_sends_outside_it(
    monkeypatch: pytest.MonkeyPatch, alias_kind: str, requested: str | None, key_models: list[str]
):
    name: Final = requested or _openai_latest_name()
    key: Final = UserAPIKeyAuth(token="test-token", models=key_models)

    assert await _key_may_call(monkeypatch, alias_kind, name, _OUTSIDE_TARGET, key) is False
    assert await _key_may_call(monkeypatch, alias_kind, name, _INSIDE_TARGET, key) is True


@pytest.mark.parametrize("alias_kind", ["global", "router"])
@pytest.mark.parametrize(
    "key_models", [["gpt-4"], [_OUTSIDE_TARGET], ["openai/*", "gpt-4"], ["gpt-*"], ["openai/*", "gpt-*"], [], ["*"]]
)
@pytest.mark.asyncio
async def test_a_name_an_alias_sends_elsewhere_is_granted_by_its_own_entry_or_its_target(
    monkeypatch: pytest.MonkeyPatch, alias_kind: str, key_models: list[str]
):
    key: Final = UserAPIKeyAuth(token="test-token", models=key_models)

    assert await _key_may_call(monkeypatch, alias_kind, "gpt-4", _OUTSIDE_TARGET, key) is True


@pytest.mark.parametrize("alias_kind", ["global", "router"])
@pytest.mark.parametrize(
    ("target", "allowed"),
    [
        ("prod-gpt", True),
        ("azure-gpt", False),
        ("provider-set-gpt", False),
        ("mixed-group", False),
        (_OUTSIDE_TARGET, False),
    ],
)
@pytest.mark.asyncio
async def test_a_provider_wildcard_grants_an_alias_to_a_custom_named_group_only_when_that_provider_serves_all_of_it(
    monkeypatch: pytest.MonkeyPatch, alias_kind: str, target: str, allowed: bool
):
    key: Final = UserAPIKeyAuth(token="test-token", models=["openai/*"])

    assert await _key_may_call(monkeypatch, alias_kind, "gpt-4", target, key) is allowed


@pytest.mark.parametrize("alias_kind", ["global", "router"])
@pytest.mark.parametrize(
    ("target", "allowed"), [(_OUTSIDE_TARGET, True), ("azure-ai-claude", False), ("vertex-claude", False)]
)
@pytest.mark.asyncio
async def test_a_provider_wildcard_treats_the_same_model_on_another_host_as_outside_it(
    monkeypatch: pytest.MonkeyPatch, alias_kind: str, target: str, allowed: bool
):
    key: Final = UserAPIKeyAuth(token="test-token", models=["anthropic/*"])

    assert await _key_may_call(monkeypatch, alias_kind, "claude-haiku-4-5", target, key) is allowed


@pytest.mark.parametrize("alias_kind", ["global", "router"])
@pytest.mark.asyncio
async def test_provider_wildcards_together_grant_an_alias_to_a_group_they_cover_between_them(
    monkeypatch: pytest.MonkeyPatch, alias_kind: str
):
    key: Final = UserAPIKeyAuth(token="test-token", models=["openai/*", "anthropic/*"])

    assert await _key_may_call(monkeypatch, alias_kind, "gpt-4", "mixed-group", key) is True


@pytest.mark.parametrize(
    ("router_aliases", "allowed"),
    [
        ({"gpt-4": "gpt-4o", "gpt-4o": _OUTSIDE_TARGET}, True),
        ({"gpt-4": "prod-gpt", "prod-gpt": _OUTSIDE_TARGET}, True),
        ({"gpt-4": "prod-claude", "prod-claude": _INSIDE_TARGET}, False),
    ],
    ids=[
        "second-alias-not-followed-to-claude",
        "second-alias-of-a-custom-group-not-followed-to-claude",
        "second-alias-not-followed-from-claude",
    ],
)
@pytest.mark.asyncio
async def test_a_provider_wildcard_is_judged_on_the_group_one_router_alias_reaches(
    monkeypatch: pytest.MonkeyPatch, router_aliases: dict[str, str], allowed: bool
):
    monkeypatch.setattr(litellm, "model_alias_map", {})
    key: Final = UserAPIKeyAuth(token="test-token", models=["openai/*"])

    assert await _can_call("gpt-4", key, _rerouting_router(router_aliases)) is allowed


@pytest.mark.parametrize("alias_kind", ["global", "router"])
@pytest.mark.parametrize("key_models", [["*/gpt-4*"], ["openai*"]])
@pytest.mark.asyncio
async def test_a_wildcard_that_matches_an_alias_only_through_its_provider_is_judged_on_the_target(
    monkeypatch: pytest.MonkeyPatch, alias_kind: str, key_models: list[str]
):
    key: Final = UserAPIKeyAuth(token="test-token", models=key_models)

    assert await _key_may_call(monkeypatch, alias_kind, "gpt-4o-mini", _OUTSIDE_TARGET, key) is False


@pytest.mark.parametrize(("target", "allowed"), [(_OUTSIDE_TARGET, False), ("gpt-5.5", True)])
@pytest.mark.asyncio
async def test_an_access_group_on_a_provider_wildcard_is_judged_on_the_group_an_alias_reaches(
    monkeypatch: pytest.MonkeyPatch, target: str, allowed: bool
):
    monkeypatch.setattr(litellm, "model_alias_map", {"gpt-5.4-nano": target})
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "test-api-key"},
                "model_info": {"access_groups": ["openai-only"]},
            },
            {
                "model_name": _OUTSIDE_TARGET,
                "litellm_params": {"model": "anthropic/claude-haiku-5-5", "api_key": "test-api-key"},
            },
        ]
    )
    key: Final = UserAPIKeyAuth(token="test-token", models=["openai-only"])

    assert await _can_call("gpt-5.4-nano", key, router) is allowed


@pytest.mark.parametrize(
    ("key_models", "router_aliases", "allowed"),
    [
        (["openai/*"], {"gpt-4o-mini": _OUTSIDE_TARGET}, True),
        ([_OUTSIDE_TARGET], {"gpt-4o-mini": _OUTSIDE_TARGET}, False),
        (["openai/*"], {}, True),
    ],
    ids=["wildcard-covers-the-name-past-a-router-alias", "router-alias-target-does-not-grant-the-name", "no-alias"],
)
@pytest.mark.asyncio
async def test_a_name_the_provider_receives_as_written_is_judged_without_any_alias(
    monkeypatch: pytest.MonkeyPatch, key_models: list[str], router_aliases: dict[str, str], allowed: bool
):
    from litellm.proxy.common_utils.http_parsing_utils import ProviderModelName

    monkeypatch.setattr(litellm, "model_alias_map", {"gpt-4o-mini": _OUTSIDE_TARGET})
    key: Final = UserAPIKeyAuth(token="test-token", models=key_models)

    assert await _can_call(ProviderModelName("gpt-4o-mini"), key, _rerouting_router(router_aliases)) is allowed


@pytest.mark.parametrize(
    ("key_models", "global_aliases", "router_aliases", "allowed"),
    [
        (["openai/*"], {"gpt-4o-mini": _OUTSIDE_TARGET}, {}, True),
        ([_OUTSIDE_TARGET], {"gpt-4o-mini": _OUTSIDE_TARGET}, {}, False),
        (["openai/*"], {}, {"gpt-4o-mini": _OUTSIDE_TARGET}, False),
        ([_OUTSIDE_TARGET], {}, {"gpt-4o-mini": _OUTSIDE_TARGET}, True),
    ],
    ids=[
        "wildcard-covers-the-name-as-written",
        "global-alias-target-does-not-grant-the-name",
        "wildcard-judged-on-the-router-alias-target",
        "router-alias-target-still-grants-the-name",
    ],
)
@pytest.mark.asyncio
async def test_a_name_served_as_written_is_judged_without_the_global_alias_map(
    monkeypatch: pytest.MonkeyPatch,
    key_models: list[str],
    global_aliases: dict[str, str],
    router_aliases: dict[str, str],
    allowed: bool,
):
    from litellm.proxy.common_utils.http_parsing_utils import AsWrittenModel

    monkeypatch.setattr(litellm, "model_alias_map", global_aliases)
    key: Final = UserAPIKeyAuth(token="test-token", models=key_models)

    assert await _can_call(AsWrittenModel("gpt-4o-mini"), key, _rerouting_router(router_aliases)) is allowed


def _json_only_provider() -> str:
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    enum_providers: Final = frozenset(getattr(provider, "value", provider) for provider in litellm.provider_list)
    return min(name for name in JSONProviderRegistry.list_providers() if name not in enum_providers)


@pytest.mark.parametrize("alias_kind", ["global", "router"])
@pytest.mark.asyncio
async def test_a_json_registry_provider_wildcard_does_not_grant_a_name_an_alias_sends_outside_it(
    monkeypatch: pytest.MonkeyPatch, alias_kind: str
):
    provider: Final = _json_only_provider()
    key: Final = UserAPIKeyAuth(token="test-token", models=[f"{provider}/*"])

    assert await _key_may_call(monkeypatch, alias_kind, f"{provider}/fast", _OUTSIDE_TARGET, key) is False
    assert await _key_may_call(monkeypatch, alias_kind, f"{provider}/fast", f"{provider}/inside", key) is True


def _chained_alias_key(shape: str) -> UserAPIKeyAuth:
    match shape:
        case "team-then-global":
            return UserAPIKeyAuth(
                token="test-token",
                models=["openai/*"],
                team_id="team-1",
                team_models=[_OUTSIDE_TARGET, _INSIDE_TARGET],
                team_model_aliases={"fast": "gpt-4o"},
            )
        case "key-then-router":
            return UserAPIKeyAuth(token="test-token", models=["openai/*"], aliases={"fast": "gpt-4o"})
        case _:
            return UserAPIKeyAuth(token="test-token", models=["openai/*"])


@pytest.mark.parametrize("shape", ["team-then-global", "global-then-router", "key-then-router"])
@pytest.mark.parametrize(("onward_target", "allowed"), [(_OUTSIDE_TARGET, False), (_INSIDE_TARGET, True)])
@pytest.mark.asyncio
async def test_a_provider_wildcard_is_judged_on_the_model_at_the_end_of_an_alias_chain(
    monkeypatch: pytest.MonkeyPatch, shape: str, onward_target: str, allowed: bool
):
    global_aliases: Final = {
        "team-then-global": {"gpt-4o": onward_target},
        "global-then-router": {"fast": "gpt-4o"},
        "key-then-router": {},
    }[shape]
    monkeypatch.setattr(litellm, "model_alias_map", global_aliases)
    router: Final = _rerouting_router({} if shape == "team-then-global" else {"gpt-4o": onward_target})

    assert await _can_call("fast", _chained_alias_key(shape), router) is allowed


@pytest.mark.asyncio
async def test_a_provider_wildcard_does_not_grant_a_team_alias_the_key_models_hold_in_force():
    from litellm.proxy.auth.auth_checks import can_key_call_model

    router: Final = _rerouting_router({})

    def team_key(target: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(
            token="test-token",
            team_id="team-1",
            models=["openai/*"],
            team_models=[_OUTSIDE_TARGET, _INSIDE_TARGET],
            team_model_aliases={"gpt-4": target},
        )

    with pytest.raises(ProxyException):
        await can_key_call_model(
            model="gpt-4", llm_model_list=None, valid_token=team_key(_OUTSIDE_TARGET), llm_router=router
        )
    assert (
        await can_key_call_model(
            model="gpt-4", llm_model_list=None, valid_token=team_key(_INSIDE_TARGET), llm_router=router
        )
        is True
    )


@pytest.mark.asyncio
async def test_can_team_access_model_still_allows_its_own_team_alias():
    assert (
        await can_team_access_model(
            model=_TEAM_ALIAS,
            team_object=LiteLLM_TeamTable(team_id="team-1", models=["model-x"]),
            llm_router=_team_alias_router(),
            team_model_aliases={_TEAM_ALIAS: _TEAM_ALIAS_TARGET},
        )
        is True
    )


def _team_config_wildcard(team_id: str, access_group: str) -> dict[str, object]:
    return {
        "model_name": "vendor/*",
        "litellm_params": {"model": "openai/*", "api_key": "test-api-key"},
        "model_info": {"id": f"vendor-{team_id}", "team_id": team_id, "access_groups": [access_group]},
    }


@pytest.mark.asyncio
async def test_a_team_model_limit_reads_only_the_config_wildcards_the_team_may_use():
    router: Final = litellm.Router(
        model_list=[_team_config_wildcard("team-x", "other-tag"), _team_config_wildcard("team-y", "my-tag")]
    )

    assert (
        await can_team_access_model(
            model="vendor/gpt-4o-mini",
            team_object=LiteLLM_TeamTable(team_id="team-y", models=["my-tag"]),
            llm_router=router,
        )
        is True
    )
    with pytest.raises(ProxyException) as exc_info:
        await can_team_access_model(
            model="vendor/gpt-4o-mini",
            team_object=LiteLLM_TeamTable(team_id="team-x", models=["my-tag"]),
            llm_router=router,
        )
    assert exc_info.value.type == ProxyErrorTypes.team_model_access_denied


_TEAM_B_INTERNAL_NAME: Final = "model_name_team-b_1234"


def _router_where_team_b_shares_access_groups() -> litellm.Router:
    def deployment(
        model_name: str, model_id: str, groups: list[str | int], team_id: str | None = None
    ) -> dict[str, object]:
        team_info: Final = {} if team_id is None else {"team_id": team_id, "team_public_model_name": "nova"}
        return {
            "model_name": model_name,
            "litellm_params": {"model": "openai/*" if "*" in model_name else "openai/gpt-5.4-nano", "api_key": "k"},
            "model_info": {"id": model_id, "access_groups": groups, **team_info},
        }

    return litellm.Router(
        model_list=[
            deployment("nova", "nova-global", ["nova-group"]),
            deployment(_TEAM_B_INTERNAL_NAME, "nova-team-b", ["nova-group"], team_id="team-b"),
            deployment("wild/*", "wild-global", ["wild-group"]),
            deployment("teamwild/*", "wild-team-b", ["wild-group"], team_id="team-b"),
            deployment("mixed", "mixed-team-b", ["mixed-group"], team_id="team-b"),
            deployment("mixed", "mixed-global", ["other-group"]),
            deployment("numbered", "numbered-global", [2024]),
        ],
        model_group_alias={"alias-to-internal": _TEAM_B_INTERNAL_NAME, "alias-to-global": "nova"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "role", "group", "model", "allowed"),
    [
        (None, LitellmUserRoles.INTERNAL_USER, "nova-group", "nova", True),
        (None, LitellmUserRoles.INTERNAL_USER, "nova-group", _TEAM_B_INTERNAL_NAME, False),
        (None, LitellmUserRoles.INTERNAL_USER, "nova-group", "alias-to-global", True),
        (None, LitellmUserRoles.INTERNAL_USER, "nova-group", "alias-to-internal", False),
        (None, LitellmUserRoles.INTERNAL_USER, "wild-group", "wild/gpt-5.4-nano", True),
        (None, LitellmUserRoles.INTERNAL_USER, "wild-group", "teamwild/gpt-5.4-nano", False),
        (None, LitellmUserRoles.INTERNAL_USER, "other-group", "mixed", True),
        (None, LitellmUserRoles.INTERNAL_USER, "mixed-group", "mixed", False),
        (None, LitellmUserRoles.INTERNAL_USER, "2024", "numbered", True),
        (None, LitellmUserRoles.PROXY_ADMIN, "nova-group", _TEAM_B_INTERNAL_NAME, True),
        ("team-b", LitellmUserRoles.INTERNAL_USER, "nova-group", _TEAM_B_INTERNAL_NAME, True),
        ("team-b", LitellmUserRoles.INTERNAL_USER, "nova-group", "alias-to-internal", True),
        ("team-b", LitellmUserRoles.INTERNAL_USER, "wild-group", "teamwild/gpt-5.4-nano", True),
        ("team-b", LitellmUserRoles.INTERNAL_USER, "mixed-group", "mixed", True),
    ],
)
async def test_a_key_access_group_grants_another_teams_deployment_only_to_that_team(
    team_id: str | None, role: LitellmUserRoles, group: str, model: str, allowed: bool
):
    router: Final = _router_where_team_b_shares_access_groups()
    key: Final = UserAPIKeyAuth(api_key="hashed-key", models=[group], team_id=team_id, user_role=role)

    if allowed:
        assert await can_key_call_model(model=model, llm_model_list=None, valid_token=key, llm_router=router) is True
        return
    with pytest.raises(ProxyException) as exc_info:
        await can_key_call_model(model=model, llm_model_list=None, valid_token=key, llm_router=router)
    assert exc_info.value.code == "403"
    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("role", "group", "model", "allowed"),
    [
        (LitellmUserRoles.INTERNAL_USER, "nova-group", "nova", True),
        (LitellmUserRoles.INTERNAL_USER, "nova-group", _TEAM_B_INTERNAL_NAME, False),
        (LitellmUserRoles.INTERNAL_USER, "mixed-group", "mixed", True),
        (LitellmUserRoles.PROXY_ADMIN, "nova-group", _TEAM_B_INTERNAL_NAME, True),
    ],
)
async def test_a_teamless_key_owners_access_group_grants_another_teams_deployment_only_to_admins(
    role: LitellmUserRoles, group: str, model: str, allowed: bool
):
    router: Final = _router_where_team_b_shares_access_groups()
    request: Final = Request(
        {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "query_string": b""}
    )

    async def run_common_checks() -> bool:
        return await common_checks(
            request_body={"model": model},
            team_object=None,
            user_object=LiteLLM_UserTable(user_id="key-owner", models=[group], user_role=role),
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/chat/completions",
            llm_router=router,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            valid_token=UserAPIKeyAuth(api_key="hashed-key", user_id="key-owner", models=[], user_role=role),
            request=request,
            skip_budget_checks=True,
        )

    if allowed:
        assert await run_common_checks() is True
        return
    with pytest.raises(ProxyException) as exc_info:
        await run_common_checks()
    assert exc_info.value.code == "403"


@pytest.mark.parametrize(("model", "allowed"), [("nova", True), (_TEAM_B_INTERNAL_NAME, False)])
def test_a_teamless_end_users_access_group_grants_only_deployments_no_team_owns(model: str, allowed: bool):
    router: Final = _router_where_team_b_shares_access_groups()
    end_user: Final = LiteLLM_EndUserTable(user_id="end-user", blocked=False, models=["nova-group"])
    key: Final = UserAPIKeyAuth(api_key="hashed-key", models=[])

    if allowed:
        assert can_customer_access_model(model=model, end_user_object=end_user, llm_router=router, valid_token=key)
        return
    with pytest.raises(ProxyException) as exc_info:
        can_customer_access_model(model=model, end_user_object=end_user, llm_router=router, valid_token=key)
    assert exc_info.value.code == "403"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "model", "allowed"),
    [(None, "nova", True), (None, _TEAM_B_INTERNAL_NAME, False), ("team-b", _TEAM_B_INTERNAL_NAME, True)],
)
async def test_a_managed_agents_access_group_grants_another_teams_deployment_only_to_that_team(
    team_id: str | None, model: str, allowed: bool
):
    from litellm.types.agents import AgentResponse

    agent_key: Final = UserAPIKeyAuth(api_key="hashed-key", models=[], agent_id="agent-1", team_id=team_id)
    agent_key.managed_agent_policy = AgentResponse(
        agent_id="agent-1",
        agent_name="Agent",
        agent_card_params={},
        object_permission={"object_permission_id": "grant-1", "models": ["nova-group"]},
    )

    async def run_agent_check() -> None:
        await can_agent_call_model(
            model=model,
            valid_token=agent_key,
            llm_router=_router_where_team_b_shares_access_groups(),
            prisma_client=None,
            user_api_key_cache=UserApiKeyCache(),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        )

    if allowed:
        await run_agent_check()
        return
    with pytest.raises(ProxyException) as exc_info:
        await run_agent_check()
    assert exc_info.value.code == "403"


def _router_where_a_team_and_a_global_deployment_share_generated_ids() -> litellm.Router:
    params: Final = {"model": "openai/gpt-5.4-nano", "api_key": "k"}
    return litellm.Router(
        model_list=[
            {
                "model_name": "twin",
                "litellm_params": dict(params),
                "model_info": {"team_id": "team-b", "access_groups": ["twin-team"]},
            },
            {"model_name": "twin", "litellm_params": dict(params), "model_info": {"access_groups": ["twin-global"]}},
        ]
    )


@pytest.mark.asyncio
async def test_a_teamless_key_keeps_a_global_deployment_that_shares_a_team_deployments_generated_id():
    key: Final = UserAPIKeyAuth(api_key="hashed-key", models=["twin-team", "twin-global"])

    assert (
        await can_key_call_model(
            model="twin",
            llm_model_list=None,
            valid_token=key,
            llm_router=_router_where_a_team_and_a_global_deployment_share_generated_ids(),
        )
        is True
    )


@pytest.mark.asyncio
async def test_a_teamless_users_group_keeps_a_global_deployment_that_shares_a_team_deployments_generated_id():
    request: Final = Request(
        {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "query_string": b""}
    )

    assert (
        await common_checks(
            request_body={"model": "twin"},
            team_object=None,
            user_object=LiteLLM_UserTable(user_id="key-owner", models=["twin-team"]),
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/chat/completions",
            llm_router=_router_where_a_team_and_a_global_deployment_share_generated_ids(),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            valid_token=UserAPIKeyAuth(api_key="hashed-key", user_id="key-owner", models=[]),
            request=request,
            skip_budget_checks=True,
        )
        is True
    )


def _access_window_for_team_x(*, active: bool) -> Mapping[str, object]:
    now: Final = datetime.now(timezone.utc)
    start: Final = now - timedelta(hours=1) if active else now + timedelta(hours=2)
    return {
        "start": start.strftime("%H:%M"),
        "end": (start + timedelta(hours=3 if active else 1)).strftime("%H:%M"),
        "timezone": "UTC",
        "team_ids": ["team-x"],
    }


def _router_with_a_windowed_global_deployment(
    *, global_group: str, window_active: bool, with_team_deployment: bool
) -> litellm.Router:
    params: Final = {"model": "openai/gpt-5.4-nano", "api_key": "k"}
    global_row: Final = {
        "model_name": "reserved",
        "litellm_params": dict(params),
        "model_info": {
            "id": "reserved-global",
            "access_groups": [global_group],
            "access_windows": [_access_window_for_team_x(active=window_active)],
        },
    }
    team_row: Final = {
        "model_name": "reserved",
        "litellm_params": dict(params),
        "model_info": {"id": "reserved-team-b", "team_id": "team-b", "access_groups": ["team-group"]},
    }
    return litellm.Router(model_list=[global_row, team_row] if with_team_deployment else [global_row])


@pytest.mark.asyncio
@pytest.mark.parametrize("with_team_deployment", [True, False])
async def test_a_teamless_key_is_left_to_routing_while_another_teams_window_holds_back_the_global_deployment(
    with_team_deployment: bool,
):
    router: Final = _router_with_a_windowed_global_deployment(
        global_group="team-group", window_active=True, with_team_deployment=with_team_deployment
    )

    assert (
        await can_key_call_model(
            model="reserved",
            llm_model_list=None,
            valid_token=UserAPIKeyAuth(api_key="hashed-key", models=["team-group"]),
            llm_router=router,
        )
        is True
    )


@pytest.mark.asyncio
async def test_a_teamless_keys_group_is_refused_when_an_inactive_window_sits_on_a_global_deployment_outside_it():
    router: Final = _router_with_a_windowed_global_deployment(
        global_group="other-group", window_active=False, with_team_deployment=True
    )

    with pytest.raises(ProxyException) as refused:
        await can_key_call_model(
            model="reserved",
            llm_model_list=None,
            valid_token=UserAPIKeyAuth(api_key="hashed-key", models=["team-group"]),
            llm_router=router,
        )

    assert refused.value.code == "403"


@pytest.mark.asyncio
@pytest.mark.parametrize("window_active", [True, False])
async def test_a_teamless_users_group_is_left_to_routing_while_a_window_holds_back_a_global_deployment_outside_it(
    window_active: bool,
):
    request: Final = Request(
        {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "query_string": b""}
    )

    assert (
        await common_checks(
            request_body={"model": "reserved"},
            team_object=None,
            user_object=LiteLLM_UserTable(user_id="key-owner", models=["team-group"]),
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/chat/completions",
            llm_router=_router_with_a_windowed_global_deployment(
                global_group="other-group", window_active=window_active, with_team_deployment=True
            ),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            valid_token=UserAPIKeyAuth(api_key="hashed-key", user_id="key-owner", models=[]),
            request=request,
            skip_budget_checks=True,
        )
        is True
    )


@pytest.mark.asyncio
async def test_a_teamless_key_is_left_to_routing_when_routing_finds_no_deployment_for_the_name():
    windowed_team_row: Final = {
        "model_name": "reserved",
        "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "k"},
        "model_info": {
            "id": "reserved-team-b",
            "team_id": "team-b",
            "access_groups": ["team-group"],
            "access_windows": [_access_window_for_team_x(active=True)],
        },
    }

    assert (
        await can_key_call_model(
            model="reserved",
            llm_model_list=None,
            valid_token=UserAPIKeyAuth(api_key="hashed-key", models=["team-group"]),
            llm_router=litellm.Router(model_list=[windowed_team_row]),
        )
        is True
    )


@dataclass(frozen=True, slots=True)
class _RegistryRejectingRoutingRequests:
    wrapped: RouterRegistry

    def __getattr__(self, name: str) -> object:
        return getattr(self.wrapped, name)

    def deployments(self, model_name: str, *, source: str = "group", **query: object) -> object:
        if source == "routable":
            raise litellm.BadRequestError(message="Invalid router request fields", model=model_name, llm_provider="")
        return self.wrapped.deployments(model_name, source=source, **query)


@dataclass(frozen=True, slots=True)
class _RouterRejectingRoutingRequests:
    router: litellm.Router

    def registry(self) -> _RegistryRejectingRoutingRequests:
        return _RegistryRejectingRoutingRequests(self.router.registry())


@pytest.mark.asyncio
async def test_a_teamless_key_is_left_to_routing_when_the_router_rejects_the_request_fields():
    assert (
        await can_key_call_model(
            model=_TEAM_B_INTERNAL_NAME,
            llm_model_list=None,
            valid_token=UserAPIKeyAuth(api_key="hashed-key", models=["nova-group"]),
            llm_router=_RouterRejectingRoutingRequests(_router_where_team_b_shares_access_groups()),
        )
        is True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "allowed"), [("nova", True), (_TEAM_B_INTERNAL_NAME, False)])
async def test_a_teamless_keys_access_group_ids_grant_only_deployments_no_team_owns(model: str, allowed: bool):
    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import cache_access_object, delete_cache_access_object
    from litellm.proxy.proxy_server import user_api_key_cache

    group_id: Final = f"ag-{uuid.uuid4()}"
    await cache_access_object(
        access_group_id=group_id,
        access_group_table=LiteLLM_AccessGroupTable(
            access_group_id=group_id, access_group_name=group_id, access_model_names=["nova-group"]
        ),
        user_api_key_cache=user_api_key_cache,
    )
    key: Final = UserAPIKeyAuth(api_key="hashed-key", models=["other-model"], access_group_ids=[group_id])

    async def run_key_check() -> bool:
        return await can_key_call_model(
            model=model,
            llm_model_list=None,
            valid_token=key,
            llm_router=_router_where_team_b_shares_access_groups(),
            prisma_client=MagicMock(spec=PrismaClient),
        )

    try:
        if allowed:
            assert await run_key_check() is True
            return
        with pytest.raises(ProxyException) as refused:
            await run_key_check()
        assert refused.value.code == "403"
    finally:
        await delete_cache_access_object(access_group_id=group_id, user_api_key_cache=user_api_key_cache)


# ---------------------------------------------------------------------------
# Access group cache helpers (_cache_access_object, _delete_cache_access_object)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cache_access_object():
    """Test _cache_access_object stores access group in cache with correct key."""
    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import cache_access_object

    cache = UserApiKeyCache()
    ag_id = "ag-test-123"
    ag_table = LiteLLM_AccessGroupTable(
        access_group_id=ag_id,
        access_group_name="test-group",
        access_model_names=["gpt-4"],
    )
    await cache_access_object(
        access_group_id=ag_id,
        access_group_table=ag_table,
        user_api_key_cache=cache,
    )
    cached = await cache.async_get_cache(key=AuthObject.access_group(ag_id))
    assert cached is not None
    if isinstance(cached, dict):
        assert cached.get("access_group_id") == ag_id
        assert cached.get("access_group_name") == "test-group"
    else:
        assert cached.access_group_id == ag_id
        assert cached.access_group_name == "test-group"


@pytest.mark.asyncio
async def test_delete_cache_access_object():
    """Test _delete_cache_access_object removes access group from in-memory cache."""
    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import delete_cache_access_object

    cache = UserApiKeyCache()
    ag_id = "ag-delete-test"
    ag_table = LiteLLM_AccessGroupTable(
        access_group_id=ag_id,
        access_group_name="to-delete",
    )
    await cache.async_set_cache(key=AuthObject.access_group(ag_id), value=ag_table, ttl=60)
    await delete_cache_access_object(access_group_id=ag_id, user_api_key_cache=cache)
    cached = await cache.async_get_cache(key=AuthObject.access_group(ag_id))
    assert cached is None


@pytest.mark.asyncio
async def test_delete_cache_access_object_drops_the_group_on_a_peer_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import delete_cache_access_object
    from tests.unit.redis.stores.cache_invalidation_double import Worker, channel

    handling: Final = UserApiKeyCache()
    peer: Final = UserApiKeyCache()
    key: Final = AuthObject.access_group("ag-peer")
    for cache in (handling, peer):
        await cache.async_set_cache(
            key=key, value=LiteLLM_AccessGroupTable(access_group_id="ag-peer", access_group_name="peer"), ttl=60
        )
    invalidation, fake = channel(Worker(peer))
    monkeypatch.setattr(proxy_server.proxy_config, "cache_invalidation", invalidation)

    await delete_cache_access_object(access_group_id="ag-peer", user_api_key_cache=handling)

    assert fake.published == [(key.key, None, None)]
    assert await handling.async_get_cache(key=key) is None
    assert await peer.async_get_cache(key=key) is None


# ---------------------------------------------------------------------------
# Access group resource fetchers (_get_models_from_access_groups, _get_agent_ids_from_access_groups)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "resource_field, access_group_data, expected",
    [
        (
            "access_model_names",
            {"access_group_id": "ag-1", "access_model_names": ["gpt-4", "claude-3"]},
            ["gpt-4", "claude-3"],
        ),
        (
            "access_agent_ids",
            {"access_group_id": "ag-2", "access_agent_ids": ["agent-a", "agent-b"]},
            ["agent-a", "agent-b"],
        ),
        (
            "access_model_names",
            {"access_group_id": "ag-3", "access_model_names": []},
            [],
        ),
    ],
)
@pytest.mark.asyncio
async def test_get_resources_from_access_groups(resource_field, access_group_data, expected):
    """Test _get_resources_from_access_groups returns correct resource list from access groups."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import (
        get_agent_ids_from_access_groups,
        get_models_from_access_groups,
    )

    ag_table = LiteLLM_AccessGroupTable(
        access_group_id=access_group_data["access_group_id"],
        access_group_name="test",
        access_model_names=access_group_data.get("access_model_names", []),
        access_agent_ids=access_group_data.get("access_agent_ids", []),
    )

    with patch(
        "litellm.proxy.auth.auth_checks.get_access_object",
        new_callable=AsyncMock,
        return_value=ag_table,
    ):
        if resource_field == "access_model_names":
            result = await get_models_from_access_groups(
                access_group_ids=[access_group_data["access_group_id"]],
                prisma_client=MagicMock(),
                user_api_key_cache=UserApiKeyCache(),
            )
        else:
            result = await get_agent_ids_from_access_groups(
                access_group_ids=[access_group_data["access_group_id"]],
                prisma_client=MagicMock(),
                user_api_key_cache=UserApiKeyCache(),
            )
        assert sorted(result) == sorted(expected)


@pytest.mark.asyncio
async def test_get_models_from_access_groups_empty_ids():
    """Test _get_models_from_access_groups returns empty list when access_group_ids is empty."""
    from litellm.proxy.auth.auth_checks import get_models_from_access_groups

    result = await get_models_from_access_groups(access_group_ids=[])
    assert result == []


# ---------------------------------------------------------------------------
# can_team_access_model with access_group_ids fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_can_team_access_model_via_access_group_ids():
    """Test can_team_access_model allows access when team has access_group_ids granting model access."""
    from unittest.mock import AsyncMock, patch

    from litellm.proxy.auth.auth_checks import can_team_access_model

    team_object = LiteLLM_TeamTable(
        team_id="test-team",
        models=[],
        access_group_ids=["ag-with-gpt4"],
    )

    with patch(
        "litellm.proxy.auth.auth_checks.get_models_from_access_groups",
        new_callable=AsyncMock,
        return_value=["gpt-4"],
    ):
        result = await can_team_access_model(
            model="gpt-4",
            team_object=team_object,
            llm_router=None,
            team_model_aliases=None,
        )
        assert result is True


@pytest.mark.asyncio
async def test_can_team_access_model_access_group_ids_denied():
    """Test can_team_access_model denies when neither team models nor access_group_ids grant access."""
    from unittest.mock import AsyncMock, patch

    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import can_team_access_model

    team_object = LiteLLM_TeamTable(
        team_id="test-team",
        models=["gpt-3.5-turbo"],
        access_group_ids=["ag-other"],
    )

    with patch(
        "litellm.proxy.auth.auth_checks.get_models_from_access_groups",
        new_callable=AsyncMock,
        return_value=["claude-3"],
    ):
        with pytest.raises(ProxyException):
            await can_team_access_model(
                model="gpt-4",
                team_object=team_object,
                llm_router=None,
                team_model_aliases=None,
            )


def _router_with_one_shared_name_per_team_tag() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "dup-name",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake"},
                "model_info": {"id": f"dup-name-{team_id}", "access_groups": [tag], "team_id": team_id},
            }
            for team_id, tag in (("team-x", "other-tag"), ("team-y", "my-tag"))
        ],
        model_group_alias={"dup-alias": "dup-name"},
    )


@pytest.mark.parametrize("model", ["dup-name", "dup-alias"])
@pytest.mark.asyncio
async def test_can_team_access_model_denies_alias_when_only_another_teams_deployment_has_the_tag(model: str) -> None:
    team_object: Final = LiteLLM_TeamTable(team_id="team-x", models=["my-tag"])

    with pytest.raises(ProxyException) as denied:
        await can_team_access_model(
            model=model,
            team_object=team_object,
            llm_router=_router_with_one_shared_name_per_team_tag(),
        )

    assert denied.value.type == ProxyErrorTypes.team_model_access_denied


@pytest.mark.parametrize("model", ["dup-name", "dup-alias"])
@pytest.mark.asyncio
async def test_can_team_access_model_allows_alias_when_the_teams_own_deployment_has_the_tag(model: str) -> None:
    team_object: Final = LiteLLM_TeamTable(team_id="team-y", models=["my-tag"])

    assert (
        await can_team_access_model(
            model=model,
            team_object=team_object,
            llm_router=_router_with_one_shared_name_per_team_tag(),
        )
        is True
    )


@pytest.mark.parametrize("model", ["another-teams-model", "openai/alias-to-another-teams-model"])
@pytest.mark.asyncio
async def test_can_team_access_model_denies_alias_to_another_teams_model_despite_a_wildcard_tag(model: str) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "fake"},
                "model_info": {"id": "wildcard", "access_groups": ["wildcard-tag"]},
            },
            {
                "model_name": "another-teams-model",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake"},
                "model_info": {"id": "another-teams", "access_groups": ["other-tag"], "team_id": "team-x"},
            },
        ],
        model_group_alias={"openai/alias-to-another-teams-model": "another-teams-model"},
    )

    with pytest.raises(ProxyException) as denied:
        await can_team_access_model(
            model=model,
            team_object=LiteLLM_TeamTable(team_id="team-y", models=["wildcard-tag"]),
            llm_router=router,
        )

    assert denied.value.type == ProxyErrorTypes.team_model_access_denied


# ---------------------------------------------------------------------------
# can_key_call_model with access_group_ids fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_can_key_call_model_via_access_group_ids():
    """Test can_key_call_model allows access when key has access_group_ids granting model access."""
    from unittest.mock import AsyncMock, patch

    from litellm.proxy.auth.auth_checks import can_key_call_model

    user_api_key_object = UserAPIKeyAuth(
        token="test-token",
        models=[],
        access_group_ids=["ag-with-gpt4"],
    )
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "openai/gpt-4", "api_key": "test"},
            }
        ]
    )

    with patch(
        "litellm.proxy.auth.auth_checks.get_models_from_access_groups",
        new_callable=AsyncMock,
        return_value=["gpt-4"],
    ):
        await can_key_call_model(
            model="gpt-4",
            llm_model_list=[],
            valid_token=user_api_key_object,
            llm_router=router,
        )


# ---------------------------------------------------------------------------
# _key_access_group_grants_model (key access group overriding team restriction)
# ---------------------------------------------------------------------------


def _patch_proxy_server_globals():
    """Patch proxy_server's prisma_client and user_api_key_cache to non-None mocks
    so the helper's None-guard doesn't short-circuit. The actual values don't
    matter because get_access_object is patched separately to return fixtures."""
    from unittest.mock import MagicMock, patch

    return [
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock()),
    ]


def _fake_access_group(
    access_group_id: str,
    access_model_names=None,
    assigned_team_ids=None,
    assigned_key_ids=None,
):
    from litellm.proxy._types import LiteLLM_AccessGroupTable

    return LiteLLM_AccessGroupTable(
        access_group_id=access_group_id,
        access_group_name=access_group_id,
        access_model_names=access_model_names or [],
        assigned_team_ids=assigned_team_ids or [],
        assigned_key_ids=assigned_key_ids or [],
    )


@pytest.mark.asyncio
async def test_key_access_group_grants_model_when_team_authorized():
    """Group's assigned_team_ids includes the key's team and grants the model → True.

    This is the happy path equivalent of Andres's report: admin creates an
    access group with assigned_team_ids=[team-a], grants claude-haiku-4-5,
    attaches it to a key on team-a. Override fires.
    """
    from unittest.mock import AsyncMock, patch

    from litellm.proxy.auth.auth_checks import key_access_group_grants_model

    valid_token = UserAPIKeyAuth(
        token="test-token",
        models=[],
        access_group_ids=["premium-group"],
        team_id="team-a",
    )
    team_object = LiteLLM_TeamTable(
        team_id="team-a",
        models=["mock-success"],
        access_group_ids=[],  # deliberately not synced — the access group itself authorizes
    )

    fake_ag = _fake_access_group(
        access_group_id="premium-group",
        access_model_names=["claude-haiku-4-5"],
        assigned_team_ids=["team-a"],
    )

    patches = _patch_proxy_server_globals() + [
        patch(
            "litellm.proxy.auth.auth_checks.get_access_object",
            new_callable=AsyncMock,
            return_value=fake_ag,
        ),
    ]
    for p in patches:
        p.start()
    try:
        assert (
            await key_access_group_grants_model(
                model="claude-haiku-4-5",
                valid_token=valid_token,
                team_object=team_object,
                llm_router=None,
            )
            is True
        )
    finally:
        for p in patches:
            p.stop()


@pytest.mark.asyncio
async def test_key_access_group_grants_model_when_key_directly_authorized():
    """Group's assigned_key_ids includes the key's token and grants the model → True.

    Per-key authorization path: an admin scopes a group directly to a key
    (assigned_key_ids) without listing the team.
    """
    from unittest.mock import AsyncMock, patch

    from litellm.proxy.auth.auth_checks import key_access_group_grants_model

    valid_token = UserAPIKeyAuth(
        token="test-token-hashed",
        models=[],
        access_group_ids=["per-key-group"],
        team_id="team-a",
    )
    team_object = LiteLLM_TeamTable(
        team_id="team-a",
        models=["mock-success"],
        access_group_ids=[],
    )

    fake_ag = _fake_access_group(
        access_group_id="per-key-group",
        access_model_names=["claude-haiku-4-5"],
        assigned_team_ids=[],
        assigned_key_ids=["test-token-hashed"],
    )

    patches = _patch_proxy_server_globals() + [
        patch(
            "litellm.proxy.auth.auth_checks.get_access_object",
            new_callable=AsyncMock,
            return_value=fake_ag,
        ),
    ]
    for p in patches:
        p.start()
    try:
        assert (
            await key_access_group_grants_model(
                model="claude-haiku-4-5",
                valid_token=valid_token,
                team_object=team_object,
                llm_router=None,
            )
            is True
        )
    finally:
        for p in patches:
            p.stop()


@pytest.mark.asyncio
async def test_key_access_group_grants_model_when_key_has_no_groups():
    """Key with no access_group_ids → False (early return, no DB read)."""
    from litellm.proxy.auth.auth_checks import key_access_group_grants_model

    valid_token = UserAPIKeyAuth(
        token="test-token",
        models=[],
        access_group_ids=[],
        team_id="team-a",
    )
    team_object = LiteLLM_TeamTable(
        team_id="team-a",
        models=["mock-success"],
        access_group_ids=["any-group"],
    )
    assert (
        await key_access_group_grants_model(
            model="claude-haiku-4-5",
            valid_token=valid_token,
            team_object=team_object,
            llm_router=None,
        )
        is False
    )


@pytest.mark.asyncio
async def test_key_access_group_grants_model_when_group_does_not_cover_model():
    """Group authorizes the team but does not grant the requested model → False."""
    from unittest.mock import AsyncMock, patch

    from litellm.proxy.auth.auth_checks import key_access_group_grants_model

    valid_token = UserAPIKeyAuth(
        token="test-token",
        models=[],
        access_group_ids=["basic-group"],
        team_id="team-a",
    )
    team_object = LiteLLM_TeamTable(
        team_id="team-a",
        models=["mock-success"],
        access_group_ids=[],
    )

    fake_ag = _fake_access_group(
        access_group_id="basic-group",
        access_model_names=["gpt-4o-mini"],
        assigned_team_ids=["team-a"],
    )

    patches = _patch_proxy_server_globals() + [
        patch(
            "litellm.proxy.auth.auth_checks.get_access_object",
            new_callable=AsyncMock,
            return_value=fake_ag,
        ),
    ]
    for p in patches:
        p.start()
    try:
        assert (
            await key_access_group_grants_model(
                model="claude-haiku-4-5",
                valid_token=valid_token,
                team_object=team_object,
                llm_router=None,
            )
            is False
        )
    finally:
        for p in patches:
            p.stop()


@pytest.mark.asyncio
async def test_key_access_group_grants_model_when_group_authorizes_neither():
    """
    Bypass regression test: a team member sets a foreign access group on their
    key. The group grants the requested model but its assigned_team_ids /
    assigned_key_ids do not include this caller's team or token. Override is
    denied — the team's 401 propagates.
    """
    from unittest.mock import AsyncMock, patch

    from litellm.proxy.auth.auth_checks import key_access_group_grants_model

    valid_token = UserAPIKeyAuth(
        token="team-a-token",
        models=[],
        access_group_ids=["team-b-premium"],
        team_id="team-a",
    )
    team_object = LiteLLM_TeamTable(
        team_id="team-a",
        models=["mock-success"],
        access_group_ids=[],
    )

    fake_ag = _fake_access_group(
        access_group_id="team-b-premium",
        access_model_names=["claude-opus-4-5"],
        assigned_team_ids=["team-b"],
        assigned_key_ids=["team-b-token"],
    )

    patches = _patch_proxy_server_globals() + [
        patch(
            "litellm.proxy.auth.auth_checks.get_access_object",
            new_callable=AsyncMock,
            return_value=fake_ag,
        ),
    ]
    for p in patches:
        p.start()
    try:
        assert (
            await key_access_group_grants_model(
                model="claude-opus-4-5",
                valid_token=valid_token,
                team_object=team_object,
                llm_router=None,
            )
            is False
        )
    finally:
        for p in patches:
            p.stop()


@pytest.mark.asyncio
async def test_key_access_group_grants_model_when_get_access_object_raises():
    """Group lookup failure (404, network, etc.) is treated as no authorization."""
    from unittest.mock import AsyncMock, patch

    from litellm.proxy.auth.auth_checks import key_access_group_grants_model

    valid_token = UserAPIKeyAuth(
        token="test-token",
        models=[],
        access_group_ids=["missing-group"],
        team_id="team-a",
    )
    team_object = LiteLLM_TeamTable(
        team_id="team-a",
        models=["mock-success"],
        access_group_ids=[],
    )

    patches = _patch_proxy_server_globals() + [
        patch(
            "litellm.proxy.auth.auth_checks.get_access_object",
            new_callable=AsyncMock,
            side_effect=Exception("not found"),
        ),
    ]
    for p in patches:
        p.start()
    try:
        assert (
            await key_access_group_grants_model(
                model="claude-haiku-4-5",
                valid_token=valid_token,
                team_object=team_object,
                llm_router=None,
            )
            is False
        )
    finally:
        for p in patches:
            p.stop()


@pytest.fixture
def db_success_hook() -> Iterator[AsyncMock]:
    hook: Final = AsyncMock()
    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
        MagicMock(service_logging_obj=MagicMock(async_service_success_hook=hook)),
    ):
        yield hook


async def _db_service_call_types(hook: AsyncMock) -> tuple[str, ...]:
    await asyncio.sleep(0)
    return tuple(call.kwargs["call_type"] for call in hook.await_args_list if call.kwargs["service"] == ServiceTypes.DB)


@pytest.mark.asyncio
async def test_get_user_object_cache_hit_emits_no_postgres_service_event(db_success_hook: AsyncMock) -> None:
    user_id: Final = f"cached-user-{uuid.uuid4()}"
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user(user_id), value=LiteLLM_UserTable(user_id=user_id, user_role="internal_user")
    )

    result: Final = await get_user_object(
        user_id=user_id,
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
        user_id_upsert=False,
        parent_otel_span="auth-span",
    )

    assert result is not None and result.user_id == user_id
    assert await _db_service_call_types(db_success_hook) == ()


@pytest.mark.asyncio
async def test_get_org_object_cache_hit_emits_no_postgres_service_event(db_success_hook: AsyncMock) -> None:
    org_id: Final = f"cached-org-{uuid.uuid4()}"
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.org(org_id),
        value=LiteLLM_OrganizationTable(
            organization_id=org_id, budget_id="b", models=[], created_by="t", updated_by="t"
        ),
    )

    result: Final = await get_org_object(
        org_id=org_id,
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
        parent_otel_span="auth-span",
    )

    assert result is not None and result.organization_id == org_id
    assert await _db_service_call_types(db_success_hook) == ()


@pytest.mark.asyncio
async def test_get_user_object_cache_miss_reads_the_rust_store_which_reports_its_own_db_event(
    db_success_hook: AsyncMock, rust_auth_stores: RustAuthStores
) -> None:
    user_id: Final = f"db-user-{uuid.uuid4()}"
    rust_auth_stores.user.rows = {user_id: LiteLLM_UserTable(user_id=user_id, user_role="internal_user").model_dump()}

    result: Final = await get_user_object(
        user_id=user_id,
        prisma_client=MagicMock(),
        user_api_key_cache=UserApiKeyCache(),
        user_id_upsert=False,
        parent_otel_span="auth-span",
    )

    assert result is not None and result.user_id == user_id
    assert [sign_in["user_id"] for sign_in, _ in rust_auth_stores.user.sign_ins] == [user_id]
    assert await _db_service_call_types(db_success_hook) == ()


@pytest.mark.parametrize("entry_first", [True, False])
def test_is_model_cost_zero_judges_an_alias_chain_by_the_deployment_its_entry_routes_to(
    monkeypatch: pytest.MonkeyPatch, entry_first: bool
) -> None:
    """chain-entry resolves one hop to local-free and is served by local-free's own free
    deployment, so an over-budget key is waived for it; local-free by name resolves to paid-gpt
    and stays enforced. local-free's alias is a hop the router never takes for chain-entry, and
    the per-name verdict cache must not let either name's verdict leak into the other's."""
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "local-free",
                "litellm_params": {
                    "model": "ollama/qwen3:0.6b",
                    "api_base": "http://localhost:11434",
                    "input_cost_per_token": 0,
                    "output_cost_per_token": 0,
                },
            },
            {
                "model_name": "paid-gpt",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "fake",
                    "input_cost_per_token": 3e-06,
                    "output_cost_per_token": 1.5e-05,
                },
            },
        ],
        model_group_alias={"chain-entry": "local-free", "local-free": "paid-gpt"},
    )
    expected: Final = {"chain-entry": True, "local-free": False, "paid-gpt": False}
    order: Final = (
        ("chain-entry", "local-free", "paid-gpt") if entry_first else ("local-free", "paid-gpt", "chain-entry")
    )

    verdicts: Final = {name: is_model_cost_zero(model=name, llm_router=router) for name in order}

    assert verdicts == expected
    assert {name: is_model_cost_zero(model=name, llm_router=router) for name in order} == expected


MCP_DISCOVERY_REST_ROUTES = [
    "/mcp-rest/tools/list",
    "/v1/mcp/tools",
]


@pytest.mark.parametrize("route", MCP_DISCOVERY_REST_ROUTES)
@pytest.mark.asyncio
async def test_mcp_tool_discovery_route_bypasses_team_budget(route):
    from litellm.proxy.auth.auth_checks import common_checks

    team_object = LiteLLM_TeamTable(team_id="test-team", spend=150.0, max_budget=100.0)

    result = await common_checks(
        request_body={},
        team_object=team_object,
        user_object=None,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings={},
        route=route,
        llm_router=None,
        proxy_logging_obj=AsyncMock(),
        valid_token=UserAPIKeyAuth(token="test-token", team_id="test-team"),
        request=MagicMock(),
    )

    assert result is True


@pytest.mark.parametrize("method", ["initialize", "notifications/initialized", "ping", "tools/list"])
@pytest.mark.parametrize("route", ["/mcp", "/mcp/some-server"])
@pytest.mark.asyncio
async def test_mcp_jsonrpc_zero_spend_method_bypasses_team_budget(route, method):
    from litellm.proxy.auth.auth_checks import common_checks

    team_object = LiteLLM_TeamTable(team_id="test-team", spend=150.0, max_budget=100.0)

    result = await common_checks(
        request_body={"jsonrpc": "2.0", "id": 1, "method": method, "params": {}},
        team_object=team_object,
        user_object=None,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings={},
        route=route,
        llm_router=None,
        proxy_logging_obj=AsyncMock(),
        valid_token=UserAPIKeyAuth(token="test-token", team_id="test-team"),
        request=MagicMock(),
    )

    assert result is True


@pytest.mark.parametrize(
    "route,request_body",
    [
        ("/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "add"}}),
        ("/mcp/some-server", {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "add"}}),
        ("/mcp-rest/tools/call", {"name": "add", "arguments": {}}),
        ("/mcp/tools/call", {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        ("/mcp/tools", {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "add"}}),
        ("/mcp/tools/list", {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "add"}}),
    ],
)
@pytest.mark.asyncio
async def test_mcp_tool_call_route_still_enforces_team_budget(monkeypatch, route, request_body):
    from litellm.proxy.auth.auth_checks import common_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    monkeypatch.setattr(  # test-quality-ok: the registry is a module singleton read by the budget check; no injection seam
        global_mcp_server_manager, "config_mcp_servers", {_PAID_SERVER[0]: _mcp_server(*_PAID_SERVER)}
    )

    team_object = LiteLLM_TeamTable(team_id="test-team", spend=150.0, max_budget=100.0)

    with pytest.raises(litellm.BudgetExceededError):
        await common_checks(
            request_body=request_body,
            team_object=team_object,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=route,
            llm_router=None,
            proxy_logging_obj=AsyncMock(),
            valid_token=UserAPIKeyAuth(token="test-token", team_id="test-team"),
            request=MagicMock(),
        )


@pytest.mark.parametrize(
    "route,request_body,expected",
    [
        ("/mcp-rest/tools/list", {}, True),
        ("/v1/mcp/tools", {}, True),
        ("/mcp/tools", {}, False),
        ("/mcp/tools/list", {}, False),
        ("/mcp/tools", {"method": "tools/call"}, False),
        ("/mcp/tools", {"method": "tools/list"}, True),
        ("/mcp", {"method": "initialize"}, True),
        ("/mcp", {"method": "notifications/initialized"}, True),
        ("/mcp", {"method": "ping"}, True),
        ("/mcp", {"method": "tools/list"}, True),
        ("/mcp/some-server", {"method": "tools/list"}, True),
        ("/mcp", {"method": "tools/call"}, False),
        ("/mcp/some-server", {"method": "tools/call"}, False),
        ("/mcp", {}, False),
        ("/mcp", {"method": ["tools/list"]}, False),
        ("/mcp", {"method": {"name": "ping"}}, False),
        ("/mcp-rest/tools/call", {"method": "initialize"}, False),
        ("/mcp/tools/call", {"method": "initialize"}, False),
        ("/v1/chat/completions", {"method": "initialize"}, False),
        ("/mcp-rest/other", {"method": "tools/list"}, False),
    ],
)
def test_is_mcp_discovery_request(route, request_body, expected):
    from litellm.proxy.auth.auth_checks import is_mcp_discovery_request

    assert is_mcp_discovery_request(route=route, request_body=request_body) is expected


def _mcp_server(
    server_id: str, name: str, cost_info: dict[str, object] | None, display_names: dict[str, str] | None = None
) -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name=name,
        alias=name,
        url="https://example.invalid/mcp",
        transport=MCPTransport.http,
        tool_name_to_display_name=display_names,
        mcp_info=None if cost_info is None else {"server_name": name, "mcp_server_cost_info": cost_info},
    )


_UNPRICED_SERVER = ("unpriced-id", "unpriced_tools", None)
_RENAMED_PAID_TOOL_SERVER = (
    "renamed-id",
    "renamed_tools",
    {"default_cost_per_query": 0.0, "tool_name_to_cost_per_query": {"premium": 0.5, "other_premium": 0.5}},
    {"premium": "friendly", "basic": "plain", "other_premium": "unpriced_tools-echo"},
)
_FREE_SERVER_SHOWING_A_TOOL_AS_PREMIUM = (
    "shows-id",
    "shows_tools",
    None,
    {"basic": "premium", "plain": "mcp_tool_call"},
)
_PAID_DEFAULT_FREE_RENAMED_TOOL_SERVER = (
    "paid-default-id",
    "paid_default_tools",
    {"default_cost_per_query": 0.5, "tool_name_to_cost_per_query": {"basic": 0.0}},
    {"basic": "plain"},
)
_SERVER_SHOWING_A_FREE_TOOL_AS_A_PAID_ONE = (
    "swap-id",
    "swap_tools",
    {"default_cost_per_query": 0.5, "tool_name_to_cost_per_query": {"basic": 0.0}},
    {"basic": "swap_tools-premium", "premium": "swap_tools-basic"},
)
_SERVER_SHOWING_A_PAID_TOOL_AS_A_FREE_ONES_BARE_NAME = (
    "bare-id",
    "bare_tools",
    {"default_cost_per_query": 0.5, "tool_name_to_cost_per_query": {"basic": 0.0}},
    {"basic": "friendly", "premium": "basic"},
)
_PAID_SERVER_SHOWING_A_TOOL_AS_AN_UNPRICED_SERVERS_PREFIXED_NAME = (
    "cross-id",
    "cross_tools",
    {"default_cost_per_query": 0.5},
    {"premium": "unpriced_tools-echo"},
)
_ZERO_PRICED_SERVER = ("zero-id", "zero_tools", {"default_cost_per_query": 0.0})
_PAID_SERVER = (
    "paid-id",
    "paid_tools",
    {"default_cost_per_query": 0.5, "tool_name_to_cost_per_query": {"gratis": 0.0}},
)
_FREE_DEFAULT_PAID_TOOL_SERVER = ("mixed-id", "mixed_tools", {"tool_name_to_cost_per_query": {"premium": 0.25}})


@pytest.mark.parametrize(
    "servers,route,request_body,expected",
    [
        pytest.param(
            (_UNPRICED_SERVER, _ZERO_PRICED_SERVER),
            "/mcp",
            {"method": "tools/call", "params": {"name": "unpriced_tools-echo"}},
            True,
            id="jsonrpc-call-when-no-server-charges",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _ZERO_PRICED_SERVER),
            "/mcp",
            {"method": "tools/call"},
            True,
            id="jsonrpc-call-without-a-readable-name-when-no-server-charges",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _ZERO_PRICED_SERVER),
            "/mcp-rest/tools/call",
            {"name": "echo", "server_id": "zero-id"},
            True,
            id="rest-call-when-no-server-charges",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp",
            {"method": "tools/call", "params": {"name": "unpriced_tools-echo"}},
            True,
            id="jsonrpc-call-prefixed-with-a-free-server",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp",
            {"method": "tools/call", "params": {"name": "paid_tools-echo"}},
            False,
            id="jsonrpc-call-prefixed-with-a-paid-server",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp",
            {"method": "tools/call", "params": {"name": "paid_tools-gratis"}},
            True,
            id="jsonrpc-call-to-a-zero-priced-tool-on-a-paid-server",
        ),
        pytest.param(
            (_FREE_DEFAULT_PAID_TOOL_SERVER,),
            "/mcp",
            {"method": "tools/call", "params": {"name": "mixed_tools-premium"}},
            False,
            id="jsonrpc-call-to-a-priced-tool-on-a-server-with-no-default-cost",
        ),
        pytest.param(
            (_FREE_DEFAULT_PAID_TOOL_SERVER,),
            "/mcp",
            {"method": "tools/call", "params": {"name": "mixed_tools-echo"}},
            True,
            id="jsonrpc-call-to-an-unpriced-tool-beside-a-priced-one",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp",
            {"method": "tools/call", "params": {"name": "echo"}},
            False,
            id="jsonrpc-bare-name-is-not-trusted-when-a-server-charges",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp",
            {"method": "tools/call"},
            False,
            id="jsonrpc-call-without-a-readable-name-when-a-server-charges",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp-rest/tools/call",
            {"name": "echo", "server_id": "unpriced-id"},
            True,
            id="rest-bare-name-with-a-free-server-id",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp-rest/tools/call",
            {"name": "echo", "server_id": "unpriced_tools"},
            True,
            id="rest-bare-name-with-a-free-server-name",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp-rest/tools/call",
            {"name": "echo", "server_id": "paid-id"},
            False,
            id="rest-bare-name-with-a-paid-server-id",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp-rest/tools/call",
            {"name": "unpriced_tools-echo", "server_id": "paid-id"},
            False,
            id="rest-free-prefix-with-a-paid-server-id",
        ),
        pytest.param(
            (_RENAMED_PAID_TOOL_SERVER,),
            "/mcp-rest/tools/call",
            {"name": "friendly", "server_id": "renamed-id"},
            False,
            id="rest-call-by-the-display-name-of-a-paid-tool",
        ),
        pytest.param(
            (_RENAMED_PAID_TOOL_SERVER,),
            "/mcp-rest/tools/call",
            {"name": "plain", "server_id": "renamed-id"},
            False,
            id="rest-call-by-a-display-name-stays-checked-even-when-its-tool-is-free",
        ),
        pytest.param(
            (_RENAMED_PAID_TOOL_SERVER,),
            "/mcp",
            {"method": "tools/call", "params": {"name": "plain"}},
            False,
            id="jsonrpc-call-by-a-bare-display-name-stays-checked",
        ),
        pytest.param(
            (_FREE_SERVER_SHOWING_A_TOOL_AS_PREMIUM, _RENAMED_PAID_TOOL_SERVER),
            "/mcp",
            {"method": "tools/call", "params": {"name": "premium"}},
            False,
            id="jsonrpc-call-by-a-free-display-name-that-is-a-paid-native-tool-elsewhere",
        ),
        pytest.param(
            (_FREE_SERVER_SHOWING_A_TOOL_AS_PREMIUM, _RENAMED_PAID_TOOL_SERVER),
            "/mcp",
            {"method": "tools/call", "params": {"name": "mcp_tool_call"}},
            False,
            id="jsonrpc-call-by-a-free-display-name-that-is-a-reserved-tool-name",
        ),
        pytest.param(
            (_PAID_DEFAULT_FREE_RENAMED_TOOL_SERVER,),
            "/mcp-rest/tools/call",
            {"name": "plain", "server_id": "paid-default-id"},
            False,
            id="rest-call-by-a-display-name-on-a-server-with-a-paid-default-stays-checked",
        ),
        pytest.param(
            (_SERVER_SHOWING_A_FREE_TOOL_AS_A_PAID_ONE,),
            "/mcp",
            {"method": "tools/call", "params": {"name": "swap_tools-premium"}},
            False,
            id="jsonrpc-call-by-a-display-name-that-resolves-on-to-a-paid-tool",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp-rest/tools/call",
            {"name": "mcp_tool_call", "server_id": "unpriced-id"},
            False,
            id="rest-call-of-a-reserved-tool-name-with-a-free-server-id",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp",
            {"method": "tools/call", "params": {"name": "unpriced_tools-echo"}, "mcp_servers": ["paid_tools"]},
            False,
            id="jsonrpc-call-of-a-free-servers-prefixed-name-scoped-to-a-paid-server-that-would-run-it",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp",
            {"method": "tools/call", "params": {"name": "unpriced_tools-echo"}, "mcp_servers": ["unpriced_tools"]},
            True,
            id="jsonrpc-call-scoped-to-the-free-server-that-owns-the-name",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER),
            "/mcp",
            {"method": "tools/call", "params": {"name": "unpriced_tools-echo"}, "mcp_servers": ["some-access-group"]},
            False,
            id="jsonrpc-call-scoped-to-a-name-that-is-not-one-server",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _PAID_SERVER_SHOWING_A_TOOL_AS_AN_UNPRICED_SERVERS_PREFIXED_NAME),
            "/mcp",
            {"method": "tools/call", "params": {"name": "unpriced_tools-echo"}},
            False,
            id="prefixed-name-of-a-free-server-that-another-server-shows-a-tool-under-stays-checked",
        ),
        pytest.param(
            (_SERVER_SHOWING_A_PAID_TOOL_AS_A_FREE_ONES_BARE_NAME,),
            "/mcp-rest/tools/call",
            {"name": "friendly", "server_id": "bare-id"},
            False,
            id="rest-call-on-a-server-with-display-names-stays-checked",
        ),
        pytest.param(
            (_UNPRICED_SERVER, _RENAMED_PAID_TOOL_SERVER),
            "/mcp",
            {"method": "tools/call", "params": {"name": "unpriced_tools-echo"}},
            False,
            id="jsonrpc-call-whose-free-looking-name-is-the-display-name-of-a-paid-tool",
        ),
        pytest.param(
            (_UNPRICED_SERVER,),
            "/mcp",
            {"method": "resources/read", "params": {"name": "unpriced_tools-echo"}},
            False,
            id="other-jsonrpc-methods-stay-budget-checked",
        ),
        pytest.param(
            (_UNPRICED_SERVER,),
            "/v1/chat/completions",
            {"method": "tools/call", "params": {"name": "unpriced_tools-echo"}},
            False,
            id="non-mcp-route-with-a-tool-call-shaped-body",
        ),
    ],
)
def test_request_skips_budget_checks_for_mcp_tool_calls_that_cost_nothing(
    monkeypatch, servers, route, request_body, expected
):
    from litellm.proxy.auth.auth_checks import request_skips_budget_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    monkeypatch.setattr(  # test-quality-ok: the registry is a module singleton read by the budget check; no injection seam
        global_mcp_server_manager,
        "config_mcp_servers",
        {server[0]: _mcp_server(*server) for server in servers},
    )

    assert (
        request_skips_budget_checks(route=route, model=None, llm_router=None, request_body=request_body) is expected
    ), f"{route} {request_body}"


@pytest.mark.asyncio
async def test_get_skill_names_from_access_groups_reads_cached_group_rows():
    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import cache_access_object, get_skill_names_from_access_groups
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    cache = UserApiKeyCache()
    for group_id, skills in (("group-a", ["skill-a", "shared"]), ("group-b", ["skill-b", "shared"])):
        await cache_access_object(
            access_group_id=group_id,
            access_group_table=LiteLLM_AccessGroupTable(
                access_group_id=group_id, access_group_name=group_id, access_skill_names=skills
            ),
            user_api_key_cache=cache,
        )
    untouched_prisma = MagicMock()
    untouched_prisma.db.litellm_accessgrouptable.find_unique = AsyncMock(
        side_effect=AssertionError("cache hit must not reach the DB")
    )

    assert await get_skill_names_from_access_groups(
        access_group_ids=("group-a", "group-b"),
        prisma_client=untouched_prisma,
        user_api_key_cache=cache,
        proxy_logging_obj=MagicMock(),
    ) == frozenset({"skill-a", "skill-b", "shared"})


class _GatedChannel(FakeChannel):
    """Holds every bulk broadcast until ``release`` is set; ``sent`` is set once one went out."""

    release: asyncio.Event
    sent: asyncio.Event

    def __init__(self, released: bool = False) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.sent = asyncio.Event()
        if released:
            self.release.set()

    async def broadcast_evictions(self, cache_keys: Sequence[str]) -> None:
        await self.release.wait()
        await super().broadcast_evictions(cache_keys)
        self.sent.set()


def _install_channel(monkeypatch: pytest.MonkeyPatch, handle: FakeChannel) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server.proxy_config, "cache_invalidation", CacheInvalidation(handle))


@pytest.mark.asyncio
async def test_evicting_more_keys_than_the_publisher_holds_pending_broadcasts_every_one_in_one_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle: Final = FakeChannel()
    _install_channel(monkeypatch, handle)
    hashed_tokens: Final = tuple(f"token-{index}" for index in range(1500))

    await delete_cache_key_objects(
        hashed_tokens=hashed_tokens, user_api_key_cache=UserApiKeyCache(), proxy_logging_obj=None
    )

    assert handle.bulk == [
        (*hashed_tokens, *(AuthObject.customer_app_key_resource(token).key for token in hashed_tokens))
    ]


@pytest.mark.asyncio
async def test_bulk_eviction_clears_this_worker_before_waiting_on_a_wedged_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle: Final = _GatedChannel()
    _install_channel(monkeypatch, handle)
    cache: Final = UserApiKeyCache(max_size_in_memory=2_000)
    hashed_tokens: Final = tuple(
        hashlib.sha256(f"token-{index}".encode()).hexdigest()
        for index in range(600)
    )
    for hashed_token in hashed_tokens:
        cache.set_local(AuthObject.virtual_key(hashed_token), {"token": hashed_token}, None)
    seeded: Final = tuple(
        token for token in hashed_tokens if cache.get_local(AuthObject.virtual_key(token)) is not None
    )

    eviction: Final = asyncio.create_task(
        delete_cache_key_objects(hashed_tokens=hashed_tokens, user_api_key_cache=cache, proxy_logging_obj=None)
    )
    await asyncio.sleep(0.05)
    still_cached: Final = tuple(
        token for token in seeded if cache.get_local(AuthObject.virtual_key(token)) is not None
    )
    handle.release.set()
    await eviction

    assert seeded == hashed_tokens
    assert still_cached == ()
    assert handle.bulk == [
        (*hashed_tokens, *(AuthObject.customer_app_key_resource(token).key for token in hashed_tokens))
    ]


class _AuthRedisCache:
    namespace = None

    def __init__(self, entries: dict[str, object]) -> None:
        self.entries = dict(entries)

    async def async_get_cache(self, key: str, **kwargs: object) -> object | None:
        return self.entries.get(key)

    def set_cache(self, key: str, value: object, **kwargs: object) -> None:
        self.entries[key] = value

    async def async_set_cache(self, key: str, value: object, **kwargs: object) -> None:
        self.entries[key] = value

    def delete_cache(self, key: str) -> None:
        self.entries.pop(key, None)

    async def async_delete_cache(self, key: str) -> None:
        self.entries.pop(key, None)

    async def delete_cache_keys(self, keys: Sequence[str]) -> None:
        for key in keys:
            self.entries.pop(key, None)


@pytest.mark.asyncio
async def test_bulk_eviction_clears_the_redis_copies_before_waiting_on_a_wedged_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle: Final = _GatedChannel()
    _install_channel(monkeypatch, handle)
    hashed_tokens: Final = tuple(
        hashlib.sha256(f"token-{index}".encode()).hexdigest()
        for index in range(600)
    )
    cache, redis = shared_cache(FakeAuthCache(redis={token: {"token": token} for token in hashed_tokens}))
    for hashed_token in hashed_tokens:
        cache.set_local(AuthObject.virtual_key(hashed_token), {"token": hashed_token}, None)

    eviction: Final = asyncio.create_task(
        delete_cache_key_objects(hashed_tokens=hashed_tokens, user_api_key_cache=cache, proxy_logging_obj=None)
    )
    await asyncio.sleep(0.05)
    refilled: Final = [
        token
        for token in hashed_tokens
        if await cache.async_get_cache(key=AuthObject.virtual_key(token)) is not None
    ]
    handle.release.set()
    await eviction

    assert refilled == []
    assert redis.redis == {}


class _DeleteAfterBroadcastRedisCache(_AuthRedisCache):
    def __init__(self, broadcast_sent: asyncio.Event) -> None:
        super().__init__({})
        self._broadcast_sent = broadcast_sent
        self.finished = False

    async def delete_cache_keys(self, keys: Sequence[str]) -> None:
        await self._broadcast_sent.wait()
        self.finished = True


@pytest.mark.asyncio
async def test_bulk_eviction_broadcasts_while_the_usage_cache_redis_is_wedged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle: Final = _GatedChannel(released=True)
    _install_channel(monkeypatch, handle)
    usage_redis: Final = _DeleteAfterBroadcastRedisCache(broadcast_sent=handle.sent)
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=None)
    proxy_logging_obj.internal_usage_cache = InternalUsageCache(
        dual_cache=DualCache(redis_cache=usage_redis)  # pyright: ignore[reportArgumentType]  # a dict-backed fake of the Redis layer
    )
    hashed_tokens: Final = ("token-a", "token-b")

    await delete_cache_key_objects(
        hashed_tokens=hashed_tokens, user_api_key_cache=UserApiKeyCache(), proxy_logging_obj=proxy_logging_obj
    )

    assert usage_redis.finished
    assert handle.bulk == [
        (*hashed_tokens, *(AuthObject.customer_app_key_resource(token).key for token in hashed_tokens))
    ]


@pytest.mark.parametrize("route", ("/v1/chat/completions", "/queue/chat/completions"))
def test_chat_routes_require_the_user_param_when_enforced(route: str) -> None:
    from starlette.requests import Request

    from litellm.proxy.auth.auth_checks import _enforce_user_param_check

    request: Final = Request({"type": "http", "method": "POST", "path": route})
    with pytest.raises(Exception, match="'user' param not passed"):
        _enforce_user_param_check({"enforce_user_param": True}, request, {}, route)
    _enforce_user_param_check({"enforce_user_param": True}, request, {"user": "u"}, route)


@pytest.mark.parametrize("route", ("/v1/chat/completions", "/queue/chat/completions"))
def test_spent_proxy_budget_refuses_chat_routes(monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    from litellm.proxy.auth.auth_checks import _global_proxy_budget_check

    monkeypatch.setattr(litellm, "max_budget", 0.5)
    _global_proxy_budget_check(global_proxy_spend=0.4, skip_budget_checks=False, route=route)
    with pytest.raises(litellm.BudgetExceededError):
        _global_proxy_budget_check(global_proxy_spend=1.0, skip_budget_checks=False, route=route)


@pytest.mark.parametrize(
    "authenticated_by_custom_auth, route, spend, expect_budget_error",
    [
        pytest.param(True, "/chat/completions", 15.0, True, id="custom-auth-over-budget-llm-route"),
        pytest.param(True, "/queue/chat/completions", 15.0, True, id="custom-auth-over-budget-queued-route"),
        pytest.param(True, "/chat/completions", 5.0, False, id="custom-auth-under-budget-llm-route"),
        pytest.param(True, "/key/info", 15.0, False, id="custom-auth-over-budget-management-route"),
        pytest.param(False, "/chat/completions", 15.0, False, id="virtual-key-path-checks-before-common-checks"),
    ],
)
@pytest.mark.asyncio
async def test_common_checks_enforces_key_max_budget_for_custom_auth_keys(
    authenticated_by_custom_auth: bool, route: str, spend: float, expect_budget_error: bool
) -> None:
    from litellm.proxy.auth.auth_checks import common_checks

    max_budget: Final = 10.0
    valid_token: Final = UserAPIKeyAuth(token="test-token", spend=spend, max_budget=max_budget).model_copy(
        update={"authenticated_by_custom_auth": authenticated_by_custom_auth}
    )

    async def run() -> bool:
        return await common_checks(
            request_body={},
            team_object=None,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=route,
            llm_router=None,
            proxy_logging_obj=AsyncMock(),
            valid_token=valid_token,
            request=MagicMock(),
        )

    if expect_budget_error:
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await run()
        assert (exc_info.value.current_cost, exc_info.value.max_budget) == (spend, max_budget)
    else:
        assert await run() is True
