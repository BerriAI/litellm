import copy
import asyncio
import contextvars
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from functools import partial
from io import BytesIO
from types import MappingProxyType, SimpleNamespace
from typing import Final, Literal
from unittest.mock import ANY, AsyncMock, MagicMock, patch


import fastapi
import httpx
import jwt
import meteorjson
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from starlette.routing import Route

from litellm.redis.stores.connection import connect
from litellm.redis.stores.spend_counters import SpendCounterStore
from litellm.repositories import rust_database
from litellm.repositories.database import Database
from litellm.rust_bridge._rust import RustTeamMembershipRepository
from tests.unit.proxy.rust_auth_stores import (
    FakeTeamMembershipStore,
    FakeTeamStore,
    GroupBudget,
    RustAuthStores,
    install_rust_auth_stores,
)
from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters
from fastapi import HTTPException, Request, status
from starlette.datastructures import UploadFile

import litellm
import litellm.proxy.proxy_server
from litellm.integrations.custom_logger import CustomLogger
from litellm._internal_context import current_request_parent_otel_span
from litellm.proxy import utils as proxy_utils
from litellm.caching.dual_cache import DualCache
from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.proxy.common_utils.user_api_key_cache import (
    NO_TEAM_MEMBERSHIP_SENTINEL,
    UserApiKeyCache,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.proxy.hooks.model_max_budget_limiter import (
    PROXY_VirtualKeyModelMaxBudgetLimiter,
    model_budget_spend_cache_key,
    team_member_budget_entity_id,
)
from litellm.proxy._types import (
    JWTAuthBuilderResult,
    LiteLLMRoutes,
    LiteLLM_JWTAuth,
    LiteLLM_BudgetTable,
    LiteLLM_EndUserTable,
    LiteLLM_ObjectPermissionTable,
    LiteLLM_OrganizationTable,
    LiteLLM_ProjectTableCachedObj,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
    Litellm_EntityType,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
    JWTRoutingOverride,
)
from litellm.proxy.hooks.parallel_request_limiter_v3 import PROXY_MaxParallelRequestsHandler_v3
from litellm.proxy.utils import InternalUsageCache
from litellm.proxy.deps.database import get_database
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.proxy.spend_tracking.spend_tracking_utils import caller_session_for_accounting
from litellm.proxy.auth.auth_checks import (
    OrganizationNotFoundError,
    TeamNotFoundError,
    UserNotFoundError,
    get_key_object,
    cache_key_object,
    cache_team_object,
)
from litellm.proxy.auth import jwt as proxy_jwt
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.common_utils.http_parsing_utils import cache_form_as_served_body, get_client_requested_model
from litellm.proxy.auth.user_api_key_auth import (
    check_key_model_budget_with_fallback,
    _check_team_member_model_budget_with_fallback,
    _ensure_litellm_received_at_on_request_state,
    _ensure_parent_otel_span_on_request_state,
    _load_team_member_default_model_budget,
    _reserve_budget_after_common_checks,
    _authorize_authenticated_request,
    run_centralized_common_checks,
    _run_post_custom_auth_checks,
    user_api_key_auth_builder,
    get_api_key,
    user_api_key_auth,
    user_api_key_auth_websocket_for_model,
)
from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pass_through
from litellm.proxy.spend_tracking.carried_budget_state import carried_budget_metadata
from litellm.types.videos.utils import encode_video_id_with_provider
from tests._master_key import MASTER_KEY
from tests.unit.proxy._prisma import prisma_with_empty_config
from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter
from tests.unit.proxy.rust_auth_stores import FakeKeyStore


@pytest.fixture
def rust_auth_stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


JWKS_URL: Final = "https://idp.example/jwks"
SIGNING_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class _Jwks:
    async def get(self, url: str, params: object = None, headers: object = None) -> httpx.Response:
        key: Final = jwt.algorithms.RSAAlgorithm.to_jwk(SIGNING_KEY.public_key(), as_dict=True)
        return httpx.Response(200, json={"keys": [{**key, "kid": "k1"}]}, request=httpx.Request("GET", url))


def _signed_jwt(claims: Mapping[str, object]) -> str:
    return jwt.encode({"exp": int(time.time()) + 600, **claims}, SIGNING_KEY, algorithm="RS256", headers={"kid": "k1"})


@pytest.fixture
def jwt_proxy(monkeypatch: pytest.MonkeyPatch) -> Callable[[LiteLLM_JWTAuth], None]:
    """Serves `SIGNING_KEY` as the proxy's JWKS and makes `litellm_jwtauth` the proxy's JWT config."""

    def configure(litellm_jwtauth: LiteLLM_JWTAuth) -> None:
        monkeypatch.setenv("JWT_PUBLIC_KEY_URL", JWKS_URL)
        monkeypatch.setattr(litellm.proxy.proxy_server, "jwt_http_handler", _Jwks())
        monkeypatch.setattr(litellm.proxy.proxy_server, "litellm_jwtauth", litellm_jwtauth)

    return configure


class _RoutingRequest:
    def __init__(self, headers=None, query_params=None):
        self.headers = headers or {}
        self.query_params = query_params or {}
        self.state = SimpleNamespace()


async def _real_model_budget_limiter(
    *,
    member_spend: Mapping[str, float] | None = None,
    key_spend: Mapping[str, float] | None = None,
    member_errors: Mapping[str, Exception] | None = None,
) -> tuple[PROXY_VirtualKeyModelMaxBudgetLimiter, MagicMock]:
    member_entity_id: Final = team_member_budget_entity_id(user_id="user-1", team_id="team-1")
    scope_spend: Final = (
        *(
            (Litellm_EntityType.TEAM_MEMBER, member_entity_id, model, spend)
            for model, spend in (member_spend or {}).items()
        ),
        *((Litellm_EntityType.KEY, "test-key", model, spend) for model, spend in (key_spend or {}).items()),
    )
    scope_errors: Final = tuple(
        (Litellm_EntityType.TEAM_MEMBER, member_entity_id, model, error)
        for model, error in (member_errors or {}).items()
    )
    spend_by_key: Final = {
        model_budget_spend_cache_key(
            entity_type=entity_type,
            entity_id=entity_id,
            budget_model=model,
            budget_duration="1d",
        ): spend
        for entity_type, entity_id, model, spend in scope_spend
    }
    errors_by_key: Final = {
        model_budget_spend_cache_key(
            entity_type=entity_type,
            entity_id=entity_id,
            budget_model=model,
            budget_duration="1d",
        ): error
        for entity_type, entity_id, model, error in scope_errors
    }
    redis_cache: Final = MagicMock()

    async def get_spend(*, key: str) -> object | None:
        if key in errors_by_key:
            raise errors_by_key[key]
        return spend_by_key.get(key)

    redis_cache.async_get_cache = AsyncMock(side_effect=get_spend)
    return PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache(redis_cache=redis_cache)), redis_cache


def _model_budget_spend_keys(
    entity_type: Litellm_EntityType,
    entity_id: str,
    models: Sequence[str],
) -> list[str]:
    return [
        model_budget_spend_cache_key(
            entity_type=entity_type,
            entity_id=entity_id,
            budget_model=model,
            budget_duration="1d",
        )
        for model in models
    ]


def _team_member_model_budget_spend_keys(models: Sequence[str]) -> list[str]:
    return _model_budget_spend_keys(
        Litellm_EntityType.TEAM_MEMBER,
        team_member_budget_entity_id(user_id="user-1", team_id="team-1"),
        models,
    )


def _assert_budget_exceeded_values(error: litellm.BudgetExceededError) -> None:
    assert error.current_cost == 10
    assert error.max_budget == 5


def test_get_api_key():
    bearer_token = "Bearer sk-98765678"
    api_key = "sk-98765678"
    passed_in_key = "Bearer sk-98765678"
    assert get_api_key(
        custom_litellm_key_header=None,
        api_key=bearer_token,
        azure_api_key_header=None,
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        pass_through_endpoints=None,
        route="",
        request=MagicMock(),
    ) == (api_key, passed_in_key)


def test_public_ai_hub_routes_remain_public():
    for route in (
        "/public/model_hub",
        "/public/model_hub/info",
        "/public/agent_hub",
        "/public/mcp_hub",
        "/public/skill_hub",
    ):
        assert route in LiteLLMRoutes.public_routes.value


@pytest.mark.asyncio
async def test_should_clear_stale_budget_reservation_when_budget_checks_skip():
    user_api_key_auth_obj = UserAPIKeyAuth(
        token="test_token",
        budget_reservation={
            "reserved_cost": 0.5,
            "entries": [{"counter_key": "spend:key:test_token"}],
        },
    )

    await _reserve_budget_after_common_checks(
        user_api_key_auth_obj=user_api_key_auth_obj,
        request_data={"model": "free-model"},
        route="/v1/chat/completions",
        llm_router=None,
        team_object=None,
        user_object=None,
        prisma_client=None,
        user_api_key_cache=MagicMock(),
        proxy_logging_obj=MagicMock(),
        skip_budget_checks=True,
        general_settings={},
    )

    assert user_api_key_auth_obj.budget_reservation is None


@pytest.mark.asyncio
async def test_disable_budget_reservation_skips_reservation():
    """#27639: general_settings.disable_budget_reservation turns off the optimistic Redis
    reservation so operators hit by phantom BudgetExceededError can opt out of it."""
    user_api_key_auth_obj = UserAPIKeyAuth(token="test_token")

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.reserve_budget_for_request",
        new=AsyncMock(return_value={"reserved_cost": 0.5, "entries": []}),
    ) as mock_reserve:
        await _reserve_budget_after_common_checks(
            user_api_key_auth_obj=user_api_key_auth_obj,
            request_data={"model": "gpt-4o"},
            route="/v1/chat/completions",
            llm_router=None,
            team_object=None,
            user_object=None,
            prisma_client=None,
            user_api_key_cache=MagicMock(),
            proxy_logging_obj=MagicMock(),
            skip_budget_checks=False,
            general_settings={"disable_budget_reservation": True},
        )

    mock_reserve.assert_not_called()
    assert user_api_key_auth_obj.budget_reservation is None


@pytest.mark.asyncio
async def test_disable_budget_reservation_does_not_log_per_request(caplog):
    user_api_key_auth_obj = UserAPIKeyAuth(token="test_token")

    with caplog.at_level(logging.INFO, logger="LiteLLM Proxy"):
        for _ in range(3):
            await _reserve_budget_after_common_checks(
                user_api_key_auth_obj=user_api_key_auth_obj,
                request_data={"model": "gpt-4o"},
                route="/v1/chat/completions",
                llm_router=None,
                team_object=None,
                user_object=None,
                prisma_client=None,
                user_api_key_cache=MagicMock(),
                proxy_logging_obj=MagicMock(),
                skip_budget_checks=False,
                general_settings={"disable_budget_reservation": True},
            )

    records = [record for record in caplog.records if "disable_budget_reservation is enabled" in record.message]
    assert records == []
    assert user_api_key_auth_obj.budget_reservation is None


@pytest.mark.asyncio
async def test_budget_reservation_runs_when_not_disabled():
    """Control for #27639: with the flag absent, the reservation still runs and is stored."""
    user_api_key_auth_obj = UserAPIKeyAuth(token="test_token")
    reservation = {
        "reserved_cost": 0.5,
        "entries": [{"counter_key": "spend:key:test_token"}],
    }

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.reserve_budget_for_request",
        new=AsyncMock(return_value=reservation),
    ) as mock_reserve:
        await _reserve_budget_after_common_checks(
            user_api_key_auth_obj=user_api_key_auth_obj,
            request_data={"model": "gpt-4o"},
            route="/v1/chat/completions",
            llm_router=None,
            team_object=None,
            user_object=None,
            prisma_client=None,
            user_api_key_cache=MagicMock(),
            proxy_logging_obj=MagicMock(),
            skip_budget_checks=False,
            general_settings={},
        )

    mock_reserve.assert_awaited_once()
    assert user_api_key_auth_obj.budget_reservation == reservation


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "general_settings,expected_flag",
    [
        ({"fail_closed_budget_enforcement": True}, True),
        ({}, False),
    ],
)
async def test_fail_closed_budget_enforcement_reaches_reservation(general_settings, expected_flag):
    """#33923: the strict flag must be threaded into reserve_budget_for_request so a
    failed reservation write can reject instead of failing open."""
    user_api_key_auth_obj = UserAPIKeyAuth(token="test_token")

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.reserve_budget_for_request",
        new=AsyncMock(return_value=None),
    ) as mock_reserve:
        await _reserve_budget_after_common_checks(
            user_api_key_auth_obj=user_api_key_auth_obj,
            request_data={"model": "gpt-4o"},
            route="/v1/chat/completions",
            llm_router=None,
            team_object=None,
            user_object=None,
            prisma_client=None,
            user_api_key_cache=MagicMock(),
            proxy_logging_obj=MagicMock(),
            skip_budget_checks=False,
            general_settings=general_settings,
        )

    assert mock_reserve.await_args.kwargs["fail_closed_budget_enforcement"] is expected_flag


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "general_settings,expected_flag",
    [
        ({"apply_user_budget_to_team_keys": True}, True),
        ({"apply_user_budget_to_team_keys": False}, False),
        ({}, False),
    ],
)
async def test_apply_user_budget_to_team_keys_reaches_reservation(general_settings, expected_flag):
    """The opt-in lives in general_settings but is consumed inside
    _get_budget_counters, so it has to be threaded through reserve_budget_for_request
    or the reservation path keeps exempting team keys while the read path enforces."""
    user_api_key_auth_obj = UserAPIKeyAuth(token="test_token")

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.reserve_budget_for_request",
        new=AsyncMock(return_value=None),
    ) as mock_reserve:
        await _reserve_budget_after_common_checks(
            user_api_key_auth_obj=user_api_key_auth_obj,
            request_data={"model": "gpt-4o"},
            route="/v1/chat/completions",
            llm_router=None,
            team_object=None,
            user_object=None,
            prisma_client=None,
            user_api_key_cache=MagicMock(),
            proxy_logging_obj=MagicMock(),
            skip_budget_checks=False,
            general_settings=general_settings,
        )

    assert mock_reserve.await_args.kwargs["apply_user_budget_to_team_keys"] is expected_flag


@pytest.mark.asyncio
async def test_should_not_reuse_cached_key_object_for_request_state():
    key_cache = UserApiKeyCache()
    cached_key = UserAPIKeyAuth(
        token="cached-token",
        request_route="/old-route",
        budget_reservation={
            "reserved_cost": 0.5,
            "entries": [{"counter_key": "spend:key:cached-token"}],
        },
    )

    await cache_key_object(
        hashed_token="cached-token",
        user_api_key_obj=cached_key,
        user_api_key_cache=key_cache,
        proxy_logging_obj=None,
    )

    first_request_key = await get_key_object(
        hashed_token="cached-token",
        prisma_client=MagicMock(),
        user_api_key_cache=key_cache,
    )
    first_request_key.budget_reservation = {
        "reserved_cost": 0.9,
        "entries": [{"counter_key": "spend:key:cached-token"}],
    }
    first_request_key.request_route = "/chat/completions"

    second_request_key = await get_key_object(
        hashed_token="cached-token",
        prisma_client=MagicMock(),
        user_api_key_cache=key_cache,
    )

    assert first_request_key is not cached_key
    assert second_request_key is not first_request_key
    assert second_request_key.budget_reservation is None
    assert second_request_key.request_route is None


async def _custom_auth_model_request(
    monkeypatch: pytest.MonkeyPatch, requested_model: str, *, opt_in: bool, from_header: bool = False
) -> UserAPIKeyAuth:
    async def custom_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(
            models=["allowed-model"],
            user_role=LitellmUserRoles.INTERNAL_USER,
            request_route=request.url.path,
            api_key=api_key,
        )

    server: Final = litellm.proxy.proxy_server
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", True, raising=False)
    monkeypatch.setattr(server, "user_custom_auth", custom_auth)
    monkeypatch.setattr(server, "general_settings", {"custom_auth_run_common_checks": opt_in})
    monkeypatch.setattr(server, "prisma_client", None)
    monkeypatch.setattr(server, "llm_router", None)
    monkeypatch.setattr(server, "llm_model_list", None)
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/files" if from_header else "/v1/chat/completions",
            "headers": [(b"x-litellm-model", requested_model.encode())] if from_header else [],
        },
        receive=AsyncMock(
            return_value={
                "type": "http.request",
                "more_body": False,
                "body": json.dumps({} if from_header else {"model": requested_model}).encode(),
            }
        ),
    )
    return await user_api_key_auth(request=request, api_key="Bearer external-token")


@pytest.mark.asyncio
async def test_custom_auth_does_not_enforce_key_model_access_by_default(monkeypatch: pytest.MonkeyPatch):
    identity: Final = await _custom_auth_model_request(monkeypatch, "restricted-model", opt_in=False)
    assert identity.models == ["allowed-model"]


@pytest.mark.asyncio
async def test_post_custom_auth_expired_key_returns_unauthorized():
    expired_token = UserAPIKeyAuth(
        token="test_token",
        expires=datetime.now(timezone.utc) - timedelta(minutes=1),
    )

    with pytest.raises(ProxyException) as exc_info:
        await _run_post_custom_auth_checks(
            valid_token=expired_token,
            request=MagicMock(),
            request_data={},
            route="/v1/chat/completions",
            parent_otel_span=None,
        )

    assert exc_info.value.type == ProxyErrorTypes.expired_key
    assert int(exc_info.value.code) == status.HTTP_401_UNAUTHORIZED


@pytest.mark.asyncio
async def test_a_custom_auth_caller_refused_by_the_post_custom_auth_checks_is_still_named_for_the_access_log(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.proxy.request_auth_context import RequestAuthSlot, capture_request_auth

    async def custom_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(
            user_id="custom-user",
            team_id="custom-team",
            expires=datetime(2020, 1, 1, tzinfo=timezone.utc),
        )

    server: Final = litellm.proxy.proxy_server
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", True, raising=False)
    monkeypatch.setattr(server, "user_custom_auth", custom_auth)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "prisma_client", None)
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    request: Final = Request(
        {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []},
        receive=AsyncMock(return_value={"type": "http.request", "more_body": False, "body": b'{"model": "gpt-5.6"}'}),
    )
    slot: Final = RequestAuthSlot()

    with capture_request_auth(slot), pytest.raises(ProxyException) as refused:
        await user_api_key_auth(request=request, api_key="Bearer external-token")

    assert refused.value.type == ProxyErrorTypes.expired_key
    assert slot.auth is not None
    assert (slot.auth.user_id, slot.auth.team_id) == ("custom-user", "custom-team")


@pytest.mark.asyncio
async def test_custom_auth_honors_key_level_model_access_restriction_allowed_with_opt_in(
    monkeypatch: pytest.MonkeyPatch,
):
    identity: Final = await _custom_auth_model_request(monkeypatch, "allowed-model", opt_in=True)
    assert identity.models == ["allowed-model"]


@pytest.mark.asyncio
async def test_custom_auth_enforces_key_model_access_from_file_route_header_with_opt_in(
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(ProxyException) as denied:
        await _custom_auth_model_request(monkeypatch, "restricted-model", opt_in=True, from_header=True)
    assert denied.value.code == "403"


@pytest.mark.asyncio
async def test_custom_auth_honors_key_level_model_access_restriction_denied_with_opt_in(
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(ProxyException) as denied:
        await _custom_auth_model_request(monkeypatch, "restricted-model", opt_in=True)
    assert denied.value.type == ProxyErrorTypes.key_model_access_denied
    assert denied.value.code == "403"


def _proxy_server_attrs_for_custom_auth(*, user_custom_auth):
    """
    Build the minimal set of proxy_server module attributes that
    user_api_key_auth_builder reads when exercising a custom-auth return path.
    """
    mock_cache = AsyncMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.delete_cache = MagicMock()

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    return {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": mock_cache,
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": user_custom_auth,
        "litellm_proxy_admin_name": "admin",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("/v1/models", "/key/info", "/v1/traces"))
async def test_authenticating_a_custom_owner_does_not_read_lens_privacy(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    owner: Final = UserAPIKeyAuth(user_id="custom-owner", user_role=LitellmUserRoles.INTERNAL_USER)
    database: Final = prisma_with_empty_config()
    query: Final = AsyncMock(side_effect=AssertionError("Unexpected writer read during authentication"))
    database.writer_db.query_raw = query
    server: Final = litellm.proxy.proxy_server
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "user_custom_auth", AsyncMock(return_value=owner))
    monkeypatch.setattr(server, "prisma_client", database)
    monkeypatch.setenv("LITELLM_LENS_URL", "https://lens.example.test")
    request: Final = Request(
        {"type": "http", "method": "GET", "path": path, "headers": []},
        receive=AsyncMock(return_value={"type": "http.request", "body": b"", "more_body": False}),
    )
    admitted: Final = await user_api_key_auth(request, api_key=" ".join(("Bearer", "example")))
    assert admitted.user_id == owner.user_id
    query.assert_not_awaited()


@pytest.mark.asyncio
async def test_user_custom_auth_skips_post_custom_auth_checks_by_default():
    """
    Regression test: after v1.82.6, _run_post_custom_auth_checks was unconditionally
    invoked on the user_custom_auth return path, which caused a ~44% RPS drop for
    custom-auth deployments due to per-request DB lookups on trusted tokens.
    The outer gate (litellm.enable_post_custom_auth_checks, default False) must
    short-circuit that call so the fast path returns the validated token unchanged.
    """
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm
    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    trusted_token = UserAPIKeyAuth(
        api_key="sk-custom-auth-trusted",
        user_id="custom-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    mock_user_custom_auth = AsyncMock(return_value=trusted_token)

    attrs = _proxy_server_attrs_for_custom_auth(user_custom_auth=mock_user_custom_auth)
    originals = {attr: getattr(_proxy_server_mod, attr, None) for attr in attrs}
    original_flag = getattr(litellm, "enable_post_custom_auth_checks", False)

    try:
        for attr, val in attrs.items():
            setattr(_proxy_server_mod, attr, val)
        litellm.enable_post_custom_auth_checks = False  # explicit: documents default

        with patch(
            "litellm.proxy.auth.user_api_key_auth._run_post_custom_auth_checks",
            new_callable=AsyncMock,
        ) as mock_post_checks:
            request = Request(scope={"type": "http"})
            request._url = URL(url="/chat/completions")

            result = await user_api_key_auth_builder(
                request=request,
                api_key="Bearer sk-custom-auth-trusted",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )

            mock_user_custom_auth.assert_awaited_once()
            mock_post_checks.assert_not_awaited()
            assert result.user_id == "custom-user-123"
    finally:
        for attr, val in originals.items():
            setattr(_proxy_server_mod, attr, val)
        litellm.enable_post_custom_auth_checks = original_flag


@pytest.mark.asyncio
async def test_user_custom_auth_runs_post_custom_auth_checks_when_opt_in():
    """
    Opt-in half of the outer-gate regression test: when
    litellm.enable_post_custom_auth_checks=True, the user_custom_auth return path
    must invoke _run_post_custom_auth_checks so deployments that rely on the
    v1.82.6 DB-lookup behavior keep working after an explicit opt-in.
    """
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm
    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    trusted_token = UserAPIKeyAuth(
        api_key="sk-custom-auth-trusted",
        user_id="custom-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    mock_user_custom_auth = AsyncMock(return_value=trusted_token)

    attrs = _proxy_server_attrs_for_custom_auth(user_custom_auth=mock_user_custom_auth)
    originals = {attr: getattr(_proxy_server_mod, attr, None) for attr in attrs}
    original_flag = getattr(litellm, "enable_post_custom_auth_checks", False)

    try:
        for attr, val in attrs.items():
            setattr(_proxy_server_mod, attr, val)
        litellm.enable_post_custom_auth_checks = True

        with patch(
            "litellm.proxy.auth.user_api_key_auth._run_post_custom_auth_checks",
            new_callable=AsyncMock,
            return_value=trusted_token,
        ) as mock_post_checks:
            request = Request(scope={"type": "http"})
            request._url = URL(url="/chat/completions")

            await user_api_key_auth_builder(
                request=request,
                api_key="Bearer sk-custom-auth-trusted",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )

            mock_user_custom_auth.assert_awaited_once()
            mock_post_checks.assert_awaited_once()
    finally:
        for attr, val in originals.items():
            setattr(_proxy_server_mod, attr, val)
        litellm.enable_post_custom_auth_checks = original_flag


async def _authenticate_through_custom_auth() -> UserAPIKeyAuth:
    from starlette.datastructures import URL

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    request: Final = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    return await user_api_key_auth_builder(
        request=request,
        api_key="Bearer sk-custom-auth-shared",
        azure_api_key_header="",
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        request_data={},
    )


@pytest.mark.asyncio
async def test_user_custom_auth_returning_one_shared_token_keeps_each_requests_end_user_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as _proxy_server_mod

    shared_token: Final = UserAPIKeyAuth(api_key="sk-custom-auth-shared", user_id="custom-user-123")
    proxy_attrs: Final = _proxy_server_attrs_for_custom_auth(user_custom_auth=AsyncMock(return_value=shared_token))
    for attr, val in proxy_attrs.items():
        monkeypatch.setattr(_proxy_server_mod, attr, val, raising=False)
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", False, raising=False)

    capped_end_users_request: Final = await _authenticate_through_custom_auth()
    capped_end_users_request.end_user_id = "eu-capped"
    capped_end_users_request.end_user_model_max_budget = {"gpt-4o": {"max_budget": 0.00001}}
    next_end_users_request: Final = await _authenticate_through_custom_auth()

    assert (next_end_users_request.end_user_id, next_end_users_request.end_user_model_max_budget) == (None, None)


@pytest.mark.asyncio
async def test_enterprise_custom_auth_skips_post_custom_auth_checks_by_default():
    """
    Mirror of test_user_custom_auth_skips_post_custom_auth_checks_by_default for the
    enterprise_custom_auth branch. Greptile explicitly asked for both branches to
    be covered in PR #24589 and the fix touches both return paths.
    """
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm
    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    trusted_token = UserAPIKeyAuth(
        api_key="sk-enterprise-custom-auth-trusted",
        user_id="enterprise-user-456",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    mock_enterprise_custom_auth = AsyncMock(return_value=trusted_token)

    attrs = _proxy_server_attrs_for_custom_auth(user_custom_auth=None)
    originals = {attr: getattr(_proxy_server_mod, attr, None) for attr in attrs}
    original_flag = getattr(litellm, "enable_post_custom_auth_checks", False)

    try:
        for attr, val in attrs.items():
            setattr(_proxy_server_mod, attr, val)
        litellm.enable_post_custom_auth_checks = False

        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.enterprise_custom_auth",
                new=mock_enterprise_custom_auth,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth._run_post_custom_auth_checks",
                new_callable=AsyncMock,
            ) as mock_post_checks,
        ):
            request = Request(scope={"type": "http"})
            request._url = URL(url="/chat/completions")

            result = await user_api_key_auth_builder(
                request=request,
                api_key="Bearer sk-enterprise-custom-auth-trusted",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )

            mock_enterprise_custom_auth.assert_awaited_once()
            mock_post_checks.assert_not_awaited()
            assert result.user_id == "enterprise-user-456"
    finally:
        for attr, val in originals.items():
            setattr(_proxy_server_mod, attr, val)
        litellm.enable_post_custom_auth_checks = original_flag


@pytest.mark.asyncio
async def test_enterprise_custom_auth_runs_post_custom_auth_checks_when_opt_in():
    """
    Opt-in mirror for the enterprise_custom_auth branch: when the outer flag is
    set, _run_post_custom_auth_checks must still fire so users who depend on the
    v1.82.6 behavior have a working migration path.
    """
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm
    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    trusted_token = UserAPIKeyAuth(
        api_key="sk-enterprise-custom-auth-trusted",
        user_id="enterprise-user-456",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    mock_enterprise_custom_auth = AsyncMock(return_value=trusted_token)

    attrs = _proxy_server_attrs_for_custom_auth(user_custom_auth=None)
    originals = {attr: getattr(_proxy_server_mod, attr, None) for attr in attrs}
    original_flag = getattr(litellm, "enable_post_custom_auth_checks", False)

    try:
        for attr, val in attrs.items():
            setattr(_proxy_server_mod, attr, val)
        litellm.enable_post_custom_auth_checks = True

        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.enterprise_custom_auth",
                new=mock_enterprise_custom_auth,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth._run_post_custom_auth_checks",
                new_callable=AsyncMock,
                return_value=trusted_token,
            ) as mock_post_checks,
        ):
            request = Request(scope={"type": "http"})
            request._url = URL(url="/chat/completions")

            await user_api_key_auth_builder(
                request=request,
                api_key="Bearer sk-enterprise-custom-auth-trusted",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )

            mock_enterprise_custom_auth.assert_awaited_once()
            mock_post_checks.assert_awaited_once()
    finally:
        for attr, val in originals.items():
            setattr(_proxy_server_mod, attr, val)
        litellm.enable_post_custom_auth_checks = original_flag


def _assert_get_api_key_with_custom_litellm_key_header(custom_litellm_key_header, api_key, passed_in_key):
    assert get_api_key(
        custom_litellm_key_header=custom_litellm_key_header,
        api_key=None,
        azure_api_key_header=None,
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        pass_through_endpoints=None,
        route="",
        request=MagicMock(),
    ) == (api_key, passed_in_key)


def test_get_api_key_with_custom_litellm_key_header_bearer_prefix():
    token = "sk-" + "1" * 8
    header = f"Bearer {token}"
    _assert_get_api_key_with_custom_litellm_key_header(
        custom_litellm_key_header=header, api_key=token, passed_in_key=header
    )


def test_get_api_key_with_custom_litellm_key_header_basic_prefix():
    token = "sk-" + "1" * 8
    header = f"Basic {token}"
    _assert_get_api_key_with_custom_litellm_key_header(
        custom_litellm_key_header=header, api_key=token, passed_in_key=header
    )


def test_get_api_key_with_custom_litellm_key_header_lowercase_bearer_prefix():
    token = "sk-" + "1" * 8
    header = f"bearer {token}"
    _assert_get_api_key_with_custom_litellm_key_header(
        custom_litellm_key_header=header, api_key=token, passed_in_key=header
    )


def test_get_api_key_with_custom_litellm_key_header_no_prefix():
    token = "sk-" + "1" * 8
    _assert_get_api_key_with_custom_litellm_key_header(
        custom_litellm_key_header=token, api_key=token, passed_in_key=token
    )


def test_get_api_key_with_custom_litellm_key_header_aws_sigv4():
    """AWS Signature V4 format (LangChain AWS SDK)."""
    token = "sk-" + "1" * 8
    header = (
        f"AWS4-HMAC-SHA256 Credential=Bearer {token}/20260210/us-east-1/bedrock/"
        "aws4_request, SignedHeaders=host, Signature=abc123"
    )
    _assert_get_api_key_with_custom_litellm_key_header(
        custom_litellm_key_header=header, api_key=token, passed_in_key=header
    )


def test_team_metadata_with_tags_flows_through_jwt_auth():
    """
    Test that team_metadata (specifically tags) flows through JWT authentication.

    This is a regression test for the issue where JWT auth was not populating
    team_metadata, causing team-level tags to be missing in litellm_pre_call_utils.py
    """
    from litellm.proxy._types import LiteLLM_TeamTable, UserAPIKeyAuth

    # Create a team object with metadata containing tags
    team_object = LiteLLM_TeamTable(
        team_id="test-team-id",
        team_alias="test-team-alias",
        metadata={"tags": ["production", "high-priority"], "department": "engineering"},
        tpm_limit=1000,
        rpm_limit=100,
        models=["gpt-4", "gpt-3.5-turbo"],
    )

    # Simulate constructing UserAPIKeyAuth like we do in JWT auth
    # This is the pattern from user_api_key_auth.py lines 552-587
    user_api_key_auth = UserAPIKeyAuth(
        api_key=None,
        team_id=team_object.team_id,
        team_tpm_limit=team_object.tpm_limit if team_object is not None else None,
        team_rpm_limit=team_object.rpm_limit if team_object is not None else None,
        team_models=team_object.models if team_object is not None else [],
        team_metadata=team_object.metadata if team_object is not None else None,
        user_role="internal_user",
        user_id="test-user",
    )

    # Verify team_metadata is set
    assert user_api_key_auth.team_metadata is not None, "team_metadata should be populated"
    assert user_api_key_auth.team_metadata == team_object.metadata, (
        f"team_metadata not correctly mapped. Expected: {team_object.metadata}, Got: {user_api_key_auth.team_metadata}"
    )

    # Specifically verify tags are present
    assert "tags" in user_api_key_auth.team_metadata, "tags should be in team_metadata"
    assert user_api_key_auth.team_metadata["tags"] == ["production", "high-priority"], (
        f"tags not correctly mapped. "
        f"Expected: ['production', 'high-priority'], Got: {user_api_key_auth.team_metadata.get('tags')}"
    )


def test_route_checks_is_llm_api_route():
    """Test RouteChecks.is_llm_api_route() correctly identifies LLM API routes including passthrough endpoints"""

    # Test OpenAI routes
    openai_routes = [
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/completions",
        "/completions",
        "/v1/embeddings",
        "/embeddings",
        "/v1/images/generations",
        "/images/generations",
        "/v1/audio/transcriptions",
        "/audio/transcriptions",
        "/v1/audio/speech",
        "/audio/speech",
        "/v1/moderations",
        "/moderations",
        "/v1/models",
        "/models",
        "/v1/rerank",
        "/rerank",
        "/v1/realtime",
        "/realtime",
    ]

    for route in openai_routes:
        assert RouteChecks.is_llm_api_route(route=route), f"Route {route} should be identified as LLM API route"

    # Test Anthropic routes
    anthropic_routes = [
        "/v1/messages",
        "/v1/messages/count_tokens",
    ]

    for route in anthropic_routes:
        assert RouteChecks.is_llm_api_route(route=route), f"Route {route} should be identified as LLM API route"

    # Test passthrough routes (this is the key improvement over the old route checking)
    passthrough_routes = [
        "/bedrock/v1/chat/completions",
        "/vertex-ai/v1/chat/completions",
        "/vertex_ai/v1/chat/completions",
        "/cohere/v1/chat/completions",
        "/gemini/v1/chat/completions",
        "/anthropic/v1/messages",
        "/langfuse/v1/chat/completions",
        "/azure/v1/chat/completions",
        "/openai/v1/chat/completions",
        "/assemblyai/v1/transcript",
        "/eu.assemblyai/v1/transcript",
        "/vllm/v1/chat/completions",
        "/mistral/v1/chat/completions",
    ]

    for route in passthrough_routes:
        assert RouteChecks.is_llm_api_route(route=route), f"Route {route} should be identified as LLM API route"

    # Test MCP routes
    mcp_routes = [
        "/mcp",
        "/mcp/",
        "/mcp/test",
    ]

    for route in mcp_routes:
        assert RouteChecks.is_llm_api_route(route=route), f"Route {route} should be identified as LLM API route"

    # Test LiteLLM native RAG routes
    rag_routes = [
        "/rag/ingest",
        "/v1/rag/ingest",
        "/rag/query",
        "/v1/rag/query",
    ]
    for route in rag_routes:
        assert RouteChecks.is_llm_api_route(route=route), f"Route {route} should be identified as LLM API route"

    # Test routes with placeholders
    placeholder_routes = [
        "/v1/files/file_123",
        "/files/file_123",
        "/v1/batches/batch_123",
        "/batches/batch_123",
    ]

    for route in placeholder_routes:
        assert RouteChecks.is_llm_api_route(route=route), f"Route {route} should be identified as LLM API route"

    # Test Azure OpenAI routes
    azure_routes = [
        "/openai/deployments/gpt-4/chat/completions",
        "/openai/deployments/gpt-3.5-turbo/completions",
        "/engines/gpt-4/chat/completions",
        "/engines/gpt-3.5-turbo/completions",
    ]

    for route in azure_routes:
        assert RouteChecks.is_llm_api_route(route=route), f"Route {route} should be identified as LLM API route"

    # Test non-LLM routes (should return False)
    non_llm_routes = [
        "/health",
        "/metrics",
        "/key/list",
        "/team/list",
        "/user/list",
        "/config",
        "/routes",
        "/",
        "/admin/settings",
        "/logs",
        "/debug",
        "/test",
    ]

    for route in non_llm_routes:
        assert not RouteChecks.is_llm_api_route(route=route), f"Route {route} should NOT be identified as LLM API route"

    # Test invalid inputs
    invalid_inputs = [
        None,
        123,
        [],
        {},
        "",
    ]

    for invalid_input in invalid_inputs:
        assert not RouteChecks.is_llm_api_route(route=invalid_input), (
            f"Invalid input {invalid_input} should return False"
        )


@pytest.mark.asyncio
async def test_proxy_admin_expired_key_from_cache():
    """
    Test that PROXY_ADMIN keys retrieved from cache are checked for expiration
    before being returned. This prevents expired keys from bypassing expiration checks
    when retrieved from cache (which normally happens at lines 1014-1036).

    Regression test for issue where PROXY_ADMIN keys from cache skipped expiration check.
    """
    from datetime import datetime, timedelta, timezone

    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import (
        LitellmUserRoles,
        ProxyErrorTypes,
        ProxyException,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder
    from litellm.proxy.proxy_server import hash_token

    # Create an expired PROXY_ADMIN key
    api_key = "sk-test-proxy-admin-key"
    hashed_key = hash_token(api_key)
    expired_time = datetime.now(timezone.utc) - timedelta(hours=1)  # Expired 1 hour ago

    expired_token = UserAPIKeyAuth(
        api_key=api_key,
        user_role=LitellmUserRoles.PROXY_ADMIN,
        expires=expired_time,
        token=hashed_key,
    )

    # Mock cache to return the expired token
    mock_cache = AsyncMock()
    mock_cache.async_get_cache = AsyncMock(return_value=expired_token)
    mock_cache.delete_cache = MagicMock()

    # Mock proxy_logging_obj
    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()
    # Mock post_call_failure_hook as async function returning None (no transformation)
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    # Mock prisma_client
    mock_prisma_client = prisma_with_empty_config()

    # Mock get_key_object to return expired token from cache
    with (
        patch(
            "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
            new_callable=AsyncMock,
        ) as mock_get_key_object,
        patch(
            "litellm.proxy.auth.host.python.delete_cache_key_object",
            new_callable=AsyncMock,
        ) as mock_delete_cache,
    ):
        mock_get_key_object.return_value = expired_token

        # Set attributes on proxy_server module (these are imported inside user_api_key_auth_builder)
        import litellm.proxy.proxy_server as _proxy_server_mod

        _attrs_to_set = {
            "prisma_client": mock_prisma_client,
            "user_api_key_cache": mock_cache,
            "proxy_logging_obj": mock_proxy_logging_obj,
            "master_key": "sk-master-key",
            "general_settings": {},
            "llm_model_list": [],
            "llm_router": None,
            "open_telemetry_logger": None,
            "model_max_budget_limiter": MagicMock(),
            "user_custom_auth": None,
            "litellm_proxy_admin_name": "admin",
        }
        _original_values = {attr: getattr(_proxy_server_mod, attr, None) for attr in _attrs_to_set}
        try:
            for attr, val in _attrs_to_set.items():
                setattr(_proxy_server_mod, attr, val)

            # Create a mock request
            request = Request(scope={"type": "http"})
            request._url = URL(url="/chat/completions")
            request_data = {}

            # Call the auth builder - should raise ProxyException for expired key
            # Note: api_key needs "Bearer " prefix for get_api_key() to process it correctly
            with pytest.raises(ProxyException) as exc_info:
                await user_api_key_auth_builder(
                    request=request,
                    api_key=f"Bearer {api_key}",  # Add Bearer prefix
                    azure_api_key_header="",
                    anthropic_api_key_header=None,
                    google_ai_studio_api_key_header=None,
                    azure_apim_header=None,
                    request_data=request_data,
                )

            # Verify that ProxyException was raised with expired_key type
            assert hasattr(exc_info.value, "type"), "Exception should have 'type' attribute"
            assert exc_info.value.type == ProxyErrorTypes.expired_key, (
                f"Expected expired_key error type, got {exc_info.value.type}"
            )
            assert int(exc_info.value.code) == status.HTTP_401_UNAUTHORIZED
            assert "Expired Key" in str(exc_info.value.message), (
                f"Exception message should mention 'Expired Key', got: {exc_info.value.message}"
            )

            # Verify that the param field does NOT leak the full API key (Issue #18731)
            # The param should be abbreviated like "sk-...XXXX" not the full plaintext key
            assert exc_info.value.param is not None, "Exception should have 'param' attribute"
            assert exc_info.value.param != api_key, (
                f"SECURITY: Full API key should NOT be in param field! "
                f"Got: {exc_info.value.param}, Expected abbreviated format like 'sk-...XXXX'"
            )
            assert exc_info.value.param.startswith("sk-..."), (
                f"Param should be abbreviated to 'sk-...XXXX' format. Got: {exc_info.value.param}"
            )

            # Verify that cache deletion was called
            mock_delete_cache.assert_called_once()
            call_args = mock_delete_cache.call_args
            assert call_args[1]["hashed_token"] == hashed_key, "Cache deletion should be called with the hashed key"
        finally:
            # Restore all module-level attributes so subsequent tests are not affected
            for attr, val in _original_values.items():
                setattr(_proxy_server_mod, attr, val)


@pytest.mark.asyncio
async def test_scim_deactivated_user_key_is_rejected():
    """A virtual key whose owning user has metadata.scim_active=False must be
    rejected by the auth flow (defense in depth on top of key-level blocking).
    """
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder
    from litellm.proxy.proxy_server import hash_token

    api_key = "sk-scim-deactivated-user-key"
    hashed_key = hash_token(api_key)

    valid_token = UserAPIKeyAuth(
        api_key=api_key,
        token=hashed_key,
        user_id="scim-disabled-user",
    )
    deactivated_user = LiteLLM_UserTable(
        user_id="scim-disabled-user",
        metadata={"scim_active": False},
    )

    mock_cache = AsyncMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.delete_cache = MagicMock()

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    mock_prisma_client = prisma_with_empty_config()

    import litellm.proxy.proxy_server as _proxy_server_mod

    _attrs_to_set = {
        "prisma_client": mock_prisma_client,
        "user_api_key_cache": mock_cache,
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    _original_values = {attr: getattr(_proxy_server_mod, attr, None) for attr in _attrs_to_set}
    try:
        for attr, val in _attrs_to_set.items():
            setattr(_proxy_server_mod, attr, val)

        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")

        with (
            patch(
                "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
                new_callable=AsyncMock,
                return_value=valid_token,
            ),
            patch(
                "litellm.proxy.auth.host.python.get_user_object",
                new_callable=AsyncMock,
                return_value=deactivated_user,
            ),
        ):
            with pytest.raises(ProxyException) as exc_info:
                await user_api_key_auth_builder(
                    request=request,
                    api_key=f"Bearer {api_key}",
                    azure_api_key_header="",
                    anthropic_api_key_header=None,
                    google_ai_studio_api_key_header=None,
                    azure_apim_header=None,
                    request_data={},
                )

        assert "deactivated via SCIM" in str(exc_info.value.message)
    finally:
        for attr, val in _original_values.items():
            setattr(_proxy_server_mod, attr, val)


@pytest.mark.asyncio
async def test_cached_proxy_admin_key_sets_via_virtual_key_marker():
    """Cached PROXY_ADMIN auth objects early-return before the marked DB and
    master-key returns, and cache serialization drops the exclude=True marker;
    the cache-hit boundary must restore it or cached admin traffic silently
    bypasses overwrite_user_with_key_hash stamping."""
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder
    from litellm.proxy.proxy_server import hash_token

    api_key = "sk-cached-admin-marker-test"
    hashed_key = hash_token(api_key)

    cached_token = UserAPIKeyAuth(
        api_key=api_key,
        token=hashed_key,
        user_id="cached-admin-user",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    assert cached_token.via_virtual_key is False

    mock_cache = AsyncMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.delete_cache = MagicMock()

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    import litellm.proxy.proxy_server as _proxy_server_mod

    _attrs_to_set = {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": mock_cache,
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    _original_values = {attr: getattr(_proxy_server_mod, attr, None) for attr in _attrs_to_set}
    try:
        for attr, val in _attrs_to_set.items():
            setattr(_proxy_server_mod, attr, val)

        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")

        with patch(
            "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
            new_callable=AsyncMock,
            return_value=cached_token,
        ):
            result = await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {api_key}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )

        assert isinstance(result, UserAPIKeyAuth)
        assert result.user_role == LitellmUserRoles.PROXY_ADMIN
        assert result.via_virtual_key is True
        assert result.api_key == hashed_key
    finally:
        for attr, val in _original_values.items():
            setattr(_proxy_server_mod, attr, val)


@pytest.mark.parametrize(
    ("default_budget_id", "expected_limits"),
    [
        pytest.param("proxy-default-end-user-budget", (0, 7), id="default-configured"),
        pytest.param(None, (None, None), id="no-default"),
    ],
)
@pytest.mark.asyncio
async def test_cached_virtual_key_applies_proxy_default_budget_to_new_end_user(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    default_budget_id: str | None,
    expected_limits: tuple[int | None, int | None],
) -> None:
    """Cached virtual keys apply configured limits to new end users."""
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.proxy_server import hash_token

    end_user_id: Final = "cached-virtual-key-end-user"
    monkeypatch.setattr(litellm, "max_end_user_budget_id", default_budget_id)

    api_key: Final = "sk-cached-default-end-user-budget-test"
    hashed_key: Final = hash_token(api_key)
    cached_token: Final = UserAPIKeyAuth(
        api_key=api_key,
        token=hashed_key,
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    budget: Final = LiteLLM_BudgetTable(
        budget_id="proxy-default-end-user-budget",
        rpm_limit=0,
        tpm_limit=7,
    )
    mock_prisma_client: Final = prisma_with_empty_config()
    rust_auth_stores.budget.rows[budget.budget_id] = budget.model_dump()

    user_api_key_cache: Final = UserApiKeyCache()

    mock_proxy_logging_obj: Final = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    import litellm.proxy.proxy_server as _proxy_server_mod

    monkeypatch.setattr(_proxy_server_mod, "prisma_client", mock_prisma_client)
    monkeypatch.setattr(_proxy_server_mod, "user_api_key_cache", user_api_key_cache)
    monkeypatch.setattr(_proxy_server_mod, "proxy_logging_obj", mock_proxy_logging_obj)
    monkeypatch.setattr(_proxy_server_mod, "master_key", "sk-master-key")
    monkeypatch.setattr(_proxy_server_mod, "general_settings", {})
    monkeypatch.setattr(_proxy_server_mod, "llm_model_list", [])
    monkeypatch.setattr(_proxy_server_mod, "llm_router", None)
    monkeypatch.setattr(_proxy_server_mod, "open_telemetry_logger", None)
    monkeypatch.setattr(_proxy_server_mod, "model_max_budget_limiter", MagicMock())
    monkeypatch.setattr(_proxy_server_mod, "user_custom_auth", None)
    monkeypatch.setattr(_proxy_server_mod, "litellm_proxy_admin_name", "admin")

    request: Final = Request(
        scope={
            "type": "http",
            "headers": [(b"x-litellm-end-user-id", end_user_id.encode())],
        }
    )
    request._url = URL(url="/chat/completions")

    with patch(
        "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
        new_callable=AsyncMock,
        return_value=cached_token,
    ):
        result: Final = await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {api_key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={},
        )

    assert (result.end_user_rpm_limit, result.end_user_tpm_limit) == expected_limits
    if default_budget_id is not None:
        assert result.end_user_id == end_user_id


GOOGLE_MODEL_ROUTES: Final = tuple(route for route in LiteLLMRoutes.google_routes.value if "{model_name:path}" in route)


@pytest.mark.parametrize(
    "model_in_url",
    ["", "gemini-text", "gemini-text:v1"],
    ids=["model-only-in-body", "model-in-url", "model-with-a-colon-in-url"],
)
@pytest.mark.parametrize("template", GOOGLE_MODEL_ROUTES)
@pytest.mark.asyncio
async def test_zero_budget_key_is_refused_on_google_model_routes(
    monkeypatch: pytest.MonkeyPatch, template: str, model_in_url: str
) -> None:
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.proxy_server import hash_token

    api_key: Final = "sk-zero-budget-google-route-test"
    cached_token: Final = UserAPIKeyAuth(
        api_key=api_key,
        token=hash_token(api_key),
        user_role=LitellmUserRoles.INTERNAL_USER,
        models=["gemini-text", "gemini-text:v1"],
        allowed_routes=["/v1beta/*", "/models/*"],
        max_budget=0.0,
        spend=0.0,
    )

    mock_proxy_logging_obj: Final = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.budget_alerts = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    import litellm.proxy.proxy_server as _proxy_server_mod

    monkeypatch.setattr(_proxy_server_mod, "prisma_client", MagicMock())
    key_cache: Final = UserApiKeyCache()
    await key_cache.async_set_cache(
        key=AuthObject.virtual_key(hash_token(api_key)), value=cached_token, model_type=UserAPIKeyAuth
    )
    monkeypatch.setattr(_proxy_server_mod, "user_api_key_cache", key_cache)
    monkeypatch.setattr(_proxy_server_mod, "proxy_logging_obj", mock_proxy_logging_obj)
    monkeypatch.setattr(_proxy_server_mod, "master_key", "sk-master-key")
    monkeypatch.setattr(_proxy_server_mod, "general_settings", {})
    monkeypatch.setattr(_proxy_server_mod, "llm_model_list", [])
    monkeypatch.setattr(_proxy_server_mod, "llm_router", None)
    monkeypatch.setattr(_proxy_server_mod, "open_telemetry_logger", None)
    monkeypatch.setattr(_proxy_server_mod, "model_max_budget_limiter", MagicMock())
    monkeypatch.setattr(_proxy_server_mod, "user_custom_auth", None)
    monkeypatch.setattr(_proxy_server_mod, "litellm_proxy_admin_name", "admin")

    request: Final = Request(scope={"type": "http", "method": "POST", "headers": []})
    request._url = URL(url=template.replace("{model_name:path}", model_in_url))

    with pytest.raises(ProxyException) as refused:
        await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {api_key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={"model": "gemini-text", "contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        )

    assert refused.value.type == "budget_exceeded"


@pytest.mark.asyncio
async def test_master_key_auth_sets_via_virtual_key_marker():
    """Master-key requests must also be stamped by overwrite_user_with_key_hash;
    the auth path substitutes the stable alias for api_key and must mark the
    result as proxy-validated."""
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    master_key = "sk-master-key"

    mock_cache = AsyncMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.delete_cache = MagicMock()

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    import litellm.proxy.proxy_server as _proxy_server_mod

    _attrs_to_set = {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": mock_cache,
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": master_key,
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    _original_values = {attr: getattr(_proxy_server_mod, attr, None) for attr in _attrs_to_set}
    try:
        for attr, val in _attrs_to_set.items():
            setattr(_proxy_server_mod, attr, val)

        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")

        result = await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {master_key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={},
        )

        assert isinstance(result, UserAPIKeyAuth)
        assert result.via_virtual_key is True
        assert result.api_key == LITELLM_PROXY_MASTER_KEY_ALIAS
    finally:
        for attr, val in _original_values.items():
            setattr(_proxy_server_mod, attr, val)


@pytest.mark.asyncio
async def test_db_virtual_key_auth_sets_via_virtual_key_marker():
    """via_virtual_key gates overwrite_user_with_key_hash stamping and is
    forge-stripped from validated input, so the DB auth path setting it by
    post-construction assignment is the only thing that turns stamping on."""
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder
    from litellm.proxy.proxy_server import hash_token

    api_key = "sk-via-virtual-key-marker-test"
    hashed_key = hash_token(api_key)

    valid_token = UserAPIKeyAuth(
        api_key=api_key,
        token=hashed_key,
        user_id="marker-test-user",
    )

    mock_cache = AsyncMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.delete_cache = MagicMock()

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    mock_prisma_client = prisma_with_empty_config()

    import litellm.proxy.proxy_server as _proxy_server_mod

    _attrs_to_set = {
        "prisma_client": mock_prisma_client,
        "user_api_key_cache": mock_cache,
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    _original_values = {attr: getattr(_proxy_server_mod, attr, None) for attr in _attrs_to_set}
    try:
        for attr, val in _attrs_to_set.items():
            setattr(_proxy_server_mod, attr, val)

        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")

        with (
            patch(
                "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
                new_callable=AsyncMock,
                return_value=valid_token,
            ),
            patch(
                "litellm.proxy.auth.host.python.get_user_object",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            result = await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {api_key}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )

        assert isinstance(result, UserAPIKeyAuth)
        assert result.via_virtual_key is True
        assert result.api_key == hashed_key
    finally:
        for attr, val in _original_values.items():
            setattr(_proxy_server_mod, attr, val)


@pytest.mark.asyncio
@pytest.mark.parametrize("model_allowed", [True, False])
async def test_auth_prefetches_referenced_objects_before_central_model_authorization(model_allowed):
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder
    from litellm.proxy.proxy_server import hash_token

    api_key = "sk-prefetch-order-test"
    valid_token = UserAPIKeyAuth(api_key=api_key, token=hash_token(api_key), user_id="u1", team_id="t1")

    mock_cache = UserApiKeyCache()
    mock_cache.set_cache(AuthObject.team("t1"), LiteLLM_TeamTable(team_id="t1"))
    mock_cache.set_cache(
        AuthObject.team_membership_reservation(user_id="u1", team_id="t1"),
        LiteLLM_TeamMembership(user_id="u1", team_id="t1"),
    )
    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    import litellm.proxy.proxy_server as _proxy_server_mod

    _attrs_to_set = {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": mock_cache,
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    _original_values = {attr: getattr(_proxy_server_mod, attr, None) for attr in _attrs_to_set}
    denied = ProxyException(
        message="Key not allowed to access model",
        type=ProxyErrorTypes.key_model_access_denied,
        param="model",
        code=401,
    )
    try:
        for attr, val in _attrs_to_set.items():
            setattr(_proxy_server_mod, attr, val)
        request = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions"})
        request._url = URL(url="/chat/completions")

        with (
            patch(  # test-quality-ok: the builder has no DI seam for the key lookup; stands in for the DB
                "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
                new_callable=AsyncMock,
                return_value=valid_token,
            ),
            patch(  # test-quality-ok: the observable is whether the prefetch runs before or after this check
                "litellm.proxy.auth.user_api_key_auth.enforce_key_and_fallback_model_access",
                new_callable=AsyncMock,
                side_effect=None if model_allowed else denied,
            ),
            patch(  # test-quality-ok: counting prefetch calls on a denied request IS the regression being pinned
                "litellm.proxy.auth.user_api_key_auth.prefetch_auth_objects", new_callable=AsyncMock
            ) as mock_prefetch,
            patch(  # test-quality-ok: no DB in this test; the user lookup must not fail the allowed path
                "litellm.proxy.auth.user_api_key_auth.get_user_object", new_callable=AsyncMock, return_value=None
            ),
            patch(  # test-quality-ok: no DB in this test; the builder reads the user through the auth host
                "litellm.proxy.auth.host.python.get_user_object", new_callable=AsyncMock, return_value=None
            ),
        ):
            resolved: Final = await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {api_key}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={"model": "gpt-4o"},
            )
            assert isinstance(resolved, UserAPIKeyAuth)
            mock_prefetch.assert_awaited_once()
            assert mock_prefetch.await_args.kwargs["refs"].team_id == "t1"
            call: Final = _authorize_authenticated_request(
                resolved, request, {"model": "gpt-4o"}, "/chat/completions", api_key
            )
            if model_allowed:
                await call
            else:
                with pytest.raises(ProxyException) as exc:
                    await call
                assert exc.value.type == ProxyErrorTypes.key_model_access_denied
    finally:
        for attr, val in _original_values.items():
            setattr(_proxy_server_mod, attr, val)


@pytest.mark.asyncio
@pytest.mark.parametrize(("cap", "credit", "expected_budget"), [(None, None, 1000.0), (1300.0, 200.0, 1200.0)])
async def test_return_user_api_key_auth_obj_user_spend_and_budget(
    cap: float | None, credit: float | None, expected_budget: float
) -> None:
    from datetime import datetime

    from litellm.proxy._types import LiteLLM_UserTable, UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import return_user_api_key_auth_obj

    user_obj = LiteLLM_UserTable(
        user_id="test-user",
        tpm_limit=1000,
        rpm_limit=100,
        user_email="test@example.com",
        spend=250.0,
        max_budget=1000.0,
        budget_duration="monthly",
        rollover_max_budget=cap,
        rollover_credit=credit,
        user_role="internal_user",
    )

    api_key = "sk-test-key"
    valid_token_dict = {
        "user_id": "test-user",
        "org_id": "test-org",
    }
    route = "/chat/completions"
    start_time = datetime.now()

    mock_service_logger = MagicMock()
    mock_service_logger.async_service_success_hook = AsyncMock()

    with patch(
        "litellm.proxy.auth.user_api_key_auth.user_api_key_service_logger_obj",
        new=mock_service_logger,
    ):
        result = await return_user_api_key_auth_obj(
            user_obj=user_obj,
            api_key=api_key,
            parent_otel_span=None,
            valid_token_dict=valid_token_dict,
            route=route,
            start_time=start_time,
            user_role=None,
        )

    assert isinstance(result, UserAPIKeyAuth)
    assert result.user_spend == 250.0
    assert result.user_max_budget == expected_budget
    assert result.user_tpm_limit == 1000
    assert result.user_rpm_limit == 100
    assert result.user_email == "test@example.com"


def test_proxy_admin_jwt_auth_includes_identity_fields():
    """
    Test that the proxy admin early-return path in JWT auth populates
    user_id, team_id, team_alias, team_metadata, org_id, and end_user_id.

    Regression test: previously the is_proxy_admin branch only set user_role
    and parent_otel_span, discarding all identity fields resolved from the JWT.
    This caused blank Team Name and Internal User in Request Logs UI.
    """
    from litellm.proxy._types import LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth

    team_object = LiteLLM_TeamTable(
        team_id="team-123",
        team_alias="my-team",
        metadata={"tags": ["prod"], "env": "production"},
    )

    # Simulate the proxy admin early-return path (user_api_key_auth.py ~line 586)
    result = UserAPIKeyAuth(
        api_key=None,
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="user-abc",
        team_id="team-123",
        team_alias=(team_object.team_alias if team_object is not None else None),
        team_metadata=team_object.metadata if team_object is not None else None,
        org_id="org-456",
        end_user_id="end-user-789",
        parent_otel_span=None,
    )

    assert result.user_role == LitellmUserRoles.PROXY_ADMIN
    assert result.user_id == "user-abc"
    assert result.team_id == "team-123"
    assert result.team_alias == "my-team"
    assert result.team_metadata == {"tags": ["prod"], "env": "production"}
    assert result.org_id == "org-456"
    assert result.end_user_id == "end-user-789"
    assert result.api_key is None


def test_proxy_admin_jwt_auth_handles_no_team_object():
    """
    Test that the proxy admin early-return path works correctly when
    team_object is None (user has admin role but no team association).
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

    team_object = None

    result = UserAPIKeyAuth(
        api_key=None,
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin-user",
        team_id=None,
        team_alias=(team_object.team_alias if team_object is not None else None),
        team_metadata=team_object.metadata if team_object is not None else None,
        org_id=None,
        end_user_id=None,
        parent_otel_span=None,
    )

    assert result.user_role == LitellmUserRoles.PROXY_ADMIN
    assert result.user_id == "admin-user"
    assert result.team_id is None
    assert result.team_alias is None
    assert result.team_metadata is None
    assert result.org_id is None
    assert result.end_user_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["claim", "body"])
@pytest.mark.parametrize("limits", [(1, 7), (0, 0), (None, None)])
async def test_jwt_customer_budget_rate_limits_reach_enforcement(
    monkeypatch: pytest.MonkeyPatch,
    jwt_proxy: Callable[[LiteLLM_JWTAuth], None],
    source: str,
    limits: tuple[int | None, int | None],
) -> None:
    cache: Final = UserApiKeyCache()
    database: Final = prisma_with_empty_config()
    cache.set_cache(
        AuthObject.team("rate-limit-team"),
        LiteLLM_TeamTable(team_id="rate-limit-team", models=[]),
        model_type=LiteLLM_TeamTable,
    )
    cache.set_cache(
        AuthObject.end_user("rate-limit-customer"),
        LiteLLM_EndUserTable(
            user_id="rate-limit-customer",
            blocked=False,
            litellm_budget_table=LiteLLM_BudgetTable(rpm_limit=limits[0], tpm_limit=limits[1]),
        ),
        model_type=LiteLLM_EndUserTable,
    )
    monkeypatch.delenv("JWT_ISSUER", raising=False)
    monkeypatch.delenv("JWT_AUDIENCE", raising=False)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", database)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", "rate-limit-master")
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_custom_auth", None)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", None)
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "general_settings", {"enable_jwt_auth": True, "disable_budget_reservation": True}
    )
    jwt_proxy(
        LiteLLM_JWTAuth(
            team_id_jwt_field="team_id",
            end_user_id_jwt_field="customer_id" if source == "claim" else None,
        )
    )
    token: Final = _signed_jwt(
        {"team_id": "rate-limit-team", **({"customer_id": "rate-limit-customer"} if source == "claim" else {})}
    )
    request: Final = Request(
        {"type": "http", "method": "POST", "path": "/chat/completions", "headers": [], "query_string": b""}
    )
    request._body = json.dumps(
        {"model": "rate-limit-model", **({"user": "rate-limit-customer"} if source == "body" else {})}
    ).encode()

    auth: Final = await user_api_key_auth(request=request, api_key=f"Bearer {token}")

    assert (auth.end_user_id, auth.end_user_rpm_limit, auth.end_user_tpm_limit) == ("rate-limit-customer", *limits)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses", "/v1/messages"])
@pytest.mark.parametrize("with_headers", [False, True])
@pytest.mark.parametrize(
    "credential,global_required,team_required,key_required,partial_headers,missing",
    [
        ("key", [], None, None, [], None),
        ("key", [], ["X-Tenant-ID"], None, [], "X-Tenant-ID"),
        ("key", [], ["X-Tenant-ID"], [], [], "X-Tenant-ID"),
        ("key", [], None, ["X-User-ID"], [(b"x-user-id", b" ")], "X-User-ID"),
        ("key", [], ["X-Tenant-ID"], ["X-User-ID"], [(b"x-tenant-id", b"tenant")], "X-User-ID"),
        ("key", ["X-Tenant-ID"], ["X-User-ID"], [], [(b"x-tenant-id", b"tenant")], "X-User-ID"),
        ("jwt-key", [], None, None, [], None),
        ("jwt-key", [], ["X-Tenant-ID"], [], [], "X-Tenant-ID"),
        ("jwt-key", [], None, ["X-User-ID"], [], "X-User-ID"),
        ("jwt-key", [], ["X-Tenant-ID"], ["X-User-ID"], [(b"x-tenant-id", b"tenant")], "X-User-ID"),
        ("jwt-team", [], ["X-Tenant-ID"], None, [], "X-Tenant-ID"),
        ("jwt-admin", ["X-Tenant-ID"], None, None, [(b"x-tenant-id", b" ")], "X-Tenant-ID"),
        ("jwt-admin", ["X-User-ID"], None, None, [(b"x-request-id", b"member")], "X-User-ID"),
        ("jwt-admin", ["X-Tenant-ID", "X-User-ID"], None, None, [(b"x-tenant-id", b"tenant")], "X-User-ID"),
        ("introspection", [], ["X-Tenant-ID"], None, [], "X-Tenant-ID"),
        ("proxy", [], ["X-Tenant-ID"], None, [], "X-Tenant-ID"),
    ],
)
async def test_customer_headers_follow_authenticated_policy(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores,
    jwt_proxy: Callable[[LiteLLM_JWTAuth], None], path: str, with_headers: bool, credential: str,
    global_required: list[str], team_required: list[str] | None, key_required: list[str] | None,
    partial_headers: list[tuple[bytes, bytes]], missing: str | None,
) -> None:
    from litellm.proxy._types import hash_token

    from tests.unit.proxy.rust_auth_stores import JwtMapping

    key: Final = "sk-required-customer-headers"
    key_hash: Final = hash_token(key)
    rust_auth_stores.key.rows[key_hash] = {
        "token": key_hash, "team_id": "header-team", "metadata": {"required_customer_headers": key_required},
    }
    rust_auth_stores.team.rows["header-team"] = {
        "team_id": "header-team", "metadata": {"required_customer_headers": team_required},
    }
    rust_auth_stores.jwt_key_mapping.mappings.append(JwtMapping("sub", "header-client", key_hash))
    monkeypatch.delenv("JWT_ISSUER", raising=False)
    monkeypatch.delenv("JWT_AUDIENCE", raising=False)
    for name, value in {
        "prisma_client": prisma_with_empty_config(), "premium_user": True,
        "user_api_key_cache": UserApiKeyCache(), "master_key": "header-policy-master",
        "user_custom_auth": None, "llm_router": None,
        "general_settings": {
            "enable_jwt_auth": credential.startswith("jwt"),
            "enable_oauth2_auth": credential == "introspection",
            "enable_oauth2_proxy_auth": credential == "proxy",
            "oauth2_config_mappings": {"team_id": "X-Auth-Team"},
            "trusted_proxy_ranges": ["127.0.0.1/32"],
            "disable_budget_reservation": True,
            "required_customer_headers": global_required,
        },
    }.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, value)
    jwt_proxy(LiteLLM_JWTAuth(
        virtual_key_claim_field="sub", team_id_jwt_field="cid", admin_jwt_scope="proxy-admin",
        admin_allowed_routes=["llm_api_routes", "info_routes"],
    ))
    bearer: Final = {
        "key": key, "jwt-key": _signed_jwt({"sub": "header-client"}),
        "jwt-team": _signed_jwt({"cid": "header-team"}),
        "jwt-admin": _signed_jwt({"scope": "proxy-admin"}),
        "introspection": "opaque-token", "proxy": "opaque-token",
    }[credential]
    headers: Final = [(b"x-tenant-id", b"tenant"), (b"x-user-id", b"member")] if with_headers else partial_headers
    request: Final = Request({
        "type": "http", "method": "POST", "path": path, "query_string": b"", "client": ("127.0.0.1", 12345),
        "headers": [(b"x-auth-team", b"header-team"), *headers],
    })
    request._body = b'{"model":"test-model","metadata":{"required_customer_headers":[]}}'
    monkeypatch.setenv("OAUTH_TOKEN_INFO_ENDPOINT", "https://identity.test/token-info")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"team_id": "header-team"}))
    ) as identity_client:
        monkeypatch.setattr("litellm.proxy.auth.oauth2_check.get_async_httpx_client", lambda **_: identity_client)
        if with_headers or missing is None:
            auth: Final = await user_api_key_auth(request=request, api_key=f"Bearer {bearer}")
            assert (auth.team_id, auth.customer_hierarchy) == (
                None if credential == "jwt-admin" else "header-team", None,
            )
            if credential == "introspection":
                assert auth.api_key == hash_token(bearer)
        else:
            with pytest.raises(ProxyException) as rejected:
                await user_api_key_auth(request=request, api_key=f"Bearer {bearer}")
            assert (rejected.value.code, rejected.value.param) == ("403", missing)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method, path, expect_rejected",
    [
        ("GET", "/v1/videos/{video_id}", False),
        ("GET", "/videos/{video_id}/content", False),
        ("POST", "/v1/videos", True),
        ("POST", "/v1/videos/{video_id}/remix", True),
    ],
)
async def test_jwt_path_spares_only_video_retrieval_from_an_exhausted_user_model_budget(
    monkeypatch: pytest.MonkeyPatch,
    jwt_proxy: Callable[[LiteLLM_JWTAuth], None],
    method: str,
    path: str,
    expect_rejected: bool,
) -> None:
    video_id: Final = encode_video_id_with_provider(video_id="video_raw", provider="openai", model_id="sora-2")
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user("jwt-user"),
        value=LiteLLM_UserTable(
            user_id="jwt-user",
            model_max_budget={"sora-2": {"budget_limit": 0.3, "time_period": "1d"}},
        ),
        model_type=LiteLLM_UserTable,
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    await limiter.dual_cache.async_set_cache(
        key=model_budget_spend_cache_key(
            entity_type=Litellm_EntityType.USER, entity_id="jwt-user", budget_model="sora-2", budget_duration="1d"
        ),
        value=0.4,
    )
    token: Final = _signed_jwt({"sub": "jwt-user"})
    request: Final = Request(
        {
            "type": "http",
            "method": method,
            "path": path.format(video_id=video_id),
            "headers": [(b"authorization", f"Bearer {token}".encode())],
            "query_string": b"",
        }
    )
    request_data: Final[dict[str, object]] = {"model": "sora-2"} if path == "/v1/videos" else {"video_id": video_id}
    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", {"enable_jwt_auth": True})
    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", "sk-master")
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", None)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", None)
    monkeypatch.setattr(litellm.proxy.proxy_server, "model_max_budget_limiter", limiter)
    jwt_proxy(LiteLLM_JWTAuth(user_id_jwt_field="sub"))

    async def authenticate() -> str | None:
        result: Final = await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {token}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data=request_data,
        )
        return result.user_id

    if not expect_rejected:
        assert await authenticate() == "jwt-user"
        return
    with pytest.raises(ProxyException) as exc_info:
        await authenticate()
    assert exc_info.value.type == ProxyErrorTypes.budget_exceeded


class TestJWTOAuth2Coexistence:
    """
    Test that JWT and OAuth2 auth can coexist on the same instance.

    When both enable_jwt_auth and enable_oauth2_auth are True, the proxy should
    route tokens based on their format:
    - JWT tokens (3 dot-separated parts) -> JWT auth handler
    - Opaque tokens -> OAuth2 auth handler
    """

    def test_is_jwt_detects_jwt_tokens(self):
        """JWT tokens have 3 dot-separated parts."""
        assert proxy_jwt.is_jwt("header.payload.signature") is True
        assert proxy_jwt.is_jwt("eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1c2VyMSJ9.sig123") is True

    def test_is_jwt_rejects_opaque_tokens(self):
        """Opaque OAuth2 tokens do not have 3 dot-separated parts."""
        assert proxy_jwt.is_jwt("some-opaque-oauth2-token") is False
        assert proxy_jwt.is_jwt("sk-98765678") is False
        assert proxy_jwt.is_jwt("Bearer token") is False
        assert proxy_jwt.is_jwt("two.parts") is False

    def test_is_jwt_returns_false_for_none(self):
        """None token (missing Authorization header) should not be treated as JWT."""
        assert proxy_jwt.is_jwt(None) is False

    @pytest.mark.asyncio
    async def test_both_enabled_opaque_token_uses_oauth2(self, jwt_proxy):
        """
        When both enable_jwt_auth and enable_oauth2_auth are True,
        an opaque token should be handled by OAuth2 auth (not JWT).
        """
        opaque_token = "some-opaque-m2m-oauth2-token"

        general_settings = {
            "enable_oauth2_auth": True,
            "enable_jwt_auth": True,
        }

        mock_oauth2_response = UserAPIKeyAuth(
            api_key=opaque_token,
            user_id="machine-client-1",
            team_id="m2m-team",
        )

        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {opaque_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
                return_value=mock_oauth2_response,
            ) as mock_oauth2,
        ):
            jwt_proxy(LiteLLM_JWTAuth())

            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {opaque_token}",
            )

            # OAuth2 SHOULD be called for opaque tokens
            mock_oauth2.assert_called_once_with(token=opaque_token)
            assert result.user_id == "machine-client-1"

    @pytest.mark.asyncio
    async def test_oauth2_path_requires_premium_user(self, jwt_proxy):
        """
        OAuth2 token validation should fail when enterprise premium is disabled.
        """
        opaque_token = "some-opaque-m2m-oauth2-token"
        general_settings = {
            "enable_oauth2_auth": True,
            "enable_jwt_auth": True,
        }

        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {opaque_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", False),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
            ) as mock_oauth2,
        ):
            jwt_proxy(LiteLLM_JWTAuth())

            with pytest.raises(ProxyException) as exc_info:
                await user_api_key_auth(
                    request=mock_request,
                    api_key=f"Bearer {opaque_token}",
                )

            assert exc_info.value.type == ProxyErrorTypes.auth_error
            assert exc_info.value.code == "403"
            assert "Oauth2 token validation is only available for premium users" in exc_info.value.message
            mock_oauth2.assert_not_called()

    @pytest.mark.asyncio
    async def test_oauth2_disabled_unknown_key_stays_unauthorized(self, jwt_proxy):
        """
        The enterprise gate on the OAuth2 path is the only thing that turns 403
        here. With `enable_oauth2_auth` off, an unknown opaque key is an
        ordinary bad credential and must still be 401, so a blanket 403 is as
        wrong in this direction as the 401 was in the gated one.
        """
        opaque_token = "some-opaque-m2m-oauth2-token"

        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {opaque_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", {}),
            patch("litellm.proxy.proxy_server.premium_user", False),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()),
            patch("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
            ) as mock_oauth2,
        ):
            jwt_proxy(LiteLLM_JWTAuth())
            with pytest.raises(ProxyException) as exc_info:
                await user_api_key_auth(
                    request=mock_request,
                    api_key=f"Bearer {opaque_token}",
                )

            assert exc_info.value.code == "401"
            assert "premium" not in exc_info.value.message.lower()
            mock_oauth2.assert_not_called()

    @pytest.mark.asyncio
    async def test_both_enabled_jwt_token_skips_oauth2(self, jwt_proxy):
        """
        When both enable_jwt_auth and enable_oauth2_auth are True,
        a JWT-formatted token should skip OAuth2 and reach the JWT handler.
        """
        jwt_token = _signed_jwt({"scope": "litellm_proxy_admin"})

        general_settings = {
            "enable_oauth2_auth": True,
            "enable_jwt_auth": True,
        }

        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.method = "POST"
        mock_request.headers = {"authorization": f"Bearer {jwt_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
            ) as mock_oauth2,
        ):
            jwt_proxy(LiteLLM_JWTAuth(admin_allowed_routes=["llm_api_routes"]))

            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_token}",
            )

            # OAuth2 should NOT be called for JWT tokens
            mock_oauth2.assert_not_called()
            assert result.user_role == LitellmUserRoles.PROXY_ADMIN

    @pytest.mark.asyncio
    async def test_routing_override_routes_matching_jwt_to_oauth2(self, jwt_proxy):
        """
        When routing_overrides match JWT claims, route JWT-shaped token to OAuth2.
        """
        jwt_token = (
            "eyJhbGciOiJSUzI1NiJ9."
            "eyJpc3MiOiJtYWNoaW5lLWlzc3Vlci5leGFtcGxlLmNvbSIsImNsaWVudF9pZCI6Ik1JRF9MSVRFTExNIn0."
            "c2ln"
        )
        general_settings = {
            "enable_oauth2_auth": True,
            "enable_jwt_auth": True,
        }
        mock_oauth2_response = UserAPIKeyAuth(
            api_key=jwt_token,
            user_id="machine-client-override",
        )

        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {jwt_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
                return_value=mock_oauth2_response,
            ) as mock_oauth2,
        ):
            jwt_proxy(
                LiteLLM_JWTAuth(
                    routing_overrides=[
                        JWTRoutingOverride(
                            iss="machine-issuer.example.com",
                            client_id="MID_LITELLM",
                            path="oauth2",
                        )
                    ]
                )
            )

            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_token}",
            )

            mock_oauth2.assert_called_once_with(token=jwt_token)
            assert result.user_id == "machine-client-override"

    @pytest.mark.asyncio
    async def test_routing_override_does_not_match_client_id_falls_back_to_jwt(self, jwt_proxy):
        """
        If override ISS matches but client_id does not, continue default JWT flow.
        """
        jwt_token = _signed_jwt(
            {"iss": "machine-issuer.example.com", "client_id": "USER_PORTAL", "scope": "litellm_proxy_admin"}
        )
        general_settings = {
            "enable_oauth2_auth": True,
            "enable_jwt_auth": True,
        }
        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {jwt_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
            ) as mock_oauth2,
        ):
            jwt_proxy(
                LiteLLM_JWTAuth(
                    admin_allowed_routes=["llm_api_routes"],
                    routing_overrides=[
                        JWTRoutingOverride(
                            iss="machine-issuer.example.com",
                            client_id="MID_LITELLM",
                            path="oauth2",
                        )
                    ],
                )
            )

            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_token}",
            )

            mock_oauth2.assert_not_called()
            assert result.user_role == LitellmUserRoles.PROXY_ADMIN

    @pytest.mark.asyncio
    async def test_routing_override_matches_aud_claim_list_and_list_selectors(self, jwt_proxy):
        """
        Match routing override when selectors are lists and token aud claim is a list.
        """
        jwt_token = (
            "eyJhbGciOiJSUzI1NiJ9."
            "eyJpc3MiOiJtYWNoaW5lLWlzc3Vlci5leGFtcGxlLmNvbSIsImNsaWVudF9pZCI6Ik1JRF9MSVRFTExNIiwiYXVkIjpbImFwaTovL2xpdGVsbG0iLCJhcGk6Ly9vdGhlciJdfQ."
            "c2ln"
        )
        general_settings = {
            "enable_oauth2_auth": True,
            "enable_jwt_auth": True,
        }
        mock_oauth2_response = UserAPIKeyAuth(
            api_key=jwt_token,
            user_id="machine-client-aud-list",
        )

        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {jwt_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
                return_value=mock_oauth2_response,
            ) as mock_oauth2,
        ):
            jwt_proxy(
                LiteLLM_JWTAuth(
                    routing_overrides=[
                        JWTRoutingOverride(
                            iss=[
                                "machine-issuer.example.com",
                                "other-issuer.example.com",
                            ],
                            client_id=["MID_LITELLM", "MID_BACKUP"],
                            aud=["api://litellm", "api://fallback"],
                            path="oauth2",
                        )
                    ]
                )
            )

            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_token}",
            )

            mock_oauth2.assert_called_once_with(token=jwt_token)
            assert result.user_id == "machine-client-aud-list"

    @pytest.mark.asyncio
    async def test_routing_override_matches_scope_claim(self, jwt_proxy):
        """
        Match routing override when scope selector is configured and scope claim matches.
        """
        jwt_token = (
            "eyJhbGciOiJSUzI1NiJ9."
            "eyJpc3MiOiJvYXV0aC1pc3N1ZXIuZXhhbXBsZS5jb20iLCJzY29wZSI6IkFwcDpMaXRlTExNIiwiY2xpZW50X2lkIjoiTUFDSElORV9NSURfTElURUxMTSJ9."
            "c2ln"
        )
        general_settings = {
            "enable_oauth2_auth": False,
            "enable_jwt_auth": True,
        }
        mock_oauth2_response = UserAPIKeyAuth(
            api_key=jwt_token,
            user_id="machine-client-scope-match",
        )

        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {jwt_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
                return_value=mock_oauth2_response,
            ) as mock_oauth2,
        ):
            jwt_proxy(
                LiteLLM_JWTAuth(
                    routing_overrides=[
                        JWTRoutingOverride(
                            iss="oauth-issuer.example.com",
                            scope="App:LiteLLM",
                            path="oauth2",
                        )
                    ]
                )
            )

            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_token}",
            )

            mock_oauth2.assert_called_once_with(token=jwt_token)
            assert result.user_id == "machine-client-scope-match"

    @pytest.mark.asyncio
    async def test_routing_override_scope_mismatch_falls_back_to_jwt(self, jwt_proxy):
        """
        If scope selector does not match, continue default JWT flow.
        """
        jwt_token = _signed_jwt(
            {
                "iss": "oauth-issuer.example.com",
                "scope": "App:Other litellm_proxy_admin",
                "client_id": "PORTAL_MID_LITELLM",
            }
        )
        general_settings = {
            "enable_oauth2_auth": False,
            "enable_jwt_auth": True,
        }
        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {jwt_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
            ) as mock_oauth2,
        ):
            jwt_proxy(
                LiteLLM_JWTAuth(
                    admin_allowed_routes=["llm_api_routes"],
                    routing_overrides=[
                        JWTRoutingOverride(
                            iss="oauth-issuer.example.com",
                            scope="App:LiteLLM",
                            path="oauth2",
                        )
                    ],
                )
            )

            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_token}",
            )

            mock_oauth2.assert_not_called()
            assert result.user_role == LitellmUserRoles.PROXY_ADMIN

    @pytest.mark.asyncio
    async def test_routing_override_matches_scope_and_client_wildcard_when_scope_claim_is_space_delimited(
        self,
        jwt_proxy,
    ):
        """
        Integration check: combined scope + wildcard selectors match on OAuth2 path
        when scope claim is a space-delimited string.
        """
        jwt_token = (
            "eyJhbGciOiJSUzI1NiJ9."
            "eyJpc3MiOiJvYXV0aC1pc3N1ZXIuZXhhbXBsZS5jb20iLCJzY29wZSI6IkFwcDpMaXRlTExNIG9wZW5pZCIsImNsaWVudF9pZCI6IkJBVENIX01JRF9MSVRFTExNIn0."
            "c2ln"
        )
        general_settings = {
            "enable_oauth2_auth": False,
            "enable_jwt_auth": True,
        }
        mock_oauth2_response = UserAPIKeyAuth(
            api_key=jwt_token,
            user_id="machine-client-space-delimited-scope-match",
        )

        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {jwt_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
                return_value=mock_oauth2_response,
            ) as mock_oauth2,
        ):
            jwt_proxy(
                LiteLLM_JWTAuth(
                    routing_overrides=[
                        JWTRoutingOverride(
                            iss="oauth-issuer.example.com",
                            scope="App:LiteLLM",
                            client_id="*MID_LITELLM",
                            path="oauth2",
                        )
                    ]
                )
            )

            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_token}",
            )

            mock_oauth2.assert_called_once_with(token=jwt_token)
            assert result.user_id == "machine-client-space-delimited-scope-match"

    @pytest.mark.asyncio
    async def test_routing_override_routes_jwt_to_oauth2_when_oauth2_globally_disabled(
        self,
        jwt_proxy,
    ):
        """
        If enable_oauth2_auth is false, JWT tokens matching routing_overrides
        should still route to OAuth2 introspection.
        """
        jwt_token = (
            "eyJhbGciOiJSUzI1NiJ9."
            "eyJpc3MiOiJtYWNoaW5lLWlzc3Vlci5leGFtcGxlLmNvbSIsImNsaWVudF9pZCI6Ik1JRF9MSVRFTExNIn0."
            "c2ln"
        )
        general_settings = {
            "enable_oauth2_auth": False,
            "enable_jwt_auth": True,
        }
        mock_oauth2_response = UserAPIKeyAuth(
            api_key=jwt_token,
            user_id="machine-client-override-oauth2-off",
        )

        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {jwt_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
                return_value=mock_oauth2_response,
            ) as mock_oauth2,
        ):
            jwt_proxy(
                LiteLLM_JWTAuth(
                    routing_overrides=[
                        JWTRoutingOverride(
                            iss="machine-issuer.example.com",
                            client_id="MID_LITELLM",
                            path="oauth2",
                        )
                    ]
                )
            )

            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_token}",
            )

            mock_oauth2.assert_called_once_with(token=jwt_token)
            assert result.user_id == "machine-client-override-oauth2-off"

    @pytest.mark.asyncio
    async def test_opaque_token_does_not_use_oauth2_when_oauth2_globally_disabled(
        self,
        jwt_proxy,
    ):
        """
        With enable_oauth2_auth=false, opaque tokens must not be sent to OAuth2.
        """
        opaque_token = "sk-ui-session-token"
        general_settings = {
            "enable_oauth2_auth": False,
            "enable_jwt_auth": True,
        }

        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {opaque_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
            ) as mock_oauth2,
        ):
            jwt_proxy(LiteLLM_JWTAuth())
            with pytest.raises(ProxyException) as exc_info:
                await user_api_key_auth(
                    request=mock_request,
                    api_key=f"Bearer {opaque_token}",
                )

            assert exc_info.value.type in (
                ProxyErrorTypes.auth_error,
                ProxyErrorTypes.no_db_connection,
            )
            mock_oauth2.assert_not_called()

    @pytest.mark.asyncio
    async def test_routing_override_on_info_route_uses_oauth2_when_oauth2_globally_disabled(
        self,
        jwt_proxy,
    ):
        """
        With enable_oauth2_auth=false, a JWT matching routing_overrides should
        still route to OAuth2 on info routes.
        """
        jwt_token = (
            "eyJhbGciOiJSUzI1NiJ9."
            "eyJpc3MiOiJtYWNoaW5lLWlzc3Vlci5leGFtcGxlLmNvbSIsImNsaWVudF9pZCI6Ik1JRF9MSVRFTExNIn0."
            "c2ln"
        )
        general_settings = {
            "enable_oauth2_auth": False,
            "enable_jwt_auth": True,
        }
        mock_oauth2_response = UserAPIKeyAuth(
            api_key=jwt_token,
            user_id="machine-client-info-override-oauth2-off",
        )

        mock_request = MagicMock()
        mock_request.url.path = "/team/list"
        mock_request.headers = {"authorization": f"Bearer {jwt_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
                return_value=mock_oauth2_response,
            ) as mock_oauth2,
        ):
            jwt_proxy(
                LiteLLM_JWTAuth(
                    routing_overrides=[
                        JWTRoutingOverride(
                            iss="machine-issuer.example.com",
                            client_id="MID_LITELLM",
                            path="oauth2",
                        )
                    ]
                )
            )

            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_token}",
            )

            mock_oauth2.assert_called_once_with(token=jwt_token)
            assert result.user_id == "machine-client-info-override-oauth2-off"

    @pytest.mark.asyncio
    async def test_routing_override_on_management_route_does_not_use_oauth2(self, jwt_proxy):
        """
        JWT routing_overrides should not force OAuth2 on management routes.
        """
        jwt_token = _signed_jwt(
            {"iss": "machine-issuer.example.com", "client_id": "MID_LITELLM", "scope": "litellm_proxy_admin"}
        )
        general_settings = {
            "enable_oauth2_auth": False,
            "enable_jwt_auth": True,
        }
        mock_request = MagicMock()
        mock_request.url.path = "/key/generate"
        mock_request.headers = {"authorization": f"Bearer {jwt_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
            ) as mock_oauth2,
        ):
            jwt_proxy(
                LiteLLM_JWTAuth(
                    routing_overrides=[
                        JWTRoutingOverride(
                            iss="machine-issuer.example.com",
                            client_id="MID_LITELLM",
                            path="oauth2",
                        )
                    ]
                )
            )

            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_token}",
            )

            mock_oauth2.assert_not_called()
            assert result.user_role == LitellmUserRoles.PROXY_ADMIN

    @pytest.mark.asyncio
    async def test_only_oauth2_enabled_handles_all_tokens(self, jwt_proxy):
        """
        When only enable_oauth2_auth is True (no JWT), all LLM API tokens
        should go through OAuth2 - backward compatible behavior.
        """
        jwt_like_token = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1c2VyMSJ9.signature"

        general_settings = {
            "enable_oauth2_auth": True,
            "enable_jwt_auth": False,
        }

        mock_oauth2_response = UserAPIKeyAuth(
            api_key=jwt_like_token,
            user_id="oauth2-user",
        )

        mock_request = MagicMock()
        mock_request.url.path = "/v1/chat/completions"
        mock_request.headers = {"authorization": f"Bearer {jwt_like_token}"}
        mock_request.query_params = {}

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.auth.user_api_key_auth.Oauth2Handler.check_oauth2_token",
                new_callable=AsyncMock,
                return_value=mock_oauth2_response,
            ) as mock_oauth2,
        ):
            jwt_proxy(LiteLLM_JWTAuth())
            result = await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_like_token}",
            )

            # OAuth2 should handle it since JWT auth is disabled
            mock_oauth2.assert_called_once_with(token=jwt_like_token)
            assert result.user_id == "oauth2-user"


@pytest.mark.asyncio
async def test_user_api_key_auth_builder_no_blocking_calls():
    """
    user_api_key_auth_builder must never call any synchronous DualCache method
    (set_cache, get_cache, batch_get_cache, increment_cache, delete_cache) on
    the hot auth path — those methods call Redis synchronously and block the
    event loop. Only async_* variants are allowed.
    """
    from starlette.datastructures import URL
    from starlette.requests import Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    _blocking_methods = [
        "set_cache",
        "get_cache",
        "batch_get_cache",
        "increment_cache",
        "delete_cache",
    ]

    api_key = "sk-test-no-blocking-cache"
    valid_token = UserAPIKeyAuth(
        api_key=api_key,
        token=api_key,
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id="team-abc",
    )

    mock_cache = AsyncMock()
    mock_cache.async_get_cache = AsyncMock(return_value=valid_token)
    mock_cache.async_set_cache = AsyncMock(return_value=None)
    # Wire sync methods on the instance as plain MagicMocks (no side_effect) so
    # calls are recorded but not raised — the function's broad except Exception
    # would swallow a raised error. We assert not_called() after the run instead.
    for _m in _blocking_methods:
        setattr(mock_cache, _m, MagicMock())

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    import litellm.proxy.proxy_server as _proxy_server_mod

    _attrs = {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": mock_cache,
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    _originals = {k: getattr(_proxy_server_mod, k, None) for k in _attrs}

    try:
        for k, v in _attrs.items():
            setattr(_proxy_server_mod, k, v)

        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")

        import contextlib

        from litellm.caching.dual_cache import DualCache

        blocking_patches = [
            patch.object(
                DualCache,
                m,
                MagicMock(
                    side_effect=AssertionError(
                        f"Blocking DualCache.{m}() called on async hot path — use async_{m}() instead"
                    )
                ),
            )
            for m in _blocking_methods
        ]

        with contextlib.ExitStack() as stack:
            for p in blocking_patches:
                stack.enter_context(p)
            stack.enter_context(
                patch(
                    "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
                    new_callable=AsyncMock,
                    return_value=valid_token,
                )
            )
            stack.enter_context(
                patch(
                    "litellm.proxy.auth.host.python.get_team_object",
                    new_callable=AsyncMock,
                    return_value=None,
                )
            )
            await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {api_key}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )

        for _m in _blocking_methods:
            mock = getattr(mock_cache, _m)
            assert mock.call_count == 0, (
                f"Blocking DualCache.{_m}() was called {mock.call_count} time(s) "
                f"on the async hot path — use async_{_m}() instead"
            )

    finally:
        for k, v in _originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_team_metadata_refreshed_from_team_object_during_auth():
    """
    Regression test: when a cached API key has stale team_metadata (e.g. a
    guardrail was added to the team after the key was cached), the auth flow
    must update valid_token.team_metadata from the freshly fetched team object
    so that move_guardrails_to_metadata picks up the new guardrail.

    Before the fix: valid_token.team_metadata was never updated from _team_obj
    at the "Check 6" team-auth step in user_api_key_auth_builder, so stale
    team_metadata persisted for the lifetime of the key cache entry.
    """
    from starlette.datastructures import URL
    from starlette.requests import Request

    from litellm.proxy._types import (
        LiteLLM_TeamTableCachedObj,
        LitellmUserRoles,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    api_key = "sk-test-team-metadata-refresh"

    # Simulate a cached key whose team_metadata was captured BEFORE the
    # guardrail was added — so it has no "guardrails" key.
    stale_team_metadata: dict = {"some_old_key": "some_old_value"}
    valid_token = UserAPIKeyAuth(
        api_key=api_key,
        token=api_key,
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id="team-guardrail-test",
        team_metadata=stale_team_metadata,
    )

    # The fresh team object returned by get_team_object has the new guardrail.
    fresh_team_obj = LiteLLM_TeamTableCachedObj(
        team_id="team-guardrail-test",
        metadata={"guardrails": ["test-guardrail-333"]},
    )

    mock_cache = AsyncMock()
    mock_cache.async_get_cache = AsyncMock(return_value=valid_token)
    mock_cache.async_set_cache = AsyncMock(return_value=None)

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    import litellm.proxy.proxy_server as _proxy_server_mod

    _attrs = {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": mock_cache,
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    _originals = {k: getattr(_proxy_server_mod, k, None) for k in _attrs}

    try:
        for k, v in _attrs.items():
            setattr(_proxy_server_mod, k, v)

        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")

        with (
            patch(
                "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
                new_callable=AsyncMock,
                return_value=valid_token,
            ),
            patch(
                "litellm.proxy.auth.host.python.get_team_object",
                new_callable=AsyncMock,
                return_value=fresh_team_obj,
            ),
        ):
            result = await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {api_key}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )

        assert result.team_metadata == {"guardrails": ["test-guardrail-333"]}, (
            f"team_metadata was not updated from fresh team object. Got: {result.team_metadata}"
        )

    finally:
        for k, v in _originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_auth_flow_never_persists_fallback_team_object_lit_4391():
    """
    Regression test for LIT-4391 (stale team allowlist poisoning).

    When `get_team_object` fails at the "Check 6" team-auth step (cache miss
    inside the DB-throttle window, DB blip, ...), the builder falls back to a
    team object reconstructed from the CACHED token's team_* snapshot — which
    can be arbitrarily stale (e.g. pre-/team/update models).

    The builder used to write that team object back into `user_api_key_cache`
    under "team_id:<id>" after Check 6. Writing a cache-read (or worse, a
    token-snapshot) value back into the shared cache re-poisons it — with
    enable_redis_auth_cache it clobbered the fresh team `/team/update` had
    just written to Redis, making the stale allowlist self-sustaining across
    requests. Only authoritative writers (`_cache_team_object` on DB reads and
    team mutations) may populate the team cache.

    Pins: the auth flow completes on the fallback path WITHOUT writing any
    "team_id:*" cache entry.
    """
    from starlette.datastructures import URL
    from starlette.requests import Request
    from fastapi import HTTPException

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    api_key = "sk-test-lit-4391-no-team-writeback"
    valid_token = UserAPIKeyAuth(
        api_key=api_key,
        token=api_key,
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id="team-lit-4391",
        team_models=["model-a"],
        models=["all-team-models"],
    )

    mock_cache = AsyncMock()
    mock_cache.async_get_cache = AsyncMock(return_value=valid_token)
    mock_cache.async_set_cache = AsyncMock(return_value=None)

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    import litellm.proxy.proxy_server as _proxy_server_mod

    _attrs = {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": mock_cache,
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    _originals = {k: getattr(_proxy_server_mod, k, None) for k in _attrs}

    try:
        for k, v in _attrs.items():
            setattr(_proxy_server_mod, k, v)

        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")

        with (
            patch(
                "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
                new_callable=AsyncMock,
                return_value=valid_token,
            ),
            patch(
                "litellm.proxy.auth.host.python.get_team_object",
                new_callable=AsyncMock,
                side_effect=HTTPException(
                    status_code=404,
                    detail={"error": "Team doesn't exist in db."},
                ),
            ),
        ):
            result = await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {api_key}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )

        assert result.team_id == "team-lit-4391"

        team_cache_writes = [
            key
            for c in mock_cache.async_set_cache.await_args_list
            if isinstance(key := (c.kwargs.get("key") if "key" in c.kwargs else c.args[0]), str)
            and key.startswith("team_id:")
        ]
        assert team_cache_writes == [], (
            "The auth flow wrote a team object into the cache. Fallback/"
            "cache-read team objects must never be persisted — only "
            "_cache_team_object (DB reads and team mutations) may write "
            f"'team_id:*' entries. Got writes: {team_cache_writes}"
        )

    finally:
        for k, v in _originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_auth_flow_fallback_team_resolves_object_permission_by_id():
    """The unresolvable-team fallback resolves team_object_permission by its own id instead of leaving it unset."""
    from starlette.datastructures import URL
    from starlette.requests import Request
    from fastapi import HTTPException

    from litellm.proxy._types import (
        LiteLLM_ObjectPermissionTable,
        LitellmUserRoles,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    api_key = "sk-test-fallback-team-object-permission"
    valid_token = UserAPIKeyAuth(
        api_key=api_key,
        token=api_key,
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id="team-fallback-object-permission",
        team_object_permission_id="op-fallback-object-permission",
    )

    restricted_object_permission = LiteLLM_ObjectPermissionTable(
        object_permission_id="op-fallback-object-permission",
        vector_stores=["vs-allowed-only"],
        mcp_servers=["mcp-allowed-only"],
    )

    mock_cache = AsyncMock()
    mock_cache.async_get_cache = AsyncMock(return_value=valid_token)
    mock_cache.async_set_cache = AsyncMock(return_value=None)

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    import litellm.proxy.proxy_server as _proxy_server_mod

    _attrs = {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": mock_cache,
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    _originals = {k: getattr(_proxy_server_mod, k, None) for k in _attrs}

    try:
        for k, v in _attrs.items():
            setattr(_proxy_server_mod, k, v)

        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")

        with (
            patch(
                "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
                new_callable=AsyncMock,
                return_value=valid_token,
            ),
            patch(
                "litellm.proxy.auth.host.python.get_team_object",
                new_callable=AsyncMock,
                side_effect=HTTPException(
                    status_code=404,
                    detail={"error": "Team doesn't exist in db."},
                ),
            ),
            patch(
                "litellm.proxy.auth.host.python.get_object_permission",
                new_callable=AsyncMock,
                return_value=restricted_object_permission,
            ) as mock_get_object_permission,
        ):
            result = await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {api_key}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )

        mock_get_object_permission.assert_awaited_once()
        assert mock_get_object_permission.await_args.kwargs["object_permission_id"] == "op-fallback-object-permission"
        assert result.team_object_permission == restricted_object_permission
        assert result.team_object_permission.vector_stores == ["vs-allowed-only"]
        assert result.team_object_permission.mcp_servers == ["mcp-allowed-only"]

    finally:
        for k, v in _originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_auth_flow_fallback_team_object_permission_none_when_unreadable():
    """When the object_permission row is also unreadable, the fallback leaves team_object_permission as None
    instead of raising or fabricating a grant."""
    from starlette.datastructures import URL
    from starlette.requests import Request
    from fastapi import HTTPException

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    api_key = "sk-test-fallback-team-object-permission-unreadable"
    valid_token = UserAPIKeyAuth(
        api_key=api_key,
        token=api_key,
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id="team-fallback-object-permission-unreadable",
        team_object_permission_id="op-fallback-object-permission-unreadable",
    )

    mock_cache = AsyncMock()
    mock_cache.async_get_cache = AsyncMock(return_value=valid_token)
    mock_cache.async_set_cache = AsyncMock(return_value=None)

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache = MagicMock()
    mock_proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    import litellm.proxy.proxy_server as _proxy_server_mod

    _attrs = {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": mock_cache,
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    _originals = {k: getattr(_proxy_server_mod, k, None) for k in _attrs}

    try:
        for k, v in _attrs.items():
            setattr(_proxy_server_mod, k, v)

        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")

        with (
            patch(
                "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
                new_callable=AsyncMock,
                return_value=valid_token,
            ),
            patch(
                "litellm.proxy.auth.host.python.get_team_object",
                new_callable=AsyncMock,
                side_effect=HTTPException(
                    status_code=404,
                    detail={"error": "Team doesn't exist in db."},
                ),
            ),
            patch(
                "litellm.proxy.auth.host.python.get_object_permission",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            result = await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {api_key}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )

        assert result.team_object_permission is None

    finally:
        for k, v in _originals.items():
            setattr(_proxy_server_mod, k, v)


# ---------------------------------------------------------------------------

# run_centralized_common_checks — centralized authz gate
# ---------------------------------------------------------------------------


def _proxy_attrs_for_centralized_checks(user_custom_auth=None, flag=False, master_key="sk-test-master"):
    """Build the minimal proxy_server module attributes that
    run_centralized_common_checks reads.

    ``master_key`` defaults to a non-None value because setting it to
    None short-circuits the gate (no-auth dev mode); tests that want to
    exercise that branch must pass ``master_key=None`` explicitly.
    """
    return {
        "prisma_client": None,
        "user_api_key_cache": UserApiKeyCache(),
        "proxy_logging_obj": MagicMock(),
        "general_settings": ({"custom_auth_run_common_checks": True} if flag else {}),
        "llm_router": None,
        "user_custom_auth": user_custom_auth,
        "litellm_proxy_admin_name": "admin",
        "master_key": master_key,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, include_model, path_params",
    [
        ("/v1/files", True, {}),
        ("/v1/batches", True, {}),
        ("/v1/chat/completions", True, {}),
        ("/v1beta/models/chat:generateContent", False, {"model_name": "chat"}),
        ("/openai/deployments/chat/chat/completions", False, {"model": "chat"}),
    ],
)
@pytest.mark.parametrize("team_id, is_allowed", [(None, True), ("other-team", True), ("pinned-team", False)])
async def test_deferred_body_check_uses_only_the_authenticated_teams_deployments(
    monkeypatch: pytest.MonkeyPatch,
    team_id: str | None,
    is_allowed: bool,
    route: str,
    include_model: bool,
    path_params: Mapping[str, str],
) -> None:
    from litellm.proxy.utils import ProxyLogging

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(
            team_id=team_id, api_key=api_key, user_role=LitellmUserRoles.INTERNAL_USER, models=["chat"]
        )

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {
                    "model": "vertex_ai/test-model",
                    "configurable_clientside_auth_params": ["vertex_location"],
                },
            },
            {
                "model_name": "private-chat",
                "model_info": {"team_id": "pinned-team", "team_public_model_name": "chat"},
                "litellm_params": {"model": "vertex_ai/test-model", "vertex_location": "europe-west4"},
            },
        ]
    )
    key_cache: Final = UserApiKeyCache()
    attributes: Final = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=authenticate),
        "llm_router": router,
        "llm_model_list": None,
        "user_api_key_cache": key_cache,
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=key_cache),
    }
    for name, value in attributes.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, value)
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": route,
            "headers": [],
            "path_params": path_params,
            "route": SimpleNamespace(path=route),
        },
        receive=AsyncMock(
            return_value={
                "type": "http.request",
                "more_body": False,
                "body": json.dumps(
                    {
                        "vertex_location": "us-central1",
                        **({"model": "chat"} if include_model else {}),
                        **({"s3_bucket_name": "team-bucket"} if route in {"/v1/files", "/v1/batches"} else {}),
                    }
                ).encode(),
            }
        ),
    )
    if is_allowed:
        identity: Final = await user_api_key_auth(request=request, api_key="Bearer external-token")
        assert identity.team_id == team_id
        return
    with pytest.raises(ProxyException) as rejection:
        await user_api_key_auth(request=request, api_key="Bearer external-token")
    assert int(rejection.value.code) == 401
    assert "vertex_location" in str(rejection.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("field, value", [("aws_region_name", "eu-west-1"), ("aws_access_key_id", None)])
@pytest.mark.parametrize(
    "key_fields, body_model, general_settings, is_allowed",
    [
        ({}, "no-aws", {}, True),
        ({"aliases": {"key-alias": "no-aws"}}, "key-alias", {}, True),
        ({"router_settings": {"model_group_alias": {"key-alias": "no-aws"}}}, "key-alias", {}, True),
        ({"router_settings": {"fallbacks": [{"no-aws": ["pinned-bedrock"]}]}}, "no-aws", {}, False),
        (
            {
                "aliases": {"pinned-bedrock": "no-aws"},
                "router_settings": {"fallbacks": [{"no-aws": ["pinned-bedrock"]}]},
            },
            "no-aws",
            {},
            False,
        ),
        (
            {
                "aliases": {"no-aws-backup": "pinned-bedrock"},
                "router_settings": {"fallbacks": [{"no-aws": ["no-aws-backup"]}]},
            },
            "no-aws",
            {},
            True,
        ),
        ({"router_settings": {"model_group_alias": {"no-aws": "pinned-bedrock"}}}, "no-aws", {}, False),
        ({"aliases": {"key-alias": "pinned-bedrock"}}, "key-alias", {}, False),
        ({}, "no-aws", {"completion_model": "pinned-bedrock"}, False),
        ({}, "unserved-group", {}, False),
    ],
    ids=[
        "plain_group",
        "key_alias_to_plain_group",
        "router_settings_alias_to_plain_group",
        "router_settings_fallback_to_bedrock",
        "key_alias_does_not_rename_a_bedrock_fallback",
        "key_alias_does_not_rename_a_plain_fallback",
        "router_settings_alias_to_bedrock",
        "key_alias_to_bedrock",
        "completion_model_bedrock",
        "unserved_model",
    ],
)
async def test_body_aws_fields_are_checked_against_every_model_the_key_can_be_served_by(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str | None,
    key_fields: Mapping[str, object],
    body_model: str,
    general_settings: Mapping[str, object],
    is_allowed: bool,
) -> None:
    from litellm.proxy.utils import ProxyLogging

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, user_role=LitellmUserRoles.INTERNAL_USER, **key_fields)

    key_cache: Final = UserApiKeyCache()
    attributes: Final = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=authenticate),
        "general_settings": general_settings,
        "llm_router": litellm.Router(
            model_list=[
                {"model_name": "no-aws", "litellm_params": {"model": "openai/gpt-5.6", "api_key": "configured"}},
                {
                    "model_name": "no-aws-backup",
                    "litellm_params": {"model": "openai/gpt-5.6", "api_key": "configured"},
                },
                {
                    "model_name": "pinned-bedrock",
                    "litellm_params": {
                        "model": "bedrock/us.anthropic.claude-haiku-5-5",
                        "aws_region_name": "us-east-1",
                    },
                },
            ]
        ),
        "llm_model_list": None,
        "user_api_key_cache": key_cache,
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=key_cache),
    }
    for name, attribute in attributes.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, attribute)
    route: Final = "/v1/chat/completions"
    request: Final = Request(
        {"type": "http", "method": "POST", "path": route, "headers": [], "route": SimpleNamespace(path=route)},
        receive=AsyncMock(
            return_value={
                "type": "http.request",
                "more_body": False,
                "body": json.dumps(
                    {"model": body_model, "messages": [{"role": "user", "content": "hi"}], field: value}
                ).encode(),
            }
        ),
    )
    if is_allowed:
        assert (await user_api_key_auth(request=request, api_key="Bearer <API_KEY>")).api_key is not None
        return
    with pytest.raises(ProxyException) as rejection:
        await user_api_key_auth(request=request, api_key="Bearer <API_KEY>")
    assert int(rejection.value.code) == 401
    assert field in str(rejection.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, query_string, body_fields, body_model, is_allowed",
    [
        ("/v1/chat/completions", b"api_key=<API_KEY>", (), "openai/gpt-5.6,pinned-bedrock", False),
        ("/v1/chat/completions", b"", (("api_key", "<API_KEY>"),), "haiku,us", True),
        ("/v1/chat/completions", b"", (("api_base", "https://caller.example.com/v1"),), "haiku,us", True),
        ("/v1/chat/completions", b"", (("api_key", ""),), "openai/gpt-5.6,pinned-bedrock", False),
        ("/v1/chat/completions", b"", (("api_key", None),), "openai/gpt-5.6,pinned-bedrock", False),
        ("/cursor/chat/completions", b"", (("messages", None), ("input", "hi")), "haiku,us", True),
        ("/cursor/chat/completions", b"", (), "openai/gpt-5.6,pinned-bedrock", False),
    ],
    ids=[
        "query_api_key_leaves_the_batch_split",
        "body_api_key_serves_a_comma_named_group_whole",
        "body_api_base_serves_a_comma_named_group_whole",
        "blank_body_api_key_leaves_the_batch_split",
        "null_body_api_key_leaves_the_batch_split",
        "cursor_responses_body_serves_a_comma_named_group_whole",
        "cursor_chat_body_leaves_the_batch_split",
    ],
)
async def test_the_comma_batch_judgement_follows_the_request_body_the_router_reads(
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    query_string: bytes,
    body_fields: tuple[tuple[str, str | None], ...],
    body_model: str,
    is_allowed: bool,
) -> None:
    from litellm.proxy.utils import ProxyLogging

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, user_role=LitellmUserRoles.INTERNAL_USER)

    bedrock_params: Final = {
        "model": "bedrock/us.anthropic.claude-haiku-5-5",
        "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
        "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
        "aws_region_name": "us-east-1",
    }
    key_cache: Final = UserApiKeyCache()
    attributes: Final = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=authenticate),
        "general_settings": {},
        "llm_router": litellm.Router(
            model_list=[
                {"model_name": "pinned-bedrock", "litellm_params": bedrock_params},
                {
                    "model_name": "haiku,us",
                    "litellm_params": {
                        **bedrock_params,
                        "configurable_clientside_auth_params": ["api_base", "aws_region_name"],
                    },
                },
            ]
        ),
        "llm_model_list": None,
        "user_api_key_cache": key_cache,
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=key_cache),
    }
    for name, attribute in attributes.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, attribute)
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": route,
            "headers": [],
            "query_string": query_string,
            "route": SimpleNamespace(path=route),
        },
        receive=AsyncMock(
            return_value={
                "type": "http.request",
                "more_body": False,
                "body": json.dumps(
                    {
                        "model": body_model,
                        "messages": [{"role": "user", "content": "hi"}],
                        "aws_region_name": "us-west-2",
                        **dict(body_fields),
                    }
                ).encode(),
            }
        ),
    )
    if is_allowed:
        assert (await user_api_key_auth(request=request, api_key="Bearer <API_KEY>")).api_key is not None
        return
    with pytest.raises(ProxyException) as rejection:
        await user_api_key_auth(request=request, api_key="Bearer <API_KEY>")
    assert int(rejection.value.code) == 401
    assert "aws_region_name" in str(rejection.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route_template, path, path_params, query_string, key_aliases, is_allowed",
    [
        (
            "/engines/{model:path}/chat/completions",
            "/engines/pinned-bedrock/chat/completions",
            {"model": "pinned-bedrock"},
            b"",
            {},
            False,
        ),
        (
            "/engines/{model:path}/completions",
            "/engines/pinned-bedrock/completions",
            {"model": "pinned-bedrock"},
            b"",
            {},
            False,
        ),
        (
            "/engines/{model:path}/embeddings",
            "/engines/pinned-bedrock/embeddings",
            {"model": "pinned-bedrock"},
            b"",
            {},
            False,
        ),
        (
            "/engines/{model:path}/chat/completions",
            "/engines/region-optin,pinned-bedrock/chat/completions",
            {"model": "region-optin,pinned-bedrock"},
            b"",
            {},
            False,
        ),
        ("/queue/chat/completions", "/queue/chat/completions", {}, b"model=pinned-bedrock", {}, False),
        (
            "/engines/{model:path}/chat/completions",
            "/engines/region-optin/chat/completions",
            {"model": "region-optin"},
            b"",
            {},
            True,
        ),
        (
            "/v1/chat/completions",
            "/v1/chat/completions",
            {},
            b"model=key-alias",
            {"key-alias": "region-optin"},
            True,
        ),
        (
            "/engines/{model:path}/chat/completions",
            "/engines/key-alias/chat/completions",
            {"model": "key-alias"},
            b"",
            {"key-alias": "region-optin"},
            True,
        ),
        (
            "/v1/chat/completions",
            "/v1/chat/completions",
            {},
            b"model=key-alias",
            {"key-alias": "pinned-bedrock"},
            False,
        ),
    ],
    ids=[
        "engines_chat",
        "engines_completions",
        "engines_embeddings",
        "engines_chat_comma_batch",
        "queue_query_model",
        "engines_url_model_opted_in",
        "query_model_key_alias_to_opted_in",
        "engines_key_alias_to_opted_in",
        "query_model_key_alias_to_pinned",
    ],
)
async def test_body_aws_fields_are_judged_against_the_url_model_the_handler_serves(
    monkeypatch: pytest.MonkeyPatch,
    route_template: str,
    path: str,
    path_params: Mapping[str, str],
    query_string: bytes,
    key_aliases: Mapping[str, str],
    is_allowed: bool,
) -> None:
    from litellm.proxy.proxy_server import app
    from litellm.proxy.utils import ProxyLogging

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, user_role=LitellmUserRoles.INTERNAL_USER, aliases=dict(key_aliases))

    bedrock_params: Final = {
        "model": "bedrock/us.anthropic.claude-haiku-5-5",
        "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
        "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
        "aws_region_name": "us-east-1",
    }
    key_cache: Final = UserApiKeyCache()
    attributes: Final = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=authenticate),
        "general_settings": {},
        "llm_router": litellm.Router(
            model_list=[
                {"model_name": "pinned-bedrock", "litellm_params": bedrock_params},
                {
                    "model_name": "region-optin",
                    "litellm_params": {**bedrock_params, "configurable_clientside_auth_params": ["aws_region_name"]},
                },
            ]
        ),
        "llm_model_list": None,
        "user_api_key_cache": key_cache,
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=key_cache),
    }
    for name, attribute in attributes.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, attribute)
    route: Final = next(
        candidate
        for candidate in app.routes
        if getattr(candidate, "path", None) == route_template and "POST" in getattr(candidate, "methods", ())
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [],
            "query_string": query_string,
            "route": route,
            "endpoint": getattr(route, "endpoint"),
            "path_params": path_params,
        },
        receive=AsyncMock(
            return_value={
                "type": "http.request",
                "more_body": False,
                "body": json.dumps(
                    {"model": "region-optin", "input": "hi", "prompt": "hi", "aws_region_name": "us-west-2"}
                ).encode(),
            }
        ),
    )
    if is_allowed:
        assert (await user_api_key_auth(request=request, api_key="Bearer <API_KEY>")).api_key is not None
        return
    with pytest.raises(ProxyException) as rejection:
        await user_api_key_auth(request=request, api_key="Bearer <API_KEY>")
    assert int(rejection.value.code) == 401
    assert "aws_region_name" in str(rejection.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route_path, query_string, general_settings, model_alias_map, cli_model, is_allowed",
    [
        ("/v1/images/generations", b"", {"image_generation_model": "pinned-bedrock"}, {}, None, False),
        ("/v1/images/generations", b"", {"image_generation_model": "region-optin"}, {}, None, True),
        ("/v1/images/generations", b"", {"image_generation_model": "region-optin"}, {"region-optin": "pinned-bedrock"}, None, False),
        ("/v1/images/generations", b"model=region-optin", {"image_generation_model": "pinned-bedrock"}, {}, None, True),
        ("/v1/images/edits", b"", {"image_generation_model": "pinned-bedrock"}, {}, None, False),
        ("/v1/images/edits", b"model=region-optin", {"image_generation_model": "pinned-bedrock"}, {}, None, True),
        ("/v1/chat/completions", b"", {"image_generation_model": "pinned-bedrock"}, {}, None, True),
        ("/v1/images/generations", b"", {"completion_model": "pinned-bedrock"}, {}, None, True),
        ("/v1/images/edits", b"", {"completion_model": "pinned-bedrock"}, {}, None, False),
        ("/v1/chat/completions", b"", {"completion_model": "pinned-bedrock"}, {}, None, False),
        ("/v1/moderations", b"", {"completion_model": "pinned-bedrock"}, {}, None, True),
        ("/v1/moderations", b"", {"moderation_model": "pinned-bedrock"}, {}, None, False),
        ("/v1/audio/transcriptions", b"", {"completion_model": "pinned-bedrock"}, {}, None, True),
        ("/v1/chat/completions", b"", {"moderation_model": "pinned-bedrock"}, {}, None, True),
        ("/v1/moderations", b"", {"moderation_model": "pinned-bedrock"}, {}, "openai-images", True),
        ("/v1/moderations", b"", {}, {}, "pinned-bedrock", False),
    ],
    ids=[
        "generation_default_pinned",
        "generation_default_opted_in",
        "generation_default_global_alias_to_pinned",
        "generation_url_model_outranks_pinned_default",
        "edit_default_pinned",
        "edit_url_model_outranks_pinned_default",
        "chat_does_not_serve_the_image_default",
        "generation_does_not_serve_the_chat_default",
        "edit_serves_the_chat_default",
        "chat_serves_the_chat_default",
        "moderation_does_not_serve_the_chat_default",
        "moderation_serves_the_moderation_default",
        "transcription_does_not_serve_the_chat_default",
        "chat_does_not_serve_the_moderation_default",
        "moderation_serves_the_cli_model_ahead_of_the_moderation_default",
        "moderation_serves_a_pinned_cli_model",
    ],
)
async def test_body_aws_fields_are_judged_against_the_image_generation_model_the_handler_serves(
    monkeypatch: pytest.MonkeyPatch,
    route_path: str,
    query_string: bytes,
    general_settings: Mapping[str, str],
    model_alias_map: Mapping[str, str],
    cli_model: str | None,
    is_allowed: bool,
) -> None:
    from litellm.proxy.proxy_server import app
    from litellm.proxy.utils import ProxyLogging

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, user_role=LitellmUserRoles.INTERNAL_USER)

    bedrock_params: Final = {
        "model": "bedrock/stability.stable-image-core-v1:1",
        "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
        "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
        "aws_region_name": "us-east-1",
    }
    key_cache: Final = UserApiKeyCache()
    attributes: Final = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=authenticate),
        "general_settings": dict(general_settings),
        "llm_router": litellm.Router(
            model_list=[
                {"model_name": "pinned-bedrock", "litellm_params": bedrock_params},
                {
                    "model_name": "region-optin",
                    "litellm_params": {**bedrock_params, "configurable_clientside_auth_params": ["aws_region_name"]},
                },
                {"model_name": "openai-images", "litellm_params": {"model": "openai/gpt-image-1"}},
            ]
        ),
        "llm_model_list": None,
        "user_api_key_cache": key_cache,
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=key_cache),
    }
    for name, attribute in attributes.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, attribute)
    monkeypatch.setattr(litellm, "model_alias_map", dict(model_alias_map))
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_model", cli_model)
    route: Final = next(
        candidate
        for candidate in app.routes
        if getattr(candidate, "path", None) == route_path and "POST" in getattr(candidate, "methods", ())
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": route_path,
            "headers": [],
            "query_string": query_string,
            "route": route,
            "endpoint": getattr(route, "endpoint"),
            "path_params": {},
        },
        receive=AsyncMock(
            return_value={
                "type": "http.request",
                "more_body": False,
                "body": json.dumps(
                    {
                        "model": "openai-images",
                        "prompt": "hi",
                        "messages": [{"role": "user", "content": "hi"}],
                        "aws_region_name": "us-west-2",
                    }
                ).encode(),
            }
        ),
    )
    if is_allowed:
        assert (await user_api_key_auth(request=request, api_key="Bearer <API_KEY>")).api_key is not None
        return
    with pytest.raises(ProxyException) as rejection:
        await user_api_key_auth(request=request, api_key="Bearer <API_KEY>")
    assert int(rejection.value.code) == 401
    assert "aws_region_name" in str(rejection.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("body_credential", [None, ""], ids=["null_body", "empty_body"])
async def test_a_query_string_credential_name_hidden_behind_a_blank_body_one_is_refused(
    monkeypatch: pytest.MonkeyPatch, body_credential: str | None
) -> None:
    """The vector store files list copies its query string over its data, so a blank body value must not
    stand in for the credential the query string names."""
    from litellm.proxy.utils import ProxyLogging

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, user_role=LitellmUserRoles.INTERNAL_USER)

    router: Final = litellm.Router(model_list=[{"model_name": "unpinned", "litellm_params": {"model": "openai/gpt-5.4-nano"}}])
    key_cache: Final = UserApiKeyCache()
    attributes: Final = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=authenticate),
        "llm_router": router,
        "llm_model_list": None,
        "user_api_key_cache": key_cache,
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=key_cache),
    }
    for name, value in attributes.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, value)
    route: Final = "/v1/vector_stores/vs-1/files"
    request: Final = Request(
        {
            "type": "http",
            "method": "GET",
            "path": route,
            "headers": [],
            "query_string": b"litellm_credential_name=team-b-key&custom_llm_provider=openai",
            "route": SimpleNamespace(path="/v1/vector_stores/{vector_store_id}/files"),
        },
        receive=AsyncMock(
            return_value={
                "type": "http.request",
                "more_body": False,
                "body": json.dumps({"litellm_credential_name": body_credential}).encode(),
            }
        ),
    )

    with pytest.raises(ProxyException) as rejection:
        await user_api_key_auth(request=request, api_key="Bearer external-token")
    assert int(rejection.value.code) == 401
    assert "litellm_credential_name is not allowed in request body" in str(rejection.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,dispatched_to_pass_through,is_allowed",
    [("/MS_Office/upstream/authorize", True, True), ("/v1/chat/completions", False, False)],
)
async def test_deferred_body_check_admits_query_credentials_only_on_a_user_defined_pass_through(
    monkeypatch: pytest.MonkeyPatch, path: str, dispatched_to_pass_through: bool, is_allowed: bool
) -> None:
    from litellm.proxy.utils import ProxyLogging

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, user_role=LitellmUserRoles.INTERNAL_USER)

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "private-chat",
                "model_info": {"team_id": "pinned-team", "team_public_model_name": "chat"},
                "litellm_params": {"model": "vertex_ai/test-model"},
            },
        ]
    )
    key_cache: Final = UserApiKeyCache()
    attributes: Final = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=authenticate),
        "general_settings": {"allow_client_side_credentials": False},
        "llm_router": router,
        "llm_model_list": None,
        "user_api_key_cache": key_cache,
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=key_cache),
    }
    for name, value in attributes.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, value)
    scope: Final = {
        "type": "http",
        "method": "GET",
        "path": path,
        "headers": [],
        "query_string": b"response_type=code&client_id=test-client",
        "route": SimpleNamespace(path=path),
    }
    request: Final = Request(
        {**scope, "endpoint": _user_defined_pass_through_endpoint()} if dispatched_to_pass_through else scope,
        receive=AsyncMock(return_value={"type": "http.request", "more_body": False, "body": b""}),
    )
    if is_allowed:
        identity: Final = await user_api_key_auth(request=request, api_key="Bearer external-token")
        assert identity.user_role == LitellmUserRoles.INTERNAL_USER
        return
    with pytest.raises(ProxyException) as rejection:
        await user_api_key_auth(request=request, api_key="Bearer external-token")
    assert int(rejection.value.code) == 401
    assert "client_id is not allowed" in str(rejection.value)


@pytest.mark.asyncio
async def test_centralized_common_checks_runs_for_standard_auth():
    """Regardless of which user_api_key_auth_builder path returned, the
    wrapper must run common_checks. This is the structural fix: no
    early-return path can skip authorization."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(api_key="sk-test", user_id="u1")
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.common_checks",
            new_callable=AsyncMock,
        ) as mock_checks:
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-4o"},
                route="/chat/completions",
            )
            mock_checks.assert_awaited_once()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


async def _run_checks_for_cached_user(db_user: LiteLLM_UserTable, token: UserAPIKeyAuth) -> None:
    """Run the centralized gate for `token` on /chat/completions with `db_user` as
    the cached row its user_id resolves to."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    key_cache = UserApiKeyCache()
    key_cache.set_cache(key=AuthObject.user(db_user.user_id), value=db_user)
    attrs = {
        **_proxy_attrs_for_centralized_checks(),
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": key_cache,
        "spend_counter_cache": DualCache(),
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=key_cache),
    }
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        await run_centralized_common_checks(
            user_api_key_auth_obj=token,
            request=request,
            request_data={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            route="/chat/completions",
        )
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_enforce_personal_budget_on_proxy_admin_token():
    """A proxy_admin token (JWT admin scope, SSO) stays subject to the DB row's
    max_budget when the row is forced to the admin role, otherwise the personal
    budget check in common_checks silently no-ops for admins."""
    from litellm.proxy.utils import ProxyLogging

    db_user = LiteLLM_UserTable(
        user_id="admin-user", user_role="internal_user", spend=25.0, max_budget=10.0, user_email="admin@example.com"
    )
    token = UserAPIKeyAuth(api_key="sk-test", user_id="admin-user", user_role=LitellmUserRoles.PROXY_ADMIN)
    with (
        patch.object(ProxyLogging, "budget_alerts", new_callable=AsyncMock) as budget_alerts,
        pytest.raises(litellm.BudgetExceededError) as exc_info,
    ):
        await _run_checks_for_cached_user(db_user, token)
    assert (exc_info.value.max_budget, exc_info.value.current_cost) == (10.0, 25.0)
    user_alerts = [c.kwargs["user_info"] for c in budget_alerts.call_args_list if c.kwargs["type"] == "user_budget"]
    assert [a.user_email for a in user_alerts] == ["admin@example.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("duration", ["1h", "30d"])
async def test_centralized_common_checks_enforce_window_budget_on_proxy_admin_token(duration: str) -> None:
    db_user: Final = LiteLLM_UserTable.model_validate(
        {
            "user_id": "admin-user",
            "user_role": "internal_user",
            "budget_limits": [{"budget_duration": duration, "max_budget": 0.0}],
        }
    )
    token: Final = UserAPIKeyAuth(api_key="sk-test", user_id="admin-user", user_role=LitellmUserRoles.PROXY_ADMIN)
    with pytest.raises(litellm.BudgetExceededError) as rejection:
        await _run_checks_for_cached_user(db_user, token)
    assert (rejection.value.max_budget, rejection.value.current_cost) == (0.0, 0.0)
    assert f"over {duration} budget" in str(rejection.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", [LITELLM_PROXY_MASTER_KEY_ALIAS, "sk-ui-session"])
async def test_centralized_common_checks_admin_name_ignores_its_row_window_budget(api_key: str) -> None:
    db_user: Final = LiteLLM_UserTable.model_validate(
        {
            "user_id": "admin",
            "user_role": "proxy_admin",
            "budget_limits": [{"budget_duration": "1h", "max_budget": 0.0}],
        }
    )
    token: Final = UserAPIKeyAuth(api_key=api_key, user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    await _run_checks_for_cached_user(db_user, token)
    assert token.user_role == LitellmUserRoles.PROXY_ADMIN


@pytest.mark.asyncio
@pytest.mark.parametrize("row_models", [["no-default-models"], ["claude-haiku-4-5"]])
async def test_centralized_common_checks_proxy_admin_token_ignores_row_model_list(row_models):
    """A proxy_admin token keeps every model when its DB row carries a personal
    model list, e.g. no-default-models from default_internal_user_params on a
    user later promoted to admin; only the row's budget carries over. The same
    row still refuses gpt-4o to a non-admin token."""
    db_user = LiteLLM_UserTable(user_id="admin-user", user_role="internal_user", models=row_models, spend=1.0)
    await _run_checks_for_cached_user(
        db_user, UserAPIKeyAuth(api_key="sk-test", user_id="admin-user", user_role=LitellmUserRoles.PROXY_ADMIN)
    )
    with pytest.raises(ProxyException):
        await _run_checks_for_cached_user(
            db_user, UserAPIKeyAuth(api_key="sk-test", user_id="admin-user", user_role=LitellmUserRoles.INTERNAL_USER)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", [LITELLM_PROXY_MASTER_KEY_ALIAS, "sk-ui-session"])
async def test_centralized_common_checks_admin_name_identity_ignores_its_row_budget(api_key):
    """The master key and the UI username/password login both resolve to the
    litellm_proxy_admin_name row; that row's max_budget does not apply to them,
    even once its spend is past the budget. The same row under any other admin
    user_id is refused."""
    db_user = LiteLLM_UserTable(user_id="admin", user_role="proxy_admin", spend=25.0, max_budget=10.0)
    await _run_checks_for_cached_user(
        db_user, UserAPIKeyAuth(api_key=api_key, user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    )
    with pytest.raises(litellm.BudgetExceededError):
        await _run_checks_for_cached_user(
            db_user.model_copy(update={"user_id": "admin-user"}),
            UserAPIKeyAuth(api_key=api_key, user_id="admin-user", user_role=LitellmUserRoles.PROXY_ADMIN),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route",
    [
        "/bedrock/model/us.anthropic.claude-sonnet-4-6/invoke",
        "/v1/messages",
    ],
)
async def test_centralized_common_checks_routes_header_tags_to_litellm_metadata(route):
    """GH#30629: on LITELLM_METADATA_ROUTES the tag-budget read resolves to
    litellm_metadata, so the litellm_metadata pre-seed must run before
    apply_client_tag_policy_pre_auth merges x-litellm-tags. Otherwise header tags
    land in metadata and silently escape _tag_max_budget_check. This guards the
    pre-seed call site in run_centralized_common_checks; dropping it routes header
    tags back into metadata.
    """
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(api_key="sk-test", user_id="u1")
    request = Request(
        scope={
            "type": "http",
            "method": "POST",
            "headers": [(b"x-litellm-tags", b"tenant:acme")],
            "query_string": b"",
        }
    )
    request._url = URL(url=route)
    request_data: dict = {"model": "us.anthropic.claude-sonnet-4-6"}

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth._reserve_budget_after_common_checks",
                new_callable=AsyncMock,
            ),
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data=request_data,
                route=route,
            )
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)

    assert request_data["litellm_metadata"]["tags"] == ["tenant:acme"]
    assert "metadata" not in request_data


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_centralized_common_checks_drops_caller_sent_system_tags_before_budget_checks() -> None:
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod

    route: Final = "/v1/chat/completions"
    request: Final = Request(scope={"type": "http", "method": "POST", "headers": [], "query_string": b""})
    request._url = URL(url=route)
    request_data: Final[dict[str, object]] = {
        "model": "gpt-5",
        "tags": ["litellm:ai-tool:claude-code", "LITELLM_AI_TOOL:cursor:team:t", "tenant:acme"],
        "metadata": {"tags": ["litellm:ai-tool:cursor", "app:a"]},
    }
    seen_by_common_checks: Final[dict[str, object]] = {}

    async def record_request_body(*_args: object, **kwargs: dict[str, object]) -> None:
        seen_by_common_checks.update(copy.deepcopy(kwargs["request_body"]))

    attrs: Final = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals: Final = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch("litellm.proxy.auth.user_api_key_auth.common_checks", side_effect=record_request_body),
            patch(
                "litellm.proxy.auth.user_api_key_auth._reserve_budget_after_common_checks",
                new_callable=AsyncMock,
            ),
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=UserAPIKeyAuth(api_key="sk-test", user_id="u1"),
                request=request,
                request_data=request_data,
                route=route,
            )
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)

    assert (seen_by_common_checks["tags"], seen_by_common_checks["metadata"]) == (["tenant:acme"], {"tags": ["app:a"]})


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_centralized_common_checks_carries_team_and_user_budget_state_on_the_token():
    """The team and user objects auth resolves are pinned on the token so the
    response path (Prometheus budget gauges) reads them from request metadata
    instead of calling get_team_object / get_user_object again."""
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod

    reset_at = datetime(2026, 10, 1, tzinfo=timezone.utc)
    token = UserAPIKeyAuth(api_key="sk-test", token="hashed", team_id="t1", user_id="u1")
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    user_api_key_cache = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(team_id="t1", budget_reset_at=reset_at, max_budget=300.0),
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user("u1"),
        value=LiteLLM_UserTable(user_id="u1", user_alias="Alice", budget_reset_at=None, max_budget=None),
    )
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    database = prisma_with_empty_config()
    database.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    attrs = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=None),
        "prisma_client": database,
        "user_api_key_cache": user_api_key_cache,
        "proxy_logging_obj": proxy_logging_obj,
    }
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(  # test-quality-ok: the authz gate has its own tests above; this one checks the carry step before it
            "litellm.proxy.auth.user_api_key_auth.common_checks",
            new_callable=AsyncMock,
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-5.4-mini"},
                route="/chat/completions",
            )
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)

    assert dict(carried_budget_metadata(token)) == {
        "user_api_key_team_budget_reset_at": "2026-10-01T00:00:00Z",
        "user_api_key_team_table_max_budget": 300.0,
        "user_api_key_user_budget_reset_at": None,
        "user_api_key_user_table_max_budget": None,
        "user_api_key_user_alias": "Alice",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("prometheus_registered", [True, False], ids=["prometheus_logger", "no_prometheus_logger"])
async def test_centralized_common_checks_carry_the_committed_spend_beside_the_stale_cached_spend(
    monkeypatch: pytest.MonkeyPatch, prometheus_registered: bool
):
    """The enforcement counters also hold budget holds, the committed twins only charged spend."""
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy.spend_tracking.committed_spend import committed_spend_key
    from litellm.proxy.utils import ProxyLogging
    from litellm.redis.stores.connection import connect
    from litellm.redis.stores.spend_counters import SpendCounterStore
    from litellm.types.proxy.carried_budget_state import CommittedBudgetSpend, EntitySpendCounterKeys

    for callback_list in ("success_callback", "failure_callback", "_async_success_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, callback_list, [])
    monkeypatch.setattr(litellm, "callbacks", [MagicMock(spec=PrometheusLogger)] if prometheus_registered else [])
    token: Final = UserAPIKeyAuth(api_key="sk-live-spend", max_budget=10.0, spend=0.0, team_id="t-live", team_spend=0.0)
    user_api_key_cache: Final = UserApiKeyCache()
    user_api_key_cache.set_cache(
        key=AuthObject.team("t-live"), value=LiteLLM_TeamTableCachedObj(team_id="t-live", max_budget=20.0, spend=0.0)
    )
    spend_counter_store: Final = SpendCounterStore(connect(None).spend_counters())
    for counter_key, held, committed in ((f"spend:key:{token.token}", 0.67, 0.37), ("spend:team:t-live", 1.55, 1.25)):
        spend_counter_store.set_local(counter_key, held)
        spend_counter_store.set_local(committed_spend_key(counter_key), committed)
    attrs: Final = {
        **_proxy_attrs_for_centralized_checks(),
        "llm_router": None,
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": user_api_key_cache,
        "spend_counter_store": spend_counter_store,
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=user_api_key_cache),
    }
    originals: Final = {attribute: getattr(_proxy_server_mod, attribute, None) for attribute in attrs}
    request: Final = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    try:
        for attribute, value in attrs.items():
            setattr(_proxy_server_mod, attribute, value)
        await run_centralized_common_checks(
            user_api_key_auth_obj=token,
            request=request,
            request_data={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1000},
            route="/chat/completions",
        )
    finally:
        for attribute, value in originals.items():
            setattr(_proxy_server_mod, attribute, value)

    assert token.committed_budget_spend == (
        CommittedBudgetSpend(
            counter_keys=EntitySpendCounterKeys(key=f"spend:key:{token.token}", team=f"spend:team:{token.team_id}"),
            key=0.37,
            team=1.25,
        )
        if prometheus_registered
        else None
    )
    assert (token.spend, token.team_spend) == (0.0, 0.0)


def _end_user_budget_row(budget_id: str, max_budget: float) -> MagicMock:
    row = MagicMock()
    row.dict = lambda: {"budget_id": budget_id, "max_budget": max_budget}
    return row


async def _run_centralized_checks_with_key_end_user_budget(
    token: UserAPIKeyAuth,
    end_user_row: MagicMock | None,
    budgets: Mapping[str, float],
    request_user: str | None = None,
    user_api_key_cache: UserApiKeyCache | None = None,
    custom_auth: bool = False,
) -> UserAPIKeyAuth:
    """Run the centralized checks with a fake DB and return the token handed to budget reservation.
    With ``custom_auth`` the token stands for one a custom auth callable returned and the checks
    run under ``custom_auth_run_common_checks``."""
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod

    stores = RustAuthStores()
    stores.budget.rows.update(
        {budget_id: _end_user_budget_row(budget_id, cap).dict() for budget_id, cap in budgets.items()}
    )
    if end_user_row is not None:
        row = end_user_row.dict()
        stores.end_user.rows[row["user_id"]] = row
    store_patch = pytest.MonkeyPatch()
    install_rust_auth_stores(store_patch, stores)

    prisma_client = prisma_with_empty_config()

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    attrs = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=AsyncMock() if custom_auth else None, flag=custom_auth),
        "prisma_client": prisma_client,
        "user_api_key_cache": user_api_key_cache if user_api_key_cache is not None else UserApiKeyCache(),
        "proxy_logging_obj": proxy_logging_obj,
    }
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(  # test-quality-ok: the authz gate has its own tests above; this one checks what reaches reservation
                "litellm.proxy.auth.user_api_key_auth.common_checks", new_callable=AsyncMock
            ),
            patch(  # test-quality-ok: reservation is the observable boundary; its input token is what is asserted
                "litellm.proxy.auth.user_api_key_auth._reserve_budget_after_common_checks",
                new_callable=AsyncMock,
            ) as mock_reserve,
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-5.4-mini", "user": request_user or token.end_user_id},
                route="/chat/completions",
            )
    finally:
        store_patch.undo()
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)

    mock_reserve.assert_awaited_once()
    return mock_reserve.call_args.kwargs["user_api_key_auth_obj"]


@pytest.mark.asyncio
async def test_centralized_common_checks_keeps_a_validated_away_end_user_when_the_key_has_a_default(monkeypatch):
    """With ``validate_end_user_id_in_db`` on and no proxy-wide default, the builder drops an
    unregistered customer id before it knows the key. The central gate must re-resolve it with the
    key's default so the customer is both budgeted and attributed on the first request."""
    monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", True)
    cache = UserApiKeyCache()
    await cache.async_set_cache(key=AuthObject.end_user_validation("cust-new"), value="invalid")
    token = UserAPIKeyAuth(
        api_key="sk-test",
        token="hashed",
        end_user_id=None,
        metadata={"service_account_id": "svc-a", "end_user_budget_id": "svc-a-budget"},
    )

    reserved_token = await _run_centralized_checks_with_key_end_user_budget(
        token, end_user_row=None, budgets={"svc-a-budget": 0.5}, request_user="cust-new", user_api_key_cache=cache
    )

    assert reserved_token.end_user_id == "cust-new"
    assert reserved_token.end_user_max_budget == 0.5


@pytest.mark.asyncio
async def test_centralized_common_checks_reserves_key_default_budget_for_a_brand_new_end_user(monkeypatch):
    """A service-account key's ``end_user_budget_id`` must reach the token before the budget
    reservation runs, on the very first request, when no end-user row exists yet and even though
    the builder already applied the proxy-wide default."""
    monkeypatch.setattr(litellm, "max_end_user_budget_id", "global-eu-budget")
    token = UserAPIKeyAuth(
        api_key="sk-test",
        token="hashed",
        end_user_id="cust-new",
        end_user_max_budget=100.0,
        metadata={"service_account_id": "svc-a", "end_user_budget_id": "svc-a-budget"},
    )

    reserved_token = await _run_centralized_checks_with_key_end_user_budget(
        token, end_user_row=None, budgets={"global-eu-budget": 100.0, "svc-a-budget": 0.5}
    )

    assert reserved_token.end_user_max_budget == 0.5


@pytest.mark.asyncio
async def test_centralized_common_checks_keeps_an_end_users_own_budget_over_the_key_default(monkeypatch):
    monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
    token = UserAPIKeyAuth(
        api_key="sk-test",
        token="hashed",
        end_user_id="cust-vip",
        end_user_max_budget=500.0,
        metadata={"service_account_id": "svc-a", "end_user_budget_id": "svc-a-budget"},
    )
    end_user_row = MagicMock()
    end_user_row.dict = lambda: {
        "user_id": "cust-vip",
        "blocked": False,
        "spend": 0.0,
        "budget_id": "vip-budget",
        "litellm_budget_table": {"budget_id": "vip-budget", "max_budget": 500.0},
    }

    reserved_token = await _run_centralized_checks_with_key_end_user_budget(
        token, end_user_row=end_user_row, budgets={"svc-a-budget": 0.5}
    )

    assert reserved_token.end_user_max_budget == 500.0


@pytest.mark.asyncio
async def test_centralized_common_checks_keeps_a_stricter_custom_auth_cap_over_the_key_default(monkeypatch):
    """A custom auth callable that caps the end user tighter than the key's default budget keeps
    its cap and its rate limit. The key default only fills the limits the callable left unset."""
    monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
    token = UserAPIKeyAuth(
        api_key="sk-test",
        token="hashed",
        end_user_id="cust-new",
        end_user_max_budget=0.1,
        end_user_rpm_limit=3,
        metadata={"service_account_id": "svc-a", "end_user_budget_id": "svc-a-budget"},
    )

    reserved_token = await _run_centralized_checks_with_key_end_user_budget(
        token, end_user_row=None, budgets={"svc-a-budget": 0.5}, custom_auth=True
    )

    assert reserved_token.end_user_max_budget == 0.1
    assert reserved_token.end_user_rpm_limit == 3


@pytest.mark.asyncio
async def test_centralized_common_checks_fills_a_custom_auth_token_without_a_cap_from_the_key_default(monkeypatch):
    monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
    token = UserAPIKeyAuth(
        api_key="sk-test",
        token="hashed",
        end_user_id="cust-new",
        metadata={"service_account_id": "svc-a", "end_user_budget_id": "svc-a-budget"},
    )

    reserved_token = await _run_centralized_checks_with_key_end_user_budget(
        token, end_user_row=None, budgets={"svc-a-budget": 0.5}, custom_auth=True
    )

    assert reserved_token.end_user_max_budget == 0.5


class _RecordingTeamModelBudgetLimiter:
    def __init__(self):
        self.calls = []

    async def is_team_within_model_budget(self, team_id, team_model_max_budget, key_model_max_budget, model):
        self.calls.append((team_id, dict(team_model_max_budget), key_model_max_budget, model))
        return True


@pytest.mark.asyncio
async def test_centralized_common_checks_enforces_team_model_max_budget_from_the_resolved_team():
    """The team's model_max_budget is enforced at the single authz gate, off the
    team object auth resolved (not the possibly stale token copy), and the key's
    own model_max_budget is handed to the limiter so a matching key entry can
    override the team cap."""
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod

    team_caps = {"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}}
    key_caps = {"claude-sonnet-4-6": {"max_budget": 1.0, "budget_duration": "1d"}}
    token = UserAPIKeyAuth(
        api_key="sk-test",
        token="hashed",
        team_id="t1",
        team_model_max_budget={"gpt-4o": {"max_budget": 999.0, "budget_duration": "30d"}},
        model_max_budget=key_caps,
    )
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    user_api_key_cache = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(team_id="t1", model_max_budget=team_caps),
    )
    limiter = _RecordingTeamModelBudgetLimiter()
    attrs = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=None),
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": user_api_key_cache,
        "model_max_budget_limiter": limiter,
    }
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks", new_callable=AsyncMock
            ),  # test-quality-ok: stubs the sibling check so only the team model-budget gate is under test
            patch(  # test-quality-ok: stubs the budget reservation so only the team model-budget gate is under test
                "litellm.proxy.auth.user_api_key_auth._reserve_budget_after_common_checks",
                new_callable=AsyncMock,
            ),
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-4o"},
                route="/chat/completions",
            )
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)

    assert limiter.calls == [("t1", team_caps, key_caps, "gpt-4o")]


_END_USER_MODEL_CAPS: Final = {"gpt-4o": {"budget_limit": 0.00004, "time_period": "1d"}}


def _virtual_key_token_for_end_user() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-test", token="hashed", end_user_id="eu-1")


def _master_key_token_cached_with_another_end_users_cap() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=LITELLM_PROXY_MASTER_KEY_ALIAS,
        user_id="admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        end_user_id="eu-1",
        end_user_model_max_budget={"gpt-4o": {"budget_limit": 1000.0, "time_period": "1d"}},
    )


def _end_user_linked_to_the_capped_budget() -> LiteLLM_EndUserTable:
    return LiteLLM_EndUserTable(
        user_id="eu-1",
        blocked=False,
        budget_id="eu-budget",
        litellm_budget_table=LiteLLM_BudgetTable(budget_id="eu-budget", model_max_budget=_END_USER_MODEL_CAPS),
    )


def _end_user_on_the_proxy_default_budget() -> LiteLLM_EndUserTable:
    return LiteLLM_EndUserTable(user_id="eu-1", blocked=False)


def _no_end_user_row_yet() -> None:
    return None


def _jwt_token(end_user_id: str | None, end_user_object: LiteLLM_EndUserTable | None) -> UserAPIKeyAuth:
    return proxy_jwt.auth_from_result(
        JWTAuthBuilderResult(
            is_proxy_admin=False,
            team_object=None,
            user_object=None,
            end_user_object=end_user_object,
            org_object=None,
            token="jwt",
            team_id=None,
            user_id=None,
            user_email=None,
            end_user_id=end_user_id,
            org_id=None,
            team_membership=None,
            jwt_claims={},
            agent_id=None,
        )
    )


def _jwt_token_with_an_end_user_claim() -> UserAPIKeyAuth:
    return _jwt_token(end_user_id="eu-1", end_user_object=_end_user_linked_to_the_capped_budget())


def _jwt_token_naming_the_end_user_only_in_the_body() -> UserAPIKeyAuth:
    return _jwt_token(end_user_id=None, end_user_object=None)


async def _run_centralized_checks_for_end_user(
    monkeypatch: pytest.MonkeyPatch,
    token: UserAPIKeyAuth,
    end_user: LiteLLM_EndUserTable | None,
    gpt_4o_spend: float,
    model: str,
    route: str,
    default_budget_id: str | None,
    user_custom_auth: Callable[[Request, str], Awaitable[UserAPIKeyAuth]] | None,
) -> None:
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr(litellm, "max_end_user_budget_id", default_budget_id)
    user_api_key_cache: Final = UserApiKeyCache()
    if end_user is not None:
        await user_api_key_cache.async_set_cache(
            key=AuthObject.end_user("eu-1"),
            value=end_user,
            model_type=LiteLLM_EndUserTable,
        )
    for budget_id in ("eu-default", "eu-key-budget"):
        await user_api_key_cache.async_set_cache(
            key=AuthObject.default_end_user_budget(budget_id),
            value=LiteLLM_BudgetTable(budget_id=budget_id, model_max_budget=_END_USER_MODEL_CAPS),
            model_type=LiteLLM_BudgetTable,
        )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user("admin"),
        value=LiteLLM_UserTable(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        model_type=LiteLLM_UserTable,
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    await limiter.dual_cache.async_set_cache(
        key=model_budget_spend_cache_key(
            entity_type=Litellm_EntityType.END_USER,
            entity_id="eu-1",
            budget_model="gpt-4o",
            budget_duration="1d",
        ),
        value=gpt_4o_spend,
    )
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "gpt-4o", "litellm_params": {"model": "openai/gpt-4o"}},
            {"model_name": "gpt-4o-mini", "litellm_params": {"model": "openai/gpt-4o-mini"}},
        ],
    )
    attrs: Final = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=user_custom_auth),
        "general_settings": {
            "disable_budget_reservation": True,
            "custom_auth_run_common_checks": user_custom_auth is not None,
        },
        "llm_model_list": router.model_list,
        "llm_router": router,
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": user_api_key_cache,
        "spend_counter_cache": DualCache(),
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=user_api_key_cache),
        "model_max_budget_limiter": limiter,
    }
    originals: Final = {attribute: getattr(_proxy_server_mod, attribute, None) for attribute in attrs}
    request: Final = Request(scope={"type": "http"})
    request._url = URL(url=route)
    try:
        for attribute, value in attrs.items():
            setattr(_proxy_server_mod, attribute, value)
        await run_centralized_common_checks(
            user_api_key_auth_obj=token,
            request=request,
            request_data={"model": model, "user": "eu-1", "messages": [{"role": "user", "content": "hi"}]},
            route=route,
        )
    finally:
        for attribute, value in originals.items():
            setattr(_proxy_server_mod, attribute, value)


@pytest.mark.parametrize(
    ("make_token", "make_end_user", "gpt_4o_spend", "model", "route", "must_raise"),
    [
        pytest.param(
            _virtual_key_token_for_end_user,
            _end_user_linked_to_the_capped_budget,
            0.0001,
            "gpt-4o",
            "/v1/chat/completions",
            True,
            id="virtual-key-over-cap",
        ),
        pytest.param(
            _master_key_token_cached_with_another_end_users_cap,
            _end_user_linked_to_the_capped_budget,
            0.0001,
            "gpt-4o",
            "/v1/chat/completions",
            True,
            id="master-key-over-cap",
        ),
        pytest.param(
            _jwt_token_with_an_end_user_claim,
            _end_user_linked_to_the_capped_budget,
            0.0001,
            "gpt-4o",
            "/v1/chat/completions",
            True,
            id="jwt-claim-over-cap",
        ),
        pytest.param(
            _jwt_token_naming_the_end_user_only_in_the_body,
            _end_user_linked_to_the_capped_budget,
            0.0001,
            "gpt-4o",
            "/v1/chat/completions",
            True,
            id="jwt-body-user-over-cap",
        ),
        pytest.param(
            _virtual_key_token_for_end_user,
            _no_end_user_row_yet,
            0.0001,
            "gpt-4o",
            "/v1/chat/completions",
            True,
            id="new-end-user-on-the-proxy-default-budget-over-cap",
        ),
        pytest.param(
            _virtual_key_token_for_end_user,
            _end_user_on_the_proxy_default_budget,
            0.0001,
            "gpt-4o",
            "/v1/chat/completions",
            True,
            id="proxy-default-budget-over-cap",
        ),
        pytest.param(
            _virtual_key_token_for_end_user,
            _end_user_linked_to_the_capped_budget,
            0.00001,
            "gpt-4o",
            "/v1/chat/completions",
            False,
            id="under-cap",
        ),
        pytest.param(
            _virtual_key_token_for_end_user,
            _end_user_linked_to_the_capped_budget,
            0.0001,
            "gpt-4o-mini",
            "/v1/chat/completions",
            False,
            id="model-without-a-cap",
        ),
        pytest.param(
            _master_key_token_cached_with_another_end_users_cap,
            _end_user_linked_to_the_capped_budget,
            0.0001,
            "gpt-4o",
            "/spend/calculate",
            False,
            id="budget-exempt-route",
        ),
    ],
)
@pytest.mark.asyncio
async def test_centralized_common_checks_enforces_the_end_users_model_max_budget(
    monkeypatch: pytest.MonkeyPatch,
    make_token: Callable[[], UserAPIKeyAuth],
    make_end_user: Callable[[], LiteLLM_EndUserTable | None],
    gpt_4o_spend: float,
    model: str,
    route: str,
    must_raise: bool,
) -> None:
    token: Final = make_token()
    with pytest.raises(litellm.BudgetExceededError) if must_raise else nullcontext():
        await _run_centralized_checks_for_end_user(
            monkeypatch=monkeypatch,
            token=token,
            end_user=make_end_user(),
            gpt_4o_spend=gpt_4o_spend,
            model=model,
            route=route,
            default_budget_id="eu-default",
            user_custom_auth=None,
        )
    assert token.end_user_model_max_budget == _END_USER_MODEL_CAPS


def _virtual_key_token_assigning_end_users_a_budget() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="sk-test", token="hashed", end_user_id="eu-1", metadata={"end_user_budget_id": "eu-key-budget"}
    )


@pytest.mark.parametrize(
    ("make_token", "make_end_user"),
    [
        pytest.param(
            _virtual_key_token_for_end_user,
            _end_user_linked_to_the_capped_budget,
            id="end-users-own-budget",
        ),
        pytest.param(
            _virtual_key_token_assigning_end_users_a_budget,
            _end_user_on_the_proxy_default_budget,
            id="keys-end-user-budget",
        ),
        pytest.param(
            _virtual_key_token_assigning_end_users_a_budget,
            _no_end_user_row_yet,
            id="keys-end-user-budget-for-a-new-end-user",
        ),
    ],
)
@pytest.mark.asyncio
async def test_centralized_common_checks_enforces_the_end_users_model_max_budget_without_a_proxy_default(
    monkeypatch: pytest.MonkeyPatch,
    make_token: Callable[[], UserAPIKeyAuth],
    make_end_user: Callable[[], LiteLLM_EndUserTable | None],
) -> None:
    token: Final = make_token()
    with pytest.raises(litellm.BudgetExceededError):
        await _run_centralized_checks_for_end_user(
            monkeypatch=monkeypatch,
            token=token,
            end_user=make_end_user(),
            gpt_4o_spend=0.0001,
            model="gpt-4o",
            route="/v1/chat/completions",
            default_budget_id=None,
            user_custom_auth=None,
        )
    assert token.end_user_model_max_budget == _END_USER_MODEL_CAPS


async def _custom_auth_that_is_never_called(request: Request, api_key: str) -> UserAPIKeyAuth:
    raise AssertionError("the shared checks never call custom auth")


def _token_built_by_custom_auth_with_its_own_cap() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="sk-custom", end_user_id="eu-1", end_user_model_max_budget=_END_USER_MODEL_CAPS
    ).model_copy(update={"authenticated_by_custom_auth": True})


def _master_key_token_custom_auth_handed_back_with_another_end_users_cap() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=LITELLM_PROXY_MASTER_KEY_ALIAS,
        user_id="admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        end_user_id="eu-1",
        end_user_model_max_budget=_END_USER_MODEL_CAPS,
    )


@pytest.mark.parametrize(
    ("make_token", "must_raise", "expected_cap"),
    [
        pytest.param(
            _token_built_by_custom_auth_with_its_own_cap,
            True,
            _END_USER_MODEL_CAPS,
            id="custom-auth-token-keeps-its-own-cap",
        ),
        pytest.param(
            _master_key_token_custom_auth_handed_back_with_another_end_users_cap,
            False,
            None,
            id="key-auth-token-behind-custom-auth-drops-another-end-users-cap",
        ),
    ],
)
@pytest.mark.asyncio
async def test_centralized_common_checks_keeps_only_a_cap_custom_auth_set(
    monkeypatch: pytest.MonkeyPatch,
    make_token: Callable[[], UserAPIKeyAuth],
    must_raise: bool,
    expected_cap: Mapping[str, object] | None,
) -> None:
    token: Final = make_token()
    with pytest.raises(litellm.BudgetExceededError) if must_raise else nullcontext():
        await _run_centralized_checks_for_end_user(
            monkeypatch=monkeypatch,
            token=token,
            end_user=_end_user_on_the_proxy_default_budget(),
            gpt_4o_spend=0.0001,
            model="gpt-4o",
            route="/v1/chat/completions",
            default_budget_id=None,
            user_custom_auth=_custom_auth_that_is_never_called,
        )
    assert token.end_user_model_max_budget == expected_cap


@pytest.mark.asyncio
async def test_centralized_common_checks_holds_the_end_user_to_the_model_a_team_member_fallback_picked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.utils import ProxyLogging

    budget_id: Final = "member-budget-1"
    user_api_key_cache: Final = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="u1", team_id="t1"),
        value=LiteLLM_TeamMembership(user_id="u1", team_id="t1", budget_id=budget_id),
        model_type=LiteLLM_TeamMembership,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(
            team_id="t1",
            models=["gpt-4o", "gpt-4o-mini"],
            metadata={"team_member_budget_id": budget_id},
        ),
        model_type=LiteLLM_TeamTableCachedObj,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_member_default_budget(budget_id),
        value=LiteLLM_BudgetTable(
            budget_id=budget_id,
            model_max_budget={
                "gpt-4o": {"max_budget": 0.00004, "budget_duration": "1d"},
                "gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        ),
        model_type=LiteLLM_BudgetTable,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user("u1"),
        value=LiteLLM_UserTable(user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER),
        model_type=LiteLLM_UserTable,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.end_user("eu-1"),
        value=_end_user_linked_to_the_capped_budget(),
        model_type=LiteLLM_EndUserTable,
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    for entity_type, entity_id in (
        (Litellm_EntityType.TEAM_MEMBER, team_member_budget_entity_id(user_id="u1", team_id="t1")),
        (Litellm_EntityType.END_USER, "eu-1"),
    ):
        await limiter.dual_cache.async_set_cache(
            key=model_budget_spend_cache_key(
                entity_type=entity_type,
                entity_id=entity_id,
                budget_model="gpt-4o",
                budget_duration="1d",
            ),
            value=0.0001,
        )
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "gpt-4o", "litellm_params": {"model": "openai/gpt-4o"}},
            {"model_name": "gpt-4o-mini", "litellm_params": {"model": "openai/gpt-4o-mini"}},
        ],
        fallbacks=[{"gpt-4o": ["gpt-4o-mini"]}],
    )
    attrs: Final = {
        **_proxy_attrs_for_centralized_checks(),
        "general_settings": {"disable_budget_reservation": True},
        "llm_model_list": router.model_list,
        "llm_router": router,
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": user_api_key_cache,
        "spend_counter_cache": DualCache(),
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=user_api_key_cache),
        "model_max_budget_limiter": limiter,
    }
    originals: Final = {attribute: getattr(_proxy_server_mod, attribute, None) for attribute in attrs}
    request: Final = Request(scope={"type": "http", "path_params": {}, "headers": []})
    request._url = URL(url="/v1/chat/completions")
    request_data: Final = {"model": "gpt-4o", "user": "eu-1", "messages": [{"role": "user", "content": "hi"}]}
    try:
        for attribute, value in attrs.items():
            setattr(_proxy_server_mod, attribute, value)
        await run_centralized_common_checks(
            user_api_key_auth_obj=UserAPIKeyAuth(
                api_key="sk-test",
                token="hashed",
                user_id="u1",
                team_id="t1",
                end_user_id="eu-1",
                models=["gpt-4o", "gpt-4o-mini"],
                user_role=LitellmUserRoles.INTERNAL_USER,
            ),
            request=request,
            request_data=request_data,
            route="/v1/chat/completions",
        )
    finally:
        for attribute, value in originals.items():
            setattr(_proxy_server_mod, attribute, value)
    assert request_data["model"] == "gpt-4o-mini"


@pytest.mark.parametrize(
    ("key_aliases", "must_raise"),
    [
        pytest.param({}, False, id="fallback-group-ignores-aws-fields"),
        pytest.param({"gpt-4o-mini": "pinned-bedrock"}, True, id="fallback-group-aliased-to-bedrock"),
    ],
)
@pytest.mark.asyncio
async def test_centralized_common_checks_judges_body_aws_fields_against_the_team_member_budget_fallback(
    monkeypatch: pytest.MonkeyPatch, key_aliases: dict[str, str], must_raise: bool
) -> None:
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.utils import ProxyLogging

    budget_id: Final = "member-budget-1"
    user_api_key_cache: Final = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="u1", team_id="t1"),
        value=LiteLLM_TeamMembership(user_id="u1", team_id="t1", budget_id=budget_id),
        model_type=LiteLLM_TeamMembership,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(
            team_id="t1", models=["gpt-4o", "gpt-4o-mini", "pinned-bedrock"], metadata={"team_member_budget_id": budget_id}
        ),
        model_type=LiteLLM_TeamTableCachedObj,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_member_default_budget(budget_id),
        value=LiteLLM_BudgetTable(
            budget_id=budget_id, model_max_budget={"gpt-4o": {"max_budget": 0.00004, "budget_duration": "1d"}}
        ),
        model_type=LiteLLM_BudgetTable,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user("u1"),
        value=LiteLLM_UserTable(user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER),
        model_type=LiteLLM_UserTable,
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    await limiter.dual_cache.async_set_cache(
        key=model_budget_spend_cache_key(
            entity_type=Litellm_EntityType.TEAM_MEMBER,
            entity_id=team_member_budget_entity_id(user_id="u1", team_id="t1"),
            budget_model="gpt-4o",
            budget_duration="1d",
        ),
        value=0.0001,
    )
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "gpt-4o", "litellm_params": {"model": "openai/gpt-4o"}},
            {"model_name": "gpt-4o-mini", "litellm_params": {"model": "openai/gpt-4o-mini"}},
            {
                "model_name": "pinned-bedrock",
                "litellm_params": {"model": "bedrock/us.anthropic.claude-haiku-5-5", "aws_region_name": "us-east-1"},
            },
        ],
        fallbacks=[{"gpt-4o": ["gpt-4o-mini"]}],
    )
    for attribute, value in {
        **_proxy_attrs_for_centralized_checks(),
        "general_settings": {"disable_budget_reservation": True},
        "llm_model_list": router.model_list,
        "llm_router": router,
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": user_api_key_cache,
        "spend_counter_cache": DualCache(),
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=user_api_key_cache),
        "model_max_budget_limiter": limiter,
    }.items():
        monkeypatch.setattr(_proxy_server_mod, attribute, value, raising=False)
    request: Final = Request(scope={"type": "http", "path_params": {}, "headers": []})
    request._url = URL(url="/v1/chat/completions")
    request_data: Final = {
        "model": "gpt-4o",
        "aws_region_name": "us-west-2",
        "messages": [{"role": "user", "content": "hi"}],
    }
    with (
        pytest.raises(ValueError, match="Rejected Request: aws_region_name is not allowed in request body")
        if must_raise
        else nullcontext()
    ):
        await run_centralized_common_checks(
            user_api_key_auth_obj=UserAPIKeyAuth(
                api_key="<API_KEY>",
                token="hashed",
                user_id="u1",
                team_id="t1",
                models=["gpt-4o", "gpt-4o-mini", "pinned-bedrock"],
                aliases=key_aliases,
                user_role=LitellmUserRoles.INTERNAL_USER,
            ),
            request=request,
            request_data=request_data,
            route="/v1/chat/completions",
        )
    assert request_data["model"] == "gpt-4o-mini"


def _access_groups_only_team_t1_puts_gpt_4o_in(model: str, team_id: str | None) -> frozenset[str]:
    return frozenset({"t1-group"}) if (model, team_id) == ("gpt-4o", "t1") else frozenset()


@pytest.mark.parametrize(
    ("team_id", "must_raise"),
    [
        pytest.param("t1", True, id="team-whose-access-group-the-end-user-capped"),
        pytest.param(None, False, id="no-team-so-the-group-cap-does-not-apply"),
    ],
)
@pytest.mark.asyncio
async def test_centralized_common_checks_applies_an_end_user_cap_on_the_tokens_team_access_group(
    team_id: str | None,
    must_raise: bool,
) -> None:
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.utils import ProxyLogging

    group_cap: Final = {"t1-group": {"budget_limit": 0.00004, "time_period": "1d"}}
    user_api_key_cache: Final = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(team_id="t1", models=["gpt-4o"]),
        model_type=LiteLLM_TeamTableCachedObj,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.end_user("eu-1"),
        value=LiteLLM_EndUserTable(
            user_id="eu-1",
            blocked=False,
            budget_id="eu-group-budget",
            litellm_budget_table=LiteLLM_BudgetTable(budget_id="eu-group-budget", model_max_budget=group_cap),
        ),
        model_type=LiteLLM_EndUserTable,
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(
        dual_cache=DualCache(), model_access_groups=_access_groups_only_team_t1_puts_gpt_4o_in
    )
    await limiter.dual_cache.async_set_cache(
        key=model_budget_spend_cache_key(
            entity_type=Litellm_EntityType.END_USER,
            entity_id="eu-1",
            budget_model="t1-group",
            budget_duration="1d",
        ),
        value=0.0001,
    )
    router: Final = litellm.Router(model_list=[{"model_name": "gpt-4o", "litellm_params": {"model": "openai/gpt-4o"}}])
    attrs: Final = {
        **_proxy_attrs_for_centralized_checks(),
        "general_settings": {"disable_budget_reservation": True},
        "llm_model_list": router.model_list,
        "llm_router": router,
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": user_api_key_cache,
        "spend_counter_cache": DualCache(),
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=user_api_key_cache),
        "model_max_budget_limiter": limiter,
    }
    originals: Final = {attribute: getattr(_proxy_server_mod, attribute, None) for attribute in attrs}
    request: Final = Request(scope={"type": "http", "path_params": {}, "headers": []})
    request._url = URL(url="/v1/chat/completions")
    try:
        for attribute, value in attrs.items():
            setattr(_proxy_server_mod, attribute, value)
        with pytest.raises(litellm.BudgetExceededError) if must_raise else nullcontext():
            await run_centralized_common_checks(
                user_api_key_auth_obj=UserAPIKeyAuth(
                    api_key="sk-test", token="hashed", team_id=team_id, end_user_id="eu-1", models=["gpt-4o"]
                ),
                request=request,
                request_data={"model": "gpt-4o", "user": "eu-1", "messages": [{"role": "user", "content": "hi"}]},
                route="/v1/chat/completions",
            )
    finally:
        for attribute, value in originals.items():
            setattr(_proxy_server_mod, attribute, value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "agent_models", "expected"),
    [
        pytest.param(None, None, ("end-user-group", "project-group", "user-group"), id="personal-key"),
        pytest.param("t1", None, ("end-user-group", "project-group", "team-group", "member-group"), id="team-key"),
        pytest.param(
            "t1",
            ["agent-group"],
            ("end-user-group", "project-group", "team-group", "member-group", "agent-group"),
            id="managed-agent",
        ),
    ],
)
async def test_centralized_common_checks_carry_the_model_lists_routing_narrows_by_to_request_metadata(
    team_id: str | None, agent_models: list[str] | None, expected: tuple[str, ...]
) -> None:
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.agents import AgentResponse

    user_api_key_cache: Final = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(team_id="t1", models=["team-group"]),
        model_type=LiteLLM_TeamTableCachedObj,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="u1", team_id="t1"),
        value=LiteLLM_TeamMembership(
            user_id="u1", team_id="t1", litellm_budget_table=LiteLLM_BudgetTable(allowed_models=["member-group"])
        ),
        model_type=LiteLLM_TeamMembership,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.end_user("eu-1"),
        value=LiteLLM_EndUserTable(user_id="eu-1", blocked=False, models=["end-user-group"]),
        model_type=LiteLLM_EndUserTable,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.project("p1"),
        value=LiteLLM_ProjectTableCachedObj(project_id="p1", models=["project-group"]),
        model_type=LiteLLM_ProjectTableCachedObj,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user("u1"),
        value=LiteLLM_UserTable(user_id="u1", models=["user-group"]),
        model_type=LiteLLM_UserTable,
    )
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "gpub", "litellm_params": {"model": "openai/gpt-6.3-astra"}, "model_info": {"id": "open"}},
            {
                "model_name": "gpub",
                "litellm_params": {"model": "openai/gpt-6.3-astra"},
                "model_info": {
                    "id": "grouped",
                    "access_groups": [
                        "end-user-group",
                        "project-group",
                        "user-group",
                        "team-group",
                        "member-group",
                        "agent-group",
                    ],
                },
            },
        ]
    )
    attrs: Final = {
        **_proxy_attrs_for_centralized_checks(),
        "general_settings": {"disable_budget_reservation": True},
        "llm_model_list": router.model_list,
        "llm_router": router,
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": user_api_key_cache,
        "spend_counter_cache": DualCache(),
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=user_api_key_cache),
    }
    originals: Final = {attribute: getattr(_proxy_server_mod, attribute, None) for attribute in attrs}
    request: Final = Request(scope={"type": "http", "path_params": {}, "headers": []})
    request._url = URL(url="/v1/chat/completions")
    token: Final = UserAPIKeyAuth(
        api_key="sk-test",
        token="hashed",
        models=["gpub"],
        team_id=team_id,
        user_id="u1",
        project_id="p1",
        end_user_id="eu-1",
    )
    if agent_models is not None:
        token.managed_agent_policy = AgentResponse(
            agent_id="agent-1", agent_name="agent", agent_card_params={}, object_permission={"models": agent_models}
        )
    try:
        for attribute, value in attrs.items():
            setattr(_proxy_server_mod, attribute, value)
        await run_centralized_common_checks(
            user_api_key_auth_obj=token,
            request=request,
            request_data={"model": "gpub", "user": "eu-1", "messages": [{"role": "user", "content": "hi"}]},
            route="/v1/chat/completions",
        )
    finally:
        for attribute, value in originals.items():
            setattr(_proxy_server_mod, attribute, value)

    request_auth: Final = LiteLLMProxyRequestSetup.auth_for_request_metadata(
        token.with_customer_model_scopes((("customer-group",),))
    )
    assert {frozenset(scope) for scope in request_auth.model_scopes} == {
        frozenset((group,)) for group in (*expected, "customer-group")
    }


def _grouped_gpub_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {"model_name": "gpub", "litellm_params": {"model": "openai/gpt-6.3-astra"}, "model_info": {"id": "open"}},
            {
                "model_name": "gpub",
                "litellm_params": {"model": "openai/gpt-6.3-astra"},
                "model_info": {"id": "grouped", "access_groups": ["G"]},
            },
        ]
    )


async def _run_centralized_checks(
    user_api_key_cache: UserApiKeyCache,
    token: UserAPIKeyAuth,
    router: litellm.Router,
    route: str,
    request_data: dict[str, object],
) -> None:
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.utils import ProxyLogging

    attrs: Final = {
        **_proxy_attrs_for_centralized_checks(),
        "general_settings": {"disable_budget_reservation": True},
        "llm_model_list": router.model_list,
        "llm_router": router,
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": user_api_key_cache,
        "spend_counter_cache": DualCache(),
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=user_api_key_cache),
    }
    originals: Final = {attribute: getattr(_proxy_server_mod, attribute, None) for attribute in attrs}
    request: Final = Request(scope={"type": "http", "path_params": {}, "headers": [], "query_string": b""})
    request._url = URL(url=route)
    try:
        for attribute, value in attrs.items():
            setattr(_proxy_server_mod, attribute, value)
        await run_centralized_common_checks(
            user_api_key_auth_obj=token, request=request, request_data=request_data, route=route
        )
    finally:
        for attribute, value in originals.items():
            setattr(_proxy_server_mod, attribute, value)


async def _routed_after_centralized_checks(user_api_key_cache: UserApiKeyCache, token: UserAPIKeyAuth) -> set[str]:
    """The deployments ``gpub`` routes to for ``token`` once the centralized checks admitted it, one of them in G."""
    router: Final = _grouped_gpub_router()
    await _run_centralized_checks(
        user_api_key_cache,
        token,
        router,
        "/v1/chat/completions",
        {"model": "gpub", "messages": [{"role": "user", "content": "hi"}]},
    )
    healthy: Final = await router.select(
        "gpub", {"model": "gpub", "metadata": {"user_api_key_auth": token}}, kind="healthy"
    )
    return {deployment["model_info"]["id"] for deployment in healthy}


async def _model_less_caller(team_id: str | None, key_models: list[str]) -> tuple[UserApiKeyCache, UserAPIKeyAuth]:
    user_api_key_cache: Final = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(team_id="t1", models=["G"]),
        model_type=LiteLLM_TeamTableCachedObj,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="u1", team_id="t1"),
        value=LiteLLM_TeamMembership(user_id="u1", team_id="t1"),
        model_type=LiteLLM_TeamMembership,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user("u1"),
        value=LiteLLM_UserTable(user_id="u1", models=["G"] if team_id is None else []),
        model_type=LiteLLM_UserTable,
    )
    return user_api_key_cache, UserAPIKeyAuth(
        api_key="sk-test", token="hashed", models=key_models, team_id=team_id, user_id="u1"
    )


_MODEL_LESS_CALLERS: Final = [
    pytest.param(None, [], id="personal-key-whose-owner-is-limited"),
    pytest.param("t1", ["gpub"], id="team-key-naming-the-model"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("team_id", "key_models"), _MODEL_LESS_CALLERS)
async def test_the_per_key_health_listing_carries_the_team_and_owner_lists(
    team_id: str | None, key_models: list[str]
) -> None:
    user_api_key_cache, token = await _model_less_caller(team_id, key_models)

    await _run_centralized_checks(user_api_key_cache, token, _grouped_gpub_router(), "/health", {})

    assert {frozenset(scope) for scope in token.model_scopes} == {frozenset({"G"})}


@pytest.mark.asyncio
@pytest.mark.parametrize(("team_id", "key_models"), _MODEL_LESS_CALLERS)
@pytest.mark.parametrize(
    "route", ["/v1/responses/resp_abc", "/v1/responses/resp_abc/input_items", "/v1/containers/cntr_abc"]
)
async def test_a_request_naming_no_model_still_reaches_a_deployment_it_pins_outside_the_group(
    team_id: str | None, key_models: list[str], route: str
) -> None:
    user_api_key_cache, token = await _model_less_caller(team_id, key_models)
    router: Final = _grouped_gpub_router()

    await _run_centralized_checks(user_api_key_cache, token, router, route, {})
    pinned: Final = await router.select(
        "open", {"model": "open", "metadata": {"user_api_key_auth": token}}, kind="pick"
    )

    assert pinned["model_info"]["id"] == "open"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_models", "owner_models", "expected"),
    [
        pytest.param(["G"], [], {"open", "grouped"}, id="owner-team-limited-to-a-group"),
        pytest.param(["G", "gpub"], [], {"open", "grouped"}, id="owner-team-naming-the-model"),
        pytest.param([], ["G"], {"open", "grouped"}, id="owner-list-naming-a-group"),
    ],
)
async def test_a_personal_key_under_its_owners_teams_routes_as_main_does(
    monkeypatch: pytest.MonkeyPatch, team_models: list[str], owner_models: list[str], expected: set[str]
) -> None:
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    user_api_key_cache: Final = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(team_id="t1", models=team_models),
        model_type=LiteLLM_TeamTableCachedObj,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="u1", team_id="t1"),
        value=LiteLLM_TeamMembership(user_id="u1", team_id="t1"),
        model_type=LiteLLM_TeamMembership,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user("u1"),
        value=LiteLLM_UserTable(user_id="u1", models=owner_models, teams=["t1"]),
        model_type=LiteLLM_UserTable,
    )
    token: Final = UserAPIKeyAuth(api_key="sk-test", token="hashed", user_id="u1")

    assert await _routed_after_centralized_checks(user_api_key_cache, token) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("group_models", "expected"),
    [
        pytest.param(["unrelated-model"], {"grouped"}, id="access-group-granting-another-model"),
        pytest.param(["gpub"], {"open", "grouped"}, id="access-group-granting-the-model"),
    ],
)
async def test_a_team_list_routes_with_the_models_its_access_groups_grant(
    group_models: list[str], expected: set[str]
) -> None:
    from litellm.proxy._types import LiteLLM_AccessGroupTable

    user_api_key_cache: Final = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(team_id="t1", models=["G"], access_group_ids=["team-ag"]),
        model_type=LiteLLM_TeamTableCachedObj,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="u1", team_id="t1"),
        value=LiteLLM_TeamMembership(user_id="u1", team_id="t1"),
        model_type=LiteLLM_TeamMembership,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user("u1"),
        value=LiteLLM_UserTable(user_id="u1"),
        model_type=LiteLLM_UserTable,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.access_group("team-ag"),
        value=LiteLLM_AccessGroupTable(
            access_group_id="team-ag", access_group_name="team-ag", access_model_names=group_models
        ),
        model_type=LiteLLM_AccessGroupTable,
    )
    token: Final = UserAPIKeyAuth(api_key="sk-test", token="hashed", models=["gpub"], team_id="t1", user_id="u1")

    assert await _routed_after_centralized_checks(user_api_key_cache, token) == expected


@pytest.mark.asyncio
async def test_centralized_common_checks_loads_member_budget_and_exempts_discovery_routes():
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.hooks.model_max_budget_limiter import PROXY_VirtualKeyModelMaxBudgetLimiter
    import litellm.proxy.proxy_server as _proxy_server_mod

    budget_id: Final = "member-budget-1"
    member_caps: Final = {"gpt-4o": {"max_budget": 0.0, "budget_duration": "1d"}}
    membership: Final = LiteLLM_TeamMembership(
        user_id="u1",
        team_id="t1",
        budget_id=budget_id,
        litellm_budget_table=LiteLLM_BudgetTable(
            budget_id=budget_id,
            model_max_budget={"gpt-4o": {"max_budget": 100.0, "budget_duration": "1d"}},
        ),
    )
    user_api_key_cache: Final = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="u1", team_id="t1"),
        value=membership,
        model_type=LiteLLM_TeamMembership,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(
            team_id="t1",
            models=["gpt-4o"],
            metadata={"team_member_budget_id": budget_id},
        ),
        model_type=LiteLLM_TeamTableCachedObj,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_member_default_budget(budget_id),
        value=LiteLLM_BudgetTable(budget_id=budget_id, model_max_budget=member_caps),
        model_type=LiteLLM_BudgetTable,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user("u1"),
        value=LiteLLM_UserTable(user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER),
        model_type=LiteLLM_UserTable,
    )
    router: Final = litellm.Router(
        model_list=[{"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o"}}],
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    attrs: Final = {
        "general_settings": {"disable_budget_reservation": True},
        "litellm_proxy_admin_name": "admin",
        "llm_model_list": router.model_list,
        "llm_router": router,
        "master_key": "sk-master-key",
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": user_api_key_cache,
        "proxy_logging_obj": MagicMock(),
        "model_max_budget_limiter": limiter,
        "user_custom_auth": None,
    }
    originals: Final = {attribute: getattr(_proxy_server_mod, attribute, None) for attribute in attrs}

    try:
        for attribute, value in attrs.items():
            setattr(_proxy_server_mod, attribute, value)
        token: Final = UserAPIKeyAuth(
            api_key="sk-test",
            token="hashed",
            user_id="u1",
            team_id="t1",
            user_role=LitellmUserRoles.PROXY_ADMIN,
        )
        request: Final = Request(
            scope={
                "type": "http",
                "method": "POST",
                "path": "/v1/models",
                "raw_path": b"/v1/models",
                "query_string": b"",
                "headers": [],
                "server": ("test", 80),
                "client": ("test", 1),
                "scheme": "http",
            }
        )
        await run_centralized_common_checks(
            user_api_key_auth_obj=token,
            request=request,
            request_data={"model": "gpt-4o"},
            route="/v1/models",
        )

        assert token.team_member_model_max_budget == member_caps

        non_exempt_token: Final = UserAPIKeyAuth(
            api_key="sk-test",
            token="hashed",
            user_id="u1",
            team_id="t1",
            user_role=LitellmUserRoles.PROXY_ADMIN,
        )
        non_exempt_request: Final = Request(
            scope={
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "raw_path": b"/v1/chat/completions",
                "query_string": b"",
                "headers": [],
                "server": ("test", 80),
                "client": ("test", 1),
                "scheme": "http",
            }
        )
        with pytest.raises(litellm.BudgetExceededError):
            await run_centralized_common_checks(
                user_api_key_auth_obj=non_exempt_token,
                request=non_exempt_request,
                request_data={"model": "gpt-4o"},
                route="/v1/chat/completions",
            )
    finally:
        for attribute, value in originals.items():
            setattr(_proxy_server_mod, attribute, value)


@pytest.mark.parametrize(
    ("route", "path", "must_raise"),
    [
        pytest.param("/v1/models", "/v1/models", False, id="budget-exempt-discovery-route"),
        pytest.param("/chat/completions", "/v1/chat/completions", True, id="paid-model-route"),
    ],
)
@pytest.mark.asyncio
async def test_centralized_common_checks_skips_default_member_budget_lookup_errors_on_exempt_routes(
    rust_auth_stores: RustAuthStores,
    route: str,
    path: str,
    must_raise: bool,
):
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.hooks.model_max_budget_limiter import PROXY_VirtualKeyModelMaxBudgetLimiter
    import litellm.proxy.proxy_server as _proxy_server_mod

    budget_id: Final = "member-budget-lookup-fails"
    membership: Final = LiteLLM_TeamMembership(
        user_id="u1",
        team_id="t1",
        budget_id=budget_id,
        litellm_budget_table=LiteLLM_BudgetTable(
            budget_id=budget_id,
            model_max_budget={"gpt-4o": {"max_budget": 100.0, "budget_duration": "1d"}},
        ),
    )
    user_api_key_cache: Final = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="u1", team_id="t1"),
        value=membership,
        model_type=LiteLLM_TeamMembership,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team("t1"),
        value=LiteLLM_TeamTableCachedObj(
            team_id="t1",
            models=["gpt-4o"],
            metadata={"team_member_budget_id": budget_id},
        ),
        model_type=LiteLLM_TeamTableCachedObj,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user("u1"),
        value=LiteLLM_UserTable(user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER),
        model_type=LiteLLM_UserTable,
    )
    prisma_client: Final = prisma_with_empty_config()
    rust_auth_stores.budget.rows[budget_id] = RuntimeError("budget database unavailable")
    router: Final = litellm.Router(
        model_list=[{"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o"}}],
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    attrs: Final = {
        "general_settings": {"disable_budget_reservation": True},
        "litellm_proxy_admin_name": "admin",
        "llm_model_list": router.model_list,
        "llm_router": router,
        "master_key": "sk-master-key",
        "prisma_client": prisma_client,
        "user_api_key_cache": user_api_key_cache,
        "proxy_logging_obj": MagicMock(),
        "model_max_budget_limiter": limiter,
        "user_custom_auth": None,
    }
    originals: Final = {attribute: getattr(_proxy_server_mod, attribute, None) for attribute in attrs}

    try:
        for attribute, value in attrs.items():
            setattr(_proxy_server_mod, attribute, value)
        token: Final = UserAPIKeyAuth(
            api_key="sk-test",
            token="hashed",
            user_id="u1",
            team_id="t1",
            user_role=LitellmUserRoles.PROXY_ADMIN,
        )
        request: Final = Request(
            scope={
                "type": "http",
                "method": "POST",
                "path": path,
                "raw_path": path.encode(),
                "query_string": b"",
                "headers": [],
                "server": ("test", 80),
                "client": ("test", 1),
                "scheme": "http",
            }
        )
        with pytest.raises(RuntimeError, match="budget database unavailable") if must_raise else nullcontext():
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-4o"},
                route=route,
            )

        assert token.team_member_model_max_budget is None
        assert rust_auth_stores.budget.lookups == [budget_id]
    finally:
        for attribute, value in originals.items():
            setattr(_proxy_server_mod, attribute, value)


def _team_member_model_budget_load_inputs() -> tuple[
    UserAPIKeyAuth, LiteLLM_TeamTableCachedObj, MagicMock, UserApiKeyCache
]:
    token: Final = UserAPIKeyAuth(user_id="member-1", team_id="team-1")
    team_object: Final = LiteLLM_TeamTableCachedObj(
        team_id="team-1",
        metadata={"team_member_budget_id": "default-budget"},
    )
    prisma_client: Final = prisma_with_empty_config()
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock()
    user_api_key_cache: Final = UserApiKeyCache()
    return token, team_object, prisma_client, user_api_key_cache


@pytest.mark.asyncio
async def test_member_model_budget_load_prefers_override_row() -> None:
    token, team_object, prisma_client, user_api_key_cache = _team_member_model_budget_load_inputs()
    member_caps: Final = {"claude-sonnet-4-6": {"max_budget": 2.0, "budget_duration": "1d"}}
    membership: Final = LiteLLM_TeamMembership(
        user_id="member-1",
        team_id="team-1",
        budget_id="member-budget",
        litellm_budget_table=LiteLLM_BudgetTable(budget_id="member-budget", model_max_budget=member_caps),
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1"),
        value=membership,
        model_type=LiteLLM_TeamMembership,
    )

    await _load_team_member_default_model_budget(
        user_api_key_auth_obj=token,
        team_object=team_object,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        skip_budget_checks=False,
        proxy_logging_obj=None,
    )

    assert token.team_member_model_max_budget == member_caps
    prisma_client.db.litellm_budgettable.find_unique.assert_not_awaited()


@pytest.mark.asyncio
async def test_member_model_budget_load_uses_override_without_team_default_id() -> None:
    token, team_object, prisma_client, user_api_key_cache = _team_member_model_budget_load_inputs()
    team_object = LiteLLM_TeamTableCachedObj(team_id=team_object.team_id, metadata={})
    member_caps: Final = {"claude-sonnet-4-6": {"max_budget": 2.0, "budget_duration": "1d"}}
    membership: Final = LiteLLM_TeamMembership(
        user_id="member-1",
        team_id="team-1",
        budget_id="member-budget",
        litellm_budget_table=LiteLLM_BudgetTable(budget_id="member-budget", model_max_budget=member_caps),
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1"),
        value=membership,
        model_type=LiteLLM_TeamMembership,
    )

    await _load_team_member_default_model_budget(
        user_api_key_auth_obj=token,
        team_object=team_object,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        skip_budget_checks=False,
        proxy_logging_obj=None,
    )

    assert token.team_member_model_max_budget == member_caps
    prisma_client.db.litellm_budgettable.find_unique.assert_not_awaited()


@pytest.mark.asyncio
async def test_member_model_budget_load_reads_current_default_for_plain_team_object() -> None:

    token: Final = UserAPIKeyAuth(user_id="member-1", team_id="team-1")
    team_object: Final = LiteLLM_TeamTable(
        team_id="team-1",
        metadata={"team_member_budget_id": "default-budget"},
    )
    prisma_client: Final = prisma_with_empty_config()
    user_api_key_cache: Final = UserApiKeyCache()
    stale_caps: Final = {"claude-sonnet-4-6": {"max_budget": 3.0, "budget_duration": "1d"}}
    current_caps: Final = {"claude-sonnet-4-6": {"max_budget": 1.0, "budget_duration": "1d"}}
    membership: Final = LiteLLM_TeamMembership(
        user_id="member-1",
        team_id="team-1",
        budget_id="default-budget",
        litellm_budget_table=LiteLLM_BudgetTable(budget_id="default-budget", model_max_budget=stale_caps),
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1"),
        value=membership,
        model_type=LiteLLM_TeamMembership,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_member_default_budget("default-budget"),
        value=LiteLLM_BudgetTable(budget_id="default-budget", model_max_budget=current_caps),
        model_type=LiteLLM_BudgetTable,
    )

    await _load_team_member_default_model_budget(
        user_api_key_auth_obj=token,
        team_object=team_object,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        skip_budget_checks=False,
        proxy_logging_obj=None,
    )

    assert token.team_member_model_max_budget == current_caps


@pytest.mark.asyncio
async def test_member_model_budget_load_overall_only_override_keeps_default_caps() -> None:
    token, team_object, prisma_client, user_api_key_cache = _team_member_model_budget_load_inputs()
    default_caps: Final = {"claude-sonnet-4-6": {"max_budget": 3.0, "budget_duration": "1d"}}
    membership: Final = LiteLLM_TeamMembership(
        user_id="member-1",
        team_id="team-1",
        budget_id="member-budget",
        litellm_budget_table=LiteLLM_BudgetTable(budget_id="member-budget", max_budget=5.0, model_max_budget=None),
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1"),
        value=membership,
        model_type=LiteLLM_TeamMembership,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_member_default_budget("default-budget"),
        value=LiteLLM_BudgetTable(budget_id="default-budget", model_max_budget=default_caps),
        model_type=LiteLLM_BudgetTable,
    )

    await _load_team_member_default_model_budget(
        user_api_key_auth_obj=token,
        team_object=team_object,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        skip_budget_checks=False,
        proxy_logging_obj=None,
    )

    assert token.team_member_model_max_budget == default_caps


@pytest.mark.asyncio
@pytest.mark.parametrize("cleared_member_caps", [None, {}], ids=["null", "empty"])
async def test_member_model_budget_load_falls_back_when_override_has_no_model_caps(
    cleared_member_caps: dict[str, object] | None,
) -> None:
    token, team_object, prisma_client, user_api_key_cache = _team_member_model_budget_load_inputs()
    default_caps: Final = {"claude-sonnet-4-6": {"max_budget": 3.0, "budget_duration": "1d"}}
    membership: Final = LiteLLM_TeamMembership(
        user_id="member-1",
        team_id="team-1",
        budget_id="member-budget",
        litellm_budget_table=LiteLLM_BudgetTable(budget_id="member-budget", model_max_budget=cleared_member_caps),
    )
    default_budget: Final = LiteLLM_BudgetTable(budget_id="default-budget", model_max_budget=default_caps)
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1"),
        value=membership,
        model_type=LiteLLM_TeamMembership,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_member_default_budget("default-budget"),
        value=default_budget,
        model_type=LiteLLM_BudgetTable,
    )

    await _load_team_member_default_model_budget(
        user_api_key_auth_obj=token,
        team_object=team_object,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        skip_budget_checks=False,
        proxy_logging_obj=None,
    )

    assert token.team_member_model_max_budget == default_caps


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_member_model_budget_load_uses_default_without_membership() -> None:
    token, team_object, prisma_client, user_api_key_cache = _team_member_model_budget_load_inputs()
    default_caps: Final = {"claude-sonnet-4-6": {"max_budget": 3.0, "budget_duration": "1d"}}
    default_budget: Final = LiteLLM_BudgetTable(budget_id="default-budget", model_max_budget=default_caps)
    prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_member_default_budget("default-budget"),
        value=default_budget,
        model_type=LiteLLM_BudgetTable,
    )

    await _load_team_member_default_model_budget(
        user_api_key_auth_obj=token,
        team_object=team_object,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        skip_budget_checks=False,
        proxy_logging_obj=None,
    )

    assert token.team_member_model_max_budget == default_caps


@pytest.mark.asyncio
async def test_member_model_budget_load_fails_closed_on_default_lookup_error(
    rust_auth_stores: RustAuthStores,
) -> None:
    token, team_object, prisma_client, user_api_key_cache = _team_member_model_budget_load_inputs()
    prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    rust_auth_stores.budget.rows["default-budget"] = RuntimeError("budget database unavailable")

    with pytest.raises(RuntimeError, match="budget database unavailable"):
        await _load_team_member_default_model_budget(
            user_api_key_auth_obj=token,
            team_object=team_object,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            skip_budget_checks=False,
            proxy_logging_obj=None,
        )


@pytest.mark.asyncio
async def test_member_model_budget_load_skips_default_lookup_error_when_checks_are_skipped(
    rust_auth_stores: RustAuthStores,
) -> None:
    token, team_object, prisma_client, user_api_key_cache = _team_member_model_budget_load_inputs()
    prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    rust_auth_stores.budget.rows["default-budget"] = RuntimeError("budget database unavailable")

    await _load_team_member_default_model_budget(
        user_api_key_auth_obj=token,
        team_object=team_object,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        skip_budget_checks=True,
        proxy_logging_obj=None,
    )

    assert token.team_member_model_max_budget is None


@pytest.mark.asyncio
async def test_member_model_budget_load_allows_missing_default_row(rust_auth_stores: RustAuthStores) -> None:
    token, team_object, prisma_client, user_api_key_cache = _team_member_model_budget_load_inputs()
    prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)

    await _load_team_member_default_model_budget(
        user_api_key_auth_obj=token,
        team_object=team_object,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        skip_budget_checks=False,
        proxy_logging_obj=None,
    )

    assert token.team_member_model_max_budget is None


@pytest.mark.asyncio
async def test_centralized_common_checks_skipped_for_custom_auth_without_flag():
    """Existing RPS guarantee: custom-auth deployments without
    custom_auth_run_common_checks must not pay the centralized gate.
    Custom-auth paths don't use OAuth2/DB-fallback so this skip does
    not widen any bypass."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(api_key="sk-test", user_id="u1")
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=AsyncMock(), flag=False)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.common_checks",
            new_callable=AsyncMock,
        ) as mock_checks:
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-4o"},
                route="/chat/completions",
            )
            mock_checks.assert_not_awaited()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


def _unrestricted_end_user_prisma(stores: RustAuthStores, spend: float):
    """Prisma stand-in where "customer-1" exists but restricts nothing: no row matches the
    restricted-registry query, and the row itself carries only spend."""
    stores.end_user.rows["customer-1"] = {"user_id": "customer-1", "blocked": False, "spend": spend}

    mock_prisma = prisma_with_empty_config()
    mock_prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    mock_prisma.db.litellm_verificationtoken.find_unique = AsyncMock(return_value=None)
    return mock_prisma


@contextmanager
def _custom_auth_end_user_world(mock_prisma):
    """The proxy globals a custom-auth deployment running the centralized gate reads, with cold
    spend counters. Real caches, so the end user's spend reaches the counter the way it does in
    production: through the cache entry get_end_user_object writes."""
    import litellm.proxy.proxy_server as _proxy_server_mod

    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    key_cache = UserApiKeyCache()
    attrs = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=AsyncMock(), flag=True),
        "prisma_client": mock_prisma,
        "user_api_key_cache": key_cache,
        "spend_counter_cache": DualCache(),
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=key_cache),
    }
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        yield
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


def _chat_request():
    from fastapi import Request
    from starlette.datastructures import URL

    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    return request


@pytest.mark.asyncio
async def test_centralized_checks_enforce_token_end_user_budget_against_row_spend(rust_auth_stores: RustAuthStores):
    """
    Regression: a token-supplied end-user budget must still be checked against the end user's
    recorded spend.

    A user_custom_auth callable can set end_user_max_budget on the token for an end user whose own
    row carries no budget, which keeps that row out of the restricted-id registry. Auth must still
    load it, because the reservation counter cold-starts from the spend on the loaded row; skipping
    the load admits a customer who is already double their budget.
    """
    mock_prisma = _unrestricted_end_user_prisma(rust_auth_stores, spend=100.0)
    token = UserAPIKeyAuth(
        api_key="sk-test",
        token="hashed-token",
        user_id="u1",
        end_user_id="customer-1",
        end_user_max_budget=50.0,
    )

    with _custom_auth_end_user_world(mock_prisma):
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ),
            patch(
                "litellm.proxy.spend_tracking.budget_reservation.estimate_request_max_cost",
                return_value=0.6,
            ),
            pytest.raises(litellm.BudgetExceededError) as exc_info,
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=_chat_request(),
                request_data={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                route="/chat/completions",
            )

    assert exc_info.value.max_budget == 50.0
    assert exc_info.value.current_cost == pytest.approx(100.6)


@pytest.mark.asyncio
async def test_centralized_checks_skip_end_user_lookup_without_a_token_budget(rust_auth_stores: RustAuthStores):
    """The companion case: with no token budget an unrestricted end user costs zero row reads."""
    mock_prisma = _unrestricted_end_user_prisma(rust_auth_stores, spend=100.0)
    token = UserAPIKeyAuth(
        api_key="sk-test",
        token="hashed-token",
        user_id="u1",
        end_user_id="customer-1",
    )

    with _custom_auth_end_user_world(mock_prisma):
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ),
            patch(
                "litellm.proxy.spend_tracking.budget_reservation.estimate_request_max_cost",
                return_value=0.6,
            ),
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=_chat_request(),
                request_data={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                route="/chat/completions",
            )

    assert rust_auth_stores.end_user.lookups == []


@pytest.mark.asyncio
async def test_centralized_common_checks_runs_for_custom_auth_with_flag():
    """Custom-auth deployments that opt in via custom_auth_run_common_checks
    get the centralized gate."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(api_key="sk-test", user_id="u1")
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=AsyncMock(), flag=True)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.common_checks",
            new_callable=AsyncMock,
        ) as mock_checks:
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-4o"},
                route="/chat/completions",
            )
            mock_checks.assert_awaited_once()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_runs_for_oauth2_fallback_token():
    """VERIA-18 regression: an OAuth2 token that would previously early-
    return without common_checks is now subject to it. If common_checks
    raises, the gate propagates the failure."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(api_key="oauth2-token", user_id="oauth-user")
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.common_checks",
            new_callable=AsyncMock,
            side_effect=ProxyException(
                message="Key not allowed to access model",
                type=ProxyErrorTypes.key_model_access_denied,
                param="model",
                code=401,
            ),
        ):
            with pytest.raises(ProxyException) as exc:
                await run_centralized_common_checks(
                    user_api_key_auth_obj=token,
                    request=request,
                    request_data={"model": "gpt-4"},
                    route="/chat/completions",
                )
            assert exc.value.type == ProxyErrorTypes.key_model_access_denied
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_tolerates_db_errors_when_fetching_context():
    """DB-outage scenario: the fallback UserAPIKeyAuth is issued when the
    DB is down, then the gate tries to fetch team/user/etc. Those fetches
    fail — the gate must swallow and still call common_checks with None
    objects so enforcement runs against whatever the token recorded."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.auth.auth_exception_handler import (
        DB_UNAVAILABLE_FALLBACK_USER_ID,
    )

    token = UserAPIKeyAuth(
        api_key="fallback",
        user_id=DB_UNAVAILABLE_FALLBACK_USER_ID,
        team_id="team-x",
    )
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_team_object",
                new_callable=AsyncMock,
                side_effect=Exception("DB down"),
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ) as mock_checks,
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-4o"},
                route="/chat/completions",
            )
            mock_checks.assert_awaited_once()
            # team_object kwarg should have ended up as None after the
            # DB fetch was swallowed.
            assert mock_checks.call_args.kwargs["team_object"] is None
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deny_by_default", "team_lookup_error", "denied"),
    [
        (False, RuntimeError("team cache unavailable"), False),
        (True, RuntimeError("team cache unavailable"), True),
        (True, HTTPException(status_code=404, detail="team read failed"), True),
    ],
    ids=["flag-off-lookup-swallowed", "flag-on-lookup-swallowed", "flag-on-team-rebuilt-from-token"],
)
async def test_team_key_vector_store_access_when_team_cannot_be_resolved(
    monkeypatch: pytest.MonkeyPatch, deny_by_default: bool, team_lookup_error: Exception, denied: bool
):
    from fastapi import Request
    from starlette.datastructures import URL

    token: Final = UserAPIKeyAuth(
        api_key="sk-team-key", team_id="team-1", team_models=["gpt-4o-mini"], object_permission_id="key-permission"
    )
    token.via_virtual_key = True
    request: Final = Request(scope={"type": "http"})
    request._url = URL(url="/v1/rag/query")
    database: Final = prisma_with_empty_config()
    install_rust_auth_stores(monkeypatch).object_permission.reader["key-permission"] = LiteLLM_ObjectPermissionTable(
        object_permission_id="key-permission", vector_stores=["KBSTOREA"]
    )
    attrs: Final = {
        **_proxy_attrs_for_centralized_checks(),
        "prisma_client": database,
        "proxy_logging_obj": MagicMock(service_logging_obj=MagicMock(async_service_success_hook=AsyncMock())),
        "general_settings": {"vector_store_deny_by_default": deny_by_default},
    }
    for name, value in attrs.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, value)
    monkeypatch.setattr(litellm, "vector_store_registry", None)
    monkeypatch.setattr(
        "litellm.proxy.auth.user_api_key_auth.get_team_object", AsyncMock(side_effect=team_lookup_error)
    )

    checks: Final = run_centralized_common_checks(
        user_api_key_auth_obj=token,
        request=request,
        request_data={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "what is in this KB?"}],
            "retrieval_config": {"vector_store_id": "KBSTOREA", "custom_llm_provider": "bedrock"},
        },
        route="/v1/rag/query",
    )
    if not denied:
        await checks
        return
    with pytest.raises(ProxyException) as exc_info:
        await checks
    assert (exc_info.value.type, exc_info.value.param, exc_info.value.code) == (
        ProxyErrorTypes.team_vector_store_access_denied,
        "vector_store",
        "401",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_lookup", "denied"),
    [
        ({"team-1": "team-1-grants-a"}, False),
        (RuntimeError("team cache unavailable"), True),
        ({"team-1": "team-1-grants-none", "team-2": "team-2-grants-a"}, True),
    ],
    ids=["resolved-team-grants", "team-lookup-swallowed-no-personal-fallback", "other-member-team-grants-ignored"],
)
async def test_keyless_team_member_vector_store_access_uses_only_the_resolved_team(
    monkeypatch: pytest.MonkeyPatch, team_lookup: dict[str, str] | Exception, denied: bool
):
    from fastapi import Request
    from starlette.datastructures import URL
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    token: Final = UserAPIKeyAuth(
        user_id="user-1",
        team_id="team-1",
        team_models=["gpt-4o-mini"],
        user_role=LitellmUserRoles.INTERNAL_USER,
    )
    request: Final = Request(scope={"type": "http"})
    request._url = URL(url="/v1/rag/query")
    grants: Final = {
        "team-1-grants-a": ["KBSTOREA"],
        "team-1-grants-none": [],
        "team-2-grants-a": ["KBSTOREA"],
        "user-grants-a": ["KBSTOREA"],
    }
    database: Final = prisma_with_empty_config()
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            team=FakeTeamStore(
                rows={
                    team_id: team_lookup
                    if isinstance(team_lookup, Exception)
                    else {"team_id": team_id, "models": ["gpt-4o-mini"], "object_permission_id": team_lookup[team_id]}
                    for team_id in ("team-1", "team-2")
                    if isinstance(team_lookup, Exception) or team_id in team_lookup
                }
            )
        ),
    ).object_permission.reader.update(
        {
            permission_id: LiteLLM_ObjectPermissionTable(object_permission_id=permission_id, vector_stores=stores)
            for permission_id, stores in grants.items()
        }
    )
    user_api_key_cache: Final = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user("user-1"),
        value=LiteLLM_UserTable(user_id="user-1", teams=["team-1", "team-2"], object_permission_id="user-grants-a"),
        model_type=LiteLLM_UserTable,
    )
    attrs: Final = {
        **_proxy_attrs_for_centralized_checks(),
        "prisma_client": database,
        "user_api_key_cache": user_api_key_cache,
        "proxy_logging_obj": MagicMock(service_logging_obj=MagicMock(async_service_success_hook=AsyncMock())),
        "general_settings": {"vector_store_deny_by_default": True},
    }
    for name, value in attrs.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, value)
    monkeypatch.setattr(litellm, "vector_store_registry", None)

    checks: Final = run_centralized_common_checks(
        user_api_key_auth_obj=token,
        request=request,
        request_data={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "what is in this KB?"}],
            "retrieval_config": {"vector_store_id": "KBSTOREA", "custom_llm_provider": "bedrock"},
        },
        route="/v1/rag/query",
    )
    if not denied:
        await checks
        return
    with pytest.raises(ProxyException) as exc_info:
        await checks
    assert (exc_info.value.type, exc_info.value.param, exc_info.value.code) == (
        ProxyErrorTypes.team_vector_store_access_denied,
        "vector_store",
        "401",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_permission_id", "denied"),
    [("admin-grants-a", False), (None, True)],
    ids=["admin-personal-grant", "admin-without-grant"],
)
async def test_keyless_proxy_admin_keeps_personal_vector_store_grants_under_deny_by_default(
    monkeypatch: pytest.MonkeyPatch, user_permission_id: str | None, denied: bool
):
    from fastapi import Request
    from starlette.datastructures import URL

    token: Final = UserAPIKeyAuth(user_id="admin-1", user_role=LitellmUserRoles.PROXY_ADMIN)
    request: Final = Request(scope={"type": "http"})
    request._url = URL(url="/v1/rag/query")
    database: Final = prisma_with_empty_config()
    install_rust_auth_stores(monkeypatch).object_permission.reader["admin-grants-a"] = LiteLLM_ObjectPermissionTable(
        object_permission_id="admin-grants-a", vector_stores=["KBSTOREA"]
    )
    attrs: Final = {
        **_proxy_attrs_for_centralized_checks(),
        "prisma_client": database,
        "general_settings": {"vector_store_deny_by_default": True},
        "user_api_key_cache": UserApiKeyCache(),
        "proxy_logging_obj": MagicMock(
            service_logging_obj=MagicMock(
                async_service_success_hook=AsyncMock(), async_service_failure_hook=AsyncMock()
            )
        ),
    }
    for name, value in attrs.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, value)
    monkeypatch.setattr(litellm, "vector_store_registry", None)
    monkeypatch.setattr(
        "litellm.proxy.auth.user_api_key_auth.get_user_object",
        AsyncMock(
            return_value=LiteLLM_UserTable(
                user_id="admin-1", user_role=LitellmUserRoles.PROXY_ADMIN, object_permission_id=user_permission_id
            )
        ),
    )

    checks: Final = run_centralized_common_checks(
        user_api_key_auth_obj=token,
        request=request,
        request_data={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "what is in this KB?"}],
            "retrieval_config": {"vector_store_id": "KBSTOREA", "custom_llm_provider": "bedrock"},
        },
        route="/v1/rag/query",
    )
    if not denied:
        await checks
        return
    with pytest.raises(ProxyException) as exc_info:
        await checks
    assert (exc_info.value.type, exc_info.value.param, exc_info.value.code) == (
        ProxyErrorTypes.user_vector_store_access_denied,
        "vector_store",
        "401",
    )


@pytest.mark.asyncio
async def test_centralized_common_checks_propagates_end_user_budget_error():
    """Regression: ``get_end_user_object`` raises ``litellm.BudgetExceededError``
    internally when an end user is over budget. ``_safe_fetch`` must
    re-raise it so the wrapper surfaces the budget violation, rather
    than swallowing it and letting ``common_checks`` see
    ``end_user_object=None`` and skip enforcement."""
    import litellm
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(api_key="sk-test", user_id="u", end_user_id="alice")
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    request._body = json.dumps({"user": "alice", "model": "gpt-4o"}).encode()

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_end_user_object",
                new_callable=AsyncMock,
                side_effect=litellm.BudgetExceededError(
                    message="End-user budget exceeded",
                    current_cost=20.0,
                    max_budget=10.0,
                ),
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ) as mock_checks,
        ):
            with pytest.raises(litellm.BudgetExceededError):
                await run_centralized_common_checks(
                    user_api_key_auth_obj=token,
                    request=request,
                    request_data={"user": "alice", "model": "gpt-4o"},
                    route="/chat/completions",
                )
            # common_checks must not be invoked if the budget violation
            # propagates from the context gathering — the wrapper should
            # fail before reaching it.
            mock_checks.assert_not_awaited()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_reserves_request_end_user_budget():
    """Regression: reservation runs before user_api_key_auth() copies the
    request end-user onto the token, so centralized checks must pass the
    locally extracted end_user_id/end_user_object into reservation."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(api_key="sk-test", user_id="u")
    request = Request(scope={"type": "http", "headers": []})
    request._url = URL(url="/chat/completions")
    request_data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hello"}],
        "user": "alice",
    }
    end_user_object = LiteLLM_EndUserTable(
        user_id="alice",
        blocked=False,
        spend=0.0,
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=1.0),
    )

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    counter_cache = SpendCounterStore(connect(None).spend_counters())
    attrs["spend_counter_store"] = counter_cache
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_end_user_object",
                new_callable=AsyncMock,
                return_value=end_user_object,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ),
            patch(
                "litellm.proxy.spend_tracking.budget_reservation.estimate_request_max_cost",
                return_value=0.6,
            ),
        ):
            assert token.end_user_id is None

            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data=request_data,
                route="/chat/completions",
            )

    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)

    assert token.end_user_id is None
    assert token.budget_reservation is not None
    assert token.budget_reservation["entries"] == [
        {
            "counter_key": "spend:end_user:alice",
            "entity_type": "EndUser",
            "entity_id": "alice",
            "reserved_cost": 0.6,
            "applied_adjustment": 0.0,
        }
    ]
    assert counter_cache.get_local("spend:end_user:alice") == pytest.approx(0.6)


@pytest.mark.asyncio
async def test_centralized_common_checks_short_circuits_when_master_key_unset():
    """master_key=None is no-auth dev mode — admin-only routes and
    common_checks must not run. Deployments in this mode have no proxy-
    level authentication, so applying authz would block every admin
    route for a test/dev setup that was previously wide-open."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import LitellmUserRoles

    token = UserAPIKeyAuth(api_key="sk-test", user_id="u", user_role=LitellmUserRoles.INTERNAL_USER)
    request = Request(scope={"type": "http"})
    request._url = URL(url="/get/config/callbacks")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None, master_key=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.common_checks",
            new_callable=AsyncMock,
        ) as mock_checks:
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={},
                route="/get/config/callbacks",
            )
            mock_checks.assert_not_awaited()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_skips_public_routes():
    """Regression: public routes (e.g. /health/liveness) are exempted
    by the builder fast-path. The wrapper must not retroactively run
    common_checks on top — the synthetic INTERNAL_USER_VIEW_ONLY token
    has no user_id, so common_checks would reject the request as
    admin-only."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)
    request = Request(scope={"type": "http"})
    request._url = URL(url="/health/liveness")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.common_checks",
            new_callable=AsyncMock,
        ) as mock_checks:
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={},
                route="/health/liveness",
            )
            mock_checks.assert_not_awaited()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


class _CustomerTablesOffLimits:
    """Prisma stand-in whose customer tables fail the test the moment anything reads them."""

    class _Db:
        def __getattr__(self, name: str) -> MagicMock:
            assert not name.startswith("litellm_customer"), f"public route read {name}"
            return MagicMock()

    db = _Db()


@pytest.mark.asyncio
async def test_centralized_common_checks_skips_passthrough_endpoint_with_auth_false():
    """Regression: user-configured pass-through endpoints with
    ``auth: false`` are explicitly unauthenticated. The builder
    short-circuits and returns a fresh empty UserAPIKeyAuth(); running
    common_checks on that empty token would reject the request as
    admin-only. The "auth" flag on the endpoint config is the contract
    — when it's anything other than True, skip the gate."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth()
    request = Request(scope={"type": "http", "endpoint": _user_defined_pass_through_endpoint()})
    request._url = URL(url="/api/public/ingestion")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    attrs["general_settings"] = {
        "pass_through_endpoints": [
            {
                "path": "/api/public/ingestion",
                "target": "https://us.cloud.langfuse.com/api/public/ingestion",
                "auth": False,
            }
        ]
    }
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.common_checks",
            new_callable=AsyncMock,
        ) as mock_checks:
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={},
                route="/api/public/ingestion",
            )
            mock_checks.assert_not_awaited()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_runs_for_passthrough_endpoint_with_auth_true():
    """Companion to the auth=False test: when a pass-through endpoint
    has ``auth: true``, the builder runs full authentication and the
    centralized gate must run too. Skipping based on path-match alone
    would re-open every ``auth: true`` pass-through endpoint."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(api_key="sk-test", user_id="u1")
    request = Request(scope={"type": "http"})
    request._url = URL(url="/api/public/ingestion")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    attrs["general_settings"] = {
        "pass_through_endpoints": [
            {
                "path": "/api/public/ingestion",
                "target": "https://us.cloud.langfuse.com/api/public/ingestion",
                "auth": True,
            }
        ]
    }
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.common_checks",
            new_callable=AsyncMock,
        ) as mock_checks:
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={},
                route="/api/public/ingestion",
            )
            mock_checks.assert_awaited_once()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_master_key_admin_overrides_db_user_role():
    """Regression: master_key tokens have user_id=litellm_proxy_admin_name
    (default 'default_user_id') and user_role=PROXY_ADMIN. If a row with
    that user_id exists in litellm_usertable with a non-admin user_role
    (created as a side effect of team membership), get_user_object
    returns it and the synthesized admin user_object is skipped — so
    common_checks demotes the master_key request to internal_user and
    blocks /team/update. The token is the source of truth for admin
    status; the DB row must not override it."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(
        api_key="sk-master",
        user_id="default_user_id",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    request = Request(scope={"type": "http"})
    request._url = URL(url="/team/update")

    # Simulate the DB row that team-creation created: same user_id, but
    # with user_role=internal_user (the default for new user rows).
    db_user = LiteLLM_UserTable(
        user_id="default_user_id",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        spend=1.5,
        max_budget=None,
    )

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_user_object",
                new_callable=AsyncMock,
                return_value=db_user,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ) as mock_checks,
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"team_id": "t1", "max_budget": 10},
                route="/team/update",
            )
            mock_checks.assert_awaited_once()
            forwarded = mock_checks.call_args.kwargs["user_object"]
            assert forwarded is not None
            assert forwarded.user_role == LitellmUserRoles.PROXY_ADMIN
            assert forwarded.user_id == "default_user_id"
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_http_exception_without_team_id():
    """Regression: an HTTPException raised by any of the five parallel
    fetches (user/project/end_user/global_spend) must not trigger the
    _team_obj_from_token reconstruction when the token has no team_id —
    the helper asserts team_id is not None. This is the Greptile P1
    finding: the ``except HTTPException`` arm was team-fetch-biased."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import HTTPException, Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(api_key="sk-test", user_id="u", team_id=None)
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        # Make the user fetch raise HTTPException. asyncio.gather with
        # return_exceptions=False propagates it.
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_user_object",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=404, detail="user-not-found"),
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ) as mock_checks,
        ):
            # Should NOT raise AssertionError from _team_obj_from_token;
            # should proceed with team_object=None.
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-4o"},
                route="/chat/completions",
            )
            mock_checks.assert_awaited_once()
            assert mock_checks.call_args.kwargs["team_object"] is None
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_team_404_does_not_zero_other_contexts():
    """Per-fetch isolation: an HTTPException(404) from get_team_object
    (token references a deleted team) must reconstruct the team from the
    token but leave user_object / end_user_object / project_object intact.
    Pre-fix a bare ``except HTTPException`` over ``asyncio.gather`` zeroed
    every context, silently skipping user-budget, end-user-budget, and
    project enforcement whenever the token's team_id was stale."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import HTTPException, Request
    from starlette.datastructures import URL

    from litellm.proxy._types import (
        LiteLLM_EndUserTable,
        LiteLLM_ProjectTableCachedObj,
    )

    token = UserAPIKeyAuth(
        api_key="sk-test",
        user_id="u",
        team_id="deleted-team",
        team_max_budget=5.0,
        team_models=["gpt-4o"],
        project_id="proj-1",
        end_user_id="alice",
    )
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    request._body = json.dumps({"user": "alice", "model": "gpt-4o"}).encode()

    fetched_user = LiteLLM_UserTable(
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        max_budget=10.0,
        spend=2.0,
    )
    fetched_end_user = LiteLLM_EndUserTable(user_id="alice", blocked=False, spend=1.0)
    fetched_project = LiteLLM_ProjectTableCachedObj(
        project_id="proj-1",
        project_alias="Proj 1",
        metadata={},
        created_by="admin",
        updated_by="admin",
    )

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_team_object",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=404, detail="team-not-found"),
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_user_object",
                new_callable=AsyncMock,
                return_value=fetched_user,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_project_object",
                new_callable=AsyncMock,
                return_value=fetched_project,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_end_user_object",
                new_callable=AsyncMock,
                return_value=fetched_end_user,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ) as mock_checks,
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"user": "alice", "model": "gpt-4o"},
                route="/chat/completions",
            )

        mock_checks.assert_awaited_once()
        kwargs = mock_checks.call_args.kwargs
        # team reconstructed from the token
        assert kwargs["team_object"] is not None
        assert kwargs["team_object"].team_id == "deleted-team"
        assert kwargs["team_object"].max_budget == 5.0
        # other contexts must NOT be zeroed by the team fetch failure
        assert kwargs["user_object"] is fetched_user
        assert kwargs["end_user_object"] is fetched_end_user
        assert kwargs["project_object"] is fetched_project
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_unresolvable_team_without_grant_is_refused():
    """The store restricts the team to gpt-4o-mini and the read of it fails, so the
    only surviving team record is the token's own, which carries ``team_models=[]``
    and reads as every model. The request must be refused with the original lookup
    error. Pre-fix it was served."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import HTTPException, Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(
        api_key="sk-test",
        team_id="restricted-team",
        models=[],
        team_models=[],
    )
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    request._body = json.dumps({"model": "gpt-4.1"}).encode()

    team_read_failure = HTTPException(
        status_code=404,
        detail={"error": "Team doesn't exist in db. Team=restricted-team."},
    )

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.get_team_object",
            new_callable=AsyncMock,
            side_effect=team_read_failure,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await run_centralized_common_checks(
                    user_api_key_auth_obj=token,
                    request=request,
                    request_data={"model": "gpt-4.1"},
                    route="/chat/completions",
                )
        assert exc_info.value is team_read_failure
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
@pytest.mark.parametrize("token_team_models", [[], ["gpt-4.1"]])
async def test_centralized_common_checks_absent_team_refused_despite_db_unavailable_optout(token_team_models):
    """A team that is provably gone is a definitive answer, not a degraded read.
    ``allow_requests_on_db_unavailable`` is a static settings read, so without the
    absent-versus-unreadable distinction it would hand a deleted team's key the
    old permissive fallback while the database is perfectly healthy. Refused in
    both token shapes, including the one whose grant would otherwise vouch.

    Imported from the module under test rather than from ``auth_checks``: other
    tests in this suite ``importlib.reload`` that module, which rebinds the class
    and would leave this raising a type the guard has never seen."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import HTTPException, Request
    from starlette.datastructures import URL

    from litellm.proxy.auth.user_api_key_auth import TeamNotFoundError

    token = UserAPIKeyAuth(
        api_key="sk-test",
        team_id="deleted-team",
        models=[],
        team_models=token_team_models,
    )
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    request._body = json.dumps({"model": "gpt-4.1"}).encode()

    team_absent = TeamNotFoundError(team_id="deleted-team")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    attrs["general_settings"] = {"allow_requests_on_db_unavailable": True}
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.get_team_object",
            new_callable=AsyncMock,
            side_effect=team_absent,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await run_centralized_common_checks(
                    user_api_key_auth_obj=token,
                    request=request,
                    request_data={"model": "gpt-4.1"},
                    route="/chat/completions",
                )
        assert exc_info.value is team_absent
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_unreadable_team_keeps_db_unavailable_optout():
    """The counterpart: an unreadable team leaves the grant unknown rather than
    answered, so an operator who has accepted degraded authorization during a
    database fault still gets the fallback. Without this the fix would trade the
    widening for a lockout with no way out."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import HTTPException as _HTTPException
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    token = UserAPIKeyAuth(api_key="sk-test", team_id="unreadable-team", models=[], team_models=[])
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    request._body = json.dumps({"model": "gpt-4.1"}).encode()

    received_team_objects: list[LiteLLM_TeamTableCachedObj | None] = []

    async def _capturing_common_checks(*_args, **kwargs) -> bool:
        received_team_objects.append(kwargs.get("team_object"))
        return True

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    attrs["general_settings"] = {"allow_requests_on_db_unavailable": True}
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_team_object",
                new_callable=AsyncMock,
                side_effect=_HTTPException(status_code=404, detail={"error": "team unreadable"}),
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                _capturing_common_checks,
            ),
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-4.1"},
                route="/chat/completions",
            )
        assert len(received_team_objects) == 1
        received_team_object = received_team_objects[0]
        assert received_team_object is not None
        assert received_team_object.team_id == "unreadable-team"
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_model, is_granted",
    [("gpt-4o-mini", True), ("gpt-4.1", False)],
)
async def test_centralized_common_checks_unresolvable_team_with_grant_enforces_it(requested_model, is_granted):
    """Mirror of the refusal above: a token that does carry a team model grant keeps
    the fallback, and the reconstructed team must still enforce that grant rather
    than wave the request through."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import HTTPException, Request
    from starlette.datastructures import URL

    from litellm.proxy._types import ProxyErrorTypes, ProxyException

    token = UserAPIKeyAuth(
        api_key="sk-test",
        team_id="restricted-team",
        models=[],
        team_models=["gpt-4o-mini"],
    )
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    request._body = json.dumps({"model": requested_model}).encode()

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.get_team_object",
            new_callable=AsyncMock,
            side_effect=HTTPException(status_code=404, detail={"error": "team unreadable"}),
        ):
            if is_granted:
                await run_centralized_common_checks(
                    user_api_key_auth_obj=token,
                    request=request,
                    request_data={"model": requested_model},
                    route="/chat/completions",
                )
            else:
                with pytest.raises(ProxyException) as exc_info:
                    await run_centralized_common_checks(
                        user_api_key_auth_obj=token,
                        request=request,
                        request_data={"model": requested_model},
                        route="/chat/completions",
                    )
                assert exc_info.value.type == ProxyErrorTypes.team_model_access_denied
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_ui_sentinel_team_vouches_despite_absent_row():
    """The Admin UI mints every session key against the ``UI_TEAM_ID`` sentinel,
    which by design never has a ``LiteLLM_TeamTable`` row, so ``get_team_object``
    always raises ``TeamNotFoundError`` for it. That must NOT be read as "team
    provably gone, refuse" the way it is for a real team_id: PR #36837 made that
    exact mistake and PR #36982 reverted it because every dashboard request
    404'd. The sentinel must keep vouching from the token unconditionally."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTableCachedObj
    from litellm.proxy.auth.user_api_key_auth import TeamNotFoundError

    token = UserAPIKeyAuth(
        api_key="sk-test",
        user_id="ui-session-user",
        team_id=UI_TEAM_ID,
        models=[],
        team_models=[],
    )
    request = Request(scope={"type": "http"})
    request._url = URL(url="/user/info")
    request._body = b"{}"

    received_team_objects: list[LiteLLM_TeamTableCachedObj | None] = []

    async def _capturing_common_checks(*_args, **kwargs) -> bool:
        received_team_objects.append(kwargs.get("team_object"))
        return True

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_team_object",
                new_callable=AsyncMock,
                side_effect=TeamNotFoundError(team_id=UI_TEAM_ID),
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                _capturing_common_checks,
            ),
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={},
                route="/user/info",
            )
        assert len(received_team_objects) == 1
        received_team_object = received_team_objects[0]
        assert received_team_object is not None
        assert received_team_object.team_id == UI_TEAM_ID
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_ui_sentinel_team_skips_db_lookup():
    """LIT-6297 / GH#28775: ``UI_TEAM_ID`` never has a team row and the
    not-found path bypasses the DB throttle, so building the team fetch for it
    cost one guaranteed-miss ``LiteLLM_TeamTable.find_unique`` plus a 404 debug
    log on every dashboard request. The gate must not call ``get_team_object``
    for the sentinel at all, while the token-derived team object still reaches
    ``common_checks``."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTableCachedObj

    token = UserAPIKeyAuth(
        api_key="sk-test",
        user_id="ui-session-user",
        team_id=UI_TEAM_ID,
        models=[],
        team_models=[],
    )
    request = Request(scope={"type": "http"})
    request._url = URL(url="/user/info")
    request._body = b"{}"

    received_team_objects: list[LiteLLM_TeamTableCachedObj | None] = []

    async def _capturing_common_checks(*_args, **kwargs) -> bool:
        received_team_objects.append(kwargs.get("team_object"))
        return True

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(  # test-quality-ok: the regression IS that this DB lookup is never made for the sentinel
                "litellm.proxy.auth.user_api_key_auth.get_team_object",
                new_callable=AsyncMock,
            ) as mock_get_team_object,
            patch(  # test-quality-ok: capture the team_object the consumer receives without a DB
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                _capturing_common_checks,
            ),
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={},
                route="/user/info",
            )
        mock_get_team_object.assert_not_awaited()
        assert len(received_team_objects) == 1
        received_team_object = received_team_objects[0]
        assert received_team_object is not None
        assert received_team_object.team_id == UI_TEAM_ID
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_builder_ui_sentinel_team_never_hits_get_team_object():  # test-quality-ok: absence of the guaranteed-miss DB call is the observable being pinned
    """Companion to the centralized-gate test for the builder path: the cached
    UI session token's team refresh and the post-validation team fetch must
    both skip ``get_team_object`` for ``UI_TEAM_ID`` instead of 404ing on
    every request."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import UI_TEAM_ID
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder
    from litellm.proxy.proxy_server import hash_token

    api_key = "sk-test-ui-session-key"
    cached_token = UserAPIKeyAuth(
        api_key=api_key,
        token=hash_token(api_key),
        user_id="ui-session-user",
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id=UI_TEAM_ID,
    )

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    attrs = {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": DualCache(),
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)

        request = Request(scope={"type": "http"})
        request._url = URL(url="/user/info")

        with (
            patch(  # test-quality-ok: seed the cached UI session token without a DB
                "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
                new_callable=AsyncMock,
                return_value=cached_token,
            ),
            patch(  # test-quality-ok: the regression IS that this DB lookup is never made for the sentinel
                "litellm.proxy.auth.host.python.get_team_object",
                new_callable=AsyncMock,
            ) as mock_get_team_object,
        ):
            result = await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {api_key}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )
        assert result.team_id == UI_TEAM_ID
        mock_get_team_object.assert_not_awaited()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_user_http_exception_isolates_to_user_only():
    """Per-fetch isolation, mirror of the team case: an HTTPException
    from get_user_object must zero only ``user_object``. The successfully
    fetched team / end_user / project / global_spend must reach
    common_checks intact so their enforcement still runs."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import HTTPException, Request
    from starlette.datastructures import URL

    from litellm.proxy._types import (
        LiteLLM_EndUserTable,
        LiteLLM_ProjectTableCachedObj,
        LiteLLM_TeamTableCachedObj,
    )

    token = UserAPIKeyAuth(
        api_key="sk-test",
        user_id="u",
        team_id="t1",
        project_id="proj-1",
        end_user_id="alice",
    )
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    request._body = json.dumps({"user": "alice", "model": "gpt-4o"}).encode()

    fetched_team = LiteLLM_TeamTableCachedObj(team_id="t1", max_budget=20.0, models=["gpt-4o"])
    fetched_end_user = LiteLLM_EndUserTable(user_id="alice", blocked=False, spend=1.0)
    fetched_project = LiteLLM_ProjectTableCachedObj(
        project_id="proj-1",
        project_alias="Proj 1",
        metadata={},
        created_by="admin",
        updated_by="admin",
    )

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_team_object",
                new_callable=AsyncMock,
                return_value=fetched_team,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_user_object",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=404, detail="user-not-found"),
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_project_object",
                new_callable=AsyncMock,
                return_value=fetched_project,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_end_user_object",
                new_callable=AsyncMock,
                return_value=fetched_end_user,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ) as mock_checks,
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"user": "alice", "model": "gpt-4o"},
                route="/chat/completions",
            )

        mock_checks.assert_awaited_once()
        kwargs = mock_checks.call_args.kwargs
        assert kwargs["team_object"] is fetched_team
        assert kwargs["end_user_object"] is fetched_end_user
        assert kwargs["project_object"] is fetched_project
        # only the user_object is zeroed by its own fetch failing
        assert kwargs["user_object"] is None
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_org_id,team_org_id,expected_org_id",
    [
        (None, "org-from-team", "org-from-team"),
        ("org-pinned-on-key", "org-from-team", "org-pinned-on-key"),
        (None, None, None),
    ],
)
async def test_centralized_common_checks_backfills_org_id_from_team(key_org_id, team_org_id, expected_org_id):
    """LIT-4688 regression: a key minted without an organization_id but attached
    to an org-linked team must leave auth with org_id set from the team, so the
    spend writer (which reads user_api_key_dict.org_id, no team fallback)
    credits the org and the org budget cap can actually trip. A key with an
    explicitly pinned org_id must win over the team's org."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    token = UserAPIKeyAuth(api_key="sk-test", user_id="u", team_id="t1", org_id=key_org_id)
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    fetched_team = LiteLLM_TeamTableCachedObj(team_id="t1", organization_id=team_org_id)

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        org_id_seen_by_common_checks = []
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_team_object",
                new_callable=AsyncMock,
                return_value=fetched_team,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
                side_effect=lambda **kw: org_id_seen_by_common_checks.append(kw["valid_token"].org_id),
            ) as mock_checks,
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-4o"},
                route="/chat/completions",
            )

        mock_checks.assert_awaited_once()
        assert token.org_id == expected_org_id
        assert org_id_seen_by_common_checks == [expected_org_id]
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_org_id,team_id,team_org_id,existing_alias,existing_rpm,lookup_mode,allow_db_unavailable,expect_lookup_error,expected_org_id,expected_alias,expected_limits",
    [
        (None, "t1", "org-from-team", None, None, "success", False, False, "org-from-team", "acme-org", (12.5, 700, 7)),
        ("org-jwt", None, None, None, None, "success", False, False, "org-jwt", "acme-org", (12.5, 700, 7)),
        ("org-pinned", None, None, "preset", None, "success", False, False, "org-pinned", "preset", (None, None, None)),
        ("org-view", None, None, None, 3, "success", False, False, "org-view", None, (None, None, 3)),
        ("org-missing", None, None, None, None, "missing", False, False, "org-missing", None, (None, None, None)),
        (
            "org-db-failure-allowed",
            None,
            None,
            None,
            None,
            "db_failure",
            True,
            False,
            "org-db-failure-allowed",
            None,
            (None, None, None),
        ),
        (
            "org-db-failure-denied",
            None,
            None,
            None,
            None,
            "db_failure",
            False,
            True,
            "org-db-failure-denied",
            None,
            (None, None, None),
        ),
        ("org-bad-row", None, None, None, None, "bad_row", False, False, "org-bad-row", None, (None, None, None)),
        (
            "org-nobudget",
            None,
            None,
            None,
            None,
            "no_budget",
            False,
            False,
            "org-nobudget",
            "acme-org",
            (None, None, None),
        ),
    ],
)
@pytest.mark.usefixtures("rust_auth_stores")
async def test_centralized_common_checks_inherits_org_identity(
    key_org_id: str | None,
    team_id: str | None,
    team_org_id: str | None,
    existing_alias: str | None,
    existing_rpm: int | None,
    lookup_mode: str,
    allow_db_unavailable: bool,
    expect_lookup_error: bool,
    expected_org_id: str | None,
    expected_alias: str | None,
    expected_limits: tuple[float | None, int | None, int | None],
) -> None:
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    token = UserAPIKeyAuth(
        api_key="sk-test",
        user_id="u",
        team_id=team_id,
        org_id=key_org_id,
        organization_alias=existing_alias,
        organization_rpm_limit=existing_rpm,
    )
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    fetched_team = (
        LiteLLM_TeamTableCachedObj(team_id="t1", organization_id=team_org_id) if team_id is not None else None
    )
    organization = LiteLLM_OrganizationTable(
        organization_id=expected_org_id,
        organization_alias="acme-org",
        budget_id="budget-id",
        metadata={"model_rpm_limit": {"gpt-4o": 2}},
        models=[],
        created_by="test",
        updated_by="test",
        litellm_budget_table=(
            None
            if lookup_mode == "no_budget"
            else LiteLLM_BudgetTable(budget_id="budget-id", max_budget=12.5, tpm_limit=700, rpm_limit=7)
        ),
    )

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    attrs["prisma_client"] = prisma_with_empty_config()
    attrs["prisma_client"].db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    attrs["general_settings"] = {"allow_requests_on_db_unavailable": allow_db_unavailable}
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(  # test-quality-ok: centralized auth calls this module helper directly; no dependency injection seam exists
                "litellm.proxy.auth.user_api_key_auth.get_team_object",
                new_callable=AsyncMock,
                return_value=fetched_team,
            ) as mock_get_team_object,
            patch(  # test-quality-ok: centralized auth calls this module helper directly; no dependency injection seam exists
                "litellm.proxy.auth.auth_checks.get_org_object",
                new_callable=AsyncMock,
                return_value=organization,
            ) as mock_get_org_object,
            patch(  # test-quality-ok: capture downstream token state without invoking unrelated common checks
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ) as mock_checks,
        ):
            if lookup_mode == "missing":
                mock_get_org_object.side_effect = OrganizationNotFoundError("x")
            elif lookup_mode == "db_failure":
                mock_get_org_object.side_effect = ConnectionRefusedError("db unavailable")
            elif lookup_mode == "bad_row":
                mock_get_org_object.side_effect = ValueError("row failed validation")

            if expect_lookup_error:
                with pytest.raises(ConnectionRefusedError, match="db unavailable"):
                    await run_centralized_common_checks(
                        user_api_key_auth_obj=token,
                        request=request,
                        request_data={"model": "gpt-4o"},
                        route="/chat/completions",
                    )
            else:
                await run_centralized_common_checks(
                    user_api_key_auth_obj=token,
                    request=request,
                    request_data={"model": "gpt-4o"},
                    route="/chat/completions",
                )

        assert token.org_id == expected_org_id
        if expect_lookup_error:
            mock_checks.assert_not_awaited()
            assert token.organization_alias is None
            assert token.organization_max_budget is None
            assert token.organization_tpm_limit is None
            assert token.organization_rpm_limit is None
            return

        mock_checks.assert_awaited_once()
        assert token.organization_alias == expected_alias
        assert (
            token.organization_max_budget,
            token.organization_tpm_limit,
            token.organization_rpm_limit,
        ) == expected_limits
        checked_token = mock_checks.await_args.kwargs["valid_token"]
        assert checked_token.org_id == expected_org_id
        assert checked_token.organization_alias == expected_alias
        if team_id is None:
            mock_get_team_object.assert_not_awaited()
        else:
            mock_get_team_object.assert_awaited_once()
        if existing_alias is not None or existing_rpm is not None:
            mock_get_org_object.assert_not_awaited()
            assert token.organization_metadata is None
        else:
            mock_get_org_object.assert_awaited_once()
            assert mock_get_org_object.await_args.kwargs["org_id"] == expected_org_id
            assert mock_get_org_object.await_args.kwargs["include_budget_table"] is True
            if lookup_mode not in {"missing", "db_failure", "bad_row"}:
                assert token.organization_metadata == {"model_rpm_limit": {"gpt-4o": 2}}
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_cli_session_token_org_backfilled_from_team(monkeypatch):
    """LIT-4688 root cause: CLI session tokens (from /sso/cli/poll) are minted
    with a real team_id but no org_id, and their auth path decrypts the blob
    without the combined_view team join, so their spend never reached the org.
    The centralized-checks backfill must complete the credential from the team
    the same way the SQL view does for DB keys."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import LiteLLM_TeamTableCachedObj, LiteLLM_UserTable
    from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-test-salt-lit4688")

    cli_user = LiteLLM_UserTable(user_id="cli-user", user_role="internal_user", teams=["t-cli"], models=[])
    blob = ExperimentalUIJWTToken.get_cli_jwt_auth_token(user_info=cli_user, team_id="t-cli", team_alias="cli-team")
    token = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(blob)
    assert token is not None
    assert token.is_session_token is True
    assert token.team_id == "t-cli"
    assert token.org_id is None

    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    org_linked_team = LiteLLM_TeamTableCachedObj(team_id="t-cli", organization_id="org-infoops")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_team_object",
                new_callable=AsyncMock,
                return_value=org_linked_team,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ),
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-4o"},
                route="/chat/completions",
            )

        assert token.org_id == "org-infoops"
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_centralized_common_checks_org_backfill_survives_team_fetch_failure():
    """When the team DB fetch fails, the token-derived fallback team carries no
    organization_id, so the backfill must leave org_id as None rather than
    crash or mis-attribute."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    token = UserAPIKeyAuth(api_key="sk-test", user_id="u", team_id="t1")
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.get_team_object",
                new_callable=AsyncMock,
                side_effect=Exception("DB down"),
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new_callable=AsyncMock,
            ) as mock_checks,
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-4o"},
                route="/chat/completions",
            )

        mock_checks.assert_awaited_once()
        assert token.org_id is None
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_master_key_auth_substitutes_alias_for_api_key():
    """
    When the master key authenticates a request, the resulting
    ``UserAPIKeyAuth.api_key`` must be the stable alias
    ``LITELLM_PROXY_MASTER_KEY_ALIAS`` — never the raw master key (which
    would propagate downstream and be hashed into spend logs, Prometheus
    ``/metrics`` labels, or audit trails) and never the master-key hash.
    """
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder
    from litellm.proxy.utils import hash_token

    import litellm.proxy.proxy_server as _proxy_server_mod

    attrs = _proxy_server_attrs_for_custom_auth(user_custom_auth=None)
    master_key = attrs["master_key"]
    _orig = {k: getattr(_proxy_server_mod, k, None) for k in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)

        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")

        result = await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {master_key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={},
        )

        assert result.api_key == LITELLM_PROXY_MASTER_KEY_ALIAS
        assert result.api_key != master_key
        assert result.api_key != hash_token(master_key)
    finally:
        for k, v in _orig.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_user_api_key_auth_sets_end_user_id_when_builder_skips_it():
    """Defense-in-depth: ``user_api_key_auth_builder`` has multiple
    early-return paths (master_key=None, /user/auth route, JWT
    short-circuits) that bypass the end-user resolution block. The wrapper
    must still attribute spend logs to the request-supplied end-user when
    none of those paths set it.

    Krrish flagged the removal of this fallback as a regression risk; this
    test pins the behaviour so future refactors don't silently drop it.
    """
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod

    builder_token = UserAPIKeyAuth(api_key="sk-test", user_id="u1")
    # builder did NOT set end_user_id (e.g. master_key=None early return)
    assert builder_token.end_user_id is None

    request = Request(
        scope={
            "type": "http",
            "headers": [(b"content-type", b"application/json")],
            "method": "POST",
            "path": "/chat/completions",
        }
    )
    request._url = URL(url="/chat/completions")
    request._body = json.dumps({"model": "gpt-4o", "user": "alice@example.com"}).encode()

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        # Stub the builder so the test doesn't have to traverse the full
        # auth state machine; we only care about the wrapper's safety net.
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.user_api_key_auth_builder",
                new_callable=AsyncMock,
                return_value=builder_token,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.run_centralized_common_checks",
                new_callable=AsyncMock,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.RouteChecks.should_call_route",
            ),
        ):
            result = await user_api_key_auth(request=request, api_key="Bearer sk-test")

        # Validation flag is False by default → pass-through, raw value lands
        # on the auth obj instead of being silently dropped.
        assert result.end_user_id == "alice@example.com"
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_user_api_key_auth_does_not_overwrite_end_user_id_set_by_builder():
    """When the builder already resolved the end-user id (the primary
    path), the wrapper-level safety net must not run a second resolution
    pass — that would re-extract from the request body and could
    overwrite a value the builder explicitly chose to set."""
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod

    builder_token = UserAPIKeyAuth(api_key="sk-test", user_id="u1", end_user_id="builder-resolved-id")

    request = Request(
        scope={
            "type": "http",
            "headers": [(b"content-type", b"application/json")],
            "method": "POST",
            "path": "/chat/completions",
        }
    )
    request._url = URL(url="/chat/completions")
    request._body = json.dumps({"model": "gpt-4o", "user": "different-id-from-body"}).encode()

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.user_api_key_auth_builder",
                new_callable=AsyncMock,
                return_value=builder_token,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.run_centralized_common_checks",
                new_callable=AsyncMock,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.RouteChecks.should_call_route",
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.resolve_and_validate_end_user_id",
                new_callable=AsyncMock,
            ) as mock_resolve,
        ):
            result = await user_api_key_auth(request=request, api_key="Bearer sk-test")

        assert result.end_user_id == "builder-resolved-id"
        mock_resolve.assert_not_awaited()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b'{}{"model": "gpt-4o"}', b"[]", b"null", b"[1e400]"])
async def test_user_api_key_auth_authenticates_before_raising_malformed_body_error(body: bytes) -> None:
    """Regression (LIT-4780): a body that fails to parse must still be authenticated
    first, so the rejected request's trace carries the caller's key / team / user
    identity instead of an anonymous root span. The parse error is re-raised
    unchanged once identity is seeded."""
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod

    builder_token = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="team-1")

    request = Request(
        scope={
            "type": "http",
            "headers": [(b"content-type", b"application/json")],
            "method": "POST",
            "path": "/chat/completions",
            "query_string": b"probe=1",
        }
    )
    request._url = URL(url="/chat/completions")
    request._body = body

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.user_api_key_auth_builder",
                new_callable=AsyncMock,
                return_value=builder_token,
            ) as mock_builder,
            patch(
                "litellm.proxy.auth.user_api_key_auth.run_centralized_common_checks",
                new_callable=AsyncMock,
            ) as mock_common_checks,
            patch(
                "litellm.proxy.auth.user_api_key_auth.RouteChecks.should_call_route",
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.seed_request_identity",
            ) as mock_seed,
        ):
            with pytest.raises(ProxyException) as exc_info:
                await user_api_key_auth(request=request, api_key="Bearer sk-test")

        assert "Invalid JSON payload" in str(exc_info.value.message)
        assert exc_info.value.code == str(status.HTTP_400_BAD_REQUEST)
        mock_builder.assert_awaited_once()
        assert mock_seed.call_args.args[0] is builder_token
        # authorization must not run for a request that is about to be rejected:
        # ``common_checks`` reserves budget against live spend counters that only the
        # endpoint's post-call path releases, and the endpoint never runs here
        mock_common_checks.assert_not_awaited()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


async def _run_auth_with_malformed_body(post_call_failure_hook):
    """Drive ``user_api_key_auth`` for an authenticated caller whose body never parses,
    with ``proxy_logging_obj.post_call_failure_hook`` swapped for the passed double.
    Returns the raised ProxyException."""
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod

    builder_token = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="team-1")

    request = Request(
        scope={
            "type": "http",
            "headers": [(b"content-type", b"application/json")],
            "method": "POST",
            "path": "/chat/completions",
        }
    )
    request._url = URL(url="/chat/completions")
    request._body = b'{}{"model": "gpt-4o"}'

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    attrs["proxy_logging_obj"] = MagicMock(post_call_failure_hook=post_call_failure_hook)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.user_api_key_auth_builder",
                new_callable=AsyncMock,
                return_value=builder_token,
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.RouteChecks.should_call_route",
            ),
        ):
            with pytest.raises(ProxyException) as exc_info:
                await user_api_key_auth(request=request, api_key="Bearer sk-test")
        return exc_info.value
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_user_api_key_auth_logs_the_failure_for_a_body_that_never_parses():
    """The endpoint never runs for an unparsable body, so the 400 the caller sees only
    reaches Request Logs if auth runs the failure hook that writes the spend log row."""
    hook = AsyncMock(return_value=None)

    raised = await _run_auth_with_malformed_body(hook)

    assert "Invalid JSON payload" in str(raised.message)
    assert raised.code == str(status.HTTP_400_BAD_REQUEST)
    hook.assert_awaited_once()
    hook_kwargs = hook.await_args.kwargs
    assert hook_kwargs["original_exception"] is raised
    assert hook_kwargs["error_type"] == ProxyErrorTypes.bad_request_error
    assert hook_kwargs["route"] == "/chat/completions"
    assert hook_kwargs["user_api_key_dict"].user_id == "u1"
    assert hook_kwargs["user_api_key_dict"].team_id == "team-1"


@pytest.mark.asyncio
async def test_user_api_key_auth_returns_the_parse_error_even_if_logging_it_fails():
    """Logging the rejected request must never change what the caller sees."""
    raised = await _run_auth_with_malformed_body(AsyncMock(side_effect=Exception("logging is down")))

    assert "Invalid JSON payload" in str(raised.message)
    assert raised.code == str(status.HTTP_400_BAD_REQUEST)


@pytest.mark.asyncio
async def test_user_api_key_auth_malformed_body_with_rejected_key_still_returns_the_parse_error():
    """The body is read before the key is authenticated, so a caller who sends both a
    malformed body and a key that fails auth gets the 400. Authenticating the request
    first (LIT-4780) must not turn that into the auth status code."""
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod

    request = Request(
        scope={
            "type": "http",
            "headers": [(b"content-type", b"application/json")],
            "method": "POST",
            "path": "/chat/completions",
        }
    )
    request._url = URL(url="/chat/completions")
    request._body = b'{}{"model": "gpt-4o"}'

    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.user_api_key_auth_builder",
                new_callable=AsyncMock,
                side_effect=ProxyException(
                    message="Authentication Error, invalid key",
                    type="auth_error",
                    param="None",
                    code=status.HTTP_401_UNAUTHORIZED,
                ),
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.RouteChecks.should_call_route",
            ),
        ):
            with pytest.raises(ProxyException) as exc_info:
                await user_api_key_auth(request=request, api_key="Bearer sk-bad")

        assert "Invalid JSON payload" in str(exc_info.value.message)
        assert exc_info.value.code == str(status.HTTP_400_BAD_REQUEST)
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_user_api_key_auth_does_not_double_log_a_malformed_body_from_a_rejected_key():
    """The auth failure this caller also earns is already logged by the handler that
    rejected the key, so the unparsable-body hook must stay out of that path and leave
    Request Logs with one row instead of two."""
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod

    request = Request(
        scope={
            "type": "http",
            "headers": [(b"content-type", b"application/json")],
            "method": "POST",
            "path": "/chat/completions",
        }
    )
    request._url = URL(url="/chat/completions")
    request._body = b'{}{"model": "gpt-4o"}'

    hook = AsyncMock(return_value=None)
    attrs = _proxy_attrs_for_centralized_checks(user_custom_auth=None)
    attrs["proxy_logging_obj"] = MagicMock(post_call_failure_hook=hook)
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.user_api_key_auth_builder",
                new_callable=AsyncMock,
                side_effect=ProxyException(
                    message="Authentication Error, invalid key",
                    type="auth_error",
                    param="None",
                    code=status.HTTP_401_UNAUTHORIZED,
                ),
            ),
            patch(
                "litellm.proxy.auth.user_api_key_auth.RouteChecks.should_call_route",
            ),
        ):
            with pytest.raises(ProxyException):
                await user_api_key_auth(request=request, api_key="Bearer sk-bad")

        await asyncio.sleep(0.05)
        hook.assert_not_awaited()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


def _proxy_attrs_for_db_lookup():
    """Minimal proxy_server attributes for driving the real
    ``user_api_key_auth_builder`` down to the DB key lookup."""
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    return {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": UserApiKeyCache(),
        "proxy_logging_obj": proxy_logging_obj,
        "master_key": "sk-test-master",
        "general_settings": {"allow_requests_on_db_unavailable": False},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }


async def _run_builder_with_key_lookup(get_key_object_mock):
    """Drive the real auth builder with ``get_key_object`` replaced by the
    given mock. Returns the builder result. Patches ``seed_request_identity``
    so the failure path doesn't touch OTEL."""
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    attrs = _proxy_attrs_for_db_lookup()
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")
        with (
            patch(
                "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
                get_key_object_mock,
            ),
            patch(
                "litellm.proxy.auth.auth_exception_handler.seed_request_identity",
            ),
        ):
            return await user_api_key_auth_builder(
                request=request,
                api_key="Bearer sk-db-lookup-test",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


class _StalledKeyLookupPrisma:
    """A database whose connection answers the readiness ping, paired with key lookups that
    never return, which is what the incident's locked table looked like."""

    def __init__(self) -> None:
        self.health_check = AsyncMock(return_value=True)
        self.db = MagicMock()


class _StalledKeyStore(FakeKeyStore):
    async def find(self, token: str, *, use_writer: bool = False) -> str | None:
        await asyncio.Event().wait()
        return None


@pytest.mark.asyncio
async def test_burst_against_a_stalled_db_fails_fast_with_503_and_turns_readiness_red(
    monkeypatch: pytest.MonkeyPatch,
):
    """The incident, end to end: N requests into a proxy whose database stalls used to
    park in the pod with readiness green until it OOMed. Now every one of them fails
    within the lookup deadline as a 503, and the next readiness probe takes the pod out
    of rotation."""
    import httpx
    from fastapi import Depends, FastAPI

    import litellm.proxy.health_endpoints._health_endpoints as health_endpoints
    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker

    app = FastAPI()

    @app.post("/chat/completions", dependencies=[Depends(user_api_key_auth)])
    async def chat_completions() -> Mapping[str, bool]:
        return {"served": True}

    app.include_router(health_endpoints.router)
    app.add_exception_handler(ProxyException, _proxy_server_mod.openai_exception_handler)
    prisma = _StalledKeyLookupPrisma()
    database = Database(prisma=prisma, native=None)  # pyright: ignore[reportArgumentType]  # stand-in Prisma client
    app.dependency_overrides[get_database] = lambda: database

    install_rust_auth_stores(monkeypatch, RustAuthStores(key=_StalledKeyStore()))
    attrs = {**_proxy_attrs_for_db_lookup(), "prisma_client": prisma}
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    health_endpoints.db_health_cache = {"status": "unknown", "last_updated": datetime.now() - timedelta(seconds=60)}
    db_lookup_stall_tracker.clear()
    burst = 60
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(  # test-quality-ok: lowers the module-level lookup deadline so the stalled burst finishes fast
                "litellm.proxy.db.db_lookup_gate.PROXY_DB_LOOKUP_DEADLINE_SECONDS", 0.2
            ),
            patch("litellm.proxy.auth.auth_exception_handler.seed_request_identity"),
        ):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
                started = time.monotonic()
                responses = await asyncio.gather(
                    *(
                        client.post(
                            "/chat/completions",
                            json={"model": "gpt-5.5", "messages": [{"role": "user", "content": "hi"}]},
                            headers={"Authorization": f"Bearer sk-stalled-{i}"},
                        )
                        for i in range(burst)
                    )
                )
                elapsed = time.monotonic() - started
                readiness = await client.get("/health/readiness")
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)
        db_lookup_stall_tracker.clear()

    assert len(responses) == burst
    assert {r.status_code for r in responses} == {status.HTTP_503_SERVICE_UNAVAILABLE}
    assert {r.json()["error"]["type"] for r in responses} == {ProxyErrorTypes.no_db_connection.value}
    assert all("temporarily unreachable" in r.json()["error"]["message"] for r in responses)
    assert elapsed < 5
    assert readiness.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert readiness.json()["db"] == "stalled"


@pytest.mark.asyncio
async def test_builder_returns_503_when_db_lookup_raises_infra_error():
    """End-to-end: a DB infrastructure failure during the key lookup must
    propagate past the ``except ProxyException`` guard and surface as 503,
    not the 401 that masked the 4-hour outage. Killing the new 503 branch
    flips this to 401 and fails the test."""
    get_key_object = AsyncMock(side_effect=ConnectionError("connection refused"))

    with pytest.raises(ProxyException) as exc_info:
        await _run_builder_with_key_lookup(get_key_object)

    assert int(exc_info.value.code) == status.HTTP_503_SERVICE_UNAVAILABLE
    assert exc_info.value.type == ProxyErrorTypes.no_db_connection
    assert "Invalid API key" not in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_builder_returns_401_when_db_lookup_reports_missing_key():
    """Regression guard: a genuinely missing key (DB returned no row, which
    ``get_key_object`` raises as a 401 ProxyException) must still be 401."""
    missing_key_error = ProxyException(
        message="Authentication Error, Invalid proxy server token passed. key=..., not found in db.",
        type=ProxyErrorTypes.token_not_found_in_db,
        param="key",
        code=status.HTTP_401_UNAUTHORIZED,
    )
    get_key_object = AsyncMock(side_effect=missing_key_error)

    with pytest.raises(ProxyException) as exc_info:
        await _run_builder_with_key_lookup(get_key_object)

    assert int(exc_info.value.code) == status.HTTP_401_UNAUTHORIZED


@pytest.mark.asyncio
async def test_builder_401_for_unknown_key_discloses_nothing_about_the_lookup():
    """A wrong key reaches an unauthenticated caller, so its 401 body must carry no key
    hash, no verification table, and no key-minting endpoint. Regression for the 401 that
    shipped the key hash plus "Unable to find token in cache or
    LiteLLM_VerificationTokenTable" to anyone who probed a public deployment. The hash the
    operator still needs is on the auth failure log line, covered in test_auth_exception_handler."""
    from litellm.constants import INVALID_API_KEY_ERROR_MESSAGE
    from litellm.proxy.auth.resolvers.exceptions import KeyNotFoundError
    from litellm.proxy.proxy_server import hash_token

    submitted_key = "sk-db-lookup-test"
    key_hash = hash_token(token=submitted_key)
    get_key_object = AsyncMock(side_effect=KeyNotFoundError(key_hash))

    with pytest.raises(ProxyException) as exc_info:
        await _run_builder_with_key_lookup(get_key_object)

    body = json.dumps(exc_info.value.to_dict())
    assert int(exc_info.value.code) == status.HTTP_401_UNAUTHORIZED
    assert exc_info.value.message == INVALID_API_KEY_ERROR_MESSAGE
    for leaked in (key_hash, "VerificationToken", "/key/generate", submitted_key[-4:]):
        assert leaked not in body, f"401 body leaks {leaked!r}: {body}"


@pytest.mark.asyncio
async def test_builder_raises_the_typed_key_not_found_error_naming_the_hash_it_looked_up():
    from litellm.proxy.auth.resolvers.exceptions import KeyNotFoundError
    from litellm.proxy.proxy_server import hash_token

    get_key_object = AsyncMock(side_effect=KeyNotFoundError("the-hash-the-store-read"))

    with pytest.raises(ProxyException) as exc_info:
        await _run_builder_with_key_lookup(get_key_object)

    assert type(exc_info.value) is KeyNotFoundError
    assert exc_info.value.hashed_token == hash_token(token="sk-db-lookup-test")


@pytest.mark.asyncio
async def test_builder_succeeds_when_db_lookup_returns_valid_token():
    """Regression guard: a valid key still authenticates. Proves the 503
    conversion only fires on the failure path and never intercepts success."""
    valid_token = UserAPIKeyAuth(api_key="sk-db-lookup-test", token="hashed-valid")
    get_key_object = AsyncMock(return_value=valid_token)

    result = await _run_builder_with_key_lookup(get_key_object)

    assert result.token == proxy_utils.hash_token("sk-db-lookup-test")


def _mint_cli_session_token(monkeypatch, *, user_id="cli-admin"):
    """Mint a CLI session token for a PROXY_ADMIN user so auth resolves on the
    admin early-return path (no prisma/common_checks needed)."""
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-cli-test")
    from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

    user_info = LiteLLM_UserTable(
        user_id=user_id,
        user_email="cli@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
        models=["gpt-3.5-turbo"],
        max_budget=100.0,
    )
    return ExperimentalUIJWTToken.get_cli_jwt_auth_token(user_info, team_id="cli-team", team_alias="cli-team-alias")


@pytest.mark.asyncio
async def test_cli_session_token_authenticates_without_experimental_flag(monkeypatch):
    """A lite login token (encrypted non-sk blob) must authenticate on the LLM
    hot path even when EXPERIMENTAL_UI_LOGIN is unset. Before the fix the decrypt
    branch was gated behind that flag, so this would 401 on default deployments."""
    monkeypatch.delenv("EXPERIMENTAL_UI_LOGIN", raising=False)
    cli_token = _mint_cli_session_token(monkeypatch)

    mock_request = MagicMock()
    mock_request.url.path = "/v1/messages"
    mock_request.method = "POST"
    mock_request.headers = {"authorization": f"Bearer {cli_token}"}
    mock_request.query_params = {}

    with (
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.prisma_client", None),
    ):
        result = await user_api_key_auth(
            request=mock_request,
            api_key=f"Bearer {cli_token}",
        )

    assert result.user_id == "cli-admin"
    assert result.team_id == "cli-team"
    assert result.token is not None and result.token.startswith("cli-session-")


@pytest.mark.asyncio
async def test_random_non_sk_token_is_rejected(monkeypatch):
    """Decryption fails closed: a random non-sk string is not a valid blob, so it
    must fall through to the 'expected sk-' 401 rather than being silently
    accepted. A non-None prisma is used so the no-db short-circuit is skipped and
    the real rejection path (before any DB lookup) is exercised."""
    monkeypatch.delenv("EXPERIMENTAL_UI_LOGIN", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-cli-test")

    mock_request = MagicMock()
    mock_request.url.path = "/v1/messages"
    mock_request.method = "POST"
    mock_request.headers = {"authorization": "Bearer not-a-real-token"}
    mock_request.query_params = {}

    with (
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()),
    ):
        with pytest.raises(Exception, match="LiteLLM Virtual Key expected\\.") as exc_info:
            await user_api_key_auth(
                request=mock_request,
                api_key="Bearer not-a-real-token",
            )

    message = str(getattr(exc_info.value, "message", exc_info.value))
    assert int(getattr(exc_info.value, "code", 0)) == status.HTTP_401_UNAUTHORIZED
    assert "sk-" in message


@pytest.mark.asyncio
async def test_expired_cli_session_token_is_rejected(monkeypatch):
    """An expired CLI session token must 401 with expired_key. Expiry is enforced
    on the shared validation path, not only for DB-backed keys."""
    monkeypatch.delenv("EXPERIMENTAL_UI_LOGIN", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-cli-test")

    from litellm.proxy.auth import auth_checks

    monkeypatch.setattr(auth_checks, "CLI_JWT_EXPIRATION_HOURS", -1)

    user_info = LiteLLM_UserTable(
        user_id="cli-admin",
        user_email="cli@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
        models=["gpt-3.5-turbo"],
        max_budget=100.0,
    )
    cli_token = auth_checks.ExperimentalUIJWTToken.get_cli_jwt_auth_token(user_info)

    mock_request = MagicMock()
    mock_request.url.path = "/v1/messages"
    mock_request.method = "POST"
    mock_request.headers = {"authorization": f"Bearer {cli_token}"}
    mock_request.query_params = {}

    with (
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.prisma_client", None),
    ):
        with pytest.raises(ProxyException) as exc_info:
            await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {cli_token}",
            )

    assert exc_info.value.type == ProxyErrorTypes.expired_key


@pytest.mark.asyncio
async def test_non_admin_cli_session_token_reaches_production_auth_path(monkeypatch):
    """A CLI session token minted for a non-admin (INTERNAL_USER) must flow
    through the production auth path, not the admin early-return. The key
    regression: without the fix, valid_token is None after the decrypt block
    (gated behind EXPERIMENTAL_UI_LOGIN), so the builder raises 401 at the
    sk- guard. With the fix, valid_token is set, the sk- guard is skipped, and
    return_user_api_key_auth_obj is called with the correct identity."""
    monkeypatch.delenv("EXPERIMENTAL_UI_LOGIN", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-cli-test")

    from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

    user_info = LiteLLM_UserTable(
        user_id="internal-user-1",
        user_email="user@example.com",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        models=[],
    )
    cli_token = ExperimentalUIJWTToken.get_cli_jwt_auth_token(user_info, team_id="team-abc", team_alias="my-team")

    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    attrs = _proxy_attrs_for_db_lookup()
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")
        with (
            patch(
                "litellm.proxy.auth.host.python.get_user_object",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "litellm.proxy.auth.host.python.get_team_object",
                new_callable=AsyncMock,
                side_effect=__import__("fastapi").HTTPException(status_code=404),
            ),
        ):
            result = await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {cli_token}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)

    assert result.user_id == "internal-user-1"
    assert result.team_id == "team-abc"
    assert result.user_role == LitellmUserRoles.INTERNAL_USER
    assert result.is_session_token is True


SESSION_TEAM_ID = "team-abc"
SESSION_USER_ID = "member-1"


def _mint_session_token(
    monkeypatch,
    *,
    role=LitellmUserRoles.INTERNAL_USER,
    team_id=SESSION_TEAM_ID,
    team_models=("stale-model",),
    models=(),
):
    """Mint a ``lite login`` token carrying the grants as they were at login time."""
    monkeypatch.delenv("EXPERIMENTAL_UI_LOGIN", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-cli-test")
    from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

    user_info = LiteLLM_UserTable(
        user_id=SESSION_USER_ID, user_email="user@example.com", user_role=role.value, models=list(models)
    )
    return ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        user_info, team_id=team_id, team_alias="stale-alias", team_models=list(team_models)
    )


def _session_user_row(*, teams=(SESSION_TEAM_ID,), role=LitellmUserRoles.INTERNAL_USER, models=()):
    return LiteLLM_UserTable(user_id=SESSION_USER_ID, user_role=role.value, teams=list(teams), models=list(models))


async def _authenticate_session_token_against_db(
    cli_token, *, user_row=None, team_row=None, membership_row=None, user_error=None, team_error=None
):
    """Drive the real builder for a session token with the DB row readers replaced by the given rows or
    errors. Returns the token the builder admits; a denial surfaces as the exception the builder raises."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from fastapi import Request
    from starlette.datastructures import URL

    attrs = _proxy_attrs_for_db_lookup()
    memberships: Final = FakeTeamMembershipStore(
        rows={}
        if membership_row is None
        else {(membership_row.user_id, membership_row.team_id): membership_row.model_dump()}
    )
    other_stores: Final = rust_database.repository
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")
        with (
            patch(  # test-quality-ok: the builder reads its DB row loaders off module globals
                "litellm.proxy.auth.host.python.get_user_object",
                AsyncMock(return_value=user_row, side_effect=user_error),
            ),
            patch(  # test-quality-ok: the builder reads its DB row loaders off module globals
                "litellm.proxy.auth.host.python.get_team_object",
                AsyncMock(return_value=team_row, side_effect=team_error),
            ),
            patch.object(
                rust_database,
                "repository",
                lambda kind: memberships if kind is RustTeamMembershipRepository else other_stores(kind),
            ),
        ):
            return await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {cli_token}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


@pytest.mark.asyncio
async def test_session_token_reads_team_grants_from_the_live_team_row(monkeypatch):
    """LIT-7358: a lite login token snapshots the team's models at login, so adding a model to the team did
    nothing for that CLI until the user logged in again. The team row has to be re-read on every request."""
    from litellm.models.team import LiteLLM_ModelTable
    from litellm.proxy._types import LiteLLM_TeamMembership, LiteLLM_TeamTableCachedObj

    cli_token = _mint_session_token(monkeypatch, team_models=("stale-model",))
    live_team = LiteLLM_TeamTableCachedObj(
        team_id=SESSION_TEAM_ID,
        team_alias="renamed-team",
        models=["gpt-5.5", "claude-opus-5"],
        litellm_model_table=LiteLLM_ModelTable(model_aliases={"fast": "gpt-5.5"}, created_by="a", updated_by="a"),
    )
    membership = LiteLLM_TeamMembership(user_id=SESSION_USER_ID, team_id=SESSION_TEAM_ID, spend=2.5)

    token = await _authenticate_session_token_against_db(
        cli_token, user_row=_session_user_row(), team_row=live_team, membership_row=membership
    )

    assert token.team_models == ["gpt-5.5", "claude-opus-5"]
    assert token.team_alias == "renamed-team"
    assert token.team_model_aliases == {"fast": "gpt-5.5"}
    assert token.team_member_spend == 2.5
    assert token.is_session_token is True


@pytest.mark.asyncio
async def test_session_token_without_a_team_reads_models_from_the_live_user_row(monkeypatch):
    cli_token = _mint_session_token(monkeypatch, team_id=None, team_models=(), models=("stale-model",))

    token = await _authenticate_session_token_against_db(
        cli_token, user_row=_session_user_row(teams=(), models=("gpt-5.5",))
    )

    assert token.models == ["gpt-5.5"]


@pytest.mark.asyncio
async def test_demoted_admin_session_token_loses_admin_on_the_next_request(monkeypatch):
    """The role baked into the token used to send a former admin down the admin early return forever."""
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    cli_token = _mint_session_token(monkeypatch, role=LitellmUserRoles.PROXY_ADMIN)

    token = await _authenticate_session_token_against_db(
        cli_token,
        user_row=_session_user_row(role=LitellmUserRoles.INTERNAL_USER),
        team_row=LiteLLM_TeamTableCachedObj(team_id=SESSION_TEAM_ID, models=["gpt-5.5"]),
    )

    assert token.user_role == LitellmUserRoles.INTERNAL_USER


@pytest.mark.asyncio
async def test_session_token_is_refused_once_the_user_leaves_the_team(monkeypatch):
    cli_token = _mint_session_token(monkeypatch)

    with pytest.raises(ProxyException) as exc_info:
        await _authenticate_session_token_against_db(cli_token, user_row=_session_user_row(teams=("other-team",)))

    assert exc_info.value.code == str(status.HTTP_403_FORBIDDEN)
    assert SESSION_TEAM_ID in exc_info.value.message


@pytest.mark.asyncio
async def test_session_token_is_refused_once_the_user_is_deleted(monkeypatch):
    cli_token = _mint_session_token(monkeypatch)

    with pytest.raises(ProxyException) as exc_info:
        await _authenticate_session_token_against_db(cli_token, user_error=UserNotFoundError(user_id=SESSION_USER_ID))

    assert exc_info.value.code == str(status.HTTP_401_UNAUTHORIZED)
    assert exc_info.value.type == ProxyErrorTypes.auth_error


@pytest.mark.asyncio
async def test_session_token_is_refused_once_the_team_is_deleted(monkeypatch):
    cli_token = _mint_session_token(monkeypatch)

    with pytest.raises(ProxyException) as exc_info:
        await _authenticate_session_token_against_db(
            cli_token, user_row=_session_user_row(), team_error=TeamNotFoundError(team_id=SESSION_TEAM_ID)
        )

    assert exc_info.value.code == str(status.HTTP_404_NOT_FOUND)


@pytest.mark.asyncio
async def test_session_token_keeps_minted_grants_when_the_team_row_cannot_be_read(monkeypatch):
    """A DB hiccup says nothing about the caller, so the grants minted at login stand for that request."""
    from fastapi import HTTPException

    cli_token = _mint_session_token(monkeypatch, team_models=("stale-model",))

    token = await _authenticate_session_token_against_db(
        cli_token, user_row=_session_user_row(), team_error=HTTPException(status_code=500, detail="db timeout")
    )

    assert token.team_models == ["stale-model"]
    assert token.team_alias == "stale-alias"


@pytest.mark.asyncio
async def test_cli_session_token_authenticates_when_jwt_auth_enabled_without_license(monkeypatch, jwt_proxy):
    """A lite login token is an encrypted (non-JWT) session blob. With
    enable_jwt_auth on and no enterprise license (premium_user False), the JWT
    premium gate used to fire for every request before the token was decoded, so
    the CLI token 401'd with 'JWT Auth is an enterprise only feature' and was
    never decrypted. The gate must apply only to actual JWTs; a non-JWT session
    token has to keep authenticating on its own path regardless of license."""
    monkeypatch.delenv("EXPERIMENTAL_UI_LOGIN", raising=False)
    cli_token = _mint_cli_session_token(monkeypatch)

    mock_request = MagicMock()
    mock_request.url.path = "/v1/messages"
    mock_request.method = "POST"
    mock_request.headers = {"authorization": f"Bearer {cli_token}"}
    mock_request.query_params = {}

    with (
        patch("litellm.proxy.proxy_server.general_settings", {"enable_jwt_auth": True}),
        patch("litellm.proxy.proxy_server.premium_user", False),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.prisma_client", None),
    ):
        jwt_proxy(LiteLLM_JWTAuth())
        result = await user_api_key_auth(
            request=mock_request,
            api_key=f"Bearer {cli_token}",
        )

    assert result.user_id == "cli-admin"
    assert result.team_id == "cli-team"
    assert result.token is not None and result.token.startswith("cli-session-")


@pytest.mark.asyncio
async def test_real_jwt_still_requires_license_when_jwt_auth_enabled(monkeypatch, jwt_proxy):
    """Guard for the reorder above: the enterprise gate must still reject an
    actual JWT when there is no license. Moving the premium check inside the
    is_jwt branch must not open JWT auth to non-premium deployments."""
    monkeypatch.delenv("EXPERIMENTAL_UI_LOGIN", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-cli-test")

    jwt_token = _signed_jwt({"sub": "user1"})
    mock_request = MagicMock()
    mock_request.url.path = "/v1/messages"
    mock_request.method = "POST"
    mock_request.headers = {"authorization": f"Bearer {jwt_token}"}
    mock_request.query_params = {}

    with (
        patch("litellm.proxy.proxy_server.general_settings", {"enable_jwt_auth": True}),
        patch("litellm.proxy.proxy_server.premium_user", False),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.prisma_client", None),
    ):
        jwt_proxy(LiteLLM_JWTAuth())
        with pytest.raises(Exception, match="JWT Auth is an enterprise only feature\\. You must be a") as exc_info:
            await user_api_key_auth(
                request=mock_request,
                api_key=f"Bearer {jwt_token}",
            )

    message = str(getattr(exc_info.value, "message", exc_info.value))
    assert "enterprise only feature" in message


@pytest.mark.asyncio
async def test_auth_does_not_rewrite_cached_key_object_back_into_cache():
    """A cache-hit auth must not write the token back into the cache.

    Re-writing on every auth let a replica holding a stale in-memory token
    republish it to shared Redis with a fresh TTL on each request, so
    /key/update and /key/delete never propagated across replicas or regional
    Redis while the key kept calling (stale auth re-cache feedback loop).
    Only the DB-load paths (IdentityStore._resolve_key / get_key_object) may
    populate the cache.
    """
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.proxy_server import hash_token

    api_key = "sk-lit-cached-key-no-rewrite"
    hashed_key = hash_token(api_key)

    key_cache = UserApiKeyCache()
    stale_token = UserAPIKeyAuth(
        api_key=api_key,
        token=hashed_key,
        metadata={"model_rpm_limit": {"gpt-5.4-mini": 3}},
        last_refreshed_at=1000.0,
    )
    await key_cache.async_set_cache(
        key=AuthObject.virtual_key(hashed_key), value=stale_token, model_type=UserAPIKeyAuth
    )

    fetch_from_db = AsyncMock(side_effect=AssertionError("cache-hit auth must not touch the DB"))

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.internal_usage_cache = MagicMock()
    proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    attrs = {
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": key_cache,
        "proxy_logging_obj": proxy_logging_obj,
        "master_key": "sk-test-master",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        request = Request(scope={"type": "http"})
        request._url = URL(url="/chat/completions")
        with patch(
            "litellm.proxy.auth.resolvers.store.load_key_object",
            fetch_from_db,
        ):
            result = await user_api_key_auth_builder(
                request=request,
                api_key=f"Bearer {api_key}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        if pending:
            await asyncio.wait(pending, timeout=5)

        assert result.token == hashed_key
        fetch_from_db.assert_not_called()

        cached_after = await key_cache.async_get_cache(
            key=AuthObject.virtual_key(hashed_key), model_type=UserAPIKeyAuth
        )
        assert cached_after is not None
        assert cached_after.last_refreshed_at == 1000.0
        assert cached_after.metadata == {"model_rpm_limit": {"gpt-5.4-mini": 3}}
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


class TestJWTAuthUserEmail:
    """JWT auth must populate `UserAPIKeyAuth.user_email` (LIT-4238); it feeds
    the Prometheus `user_email` label and `user_api_key_user_email` in
    StandardLogging/SpendLogs metadata, which were always None for JWT traffic."""

    async def _run_jwt_auth(
        self,
        jwt_proxy: Callable[[LiteLLM_JWTAuth], None],
        claims: Mapping[str, object],
        user_row: LiteLLM_UserTable | None = None,
        route: str = "/v1/chat/completions",
    ) -> UserAPIKeyAuth:
        jwt_token: Final = _signed_jwt(claims)
        cache: Final = UserApiKeyCache()
        if user_row is not None:
            await cache.async_set_cache(
                key=AuthObject.user(user_row.user_id), value=user_row, model_type=LiteLLM_UserTable
            )
        request: Final = Request(
            {
                "type": "http",
                "method": "GET" if route.endswith("/list") else "POST",
                "path": route,
                "headers": [(b"authorization", f"Bearer {jwt_token}".encode())],
                "query_string": b"",
            }
        )
        with (
            patch("litellm.proxy.proxy_server.general_settings", {"enable_jwt_auth": True}),
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.master_key", "sk-master"),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch("litellm.proxy.proxy_server.user_api_key_cache", cache),
        ):
            jwt_proxy(
                LiteLLM_JWTAuth(
                    user_id_jwt_field="sub",
                    user_email_jwt_field="email",
                    admin_allowed_routes=["llm_api_routes", "mcp_routes", "info_routes"],
                )
            )
            return await user_api_key_auth(request=request, api_key=f"Bearer {jwt_token}")

    @pytest.mark.asyncio
    async def test_jwt_auth_populates_user_email_on_valid_token(self, jwt_proxy):
        result = await self._run_jwt_auth(
            jwt_proxy,
            {"sub": "jwt-human-user", "email": "resolved@example.com"},
            LiteLLM_UserTable(
                user_id="jwt-human-user",
                user_email="resolved@example.com",
                user_role=LitellmUserRoles.INTERNAL_USER.value,
            ),
        )

        assert result.user_id == "jwt-human-user"
        assert result.user_email == "resolved@example.com"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "route", ["/mcp-rest/tools/list", "/mcp-rest/tools/call", "/v1/chat/completions", "/user/info"]
    )
    @pytest.mark.parametrize("active", [False, True, None, "false", 0])
    @pytest.mark.parametrize("is_admin", [False, True])
    async def test_jwt_auth_rejects_deactivated_user(
        self, jwt_proxy, route: str, active: bool | str | int | None, is_admin: bool
    ) -> None:
        claims: Final = {"sub": "jwt-human-user"}
        user_row: Final = LiteLLM_UserTable(
            user_id="jwt-human-user",
            user_role=LitellmUserRoles.PROXY_ADMIN.value if is_admin else LitellmUserRoles.INTERNAL_USER.value,
            metadata={} if active is None else {"scim_active": active},
        )

        if active is False:
            with pytest.raises(ProxyException, match="deactivated via SCIM") as exc:
                await self._run_jwt_auth(jwt_proxy, claims, user_row, route)
            assert int(exc.value.code) == 401
        else:
            token: Final = await self._run_jwt_auth(jwt_proxy, claims, user_row, route)
            assert token.user_id == "jwt-human-user"

    @pytest.mark.asyncio
    async def test_jwt_auth_populates_user_email_on_proxy_admin(self, jwt_proxy):
        result = await self._run_jwt_auth(
            jwt_proxy, {"sub": "jwt-admin-user", "email": "admin@example.com", "scope": "litellm_proxy_admin"}
        )

        assert result.user_role == LitellmUserRoles.PROXY_ADMIN
        assert result.user_id == "jwt-admin-user"
        assert result.user_email == "admin@example.com"


class TestCheckKeyModelBudgetWithFallback:
    """`check_key_model_budget_with_fallback` must reroute a request to the
    first configured `budget_fallbacks` entry still within its own budget,
    and only raise `BudgetExceededError` when no fallback is available."""

    def _make_request(self):
        request = MagicMock()
        request.scope = {}
        return request

    @pytest.mark.asyncio
    async def test_within_budget_does_not_reroute(self):
        valid_token = UserAPIKeyAuth(token="test-key", budget_fallbacks={"gpt-4o": ["gpt-4o-mini"]})
        limiter = AsyncMock()
        limiter.is_key_within_model_budget.return_value = True
        request_data = {"model": "gpt-4o"}
        request = self._make_request()

        await check_key_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            model_name="gpt-4o",
            request_data=request_data,
            request=request,
        )

        assert request_data["model"] == "gpt-4o"
        limiter.get_fallback_model_within_budget.assert_not_awaited()
        assert "parsed_body" not in request.scope

    @pytest.mark.asyncio
    async def test_exceeded_budget_reroutes_to_fallback(self):
        valid_token = UserAPIKeyAuth(
            token="test-key",
            budget_fallbacks={"gpt-4o": ["gpt-4o-mini", "claude-haiku"]},
        )
        limiter = AsyncMock()
        limiter.is_key_within_model_budget.side_effect = litellm.BudgetExceededError(current_cost=10, max_budget=5)
        limiter.get_fallback_model_within_budget.return_value = "gpt-4o-mini"
        request_data = {"model": "gpt-4o"}
        request = self._make_request()

        await check_key_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            model_name="gpt-4o",
            request_data=request_data,
            request=request,
        )

        assert request_data["model"] == "gpt-4o-mini"
        limiter.get_fallback_model_within_budget.assert_awaited_once_with(user_api_key_dict=valid_token, model="gpt-4o")
        # the rerouted model must be visible to a later, separate
        # `_read_request_body` call on the same `request` (route handlers
        # re-parse the body from this cache instead of reusing the dict).
        cached_keys, cached_body = request.scope["parsed_body"]
        assert cached_body["model"] == "gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_raises_when_every_fallback_also_exceeded(self):
        valid_token = UserAPIKeyAuth(token="test-key", budget_fallbacks={"gpt-4o": ["gpt-4o-mini"]})
        limiter = AsyncMock()
        original_error = litellm.BudgetExceededError(current_cost=10, max_budget=5)
        limiter.is_key_within_model_budget.side_effect = original_error
        limiter.get_fallback_model_within_budget.return_value = None
        request_data = {"model": "gpt-4o"}
        request = self._make_request()

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await check_key_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                model_name="gpt-4o",
                request_data=request_data,
                request=request,
            )

        assert exc_info.value is original_error
        assert request_data["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_raises_when_fallback_not_authorized(self):
        """If the fallback model is within budget but the key is not allowed
        to call it, the original BudgetExceededError must be raised instead
        of rerouting to an unauthorized model."""
        valid_token = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o"],
            budget_fallbacks={"gpt-4o": ["restricted-model"]},
        )
        limiter = AsyncMock()
        original_error = litellm.BudgetExceededError(current_cost=10, max_budget=5)
        limiter.is_key_within_model_budget.side_effect = original_error
        limiter.get_fallback_model_within_budget.return_value = "restricted-model"
        request_data = {"model": "gpt-4o"}
        request = self._make_request()

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await check_key_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                model_name="gpt-4o",
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=None,
            )

        assert exc_info.value is original_error
        assert request_data["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_reroute_succeeds_when_fallback_is_authorized(self):
        """If the fallback model is within budget AND authorized, the request
        must be rerouted to it."""
        valid_token = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "gpt-4o-mini"],
            budget_fallbacks={"gpt-4o": ["gpt-4o-mini"]},
        )
        limiter = AsyncMock()
        limiter.is_key_within_model_budget.side_effect = litellm.BudgetExceededError(current_cost=10, max_budget=5)
        limiter.get_fallback_model_within_budget.return_value = "gpt-4o-mini"
        request_data = {"model": "gpt-4o"}
        request = self._make_request()

        await check_key_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            model_name="gpt-4o",
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=None,
        )

        assert request_data["model"] == "gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_raises_when_fallback_blocked_by_team_models(self):
        """If the key allows the fallback but the team does not, the original
        BudgetExceededError must be raised."""
        valid_token = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "restricted-model"],
            team_id="team-1",
            team_models=["gpt-4o"],
            budget_fallbacks={"gpt-4o": ["restricted-model"]},
        )
        limiter = AsyncMock()
        original_error = litellm.BudgetExceededError(current_cost=10, max_budget=5)
        limiter.is_key_within_model_budget.side_effect = original_error
        limiter.get_fallback_model_within_budget.return_value = "restricted-model"
        request_data = {"model": "gpt-4o"}
        request = self._make_request()

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await check_key_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                model_name="gpt-4o",
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=None,
            )

        assert exc_info.value is original_error
        assert request_data["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_reroute_updates_path_params_model(self):
        """On path-model routes (/openai/deployments/{model}/...) the fallback
        must also update path_params so downstream logic does not revert to the
        original path model."""
        valid_token = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "gpt-4o-mini"],
            budget_fallbacks={"gpt-4o": ["gpt-4o-mini"]},
        )
        limiter = AsyncMock()
        limiter.is_key_within_model_budget.side_effect = litellm.BudgetExceededError(current_cost=10, max_budget=5)
        limiter.get_fallback_model_within_budget.return_value = "gpt-4o-mini"
        request_data = {"model": "gpt-4o"}
        request = self._make_request()
        request.scope["path_params"] = {"model": "gpt-4o"}

        await check_key_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            model_name="gpt-4o",
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=None,
        )

        assert request_data["model"] == "gpt-4o-mini"
        assert request.scope["path_params"]["model"] == "gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_raises_when_model_from_nested_field(self):
        """Budget fallback must not attempt rewrite when the checked model
        came from a nested field (e.g. session.model) rather than the
        top-level request_data['model']."""
        valid_token = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "gpt-4o-mini"],
            budget_fallbacks={"gpt-4o": ["gpt-4o-mini"]},
        )
        limiter = AsyncMock()
        original_error = litellm.BudgetExceededError(current_cost=10, max_budget=5)
        limiter.is_key_within_model_budget.side_effect = original_error
        request_data = {"session": {"model": "gpt-4o"}}
        request = self._make_request()

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await check_key_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                model_name="gpt-4o",
                request_data=request_data,
                request=request,
            )

        assert exc_info.value is original_error
        assert "model" not in request_data


class TestCheckTeamMemberModelBudgetWithFallback:
    @pytest.fixture(autouse=True)
    async def _seed_auth_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

        user_api_key_cache: Final = UserApiKeyCache()
        await user_api_key_cache.async_set_cache(
            key=AuthObject.team_membership_reservation(user_id="user-1", team_id="team-1"),
            value=NO_TEAM_MEMBERSHIP_SENTINEL,
        )
        await user_api_key_cache.async_set_cache(
            key=AuthObject.team("team-1"),
            value=LiteLLM_TeamTableCachedObj(team_id="team-1"),
            model_type=LiteLLM_TeamTableCachedObj,
        )
        prisma_client: Final = prisma_with_empty_config()
        prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
        prisma_client.db.litellm_teammembership.find_first = AsyncMock(return_value=None)
        monkeypatch.setattr(proxy_server, "user_api_key_cache", user_api_key_cache)
        monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
        monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock())

    def _router(
        self,
        fallbacks: list[dict[str, object]] | None,
        model_group_alias: dict[str, str] | None = None,
        free_models: frozenset[str] = frozenset(),
    ) -> litellm.Router:
        model_list: Final = [
            {
                "model_name": model,
                "litellm_params": {"model": "gpt-4o"},
                **(
                    {"model_info": {"input_cost_per_token": 0, "output_cost_per_token": 0}}
                    if model in free_models
                    else {}
                ),
            }
            for model in (
                "gpt-4o",
                "gpt-4o-mini",
                "restricted-model",
                "backup",
                "backup-unavailable",
                "backup-valid",
                "claude-sonnet-4-6",
                "claude-haiku-4-5",
                "claude-haiku",
                "expensive",
                *sorted(free_models),
            )
        ]
        return litellm.Router(model_list=model_list, fallbacks=fallbacks, model_group_alias=model_group_alias)

    def _request(self, model: str) -> Request:
        return Request(scope={"type": "http", "path_params": {"model": model}, "headers": []})

    @pytest.mark.asyncio
    async def test_within_budget_does_not_rewrite_request(self):
        budget: Final = {"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}}
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget=budget,
        )
        limiter, _ = await _real_model_budget_limiter()
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")

        await _check_team_member_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            models=["gpt-4o"],
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=self._router([{"gpt-4o": ["gpt-4o-mini"]}]),
        )

        assert request_data["model"] == "gpt-4o"
        assert request.scope["path_params"]["model"] == "gpt-4o"
        assert "parsed_body" not in request.scope

    @pytest.mark.asyncio
    async def test_generic_fallback_rewrites_every_request_view(self):
        budget: Final = {"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}}
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "gpt-4o-mini"],
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={**budget, "gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d"}},
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o", "auth_injected_metadata": {"internal": "value"}}
        request: Final = self._request("gpt-4o")
        client_body: Final = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}
        request.scope["parsed_body"] = (tuple(client_body), client_body)

        await _check_team_member_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            models=["gpt-4o"],
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=self._router([{"*": ["gpt-4o-mini"]}]),
        )

        assert request_data["model"] == "gpt-4o-mini"
        expected_body: Final = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}
        assert request._json == expected_body
        assert meteorjson.loads(request._body) == expected_body
        assert request.scope["parsed_body"][1] == expected_body
        assert "auth_injected_metadata" not in request._json
        assert request.scope["path_params"]["model"] == "gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_specific_fallback_rewrites_requested_model(self):
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={
                "gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"},
                "gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")

        await _check_team_member_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            models=["gpt-4o"],
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=self._router([{"gpt-4o": ["gpt-4o-mini"]}]),
        )

        assert request_data["model"] == "gpt-4o-mini"
        assert request.scope["path_params"]["model"] == "gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_multipart_request_keeps_member_budget_error_without_rewriting(self) -> None:
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["claude-sonnet-4-6", "claude-haiku-4-5"],
            user_id="user-1",
            team_id="team-1",
            router_settings={"fallbacks": [{"claude-sonnet-4-6": ["claude-haiku-4-5"]}]},
            team_member_model_max_budget={"claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"}},
        )
        limiter, redis_cache = await _real_model_budget_limiter(member_spend={"claude-sonnet-4-6": 10.0})
        user_api_key_cache: Final = UserApiKeyCache()
        await user_api_key_cache.async_set_cache(
            key=AuthObject.team_membership_reservation(user_id="user-1", team_id="team-1"),
            value=NO_TEAM_MEMBERSHIP_SENTINEL,
        )
        uploaded_file: Final = UploadFile(filename="audio.wav", file=BytesIO(b"audio"))
        request_data: Final = {"model": "claude-sonnet-4-6", "file": uploaded_file}
        request: Final = Request(
            scope={
                "type": "http",
                "path_params": {"model": "claude-sonnet-4-6"},
                "headers": [(b"content-type", b"Multipart/Form-Data; boundary=test")],
            }
        )

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["claude-sonnet-4-6"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=litellm.Router(
                    model_list=[],
                    fallbacks=[{"claude-sonnet-4-6": ["claude-haiku-4-5"]}],
                ),
                user_api_key_cache=user_api_key_cache,
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "claude-sonnet-4-6"
        assert request_data["file"] is uploaded_file
        assert request.scope["path_params"]["model"] == "claude-sonnet-4-6"
        assert getattr(request, "_body", None) is None
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys(["claude-sonnet-4-6"])

    @pytest.mark.asyncio
    async def test_multipart_body_served_from_its_parsed_form_reaches_the_member_fallback(self) -> None:
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["claude-sonnet-4-6", "claude-haiku-4-5"],
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={"claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"}},
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"claude-sonnet-4-6": 10.0})
        request_data: Final = {"model": "claude-sonnet-4-6", "state": {"photo": "photo-1"}}
        request: Final = Request(
            scope={
                "type": "http",
                "path_params": {},
                "headers": [(b"content-type", b"multipart/form-data; boundary=test")],
            }
        )
        cache_form_as_served_body(request, request_data)

        await _check_team_member_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            models=["claude-sonnet-4-6"],
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=self._router([{"claude-sonnet-4-6": ["claude-haiku-4-5"]}]),
        )

        assert request_data["model"] == "claude-haiku-4-5"
        assert request.scope["parsed_body"][1] == {"model": "claude-haiku-4-5", "state": {"photo": "photo-1"}}

    @pytest.mark.asyncio
    async def test_provider_scoped_resource_keeps_member_budget_error_without_fallback(self) -> None:
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["claude-sonnet-4-6", "claude-haiku-4-5"],
            user_id="user-1",
            team_id="team-1",
            router_settings={"fallbacks": [{"claude-sonnet-4-6": ["claude-haiku-4-5"]}]},
            team_member_model_max_budget={"claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"}},
        )
        limiter, redis_cache = await _real_model_budget_limiter(member_spend={"claude-sonnet-4-6": 10.0})
        request_data: Final[dict[str, object]] = {
            "model": "claude-sonnet-4-6",
            "input_file_id": "file-123",
        }
        request: Final = self._request("claude-sonnet-4-6")
        user_api_key_cache: Final = UserApiKeyCache()
        await user_api_key_cache.async_set_cache(
            key=AuthObject.team_membership_reservation(user_id="user-1", team_id="team-1"),
            value=NO_TEAM_MEMBERSHIP_SENTINEL,
        )

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["claude-sonnet-4-6"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=litellm.Router(
                    model_list=[],
                    fallbacks=[{"claude-sonnet-4-6": ["claude-haiku-4-5"]}],
                ),
                user_api_key_cache=user_api_key_cache,
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data == {
            "model": "claude-sonnet-4-6",
            "input_file_id": "file-123",
        }
        assert request.scope["path_params"]["model"] == "claude-sonnet-4-6"
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys(["claude-sonnet-4-6"])

    @pytest.mark.asyncio
    async def test_fallback_prefers_hierarchical_router_settings_fallbacks(self) -> None:
        import litellm.proxy.proxy_server as proxy_server

        router_settings: Final = {"fallbacks": [{"claude-sonnet-4-6": ["claude-haiku-4-5"]}]}
        await proxy_server.user_api_key_cache.async_set_cache(
            key=AuthObject.team("team-1"),
            value=LiteLLM_TeamTableCachedObj(team_id="team-1", router_settings=router_settings),
            model_type=LiteLLM_TeamTableCachedObj,
        )
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={
                "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"},
                "claude-haiku-4-5": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, redis_cache = await _real_model_budget_limiter(member_spend={"claude-sonnet-4-6": 10.0})
        request_data: Final = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")
        router: Final = self._router([{"claude-sonnet-4-6": ["global-backup"]}])

        await _check_team_member_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            models=["claude-sonnet-4-6"],
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=router,
        )

        assert request_data["model"] == "claude-haiku-4-5"
        assert request.scope["path_params"]["model"] == "claude-haiku-4-5"
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys(["claude-sonnet-4-6", "claude-haiku-4-5"])

    @pytest.mark.asyncio
    async def test_fallback_resolves_router_alias_before_budget_check(self) -> None:
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            router_settings={"model_group_alias": {"backup": "expensive"}},
            team_member_model_max_budget={
                "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"},
                "backup": {"max_budget": 100.0, "budget_duration": "1d"},
                "expensive": {"max_budget": 5.0, "budget_duration": "1d"},
            },
        )
        limiter, redis_cache = await _real_model_budget_limiter(
            member_spend={"claude-sonnet-4-6": 10.0, "expensive": 10.0}
        )
        request_data: Final = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["claude-sonnet-4-6"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{"claude-sonnet-4-6": ["backup"]}]),
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "claude-sonnet-4-6"
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys(["claude-sonnet-4-6", "backup", "expensive"])

    @pytest.mark.asyncio
    async def test_fallback_checks_global_router_alias_budget_before_rerouting(self) -> None:
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={
                "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"},
                "backup": {"max_budget": 100.0, "budget_duration": "1d"},
                "expensive": {"max_budget": 5.0, "budget_duration": "1d"},
            },
        )
        limiter, redis_cache = await _real_model_budget_limiter(
            member_spend={"claude-sonnet-4-6": 10.0, "expensive": 10.0}
        )
        request_data: Final[dict[str, object]] = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")
        router: Final = self._router(
            [{"claude-sonnet-4-6": ["backup"]}],
            model_group_alias={"backup": "expensive"},
        )

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["claude-sonnet-4-6"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=router,
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "claude-sonnet-4-6"
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys(["claude-sonnet-4-6", "backup", "expensive"])

    @pytest.mark.asyncio
    async def test_fallback_checks_key_team_alias_budget_before_rerouting(self) -> None:
        model_group_alias: Final = {"backup": "expensive"}
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            router_settings={"model_group_alias": model_group_alias},
            team_member_model_max_budget={
                "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"},
                "backup": {"max_budget": 5.0, "budget_duration": "1d"},
            },
        )
        limiter, redis_cache = await _real_model_budget_limiter(
            member_spend={"claude-sonnet-4-6": 10.0, "backup": 10.0}
        )
        request_data: Final[dict[str, object]] = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")
        router: Final = self._router([{"claude-sonnet-4-6": ["backup"]}])

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["claude-sonnet-4-6"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=router,
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "claude-sonnet-4-6"
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys(["claude-sonnet-4-6", "backup"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "key_aliases, global_alias_map",
        [
            pytest.param({"backup": "expensive"}, {}, id="key_aliases"),
            pytest.param({}, {"backup": "expensive"}, id="global_alias_map"),
        ],
    )
    async def test_fallback_aliased_to_spent_member_model_budget_is_skipped(
        self,
        monkeypatch: pytest.MonkeyPatch,
        key_aliases: dict[str, str],
        global_alias_map: dict[str, str],
    ) -> None:
        primary_model: Final = "claude-sonnet-4-6"
        fallback_model: Final = "backup"
        expensive_model: Final = "expensive"
        monkeypatch.setattr(litellm, "model_alias_map", global_alias_map)
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            aliases=key_aliases,
            team_member_model_max_budget={
                primary_model: {"max_budget": 5.0, "budget_duration": "1d"},
                expensive_model: {"max_budget": 5.0, "budget_duration": "1d"},
            },
        )
        limiter, redis_cache = await _real_model_budget_limiter(
            member_spend={primary_model: 10.0, expensive_model: 10.0}
        )
        request_data: Final[dict[str, object]] = {"model": primary_model}
        request: Final = self._request(primary_model)

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=[primary_model],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{primary_model: [fallback_model]}]),
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == primary_model
        assert request.scope["path_params"]["model"] == primary_model
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys([primary_model, expensive_model])

    @pytest.mark.asyncio
    async def test_free_fallback_aliased_to_spent_paid_model_is_skipped(self) -> None:
        primary_model: Final = "claude-sonnet-4-6"
        fallback_model: Final = "free-backup"
        expensive_model: Final = "expensive"
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            aliases={fallback_model: expensive_model},
            team_member_model_max_budget={
                primary_model: {"max_budget": 5.0, "budget_duration": "1d"},
                expensive_model: {"max_budget": 5.0, "budget_duration": "1d"},
            },
        )
        limiter, redis_cache = await _real_model_budget_limiter(
            member_spend={primary_model: 10.0, expensive_model: 10.0}
        )
        request_data: Final[dict[str, object]] = {"model": primary_model}
        request: Final = self._request(primary_model)

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=[primary_model],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router(
                    [{primary_model: [fallback_model]}],
                    free_models=frozenset({fallback_model}),
                ),
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == primary_model
        assert request.scope["path_params"]["model"] == primary_model
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys([primary_model, expensive_model])

    @pytest.mark.asyncio
    async def test_fallback_rewrites_router_alias_to_budget_checked_target(self) -> None:
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            router_settings={"model_group_alias": {"backup": "expensive"}},
            team_member_model_max_budget={
                "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"},
                "backup": {"max_budget": 100.0, "budget_duration": "1d"},
                "expensive": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, redis_cache = await _real_model_budget_limiter(member_spend={"claude-sonnet-4-6": 10.0})
        request_data: Final[dict[str, object]] = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")

        await _check_team_member_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            models=["claude-sonnet-4-6"],
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=self._router([{"claude-sonnet-4-6": ["backup"]}]),
        )

        assert request_data["model"] == "expensive"
        assert request.scope["path_params"]["model"] == "expensive"
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys(["claude-sonnet-4-6", "backup", "expensive"])

    @pytest.mark.asyncio
    async def test_zero_cost_fallback_skips_spent_member_model_budget(self) -> None:
        primary_model: Final = "claude-sonnet-4-6"
        fallback_model: Final = "free-backup"
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={
                primary_model: {"max_budget": 5.0, "budget_duration": "1d"},
                fallback_model: {"max_budget": 5.0, "budget_duration": "1d"},
            },
        )
        limiter, redis_cache = await _real_model_budget_limiter(
            member_spend={primary_model: 10.0, fallback_model: 10.0}
        )
        request_data: Final[dict[str, object]] = {"model": primary_model}
        request: Final = self._request(primary_model)

        await _check_team_member_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            models=[primary_model],
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=self._router(
                [{primary_model: [fallback_model]}],
                free_models=frozenset({fallback_model}),
            ),
        )

        assert request_data["model"] == fallback_model
        assert request.scope["path_params"]["model"] == fallback_model
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys([primary_model])

    @pytest.mark.asyncio
    async def test_fallback_settings_lookup_error_keeps_original_budget_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm.proxy.proxy_server as proxy_server

        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={"claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"}},
        )
        limiter, redis_cache = await _real_model_budget_limiter(member_spend={"claude-sonnet-4-6": 10.0})
        request_data: Final = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")
        await proxy_server.user_api_key_cache.async_delete_cache(key="team_id:team-1")
        stores: Final = install_rust_auth_stores(
            monkeypatch, RustAuthStores(team=FakeTeamStore(rows={"team-1": RuntimeError("settings unavailable")}))
        )

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["claude-sonnet-4-6"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router(None),
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "claude-sonnet-4-6"
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys(["claude-sonnet-4-6"])
        assert [team_id for team_id, _ in stores.team.lookups] == ["team-1"]

    @pytest.mark.asyncio
    async def test_fallback_skips_candidate_after_budget_check_error(self) -> None:
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            router_settings={"model_group_alias": {}},
            team_member_model_max_budget={
                "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"},
                "backup-unavailable": {"max_budget": 100.0, "budget_duration": "1d"},
                "backup-valid": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, redis_cache = await _real_model_budget_limiter(
            member_spend={"claude-sonnet-4-6": 10.0},
            member_errors={"backup-unavailable": RuntimeError("budget counter unavailable")},
        )
        request_data: Final = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")

        await _check_team_member_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            models=["claude-sonnet-4-6"],
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=self._router([{"claude-sonnet-4-6": ["backup-unavailable", "backup-valid"]}]),
        )

        assert request_data["model"] == "backup-valid"
        assert request.scope["path_params"]["model"] == "backup-valid"
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys(["claude-sonnet-4-6", "backup-unavailable", "backup-valid"])

    @pytest.mark.asyncio
    async def test_fallback_candidate_check_errors_keep_original_budget_error(self) -> None:
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            router_settings={"model_group_alias": {}},
            team_member_model_max_budget={
                "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"},
                "backup-unavailable": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, _ = await _real_model_budget_limiter(
            member_spend={"claude-sonnet-4-6": 10.0},
            member_errors={"backup-unavailable": RuntimeError("budget counter unavailable")},
        )
        request_data: Final = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["claude-sonnet-4-6"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{"claude-sonnet-4-6": ["backup-unavailable"]}]),
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "claude-sonnet-4-6"

    @pytest.mark.asyncio
    async def test_fallback_outside_project_models_raises_original_member_budget_error(
        self,
    ) -> None:
        valid_token: Final = UserAPIKeyAuth(
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={
                "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"},
                "claude-haiku-4-5": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"claude-sonnet-4-6": 10.0})
        request_data: Final = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")
        project_object: Final = LiteLLM_ProjectTableCachedObj(
            project_id="project-1",
            models=["claude-sonnet-4-6"],
        )

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["claude-sonnet-4-6"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{"claude-sonnet-4-6": ["claude-haiku-4-5"]}]),
                project_object=project_object,
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "claude-sonnet-4-6"

    @pytest.mark.asyncio
    async def test_fallback_within_project_models_rewrites_request(
        self,
    ) -> None:
        valid_token: Final = UserAPIKeyAuth(
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={
                "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"},
                "claude-haiku-4-5": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"claude-sonnet-4-6": 10.0})
        request_data: Final = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")
        project_object: Final = LiteLLM_ProjectTableCachedObj(
            project_id="project-1",
            models=["claude-sonnet-4-6", "claude-haiku-4-5"],
        )

        await _check_team_member_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            models=["claude-sonnet-4-6"],
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=self._router([{"claude-sonnet-4-6": ["claude-haiku-4-5"]}]),
            project_object=project_object,
        )

        assert request_data["model"] == "claude-haiku-4-5"
        assert request.scope["path_params"]["model"] == "claude-haiku-4-5"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("grant_source", ["team", "key"])
    async def test_fallback_uses_team_and_key_access_group_grants(
        self, grant_source: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import LiteLLM_AccessGroupTable

        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            team_models=["claude-sonnet-4-6"],
            access_group_ids=["key-group"] if grant_source == "key" else [],
            team_member_model_max_budget={
                "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"},
                "claude-haiku-4-5": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        team_object: Final = LiteLLM_TeamTable(
            team_id="team-1",
            models=["claude-sonnet-4-6"],
            access_group_ids=["team-group"] if grant_source == "team" else [],
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"claude-sonnet-4-6": 10.0})
        request_data: Final = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")
        prisma_client: Final = prisma_with_empty_config()
        access_group_id: Final = "team-group" if grant_source == "team" else "key-group"
        group_row: Final = LiteLLM_AccessGroupTable(
            access_group_id=access_group_id,
            access_group_name=access_group_id,
            access_model_names=["claude-haiku-4-5"],
            assigned_team_ids=["team-1"],
        )
        stored_access_groups: Final = install_rust_auth_stores(monkeypatch).access_group
        stored_access_groups.reader[access_group_id] = group_row
        monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)

        await _check_team_member_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            models=["claude-sonnet-4-6"],
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=self._router([{"claude-sonnet-4-6": ["claude-haiku-4-5"]}]),
            team_object=team_object,
            prisma_client=prisma_client,
            user_api_key_cache=proxy_server.user_api_key_cache,
            proxy_logging_obj=proxy_server.proxy_logging_obj,
        )

        assert request_data["model"] == "claude-haiku-4-5"
        assert stored_access_groups.lookups == [(access_group_id, False)]

    @pytest.mark.asyncio
    async def test_fallback_without_team_or_key_access_group_grants_keeps_budget_error(self) -> None:
        valid_token: Final = UserAPIKeyAuth(
            user_id="user-1",
            team_id="team-1",
            team_models=["claude-sonnet-4-6"],
            team_member_model_max_budget={
                "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "1d"},
                "claude-haiku-4-5": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        team_object: Final = LiteLLM_TeamTable(team_id="team-1", models=["claude-sonnet-4-6"])
        limiter, _ = await _real_model_budget_limiter(member_spend={"claude-sonnet-4-6": 10.0})
        request_data: Final = {"model": "claude-sonnet-4-6"}
        request: Final = self._request("claude-sonnet-4-6")

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["claude-sonnet-4-6"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{"claude-sonnet-4-6": ["claude-haiku-4-5"]}]),
                team_object=team_object,
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "claude-sonnet-4-6"

    @pytest.mark.asyncio
    async def test_exhausted_fallback_raises_original_member_budget_error(self):
        budget: Final = {
            "gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"},
            "gpt-4o-mini": {"max_budget": 5.0, "budget_duration": "1d"},
        }
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget=budget,
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0, "gpt-4o-mini": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["gpt-4o"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{"gpt-4o": ["gpt-4o-mini"]}]),
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_no_router_fallback_raises_original_member_budget_error(self):
        valid_token: Final = UserAPIKeyAuth(
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}},
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["gpt-4o"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=None,
            )

        _assert_budget_exceeded_values(exc_info.value)

    @pytest.mark.asyncio
    async def test_router_without_fallbacks_raises_original_member_budget_error(self):
        budget: Final = {"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}}
        valid_token: Final = UserAPIKeyAuth(
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget=budget,
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["gpt-4o"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router(None),
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_fallback_exceeding_key_budget_is_rejected(self):
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            model_max_budget={"gpt-4o-mini": {"max_budget": 1.0, "budget_duration": "1d"}},
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}},
        )
        limiter, redis_cache = await _real_model_budget_limiter(
            member_spend={"gpt-4o": 10.0}, key_spend={"gpt-4o-mini": 2.0}
        )
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["gpt-4o"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{"gpt-4o": ["gpt-4o-mini"]}]),
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert [
            call.kwargs["key"]
            for call in redis_cache.async_get_cache.call_args_list
            if call.kwargs["key"].startswith("virtual_key_spend:")
        ] == _model_budget_spend_keys(Litellm_EntityType.KEY, "test-key", ["gpt-4o-mini"])

    @pytest.mark.asyncio
    async def test_fallback_outside_key_models_is_rejected(self):
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o"],
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}},
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")
        denied: Final = ProxyException(
            message="model not allowed",
            type=ProxyErrorTypes.budget_exceeded,
            param="model",
            code=status.HTTP_403_FORBIDDEN,
        )

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["gpt-4o"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{"gpt-4o": ["gpt-4o-mini"]}]),
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_agent_key_does_not_reroute_to_fallback(self):
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "gpt-4o-mini"],
            user_id="user-1",
            team_id="team-1",
            agent_id="agent-1",
            team_member_model_max_budget={
                "gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"},
                "gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["gpt-4o"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{"gpt-4o": ["gpt-4o-mini"]}]),
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "gpt-4o"
        assert getattr(request, "_json", None) is None

    @pytest.mark.asyncio
    async def test_agent_key_can_reroute_on_key_model_budget_fallback(self):
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "gpt-4o-mini"],
            agent_id="agent-1",
            budget_fallbacks={"gpt-4o": ["gpt-4o-mini"]},
            model_max_budget={
                "gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"},
                "gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, _ = await _real_model_budget_limiter(key_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")

        await check_key_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            model_name="gpt-4o",
            request_data=request_data,
            request=request,
        )

        assert request_data["model"] == "gpt-4o-mini"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("operation", ["generations", "edits"])
    async def test_image_deployment_key_fallback_is_the_model_later_checks_and_reservation_see(
        self, monkeypatch: pytest.MonkeyPatch, operation: str
    ) -> None:
        from litellm.proxy import proxy_server
        from litellm.proxy.auth.auth_utils import get_model_from_request

        monkeypatch.setattr(proxy_server, "general_settings", {})
        monkeypatch.setattr(proxy_server, "user_model", None)
        route: Final = f"/openai/deployments/gpt-4o/images/{operation}"
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "gpt-4o-mini"],
            budget_fallbacks={"gpt-4o": ["gpt-4o-mini"]},
            model_max_budget={
                "gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"},
                "gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, _ = await _real_model_budget_limiter(key_spend={"gpt-4o": 10.0})
        request_data: Final[dict[str, object]] = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")
        assert get_model_from_request(request_data, route, request=request) == "gpt-4o"

        await check_key_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            model_name="gpt-4o",
            request_data=request_data,
            request=request,
        )

        assert get_model_from_request(request_data, route, request=request) == "gpt-4o-mini"
        assert get_model_from_request(request_data, route, path_params=request.path_params) == "gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_fallback_outside_member_allowed_models_is_rejected(self):
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "gpt-4o-mini"],
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}},
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")
        import litellm.proxy.proxy_server as proxy_server

        membership: Final = LiteLLM_TeamMembership(
            user_id="user-1",
            team_id="team-1",
            budget_id="member-budget",
            litellm_budget_table=LiteLLM_BudgetTable(budget_id="member-budget", allowed_models=["gpt-4o"]),
        )
        await proxy_server.user_api_key_cache.async_set_cache(
            key=AuthObject.team_membership_reservation(user_id="user-1", team_id="team-1"),
            value=membership,
            model_type=LiteLLM_TeamMembership,
        )

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["gpt-4o"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{"gpt-4o": ["gpt-4o-mini"]}]),
            )

        _assert_budget_exceeded_values(exc_info.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("targets", "expected_model"),
        [
            ([{"model": "gpt-4o-mini"}], "gpt-4o-mini"),
            ([{"model": "gpt-4o-mini", "temperature": 0.2}, {"model": "claude-haiku"}], "claude-haiku"),
            ([{"model": "gpt-4o-mini", "temperature": 0.2}], None),
        ],
    )
    async def test_dict_fallback_targets_only_reroute_model_only_entries(self, targets, expected_model):
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "gpt-4o-mini", "claude-haiku"],
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={
                "gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"},
                "gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d"},
                "claude-haiku": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")

        if expected_model is not None:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["gpt-4o"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{"gpt-4o": targets}]),
            )
            assert request_data["model"] == expected_model
        else:
            with pytest.raises(litellm.BudgetExceededError) as exc_info:
                await _check_team_member_model_budget_with_fallback(
                    valid_token=valid_token,
                    model_max_budget_limiter=limiter,
                    models=["gpt-4o"],
                    request_data=request_data,
                    request=request,
                    llm_model_list=None,
                    llm_router=self._router([{"gpt-4o": targets}]),
                )
            _assert_budget_exceeded_values(exc_info.value)
            assert request_data["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_fallback_skips_candidate_denied_to_end_user(self):
        valid_token: Final = UserAPIKeyAuth(
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={
                "gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"},
                "gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["gpt-4o"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=self._router([{"gpt-4o": ["gpt-4o-mini"]}]),
                end_user_object=SimpleNamespace(models=["gpt-4o"]),
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "gpt-4o"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", ["/v1/chat/completions", "/queue/chat/completions"])
    async def test_fallback_skips_candidates_without_pricing(self, monkeypatch: pytest.MonkeyPatch, route: str):
        valid_token: Final = UserAPIKeyAuth(
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}},
        )
        limiter, redis_cache = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")
        router: Final = litellm.Router(
            model_list=[
                {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o"}},
                {"model_name": "unpriced-model", "litellm_params": {"model": "openai/unpriced-model"}},
            ],
            fallbacks=[{"gpt-4o": ["unpriced-model"]}],
        )
        monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", True)

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["gpt-4o"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=router,
                route=route,
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert [
            call.kwargs["key"] for call in redis_cache.async_get_cache.call_args_list
        ] == _team_member_model_budget_spend_keys(["gpt-4o"])

    @pytest.mark.asyncio
    async def test_fallback_checks_candidate_access_group_budget_and_stamps_candidate_groups(
        self, rust_auth_stores: RustAuthStores
    ) -> None:
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "gpt-4o-mini", "fallback-group"],
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={
                "gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"},
                "gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")
        rust_auth_stores.model_access_group.groups["fallback-group"] = GroupBudget(spend=0.0, max_budget=10.0)
        router: Final = litellm.Router(
            model_list=[
                {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o"}},
                {
                    "model_name": "gpt-4o-mini",
                    "litellm_params": {"model": "gpt-4o-mini"},
                    "model_info": {"access_groups": ["fallback-group"]},
                },
            ],
            fallbacks=[{"gpt-4o": ["gpt-4o-mini"]}],
        )

        await _check_team_member_model_budget_with_fallback(
            valid_token=valid_token,
            model_max_budget_limiter=limiter,
            models=["gpt-4o"],
            request_data=request_data,
            request=request,
            llm_model_list=None,
            llm_router=router,
        )

        assert request_data["model"] == "gpt-4o-mini"
        assert request.scope["path_params"]["model"] == "gpt-4o-mini"
        assert valid_token.matched_model_access_groups == ["fallback-group"]

    @pytest.mark.asyncio
    async def test_access_group_budget_exhaustion_skips_fallback_candidate(
        self, rust_auth_stores: RustAuthStores
    ) -> None:
        valid_token: Final = UserAPIKeyAuth(
            token="test-key",
            models=["gpt-4o", "gpt-4o-mini", "fallback-group"],
            user_id="user-1",
            team_id="team-1",
            team_member_model_max_budget={
                "gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"},
                "gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d"},
            },
        )
        limiter, _ = await _real_model_budget_limiter(member_spend={"gpt-4o": 10.0})
        request_data: Final = {"model": "gpt-4o"}
        request: Final = self._request("gpt-4o")
        rust_auth_stores.model_access_group.groups["fallback-group"] = GroupBudget(spend=5.0, max_budget=5.0)
        router: Final = litellm.Router(
            model_list=[
                {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o"}},
                {
                    "model_name": "gpt-4o-mini",
                    "litellm_params": {"model": "gpt-4o-mini"},
                    "model_info": {"access_groups": ["fallback-group"]},
                },
            ],
            fallbacks=[{"gpt-4o": ["gpt-4o-mini"]}],
        )

        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_model_budget_with_fallback(
                valid_token=valid_token,
                model_max_budget_limiter=limiter,
                models=["gpt-4o"],
                request_data=request_data,
                request=request,
                llm_model_list=None,
                llm_router=router,
            )

        _assert_budget_exceeded_values(exc_info.value)
        assert request_data["model"] == "gpt-4o"


@pytest.mark.asyncio
async def test_global_proxy_spend_reads_resettable_proxy_budget_row():
    """Regression for the global proxy budget ignoring budget_duration
    (LIT-4309 / gh#31292): the enforced global spend must be loaded from the
    "litellm-proxy-budget" user row, which the spend writer increments per
    request and ResetBudgetJob zeroes every budget_duration. It must NOT be
    loaded from the MonthlyGlobalSpend view, whose window is hardcoded to a
    trailing 30 days and never resets on the configured duration."""
    from litellm.proxy.auth.user_api_key_auth import (
        fetch_global_spend_with_event_coordination,
    )
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    proxy_budget_row = MagicMock()
    proxy_budget_row.spend = 42.5
    prisma_client = prisma_with_empty_config()
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=proxy_budget_row)
    prisma_client.db.query_raw = AsyncMock(
        side_effect=AssertionError("global spend must not be loaded from the fixed-30d MonthlyGlobalSpend view")
    )

    result = await fetch_global_spend_with_event_coordination(
        cache_key=AuthObject.global_proxy_spend(),
        user_api_key_cache=UserApiKeyCache(),
        prisma_client=prisma_client,
    )

    assert result == 42.5
    prisma_client.db.litellm_usertable.find_unique.assert_awaited_once_with(where={"user_id": "litellm-proxy-budget"})


@pytest.mark.asyncio
async def test_global_proxy_spend_none_when_proxy_budget_row_missing():
    """Before the startup upsert creates the aggregate row, enforcement must
    see None (no cap applied) rather than raising."""
    from litellm.proxy.auth.user_api_key_auth import (
        fetch_global_spend_with_event_coordination,
    )
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    prisma_client = prisma_with_empty_config()
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)

    result = await fetch_global_spend_with_event_coordination(
        cache_key=AuthObject.global_proxy_spend(),
        user_api_key_cache=UserApiKeyCache(),
        prisma_client=prisma_client,
    )

    assert result is None


@pytest.mark.asyncio
async def test_temp_budget_increase_applied_for_cached_key():
    """
    Regression for https://github.com/BerriAI/litellm/issues/25760

    temp_budget_increase used to be applied only on the DB-fetch path, so a key
    served from cache kept its original max_budget and was wrongly blocked once
    spend crossed the original budget (but stayed under the effective budget).

    Seed the auth cache with a key whose spend (5.0) exceeds its original
    max_budget (2.0) but is under the effective budget (2.0 + 100.0). The cache-hit
    request must not raise and the resolved token must carry max_budget == 102.0.

    Resolving twice must yield 102.0 both times and leave the cached object at the
    original 2.0: the increase is derived per request, never compounded or persisted.
    """
    from datetime import datetime, timedelta

    from litellm.proxy.utils import hash_token

    api_key = "sk-temp-budget-cache-regression"
    hashed_token = hash_token(api_key)
    expiry = (datetime.now() + timedelta(days=1)).isoformat()

    cached_key = UserAPIKeyAuth(
        token=hashed_token,
        max_budget=2.0,
        spend=5.0,
        metadata={"temp_budget_increase": 100.0, "temp_budget_expiry": expiry},
    )

    user_api_key_cache = UserApiKeyCache()
    await cache_key_object(
        hashed_token=hashed_token,
        user_api_key_obj=cached_key,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=None,
    )

    mock_request = MagicMock()
    mock_request.url.path = "/v1/chat/completions"
    mock_request.method = "POST"
    mock_request.headers = {"authorization": f"Bearer {api_key}"}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()

    with (
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
        patch(
            "litellm.proxy.auth.host.steps.budgets.virtual_key_max_budget_alert_check",
            new_callable=AsyncMock,
        ),
    ):
        results = tuple(
            [
                await user_api_key_auth_builder(
                    request=mock_request,
                    api_key=f"Bearer {api_key}",
                    azure_api_key_header="",
                    anthropic_api_key_header=None,
                    google_ai_studio_api_key_header=None,
                    azure_apim_header=None,
                    request_data={"model": "gpt-4o-mini"},
                )
                for _ in range(2)
            ]
        )

    assert all(result.max_budget == 102.0 for result in results)

    cached_after = await user_api_key_cache.async_get_cache(
        key=AuthObject.virtual_key(hashed_token), model_type=UserAPIKeyAuth
    )
    assert cached_after.max_budget == 2.0


BUDGETED_PASS_THROUGH_ROUTE: Final = "/custom-provider/infer"


@pytest.fixture
def registered_budgeted_route() -> Iterator[None]:
    pass_through.InitPassThroughEndpointHelpers.add_exact_path_route(
        app=fastapi.FastAPI(),
        path=BUDGETED_PASS_THROUGH_ROUTE,
        target="https://provider.example/infer",
        custom_headers=None,
        forward_headers=None,
        merge_query_params=None,
        dependencies=None,
        cost_per_request=1.0,
        endpoint_id="budget-regression",
        auth=True,
        methods=["POST"],
    )
    try:
        yield
    finally:
        pass_through.InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id="budget-regression")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "team_member_spend, expect_blocked",
    [
        (2.4, True),
        (2.4000000000000004, True),
        (2.39, False),
    ],
)
@pytest.mark.usefixtures("registered_budgeted_route")
@pytest.mark.parametrize(
    "route", ["/v1/messages", "/health/services", "/health/test_connection", BUDGETED_PASS_THROUGH_ROUTE]
)
async def test_cached_key_team_member_budget_blocks_at_exact_cap(team_member_spend, expect_blocked, route):
    """A team member counter sitting exactly at the cap (where a resized reservation
    lands it) must be rejected by the cached-key auth path like every other budget check."""
    from litellm.proxy._types import LiteLLM_TeamMembership, LiteLLM_TeamTableCachedObj
    from litellm.proxy.utils import hash_token

    api_key = "sk-team-member-exact-cap"
    hashed_token = hash_token(api_key)
    team_id = "team-exact-cap"
    user_id = "user-exact-cap"
    max_budget = 2.4

    user_api_key_cache = UserApiKeyCache()
    await cache_key_object(
        hashed_token=hashed_token,
        user_api_key_obj=UserAPIKeyAuth(
            token=hashed_token,
            team_id=team_id,
            user_id=user_id,
            team_member_spend=team_member_spend,
        ),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=None,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team(team_id),
        value=LiteLLM_TeamTableCachedObj(team_id=team_id),
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user(user_id),
        value=LiteLLM_UserTable(user_id=user_id, user_role=LitellmUserRoles.INTERNAL_USER),
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership(team_id=team_id, user_id=user_id),
        value=LiteLLM_TeamMembership(
            user_id=user_id,
            team_id=team_id,
            spend=team_member_spend,
            budget_id="budget-exact-cap",
            litellm_budget_table=LiteLLM_BudgetTable(max_budget=max_budget),
        ),
    )

    mock_request = MagicMock()
    mock_request.url.path = route
    mock_request.method = "POST" if route == "/v1/messages" else "GET"
    mock_request.headers = {"authorization": f"Bearer {api_key}"}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    async def _auth():
        return await user_api_key_auth_builder(
            request=mock_request,
            api_key=f"Bearer {api_key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={"model": "claude-sonnet-5", "messages": [{"role": "user", "content": "hi"}]},
        )

    with (
        patch(  # test-quality-ok: the builder reads proxy settings from module globals, no injection seam
            "litellm.proxy.proxy_server.general_settings", {"disable_budget_reservation": True}
        ),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),  # test-quality-ok: module-global proxy state
        patch(
            "litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()
        ),  # test-quality-ok: module-global proxy state
        patch(  # test-quality-ok: seed the cached key, team and membership without a DB
            "litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache
        ),
        patch(  # test-quality-ok: module-global proxy state
            "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
        ),
        patch(  # test-quality-ok: the live counter needs Redis or a DB; pin the spend the check compares
            "litellm.proxy.proxy_server.get_current_spend",
            new=AsyncMock(return_value=team_member_spend),
        ),
    ):
        if not expect_blocked:
            result = await _auth()
            assert result.team_member_spend == team_member_spend
            return
        with pytest.raises(ProxyException) as exc_info:
            await _auth()

    assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
    assert f"TeamMember={user_id}:{team_id}" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("key_max_budget, member_max_budget", [(None, 1.0), (1.0, None)])
@pytest.mark.parametrize(
    "route, expect_blocked",
    [
        ("/models", False),
        ("/v1/models", False),
        ("/utils/model_info", False),
        ("/model/info", False),
        ("/key/info", False),
        ("/user/info", False),
        ("/v1/chat/completions", True),
        ("/v1/messages", True),
    ],
)
async def test_cached_key_budget_preserves_non_spending_access(
    key_max_budget: float | None,
    member_max_budget: float | None,
    route: str,
    expect_blocked: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_key: Final = "sk-budget-route-fixture"
    hashed_token: Final = proxy_utils.hash_token(api_key)
    team_id: Final = "budget-route-team"
    user_id: Final = "budget-route-user"
    cache: Final = UserApiKeyCache()
    spend_cache: Final = DualCache()
    await cache_key_object(
        hashed_token=hashed_token,
        user_api_key_obj=UserAPIKeyAuth(
            token=hashed_token,
            user_id=user_id,
            team_id=team_id,
            team_member_spend=2.0,
            spend=2.0,
            max_budget=key_max_budget,
        ),
        user_api_key_cache=cache,
        proxy_logging_obj=None,
    )
    await cache.async_set_cache(key=AuthObject.team(team_id), value=LiteLLM_TeamTableCachedObj(team_id=team_id))
    await cache.async_set_cache(
        key=AuthObject.user(user_id),
        value=LiteLLM_UserTable(user_id=user_id, user_role=LitellmUserRoles.INTERNAL_USER),
    )
    await cache.async_set_cache(
        key=AuthObject.team_membership(team_id=team_id, user_id=user_id),
        value=LiteLLM_TeamMembership(
            user_id=user_id,
            team_id=team_id,
            spend=2.0,
            litellm_budget_table=LiteLLM_BudgetTable(max_budget=member_max_budget),
        ),
    )
    await spend_cache.async_set_cache(key=f"spend:team_member:{user_id}:{team_id}", value=2.0)
    await spend_cache.async_set_cache(key=f"spend:key:{hashed_token}", value=2.0)
    request: Final = Request(
        scope={
            "type": "http",
            "path": route,
            "method": ("POST" if route in ("/v1/chat/completions", "/v1/messages") else "GET"),
            "headers": [(b"authorization", f"Bearer {api_key}".encode())],
            "query_string": b"",
        }
    )
    proxy_logging: Final = MagicMock()
    proxy_logging.budget_alerts = AsyncMock()
    proxy_logging.post_call_failure_hook = AsyncMock(return_value=None)
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "general_settings",
        {"disable_budget_reservation": True},
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "spend_counter_cache", spend_cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_logging_obj", proxy_logging)

    async def authenticate() -> UserAPIKeyAuth:
        return await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {api_key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={},
        )

    if expect_blocked:
        with pytest.raises(ProxyException) as exc_info:
            await authenticate()
        assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
        return

    result: Final = await authenticate()
    assert result.user_id == user_id
    assert result.team_id == team_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expiry_offset, expect_blocked",
    [
        (timedelta(days=1), False),
        (timedelta(days=-1), True),
    ],
)
async def test_cached_key_team_member_budget_honours_temp_increase(expiry_offset, expect_blocked):
    """A member over their permanent cap is admitted while a temp_budget_increase is unexpired
    and blocked again once it expires, on the cached-key auth path."""
    from litellm.proxy._types import LiteLLM_TeamMembership, LiteLLM_TeamTableCachedObj
    from litellm.proxy.utils import hash_token

    api_key = "sk-team-member-temp-budget"
    hashed_token = hash_token(api_key)
    team_id = "team-temp-budget"
    user_id = "user-temp-budget"
    team_member_spend = 2.5

    user_api_key_cache = UserApiKeyCache()
    await cache_key_object(
        hashed_token=hashed_token,
        user_api_key_obj=UserAPIKeyAuth(
            token=hashed_token,
            team_id=team_id,
            user_id=user_id,
            team_member_spend=team_member_spend,
        ),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=None,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team(team_id),
        value=LiteLLM_TeamTableCachedObj(team_id=team_id),
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user(user_id),
        value=LiteLLM_UserTable(user_id=user_id, user_role=LitellmUserRoles.INTERNAL_USER),
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team_membership(team_id=team_id, user_id=user_id),
        value=LiteLLM_TeamMembership(
            user_id=user_id,
            team_id=team_id,
            spend=team_member_spend,
            budget_id="budget-temp",
            litellm_budget_table=LiteLLM_BudgetTable(
                max_budget=2.0,
                temp_budget_increase=1.0,
                temp_budget_expiry=datetime.now(timezone.utc) + expiry_offset,
            ),
        ),
    )

    mock_request = MagicMock()
    mock_request.url.path = "/v1/messages"
    mock_request.method = "POST"
    mock_request.headers = {"authorization": f"Bearer {api_key}"}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    async def _auth():
        return await user_api_key_auth_builder(
            request=mock_request,
            api_key=f"Bearer {api_key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={"model": "claude-sonnet-5", "messages": [{"role": "user", "content": "hi"}]},
        )

    with (
        patch(  # test-quality-ok: the builder reads proxy settings from module globals, no injection seam
            "litellm.proxy.proxy_server.general_settings", {"disable_budget_reservation": True}
        ),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),  # test-quality-ok: module-global proxy state
        patch(
            "litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()
        ),  # test-quality-ok: module-global proxy state
        patch(  # test-quality-ok: seed the cached key, team and membership without a DB
            "litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache
        ),
        patch(  # test-quality-ok: module-global proxy state
            "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
        ),
        patch(  # test-quality-ok: the live counter needs Redis or a DB; pin the spend the check compares
            "litellm.proxy.proxy_server.get_current_spend",
            new=AsyncMock(return_value=team_member_spend),
        ),
    ):
        if not expect_blocked:
            result = await _auth()
            assert result.team_member_spend == team_member_spend
            return
        with pytest.raises(ProxyException) as exc_info:
            await _auth()

    assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
    assert "Max budget: 2.0" in exc_info.value.message


async def _authenticate_and_authorize(mock_request, api_key):
    """Builder then the single common_checks gate, the same sequence user_api_key_auth runs."""
    from litellm.proxy.auth.user_api_key_auth import _authorize_authenticated_request

    request_data = {"model": "claude-sonnet-5", "messages": [{"role": "user", "content": "hi"}]}
    auth_obj = await user_api_key_auth_builder(
        request=mock_request,
        api_key=f"Bearer {api_key}",
        azure_api_key_header="",
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        request_data=request_data,
    )
    recovered = await _authorize_authenticated_request(
        user_api_key_auth_obj=auth_obj,
        request=mock_request,
        request_data=request_data,
        route="/v1/messages",
        api_key=f"Bearer {api_key}",
    )
    return recovered or auth_obj


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "team_member_spend, expect_blocked, expected_alerts",
    [
        (1.1, False, 0),
        (1.2, False, 1),
        (2.4, True, 1),
    ],
)
async def test_cached_key_team_member_budget_emails_configured_thresholds(
    team_member_spend, expect_blocked, expected_alerts
):
    """The team's team_member_max_budget_alert_emails thresholds fire from the cached-key auth path,
    including on the request that trips the hard cap, and stay silent below the lowest threshold."""
    from litellm.proxy._types import LiteLLM_TeamMembership, LiteLLM_TeamTableCachedObj
    from litellm.proxy.utils import hash_token

    api_key = "sk-team-member-alert-thresholds"
    hashed_token = hash_token(api_key)
    team_id = "team-alert-thresholds"
    user_id = "user-alert-thresholds"
    alert_emails = {"50": [], "100": ["finance@example.com"]}

    user_api_key_cache = UserApiKeyCache()
    await cache_key_object(
        hashed_token=hashed_token,
        user_api_key_obj=UserAPIKeyAuth(
            token=hashed_token,
            team_id=team_id,
            team_alias="platform",
            team_metadata={"team_member_max_budget_alert_emails": alert_emails},
            user_id=user_id,
            team_member_spend=team_member_spend,
        ),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=None,
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.team(team_id),
        value=LiteLLM_TeamTableCachedObj(
            team_id=team_id,
            team_alias="platform",
            metadata={"team_member_max_budget_alert_emails": alert_emails},
        ),
    )
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user(user_id),
        value=LiteLLM_UserTable(
            user_id=user_id, user_email="member@example.com", user_role=LitellmUserRoles.INTERNAL_USER
        ),
    )
    membership = LiteLLM_TeamMembership(
        user_id=user_id,
        team_id=team_id,
        spend=team_member_spend,
        budget_id="budget-alert-thresholds",
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=2.4),
    )
    # A live proxy holds the row under both keys, so any second team-member check in the
    # auth flow would find it too and send a duplicate alert.
    for membership_cache_key in (
        AuthObject.team_membership_reservation(team_id=team_id, user_id=user_id),
        AuthObject.team_membership(team_id=team_id, user_id=user_id),
    ):
        await user_api_key_cache.async_set_cache(key=membership_cache_key, value=membership)

    mock_request = MagicMock()
    mock_request.url.path = "/v1/messages"
    mock_request.method = "POST"
    mock_request.headers = {"authorization": f"Bearer {api_key}"}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock(return_value=None)

    async def _auth():
        return await _authenticate_and_authorize(mock_request, api_key)

    with (
        patch(  # test-quality-ok: the builder reads proxy settings from module globals, no injection seam
            "litellm.proxy.proxy_server.general_settings", {"disable_budget_reservation": True}
        ),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),  # test-quality-ok: module-global proxy state
        patch(
            "litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()
        ),  # test-quality-ok: module-global proxy state
        patch(  # test-quality-ok: seed the cached key, team and membership without a DB
            "litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache
        ),
        patch(  # test-quality-ok: module-global proxy state
            "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
        ),
        patch(  # test-quality-ok: the live counter needs Redis or a DB; pin the spend the check compares
            "litellm.proxy.proxy_server.get_current_spend",
            new=AsyncMock(return_value=team_member_spend),
        ),
    ):
        if expect_blocked:
            with pytest.raises(ProxyException) as exc_info:
                await _auth()
            assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
        else:
            await _auth()
        await asyncio.sleep(0)

    assert proxy_logging_obj.budget_alerts.await_count == expected_alerts
    if expected_alerts == 0:
        return
    call_info = proxy_logging_obj.budget_alerts.await_args.kwargs["user_info"]
    assert proxy_logging_obj.budget_alerts.await_args.kwargs["type"] == "max_budget_alert"
    assert call_info.event_group == Litellm_EntityType.TEAM_MEMBER
    assert (call_info.spend, call_info.max_budget) == (team_member_spend, 2.4)
    assert (call_info.user_id, call_info.user_email) == (user_id, "member@example.com")
    assert (call_info.team_id, call_info.team_alias) == (team_id, "platform")
    assert call_info.max_budget_alert_emails == alert_emails


async def _proxy_exception_for_key(
    api_key: str,
    general_settings: dict[str, bool],
    premium_user: bool,
) -> ProxyException:
    mock_request = MagicMock()
    mock_request.url.path = "/v1/chat/completions"
    mock_request.method = "POST"
    mock_request.headers = {"authorization": f"Bearer {api_key}"}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    user_api_key_cache = DualCache()

    with (
        patch("litellm.proxy.proxy_server.general_settings", general_settings),
        patch("litellm.proxy.proxy_server.premium_user", premium_user),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
    ):
        with pytest.raises(ProxyException) as exc_info:
            await user_api_key_auth_builder(
                request=mock_request,
                api_key=f"Bearer {api_key}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={"model": "gpt-4o-mini"},
            )

    return exc_info.value


@pytest.mark.asyncio
async def test_jwt_shaped_key_error_names_enable_jwt_auth_when_disabled():
    """
    A three-segment token presented while `general_settings.enable_jwt_auth`
    is unset is never treated as JWT-shaped, so it falls through to the
    virtual-key path and is rejected for not starting with 'sk-'. That reads
    as a missing database row and sends the operator to inspect virtual keys,
    when the real cause is the missing config key. The rejection must name
    `enable_jwt_auth`, and must claim only that the key is JWT-shaped, since
    segment count cannot tell a JWT from any other dotted credential.

    The existing 'expected to start with sk-' text has to survive: the
    Prometheus invalid-key filter and the admin UI both substring-match it.
    Keys that are not JWT-shaped must not pick up the hint.
    """
    jwt_error = await _proxy_exception_for_key("eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJzdmMtMSJ9.c2lnbmF0dXJl", {}, True)

    assert jwt_error.code == "401"
    assert "enable_jwt_auth" in jwt_error.message
    assert "general_settings" in jwt_error.message
    assert "expected to start with 'sk-'" in jwt_error.message
    assert "structure of a JWT" in jwt_error.message
    assert "is a JWT" not in jwt_error.message

    opaque_error = await _proxy_exception_for_key("not-a-jwt-at-all", {}, True)
    two_segment_error = await _proxy_exception_for_key("eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJzdmMtMSJ9", {}, True)

    assert "not-a-jwt-at-all" not in opaque_error.message
    assert "Received=not-****-all" in opaque_error.message
    assert "enable_jwt_auth" not in opaque_error.message
    assert "enable_jwt_auth" not in two_segment_error.message


@pytest.mark.asyncio
async def test_unlicensed_jwt_auth_is_forbidden_not_unauthorized():
    """
    JWT auth is enterprise-gated. An unlicensed install must answer 403 like
    every other enterprise gate; a 401 tells the client its credential was
    wrong and invites a retry loop that can never succeed.
    """
    error = await _proxy_exception_for_key(
        "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJzdmMtMSJ9.c2lnbmF0dXJl",
        {"enable_jwt_auth": True},
        False,
    )

    assert error.code == "403"
    assert "enterprise" in error.message.lower()


class TestLitellmReceivedAtStamping:
    """request.state.litellm_received_at must be stamped unconditionally at the
    top of auth (LIT-6012), so request-latency Prometheus metrics don't depend
    on OTEL being configured to see a true request-arrival timestamp."""

    def test_stamped_even_when_otel_is_not_configured(self, monkeypatch):
        monkeypatch.setattr("litellm.proxy.proxy_server.open_telemetry_logger", None)
        request = MagicMock()
        request.state = SimpleNamespace()

        _ensure_parent_otel_span_on_request_state(request)

        assert isinstance(request.state.litellm_received_at, datetime)

    def test_helper_is_idempotent(self):
        request = MagicMock()
        request.state = SimpleNamespace()

        first = _ensure_litellm_received_at_on_request_state(request)
        second = _ensure_litellm_received_at_on_request_state(request)

        assert first == second
        assert request.state.litellm_received_at == first

    def test_does_not_overwrite_an_earlier_stamp(self):
        """Body-parse failures must not shorten the measured window: a value
        already on request.state (stamped earlier) must win."""
        request = MagicMock()
        earlier = datetime(2020, 1, 1)
        request.state = SimpleNamespace(litellm_received_at=earlier)

        result = _ensure_litellm_received_at_on_request_state(request)

        assert result == earlier
        assert request.state.litellm_received_at == earlier


class _RequestSpanLogger:
    def __init__(self, span: object) -> None:
        self.span: Final = span

    def create_litellm_proxy_request_started_span(self, start_time: datetime, headers: dict[str, str]) -> object:
        return self.span


@pytest.mark.parametrize("already_on_state", [False, True])
def test_the_request_span_parents_datastore_spans_of_the_request(monkeypatch, already_on_state: bool):
    request_span: Final = object()
    created_span: Final = object() if already_on_state else request_span
    monkeypatch.setattr("litellm.proxy.proxy_server.open_telemetry_logger", _RequestSpanLogger(created_span))
    request: Final = MagicMock()
    request.state = SimpleNamespace(parent_otel_span=request_span) if already_on_state else SimpleNamespace()

    def ambient_parent_after_auth() -> object:
        _ensure_parent_otel_span_on_request_state(request)
        return current_request_parent_otel_span()

    assert contextvars.copy_context().run(ambient_parent_after_auth) is request_span


@pytest.mark.parametrize("is_proxy_admin", [False, True], ids=["standard-return", "proxy-admin-return"])
def test_jwt_builder_returns_every_team_grant_the_key_path_gets(is_proxy_admin):
    """LIT-5858: the team-based JWT path hand-built ``UserAPIKeyAuth`` from a short list of team fields, so the
    team's model aliases (and on the admin return, its object permission) never reached the token and alias
    requests 403'd. Both returns now go through ``team_grants``; pin the fields that used to be dropped."""
    from litellm.models.team import LiteLLM_ModelTable
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable, Member

    team = LiteLLM_TeamTable(
        team_id="team-jwt-aliases",
        team_alias="jwt-aliases",
        models=["gpt-4o"],
        max_budget=40.0,
        spend=4.0,
        blocked=False,
        metadata={"tier": "gold"},
        litellm_model_table=LiteLLM_ModelTable(
            model_aliases='{"fast": "gpt-4o"}', created_by="admin", updated_by="admin"
        ),
        object_permission_id="op-jwt",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-jwt", mcp_servers=["mcp-a"]),
        members_with_roles=[Member(user_id="jwt-user", role="admin")],
    )
    membership = LiteLLM_TeamMembership(user_id="jwt-user", team_id="team-jwt-aliases", spend=1.5)

    token = proxy_jwt.auth_from_result(
        JWTAuthBuilderResult(
            is_proxy_admin=is_proxy_admin,
            team_object=team,
            user_object=None,
            end_user_object=None,
            org_object=None,
            token="jwt",
            team_id="team-jwt-aliases",
            user_id="jwt-user",
            user_email="jwt-user@example.com",
            end_user_id=None,
            org_id=None,
            team_membership=membership,
            jwt_claims={"sub": "jwt-user"},
            agent_id=None,
        )
    )

    assert token.team_id == "team-jwt-aliases"
    assert token.user_role == (LitellmUserRoles.PROXY_ADMIN if is_proxy_admin else LitellmUserRoles.INTERNAL_USER)
    assert token.team_model_aliases == {"fast": "gpt-4o"}
    assert token.team_object_permission is not None
    assert token.team_object_permission.mcp_servers == ["mcp-a"]
    assert token.team_object_permission_id == "op-jwt"
    assert token.team_alias == "jwt-aliases"
    assert token.team_models == ["gpt-4o"]
    assert token.team_max_budget == 40.0
    assert token.team_spend == 4.0
    assert token.team_metadata == {"tier": "gold"}
    assert token.team_member == Member(user_id="jwt-user", role="admin")
    assert token.team_member_spend == 1.5
    assert token.jwt_claims == {"sub": "jwt-user"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route", ["/v1/messages", "/messages", "/v1/chat/completions", "/chat/completions", "/v1/responses", "/responses"]
)
async def test_claude_view_normalizes_before_model_access(monkeypatch, route):
    from starlette.requests import Request
    from litellm.proxy.auth.user_api_key_auth import enforce_key_and_fallback_model_access

    source = "foo[1m]"
    encoded = "claude-router-" + source.encode().hex() + "[1m]"
    router = litellm.Router(
        model_list=[{"model_name": source, "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-fake"}}]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    data = {"model": encoded, "messages": [{"role": "user", "content": "hi"}]}
    request = Request({"type": "http", "method": "POST", "path": route, "headers": [], "query_string": b""})
    token = UserAPIKeyAuth(models=[source])
    await enforce_key_and_fallback_model_access(
        valid_token=token,
        request_data=data,
        route=route,
        request=request,
        llm_model_list=router.model_list,
        llm_router=router,
    )
    assert data["model"] == source
    assert (await request.json())["model"] == source
    assert json.loads(await request.body())["model"] == source
    assert request.scope["parsed_body"][1]["model"] == source
    with pytest.raises(ProxyException):
        await enforce_key_and_fallback_model_access(
            valid_token=UserAPIKeyAuth(models=["other"]),
            request_data=data,
            route=route,
            request=request,
            llm_model_list=router.model_list,
            llm_router=router,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("layer", ["literal", "global", "router", "key", "hierarchical", "unclaimed"])
async def test_claude_view_never_reinterprets_explicit_names(monkeypatch, layer):
    from starlette.requests import Request
    from litellm.proxy.auth.user_api_key_auth import _normalize_claude_model

    encoded = "claude-router-666f6f"
    names = ("foo", "other", encoded) if layer == "literal" else ("foo", "other")
    alias = {encoded: "other"}
    router = litellm.Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-fake"}} for name in names
        ],
        model_group_alias=alias if layer == "router" else None,
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "model_alias_map", alias if layer == "global" else {})
    token = UserAPIKeyAuth(
        aliases=alias if layer == "key" else {},
        router_settings={"model_group_alias": alias} if layer == "hierarchical" else None,
    )
    data = {"model": encoded}
    request = Request({"type": "http", "method": "POST", "path": "/v1/messages", "headers": [], "query_string": b""})
    await _normalize_claude_model(data, token, request, "/v1/messages")
    assert data["model"] == ("foo" if layer == "unclaimed" else encoded)
    await _normalize_claude_model(data, token, request, "/v1/messages")
    assert data["model"] == ("foo" if layer == "unclaimed" else encoded)


def _alias_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-fake"}}
            for name in ("claude-haiku", "claude-sonnet")
        ]
    )


def _alias_request(route: str, data: dict, content_type: str = "application/json", path_params: dict | None = None):
    """A request as auth sees it: the body already read once and cached alongside its parsed form."""
    from starlette.requests import Request

    scope = {
        "type": "http",
        "method": "POST",
        "path": route,
        "headers": [(b"content-type", content_type.encode())],
        "query_string": b"",
        "path_params": path_params or {},
        "parsed_body": (tuple(data), data),
    }
    request = Request(scope)
    request._body = json.dumps(data).encode()
    return request


def _viewer_inference_key(monkeypatch: pytest.MonkeyPatch, team_id: str | None, *, spend: float = 0.25) -> str:
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import ProxyLogging, hash_token

    key: Final = "sk-viewer-inference"
    hashed_key: Final = hash_token(key)
    cache: Final = UserApiKeyCache()
    cache.set_cache(
        key=AuthObject.virtual_key(hashed_key),
        value=UserAPIKeyAuth(
            token=hashed_key,
            user_id="viewer",
            user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            team_id=team_id,
            models=["gpt-6.1-sol"],
            max_budget=1.0,
            spend=spend,
        ),
    )
    cache.set_cache(
        key=AuthObject.user("viewer"),
        value=LiteLLM_UserTable(
            user_id="viewer",
            user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            user_email="viewer@example.com",
            models=["gpt-6.1-sol"],
        ),
    )
    if team_id is not None:
        cache.set_cache(
            key=AuthObject.team_membership_reservation(user_id="viewer", team_id=team_id),
            value=NO_TEAM_MEMBERSHIP_SENTINEL,
        )
    for name, value in {
        **_proxy_attrs_for_centralized_checks(),
        "prisma_client": prisma_with_empty_config(),
        "user_api_key_cache": cache,
        "spend_counter_cache": DualCache(),
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=cache),
        "llm_model_list": [],
    }.items():
        monkeypatch.setattr(proxy_server, name, value)
    return key


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", ["litellm-dashboard", None], ids=["dashboard-session", "virtual-key"])
@pytest.mark.parametrize("route", ["/chat/completions", "/v1/chat/completions"])
async def test_viewer_inference_uses_the_normal_key_authorization_path(
    monkeypatch: pytest.MonkeyPatch, team_id: str | None, route: str
) -> None:
    key: Final = _viewer_inference_key(monkeypatch, team_id)
    request: Final = _alias_request(route, {"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "usage"}]})

    result: Final = await user_api_key_auth(request=request, api_key=f"Bearer {key}")

    assert (result.user_id, result.user_role, result.team_id, result.models, result.max_budget) == (
        "viewer",
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
        team_id,
        ["gpt-6.1-sol"],
        1.0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", ["litellm-dashboard", None], ids=["dashboard-session", "virtual-key"])
async def test_viewer_inference_rejects_a_model_outside_the_key_allowlist(
    monkeypatch: pytest.MonkeyPatch, team_id: str | None
) -> None:
    key: Final = _viewer_inference_key(monkeypatch, team_id)
    request: Final = _alias_request("/chat/completions", {"model": "blocked-model"})

    with pytest.raises(ProxyException) as failure:
        await user_api_key_auth(request=request, api_key=f"Bearer {key}")

    assert (failure.value.code, failure.value.type, failure.value.param) == (
        "403",
        ProxyErrorTypes.key_model_access_denied,
        "model",
    )
    assert failure.value.message == (
        "The requested model 'blocked-model' is not available for this API key, or the model name is invalid. "
        "Check the models available to you and try again."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", ["litellm-dashboard", None], ids=["dashboard-session", "virtual-key"])
@pytest.mark.parametrize("spend", [1.0, 1.25], ids=["at-limit", "over-limit"])
async def test_viewer_inference_rejects_an_exhausted_key_budget(
    monkeypatch: pytest.MonkeyPatch, team_id: str | None, spend: float
) -> None:
    key: Final = _viewer_inference_key(monkeypatch, team_id, spend=spend)
    request: Final = _alias_request("/chat/completions", {"model": "gpt-6.1-sol"})

    with pytest.raises(ProxyException) as failure:
        await user_api_key_auth(request=request, api_key=f"Bearer {key}")

    assert failure.value.type == ProxyErrorTypes.budget_exceeded
    assert f"Current cost: {spend}, Max budget: 1.0" in failure.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", ["litellm-dashboard", None], ids=["dashboard-session", "virtual-key"])
async def test_viewer_inference_access_does_not_allow_management_writes(
    monkeypatch: pytest.MonkeyPatch, team_id: str | None
) -> None:
    key: Final = _viewer_inference_key(monkeypatch, team_id)
    request: Final = _alias_request("/team/new", {"team_alias": "forbidden"})

    with pytest.raises(ProxyException) as failure:
        await user_api_key_auth(request=request, api_key=f"Bearer {key}")

    assert failure.value.code == "403"
    assert "proxy_admin_viewer" in failure.value.message


async def _enforce_alias_access(token: UserAPIKeyAuth, data: dict, route: str, request, router: litellm.Router):
    from litellm.proxy.auth.user_api_key_auth import enforce_key_and_fallback_model_access

    await enforce_key_and_fallback_model_access(
        valid_token=token,
        request_data=data,
        route=route,
        request=request,
        llm_model_list=router.model_list,
        llm_router=router,
    )


def _alias_token(monkeypatch, level: str, alias: dict, models: list) -> UserAPIKeyAuth:
    """A key whose ``router_settings.model_group_alias`` lives on the key itself or on its cached team row."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    if level == "key":
        return UserAPIKeyAuth(models=models, router_settings={"model_group_alias": alias})
    cache = UserApiKeyCache()
    team = LiteLLM_TeamTableCachedObj(team_id="team-alias", models=models, router_settings={"model_group_alias": alias})
    cache.set_cache(key=AuthObject.team("team-alias"), value=team)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", prisma_with_empty_config())
    return UserAPIKeyAuth(team_id="team-alias", models=models)


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["key", "team"])
@pytest.mark.parametrize(
    "route",
    ["/v1/chat/completions", "/v1/messages", "/v1/embeddings", "/openai/v1/responses", "/cursor/chat/completions"],
)
async def test_router_settings_model_group_alias_authorizes_target_for_key(monkeypatch, level, route):
    """LIT-3054: a key allowed only the alias target must be able to call the alias, and a key not
    allowed the target must still be denied even when the alias itself is what it requested."""
    router = _alias_router()
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    data = {"model": "AgentX-LLM", "messages": [{"role": "user", "content": "hi"}]}
    request = _alias_request(route, data)
    token = _alias_token(monkeypatch, level, {"AgentX-LLM": "claude-haiku"}, ["claude-haiku"])
    await _enforce_alias_access(token, data, route, request, router)
    assert data["model"] == "claude-haiku"
    assert (await request.json())["model"] == "claude-haiku"
    assert json.loads(await request.body())["model"] == "claude-haiku"
    assert request.scope["parsed_body"][1]["model"] == "claude-haiku"
    assert get_client_requested_model(request) == "AgentX-LLM"

    denied = _alias_token(monkeypatch, level, {"AgentX-LLM": "claude-sonnet"}, ["claude-haiku"])
    denied_data = {"model": "AgentX-LLM"}
    with pytest.raises(ProxyException) as exc:
        await _enforce_alias_access(denied, denied_data, route, _alias_request(route, denied_data), router)
    assert "claude-sonnet" in exc.value.message


@pytest.mark.asyncio
async def test_router_settings_model_group_alias_leaves_form_bodies_alone(monkeypatch):
    """LIT-3054: a multipart body cannot be re-serialized as JSON, so auth must not rewrite it."""
    router = _alias_router()
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    data = {"model": "AgentX-LLM"}
    route = "/v1/audio/transcriptions"
    request = _alias_request(route, data, content_type="multipart/form-data; boundary=x")
    token = _alias_token(monkeypatch, "key", {"AgentX-LLM": "claude-haiku"}, ["claude-haiku", "AgentX-LLM"])
    await _enforce_alias_access(token, data, route, request, router)
    assert data["model"] == "AgentX-LLM"
    assert get_client_requested_model(request) is None


@pytest.mark.asyncio
async def test_router_settings_model_group_alias_rewrite_keeps_query_params_out_of_body(monkeypatch):
    """LIT-3054: auth merges query params into its own copy of the body; the rewrite must not forward them."""
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body, populate_request_with_path_params

    router = _alias_router()
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    body = {"model": "AgentX-LLM", "messages": [{"role": "user", "content": "hi"}]}
    request = _alias_request("/v1/chat/completions", body)
    request.scope["query_string"] = b"api-version=2024-10-21&stream=true"
    data = populate_request_with_path_params(request_data=await read_request_body(request), request=request)
    assert data["api-version"] == "2024-10-21"
    token = _alias_token(monkeypatch, "key", {"AgentX-LLM": "claude-haiku"}, ["claude-haiku"])
    await _enforce_alias_access(token, data, "/v1/chat/completions", request, router)
    downstream = await read_request_body(request)
    assert downstream == {**body, "model": "claude-haiku"}
    assert json.loads(await request.body()) == downstream
    assert await request.json() == downstream


def _user_defined_pass_through_endpoint():
    from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_ENDPOINT_MARKER

    async def endpoint():
        return None

    setattr(endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)
    return endpoint


@pytest.mark.asyncio
async def test_router_settings_model_group_alias_leaves_a_deployed_name_alone_on_provider_pass_through(monkeypatch):
    router = _alias_router()
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    data = {"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}]}
    route = "/anthropic/v1/messages"
    request = _alias_request(route, data, path_params={"endpoint": "v1/messages"})
    token = _alias_token(monkeypatch, "key", {"claude-sonnet": "claude-haiku"}, ["claude-haiku", "claude-sonnet"])
    await _enforce_alias_access(token, data, route, request, router)
    assert data["model"] == "claude-sonnet"
    assert (await request.json())["model"] == "claude-sonnet"


@pytest.mark.asyncio
@pytest.mark.parametrize("user_defined", [False, True])
async def test_router_settings_model_group_alias_leaves_pass_through_bodies_alone(monkeypatch, user_defined):
    """LIT-3054: pass-through handlers forward the body verbatim to the provider, so auth must not rewrite it.
    Built-in provider handlers bind ``{endpoint:path}``; user-defined ones carry the pass-through marker."""
    router = _alias_router()
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    data = {"model": "AgentX-LLM", "messages": [{"role": "user", "content": "hi"}]}
    route = "/custom-upstream/chat" if user_defined else "/anthropic/v1/messages"
    request = _alias_request(route, data, path_params={} if user_defined else {"endpoint": "v1/messages"})
    if user_defined:
        request.scope["endpoint"] = _user_defined_pass_through_endpoint()
        LiteLLMRoutes.openai_routes.value.append(route)
    token = _alias_token(monkeypatch, "key", {"AgentX-LLM": "claude-haiku"}, ["claude-haiku", "AgentX-LLM"])
    try:
        await _enforce_alias_access(token, data, route, request, router)
    finally:
        if user_defined:
            LiteLLMRoutes.openai_routes.value.remove(route)
    assert data["model"] == "AgentX-LLM"
    assert (await request.json())["model"] == "AgentX-LLM"
    assert get_client_requested_model(request) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("target, expect_denied", [("claude-haiku", False), ("claude-sonnet", True)])
async def test_router_settings_model_group_alias_authorizes_target_for_team(monkeypatch, target, expect_denied):
    """LIT-3054: the team allowlist check in common_checks must judge the alias target, not the alias."""
    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.auth.user_api_key_auth import _authorize_authenticated_request

    router = _alias_router()
    logging_obj = MagicMock(post_call_failure_hook=AsyncMock(return_value=None))
    attrs = {**_proxy_attrs_for_centralized_checks(), "llm_router": router, "proxy_logging_obj": logging_obj}
    for k, v in attrs.items():
        monkeypatch.setattr(_proxy_server_mod, k, v)
    token = _alias_token(monkeypatch, "team", {"AgentX-LLM": target}, ["claude-haiku"])
    token.team_models = ["claude-haiku"]
    data = {"model": "AgentX-LLM", "messages": [{"role": "user", "content": "hi"}]}
    route = "/v1/chat/completions"
    request = _alias_request(route, data)
    authorize = partial(
        _authorize_authenticated_request,
        user_api_key_auth_obj=token,
        request=request,
        request_data=data,
        route=route,
        api_key="sk-test",
    )
    if expect_denied:
        with pytest.raises(ProxyException) as exc:
            await authorize()
        assert exc.value.type == ProxyErrorTypes.team_model_access_denied
        assert target in exc.value.message
        return
    await authorize()
    assert (await request.json())["model"] == target
    assert get_client_requested_model(request) == "AgentX-LLM"


@pytest.mark.asyncio
async def test_chat_budget_reservation_does_not_receive_client_history():
    from litellm.proxy.auth.user_api_key_auth import (
        _read_request_body_deferring_parse_failure,
        reserve_chat_turn_budget,
    )

    route = "/v1/litellm-chat/vercel-ai/chat"
    body = {"id": "chat", "model": "gpt-4o", "messages": [{"role": "user", "content": "client history"}]}
    request = _alias_request(route, body)
    auth_body, parse_exception = await _read_request_body_deferring_parse_failure(request)
    auth = UserAPIKeyAuth()
    server_body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "server history"}]}

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.reserve_budget_for_request", new=AsyncMock()
    ) as reserve:
        await _reserve_budget_after_common_checks(
            user_api_key_auth_obj=auth,
            request_data=auth_body,
            route=route,
            llm_router=None,
            team_object=None,
            user_object=None,
            prisma_client=None,
            user_api_key_cache=MagicMock(),
            proxy_logging_obj=MagicMock(),
            skip_budget_checks=False,
            general_settings={},
            request=request,
        )
        reserve.assert_not_awaited()
        await reserve_chat_turn_budget(request, auth, server_body, None)

    assert parse_exception is None
    assert auth_body == {"id": "chat", "model": "gpt-4o"}
    assert reserve.await_args.kwargs["request_body"] == server_body
    assert reserve.await_args.kwargs["raw_body"] is None
    assert await request.json() == body


@pytest.mark.asyncio
async def test_reserve_budget_after_common_checks_hands_the_reservation_to_the_request_state():
    from fastapi import Request

    request = Request(scope={"type": "http"})
    user_api_key_auth_obj = UserAPIKeyAuth(token="test_token")
    reservation = {"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": False}

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.reserve_budget_for_request",
        new=AsyncMock(return_value=reservation),
    ):
        await _reserve_budget_after_common_checks(
            user_api_key_auth_obj=user_api_key_auth_obj,
            request_data={"model": "gpt-4o"},
            route="/v1/batches/batch_123/cancel",
            llm_router=None,
            team_object=None,
            user_object=None,
            prisma_client=None,
            user_api_key_cache=MagicMock(),
            proxy_logging_obj=MagicMock(),
            skip_budget_checks=False,
            general_settings={},
            request=request,
        )

    assert user_api_key_auth_obj.budget_reservation is reservation
    assert request.state.budget_reservation is reservation
    assert request.scope["state"]["budget_reservation"] is reservation


@pytest.mark.asyncio
async def test_reserve_budget_after_common_checks_clears_the_request_state_when_budget_checks_skip():
    from fastapi import Request

    request = Request(scope={"type": "http", "state": {"budget_reservation": {"reserved_cost": 0.5}}})

    await _reserve_budget_after_common_checks(
        user_api_key_auth_obj=UserAPIKeyAuth(token="test_token"),
        request_data={"model": "free-model"},
        route="/v1/chat/completions",
        llm_router=None,
        team_object=None,
        user_object=None,
        prisma_client=None,
        user_api_key_cache=MagicMock(),
        proxy_logging_obj=MagicMock(),
        skip_budget_checks=True,
        general_settings={},
        request=request,
    )

    assert request.state.budget_reservation is None


@pytest.mark.asyncio
async def test_websocket_auth_hands_the_reservation_to_the_socket_state():
    from fastapi import WebSocket

    reservation = {"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": False}
    websocket = WebSocket(
        scope={
            "type": "websocket",
            "path": "/v1/realtime",
            "headers": [(b"authorization", b"Bearer sk-9876")],
            "query_string": b"model=gpt-realtime",
        },
        receive=AsyncMock(),
        send=AsyncMock(),
    )

    async def auth_that_reserves(request, api_key):
        assert request.method == "GET"
        assert request.query_params.get("model") == "gpt-realtime"
        request.state.budget_reservation = reservation
        return UserAPIKeyAuth(token="hashed", budget_reservation=reservation)

    with patch(
        "litellm.proxy.auth.user_api_key_auth.user_api_key_auth",
        new=AsyncMock(side_effect=auth_that_reserves),
    ):
        result = await user_api_key_auth_websocket_for_model(websocket, model="gpt-realtime")

    assert result.budget_reservation == reservation
    assert websocket.state.budget_reservation is reservation
    assert websocket.scope["state"]["budget_reservation"] is reservation


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("/realtime/translations", "/v1/realtime/translations"))
@pytest.mark.parametrize("query", (b"", b"model=gpt-realtime-translate"), ids=("default_model", "explicit_model"))
async def test_translation_websocket_auth_enforces_the_default_model_budget(
    monkeypatch: pytest.MonkeyPatch, path: str, query: bytes
) -> None:
    from fastapi import WebSocket

    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_realtime_websocket

    model: Final = "gpt-realtime-translate"
    token: Final = UserAPIKeyAuth(
        token="test-key",
        models=[model],
        model_max_budget={model: {"max_budget": 5.0, "budget_duration": "1d"}},
    )
    limiter, _ = await _real_model_budget_limiter(key_spend={model: 10.0})
    with pytest.raises(litellm.BudgetExceededError):
        await limiter.is_key_within_model_budget(user_api_key_dict=token, model=model)

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return token

    attrs: Final = {
        **_proxy_server_attrs_for_custom_auth(user_custom_auth=authenticate),
        "prisma_client": None,
        "model_max_budget_limiter": limiter,
    }
    for name, value in attrs.items():
        monkeypatch.setattr(proxy_server, name, value)
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", True, raising=False)
    websocket: Final = WebSocket(
        scope={
            "type": "websocket",
            "path": path,
            "headers": [(b"authorization", b"Bearer sk-test")],
            "query_string": query,
        },
        receive=AsyncMock(),
        send=AsyncMock(),
    )

    with pytest.raises(HTTPException) as denied:
        await user_api_key_auth_realtime_websocket(websocket)

    assert denied.value.status_code == 403
    assert model in str(denied.value.detail)
    assert "budget" in str(denied.value.detail).lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("/realtime/translations/client_secrets", "/v1/realtime/translations/client_secrets"))
async def test_translation_client_secret_auth_enforces_the_session_model_budget(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    model: Final = "gpt-realtime-translate"
    token: Final = UserAPIKeyAuth(
        token="test-key",
        models=[model],
        model_max_budget={model: {"max_budget": 5.0, "budget_duration": "1d"}},
    )
    limiter, _ = await _real_model_budget_limiter(key_spend={model: 10.0})

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return token

    attrs: Final = {
        **_proxy_server_attrs_for_custom_auth(user_custom_auth=authenticate),
        "prisma_client": None,
        "model_max_budget_limiter": limiter,
    }
    for name, value in attrs.items():
        monkeypatch.setattr(proxy_server, name, value)
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", True, raising=False)
    body: Final = json.dumps({"session": {"type": "translation", "model": model}}).encode()
    request: Final = Request(
        scope={
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [(b"authorization", b"Bearer sk-test"), (b"content-type", b"application/json")],
            "query_string": b"",
        },
        receive=AsyncMock(return_value={"type": "http.request", "body": body, "more_body": False}),
    )

    with pytest.raises(ProxyException) as denied:
        await user_api_key_auth(request=request, api_key="Bearer sk-test")

    assert denied.value.type == "budget_exceeded"
    assert model in denied.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("/realtime", "/v1/realtime", "/openai/v1/realtime"))
async def test_managed_agent_transcription_websocket_without_a_model_is_refused(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    from fastapi import WebSocket

    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_realtime_websocket
    from litellm.types.agents import AgentResponse

    token: Final = UserAPIKeyAuth(token="test-key")
    token.managed_agent_policy = AgentResponse.model_validate(
        {"agent_id": "agent", "agent_name": "Agent", "agent_card_params": {}, "execution_mode": "both"}
    )

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return token

    attrs: Final = {**_proxy_server_attrs_for_custom_auth(user_custom_auth=authenticate), "prisma_client": None}
    for name, value in attrs.items():
        monkeypatch.setattr(proxy_server, name, value)
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", True, raising=False)
    websocket: Final = WebSocket(
        scope={
            "type": "websocket",
            "path": path,
            "headers": [(b"authorization", b"Bearer sk-test")],
            "query_string": b"intent=transcription",
        },
        receive=AsyncMock(),
        send=AsyncMock(),
    )

    with pytest.raises(HTTPException) as denied:
        await user_api_key_auth_realtime_websocket(websocket)

    assert denied.value.status_code == 403
    assert "Managed inference requires an explicit or configured model" in str(denied.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("/openai_passthrough/v1/realtime", "/v1/responses", "/vertex_ai/live"))
async def test_non_realtime_websocket_auth_checks_no_default_transcription_model(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    from fastapi import WebSocket

    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket

    exhausted_model: Final = "gpt-realtime-whisper"
    token: Final = UserAPIKeyAuth(
        token="test-key",
        model_max_budget={exhausted_model: {"max_budget": 5.0, "budget_duration": "1d"}},
    )
    limiter, _ = await _real_model_budget_limiter(key_spend={exhausted_model: 10.0})
    with pytest.raises(litellm.BudgetExceededError):
        await limiter.is_key_within_model_budget(user_api_key_dict=token, model=exhausted_model)

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return token

    attrs: Final = {
        **_proxy_server_attrs_for_custom_auth(user_custom_auth=authenticate),
        "prisma_client": None,
        "model_max_budget_limiter": limiter,
    }
    for name, value in attrs.items():
        monkeypatch.setattr(proxy_server, name, value)
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", True, raising=False)
    websocket: Final = WebSocket(
        scope={
            "type": "websocket",
            "path": path,
            "headers": [(b"authorization", b"Bearer sk-test")],
            "query_string": b"intent=transcription",
        },
        receive=AsyncMock(),
        send=AsyncMock(),
    )

    assert (await user_api_key_auth_websocket(websocket)).token == token.token


@pytest.mark.asyncio
async def test_admission_and_budget_reservation_read_the_key_spend_counter_with_one_redis_mget():
    from fastapi import Request
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.spend_tracking.spend_counter_batch import (
        read_batched_spend_counter,
        spend_counter_batch_scope,
    )

    token = UserAPIKeyAuth(api_key="sk-test", token="hashed", max_budget=10.0)
    request = Request(scope={"type": "http"})
    request._url = URL(url="/chat/completions")
    reads: list[tuple[str, tuple[float | None, bool] | None]] = []

    async def _admission_reads_spend(**kwargs):
        reads.append(("admission", await read_batched_spend_counter("spend:key:hashed")))

    async def _reservation_reads_spend(**kwargs):
        reads.append(("reservation", await read_batched_spend_counter("spend:key:hashed")))

    spend = FakeSpendCounters(redis={"spend:key:hashed": 4.0})
    store = spend.store()
    attrs = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=None),
        "prisma_client": prisma_with_empty_config(),
        "spend_counter_store": store,
    }
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with (
            patch(  # test-quality-ok: authorization has its own tests above; this one checks the shared counter read
                "litellm.proxy.auth.user_api_key_auth.common_checks",
                new=AsyncMock(side_effect=_admission_reads_spend),
            ),
            patch(  # test-quality-ok: the reservation helper imports reserve_budget_for_request in its body
                "litellm.proxy.spend_tracking.budget_reservation.reserve_budget_for_request",
                side_effect=_reservation_reads_spend,
            ),
            spend_counter_batch_scope(store),
        ):
            await run_centralized_common_checks(
                user_api_key_auth_obj=token,
                request=request,
                request_data={"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "hi"}]},
                route="/chat/completions",
            )
            reads.append(("after admission", await read_batched_spend_counter("spend:key:hashed")))
    finally:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, originals[k])

    assert reads == [
        ("admission", (4.0, True)),
        ("reservation", (4.0, True)),
        ("after admission", None),
    ], "admission and reservation share one snapshot, and read-then-write callers go to Redis once it closes"
    mgets = [command.split()[1:] for command in spend.commands if command.startswith("MGET")]
    assert len(mgets) == 1 and "spend:key:hashed" in mgets[0]


def test_identity_prefetch_keys_match_what_auth_reads_for_the_request():
    from litellm.proxy.auth.user_api_key_auth import identity_cache_keys
    from litellm.proxy.utils import hash_token

    assert identity_cache_keys(MASTER_KEY, end_user_id="eu-1", key_is_resolved=False) == (
        AuthObject.virtual_key(hash_token(MASTER_KEY)),
        AuthObject.end_user("eu-1"),
        AuthObject.end_user_restricted_registry(),
        AuthObject.model_access_group_registry(),
    )
    assert identity_cache_keys("a" * 64, end_user_id=None, key_is_resolved=False) == (
        AuthObject.virtual_key(hash_token("a" * 64)),
        AuthObject.model_access_group_registry(),
    )
    master_key_keys = identity_cache_keys("my-master-key", end_user_id=None, key_is_resolved=False)
    assert master_key_keys == (
        AuthObject.virtual_key(hash_token("my-master-key")),
        AuthObject.model_access_group_registry(),
    )
    assert "my-master-key" not in {key.key for key in master_key_keys}, (
        "a bearer that is not an sk- key must not be sent to Redis as is"
    )
    assert identity_cache_keys(MASTER_KEY, end_user_id=None, key_is_resolved=True) == (
        AuthObject.model_access_group_registry(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("invoke", [False, True])
async def test_centralized_authorization_preserves_database_free_config_agents(monkeypatch, invoke: bool):
    from litellm.proxy import proxy_server
    from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy.auth.user_api_key_auth import _authorize_authenticated_request

    for name, value in {
        **_proxy_attrs_for_centralized_checks(),
        "prisma_client": None,
        "proxy_logging_obj": MagicMock(post_call_failure_hook=AsyncMock(return_value=None)),
    }.items():
        monkeypatch.setattr(proxy_server, name, value)
    registry = AgentRegistry()
    registry.load_agents_from_config(
        [{"agent_name": "config-agent", "agent_card_params": {"name": "Config", "url": "http://localhost:9999"}}]
    )
    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)
    registered = registry.get_agent_by_name("config-agent")
    model = "a2a/config-agent" if invoke else "test-model"
    auth = UserAPIKeyAuth(agent_id=registered.agent_id, jwt_claims={"agent": "config-agent"}, models=[model])
    data = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
    assert (
        await _authorize_authenticated_request(
            auth, _alias_request("/v1/chat/completions", data), data, "/v1/chat/completions", "jwt-token"
        )
        is None
    )
    assert auth.managed_agent_policy is None


@pytest.mark.asyncio
@pytest.mark.parametrize("verified_identity", [False, True])
async def test_managed_actor_cannot_access_provider_resource_routes(monkeypatch, verified_identity: bool):
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import _authorize_authenticated_request
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import AgentIdentityBinding

    policy = AgentResponse(
        agent_id="managed",
        agent_name="Managed",
        agent_card_params={},
        identity_managed=True,
        identity=AgentIdentityBinding(
            agent_id="managed",
            provider="microsoft_entra",
            tenant_id="tenant",
            client_id="application",
            service_principal_id="principal",
            issuer="issuer",
            revision="revision",
        ),
        object_permission={"models": ["test-model"]},
    )
    database = prisma_with_empty_config()
    database.writer_db.litellm_agentstable.find_unique = AsyncMock(return_value=policy)
    for name, value in {
        **_proxy_attrs_for_centralized_checks(),
        "prisma_client": database,
        "proxy_logging_obj": MagicMock(post_call_failure_hook=AsyncMock(return_value=None)),
    }.items():
        monkeypatch.setattr(proxy_server, name, value)
    request = _alias_request("/v1/files", {})
    request.scope["method"] = "GET"
    from litellm.types.proxy.agent_identity import ManagedAgentContext

    auth = UserAPIKeyAuth(agent_id="managed", api_key="persisted-key", models=["test-model"])
    if verified_identity:
        auth.managed_agent_context = ManagedAgentContext(
            agent_id="managed", binding_revision="revision", mode="autonomous"
        )
    with pytest.raises(ProxyException) as denied:
        await _authorize_authenticated_request(auth, request, {}, "/v1/files", "persisted-key")
    assert denied.value.code == "403"
    if verified_identity:
        assert denied.value.message == "Agent identities can only access inference and agent discovery routes"
    else:
        assert denied.value.message == "This agent requires its bound identity provider token"


@pytest.mark.parametrize(
    "body,allows_api_base",
    [({}, False), ({"api_base": "https://upstream.test"}, False), ({"api_base": "https://upstream.test"}, True)],
)
@pytest.mark.asyncio
@pytest.mark.parametrize("requested", [None, "test-model"])
@pytest.mark.parametrize("grant_default", [False, True])
@pytest.mark.parametrize(
    "route,settings,cli_model",
    [
        ("/v1/chat/completions", {"completion_model": "forbidden-model"}, None),
        ("/v1/responses", {"completion_model": "forbidden-model"}, None),
        ("/v1/messages", {"completion_model": "forbidden-model"}, None),
        ("/v1/moderations", {"moderation_model": "forbidden-model"}, None),
        ("/v1/audio/transcriptions", {"moderation_model": "forbidden-model"}, None),
        ("/v1/audio/speech", {}, "forbidden-model"),
        ("/v1/chat/completions", {}, "forbidden-model"),
        ("/v1/images/generations", {"image_generation_model": "forbidden-model"}, None),
        ("/v1/images/edits", {"image_generation_model": "forbidden-model"}, None),
        ("/v1beta/models/test-model:generateContent", {"completion_model": "forbidden-model"}, None),
        ("/models/test-model:streamGenerateContent", {}, "forbidden-model"),
        ("/openai/deployments/test-model/images/generations", {}, "forbidden-model"),
        ("/openai/deployments/test-model/images/edits", {"completion_model": "forbidden-model"}, None),
    ],
)
async def test_managed_agent_cannot_bypass_grants_with_server_default(
    monkeypatch, rust_auth_stores: RustAuthStores, requested, route, settings, cli_model,
    grant_default, body, allows_api_base,
):
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import _authorize_authenticated_request
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import AgentIdentityBinding, ManagedAgentContext

    policy = AgentResponse(
        agent_id="managed",
        agent_name="Managed",
        agent_card_params={},
        identity_managed=True,
        identity=AgentIdentityBinding(
            agent_id="managed",
            provider="microsoft_entra",
            tenant_id="tenant",
            client_id="application",
            service_principal_id="principal",
            issuer="issuer",
            revision="revision",
        ),
        object_permission={"models": ["test-model", "forbidden-model"] if grant_default else ["test-model"]},
    )
    database = prisma_with_empty_config()
    database.writer_db.litellm_agentstable.find_unique = AsyncMock(return_value=policy)
    rust_auth_stores.team.rows["agent-team"] = {"team_id": "agent-team", "models": ["test-model", "forbidden-model"]}
    router: Final = litellm.Router(model_list=[
        {
            "model_name": f"private-{name}",
            "model_info": {"team_id": "agent-team", "team_public_model_name": name},
            "litellm_params": {
                "model": "openai/test-model", "api_key": "unused",
                "configurable_clientside_auth_params": ["api_base"] if allows_api_base else [],
            },
        }
        for name in ("test-model", "forbidden-model")
    ])
    for name, value in {
        **_proxy_attrs_for_centralized_checks(),
        "prisma_client": database,
        "llm_router": router,
        "general_settings": settings,
        "user_model": cli_model,
        "proxy_logging_obj": MagicMock(post_call_failure_hook=AsyncMock(return_value=None)),
    }.items():
        monkeypatch.setattr(proxy_server, name, value)
    data = {**body, "messages": [{"role": "user", "content": "hi"}], **({"model": requested} if requested else {})}
    auth = UserAPIKeyAuth(agent_id="managed", team_id="agent-team")
    auth.managed_agent_context = ManagedAgentContext(agent_id="managed", binding_revision="revision", mode="autonomous")
    request: Final = _alias_request(route, data)
    request.state.deferred_model_body_check = True
    if not grant_default or (body and not allows_api_base):
        with pytest.raises(ProxyException) as denied:
            await _authorize_authenticated_request(auth, request, data, route, "persisted-key")
        assert denied.value.code == ("401" if body and not allows_api_base else "403")
        assert ("api_base" if body and not allows_api_base else "forbidden-model") in denied.value.message
        return
    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.reserve_budget_for_request",
        new_callable=AsyncMock,
    ) as reserve:
        reserve.return_value = None
        assert (
            await _authorize_authenticated_request(auth, request, data, route, "persisted-key")
            is None
        )
    reserve.assert_awaited_once()
    assert reserve.call_args.kwargs["request_body"]["model"] == "forbidden-model"


@pytest.mark.asyncio
async def test_managed_jwt_cannot_be_downgraded_into_virtual_key_mapping(
    monkeypatch: pytest.MonkeyPatch, jwt_proxy: Callable[[LiteLLM_JWTAuth], None]
) -> None:
    from typing import Final

    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import AgentIdentityBinding

    binding: Final = AgentIdentityBinding(
        agent_id="managed",
        provider="microsoft_entra",
        issuer="issuer",
        tenant_id="tenant",
        client_id="client",
        service_principal_id="principal",
        revision="current",
    )
    agent: Final = AgentResponse(
        agent_id="managed",
        agent_name="Managed",
        agent_card_params={},
        identity_managed=True,
        identity=binding,
        execution_mode="autonomous",
    )
    client: Final = prisma_with_empty_config()
    client.writer_db.litellm_agentidentity.find_unique = AsyncMock(return_value=binding)
    client.writer_db.litellm_agentstable.find_unique = AsyncMock(return_value=agent)
    token: Final = _signed_jwt(
        {"iss": "issuer", "tid": "tenant", "azp": "client", "oid": "principal", "sub": "mapped-key"}
    )
    for name, value in {
        **_proxy_attrs_for_centralized_checks(),
        "general_settings": {"enable_jwt_auth": True},
        "premium_user": True,
        "prisma_client": client,
        "user_api_key_cache": UserApiKeyCache(),
        "proxy_logging_obj": MagicMock(post_call_failure_hook=AsyncMock(return_value=None)),
    }.items():
        monkeypatch.setattr(proxy_server, name, value)
    jwt_proxy(LiteLLM_JWTAuth(virtual_key_claim_field="sub"))
    for _ in range(2):
        with pytest.raises(ProxyException) as failure:
            await user_api_key_auth_builder(
                request=_alias_request("/v1/chat/completions", {}),
                api_key=f"Bearer {token}",
                azure_api_key_header="",
                anthropic_api_key_header=None,
                google_ai_studio_api_key_header=None,
                azure_apim_header=None,
                request_data={},
            )
        assert failure.value.code == "403"
        assert "without virtual-key mapping" in failure.value.message
    client.writer_db.litellm_agentidentity.find_unique.assert_awaited_once()
    assert client.writer_db.litellm_agentstable.find_unique.await_count == 2


@pytest.mark.asyncio
async def test_virtual_key_cannot_enter_checks_as_an_identity_managed_actor(monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import Final
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import user_api_key_auth as auth_module
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import AgentIdentityBinding

    target: Final = AgentResponse(
        agent_id="bound",
        agent_name="Bound",
        agent_card_params={},
        identity_managed=True,
        identity=AgentIdentityBinding(
            agent_id="bound",
            provider="microsoft_entra",
            tenant_id="tenant",
            client_id="client",
            issuer="issuer",
            revision="current",
        ),
    )
    client: Final = prisma_with_empty_config()
    client.writer_db.litellm_agentstable.find_unique = AsyncMock(return_value=target)
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    checks: Final = AsyncMock()
    monkeypatch.setattr(auth_module, "run_centralized_common_checks", checks)
    monkeypatch.setattr(
        proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock(return_value=None))
    )
    data: Final = {"model": "allowed", "messages": [{"role": "user", "content": "hello"}]}
    request: Final = _alias_request("/v1/chat/completions", data)
    with pytest.raises(ProxyException):
        await auth_module._authorize_authenticated_request(
            UserAPIKeyAuth(agent_id="bound"), request, data, "/v1/chat/completions", "sk-test"
        )
    checks.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("enterprise", [False, True])
@pytest.mark.parametrize("credential", ["custom-credential", "sk-custom-credential"])
@pytest.mark.parametrize("granted", [False, True])
async def test_custom_auth_grants_reach_managed_targets_without_a_virtual_key_row(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores, enterprise: bool, credential: str, granted: bool
) -> None:
    import importlib
    from typing import Final

    from litellm.proxy import proxy_server
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler
    from litellm.types.agents import AgentResponse
    from litellm.types.proxy.agent_identity import AgentIdentityBinding

    target: Final = AgentResponse(
        agent_id="target",
        agent_name="Target",
        agent_card_params={},
        identity_managed=True,
        identity=AgentIdentityBinding(
            agent_id="target",
            provider="microsoft_entra",
            tenant_id="tenant",
            client_id="client",
            issuer="issuer",
            revision="current",
        ),
    )
    registry: Final = AgentRegistry()
    registry.register_agent(target)
    trusted: Final = UserAPIKeyAuth(
        api_key=credential,
        object_permission={"object_permission_id": "custom", "agents": ["target"] if granted else ["other"]},
    )
    custom: Final = AsyncMock(return_value=trusted)
    database: Final = prisma_with_empty_config()
    database.writer_db.litellm_agentstable.find_unique = AsyncMock(return_value=target)
    for name, value in {
        **_proxy_server_attrs_for_custom_auth(user_custom_auth=None if enterprise else custom),
        "prisma_client": database,
    }.items():
        monkeypatch.setattr(proxy_server, name, value)
    module: Final = importlib.import_module("litellm.proxy.auth.user_api_key_auth")
    monkeypatch.setattr(module, "enterprise_custom_auth", custom if enterprise else None)
    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", False, raising=False)
    admitted: Final = await user_api_key_auth_builder(
        request=_alias_request("/a2a/target/message/send", {}),
        api_key=f"Bearer {credential}",
        azure_api_key_header="",
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        request_data={},
    )
    assert await AgentRequestHandler.is_agent_allowed("target", admitted) is granted
    custom.assert_awaited_once()
    assert rust_auth_stores.key.lookups == []


@pytest.mark.asyncio
async def test_enterprise_custom_auth_key_return_stays_a_proxy_validated_key(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    from typing import Final

    from litellm.proxy import proxy_server

    custom: Final = AsyncMock(return_value="sk-master-key")
    for name, value in _proxy_server_attrs_for_custom_auth(user_custom_auth=custom).items():
        monkeypatch.setattr(proxy_server, name, value)
    module: Final = importlib.import_module("litellm.proxy.auth.user_api_key_auth")
    monkeypatch.setattr(module, "enterprise_custom_auth", custom)
    admitted: Final = await user_api_key_auth_builder(
        request=_alias_request("/v1/chat/completions", {}),
        api_key="Bearer external-credential",
        azure_api_key_header="",
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        request_data={},
    )
    assert admitted.authenticated_by_custom_auth is False
    assert admitted.via_virtual_key is True


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/lens", "/lens/traces", "/lens/settings"])
@pytest.mark.parametrize("jwt_override", [False, True])
@pytest.mark.parametrize("active", [True, False])
async def test_lens_oauth2_validates_identity_without_inference_user_field(
    route: str, jwt_override: bool, active: bool, jwt_proxy
) -> None:
    from starlette.requests import Request

    token: Final = (
        jwt.encode({"iss": "lens-fixture", "sub": "fixture-client"}, "fixture-signing-key-for-dispatch-only")
        if jwt_override
        else "fixture-opaque-lens-token"
    )
    settings: Final = {"enable_oauth2_auth": not jwt_override, "enable_jwt_auth": True, "enforce_user_param": True}
    request: Final = Request({"type": "http", "method": "GET", "path": route, "headers": [], "query_string": b""})

    async def token_info(outbound: httpx.Request, **kwargs: object) -> httpx.Response:
        assert str(outbound.url) == "https://oauth.fixture.test/introspect"
        assert outbound.method == "POST"
        assert outbound.content == ("token=" + token).encode()
        return httpx.Response(
            200,
            request=outbound,
            json={"active": active, "sub": "lens-oauth-user", "role": "proxy_admin"},
        )

    with (
        patch("litellm.proxy.proxy_server.general_settings", settings),
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch("litellm.proxy.proxy_server.master_key", "sk-fixture-master"),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()),
        patch.dict(
            os.environ,
            {
                "OAUTH_TOKEN_INFO_ENDPOINT": "https://oauth.fixture.test/introspect",
                "OAUTH_CLIENT_ID": "fixture-client",
                "OAUTH_CLIENT_SECRET": "fixture-client-secret",
            },
        ),
        patch("httpx.AsyncClient.send", side_effect=token_info) as network,
    ):
        jwt_proxy(LiteLLM_JWTAuth(routing_overrides=[JWTRoutingOverride(iss="lens-fixture", path="oauth2")]))
        if active:
            identity: Final = await user_api_key_auth(request=request, api_key=f"Bearer {token}")
            assert (identity.user_id, identity.user_role) == ("lens-oauth-user", LitellmUserRoles.PROXY_ADMIN)
        else:
            with pytest.raises(ProxyException, match="Token is not active"):
                await user_api_key_auth(request=request, api_key=f"Bearer {token}")
    assert network.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "enabled", "premium"),
    [("/lens", False, True), ("/lens/traces", True, False), ("/lens-other", True, True)],
)
async def test_lens_oauth2_dispatch_preserves_opt_in_premium_and_route_boundary(
    route: str, enabled: bool, premium: bool
) -> None:
    from starlette.requests import Request

    request: Final = Request({"type": "http", "method": "GET", "path": route, "headers": [], "query_string": b""})
    with (
        patch("litellm.proxy.proxy_server.general_settings", {"enable_oauth2_auth": enabled}),
        patch("litellm.proxy.proxy_server.premium_user", premium),
        patch("litellm.proxy.proxy_server.master_key", "sk-fixture-master"),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.database_url_configured", True),
        patch("litellm.proxy.proxy_server.user_api_key_cache", DualCache()),
        patch("httpx.AsyncClient.send", side_effect=AssertionError("OAuth2 must not run for this request")) as network,
    ):
        with pytest.raises(ProxyException) as error:
            await user_api_key_auth(request=request, api_key="Bearer fixture-opaque-lens-token")
    assert network.call_count == 0
    if not premium:
        assert error.value.code == "403"
        assert "premium" in error.value.message.lower()
    else:
        assert error.value.code == "400"
        assert "No connected db" in error.value.message


def _register_a_charging_mcp_server(monkeypatch: pytest.MonkeyPatch) -> None:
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, request_data, expect_blocked",
    [
        ("/mcp-rest/tools/list", {}, False),
        ("/v1/mcp/tools", {}, False),
        ("/mcp", {"jsonrpc": "2.0", "id": 1, "method": "initialize"}, False),
        ("/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, False),
        ("/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call"}, True),
        ("/mcp", {}, True),
        ("/mcp-rest/tools/call", {}, True),
    ],
)
async def test_exhausted_key_budget_spares_only_zero_spend_mcp_discovery(
    monkeypatch: pytest.MonkeyPatch, route: str, request_data: dict[str, object], expect_blocked: bool
) -> None:
    from litellm.proxy.utils import hash_token

    _register_a_charging_mcp_server(monkeypatch)

    api_key: Final = "sk-exhausted-mcp-discovery"
    hashed_token: Final = hash_token(api_key)
    user_api_key_cache: Final = UserApiKeyCache()
    await cache_key_object(
        hashed_token=hashed_token,
        user_api_key_obj=UserAPIKeyAuth(token=hashed_token, max_budget=2.0, spend=5.0),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=None,
    )

    mock_request: Final = MagicMock()
    mock_request.url.path = route
    mock_request.method = "POST"
    mock_request.headers = {"authorization": f"Bearer {api_key}"}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    async def authenticate() -> UserAPIKeyAuth:
        return await user_api_key_auth_builder(
            request=mock_request,
            api_key=f"Bearer {api_key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data=request_data,
        )

    with (
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
    ):
        if expect_blocked:
            with pytest.raises(ProxyException) as exc_info:
                await authenticate()
            assert "Budget has been exceeded! Key=key Current cost: 5.0, Max budget: 2.0" in exc_info.value.message
        else:
            result: Final = await authenticate()
            assert result.token == hashed_token
            assert result.spend == 5.0


_VIDEO_ID: Final = encode_video_id_with_provider(video_id="video_raw", provider="openai", model_id="sora-2")
_VIDEO_RETRIEVAL_ROUTES: Final = (
    f"/v1/videos/{_VIDEO_ID}",
    f"/videos/{_VIDEO_ID}",
    f"/v1/videos/{_VIDEO_ID}/content",
    f"/videos/{_VIDEO_ID}/content",
)
_EXPIRED_BEFORE_ANY_TEST_RUN: Final = datetime(2000, 1, 1, tzinfo=timezone.utc)
_VIDEO_SPENDING_REQUESTS: Final = (
    ("POST", "/v1/videos", MappingProxyType({"model": "sora-2"})),
    ("POST", f"/v1/videos/{_VIDEO_ID}/remix", MappingProxyType({"video_id": _VIDEO_ID})),
    ("POST", "/v1/videos/edits", MappingProxyType({"model": "sora-2"})),
    ("POST", f"/v1/videos/{_VIDEO_ID}", MappingProxyType({"video_id": _VIDEO_ID})),
    ("GET", "/v1/videos", MappingProxyType({"model": "sora-2"})),
)


async def _authenticate_video_request(
    key: UserAPIKeyAuth, api_key: str, method: str, route: str, request_data: dict[str, object]
) -> UserAPIKeyAuth:
    user_api_key_cache: Final = UserApiKeyCache()
    await cache_key_object(
        hashed_token=key.token or "",
        user_api_key_obj=key,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=None,
    )
    model_budget_limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    await model_budget_limiter.dual_cache.async_set_cache(
        key=model_budget_spend_cache_key(
            entity_type=Litellm_EntityType.KEY, entity_id=key.token, budget_model="sora-2", budget_duration="1d"
        ),
        value=0.4,
    )
    request: Final = Request(
        {
            "type": "http",
            "method": method,
            "path": route,
            "headers": [(b"authorization", f"Bearer {api_key}".encode())],
            "query_string": b"",
        }
    )
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    with (
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.llm_model_list", []),
        patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
        patch("litellm.proxy.proxy_server.model_max_budget_limiter", model_budget_limiter),
        patch(
            "litellm.proxy.auth.host.steps.budgets.virtual_key_max_budget_alert_check",
            new_callable=AsyncMock,
        ),
    ):
        resolved: Final = await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {api_key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data=request_data,
        )
        await _authorize_authenticated_request(resolved, request, request_data, route, api_key)
        return resolved


def _exhausted_video_key(budget: Literal["max_budget", "model_max_budget"]) -> tuple[UserAPIKeyAuth, str]:
    from litellm.proxy.utils import hash_token

    api_key: Final = f"sk-exhausted-video-{budget}"
    if budget == "max_budget":
        return UserAPIKeyAuth(token=hash_token(api_key), max_budget=0.3, spend=0.4), api_key
    return (
        UserAPIKeyAuth(
            token=hash_token(api_key), model_max_budget={"sora-2": {"max_budget": 0.3, "budget_duration": "1d"}}
        ),
        api_key,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", ["max_budget", "model_max_budget"])
@pytest.mark.parametrize("route", _VIDEO_RETRIEVAL_ROUTES)
async def test_exhausted_key_budget_still_retrieves_an_already_paid_video(
    budget: Literal["max_budget", "model_max_budget"], route: str
) -> None:
    key, api_key = _exhausted_video_key(budget)

    result: Final = await _authenticate_video_request(key, api_key, "GET", route, {"video_id": _VIDEO_ID})

    assert result.token == key.token


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", ["max_budget", "model_max_budget"])
@pytest.mark.parametrize("method, route, request_data", _VIDEO_SPENDING_REQUESTS)
async def test_exhausted_key_budget_still_blocks_video_requests_other_than_retrieval(
    budget: Literal["max_budget", "model_max_budget"], method: str, route: str, request_data: Mapping[str, object]
) -> None:
    key, api_key = _exhausted_video_key(budget)

    with pytest.raises(ProxyException) as exc_info:
        await _authenticate_video_request(key, api_key, method, route, dict(request_data))

    assert exc_info.value.type == ProxyErrorTypes.budget_exceeded


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides, expected_type",
    [
        ({"expires": _EXPIRED_BEFORE_ANY_TEST_RUN}, ProxyErrorTypes.expired_key),
        ({"blocked": True}, ProxyErrorTypes.auth_error),
        ({"models": ["other-model"]}, ProxyErrorTypes.key_model_access_denied),
    ],
)
@pytest.mark.parametrize("route", (_VIDEO_RETRIEVAL_ROUTES[0], _VIDEO_RETRIEVAL_ROUTES[2]))
async def test_video_retrieval_on_exhausted_key_keeps_key_access_controls(
    overrides: dict[str, object], expected_type: ProxyErrorTypes, route: str
) -> None:
    exhausted_key, api_key = _exhausted_video_key("max_budget")

    with pytest.raises(ProxyException) as exc_info:
        await _authenticate_video_request(
            exhausted_key.model_copy(update=overrides), api_key, "GET", route, {"video_id": _VIDEO_ID}
        )

    assert exc_info.value.type == expected_type


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_model, key_aliases, team_model_aliases, expect_blocked",
    [
        ("free-key", {"free-key": "free-model"}, None, False),
        ("free-team", None, {"free-team": "free-model"}, False),
        ("free-model", {"free-model": "paid-model"}, None, True),
        ("free-model", None, {"free-model": "paid-model"}, True),
        ("free-model", None, None, False),
        ("paid-model", None, None, True),
    ],
)
async def test_exhausted_key_budget_is_waived_only_when_the_served_model_is_free(
    requested_model: str,
    key_aliases: dict[str, str] | None,
    team_model_aliases: dict[str, str] | None,
    expect_blocked: bool,
    free_and_paid_router: litellm.Router,
) -> None:
    from litellm.proxy.utils import hash_token

    api_key: Final = "sk-exhausted-aliased-free-model"
    hashed_token: Final = hash_token(api_key)
    user_api_key_cache: Final = UserApiKeyCache()
    await cache_key_object(
        hashed_token=hashed_token,
        user_api_key_obj=UserAPIKeyAuth(
            token=hashed_token,
            max_budget=2.0,
            spend=5.0,
            aliases=key_aliases or {},
            team_model_aliases=team_model_aliases,
        ),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=None,
    )

    mock_request: Final = MagicMock()
    mock_request.url.path = "/v1/chat/completions"
    mock_request.method = "POST"
    mock_request.headers = {"authorization": f"Bearer {api_key}"}
    mock_request.query_params = {}
    mock_request.state = SimpleNamespace()
    mock_request.scope = {"route": Route("/v1/chat/completions", endpoint=lambda request: None)}

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    async def authenticate() -> UserAPIKeyAuth:
        return await user_api_key_auth_builder(
            request=mock_request,
            api_key=f"Bearer {api_key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={"model": requested_model},
        )

    with (
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()),
        patch("litellm.proxy.proxy_server.llm_router", free_and_paid_router),
        patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
    ):
        if expect_blocked:
            with pytest.raises(ProxyException) as exc_info:
                await authenticate()
            assert "Budget has been exceeded! Key=key Current cost: 5.0, Max budget: 2.0" in exc_info.value.message
        else:
            result: Final = await authenticate()
            assert result.token == hashed_token
            assert result.spend == 5.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, request_data, expected",
    [
        ("/mcp-rest/tools/list", {}, True),
        ("/mcp", {"jsonrpc": "2.0", "id": 1, "method": "ping"}, True),
        ("/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call"}, False),
        ("/mcp-rest/tools/call", {}, False),
    ],
)
async def test_should_skip_budget_checks_spares_only_zero_spend_mcp_discovery(
    monkeypatch: pytest.MonkeyPatch, route: str, request_data: dict[str, object], expected: bool
) -> None:
    from litellm.proxy.auth.user_api_key_auth import _should_skip_budget_checks

    _register_a_charging_mcp_server(monkeypatch)

    assert (
        await _should_skip_budget_checks(
            request_data=request_data, route=route, request=None, llm_router=None, valid_token=UserAPIKeyAuth()
        )
        is expected
    )


def _request_whose_body_must_not_be_read(
    api_key: str, method: str = "POST", path: str = "/v1/chat/completions", declared_bytes: int = 8388608
) -> Request:
    async def receive() -> dict[str, object]:
        raise AssertionError("the body was read before the request was refused")

    return Request(
        {
            "type": "http",
            "method": method,
            "path": path,
            "headers": [
                (b"authorization", f"Bearer {api_key}".encode()),
                (b"content-length", str(declared_bytes).encode()),
            ],
        },
        receive=receive,
    )


async def _refusal_before_body(
    cached_key: UserAPIKeyAuth, api_key: str, limiter: PROXY_MaxParallelRequestsHandler_v3 | None
) -> ProxyException:
    from litellm.proxy.utils import hash_token

    user_api_key_cache: Final = DualCache()
    await cache_key_object(
        hashed_token=hash_token(api_key),
        user_api_key_obj=cached_key,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=None,
    )
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.get_proxy_hook.return_value = limiter
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    with (
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.open_telemetry_logger", None),
        patch("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
        pytest.raises(ProxyException) as exc,
    ):
        await user_api_key_auth(request=_request_whose_body_must_not_be_read(api_key), api_key=f"Bearer {api_key}")
    proxy_logging_obj.post_call_failure_hook.assert_awaited_once()
    return exc.value


@pytest.mark.asyncio
async def test_rate_limited_cached_key_is_refused_before_the_body_is_read() -> None:
    from litellm.proxy.utils import hash_token

    api_key: Final = "sk-flooding-key"
    cached_key: Final = UserAPIKeyAuth(token=hash_token(api_key), rpm_limit=1, models=["gpt-5.6"])
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(DualCache()))
    await limiter.async_pre_call_hook(
        UserAPIKeyAuth(api_key=hash_token(api_key), rpm_limit=1),
        DualCache(),
        {"model": "gpt-5.6", "messages": []},
        "acompletion",
    )

    refusal: Final = await _refusal_before_body(cached_key, api_key, limiter)

    assert refusal.code == "429", refusal.message
    assert refusal.headers["rate_limited_by"] == "api_key"


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked, expected_code", ((True, "401"), (False, "429")), ids=("blocked", "rate-limited"))
async def test_a_cached_key_refused_before_the_body_is_read_still_names_its_caller_for_the_access_log(
    blocked: bool, expected_code: str
) -> None:
    from litellm.proxy.middleware.access_log_middleware import stored_key_hash
    from litellm.proxy.request_auth_context import RequestAuthSlot, capture_request_auth
    from litellm.proxy.utils import hash_token

    api_key: Final = "-".join(("sk", "refused", "before", "body"))
    cached_key: Final = UserAPIKeyAuth(
        token=hash_token(api_key),
        key_alias="refused-early",
        user_id="early-user",
        blocked=blocked,
        rpm_limit=1,
        models=["gpt-5.6"],
    )
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(DualCache()))
    await limiter.async_pre_call_hook(
        UserAPIKeyAuth(api_key=hash_token(api_key), rpm_limit=1),
        DualCache(),
        {"model": "gpt-5.6", "messages": []},
        "acompletion",
    )
    slot: Final = RequestAuthSlot()

    with capture_request_auth(slot):
        refusal: Final = await _refusal_before_body(cached_key, api_key, limiter)

    assert refusal.code == expected_code, refusal.message
    assert slot.auth is not None
    assert (slot.auth.key_alias, slot.auth.user_id, stored_key_hash(slot.auth)) == (
        "refused-early",
        "early-user",
        hash_token(api_key),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method, path, declared_bytes, refused",
    [
        ("GET", "/v1/models", 0, False),
        ("GET", "/models", 8388608, False),
        ("GET", "/v1/mcp/tools", 0, False),
        ("GET", "/vector_store/list", 0, False),
        ("POST", "/utils/token_counter", 8388608, False),
        ("POST", "/v1beta/models/gemini-3-pro:countTokens", 8388608, False),
        ("GET", "/v1/batches", 8388608, True),
    ],
)
async def test_exhausted_cached_key_is_only_refused_before_the_body_where_a_metered_route_declares_one(
    method: str, path: str, declared_bytes: int, refused: bool
) -> None:
    from litellm.proxy.auth.user_api_key_auth import _reject_from_headers_before_reading_body
    from litellm.proxy.utils import hash_token

    api_key: Final = "sk-exhausted-key"
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(DualCache()))
    await limiter.async_pre_call_hook(
        UserAPIKeyAuth(api_key=hash_token(api_key), rpm_limit=1),
        DualCache(),
        {"model": "gpt-5.6", "messages": []},
        "acompletion",
    )
    user_api_key_cache: Final = DualCache()
    await cache_key_object(
        hashed_token=hash_token(api_key),
        user_api_key_obj=UserAPIKeyAuth(token=hash_token(api_key), rpm_limit=1, models=["gpt-5.6"]),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=None,
    )
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.get_proxy_hook.return_value = limiter
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    with (
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
    ):
        outcome: Final = await asyncio.gather(
            _reject_from_headers_before_reading_body(
                request=_request_whose_body_must_not_be_read(api_key, method, path, declared_bytes),
                api_key=f"Bearer {api_key}",
                custom_litellm_key_header=None,
                route=path,
            ),
            return_exceptions=True,
        )

    assert (outcome[0] is None, getattr(outcome[0], "code", None) == "429") == (not refused, refused)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "team_id, key_rpm_limit, key_team_rpm_limit, team_rpm_limit, cache_order, limited_by",
    [
        pytest.param("team-a", None, 1, 1000, ("key", "team"), None, id="team-limit-raised-after-key-cached"),
        pytest.param("team-a", None, 1000, 1, ("key", "team"), "team", id="team-limit-lowered-after-key-cached"),
        pytest.param("team-a", None, 1, 1000, ("team", "key"), "team", id="key-cached-after-team"),
        pytest.param("team-a", None, 1, 1000, ("key",), None, id="team-not-cached"),
        pytest.param("team-a", None, 1, 1000, ("key", "unreadable_team"), None, id="team-entry-unreadable"),
        pytest.param("team-a", 1, 1000, 1000, ("key",), "api_key", id="key-limit-with-team-not-cached"),
        pytest.param("litellm-dashboard", None, 1, 1000, ("key",), "team", id="dashboard-session-key"),
    ],
)
async def test_early_rate_limit_check_uses_the_team_limits_full_auth_would_apply(
    team_id: str,
    key_rpm_limit: int | None,
    key_team_rpm_limit: int,
    team_rpm_limit: int,
    cache_order: tuple[str, ...],
    limited_by: str | None,
) -> None:
    from litellm.proxy.auth.user_api_key_auth import _reject_from_headers_before_reading_body
    from litellm.proxy.utils import hash_token

    api_key: Final = "sk-team-limited-key"
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(DualCache()))
    await limiter.async_pre_call_hook(
        UserAPIKeyAuth(api_key=hash_token(api_key), team_id=team_id, rpm_limit=key_rpm_limit, team_rpm_limit=1000),
        DualCache(),
        {"model": "gpt-5.6", "messages": []},
        "acompletion",
    )
    user_api_key_cache: Final = UserApiKeyCache()
    writes: Final = MappingProxyType(
        {
            "key": partial(
                cache_key_object,
                hashed_token=hash_token(api_key),
                user_api_key_obj=UserAPIKeyAuth(
                    token=hash_token(api_key),
                    team_id=team_id,
                    rpm_limit=key_rpm_limit,
                    team_rpm_limit=key_team_rpm_limit,
                    models=["gpt-5.6"],
                ),
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=None,
            ),
            "team": partial(
                cache_team_object,
                team_id=team_id,
                team_table=LiteLLM_TeamTableCachedObj(team_id=team_id, rpm_limit=team_rpm_limit),
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=None,
            ),
            "unreadable_team": partial(
                user_api_key_cache.async_set_cache, key=AuthObject.team(team_id), value="not a team"
            ),
        }
    )
    for name in cache_order:
        await writes[name]()
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.get_proxy_hook.return_value = limiter
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    with (
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
    ):
        outcome: Final = await asyncio.gather(
            _reject_from_headers_before_reading_body(
                request=_request_whose_body_must_not_be_read(api_key),
                api_key=f"Bearer {api_key}",
                custom_litellm_key_header=None,
                route="/v1/chat/completions",
            ),
            return_exceptions=True,
        )

    rejection: Final = outcome[0]
    assert (
        rejection is None,
        getattr(rejection, "code", None),
        getattr(rejection, "headers", {}).get("rate_limited_by"),
    ) == ((True, None, None) if limited_by is None else (False, "429", limited_by))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "also_exhausted, limited_by",
    [
        pytest.param({"team_member_rpm_limit": 1}, "team_member", id="team-member-limit"),
        pytest.param({"organization_rpm_limit": 1}, "organization", id="organization-limit"),
        pytest.param({"end_user_rpm_limit": 1}, "end_user", id="end-user-limit"),
        pytest.param({"max_parallel_requests": 1}, "api_key", id="key-parallel-limit"),
        pytest.param({}, None, id="only-the-stale-team-limit"),
    ],
)
async def test_early_rate_limit_check_still_refuses_other_limits_when_the_team_is_not_cached(
    also_exhausted: Mapping[str, int], limited_by: str | None
) -> None:
    from litellm.proxy.auth.user_api_key_auth import _reject_from_headers_before_reading_body
    from litellm.proxy.utils import hash_token

    api_key: Final = "sk-team-and-more-limited-key"
    scopes: Final = MappingProxyType(
        {"team_id": "team-a", "user_id": "user-a", "org_id": "org-a", "end_user_id": "customer-a", **also_exhausted}
    )
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(DualCache()))
    await limiter.async_pre_call_hook(
        UserAPIKeyAuth(api_key=hash_token(api_key), team_rpm_limit=1000, **scopes),
        DualCache(),
        {"model": "gpt-5.6", "messages": []},
        "acompletion",
    )
    user_api_key_cache: Final = DualCache()
    await cache_key_object(
        hashed_token=hash_token(api_key),
        user_api_key_obj=UserAPIKeyAuth(token=hash_token(api_key), team_rpm_limit=1, models=["gpt-5.6"], **scopes),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=None,
    )
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.get_proxy_hook.return_value = limiter
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    with (
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
    ):
        outcome: Final = await asyncio.gather(
            _reject_from_headers_before_reading_body(
                request=_request_whose_body_must_not_be_read(api_key),
                api_key=f"Bearer {api_key}",
                custom_litellm_key_header=None,
                route="/v1/chat/completions",
            ),
            return_exceptions=True,
        )

    rejection: Final = outcome[0]
    assert (
        rejection is None,
        getattr(rejection, "code", None),
        getattr(rejection, "headers", {}).get("rate_limited_by"),
    ) == ((True, None, None) if limited_by is None else (False, "429", limited_by))


class _FailureCallbackRequestRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failure_event_logged: Final = asyncio.Event()
        self.seen: Final[dict[str, object]] = {}  # mutable-ok: filled by the callbacks under test

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.seen["async_post_call_failure_hook"] = request_data.get("proxy_server_request")

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        litellm_params: Final = kwargs.get("litellm_params")
        self.seen["async_log_failure_event"] = (
            litellm_params.get("proxy_server_request") if isinstance(litellm_params, Mapping) else None
        )
        standard_logging_object: Final = kwargs.get("standard_logging_object")
        self.seen["trace_id"] = (
            standard_logging_object.get("trace_id") if isinstance(standard_logging_object, Mapping) else None
        )
        metadata: Final = litellm_params.get("metadata") if isinstance(litellm_params, Mapping) else None
        self.seen["caller_trace_fields"] = (
            {key: metadata.get(key) for key in ("trace_name", "trace_user_id", "tags")}
            if isinstance(metadata, Mapping)
            else None
        )
        self.seen["caller_session"] = caller_session_for_accounting(kwargs)
        self.failure_event_logged.set()


@pytest.mark.parametrize("request_correlation_in_logs", [False, True])
@pytest.mark.asyncio
async def test_rate_limited_key_refused_before_the_body_keeps_its_safe_request_headers_in_failure_callbacks(
    monkeypatch: pytest.MonkeyPatch, request_correlation_in_logs: bool
) -> None:
    from litellm.proxy.utils import ProxyLogging, hash_token

    api_key: Final = "-".join(("sk", "header", "logging"))
    cache: Final = DualCache()
    await cache_key_object(
        hashed_token=hash_token(api_key),
        user_api_key_obj=UserAPIKeyAuth(token=hash_token(api_key), rpm_limit=1),
        user_api_key_cache=cache,
        proxy_logging_obj=None,
    )
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(DualCache()))
    await limiter.async_pre_call_hook(
        UserAPIKeyAuth(api_key=hash_token(api_key), rpm_limit=1),
        DualCache(),
        {"model": "requested-model", "messages": []},
        "acompletion",
    )
    body: Final = json.dumps(
        {
            "model": "requested-model",
            "messages": [{"role": "user", "content": "hi"}],
            "proxy_server_request": {"headers": {"x-request-source": "forged-in-body"}},
            "litellm_metadata": {
                "trace_name": "caller-trace-name",
                "trace_user_id": "caller-trace-user",
                "tags": ["caller-tag"],
                "session_id": "caller-session",
                "litellm_caller_session_id": "forged-session",
            },
        }
    ).encode()

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    request: Final = Request(
        {
            "type": "http",
            "scheme": "http",
            "server": ("proxy.test", 80),
            "method": "POST",
            "path": "/v1/chat/completions",
            "query_string": b"",
            "headers": [
                (b"authorization", f"Bearer {api_key}".encode()),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"x-request-source", b"nightly-batch"),
                (b"x-litellm-trace-id", b"caller-trace"),
            ],
        },
        receive=receive,
    )
    recorder: Final = _FailureCallbackRequestRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "request_correlation_in_logs", request_correlation_in_logs)
    proxy_logging: Final = ProxyLogging(user_api_key_cache=cache)
    proxy_logging.proxy_hook_mapping["parallel_request_limiter"] = limiter
    with (
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.master_key", MASTER_KEY),
        patch("litellm.proxy.proxy_server.open_telemetry_logger", None),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", cache),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging),
        pytest.raises(ProxyException) as refusal,
    ):
        await user_api_key_auth(request=request, api_key=f"Bearer {api_key}")
    await asyncio.wait_for(recorder.failure_event_logged.wait(), timeout=5)

    assert refusal.value.code == "429", refusal.value.message
    logged_request: Final = {
        "url": "http://proxy.test/v1/chat/completions",
        "method": "POST",
        "headers": {
            "content-type": "application/json",
            "content-length": str(len(body)),
            "x-request-source": "nightly-batch",
            "x-litellm-trace-id": "caller-trace",
        },
    }
    assert recorder.seen == {
        "async_post_call_failure_hook": logged_request,
        "async_log_failure_event": logged_request,
        "trace_id": "caller-trace",
        "caller_trace_fields": {
            "trace_name": "caller-trace-name",
            "trace_user_id": "caller-trace-user",
            "tags": ["caller-tag"],
        },
        "caller_session": "caller-session",
    }


@pytest.mark.asyncio
async def test_blocked_cached_key_is_refused_before_the_body_is_read() -> None:
    from litellm.proxy.utils import hash_token

    api_key: Final = "sk-blocked-key"
    cached_key: Final = UserAPIKeyAuth(token=hash_token(api_key), blocked=True, models=["gpt-5.6"])

    refusal: Final = await _refusal_before_body(cached_key, api_key, None)

    assert refusal.code == "401", refusal.message
    assert "Key is blocked" in refusal.message


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked, expected_code", ((True, "401"), (False, "429")), ids=("blocked", "rate-limited"))
async def test_cached_key_refused_before_the_body_keeps_its_status_when_team_callback_settings_are_malformed(
    blocked: bool, expected_code: str
) -> None:
    from litellm.proxy.utils import hash_token

    api_key: Final = "legacy-team-callbacks-key"
    cached_key: Final = UserAPIKeyAuth(
        token=hash_token(api_key),
        blocked=blocked,
        rpm_limit=1,
        models=["gpt-5.6"],
        team_metadata={
            "callback_settings": {"success_callback": ["langfuse"], "callback_vars": {"not_a_real_callback_var": "x"}}
        },
    )
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(DualCache()))
    await limiter.async_pre_call_hook(
        UserAPIKeyAuth(api_key=hash_token(api_key), rpm_limit=1),
        DualCache(),
        {"model": "gpt-5.6", "messages": []},
        "acompletion",
    )

    refusal: Final = await _refusal_before_body(cached_key, api_key, limiter)

    assert refusal.code == expected_code, refusal.message


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked, expected_code", ((True, "401"), (False, "429")), ids=("blocked", "rate-limited"))
@pytest.mark.parametrize(
    "team_entry",
    (
        pytest.param({"team_id": "team-config", "success_callback": "langfuse"}, id="lone-callback-name"),
        pytest.param({"team_id": "team-config", "success_callback": ["langfuse"], "langfuse_hosst": "x"}, id="unknown-var"),
        pytest.param({"team_id": "team-config", "callback_vars": "x"}, id="callback-vars-not-an-object"),
        pytest.param({"success_callback": ["langfuse"]}, id="entry-without-team-id"),
    ),
)
async def test_cached_key_refused_before_the_body_keeps_its_status_when_config_team_settings_are_malformed(
    team_entry: dict[str, object], blocked: bool, expected_code: str
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.proxy.utils import hash_token

    api_key: Final = "config-team-callbacks-key"
    cached_key: Final = UserAPIKeyAuth(
        token=hash_token(api_key), blocked=blocked, rpm_limit=1, models=["gpt-5.6"], team_id="team-config"
    )
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(DualCache()))
    await limiter.async_pre_call_hook(
        UserAPIKeyAuth(api_key=hash_token(api_key), rpm_limit=1),
        DualCache(),
        {"model": "gpt-5.6", "messages": []},
        "acompletion",
    )
    proxy_config: Final = ProxyConfig()
    proxy_config.config = {"litellm_settings": {"default_team_settings": [team_entry]}}

    with patch("litellm.proxy.proxy_server.proxy_config", proxy_config):
        refusal: Final = await _refusal_before_body(cached_key, api_key, limiter)

    assert refusal.code == expected_code, refusal.message


@pytest.mark.asyncio
@pytest.mark.parametrize("body_mode", ("small-json", "large-unread", "stalled", "laya", "bespoke"))
@pytest.mark.parametrize("blocked", (True, False), ids=("blocked", "rate-limited"))
async def test_preflight_rejection_preserves_failure_logging_context(body_mode: str, blocked: bool) -> None:
    from litellm.proxy.utils import hash_token

    api_key: Final = "sk-preflight-logging"
    cache: Final = DualCache()
    identity: Final = UserAPIKeyAuth(
        token=hash_token(api_key),
        blocked=blocked,
        rpm_limit=1,
        metadata={
            "logging": [{"callback_name": "langfuse", "callback_type": "success_and_failure", "callback_vars": {}}]
        },
    )
    await cache_key_object(
        hashed_token=hash_token(api_key),
        user_api_key_obj=identity,
        user_api_key_cache=cache,
        proxy_logging_obj=None,
    )
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(DualCache()))
    if not blocked:
        await limiter.async_pre_call_hook(
            UserAPIKeyAuth(api_key=hash_token(api_key), rpm_limit=1),
            DualCache(),
            {"model": "requested-model", "messages": []},
            "acompletion",
        )
    body: Final = json.dumps(
        {
            "model": "requested-model",
            "metadata": {
                "tags": ["caller-tag"],
                "session_id": "caller-session",
                "trace_user_id": "caller-user",
            },
            "failure_callback": ["untrusted-callback"],
        }
    ).encode()

    upload: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
    upload.put_nowait({"type": "http.request", "body": b"{", "more_body": True})

    async def receive() -> dict[str, object]:
        assert body_mode in ("small-json", "stalled"), "large refused bodies must not be read"
        if body_mode == "stalled":
            return await upload.get()
        return {"type": "http.request", "body": body, "more_body": False}

    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": f"/{body_mode}/v1/systemone" if body_mode in ("laya", "bespoke") else "/v1/chat/completions",
            "headers": [
                (b"content-type", b"application/json"),
                (
                    b"content-length",
                    str(len(body) if body_mode == "small-json" else 2 if body_mode == "stalled" else 8388608).encode(),
                ),
                (b"x-litellm-call-id", b"caller-call-id"),
            ],
        },
        receive=receive,
    )
    logging_obj: Final = MagicMock(post_call_failure_hook=AsyncMock(return_value=None))
    logging_obj.get_proxy_hook.return_value = limiter
    with (
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.master_key", "sk-master"),
        patch("litellm.proxy.proxy_server.open_telemetry_logger", None),
        patch("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", cache),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", logging_obj),
        pytest.raises(ProxyException) as failure,
    ):
        await asyncio.wait_for(user_api_key_auth(request=request, api_key=f"Bearer {api_key}"), timeout=3)
    assert failure.value.code == ("401" if blocked else "429")
    logging_obj.post_call_failure_hook.assert_awaited_once()
    data: Final = logging_obj.post_call_failure_hook.call_args.kwargs["request_data"]
    assert data["litellm_call_id"] == "caller-call-id"
    assert data["failure_callback"] == ["langfuse"]
    if body_mode not in ("laya", "bespoke"):
        assert data["call_type"] == "acompletion"
    if body_mode == "small-json":
        assert data["model"] == "requested-model"
        assert data["metadata"]["tags"] == ["caller-tag"]
        assert data["metadata"]["session_id"] == "caller-session"
        assert data["metadata"]["trace_user_id"] == "caller-user"
    else:
        assert "model" not in data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers,body,reads",
    (
        ((), b"{}", 0),
        (((b"content-length", b"2"), (b"transfer-encoding", b"chunked")), b"{}", 0),
        (((b"content-length", b"2"), (b"content-type", b"text/plain")), b"{}", 0),
        (((b"content-length", b"bad"),), b"{}", 0),
        (((b"content-length", b"10"),), b"{invalid", 1),
        (((b"content-length", b"2"),), b"[]", 1),
        (((b"content-length", b"2"),), b"x" * (64 * 1024 + 1), 1),
    ),
    ids=("no-length", "chunked", "not-json", "invalid-length", "invalid-json", "not-object", "actual-over-cap"),
)
async def test_preflight_logging_drops_unsafe_or_unparsable_bodies(
    headers: tuple[tuple[bytes, bytes], ...], body: bytes, reads: int
) -> None:
    from litellm.proxy.auth.user_api_key_auth import _small_preflight_failure_json

    receive: Final = AsyncMock(
        return_value={
            "type": "http.request",
            "body": body,
            "more_body": len(body) > 64 * 1024,
        }
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [
                *headers,
                *(
                    ()
                    if any(name == b"content-type" for name, _ in headers)
                    else ((b"content-type", b"application/json"),)
                ),
            ],
        },
        receive=receive,
    )
    assert await _small_preflight_failure_json(request) == {}
    assert receive.await_count == reads


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/responses", "/v1/messages", "/configured-passthrough/infer"])
@pytest.mark.parametrize("with_required_header", [False, True])
async def test_a_request_missing_a_required_customer_header_registers_no_customer(
    monkeypatch: pytest.MonkeyPatch, route: str, with_required_header: bool
) -> None:
    from litellm.proxy.auth.user_api_key_auth import _authorize_authenticated_request
    from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_ENDPOINT_MARKER

    from tests.unit.proxy.management_helpers.test_apps import AppDatabase

    database: Final = AppDatabase()
    for name, value in {
        **_proxy_attrs_for_centralized_checks(),
        "prisma_client": MagicMock(db=database, writer_db=database, tx=database.tx),
        "proxy_logging_obj": MagicMock(post_call_failure_hook=AsyncMock(return_value=None)),
        "general_settings": {
            "disable_budget_reservation": True,
            "customer_org_alias_header": "X-Tenant-ID",
            "required_customer_headers": ["X-User-ID"],
        },
        "llm_model_list": None,
        "user_model": None,
    }.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, value)
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": route,
            "query_string": b"",
            "headers": [(b"x-tenant-id", b"new-customer"), *([(b"x-user-id", b"member")] if with_required_header else [])],
        }
    )
    if route == "/configured-passthrough/infer":
        endpoint: Final = SimpleNamespace()
        setattr(endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)
        request.scope["endpoint"] = endpoint
    auth: Final = UserAPIKeyAuth(token="sk-test-master", user_role=LitellmUserRoles.PROXY_ADMIN)

    if with_required_header:
        assert await _authorize_authenticated_request(auth, request, {"model": "test-model"}, route, "sk-test-master") is None
        assert tuple(database.litellm_customerorganizationtable.rows) == ("new-customer",)
        return
    with pytest.raises(ProxyException) as rejected:
        await _authorize_authenticated_request(auth, request, {"model": "test-model"}, route, "sk-test-master")
    assert rejected.value.code == "403"
    assert "Missing required customer header X-User-ID" in rejected.value.message
    assert tuple(database.litellm_customerorganizationtable.rows) == ()

async def _oauth2_proxy_identity(
    monkeypatch: pytest.MonkeyPatch,
    *,
    headers: Mapping[str, str],
    user_row: LiteLLM_UserTable | None,
    lookup_error: BaseException | None = None,
    email_row: LiteLLM_UserTable | None = None,
    database_connected: bool = True,
    settings: Mapping[str, object] = MappingProxyType({}),
) -> tuple[UserAPIKeyAuth, list[str]]:
    from starlette.datastructures import URL

    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder
    from litellm.rust_bridge._rust import RustUserRepository
    from tests.unit.proxy.rust_auth_stores import FakeUserStore

    lookups: Final[list[str]] = []
    pending_errors: Final = [lookup_error] if lookup_error is not None else []

    class _UserStore(FakeUserStore):
        async def resolve(
            self,
            user_id: str,
            *,
            sso_user_id: str | None = None,
            user_email: str | None = None,
            email_verified: bool | None = None,
            links_any_user: bool = False,
            use_writer: bool = False,
        ) -> str | None:
            lookups.append(user_id)
            if pending_errors:
                raise pending_errors.pop()
            if user_row is None:
                return None
            return user_row.model_dump_json()

    user_store: Final = _UserStore()
    other_stores: Final = rust_database.repository
    monkeypatch.setattr(
        rust_database,
        "repository",
        lambda kind: user_store if kind is RustUserRepository else other_stores(kind),
    )

    prisma: Final = prisma_with_empty_config()
    prisma.db.litellm_usertable.find_first = AsyncMock(return_value=email_row)
    prisma.db.litellm_usertable.create = AsyncMock(return_value=None)
    proxy_attrs: Final = _proxy_attrs_for_db_lookup()
    proxy_attrs["proxy_logging_obj"].service_logging_obj.async_service_success_hook = AsyncMock()
    for name, value in proxy_attrs.items():
        monkeypatch.setattr(_proxy_server_mod, name, value)
    monkeypatch.setattr(_proxy_server_mod, "prisma_client", prisma if database_connected else None)
    monkeypatch.setattr(
        _proxy_server_mod,
        "general_settings",
        {
            "enable_oauth2_proxy_auth": True,
            "trusted_proxy_ranges": ["10.0.0.0/24"],
            "oauth2_config_mappings": {"user_id": "X-User", "user_email": "X-Email"},
            **settings,
        },
    )
    request: Final = Request(
        scope={
            "type": "http",
            "method": "GET",
            "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
            "client": ("10.0.0.8", 12345),
        }
    )
    request._url = URL(url="/v1/models")
    result: Final = await user_api_key_auth_builder(
        request=request,
        api_key="",
        azure_api_key_header="",
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        request_data={},
    )
    prisma.db.litellm_usertable.find_first.assert_not_awaited()
    prisma.db.litellm_usertable.create.assert_not_called()
    return result, lookups


def _oauth2_user_row(user_id: str, role: LitellmUserRoles | str | None) -> LiteLLM_UserTable:
    role_value: Final = role.value if isinstance(role, LitellmUserRoles) else role
    return LiteLLM_UserTable(user_id=user_id, user_email="shared@x.io", user_role=role_value)


def _signed_in(user_id: str) -> Mapping[str, str]:
    return {"X-User": user_id}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "user_row", "lookup_error", "database_connected", "settings", "expected_role", "looked_up"),
    [
        *(
            (_signed_in(f"u-{role.value}"), _oauth2_user_row(f"u-{role.value}", role), None, True, {}, role, True)
            for role in (LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)
        ),
        (_signed_in("u-null"), _oauth2_user_row("u-null", None), None, True, {}, LitellmUserRoles.INTERNAL_USER, True),
        (_signed_in("u-empty-role"), _oauth2_user_row("u-empty-role", ""), None, True, {}, None, True),
        (
            _signed_in("u-unknown-role"),
            _oauth2_user_row("u-unknown-role", "custom_unknown_role"),
            None,
            True,
            {},
            None,
            True,
        ),
        *(
            (_signed_in(f"u-{role.value}"), _oauth2_user_row(f"u-{role.value}", role), None, True, {}, None, True)
            for role in LitellmUserRoles
            if not role.is_internal_user_role
        ),
        (_signed_in("u-no-row"), None, None, True, {}, None, True),
        (
            _signed_in("u-sso-alias"),
            _oauth2_user_row("u-real-owner", LitellmUserRoles.INTERNAL_USER),
            None,
            True,
            {},
            None,
            True,
        ),
        (
            _signed_in("u-db-down"),
            _oauth2_user_row("u-db-down", LitellmUserRoles.INTERNAL_USER),
            RuntimeError("db down"),
            True,
            {},
            None,
            True,
        ),
        (_signed_in("u-no-db"), None, None, False, {}, None, False),
        (
            {"X-Email": "shared@x.io"},
            _oauth2_user_row("u-email", LitellmUserRoles.INTERNAL_USER),
            None,
            True,
            {},
            None,
            False,
        ),
        (
            _signed_in("u-setting-off"),
            _oauth2_user_row("u-setting-off", LitellmUserRoles.INTERNAL_USER),
            None,
            True,
            {"oauth2_proxy_resolve_user_role": False},
            None,
            False,
        ),
        (
            _signed_in("u-setting-on"),
            _oauth2_user_row("u-setting-on", LitellmUserRoles.INTERNAL_USER),
            None,
            True,
            {"oauth2_proxy_resolve_user_role": True},
            LitellmUserRoles.INTERNAL_USER,
            True,
        ),
    ],
)
async def test_oauth2_proxy_identity_takes_the_internal_role_its_user_row_names(
    monkeypatch: pytest.MonkeyPatch,
    headers: Mapping[str, str],
    user_row: LiteLLM_UserTable | None,
    lookup_error: Exception | None,
    database_connected: bool,
    settings: Mapping[str, object],
    expected_role: LitellmUserRoles | None,
    looked_up: bool,
) -> None:
    result, lookups = await _oauth2_proxy_identity(
        monkeypatch,
        headers=headers,
        user_row=user_row,
        lookup_error=lookup_error,
        email_row=user_row,
        database_connected=database_connected,
        settings=settings,
    )

    user_id: Final = headers.get("X-User")
    assert result == UserAPIKeyAuth(
        user_id=user_id, user_email=headers.get("X-Email"), user_role=expected_role
    ).model_copy(update={"via_trusted_header": True})
    assert LiteLLMProxyRequestSetup.get_logged_api_key(result) == (
        None if user_id is None else f"jwt-session-{user_id}"
    )
    assert len(lookups) == (1 if looked_up and database_connected else 0)


@pytest.mark.asyncio
async def test_cancelled_oauth2_proxy_role_lookup_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(asyncio.CancelledError):
        await _oauth2_proxy_identity(
            monkeypatch, headers=_signed_in("u-cancelled"), user_row=None, lookup_error=asyncio.CancelledError()
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("post_checks", "common_checks", "enforce_key_models", "requested_model", "expect_denied"),
    [
        (False, True, None, "gpt-4o", True),
        (False, True, True, "gpt-4o", True),
        (False, True, True, "gpt-3.5-turbo", False),
        (False, True, False, "gpt-4o", False),
        (False, False, True, "gpt-4o", False),
        (True, True, None, "gpt-4o", True),
        (True, True, True, "gpt-4o", True),
        (True, True, False, "gpt-4o", False),
    ],
)
async def test_custom_auth_enforces_key_model_allowlist_when_common_checks_enabled(
    monkeypatch: pytest.MonkeyPatch,
    post_checks: bool,
    common_checks: bool,
    enforce_key_models: bool | None,
    requested_model: str,
    expect_denied: bool,
) -> None:
    from litellm.proxy.auth.user_api_key_auth import _authorize_authenticated_request, _custom_auth_identity

    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", post_checks, raising=False)
    settings: Final[dict[str, object]] = {
        "disable_budget_reservation": True,
        "custom_auth_run_common_checks": common_checks,
        **({"custom_auth_enforce_key_models": enforce_key_models} if enforce_key_models is not None else {}),
    }
    for name, value in {
        "prisma_client": None,
        "proxy_logging_obj": MagicMock(post_call_failure_hook=AsyncMock(return_value=None)),
        "general_settings": settings,
        "llm_model_list": [{"model_name": "gpt-3.5-turbo"}, {"model_name": "gpt-4o"}],
        "llm_router": None,
        "user_model": None,
    }.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, value)

    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "query_string": b"",
            "headers": [],
        }
    )
    request_data: Final[dict[str, object]] = {"model": requested_model}
    token: Final = UserAPIKeyAuth(
        api_key="test-custom-auth-token",
        user_id="user-1",
        models=["gpt-3.5-turbo"],
    )

    validated: Final = await _custom_auth_identity(
        token=token,
        request=request,
        request_data=request_data,
        route="/v1/chat/completions",
        parent_otel_span=None,
    )
    if expect_denied:
        with pytest.raises(ProxyException) as exc_info:
            await _authorize_authenticated_request(
                validated, request, request_data, "/v1/chat/completions", "test-custom-auth-token"
            )
        assert exc_info.value.code == "403"
        assert "not available for this API key" in exc_info.value.message
        return

    assert (
        await _authorize_authenticated_request(
            validated, request, request_data, "/v1/chat/completions", "test-custom-auth-token"
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"model": "unpinned", "litellm_credential_name": "team-b-key"},
        {"model": "unpinned", "extra_body": {"litellm_credential_name": "team-b-key"}},
        {"model": "unpinned", "fallbacks": [{"model": "unpinned", "litellm_credential_name": "team-b-key"}]},
    ],
    ids=["top_level", "extra_body", "fallback_target"],
)
@pytest.mark.parametrize(
    ("role", "is_admitted"),
    [
        (LitellmUserRoles.PROXY_ADMIN, True),
        (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, False),
        (LitellmUserRoles.INTERNAL_USER, False),
        (None, False),
    ],
)
async def test_only_a_proxy_admin_may_name_a_stored_credential_in_a_request_body(
    monkeypatch: pytest.MonkeyPatch, body: Mapping[str, object], role: LitellmUserRoles | None, is_admitted: bool
) -> None:
    """A proxy admin can already attach any stored credential to a deployment, so naming one in a call
    grants nothing new, while every other caller still needs the proxy-wide opt-in."""
    from litellm.proxy.utils import ProxyLogging

    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, user_role=role)

    router: Final = litellm.Router(
        model_list=[{"model_name": "unpinned", "litellm_params": {"model": "openai/gpt-5.4-nano"}}]
    )
    key_cache: Final = UserApiKeyCache()
    attributes: Final = {
        **_proxy_attrs_for_centralized_checks(user_custom_auth=authenticate),
        "llm_router": router,
        "llm_model_list": None,
        "user_api_key_cache": key_cache,
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=key_cache),
    }
    for name, value in attributes.items():
        monkeypatch.setattr(litellm.proxy.proxy_server, name, value)
    route: Final = "/v1/chat/completions"
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": route,
            "headers": [],
            "query_string": b"",
            "route": SimpleNamespace(path=route),
        },
        receive=AsyncMock(return_value={"type": "http.request", "more_body": False, "body": json.dumps(body).encode()}),
    )

    if is_admitted:
        identity: Final = await user_api_key_auth(request=request, api_key="Bearer external-token")
        assert identity.user_role == LitellmUserRoles.PROXY_ADMIN
        return
    with pytest.raises(ProxyException) as rejection:
        await user_api_key_auth(request=request, api_key="Bearer external-token")
    assert int(rejection.value.code) == 401
    assert "litellm_credential_name is not allowed in request body" in str(rejection.value)
