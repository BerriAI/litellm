# What is this?
## Unit tests for user_api_key_auth helper functions


import litellm.proxy
import litellm.proxy.proxy_server

from collections.abc import Mapping
from typing import Dict, Final, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from starlette.datastructures import URL
from starlette.types import Message
from litellm._logging import verbose_proxy_logger
import json
import logging
import litellm
from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.proxy.auth.user_api_key_auth import (
    user_api_key_auth,
    UserAPIKeyAuth,
    get_api_key,
    get_api_key_from_custom_header,
)
from fastapi import WebSocket, HTTPException, status
from fastapi import Request as FastAPIRequest

from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles
from tests._master_key import MASTER_KEY


class Request:
    def __init__(self, client_ip: Optional[str] = None, headers: Optional[dict] = None):
        self.client = MagicMock()
        self.client.host = client_ip
        self.headers: Dict[str, str] = {}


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
    team_obj = LiteLLM_TeamTableCachedObj(team_id=_team_id, blocked=False, last_refreshed_at=time.time())
    hashed_token = hash_token(user_key)
    print(f"STORING TOKEN UNDER KEY={hashed_token}")
    user_api_key_cache.set_cache(key=hashed_token, value=valid_token)
    user_api_key_cache.set_cache(key="team_id:{}".format(_team_id), value=team_obj)

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", "hello-world")

    request = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    request._url = URL(url="/chat/completions")

    await user_api_key_auth(request=request, api_key="Bearer " + user_key)


@pytest.mark.asyncio
async def test_team_object_has_object_permission_id():
    """
    Ensure the team object passed into common_checks contains the team's object_permission_id.
    """
    import asyncio
    import time

    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.proxy_server import hash_token, user_api_key_cache
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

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
    user_api_key_cache.set_cache(key=hashed_key, value=valid_token)

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", "test-client")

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
    from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles
    from litellm.proxy.auth.user_api_key_auth import _return_user_api_key_auth_obj
    from datetime import datetime

    new_obj = await _return_user_api_key_auth_obj(
        user_obj=LiteLLM_UserTable(user_role=user_role, user_id="", max_budget=None, user_email=""),
        api_key="hello-world",
        parent_otel_span=None,
        valid_token_dict={},
        route="/chat/completion",
        start_time=datetime.now(),
    )

    assert new_obj.user_role == expected_role


class _NoMembershipRowPrisma:
    class db:
        class litellm_teammembership:
            @staticmethod
            async def find_unique(where: dict[str, dict[str, str]], include: dict[str, bool]) -> None:
                return None


@pytest.mark.parametrize("key_ownership", ["user_key", "team_key"])
@pytest.mark.asyncio
async def test_aaauser_personal_budgets(key_ownership):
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
    user_api_key_cache.set_cache(key=hash_token(user_key), value=valid_token)
    user_api_key_cache.set_cache(key="{}".format(_user_id), value=user_obj)

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", _NoMembershipRowPrisma())

    request = Request(scope={"type": "http", "method": "POST", "path": "/chat/completions", "headers": []})
    request._url = URL(url="/chat/completions")

    test_user_cache = getattr(litellm.proxy.proxy_server, "user_api_key_cache")

    assert test_user_cache.get_cache(key=hash_token(user_key), model_type=UserAPIKeyAuth) == valid_token

    if key_ownership == "user_key":
        with pytest.raises(ProxyException) as exc_info:
            await user_api_key_auth(request=request, api_key="Bearer " + user_key)
        assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
    else:
        await user_api_key_auth(request=request, api_key="Bearer " + user_key)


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
    from litellm.proxy.auth.auth_checks import _is_api_route_allowed
    from litellm.proxy._types import LiteLLM_UserTable, UserAPIKeyAuth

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

    from starlette.datastructures import URL
    from fastapi import Request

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
    from litellm.proxy.auth.auth_checks import _is_api_route_allowed
    from litellm.proxy._types import LiteLLM_UserTable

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
async def test_auth_not_connected_to_db():
    """
    ensure requests don't fail when `prisma_client` = None
    """
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    user_key = "sk-98765678"

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", None)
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


def _assert_api_key_from_custom_header(headers, custom_header_name, expected_api_key):
    verbose_proxy_logger.setLevel(logging.DEBUG)
    request = MagicMock(spec=Request)
    request.headers = headers
    api_key = get_api_key_from_custom_header(request=request, custom_litellm_key_header_name=custom_header_name)
    assert api_key == expected_api_key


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
    from litellm.proxy.auth.auth_checks import allowed_route_check_inside_route
    from litellm.proxy._types import UserAPIKeyAuth, LitellmUserRoles

    assert (
        allowed_route_check_inside_route(
            user_api_key_dict=UserAPIKeyAuth(user_role=user_role, user_id=auth_user_id),
            requested_user_id=requested_user_id,
        )
        == expected_result
    )


def test_read_request_body():
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body
    from fastapi import Request

    payload = "()" * 1000000
    request = Request(scope={"type": "http"})

    async def return_body():
        return payload

    request.body = return_body
    result = read_request_body(request)
    assert result is not None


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
        user_api_key_cache,
        user_api_key_auth,
    )

    # Setup
    user_key = "sk-98765678"

    # Create a virtual key with a specific model
    valid_token = UserAPIKeyAuth(
        token=hash_token(user_key),
        models=["gpt-4"],
    )

    # Store the virtual key in cache
    user_api_key_cache.set_cache(key=hash_token(user_key), value=valid_token)

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", "hello-world")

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
    user_api_key_cache.set_cache(key=hash_token(user_key), value=valid_token)

    # Mock proxy server settings
    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", AsyncMock())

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
    from litellm.proxy.auth.auth_checks import _is_api_route_allowed
    from litellm.proxy._types import UserAPIKeyAuth
    import datetime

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


def _websocket_with_authorization(sent: list[Message], authorization: str) -> WebSocket:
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
        },
        receive,
        send,
    )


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
async def test_jwt_user_api_key_auth_builder_enforce_rbac(enforce_rbac, monkeypatch):
    from litellm.proxy.auth.handle_jwt import JWTHandler, JWTAuthManager
    from unittest.mock import patch, Mock
    from litellm.proxy._types import LiteLLM_JWTAuth
    from litellm.caching import DualCache

    monkeypatch.setenv("JWT_PUBLIC_KEY_URL", "my-fake-url")
    monkeypatch.setenv("JWT_AUDIENCE", "api://LiteLLM_Proxy-dev")

    local_cache = DualCache()

    keys = [
        {
            "kty": "RSA",
            "use": "sig",
            "kid": "z1rsYHHJ9-8mggt4HsZu8BKkBPw",
            "x5t": "z1rsYHHJ9-8mggt4HsZu8BKkBPw",
            "n": "pOe4GbleFDT1u5ioOQjNMmhvkDVoVD9cBKvX7AlErtWA_D6wc1w1iwkd6arYVCPObZbAB4vLSXrlpBSOuP6VYnXw_cTgniv_c82ra-mfqCpM-SbqzZ3sVqlcE_bwxvci_4PrxAW4R85ok12NXyZ2371H3yGevabi35AlVm-bQ24azo1hLK_0DzB6TxsAIOTOcKfIugOfqP-B2R4vR4u6pYftS8MWcxegr9iJ5JNtubI1X2JHpxJhkRoMVwKFna2GXmtzdxLi3yS_GffVCKfTbFMhalbJS1lSmLqhmLZZL-lrQZ6fansTl1vcGcoxnzPTwBkZMks0iVV4yfym_gKBXQ",
            "e": "AQAB",
            "x5c": [
                "MIIC/TCCAeWgAwIBAgIIQk8Qok6pfXkwDQYJKoZIhvcNAQELBQAwLTErMCkGA1UEAxMiYWNjb3VudHMuYWNjZXNzY29udHJvbC53aW5kb3dzLm5ldDAeFw0yNDExMjcwOTA0MzlaFw0yOTExMjcwOTA0MzlaMC0xKzApBgNVBAMTImFjY291bnRzLmFjY2Vzc2NvbnRyb2wud2luZG93cy5uZXQwggEiMA0GCSqGSIb3DQEBAQUAA4IBDwAwggEKAoIBAQCk57gZuV4UNPW7mKg5CM0yaG+QNWhUP1wEq9fsCUSu1YD8PrBzXDWLCR3pqthUI85tlsAHi8tJeuWkFI64/pVidfD9xOCeK/9zzatr6Z+oKkz5JurNnexWqVwT9vDG9yL/g+vEBbhHzmiTXY1fJnbfvUffIZ69puLfkCVWb5tDbhrOjWEsr/QPMHpPGwAg5M5wp8i6A5+o/4HZHi9Hi7qlh+1LwxZzF6Cv2Inkk225sjVfYkenEmGRGgxXAoWdrYZea3N3EuLfJL8Z99UIp9NsUyFqVslLWVKYuqGYtlkv6WtBnp9qexOXW9wZyjGfM9PAGRkySzSJVXjJ/Kb+AoFdAgMBAAGjITAfMB0GA1UdDgQWBBSTO5FmUwwGS+1CNqg2uNgjxUjFijANBgkqhkiG9w0BAQsFAAOCAQEAok04z0ICMEHGqDTzx6eD7vvJP8itJTCSz8JcZcGVJofJpViGF3bNnyeSPa7vNDYP1Ps9XBvw3/n2s+yynZ8EwFxMyxCZRCSbLv0N+cAbH3rmZqGcgMJszZVwcFUtXQPTe1ZRyHtEyOB+PVFH7K7obysRVO/cC6EGqIF3pYWzez/dtMaXRAkdTNlz0ko62WoA4eMPwUFCITjW/Jxfxl0BNUbo82PXXKhaeVJb+EgFG5b/pWWPswWmBoQhmD5G1UODvEACHRl/cHsPPqe4YE+6D1/wMno/xqqyGltnk8v0d4TpNcQMn9oM19V+OGgrzWOvvXhvnhqUIVGMsRlyBGNHAw=="
            ],
            "cloud_instance_name": "microsoftonline.com",
            "issuer": "https://login.microsoftonline.com/bdfd79b3-8401-47fb-a764-6e595c455b05/v2.0",
        }
    ]

    local_cache.set_cache(
        key="litellm_jwt_auth_keys_my-fake-url",
        value=keys,
    )

    litellm_jwtauth = LiteLLM_JWTAuth(
        **{
            "admin_jwt_scope": "litellm_proxy_endpoints_access",
            "admin_allowed_routes": ["openai_routes", "info_routes"],
            "public_key_ttl": 600,
            "enforce_rbac": enforce_rbac,
        }
    )

    jwt_handler = JWTHandler()
    jwt_handler.update_environment(
        prisma_client=None,
        user_api_key_cache=local_cache,
        litellm_jwtauth=litellm_jwtauth,
        leeway=10000000000000,
    )
    args = {
        "api_key": "eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiIsIng1dCI6InoxcnNZSEhKOS04bWdndDRIc1p1OEJLa0JQdyIsImtpZCI6InoxcnNZSEhKOS04bWdndDRIc1p1OEJLa0JQdyJ9.eyJhdWQiOiJhcGk6Ly9MaXRlTExNX1Byb3h5LWRldiIsImlzcyI6Imh0dHBzOi8vc3RzLndpbmRvd3MubmV0L2JkZmQ3OWIzLTg0MDEtNDdmYi1hNzY0LTZlNTk1YzQ1NWIwNS8iLCJpYXQiOjE3MzcyNDE3ODEsIm5iZiI6MTczNzI0MTc4MSwiZXhwIjoxNzM3MjQ1NjgxLCJhaW8iOiJrMlJnWUpBNE5hZGg4MGJQdXlyRmxlV1o3dHZiQUE9PSIsImFwcGlkIjoiOGNjZjNkMDItMmNkNi00N2I5LTgxODUtMGVkYjI0YWJjZjY5IiwiYXBwaWRhY3IiOiIxIiwiaWRwIjoiaHR0cHM6Ly9zdHMud2luZG93cy5uZXQvYmRmZDc5YjMtODQwMS00N2ZiLWE3NjQtNmU1OTVjNDU1YjA1LyIsIm9pZCI6IjQ0YTg3YTYzLWFiNTUtNDc4NS1iMmFmLTMzNjllZWM4ZTEzOSIsInJoIjoiMS5BYjBBczNuOXZRR0UtMGVuWkc1WlhFVmJCY0VDbkl6NHJxaE9wZ2E0UGZSZjBsbTlBQUM5QUEuIiwic3ViIjoiNDRhODdhNjMtYWI1NS00Nzg1LWIyYWYtMzM2OWVlYzhlMTM5IiwidGlkIjoiYmRmZDc5YjMtODQwMS00N2ZiLWE3NjQtNmU1OTVjNDU1YjA1IiwidXRpIjoiY3ltNVhlcmhIMHVMSlNZU1JyQmhBQSIsInZlciI6IjEuMCJ9.UooJjM9pS-wgYsExqgHdrYyQhp7NbwAsr7au9dWJaLpsufXeyHJSg-Xd5VJ4RsDVJiDes3jkC7WeoAiaCfzEHpAum-p_aqqLYXf1QIYbi1hLC0m7y_klFcqMp11WbDa9TSTvg-o8q3x2Y5su8X23ymlFih4OP17b7JA6a4_2MybU5QkCEW1tQK6VspuuXzeDHvbfGeGYcIptHFyfttHMHHXRtX1o9bX7gOR_dwFITAXD18T4ZdAN_0y6f1OtVF9TMWQhMXhKU8ahn8TSg_CXmPl9T_1gV3ZWLvVtcdVrWs82fDz3-2lEw28z4bQEr1Z5xoAz7srhx1WEBu_ioAcQiA",
        "jwt_handler": jwt_handler,
        "route": "/v1/chat/completions",
        "prisma_client": None,
        "user_api_key_cache": Mock(),
        "parent_otel_span": None,
        "proxy_logging_obj": Mock(),
        "request_data": {},
        "general_settings": {},
    }

    if enforce_rbac:
        with pytest.raises(HTTPException):
            await JWTAuthManager.auth_builder(**args)
    else:
        await JWTAuthManager.auth_builder(**args)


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


def test_can_rbac_role_call_model():
    from litellm.proxy.auth.handle_jwt import JWTAuthManager
    from litellm.proxy._types import RoleBasedPermissions

    roles_based_permissions = [
        RoleBasedPermissions(
            role=LitellmUserRoles.INTERNAL_USER,
            models=["gpt-4"],
        ),
        RoleBasedPermissions(
            role=LitellmUserRoles.PROXY_ADMIN,
            models=["anthropic-claude"],
        ),
    ]

    assert JWTAuthManager.can_rbac_role_call_model(
        rbac_role=LitellmUserRoles.INTERNAL_USER,
        general_settings={"role_permissions": roles_based_permissions},
        model="gpt-4",
    )

    with pytest.raises(HTTPException):
        JWTAuthManager.can_rbac_role_call_model(
            rbac_role=LitellmUserRoles.INTERNAL_USER,
            general_settings={"role_permissions": roles_based_permissions},
            model="gpt-4o",
        )

    with pytest.raises(HTTPException):
        JWTAuthManager.can_rbac_role_call_model(
            rbac_role=LitellmUserRoles.PROXY_ADMIN,
            general_settings={"role_permissions": roles_based_permissions},
            model="gpt-4o",
        )


def test_can_rbac_role_call_model_no_role_permissions():
    from litellm.proxy.auth.handle_jwt import JWTAuthManager

    assert JWTAuthManager.can_rbac_role_call_model(
        rbac_role=LitellmUserRoles.INTERNAL_USER,
        general_settings={},
        model="gpt-4",
    )

    assert JWTAuthManager.can_rbac_role_call_model(
        rbac_role=LitellmUserRoles.PROXY_ADMIN,
        general_settings={"role_permissions": []},
        model="anthropic-claude",
    )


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
async def test_jwt_non_admin_team_route_access(monkeypatch):
    """
    Test that a non-admin JWT user cannot access team management routes
    """
    from fastapi import Request, HTTPException
    from starlette.datastructures import URL
    from unittest.mock import patch
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    import json
    from litellm.proxy._types import ProxyException

    mock_jwt_response = {
        "is_proxy_admin": False,
        "jwt_claims": {},
        "team_id": None,
        "team_object": None,
        "user_id": None,
        "user_email": None,
        "user_object": None,
        "org_id": None,
        "org_object": None,
        "end_user_id": None,
        "end_user_object": None,
        "token": "eyJhbGciOiJSUzI1NiIsInR5cCIgOiAiSldUIiwia2lkIiA6ICJmR09YQTNhbHFObjByRzJ6OHJQT1FLZVVMSWxCNDFnVWl4VDJ5WE1QVG1ZIn0.eyJleHAiOjE3NDI2MDAzODIsImlhdCI6MTc0MjYwMDA4MiwianRpIjoiODRhNjZmZjAtMTE5OC00YmRkLTk1NzAtNWZhMjNhZjYxMmQyIiwiaXNzIjoiaHR0cDovL2xvY2FsaG9zdDo4MDgwL3JlYWxtcy9saXRlbGxtLXJlYWxtIiwiYXVkIjoiYWNjb3VudCIsInN1YiI6ImZmMGZjOGNiLWUyMjktNDkyYy05NzYwLWNlYzVhMDYxNmI2MyIsInR5cCI6IkJlYXJlciIsImF6cCI6ImxpdGVsbG0tdGVzdC1jbGllbnQtaWQiLCJzaWQiOiI4MTYwNjIxOC0yNmZmLTQwMjAtOWQxNy05Zjc0YmFlNTBkODUiLCJhY3IiOiIxIiwiYWxsb3dlZC1vcmlnaW5zIjpbImh0dHA6Ly9sb2NhbGhvc3Q6NDAwMC8qIl0sInJlYWxtX2FjY2VzcyI6eyJyb2xlcyI6WyJvZmZsaW5lX2FjY2VzcyIsImRlZmF1bHQtcm9sZXMtbGl0ZWxsbS1yZWFsbSIsInVtYV9hdXRob3JpemF0aW9uIl19LCJyZXNvdXJjZV9hY2Nlc3MiOnsiYWNjb3VudCI6eyJyb2xlcyI6WyJtYW5hZ2UtYWNjb3VudCIsIm1hbmFnZS1hY2NvdW50LWxpbmtzIiwidmlldy1wcm9maWxlIl19fSwic2NvcGUiOiJwcm9maWxlIGdyb3Vwcy1zY29wZSBlbWFpbCBsaXRlbGxtLmFwaS5jb25zdW1lciIsImVtYWlsX3ZlcmlmaWVkIjp0cnVlLCJuYW1lIjoiS3Jpc2ggRGhvbGFraWEiLCJncm91cHMiOlsiL28zX21pbmlfYWNjZXNzIl0sInByZWZlcnJlZF91c2VybmFtZSI6ImtycmlzaGRoMiIsImdpdmVuX25hbWUiOiJLcmlzaCIsImZhbWlseV9uYW1lIjoiRGhvbGFraWEiLCJlbWFpbCI6ImtycmlzaGRob2xha2lhMkBnbWFpbC5jb20ifQ.Fu2ErZhnfez-bhn_XmjkywcFdZHcFUSvzIzfdNiEowdA0soLmCyqf9731amP6m68shd9qk11e0mQhxFIAIxZPojViC1Csc9TBXLRRQ8ESMd6gPIj-DBkKVkQSZLJ1uibsh4Oo2RViGtqWVcEt32T8U_xhGdtdzNkJ8qy_e0fdNDsUnhmSaTQvmZJYarW0roIrkC-zYZrX3fftzbQfavSu9eqdfPf6wUttIrkaWThWUuORy-xaeZfSmvsGbEg027hh6QwlChiZTSF8R6bRxoqfPN3ZaGFFgbBXNRYZA_eYi2IevhIwJHi_r4o1UvtKAJyfPefm-M6hCfkN_6da4zsog",
    }

    # Create request
    request = Request(
        scope={
            "type": "http",
            "headers": [(b"authorization", b"Bearer fake.jwt.token")],
        }
    )
    request._url = URL(url="/team/new")

    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", {"enable_jwt_auth": True})

    # Initialize jwt_handler with a default LiteLLM_JWTAuth so that the
    # virtual_key_claim_field check in user_api_key_auth doesn't fail with
    # "JWTHandler has no attribute 'litellm_jwtauth'"
    from litellm.proxy._types import LiteLLM_JWTAuth
    from litellm.caching.dual_cache import DualCache

    litellm.proxy.proxy_server.jwt_handler.update_environment(
        prisma_client=None,
        user_api_key_cache=DualCache(),
        litellm_jwtauth=LiteLLM_JWTAuth(),
    )

    # Mock enterprise license check and JWTAuthManager.auth_builder
    # License check must be mocked to avoid environment variable pollution
    # in parallel test execution
    with (
        patch(
            "litellm.proxy.proxy_server.premium_user",
            True,
        ),
        patch(
            "litellm.proxy.auth.handle_jwt.JWTAuthManager.auth_builder",
            return_value=mock_jwt_response,
        ),
    ):
        with pytest.raises(ProxyException) as exc_info:
            await user_api_key_auth(request=request, api_key="Bearer fake.jwt.token")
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
    setattr(litellm.proxy.proxy_server, "prisma_client", "hello-world")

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
        pytest.param(f"BEARER {MASTER_KEY}", f"BEARER {MASTER_KEY}", id="raw_uppercase_master_key"),
        pytest.param(f"bEaReR {MASTER_KEY}", f"bEaReR {MASTER_KEY}", id="raw_mixed_case_master_key"),
        pytest.param(MASTER_KEY, f"BEARER {MASTER_KEY}", id="uppercase_scheme_then_master_key"),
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
    custom_header_value: bytes, monkeypatch: pytest.MonkeyPatch
):
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy import proxy_server
    from litellm.proxy._types import ProxyException

    monkeypatch.setattr(proxy_server, "master_key", "sk-lit9211-master")
    monkeypatch.setattr(proxy_server, "general_settings", {"litellm_key_header_name": "X-Custom-Key"})
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock(get_data=AsyncMock(return_value=None)))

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
async def test_user_api_key_from_query_param():
    """Ensure user_api_key_auth reads API key from `key` query parameter."""
    from fastapi import Request
    from starlette.datastructures import URL

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    user_key = "sk-query-1234"
    user_api_key_cache.set_cache(key=hash_token(user_key), value=UserAPIKeyAuth(token=hash_token(user_key)))

    setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    setattr(litellm.proxy.proxy_server, "prisma_client", "hello-world")

    request = Request(
        scope={
            "type": "http",
            "path": "/v1beta/models/gemini:streamGenerateContent",
            "query_string": f"alt=sse&key={user_key}".encode(),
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
    from litellm.proxy.auth.user_api_key_auth import _check_user_model_budget

    calls = []

    class _Limiter:
        async def is_user_within_model_budget(self, user_id, user_model_max_budget, model):
            calls.append((user_id, user_model_max_budget, model))
            return True

    valid_token = UserAPIKeyAuth(
        token="hash",
        user_id=user_id,
        user_model_max_budget=user_model_max_budget,
    )
    await _check_user_model_budget(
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

    from litellm.proxy.auth.user_api_key_auth import _return_user_api_key_auth_obj

    budget = {"gpt-4": {"budget_limit": 1.0, "time_period": "1mo"}}
    user_obj = LiteLLM_UserTable(
        user_id="u-1",
        max_budget=None,
        spend=0.0,
        user_email=None,
        models=[],
        model_max_budget=budget,
    )

    auth_obj = await _return_user_api_key_auth_obj(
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

    from litellm.proxy._types import LiteLLM_UserTable, Litellm_EntityType, UserAPIKeyAuth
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
    setattr(litellm.proxy.proxy_server, "prisma_client", "present")

    await user_api_key_cache.async_set_cache(
        key=hashed,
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
        "litellm.proxy.auth.user_api_key_auth.get_user_object",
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
    from litellm.proxy.auth.user_api_key_auth import _check_user_model_budget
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
            await _check_user_model_budget(
                valid_token=valid_token,
                model_max_budget_limiter=model_max_budget_limiter,
                models=[model],
            )
        assert exc.value.entity_type == Litellm_EntityType.USER.value
    else:
        await _check_user_model_budget(
            valid_token=valid_token,
            model_max_budget_limiter=model_max_budget_limiter,
            models=[model],
        )


def test_jwt_path_enforces_the_user_model_budget_before_returning():
    """
    The JWT branch returns early, so the enforcement call has to sit before that
    return rather than in the virtual-key block. Assert on the call graph, since
    a helper-level test passes whether or not the JWT path ever calls it.
    """
    import ast
    import inspect
    import textwrap

    from litellm.proxy.auth import user_api_key_auth as auth_module

    tree = ast.parse(
        textwrap.dedent(inspect.getsource(auth_module._user_api_key_auth_builder))
        + "\n"
        + textwrap.dedent(inspect.getsource(auth_module.validate_resolved_virtual_key))
    )

    def calls_before_each_return(node):
        seen_check = []
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                fn = child.func
                name = getattr(fn, "id", None) or getattr(fn, "attr", None)
                if name == "_check_user_model_budget":
                    seen_check.append(child.lineno)
        return seen_check

    check_lines = calls_before_each_return(tree)
    assert check_lines, "_user_api_key_auth_builder never enforces the user model budget"

    jwt_returns = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Return) and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", None) == "cast"
    ]
    assert jwt_returns, "expected the JWT branch's `return cast(UserAPIKeyAuth, valid_token)`"
    assert any(check < jwt_return for check in check_lines for jwt_return in jwt_returns), (
        "the user model-budget check must run before the JWT branch returns"
    )


def test_every_jwt_branch_carries_the_user_model_budget():
    """
    Each JWT branch that builds or replaces `valid_token` has to put the user's
    model budget on it, or the enforcement call a few lines later has nothing to
    read and silently admits the request.

    The auto-register branch is the one that regressed: it REPLACES the token
    built above it with a key-scoped one whose columns carry no user budget.
    """
    import ast
    import inspect
    import textwrap

    from litellm.proxy.auth import user_api_key_auth as auth_module

    tree = ast.parse(
        textwrap.dedent(inspect.getsource(auth_module._user_api_key_auth_builder))
        + "\n"
        + textwrap.dedent(inspect.getsource(auth_module.validate_resolved_virtual_key))
    )

    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Attribute) and t.attr == "user_model_max_budget" for t in node.targets)
    ]
    targets = {
        t.value.id
        for node in assignments
        for t in node.targets
        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
    }
    assert "auto_registered" in targets, (
        f"the auto-registered JWT token must carry the user's model budget; only these are populated: {sorted(targets)}"
    )
    assert "valid_token" in targets, "the virtual-key path must carry the user's model budget"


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
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.auth.user_api_key_auth import _read_user_model_max_budget

    prisma_client = MagicMock()

    with patch(
        "litellm.proxy.auth.user_api_key_auth.get_user_object",
        new=AsyncMock(side_effect=Exception("No user table row")),
    ):
        budget = await _read_user_model_max_budget(
            user_id="user-with-no-row",
            prisma_client=prisma_client,
            user_api_key_cache=DualCache(),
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
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.auth.user_api_key_auth import _read_user_model_max_budget

    db_down = ValueError("User doesn't exist in db. 'user_id'=u-1. Got error - Connection refused")

    with patch(
        "litellm.proxy.auth.user_api_key_auth.get_user_object",
        new=AsyncMock(side_effect=db_down),
    ):
        budget = await _read_user_model_max_budget(
            user_id="u-1",
            prisma_client=MagicMock(),
            user_api_key_cache=DualCache(),
            parent_otel_span=None,
            proxy_logging_obj=MagicMock(),
        )

    assert budget is None


@pytest.mark.asyncio
async def test_user_budget_lookup_returns_the_budget_when_the_row_reads():
    """Positive control: the tolerance above must not be swallowing every result."""
    from litellm.caching.dual_cache import DualCache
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
            user_api_key_cache=DualCache(),
            parent_otel_span=None,
            proxy_logging_obj=MagicMock(),
        )

    assert budget == stored


def test_zero_cost_models_skip_the_user_budget_check_on_every_path():
    """
    `skip_budget_checks` is computed per request for zero-cost models, and the
    JWT branch logs "Skipping all budget checks" when it is set. Any enforcement
    call that ignores it makes the same request behave differently depending on
    whether the caller used a JWT or a virtual key, and makes that log a lie.

    Structural rather than behavioural on purpose: the defect is a call site
    sitting outside a guard, and driving both auth paths to a zero-cost model
    would prove it for the two requests exercised rather than for every site.
    """
    import ast
    import inspect
    import textwrap

    from litellm.proxy.auth import user_api_key_auth as auth_module

    tree = ast.parse(
        textwrap.dedent(inspect.getsource(auth_module._user_api_key_auth_builder))
        + "\n"
        + textwrap.dedent(inspect.getsource(auth_module.validate_resolved_virtual_key))
    )

    def guarded_by_skip(node: ast.AST, target: ast.AST) -> bool:
        for parent in ast.walk(node):
            if not isinstance(parent, ast.If):
                continue
            test = parent.test
            is_skip_guard = (
                isinstance(test, ast.UnaryOp)
                and isinstance(test.op, ast.Not)
                and isinstance(test.operand, ast.Name)
                and test.operand.id == "skip_budget_checks"
            )
            if is_skip_guard and any(sub is target for sub in ast.walk(parent)):
                return True
        return False

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_check_user_model_budget"
    ]
    assert len(calls) == 2, f"expected the JWT and virtual-key call sites, found {len(calls)}"

    unguarded = [c for c in calls if not guarded_by_skip(tree, c)]
    assert not unguarded, (
        f"{len(unguarded)} _check_user_model_budget call(s) run even when "
        "skip_budget_checks is set, so a zero-cost model is enforced on one auth path and not the other"
    )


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
        "_check_key_model_budget_with_fallback",
        "_check_user_model_budget",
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


def test_mapped_key_jwt_falls_through_to_the_shared_user_budget_attach():
    """
    A JWT that maps to an existing virtual key resolves through the resolver
    store, which builds the token from the KEY row alone and therefore carries
    no user-level per-model budget. That branch sets `do_standard_jwt_auth =
    False` precisely so it falls through to the shared virtual-key checks, where
    the user row is loaded and its budget copied onto the token.

    Reviewed as a bypass three times, so the two halves it depends on are pinned
    here: the branch must not return before the shared block, and the shared
    block must copy the user row's budget onto the token. Structural on purpose,
    because the claim is about control flow reaching a statement, and it has to
    hold for branches added later rather than for one mocked request.
    """
    import ast
    import inspect
    import textwrap

    from litellm.proxy.auth import user_api_key_auth as auth_module

    tree = ast.parse(
        textwrap.dedent(inspect.getsource(auth_module._user_api_key_auth_builder))
        + "\n"
        + textwrap.dedent(inspect.getsource(auth_module.validate_resolved_virtual_key))
    )

    # Half one: the shared block copies the user row's budget onto the token.
    copies_user_row = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Attribute) and t.attr == "user_model_max_budget" for t in node.targets)
        and any(isinstance(v, ast.Attribute) and v.attr == "model_max_budget" for v in ast.walk(node.value))
    ]
    assert copies_user_row, (
        "nothing copies the user row's model_max_budget onto the token, so a mapped-key "
        "JWT reaches enforcement carrying the key's columns only"
    )

    # Half two: the mapped-key branch does not return before reaching it.
    disables_standard_auth = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "do_standard_jwt_auth" for t in node.targets)
        and isinstance(node.value, ast.Constant)
        and node.value.value is False
    ]
    assert len(disables_standard_auth) == 1, "expected exactly one mapped-key branch"
    marker = disables_standard_auth[0]

    enclosing = [
        node for node in ast.walk(tree) if isinstance(node, ast.If) and any(sub is marker for sub in node.body)
    ]
    assert enclosing, "could not locate the mapped-key branch body"

    returns_after = [
        node for node in ast.walk(enclosing[0]) if isinstance(node, ast.Return) and node.lineno > marker.lineno
    ]
    assert not returns_after, (
        "the mapped-key branch returns before the shared virtual-key checks, so the "
        "user's per-model budget is never attached and never enforced"
    )


def _rejected_websocket(sent: list[Message], bearer: str) -> WebSocket:
    return _websocket_with_authorization(sent, f"Bearer {bearer}")


def _serve_virtual_key(monkeypatch: pytest.MonkeyPatch, user_key: str, token: UserAPIKeyAuth) -> None:
    from litellm.proxy.proxy_server import hash_token, user_api_key_cache

    user_api_key_cache.set_cache(key=hash_token(user_key), value=token)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", user_api_key_cache)
    monkeypatch.setattr(litellm.proxy.proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", "connected")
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
    proxy_records: Final = [record for record in caplog.records if record.name == verbose_proxy_logger.name]
    assert [record.getMessage() for record in proxy_records if record.exc_info is not None] == []
    assert [record.levelno for record in proxy_records if record.levelno >= logging.WARNING] == [logging.ERROR]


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
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import LiteLLM_JWTAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder

    jwt_response: Final = {
        "is_proxy_admin": False,
        "jwt_claims": {},
        "team_id": None,
        "team_object": None,
        "user_id": "jwt-user",
        "user_email": None,
        "user_object": LiteLLM_UserTable(
            user_id="jwt-user",
            model_max_budget={"gpt-4o": {"budget_limit": 1.0, "time_period": "1d"}},
        ),
        "org_id": None,
        "org_object": None,
        "end_user_id": None,
        "end_user_object": None,
        "token": "fake.jwt.token",
    }
    mock_request: Final = MagicMock()
    mock_request.url.path = "/mcp"
    mock_request.method = "POST"
    mock_request.headers = {"authorization": "Bearer fake.jwt.token"}
    mock_request.query_params = {}

    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", {"enable_jwt_auth": True})
    litellm.proxy.proxy_server.jwt_handler.update_environment(
        prisma_client=None,
        user_api_key_cache=DualCache(),
        litellm_jwtauth=LiteLLM_JWTAuth(),
    )
    user_model_budget_check: Final = AsyncMock()

    with (
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch("litellm.proxy.auth.handle_jwt.JWTAuthManager.auth_builder", return_value=jwt_response),
        patch("litellm.proxy.auth.user_api_key_auth._check_user_model_budget", user_model_budget_check),
    ):
        result: Final = await user_api_key_auth_builder(
            request=mock_request,
            api_key="Bearer fake.jwt.token",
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


class _RecordedSpendRows:
    def __init__(self) -> None:
        self.written: tuple[dict[str, object], ...] = ()

    async def update_database(self, **kwargs: object) -> None:
        self.written = (*self.written, kwargs)


async def _raise_from_custom_auth(request: object, api_key: str) -> UserAPIKeyAuth:
    raise ValueError("user not allowed")


async def _expired_custom_auth_token(request: object, api_key: str) -> UserAPIKeyAuth:
    from datetime import datetime, timezone

    return UserAPIKeyAuth(api_key="custom-caller", expires=datetime(2020, 1, 1, tzinfo=timezone.utc))


async def _model_restricted_custom_auth_token(request: object, api_key: str) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="custom-caller", models=["allowed-only"])


_SAMPLE_JWT: Final = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1MSJ9.sig"


@pytest.mark.parametrize(
    ("api_key", "headers", "general_settings", "custom_auth", "premium", "rows"),
    [
        pytest.param("", (), {}, None, False, 0, id="no_key"),
        pytest.param("Bearer sk-not-the-master-key", (), {}, None, False, 0, id="wrong_key_without_a_database"),
        pytest.param(
            "Bearer sk-the-master-key",
            (),
            {"allowed_routes": ["/embeddings"]},
            None,
            False,
            0,
            id="route_outside_the_proxy_allowed_routes",
        ),
        pytest.param("Bearer sk-anything", (), {}, _raise_from_custom_auth, False, 0, id="custom_auth_raises"),
        pytest.param("Bearer sk-anything", (), {}, _expired_custom_auth_token, False, 0, id="custom_auth_expired"),
        pytest.param(f"Bearer {_SAMPLE_JWT}", (), {"enable_jwt_auth": True}, None, False, 0, id="jwt_without_a_license"),
        pytest.param(
            "Bearer opaque-oauth2-token",
            (),
            {"enable_oauth2_auth": True},
            None,
            True,
            0,
            id="oauth2_introspection_not_configured",
        ),
        pytest.param(
            "Bearer sk-anything",
            (),
            {"custom_auth_run_common_checks": True},
            _model_restricted_custom_auth_token,
            False,
            1,
            id="authenticated_caller_refused_after_authenticating",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_refusal_writes_a_spend_row_only_once_the_credential_authenticated(
    monkeypatch: pytest.MonkeyPatch,
    api_key: str,
    headers: tuple[tuple[bytes, bytes], ...],
    general_settings: dict[str, object],
    custom_auth: object,
    premium: bool,
    rows: int,
) -> None:
    from typing import cast

    from fastapi import Request as FastAPIRequest

    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_JWTAuth, ProxyException
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger

    written: Final = _RecordedSpendRows()
    monkeypatch.delenv("OAUTH_TOKEN_INFO_ENDPOINT", raising=False)
    monkeypatch.setattr(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: cast(DBSpendUpdateWriter, written))])
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", True, raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    monkeypatch.setattr(proxy_server, "premium_user", premium)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "user_custom_auth", custom_auth)
    monkeypatch.setattr(proxy_server, "master_key", "sk-the-master-key")
    monkeypatch.setattr(proxy_server.jwt_handler, "litellm_jwtauth", LiteLLM_JWTAuth(), raising=False)

    async def _receive() -> Message:
        return {"type": "http.request", "body": b'{"model":"gpt-4"}', "more_body": False}

    request: Final = FastAPIRequest(
        scope={"type": "http", "headers": list(headers), "method": "POST", "path": "/chat/completions"},
        receive=_receive,
    )
    request._url = URL(url="/chat/completions")

    with pytest.raises(ProxyException):
        await user_api_key_auth(
            request=request,
            api_key=api_key,
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            custom_litellm_key_header=None,
        )
    assert len(written.written) == rows


@pytest.mark.asyncio
async def test_ui_hash_key_decode_failure_is_marked_as_authentication_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth.auth_checks import LITELLM_SESSION_TOKEN_PREFIX, ExperimentalUIJWTToken
    from litellm.proxy.auth.auth_utils import is_authentication_failure
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_bearer_token

    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-test-salt-key-for-ui-hash-decode")
    corrupt_token: Final = encrypt_bearer_token("not-json", prefix=LITELLM_SESSION_TOKEN_PREFIX)
    with pytest.raises(Exception, match="Invalid hash key") as raised:
        ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(hashed_token=corrupt_token)
    assert is_authentication_failure(raised.value)


@pytest.mark.asyncio
async def test_jwt_authentication_failure_is_marked_while_authorization_failure_is_not() -> None:
    from litellm.proxy.auth.auth_utils import is_authentication_failure
    from litellm.proxy.auth.handle_jwt import JWTAuthManager

    failing_handler: Final = MagicMock()
    failing_handler.litellm_jwtauth = MagicMock(oidc_userinfo_enabled=False, custom_validate=None)
    failing_handler.is_jwt.return_value = True
    failing_handler.auth_jwt = AsyncMock(side_effect=HTTPException(status_code=401, detail="Invalid signature"))

    with pytest.raises(HTTPException) as raised_auth:
        await JWTAuthManager.authenticate_jwt(api_key=_SAMPLE_JWT, jwt_handler=failing_handler)
    assert is_authentication_failure(raised_auth.value)

    rejected_custom_handler: Final = MagicMock()
    rejected_custom_handler.litellm_jwtauth = MagicMock(
        oidc_userinfo_enabled=False,
        custom_validate=lambda _claims: False,
    )
    rejected_custom_handler.is_jwt.return_value = True
    rejected_custom_handler.auth_jwt = AsyncMock(return_value={"sub": "u1"})

    with pytest.raises(HTTPException) as raised_custom:
        await JWTAuthManager.authenticate_jwt(api_key=_SAMPLE_JWT, jwt_handler=rejected_custom_handler)
    assert is_authentication_failure(raised_custom.value)


@pytest.mark.parametrize(
    ("header", "value", "expected"),
    [
        pytest.param("authorization", f"BEARER {MASTER_KEY}", MASTER_KEY, id="uppercase_bearer"),
        pytest.param("authorization", f"bEaReR {MASTER_KEY}", MASTER_KEY, id="mixed_case_bearer"),
        pytest.param("authorization", f"Bearer  {MASTER_KEY}", f" {MASTER_KEY}", id="canonical_bearer_extra_space"),
        pytest.param("authorization", f"bearer  {MASTER_KEY}", f" {MASTER_KEY}", id="lowercase_bearer_extra_space"),
        pytest.param("authorization", f"BEARER  {MASTER_KEY}", f" {MASTER_KEY}", id="uppercase_bearer_extra_space"),
        pytest.param("authorization", f"bEaReR  {MASTER_KEY}", f" {MASTER_KEY}", id="mixed_case_bearer_extra_space"),
        pytest.param("authorization", f"Bearer Bearer {MASTER_KEY}", MASTER_KEY, id="doubled_scheme"),
        pytest.param("authorization", f"bearer bearer {MASTER_KEY}", MASTER_KEY, id="doubled_lowercase_scheme"),
        pytest.param("authorization", "BEARER", "", id="scheme_without_credential"),
        pytest.param("authorization", f"BEARER{MASTER_KEY}", "", id="scheme_glued_to_credential"),
        pytest.param("authorization", f"BEARER\t{MASTER_KEY}", "", id="tab_is_not_a_separator"),
        pytest.param("x-litellm-api-key", f"BEARER {MASTER_KEY}", MASTER_KEY, id="litellm_header_uppercase_bearer"),
        pytest.param("x-litellm-api-key", f"Bearer  {MASTER_KEY}", f" {MASTER_KEY}", id="custom_canonical_extra_space"),
        pytest.param("x-litellm-api-key", f"bearer  {MASTER_KEY}", f" {MASTER_KEY}", id="custom_lowercase_extra_space"),
        pytest.param("x-litellm-api-key", f"BEARER  {MASTER_KEY}", f" {MASTER_KEY}", id="custom_uppercase_extra_space"),
        pytest.param("x-litellm-api-key", f"bEaReR  {MASTER_KEY}", f" {MASTER_KEY}", id="custom_mixed_extra_space"),
        pytest.param(
            "x-litellm-api-key", f"Bearer Bearer {MASTER_KEY}", MASTER_KEY, id="litellm_header_doubled_scheme"
        ),
    ],
)
def test_presented_key_matches_the_gateway_api_key_contract(header: str, value: str, expected: str) -> None:
    path: Final = "/v1/chat/completions"
    request: Final = FastAPIRequest(
        {"type": "http", "method": "POST", "path": path, "headers": [(header.encode(), value.encode())]}
    )
    credential, _ = get_api_key(
        custom_litellm_key_header=request.headers.get("x-litellm-api-key"),
        api_key=request.headers.get("authorization", ""),
        azure_api_key_header=None,
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        pass_through_endpoints=None,
        route=path,
        request=request,
    )
    assert credential == expected


@pytest.mark.parametrize(
    ("api_key", "cached_token", "rows"),
    [
        pytest.param("Bearer not-an-sk-key", None, 0, id="malformed_key"),
        pytest.param(
            "Bearer sk-blocked-key",
            UserAPIKeyAuth(token="blocked", api_key="blocked", blocked=True),
            0,
            id="blocked_cached_key_preflight",
        ),
        pytest.param(
            "Bearer sk-expired-key",
            UserAPIKeyAuth(
                token="expired",
                api_key="expired",
                expires="2020-01-01T00:00:00Z",
            ),
            0,
            id="expired_virtual_key",
        ),
        pytest.param(
            "Bearer sk-expired-restricted-key",
            UserAPIKeyAuth(
                token="expired-restricted",
                api_key="expired-restricted",
                expires="2020-01-01T00:00:00Z",
                models=["allowed-only"],
            ),
            0,
            id="expired_model_restricted_virtual_key",
        ),
        pytest.param(
            "Bearer sk-valid-restricted-key",
            UserAPIKeyAuth(
                token="restricted",
                api_key="restricted",
                models=["allowed-only"],
            ),
            1,
            id="authenticated_virtual_key_refused_for_model",
        ),
    ],
)
@pytest.mark.asyncio
async def test_virtual_key_refusals_write_a_spend_row_only_after_the_key_authenticates(
    monkeypatch: pytest.MonkeyPatch,
    api_key: str,
    cached_token: UserAPIKeyAuth | None,
    rows: int,
) -> None:
    from typing import cast

    from fastapi import Request as FastAPIRequest

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_JWTAuth, ProxyException
    from litellm.proxy.auth.user_api_key_auth import hash_token
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger

    written: Final = _RecordedSpendRows()
    cache: Final = DualCache()
    raw_key: Final = api_key.removeprefix("Bearer ")
    if cached_token is not None:
        hashed: Final = hash_token(raw_key)
        cached_token.token = hashed
        cached_token.api_key = hashed
        await cache.async_set_cache(key=hashed, value=cached_token)

    monkeypatch.setattr(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: cast(DBSpendUpdateWriter, written))])
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "user_custom_auth", None)
    monkeypatch.setattr(proxy_server, "master_key", "sk-the-master-key")
    monkeypatch.setattr(proxy_server.jwt_handler, "litellm_jwtauth", LiteLLM_JWTAuth(), raising=False)

    async def _receive() -> Message:
        return {"type": "http.request", "body": b'{"model":"gpt-4"}', "more_body": False}

    request: Final = FastAPIRequest(
        scope={
            "type": "http",
            "headers": [(b"authorization", api_key.encode())],
            "method": "POST",
            "path": "/chat/completions",
        },
        receive=_receive,
    )
    request._url = URL(url="/chat/completions")

    with pytest.raises(ProxyException):
        await user_api_key_auth(
            request=request,
            api_key=api_key,
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            custom_litellm_key_header=None,
        )
    assert len(written.written) == rows
