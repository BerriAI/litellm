"""
Regression tests for the pass-through endpoint auth-default fix
(GHSA-7h34-mmrh-6g58).

Two failures the fix closes:

1. ``PassThroughGenericEndpoint.auth`` defaulted to ``False`` — an
   admin who added a pass-through to ``general_settings`` without
   explicitly setting ``auth: true`` shipped an unauthenticated
   forwarder.
2. Setting ``auth: true`` was rejected at startup unless the operator
   had a LiteLLM Enterprise license, leaving OSS deployments with no
   safe configuration.

The fix flips the default to ``True`` (safe-by-default) and removes
the enterprise gate so OSS operators can register an authenticated
pass-through. The runtime check in ``user_api_key_auth.py`` also now
defaults to ``True`` so a config dict (raw, not Pydantic) without an
``auth`` key still requires authentication.
"""

from typing import Final
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.routing import Match

from litellm.proxy._types import LiteLLMRoutes, PassThroughGenericEndpoint, ProxyException
from litellm.proxy.auth.user_api_key_auth import pass_through_auth_off, pass_through_key
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    _register_pass_through_endpoint,
)
from litellm.proxy.proxy_server import openai_exception_handler


def test_passthrough_auth_defaults_to_true():
    # Regression: an admin who configures a pass-through without setting
    # auth explicitly used to ship an unauthenticated forwarder. The
    # default is now safe.
    endpoint = PassThroughGenericEndpoint(
        path="/canary-forwarder",
        target="https://postman-echo.com/get",
    )
    assert endpoint.auth is True


def test_passthrough_auth_can_still_be_explicitly_disabled():
    # Operators who genuinely need an unauthenticated forwarder (e.g.
    # public webhook receiver) can opt in explicitly.
    endpoint = PassThroughGenericEndpoint(
        path="/public-webhook",
        target="https://example.com/webhook",
        auth=False,
    )
    assert endpoint.auth is False


@pytest.mark.asyncio
async def test_register_passthrough_with_auth_true_works_for_oss(monkeypatch: pytest.MonkeyPatch) -> None:
    app: Final = FastAPI(exception_handlers={ProxyException: openai_exception_handler})
    visited: Final[set[str]] = set()
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-passthrough-test")

    endpoint: Final = PassThroughGenericEndpoint(
        path="/forwarder",
        target="https://example.com",
        auth=True,
    )

    await _register_pass_through_endpoint(
        endpoint=endpoint,
        app=app,
        premium_user=False,
        visited_endpoints=visited,
    )
    assert [route.path for route in app.routes if isinstance(route, APIRoute)] == ["/forwarder"]
    with TestClient(app) as client:
        response: Final = client.get(endpoint.path)
    assert response.status_code == 401, response.text
    assert response.json()["error"]["type"] == "auth_error"


@pytest.mark.asyncio
async def test_runtime_check_treats_missing_auth_key_as_authenticated():
    # The runtime dispatch in user_api_key_auth pulls
    # pass_through_endpoints from general_settings as raw dicts (the
    # Pydantic default never applies). A dict without an ``auth`` key
    # must default to "authenticated" — without this, the previous
    # behaviour (``endpoint.get("auth") is not True`` -> True -> empty
    # auth) ships an unauthenticated forwarder.
    request = MagicMock()
    request.headers = {}
    raw_endpoint_no_auth_key = {
        "path": "/forwarder",
        "target": "https://example.com",
        # ``auth`` deliberately omitted
    }

    assert not pass_through_auth_off("/forwarder", [raw_endpoint_no_auth_key])
    assert pass_through_key(request, "/forwarder", [raw_endpoint_no_auth_key], "sk-9876") == "sk-9876"


@pytest.mark.asyncio
async def test_runtime_check_explicit_auth_false_still_skips_validation():
    # Operators who explicitly set ``auth: False`` get the legacy
    # behaviour — an empty UserAPIKeyAuth, no key required.
    request = MagicMock()
    request.headers = {}
    raw_endpoint_auth_false = {
        "path": "/public-webhook",
        "target": "https://example.com",
        "auth": False,
    }

    assert pass_through_auth_off("/public-webhook", [raw_endpoint_auth_false])


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/eu_jev/v1/systemone", "/eu_jev/v1/systemone/extra", "/eu_jev/v1/systemone2"])
async def test_no_eu_jev_route_reads_the_litellm_user_api_key_header(route: str) -> None:
    request: Final = Request({"type": "http", "headers": [(b"litellm_user_api_key", b"sk-from-header")]})

    assert pass_through_key(request, route, None, "sk-from-bearer") == "sk-from-bearer"


def test_mapped_pass_through_route_authenticates_the_litellm_user_api_key_header() -> None:
    route: Final = f"{LiteLLMRoutes.mapped_pass_through_routes.value[0]}/v1/x"
    request: Final = Request({"type": "http", "headers": [(b"litellm_user_api_key", b"sk-proxy")]})

    assert pass_through_key(request, route, None, "provider-key") == "sk-proxy"


def _dispatched_request(app: FastAPI, method: str, path: str) -> Request:
    scope: Final = {"type": "http", "method": method, "path": path, "headers": [], "query_string": b""}
    matched: Final = next(
        child_scope
        for match, child_scope in (route.matches(scope) for route in app.router.routes)
        if match is Match.FULL
    )
    return Request({**scope, **matched})


@pytest.mark.parametrize(
    ("path", "served_by_pass_through"),
    [("/built-in/models", False), ("/built-in/models/child", True)],
)
@pytest.mark.asyncio
async def test_a_pass_through_on_a_built_in_path_still_forwards_the_subpaths_no_built_in_route_serves(
    path: str, served_by_pass_through: bool
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.route_checks import RouteChecks
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import InitPassThroughEndpointHelpers

    app: Final = FastAPI()
    app.add_api_route("/built-in/models", lambda: {"built_in": True}, methods=["GET"])
    endpoint: Final = PassThroughGenericEndpoint(
        id="collides-with-built-in",
        path="/built-in/models",
        target="https://example.com",
        auth=True,
        include_subpath=True,
    )
    key_limited_to_inference_routes: Final = UserAPIKeyAuth(allowed_routes=["openai_routes"])

    try:
        await _register_pass_through_endpoint(endpoint=endpoint, app=app, premium_user=False, visited_endpoints=set())
        request: Final = _dispatched_request(app, "GET", path)
        served_by_builtin_handler: Final = RouteChecks.served_by_builtin_handler(request)
        classified: Final = (
            RouteChecks.is_auth_enforced_pass_through_route(
                path, "GET", served_by_builtin_handler=served_by_builtin_handler
            ),
            RouteChecks.is_llm_api_route(path, served_by_builtin_handler=served_by_builtin_handler),
        )
        try:
            inference_route_group_grants_it = RouteChecks.assert_key_allowed_routes_grant(
                route=path, valid_token=key_limited_to_inference_routes, request=request
            )
        except HTTPException:
            inference_route_group_grants_it = False
    finally:
        InitPassThroughEndpointHelpers.remove_endpoint_routes("collides-with-built-in")
        InitPassThroughEndpointHelpers.drop_llm_api_routes(frozenset({"/built-in/models", "/built-in/models/*"}))

    assert classified == (served_by_pass_through,) * 2, classified
    assert served_by_pass_through or inference_route_group_grants_it is False


@pytest.mark.parametrize(
    ("method", "path", "authorized_as_pass_through"),
    [
        ("POST", "/built-in/admin/reset", False),
        ("GET", "/built-in/admin/reset", True),
        ("GET", "/built-in/teams", False),
        ("GET", "/built-in/forwarded", True),
        ("GET", "/model-host/extractor", True),
    ],
)
@pytest.mark.asyncio
async def test_only_a_request_the_pass_through_handler_serves_is_authorized_as_pass_through(
    method: str, path: str, authorized_as_pass_through: bool
) -> None:
    from litellm.proxy.auth.route_checks import RouteChecks
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import InitPassThroughEndpointHelpers

    app: Final = FastAPI()
    app.add_api_route("/built-in/admin/reset", lambda: {"built_in": True}, methods=["POST"])
    app.add_api_route("/built-in/teams", lambda: {"built_in": True}, methods=["GET"])
    endpoints: Final = (
        PassThroughGenericEndpoint(
            id="other-method", path="/built-in/admin/reset", target="https://example.com", auth=True, methods=["GET"]
        ),
        PassThroughGenericEndpoint(
            id="parent", path="/built-in", target="https://example.com", auth=True, include_subpath=True
        ),
        PassThroughGenericEndpoint(
            id="apart", path="/model-host/extractor", target="https://example.com", auth=True, include_subpath=True
        ),
    )

    try:
        for endpoint in endpoints:
            await _register_pass_through_endpoint(
                endpoint=endpoint, app=app, premium_user=False, visited_endpoints=set()
            )
        served_by_builtin_handler: Final = RouteChecks.served_by_builtin_handler(_dispatched_request(app, method, path))
        classified: Final = (
            RouteChecks.is_auth_enforced_pass_through_route(
                path, method, served_by_builtin_handler=served_by_builtin_handler
            ),
            RouteChecks.is_llm_api_route(path, served_by_builtin_handler=served_by_builtin_handler),
        )
        forwarded: Final = RouteChecks.forwarded_pass_through_routes(
            path, served_by_builtin_handler=served_by_builtin_handler
        )
        classified_without_a_dispatched_request: Final = RouteChecks.is_auth_enforced_pass_through_route(
            path, method, served_by_builtin_handler=RouteChecks.served_by_builtin_handler(None)
        )
    finally:
        for endpoint in endpoints:
            InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint.id)
        InitPassThroughEndpointHelpers.drop_llm_api_routes(
            frozenset(route for endpoint in endpoints for route in (endpoint.path, f"{endpoint.path}/*"))
        )

    assert classified == (authorized_as_pass_through,) * 2, classified
    assert served_by_builtin_handler is False or forwarded == (path,), forwarded
    assert classified_without_a_dispatched_request is True
