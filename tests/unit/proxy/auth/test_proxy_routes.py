
from dotenv import load_dotenv

load_dotenv()
import io
import itertools

# this file is to test litellm/proxy

import asyncio
import logging
from typing import Final

import pytest
from fastapi import Request
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.datastructures import URL, Headers, QueryParams
from starlette.routing import Match

import litellm
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.proxy._types import (
    PROVIDER_PREFIXED_BATCH_AND_FILE_METHODS,
    PROVIDER_PREFIXED_BATCH_AND_FILE_ROUTES,
    LiteLLMRoutes,
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_utils import get_request_route
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.proxy_server import app
from litellm.types.utils import LlmProviders

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,  # Set the desired logging level
    format="%(asctime)s - %(levelname)s - %(message)s",
)


_PROVIDER_BATCH_AND_FILE_CALL_SUFFIXES: Final = (
    ("POST", "/v1/files"),
    ("GET", "/v1/files"),
    ("GET", "/v1/files/file-x"),
    ("DELETE", "/v1/files/file-x"),
    ("GET", "/v1/files/file-x/content"),
    ("POST", "/v1/batches"),
    ("GET", "/v1/batches"),
    ("GET", "/v1/batches/batch-x"),
    ("POST", "/v1/batches/batch-x/cancel"),
)


def _template_of_first_route_serving(method: str, path: str) -> str | None:
    scope: Final = {"type": "http", "method": method, "path": path, "root_path": "", "headers": [], "query_string": b""}
    return next((str(route.path) for route in app.router.routes if route.matches(scope)[0] == Match.FULL), None)


def test_every_known_providers_batch_and_file_paths_are_llm_routes_served_by_batch_and_file_handlers() -> None:
    providers: Final = (*(provider.value for provider in LlmProviders), *JSONProviderRegistry.list_providers())
    calls: Final = tuple(
        (method, f"/{provider}{suffix}")
        for provider, (method, suffix) in itertools.product(providers, _PROVIDER_BATCH_AND_FILE_CALL_SUFFIXES)
    )
    served_elsewhere: Final = tuple(
        (method, path, template)
        for method, path in calls
        if (template := _template_of_first_route_serving(method, path)) not in PROVIDER_PREFIXED_BATCH_AND_FILE_ROUTES
    )

    assert all(RouteChecks.is_llm_api_route(route=path) for _, path in calls)
    assert served_elsewhere == ()


def _methods_the_app_serves_on(template: str) -> frozenset[str]:
    return frozenset(
        itertools.chain.from_iterable(
            route.methods for route in app.router.routes if isinstance(route, APIRoute) and route.path == template
        )
    )


def test_the_provider_prefixed_batch_and_file_methods_are_the_ones_their_handlers_serve() -> None:
    assert {
        template: _methods_the_app_serves_on(template) for template in PROVIDER_PREFIXED_BATCH_AND_FILE_METHODS
    } == dict(PROVIDER_PREFIXED_BATCH_AND_FILE_METHODS)


@pytest.mark.parametrize(("method", "suffix"), _PROVIDER_BATCH_AND_FILE_CALL_SUFFIXES)
def test_batch_and_file_calls_under_a_name_that_is_no_provider_answer_400(method: str, suffix: str) -> None:
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    try:
        response: Final = TestClient(app).request(method, f"/not_a_provider{suffix}")
    finally:
        app.dependency_overrides.pop(user_api_key_auth)

    assert response.status_code == 400
    assert "Unknown provider: not_a_provider" in response.text


def test_routes_on_litellm_proxy():
    """
    Goal of this test: Test that we have all the critical OpenAI Routes on the Proxy server Fast API router


    this prevents accidentelly deleting /threads, or /batches etc
    """
    # Force-load lazy features so the test sees the full route set. Continue
    # on per-feature import failure — the assertion below still catches
    # missing-route regressions.
    import importlib

    from litellm.proxy._lazy_features import LAZY_FEATURES, loaded_lazy_modules

    already_loaded: Final = loaded_lazy_modules(app)
    for feat in LAZY_FEATURES:
        if feat.module_path in already_loaded:
            continue
        try:
            module = importlib.import_module(feat.module_path)
            feat.register_fn(app, module)
        except Exception as exc:
            print(f"warning: failed to force-load {feat.name}: {exc}")

    _all_routes = []
    for route in app.routes:

        _path_as_str = str(route.path)
        if ":path" in _path_as_str:
            # remove the :path
            _path_as_str = _path_as_str.replace(":path", "")
        _all_routes.append(_path_as_str)

    print("ALL ROUTES on LiteLLM Proxy:", _all_routes)
    print("\n\n")
    print("ALL OPENAI ROUTES:", LiteLLMRoutes.openai_routes.value)

    for route in (*LiteLLMRoutes.openai_routes.value, *PROVIDER_PREFIXED_BATCH_AND_FILE_ROUTES):
        # realtime routes - /realtime?model=gpt-4o
        if "realtime" in route:
            assert "/realtime" in _all_routes
        # wildcard patterns like /containers/* - check that base path exists
        elif RouteChecks._is_wildcard_pattern(pattern=route):
            # For wildcard patterns, check that the base path (without * and trailing /) exists
            base_path = route[:-1].rstrip(
                "/"
            )  # Remove the trailing * and any trailing /
            # Check if base path exists (e.g., /containers or /v1/containers)
            assert (
                base_path in _all_routes
            ), f"Wildcard pattern {route} requires base path {base_path} to exist"
        else:
            assert route.replace(":path", "") in _all_routes


@pytest.mark.parametrize(
    "route,expected",
    [
        # Test exact matches
        ("/chat/completions", True),
        ("/v1/chat/completions", True),
        ("/embeddings", True),
        ("/v1/models", True),
        ("/utils/token_counter", True),
        # Test routes with placeholders
        ("/engines/gpt-4/chat/completions", True),
        ("/openai/deployments/gpt-3.5-turbo/chat/completions", True),
        ("/threads/thread_49EIN5QF32s4mH20M7GFKdlZ", True),
        ("/v1/threads/thread_49EIN5QF32s4mH20M7GFKdlZ", True),
        ("/threads/thread_49EIN5QF32s4mH20M7GFKdlZ/messages", True),
        ("/v1/threads/thread_49EIN5QF32s4mH20M7GFKdlZ/runs", True),
        ("/v1/batches/123456", True),
        # Test non-OpenAI routes
        ("/some/random/route", False),
        ("/v2/chat/completions", False),
        ("/threads/invalid/format", False),
        ("/v1/non_existent_endpoint", False),
        # Bedrock Pass Through Routes
        ("/bedrock/model/cohere.command-r-v1:0/converse", True),
        ("/vertex-ai/model/text-embedding-004/embeddings", True),
        # LiteLLM native RAG routes
        ("/rag/ingest", True),
        ("/v1/rag/ingest", True),
        ("/rag/query", True),
        ("/v1/rag/query", True),
    ],
)
def test_is_llm_api_route(route: str, expected: bool):
    assert RouteChecks.is_llm_api_route(route) == expected


# Test-case for routes that are similar but should return False
@pytest.mark.parametrize(
    "route",
    [
        "/v1/threads/thread_id/invalid",
        "/threads/thread_id/invalid",
        "/v1/batches/123/invalid",
        "/engines/model/invalid/completions",
    ],
)
def test_is_llm_api_route_similar_but_false(route: str):
    assert RouteChecks.is_llm_api_route(route) is False


def test_anthropic_api_routes():
    # allow non proxy admins to call anthropic api routes
    assert RouteChecks.is_llm_api_route(route="/v1/messages") is True


def create_request(path: str, base_url: str = "http://testserver") -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "scheme": "http",
            "server": ("testserver", 80),
            "path": path,
            "query_string": b"",
            "headers": Headers().raw,
            "client": ("testclient", 50000),
            "root_path": URL(base_url).path,
        }
    )


def test_get_request_route_with_base_url():
    request = create_request(
        path="/genai/chat/completions", base_url="http://testserver/genai"
    )
    result = get_request_route(request)
    assert result == "/chat/completions"


def test_get_request_route_without_base_url():
    request = create_request("/chat/completions")
    result = get_request_route(request)
    assert result == "/chat/completions"


def test_get_request_route_with_nested_path():
    request = create_request(path="/embeddings", base_url="http://testserver/ishaan")
    result = get_request_route(request)
    assert result == "/embeddings"


def test_get_request_route_with_query_params():
    request = create_request(path="/genai/test", base_url="http://testserver/genai")
    request.scope["query_string"] = b"param=value"
    result = get_request_route(request)
    assert result == "/test"


def test_get_request_route_with_base_url_not_at_start():
    request = create_request("/api/genai/test")
    result = get_request_route(request)
    assert result == "/api/genai/test"


def _create_request_with_host_header(path: str, host_header: str) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "scheme": "http",
            "server": ("localhost", 4000),
            "path": path,
            "query_string": b"",
            "headers": [(b"host", host_header.encode())],
            "client": ("127.0.0.1", 50000),
            "root_path": "",
        }
    )


@pytest.mark.parametrize(
    "host_header",
    [
        "localhost/?x=1",
        "localhost:4000/?x=1",
        "localhost/#test",
        "localhost:4000/#test",
    ],
)
def test_get_request_route_not_bypassed_by_malformed_host(host_header: str):
    for protected_path in [
        "/health",
        "/user/new",
        "/key/generate",
        "/get/internal_user_settings",
    ]:
        request = _create_request_with_host_header(
            path=protected_path, host_header=host_header
        )
        result = get_request_route(request)
        assert (
            result == protected_path
        ), f"Host: {host_header!r} caused route {protected_path!r} to resolve as {result!r}"


# ---------------------------------------------------------------------------
# Regression tests for variant call sites that previously read request.url.path
# (Host-derived) instead of the ASGI scope path. Each test sends a Host header
# crafted to collapse url.path to a substring the call site's decision logic
# would match on, while scope["path"] is the real (unmatching) route.
# ---------------------------------------------------------------------------

_BYPASS_HOSTS = [
    "localhost/?x=1",
    "localhost:4000/?x=1",
    "localhost/#test",
    "localhost:4000/#test",
]


def _is_assistants(req):
    return RouteChecks._is_assistants_api_request(req)


def _metadata_var_name(req):
    from litellm.proxy.litellm_pre_call_utils import get_metadata_variable_name

    return get_metadata_variable_name(req)


def _vector_store_id_in_path(req):
    from litellm.proxy.common_utils.http_parsing_utils import (
        _add_vector_store_id_from_path,
    )

    data: dict = {}
    _add_vector_store_id_from_path(request_data=data, request=req)
    return "vector_store_id" in data


# (label, scope_path, host_suffix_template, predicate, expected) — host_suffix_template
# receives the host_header via %s substitution. The predicate is invoked on a Request
# whose scope["path"] is scope_path and whose Host header is the formatted suffix.
#
# The MCP entries (well_known_mcp_bypass, pkce_token_suffix) call
# get_request_route directly rather than the surrounding production handler
# (MCPRequestHandler.process_mcp_request / _mcp_oauth_user_api_key_auth) —
# those handlers require an ASGI scope plus MCP state to invoke, and the call
# sites do nothing with the path except feed it to this helper. The helper-
# level assertion is the relevant signal.
_CALL_SITES = [
    ("assistants_classification", "/key/generate", "%s/thread", _is_assistants, False),
    (
        "metadata_variable_name",
        "/chat/completions",
        "%s/thread",
        _metadata_var_name,
        "metadata",
    ),
    (
        "vector_store_id_extraction",
        "/key/generate",
        "%s/vector_stores/x/files",
        _vector_store_id_in_path,
        False,
    ),
    (
        "well_known_mcp_bypass",
        "/mcp/tools/call",
        "/.well-known/%s",
        lambda r: get_request_route(r).startswith("/.well-known/"),
        False,
    ),
    (
        "pkce_token_suffix",
        "/mcp/server-id/token",
        "%s",
        lambda r: get_request_route(r).rstrip("/").lower().endswith("/token"),
        True,
    ),
    (
        "spend_logs_v2_classification",
        "/spend/logs",
        "%s/spend/logs/v2",
        lambda r: "/spend/logs/v2" in get_request_route(r),
        False,
    ),
    ("health_route_echo", "/test", "%s", lambda r: get_request_route(r), "/test"),
]


@pytest.mark.parametrize("host_header", _BYPASS_HOSTS)
@pytest.mark.parametrize(
    "label,scope_path,host_suffix_template,predicate,expected",
    _CALL_SITES,
    ids=[c[0] for c in _CALL_SITES],
)
def test_call_site_uses_scope_path(
    label, scope_path, host_suffix_template, predicate, expected, host_header
):
    """Each call site that previously read request.url.path must now make its
    decision against scope["path"]. The Host header is crafted so url.path
    would resolve to a value that flips the decision under the old code."""
    request = _create_request_with_host_header(
        path=scope_path, host_header=host_suffix_template % host_header
    )
    assert predicate(request) == expected
