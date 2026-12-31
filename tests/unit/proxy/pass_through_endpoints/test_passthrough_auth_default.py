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

from collections.abc import Awaitable, Callable, Iterator
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
import respx

import litellm
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.routing import Match

from litellm.caching.dual_cache import DualCache
from litellm.proxy._lazy_features import LazyFeature, attach_lazy_features, reserve_lazy_slot
from litellm.proxy._types import (
    LiteLLMRoutes,
    LitellmUserRoles,
    PassThroughGenericEndpoint,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_utils import pass_through_request_is_open
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import (
    get_api_key,
    run_centralized_common_checks,
    user_api_key_auth,
    user_api_key_auth_builder,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

from litellm.proxy.auth.user_api_key_auth import pass_through_auth_off, pass_through_key
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    InitPassThroughEndpointHelpers,
    _register_pass_through_endpoint,
)
from litellm.proxy.proxy_server import hash_token, openai_exception_handler
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_ENDPOINT_MARKER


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


_MISSING: Final = "missing"

_AUTH_SPELLINGS: Final[tuple[tuple[object, bool], ...]] = (
    (True, True),
    ("true", True),
    ("True", True),
    ("TRUE", True),
    ("TrUe", True),
    ("yes", True),
    ("YeS", True),
    ("y", True),
    ("on", True),
    ("t", True),
    ("1", True),
    (1, True),
    (1.0, True),
    (None, False),
    ("", False),
    ("maybe", False),
    (2, False),
    ([], False),
    (False, False),
    ("false", False),
    ("FALSE", False),
    ("  false ", False),
    ("  true ", False),
    ("no", False),
    ("n", False),
    ("off", False),
    ("f", False),
    ("0", False),
    (0, False),
    (0.0, False),
)
_ROW_IDS: Final[tuple[str, ...]] = tuple(f"{type(auth).__name__}-{auth!r}" for auth, _ in _AUTH_SPELLINGS)
_KEY_STUB: Final = "stub-key-a"
_MASTER_KEY_STUB: Final = "stub-master-key-a"
_ENDPOINT_ID: Final = "auth-spelling"
_ROUTE: Final = "/auth-spelling"
_UPSTREAM: Final = "http://127.0.0.1:9/auth-spelling"


def _configured_pass_through_handler() -> None:
    return None


setattr(_configured_pass_through_handler, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)


def _endpoint(auth: object) -> dict[str, object]:
    raw: Final[dict[str, object]] = {"id": _ENDPOINT_ID, "path": _ROUTE, "target": _UPSTREAM}
    return raw if auth == _MISSING else raw | {"auth": auth}


@pytest.fixture
def registry_cleanup() -> Iterator[None]:
    yield
    InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id=_ENDPOINT_ID)


@pytest.mark.parametrize(("auth", "key_required"), [*_AUTH_SPELLINGS, (_MISSING, True)], ids=[*_ROW_IDS, "missing"])
def test_runtime_check_reads_every_spelling_of_auth_the_way_registration_does(auth: object, key_required: bool) -> None:
    is_open: Final = pass_through_request_is_open(
        [_endpoint(auth)], _ROUTE, Request(scope={"type": "http", "method": "GET", "endpoint": _configured_pass_through_handler}),
    )

    assert is_open is not key_required


@pytest.mark.asyncio
@pytest.mark.parametrize(("auth", "key_required"), [*_AUTH_SPELLINGS, (_MISSING, True)], ids=[*_ROW_IDS, "missing"])
async def test_a_keyless_request_gets_the_same_answer_for_every_spelling_of_auth(
    registry_cleanup: None,
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    auth: object,
    key_required: bool,
) -> None:
    app: Final = FastAPI(exception_handlers={ProxyException: openai_exception_handler})
    endpoint: Final = _endpoint(auth)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", _MASTER_KEY_STUB)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"pass_through_endpoints": [endpoint]})
    await _register_pass_through_endpoint(endpoint=endpoint, app=app, premium_user=False, visited_endpoints=set())
    upstream: Final = respx_mock.get(_UPSTREAM).respond(json={"from": "upstream"})

    with TestClient(app) as client:
        response: Final = client.get(_ROUTE)

    assert response.status_code == (401 if key_required else 200), response.text
    assert upstream.called is not key_required


def _stored_row(endpoint: dict[str, object] | PassThroughGenericEndpoint) -> dict[str, object]:
    return endpoint.model_dump(exclude_unset=True) if isinstance(endpoint, PassThroughGenericEndpoint) else endpoint


async def _dispatched_request(
    monkeypatch: pytest.MonkeyPatch, *endpoints: dict[str, object] | PassThroughGenericEndpoint, route: str = _ROUTE
) -> Request:
    from litellm.proxy import proxy_server

    for name, value in {
        "prisma_client": None,
        "user_api_key_cache": DualCache(),
        "general_settings": {"pass_through_endpoints": [_stored_row(endpoint) for endpoint in endpoints]},
        "llm_router": None,
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
        "master_key": _MASTER_KEY_STUB,
    }.items():
        monkeypatch.setattr(proxy_server, name, value)
    app: Final = FastAPI()
    for endpoint in endpoints:
        await _register_pass_through_endpoint(endpoint=endpoint, app=app, premium_user=False, visited_endpoints=set())
    handler: Final = next(
        api_route.endpoint
        for api_route in app.routes
        if isinstance(api_route, APIRoute) and api_route.path_regex.match(route) is not None
    )
    return Request(
        scope={
            "type": "http",
            "method": "GET",
            "path": route,
            "headers": [],
            "query_string": b"",
            "client": ("127.0.0.1", 50000),
            "endpoint": handler,
        }
    )


async def _run_checks_as(key: UserAPIKeyAuth, request: Request) -> None:
    await run_centralized_common_checks(
        user_api_key_auth_obj=key, request=request, request_data={}, route=request.url.path
    )


def _internal_user_key(**fields: object) -> UserAPIKeyAuth:
    return UserAPIKeyAuth.model_validate(
        {"token": "test-token", "user_id": "u1", "user_role": LitellmUserRoles.INTERNAL_USER, **fields}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("auth", "grant_required"), [*_AUTH_SPELLINGS, (_MISSING, False)], ids=[*_ROW_IDS, "missing"])
async def test_a_non_admin_key_needs_a_grant_for_every_spelling_that_requires_auth(
    registry_cleanup: None, monkeypatch: pytest.MonkeyPatch, auth: object, grant_required: bool
) -> None:
    request: Final = await _dispatched_request(monkeypatch, _endpoint(auth))

    async def run_checks() -> None:
        await _run_checks_as(_internal_user_key(), request)

    if grant_required:
        with pytest.raises(HTTPException) as raised:
            await run_checks()
        assert raised.value.status_code == 403
    else:
        await run_checks()


@pytest.mark.asyncio
@pytest.mark.parametrize(("auth", "status"), [(_MISSING, 403), (False, 200)], ids=["auth-missing", "auth-false"])
@pytest.mark.parametrize(
    "key_fields",
    [{"allowed_ips": ["10.255.255.1"]}, {"metadata": {"denied_passthrough_routes": [_ROUTE]}}],
    ids=["ip-not-allowed", "route-denied"],
)
async def test_a_key_the_proxy_refuses_elsewhere_is_refused_on_the_own_path_unless_auth_is_false(
    registry_cleanup: None, monkeypatch: pytest.MonkeyPatch, auth: object, status: int, key_fields: dict[str, object]
) -> None:
    request: Final = await _dispatched_request(monkeypatch, _endpoint(auth))

    try:
        await _run_checks_as(_internal_user_key(**key_fields), request)
        answered = 200
    except HTTPException as refused:
        answered = refused.status_code

    assert answered == status


@pytest.mark.asyncio
@pytest.mark.parametrize(("stored_auth", "status"), [(_MISSING, 200), (True, 403)], ids=["auth-missing", "auth-true"])
async def test_a_stored_entry_without_auth_admits_a_plain_key_like_a_config_entry(
    registry_cleanup: None, monkeypatch: pytest.MonkeyPatch, stored_auth: object, status: int
) -> None:
    request: Final = await _dispatched_request(
        monkeypatch, PassThroughGenericEndpoint.model_validate(_endpoint(stored_auth))
    )

    try:
        await _run_checks_as(_internal_user_key(), request)
        answered = 200
    except HTTPException as refused:
        answered = refused.status_code
    except ProxyException as refused:
        answered = int(refused.code)

    assert answered == status


_OVERLAP_ID: Final = "auth-spelling-overlap"


@pytest.fixture
def overlap_cleanup(registry_cleanup: None) -> Iterator[None]:
    yield
    InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id=_OVERLAP_ID)


_SHADOWED_ROUTE: Final = f"{_ROUTE}/locked"


def _entries(shadowed: bool) -> tuple[tuple[dict[str, object], ...], str]:
    if not shadowed:
        return (_endpoint(_MISSING),), _ROUTE
    open_parent: Final = _endpoint(False) | {"include_subpath": True}
    child_without_auth: Final[dict[str, object]] = {"id": _OVERLAP_ID, "path": _SHADOWED_ROUTE, "target": _UPSTREAM}
    return (open_parent, child_without_auth), _SHADOWED_ROUTE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_fields", "status"), [({}, 200), ({"allowed_ips": ["10.255.255.1"]}, 403)], ids=["plain", "ip-not-allowed"]
)
async def test_an_entry_without_auth_under_an_open_include_subpath_entry_admits_any_key_with_the_checks(
    overlap_cleanup: None, monkeypatch: pytest.MonkeyPatch, key_fields: dict[str, object], status: int
) -> None:
    entries, route = _entries(shadowed=True)
    request: Final = await _dispatched_request(monkeypatch, *entries, route=route)

    try:
        await _run_checks_as(_internal_user_key(**key_fields), request)
        answered = 200
    except HTTPException as refused:
        answered = refused.status_code
    except ProxyException as refused:
        answered = int(refused.code)

    assert answered == status


@pytest.mark.asyncio
@pytest.mark.parametrize("shadowed", [False, True], ids=["own-entry", "under-open-include-subpath-entry"])
@pytest.mark.parametrize(("max_budget", "refused"), [(0.0, True), (10.0, False)], ids=["over-budget", "under-budget"])
async def test_a_key_over_its_own_budget_is_refused_on_the_own_path_of_an_entry_without_auth(
    overlap_cleanup: None, monkeypatch: pytest.MonkeyPatch, max_budget: float, refused: bool, shadowed: bool
) -> None:
    from litellm.proxy import proxy_server

    entries, route = _entries(shadowed)
    request: Final = await _dispatched_request(monkeypatch, *entries, route=route)
    api_key: Final = "sk-own-path-budget-test"
    key_cache: Final = UserApiKeyCache()
    await key_cache.async_set_cache(
        key=AuthObject.virtual_key(hash_token(api_key)),
        value=UserAPIKeyAuth(
            api_key=api_key,
            token=hash_token(api_key),
            user_role=LitellmUserRoles.INTERNAL_USER,
            max_budget=max_budget,
            spend=0.0,
        ),
        model_type=UserAPIKeyAuth,
    )
    logging_obj: Final = MagicMock()
    logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    logging_obj.budget_alerts = AsyncMock()
    logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    for name, value in {
        "prisma_client": MagicMock(),
        "user_api_key_cache": key_cache,
        "proxy_logging_obj": logging_obj,
        "llm_model_list": [],
        "open_telemetry_logger": None,
        "model_max_budget_limiter": MagicMock(),
    }.items():
        monkeypatch.setattr(proxy_server, name, value)

    try:
        await user_api_key_auth_builder(
            request=request,
            api_key=f"Bearer {api_key}",
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data={},
        )
        answered = "admitted"
    except ProxyException as refusal:
        answered = refusal.type

    assert answered == ("budget_exceeded" if refused else "admitted")


@pytest.mark.asyncio
@pytest.mark.parametrize(("max_budget", "refused"), [(0.0, True), (10.0, False)], ids=["over-budget", "under-budget"])
async def test_a_custom_auth_key_over_its_own_budget_is_refused_on_the_own_path_of_an_entry_without_auth(
    registry_cleanup: None, monkeypatch: pytest.MonkeyPatch, max_budget: float, refused: bool
) -> None:
    from litellm.proxy import proxy_server

    endpoint: Final = _endpoint(_MISSING)
    request: Final = await _dispatched_request(monkeypatch, endpoint)
    monkeypatch.setattr(proxy_server, "user_custom_auth", MagicMock())
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"pass_through_endpoints": [endpoint], "custom_auth_run_common_checks": True},
    )
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock(budget_alerts=AsyncMock()))
    key: Final = _internal_user_key(max_budget=max_budget, spend=0.0).model_copy(
        update={"authenticated_by_custom_auth": True}
    )

    try:
        await _run_checks_as(key, request)
        answered = "admitted"
    except litellm.BudgetExceededError:
        answered = "budget_exceeded"

    assert answered == ("budget_exceeded" if refused else "admitted")


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_false_first", [True, False], ids=["auth-false-first", "auth-missing-first"])
async def test_a_key_reaches_a_path_shared_by_an_entry_without_auth_and_an_auth_false_entry(
    overlap_cleanup: None, monkeypatch: pytest.MonkeyPatch, auth_false_first: bool
) -> None:
    without_auth: Final = _endpoint(_MISSING)
    auth_false: Final = _endpoint(False) | {"id": _OVERLAP_ID}
    entries: Final = (auth_false, without_auth) if auth_false_first else (without_auth, auth_false)
    request: Final = await _dispatched_request(monkeypatch, *entries)

    try:
        await _run_checks_as(_internal_user_key(), request)
        answered = 200
    except ProxyException as refused:
        answered = int(refused.code)

    assert answered == 200


@pytest.mark.asyncio
async def test_an_entry_without_auth_still_needs_a_grant_below_its_own_path(
    registry_cleanup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sub_route: Final = f"{_ROUTE}/sub"
    request: Final = await _dispatched_request(
        monkeypatch, _endpoint(_MISSING) | {"include_subpath": True}, route=sub_route
    )

    with pytest.raises(ProxyException) as raised:
        await _run_checks_as(_internal_user_key(), request)
    granted: Final = _internal_user_key(metadata={"allowed_passthrough_routes": [sub_route]})
    await _run_checks_as(granted, request)

    assert raised.value.code == "401"


@pytest.mark.asyncio
@pytest.mark.parametrize(("auth", "enforced"), [*_AUTH_SPELLINGS, (_MISSING, False)], ids=[*_ROW_IDS, "missing"])
async def test_registration_enforces_every_spelling_of_auth_the_same_way_on_both_routes(
    registry_cleanup: None, auth: object, enforced: bool
) -> None:
    endpoint: Final = _endpoint(auth) | {"include_subpath": True}
    await _register_pass_through_endpoint(endpoint=endpoint, app=FastAPI(), premium_user=False, visited_endpoints=set())

    for route in (_ROUTE, f"{_ROUTE}/sub"):
        registered: Final = InitPassThroughEndpointHelpers.get_registered_pass_through_route(route=route, method="GET")
        assert registered is not None
        assert registered["auth"] is enforced
    assert (_ROUTE in LiteLLMRoutes.openai_routes.value) is enforced
    assert (f"{_ROUTE}/*" in LiteLLMRoutes.openai_routes.value) is enforced


_SPLIT_ROUTE: Final = "/split-methods"
_OPEN_GET: Final = {"id": "split-get", "path": _SPLIT_ROUTE, "target": _UPSTREAM, "methods": ["GET"], "auth": False}
_CLOSED_POST: Final = {"id": "split-post", "path": _SPLIT_ROUTE, "target": _UPSTREAM, "methods": ["POST"], "auth": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entries", [[_OPEN_GET, _CLOSED_POST], [_CLOSED_POST, _OPEN_GET]], ids=["open-first", "closed-first"]
)
@pytest.mark.parametrize(("method", "status"), [("GET", 200), ("POST", 401)])
async def test_entries_sharing_a_path_are_read_per_method(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    entries: list[dict[str, object]],
    method: str,
    status: int,
) -> None:
    app: Final = FastAPI(exception_handlers={ProxyException: openai_exception_handler})
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", _MASTER_KEY_STUB)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"pass_through_endpoints": entries})
    for entry in entries:
        await _register_pass_through_endpoint(endpoint=entry, app=app, premium_user=False, visited_endpoints=set())
    respx_mock.route(url=_UPSTREAM).respond(json={"from": "upstream"})

    try:
        with TestClient(app) as client:
            response: Final = client.request(method, _SPLIT_ROUTE, json={})
    finally:
        for entry in entries:
            InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id=str(entry["id"]))

    assert response.status_code == status, response.text


@pytest.mark.parametrize(
    ("entry", "key_required"),
    [(_OPEN_GET, True), ({"path": _SPLIT_ROUTE, "target": _UPSTREAM, "auth": False}, False)],
    ids=["entry-with-methods", "entry-without-methods"],
)
def test_a_request_without_a_method_matches_only_an_entry_without_methods(
    entry: dict[str, object], key_required: bool
) -> None:
    is_open: Final = pass_through_request_is_open(
        [entry],
        _SPLIT_ROUTE,
        Request(scope={"type": "http", "headers": [], "endpoint": _configured_pass_through_handler}),
    )

    assert is_open is not key_required


@pytest.mark.parametrize(("method", "expected"), [("GET", "get-key-stub"), ("POST", "post-key-stub")])
def test_the_key_header_is_read_from_the_entry_for_the_request_method(method: str, expected: str) -> None:
    entries: Final = [
        _OPEN_GET | {"headers": {"litellm_user_api_key": "x-get-key"}},
        _CLOSED_POST | {"headers": {"litellm_user_api_key": "x-post-key"}},
    ]
    request: Final = Request(
        scope={
            "type": "http",
            "method": method,
            "path": _SPLIT_ROUTE,
            "headers": [(b"x-get-key", b"get-key-stub"), (b"x-post-key", b"post-key-stub")],
            "endpoint": _configured_pass_through_handler,
        }
    )

    api_key, _ = get_api_key(
        custom_litellm_key_header=None,
        api_key="",
        azure_api_key_header=None,
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        pass_through_endpoints=entries,
        route=_SPLIT_ROUTE,
        request=request,
    )

    assert api_key == expected


_OPEN_ANY_METHOD: Final = {"id": "split-any", "path": _SPLIT_ROUTE, "target": _UPSTREAM, "auth": False}
_CLOSED_GET: Final = {
    "id": "split-closed-get",
    "path": _SPLIT_ROUTE,
    "target": _UPSTREAM,
    "methods": ["GET"],
    "auth": True,
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entries",
    [[_OPEN_ANY_METHOD, _CLOSED_GET], [_CLOSED_GET, _OPEN_ANY_METHOD]],
    ids=["open-first", "closed-first"],
)
@pytest.mark.parametrize(("method", "key_required"), [("GET", True), ("POST", False)])
async def test_overlapping_entries_with_different_auth_keep_auth_on(
    entries: list[dict[str, object]], method: str, key_required: bool
) -> None:
    is_open: Final = pass_through_request_is_open(
        entries,
        _SPLIT_ROUTE,
        Request(
            scope={
                "type": "http",
                "method": method,
                "path": _SPLIT_ROUTE,
                "headers": [],
                "endpoint": _configured_pass_through_handler,
            }
        ),
    )

    assert is_open is not key_required


_REGISTERED_OPEN_ANY_METHOD: Final = {"endpoint_id": "split-any", "path": _SPLIT_ROUTE, "type": "exact", "auth": False}
_REGISTERED_CLOSED_GET: Final = {
    "endpoint_id": "split-closed-get",
    "path": _SPLIT_ROUTE,
    "type": "exact",
    "auth": True,
    "methods": ["GET"],
}


@pytest.mark.parametrize("closed_first", [False, True], ids=["open-first", "closed-first"])
@pytest.mark.parametrize(("method", "grant_required"), [("GET", True), ("POST", False)])
def test_overlapping_entries_with_different_auth_keep_the_route_grant_check(
    monkeypatch: pytest.MonkeyPatch, closed_first: bool, method: str, grant_required: bool
) -> None:
    entries: Final = [
        (f"split-any:exact:{_SPLIT_ROUTE}", _REGISTERED_OPEN_ANY_METHOD),
        (f"split-closed-get:exact:{_SPLIT_ROUTE}:GET", _REGISTERED_CLOSED_GET),
    ]
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
        dict(reversed(entries) if closed_first else entries),
    )
    key_without_grant: Final = UserAPIKeyAuth(user_id="split-user", allowed_routes=["llm_api_routes"])
    request: Final = Request(scope={"type": "http", "method": method, "path": _SPLIT_ROUTE, "headers": []})

    try:
        allowed = RouteChecks.is_virtual_key_allowed_to_call_route(
            route=_SPLIT_ROUTE, valid_token=key_without_grant, request=request
        )
    except HTTPException:
        allowed = False

    assert RouteChecks.is_auth_enforced_pass_through_route(route=_SPLIT_ROUTE, method=method) is grant_required
    assert allowed is not grant_required


@pytest.mark.parametrize(("method", "key_required"), [("HEAD", False), ("GET", False), ("POST", True)])
def test_a_head_request_reads_the_entry_for_get(method: str, key_required: bool) -> None:
    open_get: Final = {"id": "open-get", "path": _SPLIT_ROUTE, "target": _UPSTREAM, "methods": ["GET"], "auth": False}
    closed_post: Final = {"id": "closed-post", "path": _SPLIT_ROUTE, "target": _UPSTREAM, "methods": ["POST"]}
    is_open: Final = pass_through_request_is_open(
        [open_get, closed_post],
        _SPLIT_ROUTE,
        Request(
            scope={
                "type": "http",
                "method": method,
                "path": _SPLIT_ROUTE,
                "headers": [],
                "endpoint": _configured_pass_through_handler,
            }
        ),
    )

    assert is_open is not key_required


@pytest.mark.parametrize(("method", "grant_required"), [("HEAD", True), ("GET", True), ("POST", False)])
def test_a_head_request_keeps_the_route_grant_check_of_a_get_entry(
    monkeypatch: pytest.MonkeyPatch, method: str, grant_required: bool
) -> None:
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
        {f"split-closed-get:exact:{_SPLIT_ROUTE}:GET": _REGISTERED_CLOSED_GET},
    )

    assert RouteChecks.is_auth_enforced_pass_through_route(route=_SPLIT_ROUTE, method=method) is grant_required


@pytest.mark.parametrize(("with_head_entry", "served_by"), [(True, "split-head"), (False, None)])
def test_a_head_request_is_forwarded_by_its_own_entry(
    monkeypatch: pytest.MonkeyPatch, with_head_entry: bool, served_by: str | None
) -> None:
    head_entry: Final = {"endpoint_id": "split-head", "path": _SPLIT_ROUTE, "type": "exact", "methods": ["HEAD"]}
    routes: Final = {f"split-closed-get:exact:{_SPLIT_ROUTE}:GET": _REGISTERED_CLOSED_GET}
    if with_head_entry:
        routes[f"split-head:exact:{_SPLIT_ROUTE}:HEAD"] = head_entry
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes", routes
    )

    found: Final = InitPassThroughEndpointHelpers.get_registered_pass_through_route(route=_SPLIT_ROUTE, method="HEAD")

    assert (found or {}).get("endpoint_id") == served_by


def test_an_open_head_entry_serves_head_next_to_a_protected_get_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    open_head: Final = {
        "id": "open-head",
        "path": _SPLIT_ROUTE,
        "target": _UPSTREAM,
        "methods": ["HEAD"],
        "auth": False,
    }
    is_open: Final = pass_through_request_is_open(
        [_CLOSED_GET, open_head],
        _SPLIT_ROUTE,
        Request(
            scope={
                "type": "http",
                "method": "HEAD",
                "path": _SPLIT_ROUTE,
                "headers": [],
                "endpoint": _configured_pass_through_handler,
            }
        ),
    )
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
        {
            f"split-closed-get:exact:{_SPLIT_ROUTE}:GET": _REGISTERED_CLOSED_GET,
            f"open-head:exact:{_SPLIT_ROUTE}:HEAD": {
                "endpoint_id": "open-head",
                "path": _SPLIT_ROUTE,
                "type": "exact",
                "auth": False,
                "methods": ["HEAD"],
            },
        },
    )

    assert is_open
    assert RouteChecks.is_auth_enforced_pass_through_route(route=_SPLIT_ROUTE, method="HEAD") is False


def test_the_route_grant_check_reads_lowercase_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
        {f"split-closed-post:exact:{_SPLIT_ROUTE}:post": {**_REGISTERED_CLOSED_GET, "methods": ["post"]}},
    )

    assert RouteChecks.is_auth_enforced_pass_through_route(route=_SPLIT_ROUTE, method="POST") is True


def _builtin_handler(served: list[UserAPIKeyAuth]) -> Callable[..., Awaitable[dict[str, str]]]:
    async def builtin(user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth)) -> dict[str, str]:
        served.append(user_api_key_dict)
        return {"served_by": "builtin"}

    return builtin


def _builtin_app(builtin_path: str, served: list[UserAPIKeyAuth]) -> FastAPI:
    app: Final = FastAPI(exception_handlers={ProxyException: openai_exception_handler})
    app.add_api_route(builtin_path, _builtin_handler(served), methods=["GET", "POST"])
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("builtin_path", "entry_path"),
    [
        ("/builtin/same-path", "/builtin/same-path"),
        ("/builtin/{item_id}", "/builtin/abc"),
        ("/wild/{endpoint:path}", "/wild/v1/x"),
    ],
    ids=["same-path", "placeholder", "path-wildcard"],
)
@pytest.mark.parametrize("method", ["GET", "POST"])
async def test_an_open_entry_at_a_builtin_path_does_not_open_the_builtin_handler(
    registry_cleanup: None,
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    builtin_path: str,
    entry_path: str,
    method: str,
) -> None:
    served: Final[list[UserAPIKeyAuth]] = []
    app: Final = _builtin_app(builtin_path, served)
    entry: Final = {"id": _ENDPOINT_ID, "path": entry_path, "target": _UPSTREAM, "auth": False}
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", _MASTER_KEY_STUB)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"pass_through_endpoints": [entry]})
    await _register_pass_through_endpoint(endpoint=entry, app=app, premium_user=False, visited_endpoints=set())
    upstream: Final = respx_mock.route(url=_UPSTREAM).respond(json={"from": "upstream"})

    with TestClient(app) as client:
        response: Final = client.request(method, entry_path, json={})

    assert response.status_code == 401, response.text
    assert served == []
    assert not upstream.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("builtin_first", "served_by"), [(True, "builtin"), (False, "configured")], ids=["builtin-first", "default"]
)
async def test_an_open_entry_under_a_lazily_loaded_builtin_is_open_only_where_its_own_route_serves(
    registry_cleanup: None,
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    builtin_first: bool,
    served_by: str,
) -> None:
    monkeypatch.delenv("LITELLM_DISABLE_LAZY_ROUTES", raising=False)
    monkeypatch.setenv("LITELLM_BUILTIN_PASS_THROUGH_ROUTES_FIRST", str(builtin_first).lower())
    served: Final[list[UserAPIKeyAuth]] = []

    def register(app_: FastAPI, module: object) -> None:
        app_.add_api_route("/lazy-builtin/{endpoint:path}", _builtin_handler(served), methods=["GET", "POST"])

    feature: Final = LazyFeature(
        name="lazy-builtin", module_path="json", path_prefixes=("/lazy-builtin/",), register_fn=register
    )
    app: Final = FastAPI(exception_handlers={ProxyException: openai_exception_handler})
    reserve_lazy_slot(app, feature.name, features=(feature,))
    attach_lazy_features(app, (feature,))
    entry: Final = {"id": _ENDPOINT_ID, "path": "/lazy-builtin/v1/x", "target": _UPSTREAM, "auth": False}
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", _MASTER_KEY_STUB)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"pass_through_endpoints": [entry]})
    await _register_pass_through_endpoint(endpoint=entry, app=app, premium_user=False, visited_endpoints=set())
    upstream: Final = respx_mock.get(_UPSTREAM).respond(json={"from": "upstream"})

    with TestClient(app) as client:
        response: Final = client.get("/lazy-builtin/v1/x")

    assert response.status_code == (401 if served_by == "builtin" else 200), response.text
    assert served == []
    assert upstream.called is (served_by == "configured")


def _routed_request(app: FastAPI, method: str, path: str) -> Request:
    scope: Final = {"type": "http", "method": method, "path": path, "root_path": "", "headers": [], "query_string": b""}
    child_scope: Final = next(
        child for match, child in (route.matches(scope) for route in app.router.routes) if match is Match.FULL
    )
    return Request(scope={**scope, **child_scope})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry_auth", "builtin_at_path", "checked"),
    [(_MISSING, True, True), (False, False, False)],
    ids=["builtin-entry-without-auth", "configured-open-entry"],
)
async def test_an_entry_at_a_builtin_path_never_skips_the_builtin_common_checks(
    registry_cleanup: None, monkeypatch: pytest.MonkeyPatch, entry_auth: object, builtin_at_path: bool, checked: bool
) -> None:
    from litellm.proxy import proxy_server

    admin_route: Final = "/config/update"
    entry: Final = {"id": _ENDPOINT_ID, "path": admin_route, "target": _UPSTREAM} | (
        {} if entry_auth == _MISSING else {"auth": entry_auth}
    )
    for name, value in {
        "prisma_client": None,
        "user_api_key_cache": DualCache(),
        "general_settings": {"pass_through_endpoints": [entry]},
        "llm_router": None,
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
        "master_key": _MASTER_KEY_STUB,
    }.items():
        monkeypatch.setattr(proxy_server, name, value)
    app: Final = _builtin_app(admin_route, []) if builtin_at_path else FastAPI()
    await _register_pass_through_endpoint(endpoint=entry, app=app, premium_user=False, visited_endpoints=set())

    async def run_checks() -> None:
        await run_centralized_common_checks(
            user_api_key_auth_obj=UserAPIKeyAuth(
                token="test-token", user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER
            ),
            request=_routed_request(app, "POST", admin_route),
            request_data={},
            route=admin_route,
        )

    if checked:
        with pytest.raises(ProxyException) as raised:
            await run_checks()
        assert raised.value.code == "401"
    else:
        await run_checks()


_PARENT_UPSTREAM: Final = "http://127.0.0.1:9/parent"
_CHILD_UPSTREAM: Final = "http://127.0.0.1:9/child"
_PROTECTED_PARENT: Final = {
    "id": "nested-parent",
    "path": "/nested",
    "target": _PARENT_UPSTREAM,
    "include_subpath": True,
    "auth": True,
}
_PARENT_WITHOUT_AUTH: Final = {
    "id": "nested-parent",
    "path": "/nested",
    "target": _PARENT_UPSTREAM,
    "include_subpath": True,
}
_OPEN_PARENT: Final = {
    "id": "nested-parent",
    "path": "/nested",
    "target": _PARENT_UPSTREAM,
    "include_subpath": True,
    "auth": False,
}
_OPEN_CHILD: Final = {"id": "nested-child", "path": "/nested/inner", "target": _CHILD_UPSTREAM, "auth": False}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entries", "status", "served_by"),
    [
        ([_PROTECTED_PARENT, _OPEN_CHILD], 401, None),
        ([_PARENT_WITHOUT_AUTH, _OPEN_CHILD], 401, None),
        ([_OPEN_PARENT, _OPEN_CHILD], 200, "parent"),
        ([_OPEN_CHILD, _PROTECTED_PARENT], 200, "child"),
        ([_OPEN_CHILD, _PARENT_WITHOUT_AUTH], 200, "child"),
    ],
    ids=[
        "auth-true-parent-first",
        "parent-without-auth-first",
        "open-parent-first",
        "open-child-before-auth-true-parent",
        "open-child-before-parent-without-auth",
    ],
)
async def test_a_keyless_call_under_a_broader_entry_follows_the_entry_that_forwards_it(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    entries: list[dict[str, object]],
    status: int,
    served_by: str | None,
) -> None:
    app: Final = FastAPI(exception_handlers={ProxyException: openai_exception_handler})
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", _MASTER_KEY_STUB)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"pass_through_endpoints": entries})
    for entry in entries:
        await _register_pass_through_endpoint(endpoint=entry, app=app, premium_user=False, visited_endpoints=set())
    parent: Final = respx_mock.route(url__startswith=_PARENT_UPSTREAM).respond(json={"from": "parent"})
    child: Final = respx_mock.get(_CHILD_UPSTREAM).respond(json={"from": "child"})

    try:
        with TestClient(app) as client:
            response: Final = client.get("/nested/inner")
    finally:
        for entry in entries:
            InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id=str(entry["id"]))

    assert response.status_code == status, response.text
    assert parent.called is (served_by == "parent")
    assert child.called is (served_by == "child")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("registered", "configured"),
    [
        ([_OPEN_CHILD | {"auth": True}], [_OPEN_CHILD]),
        ([_PROTECTED_PARENT, _OPEN_CHILD], [_OPEN_CHILD]),
    ],
    ids=["child-registered-with-auth", "registered-parent-gone-from-config"],
)
async def test_a_keyless_call_stays_closed_while_the_registered_routes_lag_the_config(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    registered: list[dict[str, object]],
    configured: list[dict[str, object]],
) -> None:
    app: Final = FastAPI(exception_handlers={ProxyException: openai_exception_handler})
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", _MASTER_KEY_STUB)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"pass_through_endpoints": registered})
    for entry in registered:
        await _register_pass_through_endpoint(endpoint=entry, app=app, premium_user=False, visited_endpoints=set())
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"pass_through_endpoints": configured})
    parent: Final = respx_mock.route(url__startswith=_PARENT_UPSTREAM).respond(json={"from": "parent"})
    child: Final = respx_mock.get(_CHILD_UPSTREAM).respond(json={"from": "child"})

    try:
        with TestClient(app) as client:
            response: Final = client.get("/nested/inner")
    finally:
        for entry in registered:
            InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id=str(entry["id"]))

    assert response.status_code == 401, response.text
    assert not parent.called
    assert not child.called


@pytest.mark.asyncio
async def test_an_open_entry_at_a_builtin_websocket_path_does_not_open_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from starlette.websockets import WebSocket

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket_for_model

    entry: Final = {"id": _ENDPOINT_ID, "path": "/v1/realtime", "target": _UPSTREAM, "auth": False}
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", _MASTER_KEY_STUB)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"pass_through_endpoints": [entry]})

    async def receive() -> dict[str, str]:
        return {"type": "websocket.connect"}

    async def send(message: object) -> None:
        return None

    websocket: Final = WebSocket(
        {
            "type": "websocket",
            "path": "/v1/realtime",
            "scheme": "ws",
            "server": ("localhost", 4000),
            "query_string": b"model=gpt-realtime",
            "headers": [(b"authorization", b"Bearer not-a-proxy-key")],
        },
        receive=receive,
        send=send,
    )

    with pytest.raises(ProxyException) as raised:
        await user_api_key_auth_websocket_for_model(websocket, "gpt-realtime", close_on_auth_error=False)

    assert raised.value.code == "401"
