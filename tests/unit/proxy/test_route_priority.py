import sys
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Final

import httpx
import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from starlette.routing import BaseRoute, Match, Route

from litellm.proxy.route_priority import (
    HOT_ROUTE_PATHS,
    configured_pass_through_routes_first,
    hot_routes_first,
    shadowed_by_builtin_claim,
    yields_to_configured_pass_through,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_ENDPOINT_MARKER

FILLER_COUNT = 300


def _routes_scanned_before_dispatch(app: FastAPI, method: str, path: str) -> int:
    """Number of route.matches() calls Starlette's Router.app makes before it finds a full match."""
    scope = {"type": "http", "method": method, "path": path, "root_path": "", "headers": [], "query_string": b""}
    for i, route in enumerate(app.router.routes):
        match, _ = route.matches(dict(scope))
        if match == Match.FULL:
            return i + 1
    raise AssertionError(f"{method} {path} has no route")


def _dispatch(routes: Sequence[BaseRoute], method: str, path: str) -> Callable[..., object]:
    """Endpoint of the first route a real request to method+path would hit."""
    scope: Final = {"type": "http", "method": method, "path": path, "root_path": "", "headers": [], "query_string": b""}
    for route in routes:
        match, _ = route.matches(dict(scope))
        if match == Match.FULL:
            return route.endpoint
    raise AssertionError(f"{method} {path} has no route")


def _endpoint(name: str) -> Callable[..., object]:
    async def handler() -> dict[str, str]:
        return {"handler": name}

    handler.__name__ = name
    return handler


def _configured(path: str, name: str) -> Route:
    endpoint: Final = _endpoint(name)
    setattr(endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)
    return Route(path, endpoint, methods=["GET"])


def _builtin(path: str, name: str) -> Route:
    return Route(path, _endpoint(name), methods=["GET"])


def _hot_router() -> APIRouter:
    router = APIRouter()

    @router.get("/health/liveliness")
    @router.get("/health/liveness")
    async def liveliness():
        return "I'm alive!"

    @router.post("/v1/chat/completions")
    @router.post("/chat/completions")
    async def chat():
        return {"object": "chat.completion"}

    return router


def _app_with_filler_then_hot_routes() -> FastAPI:
    app = FastAPI()
    for i in range(FILLER_COUNT):

        @app.get(f"/filler/{i}")
        async def filler(i: int = i):
            return {"filler": i}

    app.include_router(_hot_router())
    return app


def test_hot_routes_first_puts_hot_routes_ahead_of_everything_else():
    app = _app_with_filler_then_hot_routes()
    assert _routes_scanned_before_dispatch(app, "GET", "/health/liveliness") > FILLER_COUNT

    app.router.routes = hot_routes_first(app.router.routes)

    hot_count = sum(1 for r in app.router.routes if getattr(r, "path", None) in HOT_ROUTE_PATHS)
    assert _routes_scanned_before_dispatch(app, "GET", "/health/liveliness") <= hot_count
    assert _routes_scanned_before_dispatch(app, "GET", "/health/liveness") <= hot_count
    assert _routes_scanned_before_dispatch(app, "POST", "/v1/chat/completions") <= hot_count
    assert _routes_scanned_before_dispatch(app, "POST", "/chat/completions") <= hot_count


def test_hot_routes_first_keeps_the_other_routes_in_order_and_dispatching():
    app = _app_with_filler_then_hot_routes()
    before = [r.path for r in app.router.routes if getattr(r, "path", "").startswith("/filler/")]

    app.router.routes = hot_routes_first(app.router.routes)

    after = [r.path for r in app.router.routes if getattr(r, "path", "").startswith("/filler/")]
    assert after == before
    client = TestClient(app)
    assert client.get("/health/liveliness").json() == "I'm alive!"
    assert client.get("/filler/7").json() == {"filler": 7}
    assert client.post("/v1/chat/completions").json() == {"object": "chat.completion"}
    assert client.get("/v1/chat/completions").status_code == 405
    assert client.get("/does/not/exist").status_code == 404


def test_hot_routes_first_is_idempotent():
    app = _app_with_filler_then_hot_routes()
    once = hot_routes_first(app.router.routes)
    assert hot_routes_first(once) == once


@pytest.mark.asyncio
async def test_lazy_loaded_hot_route_moves_to_the_front(monkeypatch):
    from litellm.proxy._lazy_features import LazyFeature, LazyFeatureMiddleware

    messages_router = APIRouter()

    @messages_router.post("/v1/messages")
    async def messages():
        return {"type": "message"}

    fake_module = ModuleType("fake_anthropic_endpoints")
    fake_module.router = messages_router
    monkeypatch.setitem(sys.modules, fake_module.__name__, fake_module)

    target_app = _app_with_filler_then_hot_routes()
    target_app.router.routes = hot_routes_first(target_app.router.routes)

    async def downstream(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    feat = LazyFeature(name="anthropic", module_path=fake_module.__name__, path_prefixes=("/v1/messages",))
    mw = LazyFeatureMiddleware(downstream, fastapi_app=target_app, features=(feat,))

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        pass

    await mw({"type": "http", "path": "/v1/messages", "method": "POST", "headers": []}, receive, send)

    hot_count = sum(1 for r in target_app.router.routes if getattr(r, "path", None) in HOT_ROUTE_PATHS)
    assert _routes_scanned_before_dispatch(target_app, "POST", "/v1/messages") <= hot_count
    assert TestClient(target_app).post("/v1/messages").json() == {"type": "message"}


@pytest.mark.asyncio
async def test_hot_routes_first_keeps_reserved_lazy_slot_ahead_of_later_eager_routes():
    """Liveness is registered after the provider passthrough slot, so pulling it to the
    front must not shift where the lazily loaded catch-all is spliced back in."""
    from litellm.proxy._lazy_features import LazyFeature, LazyFeatureMiddleware, reserve_lazy_slot

    def register(app, module):
        router = APIRouter()
        router.add_api_route("/mistral/{endpoint:path}", lambda: {"handler": "passthrough"}, methods=["POST"])
        app.include_router(router)

    passthrough = LazyFeature(
        name="llm_passthrough", module_path="json", path_prefixes=("/mistral/",), register_fn=register
    )
    target_app = FastAPI()
    target_app.add_api_route("/mistral/v1/files", lambda: {"handler": "files"}, methods=["POST"])
    target_app.add_api_route("/mistral/v1/batches", lambda: {"handler": "batches"}, methods=["POST"])
    reserve_lazy_slot(target_app, "llm_passthrough", features=(passthrough,))
    target_app.include_router(_hot_router())
    target_app.add_api_route("/{mcp_server_name}/mcp", lambda: {"handler": "mcp"}, methods=["POST"])
    target_app.router.routes = hot_routes_first(target_app.router.routes)
    target_app.add_middleware(LazyFeatureMiddleware, fastapi_app=target_app, features=(passthrough,))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=target_app), base_url="http://t") as client:
        batches_first = (await client.post("/mistral/v1/batches")).json()["handler"]
        loaded_after_batches = frozenset(target_app.state.lazy_loaded)
        handlers = [
            (await client.post(path)).json()["handler"]
            for path in ("/mistral/mcp", "/mistral/v1/files", "/mistral/v1/batches")
        ]

    assert (batches_first, loaded_after_batches) == ("batches", frozenset())
    assert handlers == ["passthrough", "files", "batches"]
    hot_count = sum(1 for r in target_app.router.routes if getattr(r, "path", None) in HOT_ROUTE_PATHS)
    assert _routes_scanned_before_dispatch(target_app, "GET", "/health/liveliness") <= hot_count


def test_proxy_app_dispatches_liveness_and_chat_completions_before_the_rest():
    from litellm.proxy.proxy_server import app

    hot_count = sum(1 for r in app.router.routes if getattr(r, "path", None) in HOT_ROUTE_PATHS)
    assert hot_count >= 4
    assert len(app.router.routes) > 100
    assert _routes_scanned_before_dispatch(app, "GET", "/health/liveliness") <= hot_count
    assert _routes_scanned_before_dispatch(app, "GET", "/health/liveness") <= hot_count
    assert _routes_scanned_before_dispatch(app, "POST", "/v1/chat/completions") <= hot_count
    assert _routes_scanned_before_dispatch(app, "POST", "/chat/completions") <= hot_count


def test_deeper_builtin_prefix_claim_still_beats_a_configured_catch_all():
    builtin: Final = _builtin("/zeta/inner/{endpoint:path}", "builtin")
    configured: Final = _configured("/zeta/{subpath:path}", "configured")

    reordered: Final = configured_pass_through_routes_first([builtin, configured], [builtin])

    assert _dispatch(reordered, "GET", "/zeta/inner/x") is builtin.endpoint


def test_an_exact_builtin_still_beats_an_identical_configured_path():
    builtin: Final = _builtin("/zeta/same", "builtin")
    configured: Final = _configured("/zeta/same", "configured")

    reordered: Final = configured_pass_through_routes_first([builtin, configured], [builtin])

    assert _dispatch(reordered, "GET", "/zeta/same") is builtin.endpoint


def test_an_exact_configured_route_beats_a_builtin_prefix_claim():
    builtin: Final = _builtin("/zeta/{endpoint:path}", "builtin")
    configured: Final = _configured("/zeta/v1/thing", "configured")

    reordered: Final = configured_pass_through_routes_first([builtin, configured], [builtin])

    assert _dispatch(reordered, "GET", "/zeta/v1/thing") is configured.endpoint


def test_a_builtin_with_a_trailing_literal_is_not_a_prefix_claim():
    builtin: Final = _builtin("/zeta/{id:path}/search", "builtin")
    configured: Final = _configured("/zeta/{subpath:path}", "configured")

    reordered: Final = configured_pass_through_routes_first([builtin, configured], [builtin])

    assert _dispatch(reordered, "GET", "/zeta/a/search") is builtin.endpoint


def test_a_prefix_catch_all_outside_the_builtin_routes_keeps_its_place() -> None:
    eager: Final = Route("/eager/{endpoint:path}", _endpoint("eager"), methods=["GET"])
    configured: Final = _configured("/eager/{subpath:path}", "configured")
    routes: Final = [eager, configured]

    reordered: Final = configured_pass_through_routes_first(routes, builtin_routes=())

    assert reordered == routes
    assert _dispatch(reordered, "GET", "/eager/v1/x") is eager.endpoint


def test_shadowed_by_builtin_claim_is_true_under_a_builtin_prefix_claim():
    builtin: Final = _builtin("/typesafe/{endpoint:path}", "builtin")

    assert shadowed_by_builtin_claim("/typesafe/{subpath:path}", (builtin,)) is True


def test_shadowed_by_builtin_claim_is_false_under_a_non_claim_builtin():
    builtin: Final = _builtin("/zeta/{id:path}/search", "builtin")

    assert shadowed_by_builtin_claim("/zeta/{subpath:path}", (builtin,)) is False


def test_shadowed_by_builtin_claim_is_false_for_an_unrelated_prefix():
    builtin: Final = _builtin("/typesafe/{endpoint:path}", "builtin")

    assert shadowed_by_builtin_claim("/other/{subpath:path}", (builtin,)) is False


def _yielding(path: str, name: str) -> Route:
    return Route(path, yields_to_configured_pass_through(_endpoint(name)), methods=["GET"])


def test_a_configured_catch_all_takes_the_subpaths_of_a_builtin_that_yields_to_it() -> None:
    fixed: Final = _builtin("/zeta/{session_id}/other", "fixed")
    yielding: Final = _yielding("/zeta/{session_id}/hangup", "yielding")
    configured: Final = _configured("/zeta/{subpath:path}", "configured")

    reordered: Final = configured_pass_through_routes_first([fixed, yielding, configured], [fixed, yielding])

    assert _dispatch(reordered, "GET", "/zeta/a/hangup") is configured.endpoint
    assert _dispatch(reordered, "GET", "/zeta/a/other") is fixed.endpoint


def test_a_configured_catch_all_takes_only_the_yielding_routes_it_covers() -> None:
    yielding: Final = _yielding("/v1/live/sessions/{session_id}/hangup", "yielding")
    unrelated: Final = _builtin("/v1/memory", "unrelated")
    configured: Final = _configured("/v1/{subpath:path}", "configured")

    reordered: Final = configured_pass_through_routes_first([yielding, unrelated, configured], [yielding, unrelated])

    assert _dispatch(reordered, "GET", "/v1/live/sessions/a/hangup") is configured.endpoint
    assert _dispatch(reordered, "GET", "/v1/memory") is unrelated.endpoint


def test_a_configured_catch_all_under_a_different_prefix_leaves_a_yielding_builtin_alone() -> None:
    yielding: Final = _yielding("/zeta/{session_id}/hangup", "yielding")
    configured: Final = _configured("/omega/{subpath:path}", "configured")

    reordered: Final = configured_pass_through_routes_first([yielding, configured], [yielding])

    assert _dispatch(reordered, "GET", "/zeta/a/hangup") is yielding.endpoint


def test_shadowed_by_builtin_claim_is_true_only_over_a_builtin_that_yields() -> None:
    assert shadowed_by_builtin_claim("/zeta/{subpath:path}", (_yielding("/zeta/{session_id}/hangup", "y"),)) is True
    assert shadowed_by_builtin_claim("/zeta/{subpath:path}", (_builtin("/zeta/{session_id}/hangup", "b"),)) is False


@pytest.mark.parametrize(
    ("method", "action"),
    [("POST", "accept"), ("POST", "reject"), ("POST", "refer"), ("POST", "hangup"), ("POST", "fork"), ("GET", "content")],
)
def test_a_pass_through_configured_on_the_live_sessions_path_keeps_every_live_control_under_it(
    method: str, action: str
) -> None:
    from litellm.proxy.realtime_endpoints.live_session_controls import router

    builtin: Final = tuple(router.routes)
    endpoint: Final = _endpoint("configured")
    setattr(endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)
    configured: Final = Route("/v1/live/sessions/{subpath:path}", endpoint, methods=["GET", "POST"])

    reordered: Final = configured_pass_through_routes_first([*builtin, configured], builtin)

    assert _dispatch(reordered, method, f"/v1/live/sessions/live_abc/{action}") is endpoint
    assert _dispatch(reordered, method, f"/live/sessions/live_abc/{action}") is not endpoint
