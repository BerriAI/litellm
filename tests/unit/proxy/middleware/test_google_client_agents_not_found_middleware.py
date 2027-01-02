from collections.abc import Mapping
from typing import Final

import httpx2 as httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.testclient import TestClient

from litellm.proxy.middleware.google_client_agents_not_found_middleware import GoogleClientAgentsNotFoundMiddleware
from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_ENDPOINT_MARKER

_SDK_CLIENT: Final = "google-genai-sdk/3.12.0 gl-python/3.12.3"
_SDK_HEADERS: Final = {"x-goog-api-client": _SDK_CLIENT, "x-goog-api-key": "caller-key", "user-agent": _SDK_CLIENT}
_CLIENT_ONLY_HEADERS: Final = {"x-goog-api-client": _SDK_CLIENT}
_LITELLM_CALLER_HEADERS: Final = {"Authorization": "Bearer caller-key"}
_LITELLM_KEY_IN_GOOGLE_HEADER: Final = {"x-goog-api-key": "caller-key"}
_SDK_AGENT_REQUESTS: Final = (
    ("GET", "/v1/agents"),
    ("POST", "/v1/agents"),
    ("GET", "/v1/agents/agent-1"),
    ("PATCH", "/v1/agents/agent-1"),
    ("DELETE", "/v1/agents/agent-1"),
    ("GET", "/v1/agents/templates"),
    ("POST", "/v1/agents/templates"),
    ("GET", "/v1/agents/templates/template-1"),
    ("PATCH", "/v1/agents/templates/template-1"),
    ("DELETE", "/v1/agents/templates/template-1"),
)


def _recording_app(
    handled: list[str],
    pass_through_paths: tuple[str, ...] = (),
    *,
    pass_through_methods: tuple[str, ...] = ("GET",),
    registry_route_first: bool = False,
    catch_all: bool = True,
) -> Starlette:
    async def record(request: Request) -> JSONResponse:
        handled.append(f"{request.method} {request.url.path}")
        return JSONResponse({"handled": True})

    async def pass_through(request: Request) -> JSONResponse:
        handled.append(f"pass-through {request.method} {request.url.path}")
        return JSONResponse({"forwarded": True})

    setattr(pass_through, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)
    registry_route: Final = Route("/v1/agents/{agent_id}", record, methods=["GET", "PATCH", "DELETE"])
    pass_through_routes: Final = tuple(
        Route(path, pass_through, methods=list(pass_through_methods)) for path in pass_through_paths
    )
    app: Final = Starlette(
        routes=[
            *((registry_route,) if registry_route_first else ()),
            *pass_through_routes,
            *((Route("/{path:path}", record, methods=["GET", "POST", "PATCH", "DELETE"]),) if catch_all else ()),
        ]
    )
    app.add_middleware(GoogleClientAgentsNotFoundMiddleware)
    return app


def _send(
    method: str,
    path: str,
    headers: Mapping[str, str],
    *,
    root_path: str = "",
    mount_prefix: str = "",
    pass_through_paths: tuple[str, ...] = (),
    pass_through_methods: tuple[str, ...] = ("GET",),
    registry_route_first: bool = False,
    catch_all: bool = True,
) -> tuple[httpx.Response, list[str]]:
    handled: Final[list[str]] = []
    app: Final = _recording_app(
        handled,
        pass_through_paths,
        pass_through_methods=pass_through_methods,
        registry_route_first=registry_route_first,
        catch_all=catch_all,
    )
    served: Final = Starlette(routes=[Mount(mount_prefix, app=app)]) if mount_prefix else app
    with TestClient(served, root_path=root_path) as client:
        response: Final = client.request(
            method, path, headers=headers, json={} if method in ("POST", "PATCH") else None
        )
    return response, handled


def _assert_google_not_found(response: httpx.Response) -> None:
    body: Final = response.json()
    assert response.status_code == 404, response.text
    assert response.headers["content-type"] == "application/json"
    assert body == {"error": {"code": 404, "message": body["error"]["message"], "status": "NOT_FOUND"}}
    assert "/v1beta/agents" in body["error"]["message"]
    assert 'api_version="v1beta"' in body["error"]["message"]
    assert 'apiVersion: "v1beta"' in body["error"]["message"]


@pytest.mark.parametrize("headers", [_SDK_HEADERS, _CLIENT_ONLY_HEADERS], ids=["sdk", "client_header_only"])
@pytest.mark.parametrize("method,path", _SDK_AGENT_REQUESTS)
def test_a_google_client_on_v1_agents_gets_gemini_404_and_no_handler_runs(
    method: str, path: str, headers: Mapping[str, str]
) -> None:
    response, handled = _send(method, path, headers)

    _assert_google_not_found(response)
    assert handled == []


@pytest.mark.parametrize(
    "headers", [_LITELLM_CALLER_HEADERS, _LITELLM_KEY_IN_GOOGLE_HEADER], ids=["bearer", "key_in_x_goog_api_key"]
)
@pytest.mark.parametrize("method,path", _SDK_AGENT_REQUESTS)
def test_a_litellm_caller_on_v1_agents_reaches_the_handler(method: str, path: str, headers: Mapping[str, str]) -> None:
    response, handled = _send(method, path, headers)

    assert response.status_code == 200, response.text
    assert handled == [f"{method} {path}"]


@pytest.mark.parametrize("path", ["/v1beta/agents", "/v1beta/agents/agent-1", "/v1/agentsfoo", "/v1/models"])
def test_a_google_client_outside_v1_agents_reaches_the_handler(path: str) -> None:
    response, handled = _send("GET", path, _SDK_HEADERS)

    assert response.status_code == 200, response.text
    assert handled == [f"GET {path}"]


@pytest.mark.parametrize("path", ["/genai/v1/agents", "/genai/v1/agents/agent-1"])
@pytest.mark.parametrize(
    "root_path,mount_prefix", [("/genai", ""), ("", "/genai")], ids=["root_path", "mounted_in_a_parent_app"]
)
def test_a_google_client_on_v1_agents_under_a_root_path_gets_gemini_404(
    path: str, root_path: str, mount_prefix: str
) -> None:
    response, handled = _send("GET", path, _SDK_HEADERS, root_path=root_path, mount_prefix=mount_prefix)

    _assert_google_not_found(response)
    assert handled == []


def test_a_root_path_that_only_prefixes_a_segment_is_not_stripped() -> None:
    response, handled = _send("GET", "/genai/v1/agents", _SDK_HEADERS, root_path="/gen")

    assert response.status_code == 200, response.text
    assert handled == ["GET /genai/v1/agents"]


@pytest.mark.parametrize(
    "route,path",
    [
        ("/v1/agents/pt-gemini-models", "/v1/agents/pt-gemini-models"),
        ("/v1/agents/pt/{subpath:path}", "/v1/agents/pt/models/gemini-flash"),
    ],
)
def test_a_google_client_reaches_a_configured_pass_through_under_v1_agents(route: str, path: str) -> None:
    response, handled = _send("GET", path, _SDK_HEADERS, pass_through_paths=(route,))

    assert response.status_code == 200, response.text
    assert handled == [f"pass-through GET {path}"]


def test_a_pass_through_under_v1_agents_leaves_the_other_agent_paths_answering_404() -> None:
    response, handled = _send("GET", "/v1/agents/agent-1", _SDK_HEADERS, pass_through_paths=("/v1/agents/pt",))

    _assert_google_not_found(response)
    assert handled == []


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_a_google_client_gets_404_where_the_registry_route_answers_ahead_of_a_pass_through(method: str) -> None:
    response, handled = _send(
        method,
        "/v1/agents/agent-1",
        _SDK_HEADERS,
        pass_through_paths=("/v1/agents/{subpath:path}",),
        pass_through_methods=("GET", "DELETE"),
        registry_route_first=True,
    )

    _assert_google_not_found(response)
    assert handled == []


def test_a_google_client_reaches_a_pass_through_on_a_path_the_registry_route_does_not_match() -> None:
    response, handled = _send(
        "GET",
        "/v1/agents/gemini/models",
        _SDK_HEADERS,
        pass_through_paths=("/v1/agents/{subpath:path}",),
        registry_route_first=True,
    )

    assert response.status_code == 200, response.text
    assert handled == ["pass-through GET /v1/agents/gemini/models"]


@pytest.mark.parametrize(
    "method,status,handled_by",
    [("POST", 200, ["pass-through POST /v1/agents/pt"]), ("GET", 404, [])],
    ids=["method_it_serves", "method_another_route_answers"],
)
def test_a_post_only_pass_through_opens_only_the_method_it_serves(
    method: str, status: int, handled_by: list[str]
) -> None:
    response, handled = _send(
        method, "/v1/agents/pt", _SDK_HEADERS, pass_through_paths=("/v1/agents/pt",), pass_through_methods=("POST",)
    )

    assert response.status_code == status, response.text
    assert handled == handled_by


def test_a_google_client_follows_the_slash_redirect_to_a_configured_pass_through() -> None:
    response, handled = _send(
        "GET",
        "/v1/agents/gemini/models/",
        _SDK_HEADERS,
        pass_through_paths=("/v1/agents/gemini/models",),
        catch_all=False,
    )

    assert response.status_code == 200, response.text
    assert handled == ["pass-through GET /v1/agents/gemini/models"]


def test_a_slash_redirect_to_the_registry_route_still_gets_the_404() -> None:
    response, handled = _send("GET", "/v1/agents/agent-1/", _SDK_HEADERS, registry_route_first=True, catch_all=False)

    _assert_google_not_found(response)
    assert handled == []


def test_a_google_client_follows_the_slash_redirect_to_a_post_only_pass_through_behind_the_registry_route() -> None:
    response, handled = _send(
        "POST",
        "/v1/agents/pt/",
        _SDK_HEADERS,
        pass_through_paths=("/v1/agents/pt",),
        pass_through_methods=("POST",),
        registry_route_first=True,
        catch_all=False,
    )

    assert response.status_code == 200, response.text
    assert handled == ["pass-through POST /v1/agents/pt"]
