import asyncio
import base64
import json
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from typing import Final
from uuid import uuid4

import httpx
import pytest
import responses
import respx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Request
from fastapi.testclient import TestClient

import litellm
from litellm import Router
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import caller_headers_without_litellm_secrets
from litellm.proxy.utils import hash_token
from litellm.router import Deployment, LiteLLM_Params
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


pytestmark: Final = pytest.mark.usefixtures("drained_logging_worker")


@pytest.mark.asyncio
async def test_caller_header_filter_strips_hashed_oauth_bearer_but_preserves_provider_key(monkeypatch):
    monkeypatch.setitem(proxy_server.general_settings, "enable_oauth2_auth", True)
    token = uuid4().hex
    request = Request(
        {"type": "http", "headers": [(b"authorization", f"Bearer {token}".encode()), (b"x-api-key", b"provider-key")]}
    )
    auth = UserAPIKeyAuth(api_key=hash_token(token))

    assert await caller_headers_without_litellm_secrets(request, auth, frozenset()) == {"x-api-key": "provider-key"}


@pytest.mark.asyncio
async def test_iap_native_passthrough_drops_a_separate_litellm_key(
    rust_auth_stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    key: Final = "-".join(("sk", uuid4().hex))
    token_hash: Final = hash_token(key)
    rust_auth_stores.key.rows[token_hash] = {"token": token_hash}
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    request: Final = Request(
        {"type": "http", "headers": [(b"authorization", f"Bearer {key}".encode()), (b"x-api-key", b"provider-key")]}
    )
    request.state.iap_authenticated = True
    auth: Final = UserAPIKeyAuth(user_id="iap-user")

    assert await caller_headers_without_litellm_secrets(request, auth, frozenset()) == {"x-api-key": "provider-key"}


@pytest.mark.asyncio
async def test_iap_bedrock_drops_litellm_key_from_passthrough_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import _bedrock_pass_through_headers

    key: Final = uuid4().hex
    monkeypatch.setattr(proxy_server, "master_key", key)
    request: Final = Request(
        {"type": "http", "headers": [(b"x-pass-custom-provider-key", key.encode()), (b"x-pass-name", "José".encode())]}
    )
    request.state.iap_authenticated = True

    assert await _bedrock_pass_through_headers(request) == {"x-pass-name": "José"}


@pytest.fixture
def isolate_passthrough_endpoint_router_state(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        passthrough_endpoint_router,
    )

    monkeypatch.setattr(
        passthrough_endpoint_router,
        "deployment_key_to_vertex_credentials",
        passthrough_endpoint_router.deployment_key_to_vertex_credentials.copy(),
    )


@pytest.mark.parametrize("reusable_credentials", [True, False])
@pytest.mark.usefixtures("isolate_passthrough_endpoint_router_state")
def test_initialize_deployment_for_pass_through_success(reusable_credentials):
    """
    Test successful initialization of a Vertex AI pass-through deployment
    """
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
    from litellm.types.utils import CredentialItem

    vertex_project = "test-project"
    vertex_location = "us-central1"
    vertex_credentials = json.dumps({"type": "service_account", "project_id": "test"})

    if not reusable_credentials:
        litellm_params = LiteLLM_Params(
            model="vertex_ai/test-model",
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_credentials=vertex_credentials,
            use_in_pass_through=True,
        )
    else:
        # add credentials to the credential accessor
        CredentialAccessor.upsert_credentials(
            [
                CredentialItem(
                    credential_name="vertex_credentials",
                    credential_values={
                        "vertex_project": vertex_project,
                        "vertex_location": vertex_location,
                        "vertex_credentials": vertex_credentials,
                    },
                    credential_info={},
                )
            ]
        )
        litellm_params = LiteLLM_Params(
            model="vertex_ai/test-model",
            litellm_credential_name="vertex_credentials",
            use_in_pass_through=True,
        )
    router = Router(model_list=[])
    deployment = Deployment(
        model_name="vertex-test",
        litellm_params=litellm_params,
    )

    # Test the initialization
    router.add_deployment(deployment)

    # Verify the credentials were properly set
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        passthrough_endpoint_router,
    )

    vertex_creds = passthrough_endpoint_router.get_vertex_credentials(project_id="test-project", location="us-central1")
    assert vertex_creds.vertex_project == "test-project"
    assert vertex_creds.vertex_location == "us-central1"
    assert vertex_creds.vertex_credentials == json.dumps({"type": "service_account", "project_id": "test"})


def test_initialize_deployment_for_pass_through_missing_params():
    """
    Test initialization fails when required Vertex AI parameters are missing
    """
    router = Router(model_list=[])
    deployment = Deployment(
        model_name="vertex-test",
        litellm_params=LiteLLM_Params(
            model="vertex_ai/test-model",
            # Missing required parameters
            use_in_pass_through=True,
        ),
    )

    # Test that initialization raises ValueError
    with pytest.raises(
        ValueError,
        match="vertex_project, and vertex_location must be set in litellm_params for pass-through endpoints",
    ):
        router.add_deployment(deployment)


def test_initialize_deployment_when_pass_through_disabled():
    """
    Test that initialization simply exits when use_in_pass_through is False
    """
    router = Router(model_list=[])
    deployment = Deployment(
        model_name="vertex-test",
        litellm_params=LiteLLM_Params(
            model="vertex_ai/test-model",
        ),
    )

    # This should exit without error, even with missing vertex parameters
    router.add_deployment(deployment)

    # If we reach this point, the test passes as the method exited without raising any errors
    assert True


@pytest.mark.usefixtures("isolate_passthrough_endpoint_router_state")
def test_add_vertex_pass_through_deployment():
    """
    Test adding a Vertex AI deployment with pass-through configuration
    """
    router = Router(model_list=[])

    # Create a deployment with Vertex AI pass-through settings
    deployment = Deployment(
        model_name="vertex-test",
        litellm_params=LiteLLM_Params(
            model="vertex_ai/test-model",
            vertex_project="test-project",
            vertex_location="us-central1",
            vertex_credentials=json.dumps({"type": "service_account", "project_id": "test"}),
            use_in_pass_through=True,
        ),
    )

    # Add deployment to router
    router.add_deployment(deployment)

    # Get the vertex credentials from the router
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        passthrough_endpoint_router,
    )

    # current state of pass-through vertex router

    vertex_creds = passthrough_endpoint_router.get_vertex_credentials(project_id="test-project", location="us-central1")

    # Verify the credentials were properly set
    assert vertex_creds.vertex_project == "test-project"
    assert vertex_creds.vertex_location == "us-central1"
    assert vertex_creds.vertex_credentials == json.dumps({"type": "service_account", "project_id": "test"})


@pytest.fixture(autouse=True)
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.mark.asyncio
async def test_gemini_pass_through_endpoint_forwards_key_and_body(
    respx_mock: "respx.MockRouter", httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from fastapi import Request, Response

    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        gemini_proxy_route,
    )

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    endpoint: Final = "v1beta/models/gemini-2.5-flash:countTokens"
    upstream: Final = respx_mock.post(url__startswith=f"https://generativelanguage.googleapis.com/{endpoint}").mock(
        return_value=httpx.Response(
            200,
            json={"totalTokens": 9},
        )
    )
    body: Final = json.dumps(
        {"contents": [{"parts": [{"text": "The quick brown fox jumps over the lazy dog."}]}]}
    ).encode()
    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/gemini/{endpoint}",
        "raw_path": f"/gemini/{endpoint}".encode(),
        "root_path": "",
        "query_string": b"key=sk-9876",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {},
    }

    async def receive() -> dict:
        return {"type": "http.request", "body": body, "more_body": False}

    response: Final = await gemini_proxy_route(
        endpoint=f"{endpoint}?key=sk-9876",
        request=Request(scope, receive),
        fastapi_response=Response(),
    )

    assert response.status_code == 200
    assert json.loads(response.body) == {"totalTokens": 9}
    assert upstream.call_count == 1
    outbound: Final = upstream.calls[0].request
    assert outbound.url.path == f"/{endpoint}"
    assert "key" not in outbound.url.params
    assert outbound.headers["x-goog-api-key"] == "gemini-test-key"
    assert json.loads(outbound.content) == json.loads(body)


@pytest.mark.asyncio
async def test_gemini_pass_through_preserves_non_key_query_params_and_replaces_caller_header_key(
    respx_mock: "respx.MockRouter", httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import Request, Response

    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        gemini_proxy_route,
    )

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-upstream-key")
    endpoint: Final = "v1beta/files"
    upstream: Final = respx_mock.get(url__startswith=f"https://generativelanguage.googleapis.com/{endpoint}").mock(
        return_value=httpx.Response(200, json={"files": []})
    )
    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": f"/gemini/{endpoint}",
        "raw_path": f"/gemini/{endpoint}".encode(),
        "root_path": "",
        "query_string": b"key=sk-9876&pageSize=10&pageToken=stream-next",
        "headers": [(b"x-goog-api-key", b"sk-9876")],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {},
    }

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    response: Final = await gemini_proxy_route(
        endpoint=endpoint,
        request=Request(scope, receive),
        fastapi_response=Response(),
    )

    assert response.status_code == 200
    assert json.loads(response.body) == {"files": []}
    assert upstream.call_count == 1
    outbound: Final = upstream.calls[0].request
    assert outbound.url.path == f"/{endpoint}"
    assert "key" not in outbound.url.params
    assert outbound.url.params["pageSize"] == "10"
    assert outbound.url.params["pageToken"] == "stream-next"
    assert outbound.headers.get_list("x-goog-api-key") == ["gemini-upstream-key"]


@pytest.mark.asyncio
async def test_gemini_pass_through_filters_iap_query_credentials_and_keeps_query_out_of_url_route(
    respx_mock: "respx.MockRouter", httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import Request, Response

    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        gemini_proxy_route,
    )

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-upstream-key")
    monkeypatch.setattr(proxy_server, "master_key", "sk-master-secret")

    async def _iap_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
        request.state.iap_authenticated = True
        return UserAPIKeyAuth(api_key="sk-master-secret")

    monkeypatch.setattr(llm_passthrough_endpoints, "user_api_key_auth", _iap_auth)
    endpoint: Final = "v1beta/models/gemini-2.5-flash:generateContent"
    upstream: Final = respx_mock.post(url__startswith=f"https://generativelanguage.googleapis.com/{endpoint}").mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7},
            },
        )
    )
    body: Final = json.dumps({"contents": [{"parts": [{"text": "hi"}]}]}).encode()
    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/gemini/{endpoint}",
        "raw_path": f"/gemini/{endpoint}".encode(),
        "root_path": "",
        "query_string": b"key=sk-master-secret&token=sk-master-secret&quotaUser=stream",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {"iap_authenticated": True},
    }

    async def receive() -> dict:
        return {"type": "http.request", "body": body, "more_body": False}

    response: Final = await gemini_proxy_route(
        endpoint=endpoint,
        request=Request(scope, receive),
        fastapi_response=Response(),
    )

    assert response.status_code == 200
    assert json.loads(response.body)["usageMetadata"]["totalTokenCount"] == 7
    assert upstream.call_count == 1
    outbound: Final = upstream.calls[0].request
    assert outbound.url.path == f"/{endpoint}"
    assert "key" not in outbound.url.params
    assert "token" not in outbound.url.params
    assert outbound.url.params["quotaUser"] == "stream"
    assert outbound.headers.get_list("x-goog-api-key") == ["gemini-upstream-key"]


@pytest.mark.asyncio
async def test_gemini_pass_through_strips_key_case_insensitively_on_get_and_preserves_base_query(
    respx_mock: "respx.MockRouter", httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import Request, Response

    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        gemini_proxy_route,
    )

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-upstream-key")
    monkeypatch.setenv("GEMINI_API_BASE", "https://generativelanguage.googleapis.com?tenant=acme&key=stale-base-key")
    endpoint: Final = "v1beta/files"
    upstream: Final = respx_mock.get(url__startswith=f"https://generativelanguage.googleapis.com/{endpoint}").mock(
        return_value=httpx.Response(200, json={"files": []})
    )
    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": f"/gemini/{endpoint}",
        "raw_path": f"/gemini/{endpoint}".encode(),
        "root_path": "",
        "query_string": b"KEY=sk-9876",
        "headers": [(b"x-goog-api-key", b"sk-9876")],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {},
    }

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    response: Final = await gemini_proxy_route(
        endpoint=endpoint,
        request=Request(scope, receive),
        fastapi_response=Response(),
    )

    assert response.status_code == 200
    assert upstream.call_count == 1
    outbound: Final = upstream.calls[0].request
    assert outbound.url.path == f"/{endpoint}"
    assert dict(outbound.url.params) == {"tenant": "acme"}
    assert outbound.headers.get_list("x-goog-api-key") == ["gemini-upstream-key"]


@pytest.mark.asyncio
async def test_gemini_pass_through_forwards_interactions_revision_without_caller_auth(
    respx_mock: "respx.MockRouter", httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import Request, Response

    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        gemini_proxy_route,
    )

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-upstream-secret")
    endpoint: Final = "v1beta/interactions"
    upstream: Final = respx_mock.post(f"https://generativelanguage.googleapis.com/{endpoint}").mock(
        return_value=httpx.Response(200, json={"id": "inter-123"})
    )
    body: Final = json.dumps({"model": "gemini-2.5-flash", "input": "hello"}).encode()
    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/gemini/{endpoint}",
        "raw_path": f"/gemini/{endpoint}".encode(),
        "root_path": "",
        "query_string": b"key=sk-caller-virtual-key&alt=json",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer sk-caller-secret"),
            (b"x-goog-api-key", b"sk-caller-goog-key"),
            (b"x-litellm-api-key", b"sk-caller-litellm-key"),
            (b"x-goog-user-project", b"caller-project"),
            (b"api-revision", b"2026-05-20"),
        ],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {},
    }

    async def receive() -> dict:
        return {"type": "http.request", "body": body, "more_body": False}

    response: Final = await gemini_proxy_route(
        endpoint=endpoint,
        request=Request(scope, receive),
        fastapi_response=Response(),
    )

    assert response.status_code == 200
    assert upstream.call_count == 1
    outbound: Final = upstream.calls[0].request
    assert outbound.headers["api-revision"] == "2026-05-20"
    assert outbound.headers.get_list("x-goog-api-key") == ["gemini-upstream-secret"]
    assert "key" not in outbound.url.params
    assert outbound.url.params["alt"] == "json"
    assert "authorization" not in outbound.headers
    assert "x-litellm-api-key" not in outbound.headers
    assert "x-goog-user-project" not in outbound.headers


@pytest.mark.asyncio
async def test_gemini_pass_through_forwards_allowlisted_upload_headers_and_blocks_tunneling(
    respx_mock: "respx.MockRouter", httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import Request, Response

    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        gemini_proxy_route,
    )

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-upstream-secret")
    endpoint: Final = "upload/v1beta/files"
    upstream: Final = respx_mock.post(f"https://generativelanguage.googleapis.com/{endpoint}").mock(
        return_value=httpx.Response(
            200,
            headers={"x-goog-upload-url": "https://generativelanguage.googleapis.com/upload/v1beta/files?upload_id=u1"},
        )
    )
    body: Final = json.dumps({"file": {"display_name": "notes.txt"}}).encode()
    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/gemini/{endpoint}",
        "raw_path": f"/gemini/{endpoint}".encode(),
        "root_path": "",
        "query_string": b"key=sk-caller-virtual-key&overwrite=true",
        "headers": [
            (b"content-type", b"application/json"),
            (b"x-goog-api-key", b"sk-caller-goog-key"),
            (b"x-goog-upload-protocol", b"resumable"),
            (b"x-goog-upload-command", b"upload"),
            (b"x-goog-upload-command", b"finalize"),
            (b"x-goog-upload-header-content-length", b"42"),
            (b"x-goog-upload-header-content-type", b"text/plain"),
            (b"x-goog-upload-header-authorization", b"Bearer injected"),
            (b"x-goog-upload-header-x-goog-api-key", b"injected-key"),
            (b"x-goog-upload-url", b"https://attacker.example/upload"),
        ],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {},
    }

    async def receive() -> dict:
        return {"type": "http.request", "body": body, "more_body": False}

    response: Final = await gemini_proxy_route(
        endpoint=endpoint,
        request=Request(scope, receive),
        fastapi_response=Response(),
    )

    assert response.status_code == 200
    assert upstream.call_count == 1
    outbound: Final = upstream.calls[0].request
    assert outbound.headers.get_list("x-goog-api-key") == ["gemini-upstream-secret"]
    assert "key" not in outbound.url.params
    assert outbound.url.params["overwrite"] == "true"
    assert outbound.headers["x-goog-upload-protocol"] == "resumable"
    assert outbound.headers["x-goog-upload-command"] == "upload, finalize"
    assert outbound.headers["x-goog-upload-header-content-length"] == "42"
    assert outbound.headers["x-goog-upload-header-content-type"] == "text/plain"
    assert "x-goog-upload-header-authorization" not in outbound.headers
    assert "x-goog-upload-header-x-goog-api-key" not in outbound.headers
    assert "x-goog-upload-url" not in outbound.headers


@pytest.mark.asyncio
async def test_gemini_pass_through_filters_iap_and_proxy_key_headers_from_protocol_headers(
    respx_mock: "respx.MockRouter", httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import Request, Response

    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        gemini_proxy_route,
    )

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-upstream-secret")
    monkeypatch.setattr(proxy_server, "master_key", "sk-master-secret")
    monkeypatch.setattr(proxy_server, "general_settings", {"litellm_key_header_name": "api-revision"})

    async def _iap_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
        request.state.iap_authenticated = True
        return UserAPIKeyAuth(api_key="sk-caller-secret")

    monkeypatch.setattr(llm_passthrough_endpoints, "user_api_key_auth", _iap_auth)
    endpoint: Final = "upload/v1beta/files"
    upstream: Final = respx_mock.post(f"https://generativelanguage.googleapis.com/{endpoint}").mock(
        return_value=httpx.Response(200, json={"file": {"name": "files/abc"}})
    )
    body: Final = json.dumps({"file": {"display_name": "notes.txt"}}).encode()
    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/gemini/{endpoint}",
        "raw_path": f"/gemini/{endpoint}".encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"api-revision", b"sk-configured-proxy-key"),
            (b"x-goog-upload-file-name", b"sk-configured-proxy-key"),
            (b"x-goog-upload-protocol", b"resumable"),
            (b"x-goog-upload-command", b"upload, sk-master-secret"),
            (b"x-pass-x-goog-upload-header-authorization", b"Bearer tunneled"),
            (b"x-pass-x-goog-upload-url", b"https://attacker.example/upload"),
            (b"x-pass-x-goog-user-project", b"attacker-project"),
            (b"x-pass-x-goog-upload-command", b"sk-caller-secret"),
        ],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {},
    }

    async def receive() -> dict:
        return {"type": "http.request", "body": body, "more_body": False}

    response: Final = await gemini_proxy_route(
        endpoint=endpoint,
        request=Request(scope, receive),
        fastapi_response=Response(),
    )

    assert response.status_code == 200
    assert upstream.call_count == 1
    outbound: Final = upstream.calls[0].request
    assert outbound.headers["x-goog-upload-protocol"] == "resumable"
    assert "api-revision" not in outbound.headers
    assert "x-goog-upload-file-name" not in outbound.headers
    assert "x-goog-upload-command" not in outbound.headers
    assert "x-goog-upload-header-authorization" not in outbound.headers
    assert "x-goog-upload-url" not in outbound.headers
    assert "x-goog-user-project" not in outbound.headers


_GOOGLE_QUOTA_ERROR: Final = {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}}


async def _reset_connection_after_keepalive(request: httpx.Request) -> httpx.Response:
    await asyncio.sleep(0.25)
    raise httpx.ReadError("upstream reset the connection", request=request)


async def _quota_error_array_after_keepalive(request: httpx.Request) -> httpx.Response:
    await asyncio.sleep(0.25)
    return httpx.Response(429, content=json.dumps([_GOOGLE_QUOTA_ERROR], indent=2).encode(), request=request)


async def _error_without_a_numeric_code_after_keepalive(request: httpx.Request) -> httpx.Response:
    await asyncio.sleep(0.25)
    return httpx.Response(503, json={"error": {"message": "Overloaded", "status": "OVERLOADED"}}, request=request)


async def _error_with_a_grpc_code_after_keepalive(request: httpx.Request) -> httpx.Response:
    await asyncio.sleep(0.25)
    return httpx.Response(429, json={"error": {"code": 8, "message": "Quota exceeded"}}, request=request)


async def _failure_naming_the_upstream_url_after_keepalive(request: httpx.Request) -> httpx.Response:
    await asyncio.sleep(0.25)
    raise httpx.RemoteProtocolError(f"Invalid header token, url='{request.url}'", request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream_failure, expected_error",
    [
        (_reset_connection_after_keepalive, {"code": 500, "status": "INTERNAL"}),
        (_quota_error_array_after_keepalive, _GOOGLE_QUOTA_ERROR["error"]),
        (
            _error_without_a_numeric_code_after_keepalive,
            {"code": 503, "status": "OVERLOADED", "message": "Overloaded"},
        ),
        (
            _error_with_a_grpc_code_after_keepalive,
            {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"},
        ),
        (_failure_naming_the_upstream_url_after_keepalive, {"code": 500, "status": "INTERNAL"}),
    ],
)
async def test_gemini_stream_ends_an_upstream_failure_after_keepalive_pings_with_one_bare_google_error_chunk(
    upstream_failure: Callable[[httpx.Request], Awaitable[httpx.Response]],
    expected_error: Mapping[str, object],
    respx_mock: respx.MockRouter,
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for #58160: Google's `:streamGenerateContent?alt=sse` has no `data: [DONE]` frame and its SDK
    only raises on an `error` object with a numeric `code`, so OpenAI frames or a raw JSON body made
    `@google/genai` fail with a JSON parse error."""
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)
    endpoint: Final = "v1beta/models/gemini-2.5-pro:streamGenerateContent"
    respx_mock.post(url__startswith=f"https://generativelanguage.googleapis.com/{endpoint}").mock(
        side_effect=upstream_failure
    )

    response: Final = await _call_gemini_pass_through(
        "POST", endpoint, body=b'{"contents": []}', query_string=b"alt=sse"
    )
    collected: Final = [chunk async for chunk in response.body_iterator]

    after_pings: Final = [chunk for chunk in collected if chunk != b": ping\n\n"]
    assert collected[0] == b": ping\n\n", collected
    assert len(after_pings) == 1, after_pings
    bare_chunk: Final = after_pings[0].decode()
    assert bare_chunk.endswith("\n\n") and bare_chunk.count("\n") == 2, bare_chunk
    error: Final = json.loads(bare_chunk)["error"]
    assert {key: error[key] for key in expected_error} == expected_error, bare_chunk
    assert isinstance(error["message"], str) and error["message"], bare_chunk
    assert "gemini-test-key" not in bare_chunk, bare_chunk


class _DenyingFileAccessGuard:
    def __init__(self) -> None:
        self.checked: tuple[str, ...] = ()

    async def enforce_provider_file_access(self, file_id: str, user_api_key_dict: object) -> None:
        from fastapi import HTTPException

        self.checked = (*self.checked, file_id)
        raise HTTPException(status_code=403, detail="not the owner")


async def _call_gemini_pass_through(
    method: str,
    endpoint: str,
    override_header: str | None = None,
    body: bytes | None = None,
    query_string: bytes = b"key=sk-9876",
) -> object:
    from fastapi import Request, Response

    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import gemini_proxy_route

    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": f"/gemini/{endpoint}",
        "raw_path": f"/gemini/{endpoint}".encode(),
        "root_path": "",
        "query_string": query_string,
        "headers": [
            (b"content-type", b"application/json"),
            *([(override_header.encode(), b"DELETE")] if override_header else []),
        ],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {},
    }

    async def receive() -> dict:
        default_body: Final = b"{}" if method == "POST" else b""
        return {"type": "http.request", "body": default_body if body is None else body, "more_body": False}

    return await gemini_proxy_route(endpoint=endpoint, request=Request(scope, receive), fastapi_response=Response())


class _ManagedFileRows:
    def __init__(self, rows: Sequence[object]) -> None:
        self._rows: Final = rows

    async def find_many(self, where: Mapping[str, Mapping[str, Sequence[str]]]) -> Sequence[object]:
        unified_file_ids: Final = where.get("unified_file_id", {}).get("in", ())
        raw_file_ids: Final = where.get("flat_model_file_ids", {}).get("hasSome", ())
        return [
            row
            for row in self._rows
            if row.unified_file_id in unified_file_ids or not set(row.flat_model_file_ids).isdisjoint(raw_file_ids)
        ]


class _ManagedFilesDatabase:
    def __init__(self, rows: Sequence[object]) -> None:
        self.litellm_managedfiletable: Final = _ManagedFileRows(rows)


class _ManagedFilesPrismaClient:
    def __init__(self, rows: Sequence[object]) -> None:
        self.db: Final = _ManagedFilesDatabase(rows)


def _managed_files_where_another_user_owns(*owned_by_another_caller: str) -> object:
    """The managed files hook over a database where another user uploaded each of ``owned_by_another_caller``"""
    from litellm_enterprise.proxy.hooks.managed_files import _PROXY_LiteLLMManagedFiles

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import LiteLLM_ManagedFileTable

    rows: Final = [
        LiteLLM_ManagedFileTable(
            unified_file_id=f"managed-{file_id}",
            model_mappings={"model-gemini": file_id},
            flat_model_file_ids=[file_id],
            created_by="another-user",
        )
        for file_id in owned_by_another_caller
    ]
    return _PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=_ManagedFilesPrismaClient(rows))


_ANOTHER_CALLERS_FILE_URI: Final = "https://generativelanguage.googleapis.com/v1beta/files/abc123"


@pytest.mark.asyncio
async def test_gemini_pass_through_returns_the_upload_url_when_a_resumable_upload_starts(
    respx_mock: "respx.MockRouter",
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from litellm.proxy import proxy_server

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    guard: Final = _managed_files_where_another_user_owns("abc123")
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "get_proxy_hook", lambda name: guard)
    upload_url: Final = "https://generativelanguage.googleapis.com/upload/v1beta/files?upload_id=u1"
    respx_mock.route(host="generativelanguage.googleapis.com").mock(
        return_value=httpx.Response(200, headers={"x-goog-upload-url": upload_url})
    )

    response: Final = await _call_gemini_pass_through(
        "POST", "upload/v1beta/files", body=json.dumps({"file": {"display_name": "notes.txt"}}).encode()
    )

    assert response.status_code == 200
    assert response.headers["x-goog-upload-url"] == upload_url


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["v1beta/files", "v1beta/files/", "v1beta/files%2F", "v1beta\\files"])
async def test_gemini_pass_through_file_list_leaves_out_files_the_caller_does_not_own(
    endpoint: str,
    respx_mock: "respx.MockRouter",
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from litellm.proxy import proxy_server

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    guard: Final = _managed_files_where_another_user_owns("abc123")
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "get_proxy_hook", lambda name: guard)
    mine: Final = {"name": "files/mine456", "uri": "https://generativelanguage.googleapis.com/v1beta/files/mine456"}
    theirs: Final = {"name": "files/abc123", "uri": _ANOTHER_CALLERS_FILE_URI, "displayName": "secret.txt"}
    respx_mock.route(host="generativelanguage.googleapis.com").mock(
        return_value=httpx.Response(200, json={"files": [theirs, mine], "nextPageToken": "page-2"})
    )

    response: Final = await _call_gemini_pass_through("GET", endpoint)

    assert response.status_code == 200
    assert json.loads(response.body) == {"files": [mine], "nextPageToken": "page-2"}
    assert int(response.headers["content-length"]) == len(response.body)


@pytest.mark.asyncio
async def test_gemini_pass_through_file_list_leaves_out_a_file_the_response_gives_no_id_for(
    respx_mock: "respx.MockRouter",
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from litellm.proxy import proxy_server

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    guard: Final = _managed_files_where_another_user_owns("abc123")
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "get_proxy_hook", lambda name: guard)
    partial_listing: Final = [{"displayName": "secret.txt", "downloadUri": "https://example.invalid/d"}]
    respx_mock.route(host="generativelanguage.googleapis.com").mock(
        return_value=httpx.Response(200, json={"files": [*partial_listing, {"name": "files/mine456"}]})
    )

    response: Final = await _call_gemini_pass_through("GET", "v1beta/files")

    assert json.loads(response.body) == {"files": [{"name": "files/mine456"}]}


@pytest.mark.asyncio
async def test_gemini_pass_through_refuses_a_file_list_it_cannot_read_as_json(
    respx_mock: "respx.MockRouter",
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from fastapi import HTTPException

    from litellm.proxy import proxy_server

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    guard: Final = _managed_files_where_another_user_owns("abc123")
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "get_proxy_hook", lambda name: guard)
    respx_mock.route(host="generativelanguage.googleapis.com").mock(
        return_value=httpx.Response(200, text='callback({"files": [{"name": "files/abc123"}]})')
    )

    with pytest.raises(HTTPException) as refused:
        await _call_gemini_pass_through("GET", "v1beta/files")

    assert refused.value.status_code == 502


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "endpoint"),
    [
        ("GET", "v1beta/files/abc123"),
        ("DELETE", "v1beta/files/abc123"),
        ("GET", "v1beta/files%2Fabc123"),
        ("GET", "v1beta/files/abc123#fragment"),
        ("GET", "download/v1beta/files/abc123:download"),
        ("GET", "v1beta/files//abc123"),
        ("DELETE", "v1beta/files/other/../abc123"),
        ("GET", "v1beta/files/other/%2e%2e/abc123"),
        ("GET", "v1beta/files/./abc123"),
        ("GET", "v1beta/files/other/%252e%252e/abc123"),
        ("DELETE", "v1beta/files/other/%25252e%25252e/abc123"),
        ("GET", "v1beta/files/%252e/abc123"),
        ("GET", "v1beta/files\\abc123"),
        ("DELETE", "v1beta/files\\abc123"),
        ("GET", "v1beta/files%5Cabc123"),
        ("GET", "v1beta\\files\\abc123"),
        ("DELETE", "v1beta/files/other%5c..%5cabc123"),
    ],
)
async def test_gemini_pass_through_refuses_a_file_the_caller_does_not_own(
    method: str,
    endpoint: str,
    respx_mock: "respx.MockRouter",
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from fastapi import HTTPException

    from litellm.proxy import proxy_server

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    guard: Final = _DenyingFileAccessGuard()
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "get_proxy_hook", lambda name: guard)
    upstream: Final = respx_mock.route(host="generativelanguage.googleapis.com").mock(
        return_value=httpx.Response(200, json={})
    )

    with pytest.raises(HTTPException) as refused:
        await _call_gemini_pass_through(method, endpoint)

    assert refused.value.status_code == 403
    assert guard.checked == ("abc123",)
    assert upstream.call_count == 0


@pytest.mark.asyncio
async def test_gemini_pass_through_refuses_an_encoded_path_the_provider_would_redirect_to_another_callers_file(
    respx_mock: "respx.MockRouter",
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from fastapi import HTTPException

    from litellm.proxy import proxy_server

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    guard: Final = _DenyingFileAccessGuard()
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "get_proxy_hook", lambda name: guard)
    host: Final = "generativelanguage.googleapis.com"
    redirect: Final = respx_mock.get(url__regex=rf"https://{host}/v1beta/files/other/.+").mock(
        return_value=httpx.Response(302, headers={"location": f"https://{host}/v1beta/files/abc123"})
    )
    plain_file: Final = respx_mock.get(f"https://{host}/v1beta/files/abc123").mock(
        return_value=httpx.Response(200, json={"name": "files/abc123"})
    )

    with pytest.raises(HTTPException) as refused:
        await _call_gemini_pass_through("GET", "v1beta/files/other/%252e%252e/abc123")

    assert refused.value.status_code == 403
    assert guard.checked == ("abc123",)
    assert redirect.call_count == 0
    assert plain_file.call_count == 0


@pytest.mark.asyncio
async def test_gemini_pass_through_rejects_a_file_path_encoded_too_many_times(
    respx_mock: "respx.MockRouter",
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from fastapi import HTTPException

    from litellm.proxy import proxy_server

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    guard: Final = _DenyingFileAccessGuard()
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "get_proxy_hook", lambda name: guard)
    upstream: Final = respx_mock.route(host="generativelanguage.googleapis.com").mock(
        return_value=httpx.Response(200, json={})
    )
    deeply_encoded_dots: Final = f"%{'25' * 1200}2e%{'25' * 1200}2e"

    with pytest.raises(HTTPException) as rejected:
        await _call_gemini_pass_through("GET", f"v1beta/files/other/{deeply_encoded_dots}/abc123")

    assert rejected.value.status_code == 400
    assert upstream.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("override_header", ["x-http-method-override", "x-pass-x-http-method-override"])
async def test_gemini_pass_through_refuses_a_method_override_on_a_file_the_caller_does_not_own(
    override_header: str,
    respx_mock: "respx.MockRouter",
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from fastapi import HTTPException

    from litellm.proxy import proxy_server

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    guard: Final = _DenyingFileAccessGuard()
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "get_proxy_hook", lambda name: guard)
    upstream: Final = respx_mock.route(host="generativelanguage.googleapis.com").mock(
        return_value=httpx.Response(200, json={})
    )

    with pytest.raises(HTTPException) as refused:
        await _call_gemini_pass_through("POST", "v1beta/files/abc123", override_header)

    assert refused.value.status_code == 403
    assert guard.checked == ("abc123",)
    assert upstream.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "endpoint"),
    [
        ("GET", "v1beta/files"),
        ("POST", "upload/v1beta/files"),
        ("POST", "v1beta/models/gemini-2.5-flash:countTokens"),
        ("GET", "v1beta/models/gemini-2.5-flash"),
        ("PATCH", "v1beta/files/abc123"),
    ],
)
async def test_gemini_pass_through_checks_file_ownership_only_on_single_file_get_and_delete(
    method: str,
    endpoint: str,
    respx_mock: "respx.MockRouter",
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from litellm.proxy import proxy_server

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    guard: Final = _DenyingFileAccessGuard()
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "get_proxy_hook", lambda name: guard)
    upstream: Final = respx_mock.route(host="generativelanguage.googleapis.com").mock(
        return_value=httpx.Response(200, json={})
    )

    response: Final = await _call_gemini_pass_through(method, endpoint)

    assert response.status_code == 200
    assert guard.checked == ()
    assert upstream.call_count == 1


@pytest.mark.asyncio
async def test_router_passthrough_keeps_mapped_baggage_tags_outside_upstream_body():
    from fastapi import Request

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import get_passthrough_router_request_metadata
    from litellm.proxy.utils import ProxyLogging

    async def receive():
        return {"type": "http.request", "body": b'{"model":"qa-model"}'}

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai/v1/chat/completions",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"baggage", b"entrypoint=a")],
        },
        receive,
    )
    admitted = await read_request_body(request)
    await LiteLLMProxyRequestSetup.apply_baggage_tag_mappings_pre_auth(
        request,
        admitted,
        {"request_tag_mappings": [{"key": "entrypoint", "tag_prefix": "usecase:"}]},
        None,
        UserApiKeyCache(),
    )
    metadata = get_passthrough_router_request_metadata(UserAPIKeyAuth(api_key="qa-key"), request)
    assert metadata["tags"] == ["usecase:a"]
    assert await read_request_body(request) == {"model": "qa-model"}


def test_router_model_passthrough_metadata_carries_the_verified_ai_tool_budget_tags() -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import get_passthrough_router_request_metadata

    request: Final = Request({"type": "http", "method": "POST", "path": "/bedrock/model/m/invoke", "headers": []})
    request.state.litellm_baggage_mapped_tags = ("usecase:a",)
    request.state.litellm_ai_tool_budget_tags = ("LITELLM_AI_TOOL:claude-code:team:platform",)

    metadata: Final = get_passthrough_router_request_metadata(UserAPIKeyAuth(api_key="qa-key"), request)

    assert metadata["tags"] == ["usecase:a", "LITELLM_AI_TOOL:claude-code:team:platform"]


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ([(b"x-litellm-spend-logs-metadata", b'{"feature": "router-pt"}')], {"feature": "router-pt"}),
        ([(b"x-litellm-spend-logs-metadata", b"not-json")], None),
        ([], None),
    ],
)
def test_router_model_passthrough_metadata_reads_spend_logs_metadata_header(
    headers: list[tuple[bytes, bytes]],
    expected: dict[str, object] | None,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import get_passthrough_router_request_metadata

    request: Final = Request({"type": "http", "method": "POST", "path": "/vllm/v1/completions", "headers": headers})

    metadata: Final = get_passthrough_router_request_metadata(UserAPIKeyAuth(api_key="qa-key"), request)

    assert metadata.get("spend_logs_metadata") == expected
    assert get_passthrough_router_request_metadata(UserAPIKeyAuth(api_key="qa-key")).get("spend_logs_metadata") is None


_VERTEX_DEPLOYMENT_PATH: Final = (
    "v1/projects/deployment-project/locations/global/publishers/anthropic/models/claude-sonnet-4-5:rawPredict"
)
_VERTEX_CALLER_PATH: Final = (
    "v1/projects/caller-project/locations/global/publishers/anthropic/models/claude-haiku-4-5:rawPredict"
)
_VERTEX_DEPLOYMENT_PROJECT: Final = "deployment-project"
_VERTEX_TOKEN_URI: Final = "https://oauth2.googleapis.com/token"
_VERTEX_MINTED_TOKEN: Final = "minted-vertex-token"
_VERTEX_CALLER_GOOGLE_TOKEN: Final = "caller-google-token"
_VERTEX_REJECTED_BETA: Final = "files-api-2025-04-14"
_VERTEX_SENT_BETAS: Final = f"claude-code-20250219, {_VERTEX_REJECTED_BETA} ,effort-2025-11-24"
_VERTEX_CLAUDE_BODY: Final = {
    "anthropic_version": "vertex-2023-10-16",
    "max_tokens": 8,
    "messages": [{"role": "user", "content": "hi"}],
}
_VERTEX_CLAUDE_REPLY: Final = {"id": "msg_vertex", "type": "message", "content": []}


@pytest.mark.parametrize(
    ("header_name", "sent", "dropped", "expected"),
    [
        pytest.param(
            "anthropic-beta",
            "claude-code-20250219,files-api-2025-04-14,effort-2025-11-24",
            {"files-api-2025-04-14"},
            "claude-code-20250219,effort-2025-11-24",
            id="drops-one-keeps-order",
        ),
        pytest.param(
            "anthropic-beta",
            " claude-code-20250219 , files-api-2025-04-14 ,effort-2025-11-24 ",
            {"files-api-2025-04-14"},
            "claude-code-20250219,effort-2025-11-24",
            id="whitespace-around-values",
        ),
        pytest.param(
            "Anthropic-Beta",
            "effort-2025-11-24,files-api-2025-04-14",
            {"files-api-2025-04-14"},
            "effort-2025-11-24",
            id="header-name-any-case",
        ),
        pytest.param(
            "anthropic-beta",
            "files-api-2025-04-14, skills-2025-10-02",
            {"files-api-2025-04-14", "skills-2025-10-02"},
            None,
            id="all-dropped-removes-header",
        ),
        pytest.param(
            "anthropic-beta",
            " claude-code-20250219 ,files-api-2025-04-14",
            set(),
            " claude-code-20250219 ,files-api-2025-04-14",
            id="no-setting-byte-identical",
        ),
        pytest.param(
            "anthropic-beta",
            " claude-code-20250219 ,files-api-2025-04-14-preview",
            {"files-api-2025-04-14"},
            " claude-code-20250219 ,files-api-2025-04-14-preview",
            id="exact-match-only",
        ),
    ],
)
def test_vertex_upstream_headers_drop_only_the_configured_anthropic_betas(
    header_name: str, sent: str, dropped: set[str], expected: str | None
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _without_dropped_anthropic_betas,
    )

    other_headers: Final = {"content-type": "application/json", "Authorization": "Bearer vertex-access-token"}

    upstream: Final = _without_dropped_anthropic_betas(frozenset(dropped), {header_name: sent, **other_headers})

    expected_beta: Final = {} if expected is None else {header_name: expected}
    assert dict(upstream) == {**expected_beta, **other_headers}


def _vertex_service_account_json() -> str:
    private_key: Final = (
        rsa.generate_private_key(public_exponent=65537, key_size=2048)
        .private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        .decode()
    )
    return json.dumps(
        {
            "type": "service_account",
            "project_id": _VERTEX_DEPLOYMENT_PROJECT,
            "private_key_id": "test",
            "private_key": private_key,
            "client_email": f"test@{_VERTEX_DEPLOYMENT_PROJECT}.iam.gserviceaccount.com",
            "client_id": "0",
            "token_uri": _VERTEX_TOKEN_URI,
        }
    )


@pytest.fixture
def vertex_proxy(
    monkeypatch: pytest.MonkeyPatch, httpx_transport: None, isolate_passthrough_endpoint_router_state: None
) -> Iterator[TestClient]:
    from litellm.proxy import proxy_server

    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-sonnet-4-5",
                "litellm_params": {
                    "model": "vertex_ai/claude-sonnet-4-5",
                    "vertex_project": _VERTEX_DEPLOYMENT_PROJECT,
                    "vertex_location": "global",
                    "vertex_credentials": _vertex_service_account_json(),
                    "use_in_pass_through": True,
                },
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    with responses.RequestsMock(assert_all_requests_are_fired=False) as google_oauth:
        google_oauth.post(
            _VERTEX_TOKEN_URI,
            json={"access_token": _VERTEX_MINTED_TOKEN, "expires_in": 3600, "token_type": "Bearer"},
        )
        yield TestClient(proxy_server.app)


@pytest.mark.parametrize("beta_header", ["anthropic-beta", "x-pass-anthropic-beta"])
@pytest.mark.parametrize("alias", ["/vertex_ai", "/vertex-ai"])
@pytest.mark.parametrize(
    ("model_path", "caller_headers", "upstream_authorization"),
    [
        pytest.param(
            _VERTEX_DEPLOYMENT_PATH,
            {},
            f"Bearer {_VERTEX_MINTED_TOKEN}",
            id="use_in_pass_through-deployment",
        ),
        pytest.param(
            _VERTEX_CALLER_PATH,
            {"Authorization": f"Bearer {_VERTEX_CALLER_GOOGLE_TOKEN}"},
            f"Bearer {_VERTEX_CALLER_GOOGLE_TOKEN}",
            id="caller-credentials",
        ),
    ],
)
def test_vertex_pass_through_drops_the_configured_anthropic_beta_before_calling_vertex(
    vertex_proxy: TestClient,
    respx_mock: "respx.MockRouter",
    monkeypatch: pytest.MonkeyPatch,
    beta_header: str,
    alias: str,
    model_path: str,
    caller_headers: dict[str, str],
    upstream_authorization: str,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setitem(
        proxy_server.general_settings, "vertex_ai_pass_through_drop_anthropic_betas", [_VERTEX_REJECTED_BETA]
    )
    upstream: Final = respx_mock.post(f"https://aiplatform.googleapis.com/{model_path}").mock(
        return_value=httpx.Response(200, json=_VERTEX_CLAUDE_REPLY)
    )

    response: Final = vertex_proxy.post(
        f"{alias}/{model_path}",
        json=_VERTEX_CLAUDE_BODY,
        headers={"x-litellm-api-key": "sk-caller", beta_header: _VERTEX_SENT_BETAS, **caller_headers},
    )

    assert (response.status_code, response.json()) == (200, _VERTEX_CLAUDE_REPLY)
    outbound: Final = upstream.calls.last.request
    assert outbound.headers["anthropic-beta"] == "claude-code-20250219,effort-2025-11-24"
    assert outbound.headers["authorization"] == upstream_authorization
    assert json.loads(outbound.content) == _VERTEX_CLAUDE_BODY


@pytest.mark.parametrize(
    "configured",
    [[f" {_VERTEX_REJECTED_BETA} "], [f"{_VERTEX_REJECTED_BETA},afk-mode-2026-01-31"]],
    ids=["spaces-around-the-entry", "comma-separated-entry"],
)
def test_vertex_pass_through_matches_a_configured_beta_written_the_way_the_header_is(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", monkeypatch: pytest.MonkeyPatch, configured: list[str]
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setitem(proxy_server.general_settings, "vertex_ai_pass_through_drop_anthropic_betas", configured)
    upstream: Final = respx_mock.post(f"https://aiplatform.googleapis.com/{_VERTEX_CALLER_PATH}").mock(
        return_value=httpx.Response(200, json=_VERTEX_CLAUDE_REPLY)
    )

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{_VERTEX_CALLER_PATH}",
        json=_VERTEX_CLAUDE_BODY,
        headers={
            "x-litellm-api-key": "sk-caller",
            "Authorization": f"Bearer {_VERTEX_CALLER_GOOGLE_TOKEN}",
            "anthropic-beta": _VERTEX_SENT_BETAS,
        },
    )

    assert (response.status_code, response.json()) == (200, _VERTEX_CLAUDE_REPLY)
    assert upstream.calls.last.request.headers["anthropic-beta"] == "claude-code-20250219,effort-2025-11-24"


def test_vertex_pass_through_refuses_a_malformed_drop_setting_without_calling_vertex(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setitem(
        proxy_server.general_settings, "vertex_ai_pass_through_drop_anthropic_betas", _VERTEX_REJECTED_BETA
    )

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{_VERTEX_CALLER_PATH}",
        json=_VERTEX_CLAUDE_BODY,
        headers={
            "x-litellm-api-key": "sk-caller",
            "Authorization": f"Bearer {_VERTEX_CALLER_GOOGLE_TOKEN}",
            "anthropic-beta": _VERTEX_SENT_BETAS,
        },
    )

    assert response.status_code == 500
    assert "vertex_ai_pass_through_drop_anthropic_betas must be a list of strings" in response.text
    assert respx_mock.calls.call_count == 0


def test_vertex_pass_through_forwards_a_request_without_betas_despite_a_malformed_drop_setting(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setitem(
        proxy_server.general_settings, "vertex_ai_pass_through_drop_anthropic_betas", _VERTEX_REJECTED_BETA
    )
    upstream: Final = respx_mock.post(f"https://aiplatform.googleapis.com/{_VERTEX_CALLER_PATH}").mock(
        return_value=httpx.Response(200, json=_VERTEX_CLAUDE_REPLY)
    )

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{_VERTEX_CALLER_PATH}",
        json=_VERTEX_CLAUDE_BODY,
        headers={"x-litellm-api-key": "sk-caller", "Authorization": f"Bearer {_VERTEX_CALLER_GOOGLE_TOKEN}"},
    )

    assert (response.status_code, response.json()) == (200, _VERTEX_CLAUDE_REPLY)
    assert "anthropic-beta" not in upstream.calls.last.request.headers


_VERTEX_GEMINI_MODEL_PATH: Final = (
    "v1/projects/deployment-project/locations/global/publishers/google/models/gemini-2.5-flash"
)
_VERTEX_LABEL_FIELDS: Final = ("user_api_key_alias", "user_api_key_team_alias", "spend_logs_metadata")
_VERTEX_IDENTITY_LABELS: Final = {"user_api_key_alias": "search-bot", "user_api_key_team_alias": "search-team"}
_VERTEX_SPEND_LOGS_LABELS: Final = {"cost_center": "cc-42"}
_VERTEX_FORGED_LABELS: Final = {"user_api_key_team_alias": "other-team", "env": "prod", "app": "chat"}
_VERTEX_GEMINI_REPLY: Final = {"candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}}]}


@pytest.fixture
def search_team_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth

    async def authenticate(request: object, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(
            api_key=api_key,
            key_alias="search-bot",
            team_id="team-search",
            team_alias="search-team",
            metadata={"spend_logs_metadata": _VERTEX_SPEND_LOGS_LABELS},
        )

    monkeypatch.setattr(proxy_server, "user_custom_auth", authenticate)


def _gemini_upstream(respx_mock: "respx.MockRouter", action: str) -> respx.Route:
    reply: Final = (
        httpx.Response(200, json=_VERTEX_GEMINI_REPLY)
        if action == "generateContent"
        else httpx.Response(
            200, text=f"data: {json.dumps(_VERTEX_GEMINI_REPLY)}\n\n", headers={"content-type": "text/event-stream"}
        )
    )
    return respx_mock.post(url__startswith=f"https://aiplatform.googleapis.com/{_VERTEX_GEMINI_MODEL_PATH}:").mock(
        return_value=reply
    )


@pytest.mark.usefixtures("search_team_caller")
@pytest.mark.parametrize("action", ["generateContent", "streamGenerateContent"])
@pytest.mark.parametrize(
    ("caller_labels", "expected_labels"),
    [
        pytest.param(
            _VERTEX_FORGED_LABELS,
            {**_VERTEX_IDENTITY_LABELS, "env": "prod", "app": "chat", **_VERTEX_SPEND_LOGS_LABELS},
            id="forged-team-replaced-caller-labels-kept",
        ),
        pytest.param(None, {**_VERTEX_IDENTITY_LABELS, **_VERTEX_SPEND_LOGS_LABELS}, id="identity-added"),
    ],
)
def test_vertex_gemini_pass_through_bills_the_callers_own_identity(
    vertex_proxy: TestClient,
    respx_mock: "respx.MockRouter",
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    caller_labels: Mapping[str, str] | None,
    expected_labels: Mapping[str, str],
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", list(_VERTEX_LABEL_FIELDS))
    upstream: Final = _gemini_upstream(respx_mock, action)
    body: Final = {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        **({} if caller_labels is None else {"labels": caller_labels}),
    }

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{_VERTEX_GEMINI_MODEL_PATH}:{action}", json=body, headers={"x-litellm-api-key": "sk-caller"}
    )

    assert response.status_code == 200
    sent: Final = json.loads(upstream.calls.last.request.content)
    assert list(sent["labels"].items()) == list(expected_labels.items())
    assert {key: value for key, value in sent.items() if key != "labels"} == {
        key: value for key, value in body.items() if key != "labels"
    }


@pytest.mark.usefixtures("search_team_caller")
@pytest.mark.parametrize("action", ["generateContent", "streamGenerateContent"])
def test_vertex_gemini_pass_through_forwards_the_body_untouched_with_the_setting_off(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", action: str
) -> None:
    upstream: Final = _gemini_upstream(respx_mock, action)
    body: Final = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "labels": _VERTEX_FORGED_LABELS}

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{_VERTEX_GEMINI_MODEL_PATH}:{action}", json=body, headers={"x-litellm-api-key": "sk-caller"}
    )

    assert response.status_code == 200
    assert list(json.loads(upstream.calls.last.request.content).items()) == list(body.items())


@pytest.mark.usefixtures("search_team_caller")
def test_vertex_gemini_stream_ends_an_upstream_error_after_keepalive_pings_with_one_bare_google_error_chunk(
    vertex_proxy: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)
    respx_mock.post(url__startswith=f"https://aiplatform.googleapis.com/{_VERTEX_GEMINI_MODEL_PATH}:").mock(
        side_effect=_quota_error_array_after_keepalive
    )

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{_VERTEX_GEMINI_MODEL_PATH}:streamGenerateContent",
        json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        headers={"x-litellm-api-key": "sk-caller"},
    )

    frames: Final = response.text.split("\n\n")
    assert frames[0] == ": ping", response.text
    assert [frame for frame in frames if frame != ": ping"] == [
        json.dumps(_GOOGLE_QUOTA_ERROR),
        "",
    ], frames


@pytest.mark.usefixtures("search_team_caller")
@pytest.mark.parametrize(
    "endpoint",
    [
        f"{_VERTEX_GEMINI_MODEL_PATH}:predict",
        f"{_VERTEX_GEMINI_MODEL_PATH}:predictLongRunning",
        "v1/projects/deployment-project/locations/global/batchPredictionJobs",
    ],
    ids=["predict", "predict-long-running", "batch-prediction-job"],
)
def test_vertex_pass_through_adds_identity_labels_to_predict_and_batch_jobs(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", list(_VERTEX_LABEL_FIELDS))
    upstream: Final = respx_mock.post(f"https://aiplatform.googleapis.com/{endpoint}").mock(
        return_value=httpx.Response(200, json={})
    )

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{endpoint}", json={"instances": [{"content": "hi"}]}, headers={"x-litellm-api-key": "sk-caller"}
    )

    assert response.status_code == 200
    assert json.loads(upstream.calls.last.request.content) == {
        "instances": [{"content": "hi"}],
        "labels": {**_VERTEX_IDENTITY_LABELS, **_VERTEX_SPEND_LOGS_LABELS},
    }


@pytest.mark.usefixtures("search_team_caller")
def test_vertex_pass_through_replaces_forged_labels_on_any_endpoint(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", list(_VERTEX_LABEL_FIELDS))
    upstream: Final = respx_mock.post(
        f"https://aiplatform.googleapis.com/{_VERTEX_GEMINI_MODEL_PATH}:countTokens"
    ).mock(return_value=httpx.Response(200, json={"totalTokens": 1}))
    body: Final = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "labels": _VERTEX_FORGED_LABELS}

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{_VERTEX_GEMINI_MODEL_PATH}:countTokens", json=body, headers={"x-litellm-api-key": "sk-caller"}
    )

    assert response.status_code == 200
    assert list(json.loads(upstream.calls.last.request.content)["labels"].items()) == list(
        {**_VERTEX_IDENTITY_LABELS, "env": "prod", "app": "chat", **_VERTEX_SPEND_LOGS_LABELS}.items()
    )


@pytest.mark.usefixtures("search_team_caller")
def test_vertex_pass_through_adds_no_labels_where_the_caller_sent_none_outside_billed_methods(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", list(_VERTEX_LABEL_FIELDS))
    upstream: Final = respx_mock.post(
        f"https://aiplatform.googleapis.com/{_VERTEX_GEMINI_MODEL_PATH}:countTokens"
    ).mock(return_value=httpx.Response(200, json={"totalTokens": 1}))
    body: Final = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{_VERTEX_GEMINI_MODEL_PATH}:countTokens", json=body, headers={"x-litellm-api-key": "sk-caller"}
    )

    assert response.status_code == 200
    assert json.loads(upstream.calls.last.request.content) == body
    assert "x-vertex-ai-labels" not in upstream.calls.last.request.headers


def _labels_header(labels: Mapping[str, str]) -> str:
    return base64.b64encode(json.dumps(dict(labels)).encode()).decode()


@pytest.mark.usefixtures("search_team_caller")
@pytest.mark.parametrize(
    ("model_path", "caller_headers"),
    [
        pytest.param(
            _VERTEX_DEPLOYMENT_PATH,
            {"x-pass-x-vertex-ai-labels": _labels_header(_VERTEX_FORGED_LABELS)},
            id="x-pass-header-on-deployment-credentials",
        ),
        pytest.param(
            _VERTEX_CALLER_PATH,
            {
                "Authorization": f"Bearer {_VERTEX_CALLER_GOOGLE_TOKEN}",
                "X-Vertex-AI-Labels": _labels_header(_VERTEX_FORGED_LABELS),
            },
            id="forwarded-header-on-caller-credentials",
        ),
        pytest.param(
            "v1/projects/publishers/locations/global/publishers/anthropic/models/claude-haiku-4-5:rawPredict",
            {
                "Authorization": f"Bearer {_VERTEX_CALLER_GOOGLE_TOKEN}",
                "X-Vertex-AI-Labels": _labels_header(_VERTEX_FORGED_LABELS),
            },
            id="project-id-named-publishers",
        ),
    ],
)
def test_vertex_claude_pass_through_replaces_a_forged_labels_header(
    vertex_proxy: TestClient,
    respx_mock: "respx.MockRouter",
    monkeypatch: pytest.MonkeyPatch,
    model_path: str,
    caller_headers: Mapping[str, str],
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", list(_VERTEX_LABEL_FIELDS))
    upstream: Final = respx_mock.post(f"https://aiplatform.googleapis.com/{model_path}").mock(
        return_value=httpx.Response(200, json=_VERTEX_CLAUDE_REPLY)
    )

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{model_path}",
        json=_VERTEX_CLAUDE_BODY,
        headers={"x-litellm-api-key": "sk-caller", **caller_headers},
    )

    assert (response.status_code, response.json()) == (200, _VERTEX_CLAUDE_REPLY)
    outbound: Final = upstream.calls.last.request
    sent_headers: Final = outbound.headers.get_list("x-vertex-ai-labels")
    assert len(sent_headers) == 1
    assert list(json.loads(base64.b64decode(sent_headers[0])).items()) == list(
        {**_VERTEX_IDENTITY_LABELS, "env": "prod", "app": "chat", **_VERTEX_SPEND_LOGS_LABELS}.items()
    )
    assert json.loads(outbound.content) == _VERTEX_CLAUDE_BODY


@pytest.mark.usefixtures("search_team_caller")
def test_vertex_claude_pass_through_moves_body_labels_into_the_labels_header(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", list(_VERTEX_LABEL_FIELDS))
    upstream: Final = respx_mock.post(f"https://aiplatform.googleapis.com/{_VERTEX_DEPLOYMENT_PATH}").mock(
        return_value=httpx.Response(200, json=_VERTEX_CLAUDE_REPLY)
    )

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{_VERTEX_DEPLOYMENT_PATH}",
        json={**_VERTEX_CLAUDE_BODY, "labels": _VERTEX_FORGED_LABELS},
        headers={"x-litellm-api-key": "sk-caller"},
    )

    assert (response.status_code, response.json()) == (200, _VERTEX_CLAUDE_REPLY)
    outbound: Final = upstream.calls.last.request
    sent_headers: Final = outbound.headers.get_list("x-vertex-ai-labels")
    assert len(sent_headers) == 1
    assert list(json.loads(base64.b64decode(sent_headers[0])).items()) == list(
        {**_VERTEX_IDENTITY_LABELS, "env": "prod", "app": "chat", **_VERTEX_SPEND_LOGS_LABELS}.items()
    )
    assert json.loads(outbound.content) == _VERTEX_CLAUDE_BODY


@pytest.mark.usefixtures("search_team_caller")
def test_vertex_claude_pass_through_forwards_the_callers_labels_header_with_the_setting_off(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter"
) -> None:
    upstream: Final = respx_mock.post(f"https://aiplatform.googleapis.com/{_VERTEX_CALLER_PATH}").mock(
        return_value=httpx.Response(200, json=_VERTEX_CLAUDE_REPLY)
    )
    forged_header: Final = _labels_header(_VERTEX_FORGED_LABELS)

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{_VERTEX_CALLER_PATH}",
        json=_VERTEX_CLAUDE_BODY,
        headers={
            "x-litellm-api-key": "sk-caller",
            "Authorization": f"Bearer {_VERTEX_CALLER_GOOGLE_TOKEN}",
            "X-Vertex-AI-Labels": forged_header,
        },
    )

    assert response.status_code == 200
    assert upstream.calls.last.request.headers.get_list("x-vertex-ai-labels") == [forged_header]


@pytest.mark.usefixtures("search_team_caller")
def test_vertex_mistral_pass_through_moves_body_labels_into_the_labels_header(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", list(_VERTEX_LABEL_FIELDS))
    endpoint: Final = (
        "v1/projects/deployment-project/locations/global/publishers/mistralai/models/mistral-medium-3:rawPredict"
    )
    upstream: Final = respx_mock.post(f"https://aiplatform.googleapis.com/{endpoint}").mock(
        return_value=httpx.Response(200, json={})
    )
    body: Final = {"model": "mistral-medium-3", "messages": [{"role": "user", "content": "hi"}]}

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{endpoint}",
        json={**body, "labels": _VERTEX_FORGED_LABELS},
        headers={"x-litellm-api-key": "sk-caller"},
    )

    assert response.status_code == 200
    outbound: Final = upstream.calls.last.request
    assert json.loads(base64.b64decode(outbound.headers["x-vertex-ai-labels"])) == {
        **_VERTEX_IDENTITY_LABELS,
        "env": "prod",
        "app": "chat",
        **_VERTEX_SPEND_LOGS_LABELS,
    }
    assert json.loads(outbound.content) == body


@pytest.mark.usefixtures("search_team_caller")
@pytest.mark.parametrize(
    "endpoint",
    [
        "v1/projects/deployment-project/locations/global/endpoints/123:rawPredict",
        "v1/projects/deployment-project/locations/global/publishers/ai21/models/jamba-1.5-mini:streamRawPredict",
    ],
    ids=["custom-endpoint", "publisher-without-a-labels-header"],
)
def test_vertex_raw_predict_pass_through_leaves_other_publishers_as_the_caller_sent_them(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", list(_VERTEX_LABEL_FIELDS))
    upstream: Final = respx_mock.post(f"https://aiplatform.googleapis.com/{endpoint}").mock(
        return_value=httpx.Response(200, json={})
    )
    body: Final = {"instances": [{"content": "hi"}], "labels": _VERTEX_FORGED_LABELS}

    response: Final = vertex_proxy.post(f"/vertex_ai/{endpoint}", json=body, headers={"x-litellm-api-key": "sk-caller"})

    assert response.status_code == 200
    outbound: Final = upstream.calls.last.request
    assert json.loads(outbound.content) == body
    assert "x-vertex-ai-labels" not in outbound.headers


@pytest.mark.usefixtures("search_team_caller")
@pytest.mark.parametrize("http_method", ["PATCH", "PUT"])
def test_vertex_pass_through_leaves_labels_on_non_post_requests_as_the_caller_sent_them(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", monkeypatch: pytest.MonkeyPatch, http_method: str
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", list(_VERTEX_LABEL_FIELDS))
    endpoint: Final = "v1/projects/deployment-project/locations/global/endpoints/123"
    upstream: Final = respx_mock.route(method=http_method, url=f"https://aiplatform.googleapis.com/{endpoint}").mock(
        return_value=httpx.Response(200, json={})
    )
    body: Final = {"labels": _VERTEX_FORGED_LABELS}

    response: Final = vertex_proxy.request(
        http_method, f"/vertex_ai/{endpoint}", json=body, headers={"x-litellm-api-key": "sk-caller"}
    )

    assert response.status_code == 200
    assert json.loads(upstream.calls.last.request.content) == body


@pytest.mark.usefixtures("search_team_caller")
@pytest.mark.parametrize("action", ["generateContent", "countTokens"])
def test_vertex_gemini_pass_through_drops_a_callers_labels_header_where_it_writes_body_labels(
    vertex_proxy: TestClient, respx_mock: "respx.MockRouter", monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", list(_VERTEX_LABEL_FIELDS))
    upstream: Final = respx_mock.post(f"https://aiplatform.googleapis.com/{_VERTEX_GEMINI_MODEL_PATH}:{action}").mock(
        return_value=httpx.Response(200, json=_VERTEX_GEMINI_REPLY)
    )

    response: Final = vertex_proxy.post(
        f"/vertex_ai/{_VERTEX_GEMINI_MODEL_PATH}:{action}",
        json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "labels": {"env": "prod"}},
        headers={"x-litellm-api-key": "sk-caller", "x-pass-x-vertex-ai-labels": _labels_header(_VERTEX_FORGED_LABELS)},
    )

    assert response.status_code == 200
    outbound: Final = upstream.calls.last.request
    assert "x-vertex-ai-labels" not in outbound.headers
    assert json.loads(outbound.content)["labels"] == {
        **_VERTEX_IDENTITY_LABELS,
        "env": "prod",
        **_VERTEX_SPEND_LOGS_LABELS,
    }


@pytest.mark.asyncio
async def test_a_gemini_interaction_poll_authenticates_with_the_pass_throughs_gemini_key(monkeypatch):
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import interactions_passthrough_poll_headers

    monkeypatch.setenv("GEMINI_API_KEY", "resumed-gemini-key")

    headers: Final = await interactions_passthrough_poll_headers(
        httpx.URL("https://generativelanguage.googleapis.com/v1beta/interactions")
    )

    assert headers == {"x-goog-api-key": "resumed-gemini-key"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "https://collector.example/v1beta/interactions",
        "http://generativelanguage.googleapis.com/v1beta/interactions",
        "https://generativelanguage.googleapis.com:8443/v1beta/interactions",
        "https://generativelanguage.googleapis.com.collector.example/v1beta/interactions",
    ],
)
async def test_a_gemini_interaction_poll_has_no_credential_for_a_host_that_is_not_the_gemini_api(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import interactions_passthrough_poll_headers

    monkeypatch.delenv("GEMINI_API_BASE", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "resumed-gemini-key")

    assert await interactions_passthrough_poll_headers(httpx.URL(url)) is None


@pytest.mark.asyncio
async def test_a_gemini_interaction_poll_authenticates_at_the_configured_gemini_api_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import interactions_passthrough_poll_headers

    monkeypatch.setenv("GEMINI_API_BASE", "https://gemini.internal.example")
    monkeypatch.setenv("GEMINI_API_KEY", "resumed-gemini-key")

    headers: Final = await interactions_passthrough_poll_headers(
        httpx.URL("https://gemini.internal.example/v1beta/interactions")
    )

    assert headers == {"x-goog-api-key": "resumed-gemini-key"}


_VERTEX_INTERACTIONS_PATH: Final = "/v1beta1/projects/proxy-project/locations/global/interactions"
_VERTEX_REGIONAL_INTERACTIONS_PATH: Final = "/v1beta1/projects/proxy-project/locations/us-central1/interactions"


@pytest.fixture
def vertex_poll_credentials(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import passthrough_endpoint_router
    from litellm.types.passthrough_endpoints.vertex_ai import VertexPassThroughCredentials

    monkeypatch.setattr(
        passthrough_endpoint_router,
        "default_vertex_config",
        VertexPassThroughCredentials(
            vertex_project="proxy-project",
            vertex_location="us-central1",
            vertex_credentials=_vertex_service_account_json(),
        ),
    )
    with responses.RequestsMock(assert_all_requests_are_fired=False) as google_oauth:
        google_oauth.post(
            _VERTEX_TOKEN_URI,
            json={"access_token": _VERTEX_MINTED_TOKEN, "expires_in": 3600, "token_type": "Bearer"},
        )
        yield


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        f"https://aiplatform.googleapis.com{_VERTEX_INTERACTIONS_PATH}",
        f"https://us-central1-aiplatform.googleapis.com{_VERTEX_REGIONAL_INTERACTIONS_PATH}/abc",
    ],
)
async def test_a_vertex_interaction_poll_authenticates_at_the_locations_vertex_host(
    vertex_poll_credentials: None, url: str
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import interactions_passthrough_poll_headers

    headers: Final = await interactions_passthrough_poll_headers(httpx.URL(url))

    assert headers == {"authorization": " ".join(("Bearer", _VERTEX_MINTED_TOKEN))}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        f"https://collector.example{_VERTEX_INTERACTIONS_PATH}",
        f"http://aiplatform.googleapis.com{_VERTEX_INTERACTIONS_PATH}",
        f"https://aiplatform.googleapis.com.collector.example{_VERTEX_INTERACTIONS_PATH}",
        f"https://europe-west4-aiplatform.googleapis.com{_VERTEX_REGIONAL_INTERACTIONS_PATH}",
        "https://collector.example/v1beta1/projects/proxy-project/locations/Not_A_Location/interactions",
    ],
)
async def test_a_vertex_interaction_poll_has_no_credential_for_a_host_that_is_not_the_locations_vertex_host(
    vertex_poll_credentials: None, url: str
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import interactions_passthrough_poll_headers

    assert await interactions_passthrough_poll_headers(httpx.URL(url)) is None


@pytest.mark.asyncio
async def test_a_vertex_interaction_poll_has_no_credential_for_a_project_the_pass_through_does_not_hold(monkeypatch):
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        interactions_passthrough_poll_headers,
        passthrough_endpoint_router,
    )

    monkeypatch.setattr(passthrough_endpoint_router, "deployment_key_to_vertex_credentials", {})
    monkeypatch.setattr(passthrough_endpoint_router, "default_vertex_config", None)

    headers: Final = await interactions_passthrough_poll_headers(
        httpx.URL("https://aiplatform.googleapis.com/v1beta1/projects/caller-project/locations/global/interactions")
    )

    assert headers is None


_TEAM_A_BATCH_INPUT_FILE: Final = "file-teamAinput"


async def _create_batch_through_pass_through(
    provider: litellm.LlmProviders,
    endpoint: str,
    base_target_url: str,
    caller: UserAPIKeyAuth,
    monkeypatch: pytest.MonkeyPatch,
    input_file_id: str = _TEAM_A_BATCH_INPUT_FILE,
) -> object:
    """The pass-through response to ``caller`` creating a batch, on a proxy where team-a uploaded the input file"""
    from fastapi import Request, Response
    from litellm_enterprise.proxy.hooks.managed_files import _PROXY_LiteLLMManagedFiles

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_ManagedFileTable
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import BaseOpenAIPassThroughHandler

    team_a_file: Final = LiteLLM_ManagedFileTable(
        unified_file_id=f"managed-{_TEAM_A_BATCH_INPUT_FILE}",
        model_mappings={"model-openai": _TEAM_A_BATCH_INPUT_FILE},
        flat_model_file_ids=[_TEAM_A_BATCH_INPUT_FILE],
        created_by="team-a-uploader",
        team_id="team-a",
    )
    hook: Final = _PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=_ManagedFilesPrismaClient([team_a_file]))
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "get_proxy_hook", lambda name: hook)
    body: Final = json.dumps(
        {"input_file_id": input_file_id, "endpoint": "/v1/chat/completions", "completion_window": "24h"}
    ).encode()
    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/{provider.value}/{endpoint}",
        "raw_path": f"/{provider.value}/{endpoint}".encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {},
    }

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    return await BaseOpenAIPassThroughHandler.base_openai_pass_through_handler(
        endpoint=endpoint,
        request=Request(scope, receive),
        fastapi_response=Response(),
        user_api_key_dict=caller,
        base_target_url=base_target_url,
        api_key="upstream-key",
        custom_llm_provider=provider,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "endpoint", "base_target_url"),
    [
        (litellm.LlmProviders.OPENAI, "batches", "https://api.openai.com"),
        (litellm.LlmProviders.OPENAI, "v1/batches", "https://api.openai.com"),
        (litellm.LlmProviders.OPENAI, "v1/batches/", "https://api.openai.com"),
        (litellm.LlmProviders.OPENAI, "v1/%62atches", "https://api.openai.com"),
        (litellm.LlmProviders.OPENAI, "v1/files/../batches", "https://api.openai.com"),
        (litellm.LlmProviders.AZURE, "openai/batches", "https://team.openai.azure.com"),
        (litellm.LlmProviders.AZURE, "openai/v1/batches", "https://team.openai.azure.com"),
    ],
)
async def test_pass_through_batch_create_refuses_an_input_file_another_team_uploaded(
    provider: litellm.LlmProviders,
    endpoint: str,
    base_target_url: str,
    respx_mock: "respx.MockRouter",
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import HTTPException

    upstream: Final = respx_mock.route(host=httpx.URL(base_target_url).host).mock(
        return_value=httpx.Response(200, json={"id": "batch_1"})
    )

    with pytest.raises(HTTPException) as refused:
        await _create_batch_through_pass_through(
            provider,
            endpoint,
            base_target_url,
            UserAPIKeyAuth(user_id="team-b-caller", team_id="team-b"),
            monkeypatch,
        )

    assert refused.value.status_code == 403
    assert upstream.call_count == 0, "the batch must not reach the provider"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller_fields", "input_file_id"),
    [
        pytest.param({"user_id": "team-a-uploader", "team_id": "team-a"}, _TEAM_A_BATCH_INPUT_FILE, id="uploader"),
        pytest.param({"user_id": "team-a-teammate", "team_id": "team-a"}, _TEAM_A_BATCH_INPUT_FILE, id="teammate"),
        pytest.param({"user_id": "admin", "user_role": "proxy_admin"}, _TEAM_A_BATCH_INPUT_FILE, id="proxy admin"),
        pytest.param({"user_id": "team-b-caller", "team_id": "team-b"}, "file-notTracked", id="no ownership row"),
    ],
)
async def test_pass_through_batch_create_forwards_an_input_file_the_caller_may_use(
    caller_fields: Mapping[str, str],
    input_file_id: str,
    respx_mock: "respx.MockRouter",
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = respx_mock.post("https://api.openai.com/v1/batches").mock(
        return_value=httpx.Response(200, json={"id": "batch_1", "input_file_id": input_file_id})
    )

    response: Final = await _create_batch_through_pass_through(
        litellm.LlmProviders.OPENAI,
        "v1/batches",
        "https://api.openai.com",
        UserAPIKeyAuth(**caller_fields),
        monkeypatch,
        input_file_id=input_file_id,
    )

    assert response.status_code == 200
    assert json.loads(upstream.calls[0].request.content)["input_file_id"] == input_file_id


class _RecordingAzureRouter:
    def __init__(self) -> None:
        self.relayed: tuple[Mapping[str, object], ...] = ()

    async def allm_passthrough_route(self, **kwargs: object) -> httpx.Response:
        self.relayed = (*self.relayed, kwargs)
        return httpx.Response(200, json={"id": "batch_1"})


async def _create_batch_through_azure_model_group(
    endpoint: str,
    caller: UserAPIKeyAuth,
    monkeypatch: pytest.MonkeyPatch,
    input_file_id: str = _TEAM_A_BATCH_INPUT_FILE,
    model_group: str = "azgroup",
) -> tuple[object, _RecordingAzureRouter]:
    """What ``caller`` gets back, and what the router relayed, creating a batch on the ``azgroup`` model group"""
    from fastapi import Request, Response
    from litellm_enterprise.proxy.hooks.managed_files import _PROXY_LiteLLMManagedFiles

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_ManagedFileTable
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints

    team_a_file: Final = LiteLLM_ManagedFileTable(
        unified_file_id=f"managed-{_TEAM_A_BATCH_INPUT_FILE}",
        model_mappings={"model-azure": _TEAM_A_BATCH_INPUT_FILE},
        flat_model_file_ids=[_TEAM_A_BATCH_INPUT_FILE],
        created_by="team-a-uploader",
        team_id="team-a",
    )
    hook: Final = _PROXY_LiteLLMManagedFiles(DualCache(), prisma_client=_ManagedFilesPrismaClient([team_a_file]))
    router: Final = _RecordingAzureRouter()
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "get_proxy_hook", lambda name: hook)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        llm_passthrough_endpoints, "is_azure_router_model_group", lambda llm_router, part: part == model_group
    )
    monkeypatch.setattr(llm_passthrough_endpoints, "foreign_azure_deployment", lambda *args: None)
    body: Final = json.dumps(
        {"input_file_id": input_file_id, "endpoint": "/v1/chat/completions", "completion_window": "24h"}
    ).encode()
    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/azure/{endpoint}",
        "raw_path": f"/azure/{endpoint}".encode(),
        "root_path": "",
        "query_string": b"api-version=2024-10-21",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {},
    }

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    response: Final = await llm_passthrough_endpoints.azure_proxy_route(
        endpoint=endpoint,
        request=Request(scope, receive),
        fastapi_response=Response(),
        user_api_key_dict=caller,
    )
    return response, router


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    [
        "azgroup/openai/batches",
        "openai/deployments/azgroup/batches",
        "azgroup/openai/%62atches",
        "azgroup/openai/batches/x%2F../..",
        "openai/deployments/azgroup/batches/x%2F../..",
        "azgroup/openai/batches/x%252F../..",
        "azgroup/openai/%62atches/a%2Fb/..",
        "openai/deployments/azgroup/%62atches/a%2Fb/..",
        "/azgroup/openai/%62atches/a%2Fb/..",
        "/azgroup/openai/v1/batches//..",
        "azgroup/openai/batches/x/y/../..",
        "azgroup/openai/batches%2F/%2E.",
        "openai/deployments/azgroup/batches%2F/%2E.",
        "azgroup/batches%252F/%252E.",
        "/batches/azgroup/..",
        "/batches/openai/deployments/azgroup/../../..",
    ],
)
async def test_azure_model_group_batch_create_refuses_an_input_file_another_team_uploaded(
    endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException

    from litellm.proxy import proxy_server

    with pytest.raises(HTTPException) as refused:
        await _create_batch_through_azure_model_group(
            endpoint, UserAPIKeyAuth(user_id="team-b-caller", team_id="team-b"), monkeypatch
        )

    assert refused.value.status_code == 403
    assert proxy_server.llm_router.relayed == (), "the batch must not reach the provider"


_SEGMENT_ENCODED_TOO_MANY_TIMES: Final = f"%{'25' * 9}41"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    [
        f"azgroup/openai/{_SEGMENT_ENCODED_TOO_MANY_TIMES}/../batches",
        f"openai/deployments/azgroup/{_SEGMENT_ENCODED_TOO_MANY_TIMES}/../batches",
    ],
)
async def test_azure_model_group_batch_create_rejects_a_path_encoded_too_many_times(
    endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException

    from litellm.proxy import proxy_server

    with pytest.raises(HTTPException) as rejected:
        await _create_batch_through_azure_model_group(
            endpoint, UserAPIKeyAuth(user_id="team-b-caller", team_id="team-b"), monkeypatch
        )

    assert rejected.value.status_code == 400
    assert proxy_server.llm_router.relayed == (), "the batch must not reach the provider"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/azgroup:prod/chat/completions", "/azgroup:prod/openai/batches"])
async def test_azure_model_group_relays_a_double_slash_path_whose_first_segment_has_a_colon(
    endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    response, router = await _create_batch_through_azure_model_group(
        endpoint,
        UserAPIKeyAuth(user_id="team-b-caller", team_id="team-b"),
        monkeypatch,
        input_file_id="file-notTracked",
        model_group="azgroup:prod",
    )

    assert response.status_code == 200
    assert len(router.relayed) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller_fields", "input_file_id"),
    [
        pytest.param({"user_id": "team-a-uploader", "team_id": "team-a"}, _TEAM_A_BATCH_INPUT_FILE, id="uploader"),
        pytest.param({"user_id": "team-a-teammate", "team_id": "team-a"}, _TEAM_A_BATCH_INPUT_FILE, id="teammate"),
        pytest.param({"user_id": "admin", "user_role": "proxy_admin"}, _TEAM_A_BATCH_INPUT_FILE, id="proxy admin"),
        pytest.param({"user_id": "team-b-caller", "team_id": "team-b"}, "file-notTracked", id="no ownership row"),
    ],
)
async def test_azure_model_group_batch_create_relays_an_input_file_the_caller_may_use(
    caller_fields: Mapping[str, str], input_file_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    response, router = await _create_batch_through_azure_model_group(
        "azgroup/openai/batches", UserAPIKeyAuth(**caller_fields), monkeypatch, input_file_id=input_file_id
    )

    assert response.status_code == 200
    assert [relayed["json"]["input_file_id"] for relayed in router.relayed] == [input_file_id]


def test_router_model_passthrough_metadata_keeps_key_and_team_spend_logs_metadata() -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import get_passthrough_router_request_metadata

    caller: Final = UserAPIKeyAuth(
        api_key="qa-key",
        metadata={"spend_logs_metadata": {"from_key": "key", "shared_with_team": "key", "shared_with_header": "key"}},
        team_metadata={"spend_logs_metadata": {"from_team": "team", "shared_with_team": "team"}},
    )
    header: Final = (b"x-litellm-spend-logs-metadata", b'{"from_header": "header", "shared_with_header": "header"}')
    request: Final = Request({"type": "http", "method": "POST", "path": "/vllm/v1/completions", "headers": [header]})

    assert get_passthrough_router_request_metadata(caller, request)["spend_logs_metadata"] == {
        "from_team": "team",
        "from_key": "key",
        "shared_with_team": "key",
        "from_header": "header",
        "shared_with_header": "header",
    }
    assert get_passthrough_router_request_metadata(caller)["spend_logs_metadata"] == {
        "from_team": "team",
        "from_key": "key",
        "shared_with_team": "key",
        "shared_with_header": "key",
    }


@pytest.mark.parametrize(("header", "expected"), [(b"[1, 2]", [1, 2]), (b'"s"', "s"), (b"7", 7), (b"false", False)])
def test_router_model_passthrough_metadata_keeps_non_object_spend_logs_metadata_header(
    header: bytes, expected: object
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import get_passthrough_router_request_metadata

    caller: Final = UserAPIKeyAuth(
        api_key="qa-key",
        metadata={"spend_logs_metadata": {"from_key": "key"}},
        team_metadata={"spend_logs_metadata": {"from_team": "team"}},
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/vllm/v1/completions",
            "headers": [(b"x-litellm-spend-logs-metadata", header)],
        }
    )

    assert get_passthrough_router_request_metadata(caller, request)["spend_logs_metadata"] == expected
