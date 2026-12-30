import json
from collections.abc import AsyncIterator
from typing import Final

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from respx import MockRouter

import litellm
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.pass_through_endpoints.sarvam_batch_stt import router

_PATH: Final = "/speech-to-text/job/v1"


def _app(role: LitellmUserRoles) -> FastAPI:
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=role)
    return app


@pytest.mark.parametrize(
    ("method", "suffix"),
    (
        ("POST", ""),
        ("POST", "/upload-files"),
        ("POST", "/job_example/start"),
        ("GET", "/job_example/status"),
        ("POST", "/download-files"),
    ),
)
def test_only_administrators_can_use_the_provider_account(
    method: str, suffix: str, respx_mock: MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "provider-test-value")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    path: Final = f"{_PATH}{suffix}"
    native: Final = respx_mock.request(method=method, url__regex=rf"^https://api\.sarvam\.ai{path}(?:\?|$)").respond(
        202, json={"result": "accepted"}, headers={"retry-after": "5"}
    )
    with TestClient(_app(LitellmUserRoles.INTERNAL_USER)) as client:
        denied: Final = client.request(method, f"/sarvam{path}")
    assert denied.status_code == 403
    assert not native.called
    with TestClient(_app(LitellmUserRoles.PROXY_ADMIN)) as client:
        result: Final = client.request(
            method,
            f"/sarvam{path}",
            params={"test": "example"},
            headers={"authorization": "gateway-test-value", "api-subscription-key": "client-test-value"},
            **({"json": {"job_parameters": {"mode": "translate"}}} if method in ("POST", "PUT") else {}),
        )
    assert result.status_code == 202
    assert result.json() == {"result": "accepted"}
    assert result.headers["retry-after"] == "5"
    assert result.headers["cache-control"] == "no-store"
    upstream: Final = native.calls.last.request
    assert upstream.headers["api-subscription-key"] == "provider-test-value"
    assert "authorization" not in upstream.headers
    assert str(upstream.url.params) == "test=example"
    if method in ("POST", "PUT"):
        assert upstream.headers["content-type"] == "application/json"
        assert json.loads(upstream.content) == {"job_parameters": {"mode": "translate"}}


def test_propagates_provider_errors_without_retrying(respx_mock: MockRouter, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "test")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(f"https://api.sarvam.ai{_PATH}").respond(
        429, json={"error": "rate limited"}, headers={"retry-after": "2"}
    )
    with TestClient(_app(LitellmUserRoles.PROXY_ADMIN)) as client:
        response: Final = client.post(f"/sarvam{_PATH}")
    assert response.status_code == 429
    assert response.json() == {"error": "rate limited"}
    assert response.headers["retry-after"] == "2"
    assert upstream.call_count == 1


@pytest.mark.parametrize("suffix", ("", "/upload-files", "/sample/start", "/sample/status", "/download-files"))
def test_batch_is_disabled_with_other_inference_endpoints(suffix: str) -> None:
    from litellm.proxy.auth.route_checks import RouteChecks

    assert RouteChecks.is_llm_api_route(f"/sarvam{_PATH}{suffix}")


@pytest.mark.asyncio
async def test_oversized_chunked_batch_is_rejected_before_authentication() -> None:
    from litellm.proxy.proxy_server import app

    async def chunks() -> AsyncIterator[bytes]:
        yield b'{"job_parameters":"'
        yield b"x" * (1 * 1024 * 1024)
        pytest.fail("The proxy kept reading an oversized upload")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response: Final = await client.post(
            f"/sarvam{_PATH}", content=chunks(), headers={"content-type": "application/json"}
        )

    assert response.status_code == 413


@pytest.mark.parametrize(
    ("configured", "requested", "expected"),
    (
        ("", "https://example.com/done", 403),
        ("http://example.com/done", "http://example.com/done", 403),
        ("https://example.com/done", "https://example.com/other", 403),
        ("https://example.com/done", "https://example.com/done", 202),
    ),
)
def test_only_configured_https_callbacks_are_forwarded(
    configured: str, requested: str, expected: int, respx_mock: MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "<API_KEY>")
    monkeypatch.setenv("SARVAM_BATCH_CALLBACK_URL", configured)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(f"https://api.sarvam.ai{_PATH}").respond(202, json={})
    body: Final = {"callback": {"url": requested, "auth_token": "<TOKEN>"}}
    with TestClient(_app(LitellmUserRoles.PROXY_ADMIN)) as client:
        response: Final = client.post(f"/sarvam{_PATH}", json=body)
    assert response.status_code == expected
    assert [json.loads(call.request.content) for call in upstream.calls] == ([body] if expected == 202 else [])
