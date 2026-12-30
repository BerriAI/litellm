from collections.abc import AsyncIterator
from typing import Final

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from respx import MockRouter

import litellm
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.http_parsing_utils import read_request_body
from litellm.proxy.pass_through_endpoints.sarvam_dictionaries import router

_PATH: Final = "/text-to-speech/pronunciation-dictionary"


def _app(role: LitellmUserRoles) -> FastAPI:
    app: Final = FastAPI()
    app.include_router(router)

    async def authenticate(request: Request) -> UserAPIKeyAuth:
        await read_request_body(request)
        return UserAPIKeyAuth(user_role=role)

    app.dependency_overrides[user_api_key_auth] = authenticate
    return app


@pytest.mark.parametrize(
    ("method", "suffix"),
    (
        ("POST", ""),
        ("GET", ""),
        ("GET", "/dictionary_example"),
        ("PUT", ""),
        ("DELETE", ""),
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
            params={"dict_id": "example"},
            headers={"authorization": "gateway-test-value", "api-subscription-key": "client-test-value"},
            **(
                {"files": {"file": ("words.json", b'{"example":"word"}', "application/json")}}
                if method in ("POST", "PUT")
                else {}
            ),
        )
    assert result.status_code == 202
    assert result.json() == {"result": "accepted"}
    assert result.headers["retry-after"] == "5"
    assert result.headers["cache-control"] == "no-store"
    upstream: Final = native.calls.last.request
    assert upstream.headers["api-subscription-key"] == "provider-test-value"
    assert "authorization" not in upstream.headers
    assert str(upstream.url.params) == "dict_id=example"
    if method in ("POST", "PUT"):
        assert "multipart/form-data; boundary=" in upstream.headers["content-type"]
        assert b'{"example":"word"}' in upstream.content


def test_propagates_provider_errors_without_retrying(respx_mock: MockRouter, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "test")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.get(f"https://api.sarvam.ai{_PATH}").respond(
        429, json={"error": "rate limited"}, headers={"retry-after": "2"}
    )
    with TestClient(_app(LitellmUserRoles.PROXY_ADMIN)) as client:
        response: Final = client.get(f"/sarvam{_PATH}")
    assert response.status_code == 429
    assert response.json() == {"error": "rate limited"}
    assert response.headers["retry-after"] == "2"
    assert upstream.call_count == 1


@pytest.mark.parametrize("suffix", ("", "/sample"))
def test_dictionary_is_disabled_with_other_management_endpoints(suffix: str) -> None:
    from litellm.proxy.auth.route_checks import RouteChecks

    assert RouteChecks.is_management_route(f"/sarvam{_PATH}{suffix}")


@pytest.mark.asyncio
async def test_oversized_chunked_dictionary_is_rejected_before_authentication() -> None:
    from litellm.proxy.proxy_server import app

    async def chunks() -> AsyncIterator[bytes]:
        yield b'--form\r\nContent-Disposition: form-data; name="file"; filename="a.json"\r\n\r\n'
        yield b"x" * (10 * 1024 * 1024)
        pytest.fail("The proxy kept reading an oversized upload")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response: Final = await client.post(
            f"/sarvam{_PATH}", content=chunks(), headers={"content-type": "multipart/form-data; boundary=form"}
        )

    assert response.status_code == 413
