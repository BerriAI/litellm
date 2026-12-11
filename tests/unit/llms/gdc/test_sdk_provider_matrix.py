from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest
import requests
import respx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

import litellm
from tests._support.sdk_blackbox import (
    disable_aiohttp_transport,
    openai_chat_response,
    openai_sse_response,
)

GDC_HOST = "gdc.example.internal"
GDC_BASE = f"https://{GDC_HOST}"
GDC_PROJECT = "gdc-proj-1"
GDC_LOCATION = "us-central1"
GDC_URL = f"{GDC_BASE}/v1/projects/{GDC_PROJECT}/locations/{GDC_LOCATION}/chat/completions"
GDCH_TOKEN_URI = "https://gdch-sts.example.internal/token"


def _ephemeral_gdch_service_account_json() -> str:
    private_key = ec.generate_private_key(ec.SECP256R1())
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    payload = {
        "type": "gdch_service_account",
        "format_version": "1",
        "private_key_id": "test-gdch-key-1",
        "private_key": pem,
        "name": "test-gdch-sa",
        "project": GDC_PROJECT,
        "token_uri": GDCH_TOKEN_URI,
    }
    return json.dumps(payload)


def _fake_requests_token_send(
    *,
    access_token: str = "gdch-minted-token",
    calls: list[dict[str, object]],
) -> Callable[..., requests.Response]:
    def _send(self: requests.Session, request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
        calls.append({"url": request.url, "verify": kwargs.get("verify", self.verify), "body": request.body})
        resp = requests.Response()
        resp.status_code = 200
        resp.url = request.url or GDCH_TOKEN_URI
        resp.headers["Content-Type"] = "application/json"
        resp._content = json.dumps({"access_token": access_token, "expires_in": 3600, "token_type": "Bearer"}).encode(
            "utf-8"
        )
        return resp

    return _send


def test_gdc_sync_completion_model_prefix_url_headers_and_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GDC_API_KEY", raising=False)
    monkeypatch.delenv("GDC_API_BASE", raising=False)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GDC_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="hello from gdc", model="gemini-2.0-flash"),
            )
        )
        response = litellm.completion(
            model="gdc/gemini-2.0-flash",
            messages=[{"role": "user", "content": "Say hi"}],
            api_base=GDC_HOST,
            api_key="test-gdc-token",
            vertex_project=GDC_PROJECT,
            vertex_location=GDC_LOCATION,
            temperature=0.2,
            max_tokens=64,
            extra_headers={"X-Goog-User-Project": "projects/stale-project"},
        )

    assert route.call_count == 1
    req = route.calls.last.request
    assert str(req.url) == GDC_URL
    assert req.headers["authorization"] == " ".join(("Bearer", "test-gdc-token"))
    assert req.headers["x-goog-user-project"] == f"projects/{GDC_PROJECT}"
    assert req.headers["content-type"] == "application/json"

    sent_body = json.loads(req.content.decode("utf-8"))
    assert sent_body["model"] == "gemini-2.0-flash"
    assert sent_body["messages"] == [{"role": "user", "content": "Say hi"}]
    assert sent_body["temperature"] == 0.2
    assert sent_body["max_tokens"] == 64
    for stripped in ("vertex_project", "vertex_ai_project", "vertex_location", "vertex_ai_location"):
        assert stripped not in sent_body

    assert response.choices[0].message.content == "hello from gdc"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == 5
    assert response.usage.total_tokens == 15


def test_gdc_custom_llm_provider_full_url_and_env_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GDC_API_KEY", "env-gdc-token")
    monkeypatch.setenv("GDC_API_BASE", GDC_URL)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GDC_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="via custom provider", model="gemini-2.0-flash"),
            )
        )
        response = litellm.completion(
            model="gemini-2.0-flash",
            custom_llm_provider="gdc",
            messages=[{"role": "user", "content": "Ping"}],
        )

    assert route.call_count == 1
    req = route.calls.last.request
    assert req.headers["authorization"] == " ".join(("Bearer", "env-gdc-token"))
    assert req.headers["x-goog-user-project"] == f"projects/{GDC_PROJECT}"
    assert response.choices[0].message.content == "via custom provider"


def test_gdc_tool_calls_request_and_response() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }
    ]
    tool_calls = [
        {
            "id": "call_gdc_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
        }
    ]

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GDC_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(
                    content="",
                    model="gemini-2.0-flash",
                    finish_reason="tool_calls",
                    tool_calls=tool_calls,
                ),
            )
        )
        response = litellm.completion(
            model="gdc/gemini-2.0-flash",
            messages=[{"role": "user", "content": "Weather in Tokyo?"}],
            tools=tools,
            tool_choice="auto",
            api_base=GDC_BASE,
            api_key="test-gdc-token",
            vertex_project=GDC_PROJECT,
            vertex_location=GDC_LOCATION,
        )

    sent_body = json.loads(route.calls.last.request.content.decode("utf-8"))
    assert sent_body["tools"] == tools
    assert sent_body["tool_choice"] == "auto"
    assert response.choices[0].finish_reason == "tool_calls"
    parsed_calls = response.choices[0].message.tool_calls
    assert parsed_calls is not None and len(parsed_calls) == 1
    assert parsed_calls[0].id == "call_gdc_1"
    assert parsed_calls[0].function.name == "get_weather"
    assert json.loads(parsed_calls[0].function.arguments) == {"city": "Tokyo"}


def test_gdc_gdch_service_account_token_exchange_and_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    sa_json = _ephemeral_gdch_service_account_json()
    token_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        requests.Session,
        "send",
        _fake_requests_token_send(access_token="gdch-ephemeral-token", calls=token_calls),
    )
    monkeypatch.setenv("SSL_VERIFY", "false")
    monkeypatch.setenv("GDC_TOKEN_CACHING", "true")

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GDC_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="gdch auth ok", model="gemini-2.0-flash"),
            )
        )
        first = litellm.completion(
            model="gdc/gemini-2.0-flash",
            messages=[{"role": "user", "content": "first"}],
            api_base=GDC_BASE,
            api_key=sa_json,
            vertex_project=GDC_PROJECT,
            vertex_location=GDC_LOCATION,
        )
        second = litellm.completion(
            model="gdc/gemini-2.0-flash",
            messages=[{"role": "user", "content": "second"}],
            api_base=GDC_BASE,
            api_key=sa_json,
            vertex_project=GDC_PROJECT,
            vertex_location=GDC_LOCATION,
        )

    assert len(token_calls) == 1
    assert token_calls[0]["url"] == GDCH_TOKEN_URI
    assert token_calls[0]["verify"] is False
    assert route.call_count == 2
    assert route.calls[0].request.headers["authorization"] == " ".join(("Bearer", "gdch-ephemeral-token"))
    assert route.calls[1].request.headers["authorization"] == " ".join(("Bearer", "gdch-ephemeral-token"))
    assert first.choices[0].message.content == "gdch auth ok"
    assert second.choices[0].message.content == "gdch auth ok"


def test_gdc_gdch_service_account_uncached_refreshes_each_call(monkeypatch: pytest.MonkeyPatch) -> None:
    sa_json = _ephemeral_gdch_service_account_json()
    token_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        requests.Session,
        "send",
        _fake_requests_token_send(access_token="gdch-fresh-token", calls=token_calls),
    )
    monkeypatch.setenv("GDC_TOKEN_CACHING", "false")

    with respx.mock(assert_all_called=True) as mock:
        mock.post(GDC_URL).mock(
            return_value=httpx.Response(200, json=openai_chat_response(content="ok", model="gemini-2.0-flash"))
        )
        litellm.completion(
            model="gdc/gemini-2.0-flash",
            messages=[{"role": "user", "content": "one"}],
            api_base=GDC_BASE,
            api_key=sa_json,
            vertex_project=GDC_PROJECT,
            vertex_location=GDC_LOCATION,
        )
        litellm.completion(
            model="gdc/gemini-2.0-flash",
            messages=[{"role": "user", "content": "two"}],
            api_base=GDC_BASE,
            api_key=sa_json,
            vertex_project=GDC_PROJECT,
            vertex_location=GDC_LOCATION,
        )

    assert len(token_calls) == 2


def test_gdc_sync_streaming() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GDC_URL).mock(
            return_value=openai_sse_response(tokens=("hello", " gdc"), model="gemini-2.0-flash")
        )
        stream = litellm.completion(
            model="gdc/gemini-2.0-flash",
            messages=[{"role": "user", "content": "Stream"}],
            stream=True,
            api_base=GDC_BASE,
            api_key="test-gdc-token",
            vertex_project=GDC_PROJECT,
            vertex_location=GDC_LOCATION,
        )
        chunks = list(stream)

    assert route.call_count == 1
    sent_body = json.loads(route.calls.last.request.content.decode("utf-8"))
    assert sent_body["stream"] is True
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == "hello gdc"


@pytest.mark.asyncio
async def test_gdc_async_completion_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        non_stream = mock.post(GDC_URL).mock(
            side_effect=[
                httpx.Response(200, json=openai_chat_response(content="async gdc", model="gemini-2.0-flash")),
                openai_sse_response(tokens=("async", " stream"), model="gemini-2.0-flash"),
            ]
        )
        resp = await litellm.acompletion(
            model="gemini-2.0-flash",
            custom_llm_provider="gdc",
            messages=[{"role": "user", "content": "hi"}],
            api_base=GDC_BASE,
            api_key="test-gdc-token",
            vertex_project=GDC_PROJECT,
            vertex_location=GDC_LOCATION,
        )
        stream = await litellm.acompletion(
            model="gdc/gemini-2.0-flash",
            messages=[{"role": "user", "content": "stream"}],
            stream=True,
            api_base=GDC_BASE,
            api_key="test-gdc-token",
            vertex_project=GDC_PROJECT,
            vertex_location=GDC_LOCATION,
        )
        parts: list[str] = []
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)

    assert non_stream.call_count == 2
    assert resp.choices[0].message.content == "async gdc"
    assert "".join(parts) == "async stream"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"api_key": "test-gdc-token", "vertex_project": GDC_PROJECT, "vertex_location": GDC_LOCATION},
            "api_base/host is required",
        ),
        (
            {"api_base": GDC_BASE, "vertex_project": GDC_PROJECT, "vertex_location": GDC_LOCATION},
            "api_key is required",
        ),
        (
            {"api_base": GDC_BASE, "api_key": "test-gdc-token", "vertex_location": GDC_LOCATION},
            "project is required",
        ),
        (
            {"api_base": GDC_BASE, "api_key": "test-gdc-token", "vertex_project": GDC_PROJECT},
            "location is required",
        ),
        (
            {
                "api_base": GDC_BASE,
                "api_key": "test-gdc-token",
                "vertex_project": "../bad-project",
                "vertex_location": GDC_LOCATION,
            },
            "vertex_project must be a plain identifier",
        ),
        (
            {
                "api_base": GDC_BASE,
                "api_key": "test-gdc-token",
                "vertex_project": GDC_PROJECT,
                "vertex_location": "us/bad",
            },
            "vertex_location must be a plain identifier",
        ),
        (
            {
                "api_base": GDC_BASE,
                "api_key": json.dumps({"type": "service_account", "project_id": "x"}),
                "vertex_project": GDC_PROJECT,
                "vertex_location": GDC_LOCATION,
            },
            "gdch_service_account",
        ),
    ],
)
def test_gdc_config_validation_raises_authentication_error(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, object],
    match: str,
) -> None:
    monkeypatch.delenv("GDC_API_KEY", raising=False)
    monkeypatch.delenv("GDC_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "gdc_key", None)
    monkeypatch.setattr(litellm, "gdc_api_base", None)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "vertex_project", None)
    monkeypatch.setattr(litellm, "vertex_location", None)

    with pytest.raises(litellm.AuthenticationError, match=match):
        litellm.completion(
            model="gdc/gemini-2.0-flash",
            messages=[{"role": "user", "content": "fail"}],
            **kwargs,
        )


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
        (403, litellm.PermissionDeniedError),
        (404, litellm.NotFoundError),
        (429, litellm.RateLimitError),
        (500, litellm.InternalServerError),
        (503, litellm.ServiceUnavailableError),
    ],
)
def test_gdc_http_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post(GDC_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"gdc error {status_code}", "status": "ERROR"}},
            )
        )
        with pytest.raises(expected_exc) as exc_info:
            litellm.completion(
                model="gdc/gemini-2.0-flash",
                messages=[{"role": "user", "content": "trigger error"}],
                api_base=GDC_BASE,
                api_key="test-gdc-token",
                vertex_project=GDC_PROJECT,
                vertex_location=GDC_LOCATION,
                num_retries=0,
            )

    assert f"gdc error {status_code}" in str(exc_info.value)
