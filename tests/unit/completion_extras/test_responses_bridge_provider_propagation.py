import itertools
import json
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType
from typing import Final
from unittest.mock import patch
from urllib.parse import parse_qs

import azure.identity
import httpx
import pytest
import responses
import respx
from azure.core.credentials import AccessToken

import litellm
from litellm.caching.caching import Cache
from litellm.completion_extras.litellm_responses_transformation.handler import (
    ResponsesToCompletionBridgeHandler,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.types.utils import ModelResponse

MODEL = "openai.gpt-5.5"
REGION = "us-east-2"


def _bedrock_mantle_kwargs() -> dict:
    messages = [{"role": "user", "content": "hi"}]
    logging_obj = LiteLLMLogging(
        litellm_call_id="test-call",
        call_type="acompletion",
        model=MODEL,
        messages=messages,
        function_id="fn-id",
        stream=False,
        start_time=datetime.now(),
    )
    return {
        "model": MODEL,
        "custom_llm_provider": "bedrock_mantle",
        "messages": messages,
        "optional_params": {},
        "litellm_params": {
            "aws_region_name": REGION,
            "api_base": "https://bedrock-mantle.us-east-1.api.aws/v1",
            "custom_llm_provider": "bedrock_mantle",
        },
        "headers": {},
        "model_response": ModelResponse(),
        "logging_obj": logging_obj,
    }


def _openai_kwargs() -> dict:
    messages = [{"role": "user", "content": "hi"}]
    logging_obj = LiteLLMLogging(
        litellm_call_id="test-call",
        call_type="completion",
        model="gpt-5.5",
        messages=messages,
        function_id="fn-id",
        stream=False,
        start_time=datetime.now(),
    )
    return {
        "model": "gpt-5.5",
        "custom_llm_provider": "openai",
        "messages": messages,
        "optional_params": {},
        "litellm_params": {},
        "headers": {},
        "model_response": ModelResponse(),
        "logging_obj": logging_obj,
    }


def test_completion_forwards_custom_llm_provider_to_responses():
    bridge = ResponsesToCompletionBridgeHandler()
    cached = ModelResponse(id="chatcmpl-cached", model="gpt-5.5")

    with patch("litellm.responses", return_value=cached) as fake_responses:
        result = bridge.completion(**_openai_kwargs())

    assert result is cached
    assert fake_responses.call_args.kwargs["custom_llm_provider"] == "openai"


@pytest.mark.asyncio
async def test_acompletion_forwards_custom_llm_provider_to_aresponses():
    bridge = ResponsesToCompletionBridgeHandler()
    cached = ModelResponse(id="chatcmpl-cached", model="gpt-5.5")

    async def _fake_aresponses(**kwargs):
        _fake_aresponses.kwargs = kwargs
        return cached

    _fake_aresponses.kwargs = {}

    with patch("litellm.aresponses", _fake_aresponses):
        result = await bridge.acompletion(**_openai_kwargs())

    assert result is cached
    assert _fake_aresponses.kwargs["custom_llm_provider"] == "openai"


@pytest.mark.asyncio
async def test_acompletion_forwards_aws_region_name_to_aresponses():
    bridge = ResponsesToCompletionBridgeHandler()
    cached = ModelResponse(id="chatcmpl-cached", model=MODEL)

    async def _fake_aresponses(**kwargs):
        _fake_aresponses.kwargs = kwargs
        return cached

    _fake_aresponses.kwargs = {}

    with patch("litellm.aresponses", _fake_aresponses):
        result = await bridge.acompletion(**_bedrock_mantle_kwargs())

    assert result is cached
    assert _fake_aresponses.kwargs["aws_region_name"] == REGION
    assert _fake_aresponses.kwargs["custom_llm_provider"] == "bedrock_mantle"


def _responses_api_body(n: int) -> dict:
    return {
        "id": f"resp_{n}",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-6-sol",
        "output": [
            {
                "type": "message",
                "id": f"msg_{n}",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": f"hi {n}", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }


_GPT_6_TOOLS: Final = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]

_GPT_6_REQUEST: Final = {
    "model": "azure/gpt-6-sol",
    "api_base": "https://example.invalid",
    "api_key": "x",
    "api_version": "2025-04-01-preview",
    "messages": [{"role": "user", "content": "weather?"}],
    "tools": _GPT_6_TOOLS,
}


@pytest.fixture
def _bridged_cache_edge(monkeypatch):
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    ids = itertools.count(1)
    with respx.mock(assert_all_called=True) as router:
        route = router.post(url__regex=r"https://example\.invalid/openai/responses.*").mock(
            side_effect=lambda request: httpx.Response(200, json=_responses_api_body(next(ids)))
        )
        yield route


def test_completion_no_cache_reaches_provider_each_time(_bridged_cache_edge):
    first = litellm.completion(**_GPT_6_REQUEST, cache={"no-cache": True})
    second = litellm.completion(**_GPT_6_REQUEST, cache={"no-cache": True})

    assert len(_bridged_cache_edge.calls) == 2
    assert [first.id, second.id] == ["resp_1", "resp_2"]


@pytest.mark.asyncio
async def test_acompletion_no_cache_reaches_provider_each_time(_bridged_cache_edge):
    first = await litellm.acompletion(**_GPT_6_REQUEST, cache={"no-cache": True})
    second = await litellm.acompletion(**_GPT_6_REQUEST, cache={"no-cache": True})

    assert len(_bridged_cache_edge.calls) == 2
    assert [first.id, second.id] == ["resp_1", "resp_2"]


@pytest.mark.asyncio
async def test_acompletion_without_cache_field_is_served_from_cache(_bridged_cache_edge):
    first = await litellm.acompletion(**_GPT_6_REQUEST)
    second = await litellm.acompletion(**_GPT_6_REQUEST)

    assert len(_bridged_cache_edge.calls) == 1
    assert [first.id, second.id] == ["resp_1", "resp_1"]


@pytest.mark.parametrize(
    "bridged_request",
    [
        {"model": "openai/gpt-5.5-pro"},
        {"model": "azure/gpt-5-pro", "api_version": "2025-04-01-preview"},
        {**_GPT_6_REQUEST, "reasoning_effort": "low"},
    ],
    ids=["openai_responses_mode", "azure_responses_mode", "azure_tools_with_reasoning"],
)
async def test_async_bridged_call_is_sent_through_the_callers_client(bridged_request):
    sent: Final[list[httpx.Request]] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=_responses_api_body(1))

    response = await litellm.acompletion(
        **{
            "messages": [{"role": "user", "content": "hi"}],
            "api_key": "x",
            **bridged_request,
            "api_base": "http://127.0.0.1:9",
        },
        client=AsyncHTTPHandler(transport=httpx.MockTransport(handle)),
    )

    assert [(request.url.host, request.url.path.endswith("/responses")) for request in sent] == [("127.0.0.1", True)]
    assert response.choices[0].message.content == "hi 1"


_AZURE_RESPONSES_REPLY: Final = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1700000000,
    "status": "completed",
    "model": "gpt-5.4-mini",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hi", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}


@pytest.mark.parametrize(
    "credentials",
    [
        pytest.param({"azure_ad_token": "entra-token"}, id="azure_ad_token"),
        pytest.param({"azure_ad_token_provider": lambda: "entra-token"}, id="azure_ad_token_provider"),
        pytest.param(
            {"azure_ad_token": "entra-token", "extra_body": {"azure_ad_token": "entra-token", "custom_key": "kept"}},
            id="azure_ad_token_beside_a_custom_extra_body_key",
        ),
    ],
)
@respx.mock
def test_azure_entra_credentials_never_reach_the_bridged_responses_request_body(credentials: dict[str, object]) -> None:
    route: Final = respx.post(url__regex=r"https://example\.openai\.azure\.com/.*responses.*").mock(
        return_value=httpx.Response(200, json=_AZURE_RESPONSES_REPLY)
    )

    litellm.completion(
        model="azure/responses/gpt-5.4-mini",
        messages=[{"role": "user", "content": "hi"}],
        api_base="https://example.openai.azure.com",
        api_version="2025-04-01-preview",
        **credentials,
    )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    expected_extra: Final = {"custom_key": "kept"} if "extra_body" in credentials else {}
    assert request.headers["authorization"] == "Bearer entra-token", dict(request.headers)
    assert body == {
        "model": "gpt-5.4-mini",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        **expected_extra,
    }, body


_BRIDGED_HOST: Final = "https://bridged.example.com"
_UNIT_API_KEY: Final = "unit-api-key"
_UNIT_ENTRA_TOKEN: Final = "unit-entra-token"
_UNIT_GOOGLE_TOKEN: Final = "unit-google-token"
_UNIT_CHATGPT_TOKEN: Final = "unit-chatgpt-token"
_UNIT_GITHUB_TOKEN: Final = "unit-github-token"
_UNIT_CALLER_KEY: Final = "unit-caller-key"
_UNIT_WEB_IDENTITY_TOKEN: Final = "unit-web-identity-token"
_SECRET_VALUES: Final = (
    _UNIT_API_KEY,
    _UNIT_ENTRA_TOKEN,
    _UNIT_GOOGLE_TOKEN,
    _UNIT_CHATGPT_TOKEN,
    _UNIT_GITHUB_TOKEN,
    _UNIT_CALLER_KEY,
    _UNIT_WEB_IDENTITY_TOKEN,
    "unit-client-secret",
    "unit-password",
    "unit-refresh-token",
    "unit-secret-access-key",
    "unit-session-token",
    "unit-assumed-secret",
    "unit-profile-secret",
)


class _Matches(str):
    def __eq__(self, other: object, /) -> bool:
        return isinstance(other, str) and re.fullmatch(self, other) is not None

    __hash__ = str.__hash__


_ANY_TEXT: Final = _Matches(r"(?s).+")


def _bearer(token: str) -> dict[str, str]:
    return {"authorization": f"Bearer {token}"}


def _sigv4(access_key_id: str, session_token: str) -> dict[str, str]:
    return {
        "authorization": _Matches(
            rf"AWS4-HMAC-SHA256 Credential={re.escape(access_key_id)}/\d{{8}}/us-east-1/bedrock/aws4_request, "
            r"SignedHeaders=\S+, Signature=[0-9a-f]{64}"
        ),
        "x-amz-security-token": session_token,
    }


_AWS_SESSION: Final = {
    "aws_access_key_id": "unit-access-key-id",
    "aws_secret_access_key": "unit-secret-access-key",
    "aws_session_token": "unit-session-token",
    "aws_region_name": "us-east-1",
}
_AWS_ROLE: Final = {
    "aws_role_name": "arn:aws:iam::123456789012:role/unit-role",
    "aws_session_name": "unit-session",
}
_AWS_PROFILE: Final = (
    "[unit-profile]\n"
    "aws_access_key_id = unit-profile-key-id\n"
    "aws_secret_access_key = unit-profile-secret\n"
    "aws_session_token = unit-profile-session-token\n"
)
_ASSUMED_ROLE_RESULT: Final = (
    "<Credentials><AccessKeyId>unit-assumed-key-id</AccessKeyId>"
    "<SecretAccessKey>unit-assumed-secret</SecretAccessKey>"
    "<SessionToken>unit-assumed-session-token</SessionToken>"
    "<Expiration>2100-01-01T00:00:00Z</Expiration></Credentials>"
    "<AssumedRoleUser><AssumedRoleId>AROAUNIT:unit-session</AssumedRoleId>"
    "<Arn>arn:aws:sts::123456789012:assumed-role/unit-role/unit-session</Arn></AssumedRoleUser>"
    "<PackedPolicySize>1</PackedPolicySize>"
)
_SIGV4_HEADERS: Final = _sigv4("unit-access-key-id", "unit-session-token")
_ASSUMED_ROLE_SIGV4_HEADERS: Final = _sigv4("unit-assumed-key-id", "unit-assumed-session-token")
_ENTRA_SERVICE_PRINCIPAL: Final = {
    "tenant_id": "unit-tenant",
    "client_id": "unit-client",
    "client_secret": "unit-client-secret",
}
_ENTRA_USER: Final = {"client_id": "unit-client", "azure_username": "unit-user", "azure_password": "unit-password"}
_ENTRA_WORKLOAD_IDENTITY: Final = {
    "azure_ad_token": "oidc/env/UNIT_WEB_IDENTITY_TOKEN",
    "client_id": "unit-client",
    "tenant_id": "unit-tenant",
}
_ENTRA_AUTHORITY: Final = "https://login.unit.example"
_ENTRA_BEARER: Final = _bearer(_UNIT_ENTRA_TOKEN)
_API_KEY_BEARER: Final = _bearer(_UNIT_API_KEY)
_GOOGLE_BEARER: Final = _bearer(_UNIT_GOOGLE_TOKEN)
_AZURE_API_KEY: Final = {"api-key": _UNIT_API_KEY}
_AZURE_BRIDGE: Final = {
    "model": "azure/responses/gpt-6.2-sol",
    "api_base": _BRIDGED_HOST,
    "api_version": "2025-04-01-preview",
}
_AZURE_O_SERIES_BRIDGE: Final = {**_AZURE_BRIDGE, "model": "azure/responses/o4-mini"}
_AZURE_AI_BRIDGE: Final = {"model": "azure_ai/responses/gpt-6.2-sol", "api_base": f"{_BRIDGED_HOST}/openai/v1"}
_FOUNDRY_AGENT_BRIDGE: Final = {
    "model": "azure_ai/agents/unit-agent",
    "api_base": f"{_BRIDGED_HOST}/api/projects/unit-project",
}
_FOUNDRY_AGENT_FIELDS: Final = {"agent_reference": {"type": "agent_reference", "name": "unit-agent"}}


def _json_responses_model(slug: str) -> str | None:
    provider: Final = JSONProviderRegistry.get(slug)
    if provider is None:
        return None
    if "/v1/responses" in provider.supported_endpoints:
        return "unit-model"
    return next(
        (model for model, endpoints in provider.model_supported_endpoints.items() if "/v1/responses" in endpoints),
        None,
    )


_JSON_BRIDGED_MODELS: Final = MappingProxyType(
    {slug: model for slug in JSONProviderRegistry.list_providers() if (model := _json_responses_model(slug))}
)
_JSON_BRIDGED_FIELDS: Final = MappingProxyType({"parasail": {"store": False}})
_BEDROCK_BRIDGE: Final = {"model": "bedrock/in.openai.gpt-5.6-luna", "aws_bedrock_runtime_endpoint": _BRIDGED_HOST}
_BEDROCK_MANTLE_BRIDGE: Final = {"model": "bedrock_mantle/openai.gpt-6.3-astra", "api_base": f"{_BRIDGED_HOST}/v1"}
_VERTEX_MUSE_BRIDGE: Final = {
    "model": "vertex_ai/meta/muse-spark-1.3",
    "vertex_project": "unit-project",
    "vertex_location": "global",
    "api_base": _BRIDGED_HOST,
}
_GOOGLE_TOKEN_URI: Final = "https://oauth2.googleapis.com/token"
_VERTEX_AUTHORIZED_USER: Final = json.dumps(
    {
        "type": "authorized_user",
        "client_id": "unit-client",
        "client_secret": "unit-client-secret",
        "refresh_token": "unit-refresh-token",
        "quota_project_id": "unit-project",
    }
)
_CALLER_HEADERS: Final = {**_bearer(_UNIT_CALLER_KEY), "content-type": "application/json"}
_PROXY_ADDED_FIELDS: Final = {
    "litellm_trace_id": "unit-trace",
    "litellm_session_id": "unit-session-id",
    "tags": ["unit-tag"],
    "provider_specific_header": {"custom_llm_provider": "azure", "extra_headers": {"x-unit-header": "kept"}},
    "allowed_model_region": "us",
    "keepalive_seconds": 30,
    "client_side_timeout": 30,
    "metadata": {"user_api_key_alias": "unit-key", "headers": _CALLER_HEADERS},
    "proxy_server_request": {
        "url": "http://0.0.0.0:4000/v1/chat/completions",
        "method": "POST",
        "headers": _CALLER_HEADERS,
        "body": {},
    },
    "secret_fields": {"raw_headers": _CALLER_HEADERS},
}


class _StaticEntraCredential:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def get_token(self, *scopes: str, **kwargs: object) -> AccessToken:
        return AccessToken(_UNIT_ENTRA_TOKEN, 4102444800)


def _entra_token_provider() -> str:
    return _UNIT_ENTRA_TOKEN


class _StsEndpoint(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        action: Final = parse_qs(self.rfile.read(int(self.headers["content-length"])).decode())["Action"][0]
        body: Final = (
            f'<{action}Response xmlns="https://sts.amazonaws.com/doc/2011-06-15/">'
            f"<{action}Result>{_ASSUMED_ROLE_RESULT}</{action}Result></{action}Response>"
        ).encode()
        self.send_response(200)
        self.send_header("content-type", "text/xml")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        _ = self.wfile.write(body)


@pytest.fixture
def _entra_logins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(azure.identity, "ClientSecretCredential", _StaticEntraCredential)
    monkeypatch.setattr(azure.identity, "UsernamePasswordCredential", _StaticEntraCredential)
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", _ENTRA_AUTHORITY)


@pytest.fixture
def _google_logins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.delenv("VERTEXAI_CREDENTIALS", raising=False)
    application_default_credentials: Final = tmp_path / "application_default_credentials.json"
    _ = application_default_credentials.write_text(_VERTEX_AUTHORIZED_USER)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(application_default_credentials))
    with responses.RequestsMock(assert_all_requests_are_fired=False) as google_token_endpoint:
        _ = google_token_endpoint.post(
            _GOOGLE_TOKEN_URI,
            json={"access_token": _UNIT_GOOGLE_TOKEN, "expires_in": 3600, "token_type": "Bearer"},
        )
        yield


@pytest.fixture
def _aws_logins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    for ambient in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(ambient, raising=False)
    shared_credentials: Final = tmp_path / "aws_credentials"
    _ = shared_credentials.write_text(_AWS_PROFILE)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(shared_credentials))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws_config"))
    monkeypatch.setenv("UNIT_WEB_IDENTITY_TOKEN", _UNIT_WEB_IDENTITY_TOKEN)
    sts: Final = ThreadingHTTPServer(("127.0.0.1", 0), _StsEndpoint)
    threading.Thread(target=sts.serve_forever, daemon=True).start()
    monkeypatch.setenv("AWS_STS_ENDPOINT", f"http://127.0.0.1:{sts.server_address[1]}")
    yield
    sts.shutdown()
    sts.server_close()


@pytest.fixture
def _device_logins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    chatgpt_dir: Final = tmp_path / "chatgpt"
    chatgpt_dir.mkdir()
    _ = (chatgpt_dir / "auth.json").write_text(
        json.dumps({"access_token": _UNIT_CHATGPT_TOKEN, "expires_at": 4102444800, "account_id": "unit-account"})
    )
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(chatgpt_dir))
    monkeypatch.setenv("CHATGPT_API_BASE", _BRIDGED_HOST)
    copilot_dir: Final = tmp_path / "github_copilot"
    copilot_dir.mkdir()
    _ = (copilot_dir / "access-token").write_text(_UNIT_GITHUB_TOKEN)
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(copilot_dir))


@pytest.fixture
def _offline_logins(
    monkeypatch: pytest.MonkeyPatch, _entra_logins: None, _google_logins: None, _aws_logins: None, _device_logins: None
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


def _bridged_call(call: dict[str, object]) -> dict[str, object]:
    return {
        **call,
        **_PROXY_ADDED_FIELDS,
        "messages": [{"role": "user", "content": "hi"}],
        "extra_body": {"custom_key": "kept"},
        "num_retries": 0,
    }


@contextmanager
def _provider_edge(reply: httpx.Response) -> Iterator[respx.Route]:
    with respx.mock(assert_all_called=False) as router:
        _ = router.post(url__startswith=_ENTRA_AUTHORITY).mock(
            return_value=httpx.Response(
                200, json={"access_token": _UNIT_ENTRA_TOKEN, "expires_in": 3600, "token_type": "Bearer"}
            )
        )
        yield router.post(url__startswith=_BRIDGED_HOST).mock(return_value=reply)


def _assert_credentials_only_in_auth_headers(
    calls: respx.models.CallList, sent_headers: dict[str, str], sent_fields: dict[str, object]
) -> None:
    assert calls
    for call in calls:
        _assert_request_carries_credentials_only_in_its_auth_headers(call.request, sent_headers, sent_fields)


def _assert_request_carries_credentials_only_in_its_auth_headers(
    request: httpx.Request, sent_headers: dict[str, str], sent_fields: dict[str, object]
) -> None:
    unsigned_parts: Final = "\n".join(
        (
            str(request.url),
            request.content.decode(),
            *(value for name, value in request.headers.items() if name not in sent_headers),
        )
    )
    assert request.url.path.endswith("/responses"), request.url
    assert {name: request.headers.get(name) for name in sent_headers} == sent_headers
    assert [secret for secret in _SECRET_VALUES if secret in unsigned_parts] == []
    assert json.loads(request.content) == {
        **sent_fields,
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        "custom_key": "kept",
    }


_CHAT_TOOLS: Final = [
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}
]
_RESPONSES_TOOLS: Final = [
    {
        "type": "function",
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {}},
        "strict": None,
        "description": None,
    }
]
_BRIDGED_CALLS: Final = (
    pytest.param(
        {"model": "openai/responses/gpt-6.2-sol", "api_base": f"{_BRIDGED_HOST}/v1", "api_key": _UNIT_API_KEY},
        _API_KEY_BEARER,
        {"model": "gpt-6.2-sol"},
        id="openai-api_key",
    ),
    pytest.param(
        {
            "model": "openai/gpt-6.2-sol",
            "api_base": f"{_BRIDGED_HOST}/v1",
            "api_key": _UNIT_API_KEY,
            "tools": _CHAT_TOOLS,
            "reasoning_effort": "high",
        },
        _API_KEY_BEARER,
        {"model": "gpt-6.2-sol", "reasoning": {"effort": "high"}, "tools": _RESPONSES_TOOLS},
        id="openai-api_key-tools_with_reasoning",
    ),
    pytest.param(
        {**_AZURE_BRIDGE, "api_key": _UNIT_API_KEY}, _AZURE_API_KEY, {"model": "gpt-6.2-sol"}, id="azure-api_key"
    ),
    pytest.param(
        {**_AZURE_BRIDGE, "azure_ad_token": _UNIT_ENTRA_TOKEN},
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol"},
        id="azure-entra_token",
    ),
    pytest.param(
        {**_AZURE_BRIDGE, **_ENTRA_SERVICE_PRINCIPAL},
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol"},
        id="azure-entra_service_principal",
    ),
    pytest.param(
        {**_AZURE_BRIDGE, **_ENTRA_SERVICE_PRINCIPAL, "azure_scope": "api://unit-scope/.default"},
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol"},
        id="azure-entra_service_principal_with_scope",
    ),
    pytest.param(
        {**_AZURE_BRIDGE, **_ENTRA_USER},
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol"},
        id="azure-entra_username_password",
    ),
    pytest.param(
        {**_AZURE_BRIDGE, "azure_ad_token_provider": _entra_token_provider},
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol"},
        id="azure-entra_token_provider",
    ),
    pytest.param(
        {**_AZURE_BRIDGE, **_ENTRA_WORKLOAD_IDENTITY},
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol"},
        id="azure-entra_workload_identity",
    ),
    pytest.param(
        {**_AZURE_BRIDGE, "model": "azure/gpt-5-pro", "azure_ad_token": _UNIT_ENTRA_TOKEN},
        _ENTRA_BEARER,
        {"model": "gpt-5-pro"},
        id="azure-entra_token-responses_only_model",
    ),
    pytest.param(
        {
            **_AZURE_BRIDGE,
            "model": "azure/gpt-6.2-sol",
            "azure_ad_token": _UNIT_ENTRA_TOKEN,
            "tools": _CHAT_TOOLS,
            "reasoning_effort": "high",
        },
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol", "reasoning": {"effort": "high"}, "tools": _RESPONSES_TOOLS},
        id="azure-entra_token-tools_with_reasoning",
    ),
    pytest.param(
        {**_AZURE_AI_BRIDGE, "api_key": _UNIT_API_KEY},
        _AZURE_API_KEY,
        {"model": "gpt-6.2-sol"},
        id="azure_ai-api_key",
    ),
    pytest.param(
        {**_AZURE_AI_BRIDGE, "azure_ad_token": _UNIT_ENTRA_TOKEN},
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol"},
        id="azure_ai-entra_token",
    ),
    pytest.param(
        {**_AZURE_AI_BRIDGE, **_ENTRA_SERVICE_PRINCIPAL},
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol"},
        id="azure_ai-entra_service_principal",
    ),
    pytest.param(
        {**_AZURE_AI_BRIDGE, **_ENTRA_USER},
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol"},
        id="azure_ai-entra_username_password",
    ),
    pytest.param(
        {**_AZURE_AI_BRIDGE, "azure_ad_token_provider": _entra_token_provider},
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol"},
        id="azure_ai-entra_token_provider",
    ),
    pytest.param(
        {**_AZURE_AI_BRIDGE, **_ENTRA_WORKLOAD_IDENTITY},
        _ENTRA_BEARER,
        {"model": "gpt-6.2-sol"},
        id="azure_ai-entra_workload_identity",
    ),
    pytest.param(
        {**_AZURE_O_SERIES_BRIDGE, "azure_ad_token": _UNIT_ENTRA_TOKEN},
        _ENTRA_BEARER,
        {"model": "o4-mini"},
        id="azure_o_series-entra_token",
    ),
    pytest.param(
        {**_AZURE_O_SERIES_BRIDGE, **_ENTRA_SERVICE_PRINCIPAL},
        _ENTRA_BEARER,
        {"model": "o4-mini"},
        id="azure_o_series-entra_service_principal",
    ),
    pytest.param(
        {**_FOUNDRY_AGENT_BRIDGE, "api_key": _UNIT_API_KEY},
        _API_KEY_BEARER,
        _FOUNDRY_AGENT_FIELDS,
        id="azure_ai_agent-api_key",
    ),
    pytest.param(
        {**_FOUNDRY_AGENT_BRIDGE, "azure_ad_token": _UNIT_ENTRA_TOKEN},
        _ENTRA_BEARER,
        _FOUNDRY_AGENT_FIELDS,
        id="azure_ai_agent-entra_token",
    ),
    pytest.param(
        {**_FOUNDRY_AGENT_BRIDGE, **_ENTRA_SERVICE_PRINCIPAL},
        _ENTRA_BEARER,
        _FOUNDRY_AGENT_FIELDS,
        id="azure_ai_agent-entra_service_principal",
    ),
    pytest.param(
        {**_BEDROCK_BRIDGE, **_AWS_SESSION},
        _SIGV4_HEADERS,
        {"model": "in.openai.gpt-5.6-luna"},
        id="bedrock-aws_sigv4",
    ),
    pytest.param(
        {**_BEDROCK_BRIDGE, **_AWS_SESSION, **_AWS_ROLE, "aws_external_id": "unit-external-id"},
        _ASSUMED_ROLE_SIGV4_HEADERS,
        {"model": "in.openai.gpt-5.6-luna"},
        id="bedrock-aws_role",
    ),
    pytest.param(
        {
            **_BEDROCK_BRIDGE,
            **_AWS_ROLE,
            "aws_region_name": "us-east-1",
            "aws_web_identity_token": "oidc/env/UNIT_WEB_IDENTITY_TOKEN",
        },
        _ASSUMED_ROLE_SIGV4_HEADERS,
        {"model": "in.openai.gpt-5.6-luna"},
        id="bedrock-aws_web_identity",
    ),
    pytest.param(
        {**_BEDROCK_BRIDGE, "aws_region_name": "us-east-1", "aws_profile_name": "unit-profile"},
        _sigv4("unit-profile-key-id", "unit-profile-session-token"),
        {"model": "in.openai.gpt-5.6-luna"},
        id="bedrock-aws_profile",
    ),
    pytest.param(
        {**_BEDROCK_BRIDGE, "aws_region_name": "us-east-1", "api_key": _UNIT_API_KEY},
        _API_KEY_BEARER,
        {"model": "in.openai.gpt-5.6-luna"},
        id="bedrock-api_key",
    ),
    pytest.param(
        {**_BEDROCK_MANTLE_BRIDGE, **_AWS_SESSION},
        _SIGV4_HEADERS,
        {"model": "openai.gpt-6.3-astra"},
        id="bedrock_mantle-aws_sigv4",
    ),
    pytest.param(
        {**_BEDROCK_MANTLE_BRIDGE, **_AWS_SESSION, **_AWS_ROLE},
        _ASSUMED_ROLE_SIGV4_HEADERS,
        {"model": "openai.gpt-6.3-astra"},
        id="bedrock_mantle-aws_role",
    ),
    pytest.param(
        {**_BEDROCK_MANTLE_BRIDGE, "aws_region_name": "us-east-1", "api_key": _UNIT_API_KEY},
        _API_KEY_BEARER,
        {"model": "openai.gpt-6.3-astra"},
        id="bedrock_mantle-api_key",
    ),
    pytest.param(
        _VERTEX_MUSE_BRIDGE,
        _GOOGLE_BEARER,
        {"model": "muse-spark-1.3", "store": False},
        id="vertex_ai-application_default_credentials",
    ),
    pytest.param(
        {**_VERTEX_MUSE_BRIDGE, "vertex_credentials": _VERTEX_AUTHORIZED_USER},
        _GOOGLE_BEARER,
        {"model": "muse-spark-1.3", "store": False},
        id="vertex_ai-vertex_credentials",
    ),
    pytest.param(
        {**_VERTEX_MUSE_BRIDGE, "vertex_credentials": json.loads(_VERTEX_AUTHORIZED_USER)},
        _GOOGLE_BEARER,
        {"model": "muse-spark-1.3", "store": False},
        id="vertex_ai-vertex_credentials_mapping",
    ),
    pytest.param(
        {
            "model": "vertex_ai/meta/muse-spark-1.3",
            "vertex_ai_project": "unit-project",
            "vertex_ai_location": "global",
            "vertex_ai_credentials": _VERTEX_AUTHORIZED_USER,
            "api_base": _BRIDGED_HOST,
        },
        _GOOGLE_BEARER,
        {"model": "muse-spark-1.3", "store": False},
        id="vertex_ai-vertex_ai_credentials",
    ),
    pytest.param(
        {"model": "xai/grok-4.20-multi-agent", "api_base": f"{_BRIDGED_HOST}/v1", "api_key": _UNIT_API_KEY},
        _API_KEY_BEARER,
        {"model": "grok-4.20-multi-agent"},
        id="xai-api_key",
    ),
    pytest.param(
        {"model": "perplexity/preset/pro-search", "api_base": _BRIDGED_HOST, "api_key": _UNIT_API_KEY},
        _API_KEY_BEARER,
        {"preset": "pro-search"},
        id="perplexity-api_key",
    ),
    pytest.param(
        {
            "model": "databricks/databricks-gpt-6-sol",
            "api_base": f"{_BRIDGED_HOST}/serving-endpoints",
            "api_key": _UNIT_API_KEY,
        },
        _API_KEY_BEARER,
        {"model": "databricks-gpt-6-sol"},
        id="databricks-api_key",
    ),
    pytest.param(
        {
            "model": "hosted_vllm/responses/served-model",
            "api_base": f"{_BRIDGED_HOST}/v1",
            "api_key": _UNIT_API_KEY,
        },
        _API_KEY_BEARER,
        {"model": "served-model"},
        id="hosted_vllm-api_key",
    ),
    pytest.param(
        {"model": "litellm_proxy/responses/gpt-6.2-sol", "api_base": _BRIDGED_HOST, "api_key": _UNIT_API_KEY},
        _API_KEY_BEARER,
        {"model": "gpt-6.2-sol"},
        id="litellm_proxy-api_key",
    ),
    pytest.param(
        {"model": "opencode/gpt-5", "api_base": f"{_BRIDGED_HOST}/v1", "api_key": _UNIT_API_KEY},
        _API_KEY_BEARER,
        {"model": "gpt-5"},
        id="opencode-api_key",
    ),
    pytest.param(
        {"model": "opencode_go/gpt-5.6-luna", "api_base": f"{_BRIDGED_HOST}/v1", "api_key": _UNIT_API_KEY},
        _API_KEY_BEARER,
        {"model": "gpt-5.6-luna"},
        id="opencode_go-api_key",
    ),
    pytest.param(
        {
            "model": "openrouter/responses/openai/gpt-6.2-sol",
            "api_base": f"{_BRIDGED_HOST}/api/v1",
            "api_key": _UNIT_API_KEY,
        },
        _API_KEY_BEARER,
        {"model": "openai/gpt-6.2-sol"},
        id="openrouter-api_key",
    ),
    pytest.param(
        {
            "model": "fireworks_ai/responses/accounts/fireworks/models/gpt-oss-120b",
            "api_base": f"{_BRIDGED_HOST}/inference/v1",
            "api_key": _UNIT_API_KEY,
        },
        _API_KEY_BEARER,
        {"model": "accounts/fireworks/models/gpt-oss-120b"},
        id="fireworks_ai-api_key",
    ),
    pytest.param(
        {
            "model": "volcengine/responses/doubao-seed-2-0-pro",
            "api_base": f"{_BRIDGED_HOST}/api/v3",
            "api_key": _UNIT_API_KEY,
        },
        _API_KEY_BEARER,
        {"model": "doubao-seed-2-0-pro"},
        id="volcengine-api_key",
    ),
    pytest.param(
        {"model": "manus/responses/manus-1.6", "api_base": f"{_BRIDGED_HOST}/v1", "api_key": _UNIT_API_KEY},
        {"api_key": _UNIT_API_KEY},
        {"model": "manus-1.6", "task_mode": "agent", "agent_profile": "manus-1.6"},
        id="manus-api_key",
    ),
    pytest.param(
        {
            "model": "edenai/responses/openai/gpt-6.2-sol",
            "api_base": f"{_BRIDGED_HOST}/v3/llm",
            "api_key": _UNIT_API_KEY,
        },
        _API_KEY_BEARER,
        {"model": "openai/gpt-6.2-sol"},
        id="edenai-api_key",
    ),
    pytest.param(
        {
            "model": "bigmodel/responses/glm-5.3",
            "api_base": f"{_BRIDGED_HOST}/api/paas/v4",
            "api_key": _UNIT_API_KEY,
        },
        _API_KEY_BEARER,
        {"model": "glm-5.3"},
        id="bigmodel-api_key",
    ),
    pytest.param(
        {"model": "meta/sam-3.1", "api_base": f"{_BRIDGED_HOST}/v1", "api_key": _UNIT_API_KEY},
        _API_KEY_BEARER,
        {"model": "sam-3.1"},
        id="meta-api_key-default_route",
    ),
    *(
        pytest.param(
            {"model": f"{slug}/responses/{model}", "api_base": f"{_BRIDGED_HOST}/v1", "api_key": _UNIT_API_KEY},
            _API_KEY_BEARER,
            {"model": model, **_JSON_BRIDGED_FIELDS.get(slug, {})},
            id=f"{slug}-api_key",
        )
        for slug, model in _JSON_BRIDGED_MODELS.items()
    ),
    pytest.param(
        {"model": "chatgpt/gpt-5.5"},
        {**_bearer(_UNIT_CHATGPT_TOKEN), "chatgpt-account-id": "unit-account"},
        {
            "model": "gpt-5.5",
            "stream": True,
            "instructions": _ANY_TEXT,
            "store": False,
            "include": ["reasoning.encrypted_content"],
        },
        id="chatgpt-device_login",
    ),
    pytest.param(
        {"model": "github_copilot/gpt-5.3-codex", "api_base": _BRIDGED_HOST},
        _bearer(_UNIT_GITHUB_TOKEN),
        {"model": "gpt-5.3-codex"},
        id="github_copilot-device_login",
    ),
)


@pytest.mark.parametrize("sync", [True, False], ids=["completion", "acompletion"])
@pytest.mark.parametrize(("call", "sent_headers", "sent_fields"), _BRIDGED_CALLS)
@pytest.mark.usefixtures("_offline_logins")
async def test_bridged_responses_request_carries_credentials_only_in_its_auth_headers(
    call: dict[str, object], sent_headers: dict[str, str], sent_fields: dict[str, object], sync: bool
) -> None:
    with _provider_edge(httpx.Response(200, json=_AZURE_RESPONSES_REPLY)) as route:
        if sync:
            litellm.completion(**_bridged_call(call))
        else:
            await litellm.acompletion(**_bridged_call(call))

    _assert_credentials_only_in_auth_headers(route.calls, sent_headers, sent_fields)


@pytest.mark.parametrize("sync", [True, False], ids=["completion", "acompletion"])
@pytest.mark.parametrize(
    ("deployment", "sent_headers", "sent_fields"),
    [
        pytest.param(
            {**_AZURE_BRIDGE, "model": "azure/gpt-6.2-sol", **_ENTRA_SERVICE_PRINCIPAL},
            _ENTRA_BEARER,
            {"model": "gpt-6.2-sol", "stream": False},
            id="azure-entra_service_principal",
        ),
        pytest.param(
            {**_BEDROCK_BRIDGE, **_AWS_SESSION},
            _SIGV4_HEADERS,
            {"model": "in.openai.gpt-5.6-luna", "stream": False},
            id="bedrock-aws_sigv4",
        ),
    ],
)
@pytest.mark.usefixtures("_offline_logins")
async def test_router_deployment_settings_stay_out_of_the_bridged_body(
    deployment: dict[str, object], sent_headers: dict[str, str], sent_fields: dict[str, object], sync: bool
) -> None:
    llm_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "bridged",
                "litellm_params": {**deployment, "tpm": 1000, "rpm": 10, "tags": ["unit-tag"]},
                "model_info": {"id": "unit-deployment", "base_model": "unit-base-model", "mode": "responses"},
            }
        ]
    )
    with _provider_edge(httpx.Response(200, json=_AZURE_RESPONSES_REPLY)) as route:
        if sync:
            llm_router.completion(**_bridged_call({"model": "bridged"}), stream=False)
        else:
            await llm_router.acompletion(**_bridged_call({"model": "bridged"}), stream=False)

    _assert_credentials_only_in_auth_headers(route.calls, sent_headers, sent_fields)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="BUG: the Azure token alias reaches the request body. Once it is sent as a header or refused, "
    "make this a normal test of that behavior",
)
@pytest.mark.parametrize("sync", [True, False], ids=["completion", "acompletion"])
@pytest.mark.usefixtures("_offline_logins")
async def test_bridged_azure_token_alias_stays_out_of_the_request_body(sync: bool) -> None:
    call: Final = _bridged_call({**_AZURE_BRIDGE, "token": _UNIT_ENTRA_TOKEN})
    with _provider_edge(httpx.Response(200, json=_AZURE_RESPONSES_REPLY)) as route:
        if sync:
            litellm.completion(**call)
        else:
            await litellm.acompletion(**call)

    assert [sent.request.url for sent in route.calls if _UNIT_ENTRA_TOKEN in sent.request.content.decode()] == []


async def _streamed_chunks(call: dict[str, object], sync: bool) -> list[object]:
    if sync:
        return list(litellm.completion(**call, stream=True))
    return [chunk async for chunk in await litellm.acompletion(**call, stream=True)]


_STREAMED_REPLY: Final = "".join(
    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
    for event in (
        {"type": "response.created", "response": {**_AZURE_RESPONSES_REPLY, "status": "in_progress", "output": []}},
        {"type": "response.completed", "response": _AZURE_RESPONSES_REPLY},
    )
)


_STREAMED_CALL_IDS: Final = frozenset(
    {
        "openai-api_key",
        "azure-api_key",
        "azure-entra_token",
        "azure-entra_service_principal",
        "azure_ai-entra_token",
        "bedrock-aws_sigv4",
        "bedrock-aws_role",
        "bedrock_mantle-aws_sigv4",
        "vertex_ai-application_default_credentials",
        "vertex_ai-vertex_credentials",
        "github_copilot-device_login",
    }
)


@pytest.mark.parametrize("sync", [True, False], ids=["completion", "acompletion"])
@pytest.mark.parametrize(
    ("call", "sent_headers", "sent_fields"), [row for row in _BRIDGED_CALLS if row.id in _STREAMED_CALL_IDS]
)
@pytest.mark.usefixtures("_offline_logins")
async def test_streamed_bridged_responses_request_carries_credentials_only_in_its_auth_headers(
    call: dict[str, object], sent_headers: dict[str, str], sent_fields: dict[str, object], sync: bool
) -> None:
    with _provider_edge(
        httpx.Response(200, content=_STREAMED_REPLY.encode(), headers={"content-type": "text/event-stream"})
    ) as route:
        chunks: Final = await _streamed_chunks(_bridged_call(call), sync)

    assert chunks
    _assert_credentials_only_in_auth_headers(route.calls, sent_headers, {**sent_fields, "stream": True})


_MESSAGES_PROXY_ADDED_FIELDS: Final = {
    "litellm_metadata": {"user_api_key_alias": "unit-key", "headers": _CALLER_HEADERS},
    "proxy_server_request": {
        "url": "http://0.0.0.0:4000/v1/messages",
        "method": "POST",
        "headers": _CALLER_HEADERS,
        "body": {},
    },
    "secret_fields": {"raw_headers": _CALLER_HEADERS},
}


@pytest.mark.parametrize(
    ("call", "sent_headers", "sent_fields"),
    [
        pytest.param(
            {"model": "openai/responses/gpt-6.2-sol", "api_base": f"{_BRIDGED_HOST}/v1", "api_key": _UNIT_API_KEY},
            _API_KEY_BEARER,
            {"model": "gpt-6.2-sol", "include": ["reasoning.encrypted_content"]},
            id="openai-api_key",
        ),
        pytest.param(
            {**_AZURE_BRIDGE, "azure_ad_token": _UNIT_ENTRA_TOKEN},
            _ENTRA_BEARER,
            {"model": "gpt-6.2-sol"},
            id="azure-entra_token",
        ),
        pytest.param(
            {**_AZURE_BRIDGE, **_ENTRA_SERVICE_PRINCIPAL},
            _ENTRA_BEARER,
            {"model": "gpt-6.2-sol"},
            id="azure-entra_service_principal",
        ),
        pytest.param(
            {**_BEDROCK_BRIDGE, **_AWS_SESSION},
            _SIGV4_HEADERS,
            {"model": "in.openai.gpt-5.6-luna"},
            id="bedrock-aws_sigv4",
        ),
        pytest.param(
            {**_VERTEX_MUSE_BRIDGE, "vertex_credentials": _VERTEX_AUTHORIZED_USER},
            _GOOGLE_BEARER,
            {"model": "muse-spark-1.3", "store": False},
            id="vertex_ai-vertex_credentials",
        ),
    ],
)
@pytest.mark.usefixtures("_offline_logins")
async def test_anthropic_messages_call_reaches_the_bridge_with_credentials_only_in_its_auth_headers(
    call: dict[str, object], sent_headers: dict[str, str], sent_fields: dict[str, object]
) -> None:
    with _provider_edge(httpx.Response(200, json=_AZURE_RESPONSES_REPLY)) as route:
        await litellm.anthropic.messages.acreate(
            **call,
            **_MESSAGES_PROXY_ADDED_FIELDS,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
            extra_body={"custom_key": "kept"},
        )

    _assert_credentials_only_in_auth_headers(route.calls, sent_headers, {**sent_fields, "max_output_tokens": 16})


@pytest.mark.parametrize(
    ("chat_params", "expected"),
    [
        pytest.param({"extra_body": {"verbosity": "low"}}, {"text": {"verbosity": "low"}}, id="verbosity"),
        pytest.param(
            {"verbosity": "high", "extra_body": {"verbosity": "low"}},
            {"text": {"verbosity": "low"}},
            id="verbosity_beside_a_top_level_one",
        ),
        pytest.param(
            {"extra_body": {"verbosity": "low", "access_programs": {"cyber": "standard"}}},
            {"text": {"verbosity": "low"}, "access_programs": {"cyber": "standard"}},
            id="verbosity_beside_an_unknown_field",
        ),
        pytest.param(
            {"extra_body": {"verbosity": "low", "text": {"format": {"type": "text"}}}},
            {"text": {"verbosity": "low", "format": {"type": "text"}}},
            id="verbosity_before_text",
        ),
        pytest.param(
            {"extra_body": {"text": {"format": {"type": "text"}}, "verbosity": "low"}},
            {"text": {"verbosity": "low", "format": {"type": "text"}}},
            id="verbosity_after_text",
        ),
        pytest.param(
            {"verbosity": "low", "extra_body": {"text": {"format": {"type": "text"}}}},
            {"text": {"verbosity": "low", "format": {"type": "text"}}},
            id="top_level_verbosity_beside_nested_text",
        ),
        pytest.param({"extra_body": {"max_tokens": 900}}, {"max_output_tokens": 900}, id="max_tokens"),
        pytest.param(
            {"extra_body": {"max_completion_tokens": 900}}, {"max_output_tokens": 900}, id="max_completion_tokens"
        ),
        pytest.param(
            {
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": "json"}],
                "extra_body": {"verbosity": "low"},
            },
            {"text": {"verbosity": "low", "format": {"type": "json_object"}}},
            id="verbosity_beside_a_response_format",
        ),
    ],
)
@respx.mock
def test_chat_params_in_extra_body_reach_the_bridged_responses_request_under_their_responses_names(
    chat_params: dict[str, object], expected: dict[str, object]
) -> None:
    route: Final = respx.post(url__regex=r"https://example\.openai\.azure\.com/.*responses.*").mock(
        return_value=httpx.Response(200, json=_AZURE_RESPONSES_REPLY)
    )

    litellm.completion(
        **{
            "model": "azure/responses/gpt-5.4-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "api_base": "https://example.openai.azure.com",
            "api_version": "2025-04-01-preview",
            "api_key": "<API_KEY>",
            **chat_params,
        }
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert {key: value for key, value in body.items() if key not in ("model", "input")} == expected


_MESSAGES_FIELDS_WITHOUT_RESPONSES_EQUIVALENT: Final = {
    "top_k": 5,
    "cache_control": {"type": "ephemeral"},
    "speed": "standard",
    "server_timeout_minutes": 5,
}


@pytest.mark.parametrize(
    ("model", "request_fields"),
    [
        pytest.param("azure/responses/gpt-5.4-mini", {}, id="responses_deployment"),
        pytest.param(
            "azure/gpt-5.4-mini",
            {
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "tools": [{"name": "get_weather", "input_schema": {"type": "object", "properties": {}}}],
            },
            id="chat_deployment_bridged_for_reasoning_with_tools",
        ),
    ],
)
@respx.mock
async def test_messages_fields_without_a_responses_equivalent_stay_out_of_the_bridged_request(
    model: str, request_fields: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx.post(url__regex=r"https://example\.openai\.azure\.com/.*responses.*").mock(
        return_value=httpx.Response(200, json=_AZURE_RESPONSES_REPLY)
    )

    async def sent_body(fields: dict[str, object]) -> dict[str, object]:
        await litellm.anthropic.messages.acreate(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=2000,
            api_base="https://example.openai.azure.com",
            api_version="2025-04-01-preview",
            api_key="<API_KEY>",
            extra_body={"access_programs": {"cyber": "standard"}},
            **fields,
        )
        return json.loads(route.calls.last.request.content)

    plain: Final = await sent_body(request_fields)
    assert plain["access_programs"] == {"cyber": "standard"}
    assert await sent_body({**request_fields, **_MESSAGES_FIELDS_WITHOUT_RESPONSES_EQUIVALENT}) == plain
    assert await sent_body({**request_fields, "inference_geo": "us"}) == {**plain, "inference_geo": "us"}


@respx.mock
async def test_messages_fields_still_reach_a_chat_completions_deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx.post("https://vllm.example.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "qwen",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    await litellm.anthropic.messages.acreate(
        model="hosted_vllm/qwen",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=100,
        api_base="https://vllm.example.com/v1",
        top_k=5,
    )

    assert json.loads(route.calls.last.request.content)["top_k"] == 5


_CHAT_COMPLETIONS_REPLY: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "qwen",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@respx.mock
async def test_messages_fields_left_out_of_a_failed_responses_call_reach_its_chat_completions_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx.post(url__regex=r"https://example\.openai\.azure\.com/.*responses.*").mock(
        return_value=httpx.Response(404, json={"error": {"code": "DeploymentNotFound", "message": "no deployment"}})
    )
    fallback_route: Final = respx.post("https://vllm.example.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETIONS_REPLY)
    )

    await litellm.anthropic.messages.acreate(
        model="azure/responses/gpt-5.4-mini",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=100,
        api_base="https://example.openai.azure.com",
        api_version="2025-04-01-preview",
        api_key="<API_KEY>",
        num_retries=0,
        fallbacks=[{"model": "hosted_vllm/qwen", "api_base": "https://vllm.example.com/v1"}],
        **_MESSAGES_FIELDS_WITHOUT_RESPONSES_EQUIVALENT,
    )

    fallback_body: Final = json.loads(fallback_route.calls.last.request.content)
    assert {field: fallback_body.get(field) for field in ("model", *_MESSAGES_FIELDS_WITHOUT_RESPONSES_EQUIVALENT)} == {
        "model": "qwen",
        "top_k": 5,
        "cache_control": {"type": "ephemeral"},
        "speed": None,
        "server_timeout_minutes": None,
    }, "only top_k and cache_control go back, a Claude fallback answers 400 to the other two"


@respx.mock
async def test_messages_fields_stay_out_of_a_fallback_that_is_also_a_responses_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx.post(url__regex=r"https://example\.openai\.azure\.com/.*responses.*").mock(
        return_value=httpx.Response(404, json={"error": {"code": "DeploymentNotFound", "message": "no deployment"}})
    )
    fallback_route: Final = respx.post(url__regex=r"https://second\.openai\.azure\.com/.*responses.*").mock(
        return_value=httpx.Response(200, json=_AZURE_RESPONSES_REPLY)
    )

    async def fallback_body(fields: dict[str, object]) -> dict[str, object]:
        await litellm.anthropic.messages.acreate(
            model="azure/responses/gpt-5.4-mini",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=2000,
            api_base="https://example.openai.azure.com",
            api_version="2025-04-01-preview",
            api_key="<API_KEY>",
            num_retries=0,
            fallbacks=[{"model": "azure/responses/gpt-5.4-mini", "api_base": "https://second.openai.azure.com"}],
            **fields,
        )
        return json.loads(fallback_route.calls.last.request.content)

    assert await fallback_body(_MESSAGES_FIELDS_WITHOUT_RESPONSES_EQUIVALENT) == await fallback_body({})
