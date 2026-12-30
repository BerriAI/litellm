import itertools
import json
from datetime import datetime
from typing import Final
from unittest.mock import patch

import azure.identity
import google.auth
import httpx
import pytest
import respx
from azure.core.credentials import AccessToken
from google.oauth2.credentials import Credentials as GoogleCredentials

import litellm
from litellm.caching.caching import Cache
from litellm.completion_extras.litellm_responses_transformation.handler import (
    ResponsesToCompletionBridgeHandler,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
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
_AWS_SESSION: Final = {
    "aws_access_key_id": "unit-access-key-id",
    "aws_secret_access_key": "unit-secret-access-key",
    "aws_session_token": "unit-session-token",
    "aws_region_name": "us-east-1",
}
_SIGV4_HEADERS: Final = {
    "authorization": "AWS4-HMAC-SHA256 Credential=unit-access-key-id/",
    "x-amz-security-token": "unit-session-token",
}
_ENTRA_SERVICE_PRINCIPAL: Final = {
    "tenant_id": "unit-tenant",
    "client_id": "unit-client",
    "client_secret": "unit-client-secret",
}
_ENTRA_USER: Final = {"client_id": "unit-client", "azure_username": "unit-user", "azure_password": "unit-password"}
_ENTRA_BEARER: Final = {"authorization": "Bearer unit-entra-token"}
_API_KEY_BEARER: Final = {"authorization": "Bearer unit-api-key"}
_AZURE_API_KEY: Final = {"api-key": "unit-api-key"}
_AZURE_BRIDGE: Final = {
    "model": "azure/responses/gpt-6.2-sol",
    "api_base": _BRIDGED_HOST,
    "api_version": "2025-04-01-preview",
}
_AZURE_AI_BRIDGE: Final = {"model": "azure_ai/responses/gpt-6.2-sol", "api_base": f"{_BRIDGED_HOST}/openai/v1"}
_VERTEX_MUSE_BRIDGE: Final = {
    "model": "vertex_ai/meta/muse-spark-1.3",
    "vertex_project": "unit-project",
    "vertex_location": "global",
    "api_base": _BRIDGED_HOST,
}
_VERTEX_AUTHORIZED_USER: Final = json.dumps(
    {
        "type": "authorized_user",
        "client_id": "unit-client",
        "client_secret": "unit-client-secret",
        "refresh_token": "unit-refresh-token",
        "quota_project_id": "unit-project",
    }
)


class _StaticEntraCredential:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def get_token(self, *scopes: str, **kwargs: object) -> AccessToken:
        return AccessToken("unit-entra-token", 4102444800)


def _refresh_google_credentials(self: GoogleCredentials, request: object) -> None:
    self.token = "unit-google-token"
    self.expiry = datetime(2100, 1, 1)


@pytest.fixture
def _static_cloud_logins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("VERTEXAI_CREDENTIALS", raising=False)
    monkeypatch.setattr(azure.identity, "ClientSecretCredential", _StaticEntraCredential)
    monkeypatch.setattr(azure.identity, "UsernamePasswordCredential", _StaticEntraCredential)
    monkeypatch.setattr(GoogleCredentials, "refresh", _refresh_google_credentials)
    monkeypatch.setattr(google.auth, "default", lambda **_: (GoogleCredentials(None), "unit-project"))


@pytest.mark.parametrize("sync", [True, False], ids=["completion", "acompletion"])
@pytest.mark.parametrize(
    ("call", "sent_headers", "sent_fields"),
    [
        pytest.param(
            {"model": "openai/responses/gpt-6.2-sol", "api_base": f"{_BRIDGED_HOST}/v1", "api_key": "unit-api-key"},
            _API_KEY_BEARER,
            {"model": "gpt-6.2-sol"},
            id="openai-api_key",
        ),
        pytest.param(
            {**_AZURE_BRIDGE, "api_key": "unit-api-key"}, _AZURE_API_KEY, {"model": "gpt-6.2-sol"}, id="azure-api_key"
        ),
        pytest.param(
            {**_AZURE_BRIDGE, "azure_ad_token": "unit-entra-token"},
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
            {**_AZURE_BRIDGE, **_ENTRA_USER},
            _ENTRA_BEARER,
            {"model": "gpt-6.2-sol"},
            id="azure-entra_username_password",
        ),
        pytest.param(
            {**_AZURE_BRIDGE, "token": "unit-entra-token"},
            _ENTRA_BEARER,
            {"model": "gpt-6.2-sol"},
            id="azure-entra_token_alias",
            marks=pytest.mark.xfail(
                strict=True,
                reason="BUG: the token alias reaches the request body as token and no Authorization header is sent",
            ),
        ),
        pytest.param(
            {**_AZURE_AI_BRIDGE, "api_key": "unit-api-key"},
            _AZURE_API_KEY,
            {"model": "gpt-6.2-sol"},
            id="azure_ai-api_key",
        ),
        pytest.param(
            {**_AZURE_AI_BRIDGE, "azure_ad_token": "unit-entra-token"},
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
            {"model": "bedrock/in.openai.gpt-5.6-luna", "aws_bedrock_runtime_endpoint": _BRIDGED_HOST, **_AWS_SESSION},
            _SIGV4_HEADERS,
            {"model": "in.openai.gpt-5.6-luna"},
            id="bedrock-aws_sigv4",
        ),
        pytest.param(
            {
                "model": "bedrock/in.openai.gpt-5.6-luna",
                "aws_bedrock_runtime_endpoint": _BRIDGED_HOST,
                "aws_region_name": "us-east-1",
                "api_key": "unit-api-key",
            },
            _API_KEY_BEARER,
            {"model": "in.openai.gpt-5.6-luna"},
            id="bedrock-api_key",
        ),
        pytest.param(
            {"model": "bedrock_mantle/openai.gpt-6.3-astra", "api_base": f"{_BRIDGED_HOST}/v1", **_AWS_SESSION},
            _SIGV4_HEADERS,
            {"model": "openai.gpt-6.3-astra"},
            id="bedrock_mantle-aws_sigv4",
        ),
        pytest.param(
            {
                "model": "bedrock_mantle/openai.gpt-6.3-astra",
                "api_base": f"{_BRIDGED_HOST}/v1",
                "aws_region_name": "us-east-1",
                "api_key": "unit-api-key",
            },
            _API_KEY_BEARER,
            {"model": "openai.gpt-6.3-astra"},
            id="bedrock_mantle-api_key",
        ),
        pytest.param(
            _VERTEX_MUSE_BRIDGE,
            {"authorization": "Bearer unit-google-token"},
            {"model": "muse-spark-1.3", "store": False},
            id="vertex_ai-application_default_credentials",
        ),
        pytest.param(
            {**_VERTEX_MUSE_BRIDGE, "vertex_credentials": _VERTEX_AUTHORIZED_USER},
            {"authorization": "Bearer unit-google-token"},
            {"model": "muse-spark-1.3", "store": False},
            id="vertex_ai-vertex_credentials",
        ),
        pytest.param(
            {"model": "xai/grok-4.20-multi-agent", "api_base": f"{_BRIDGED_HOST}/v1", "api_key": "unit-api-key"},
            _API_KEY_BEARER,
            {"model": "grok-4.20-multi-agent"},
            id="xai-api_key",
        ),
        pytest.param(
            {"model": "perplexity/preset/pro-search", "api_base": _BRIDGED_HOST, "api_key": "unit-api-key"},
            _API_KEY_BEARER,
            {"preset": "pro-search"},
            id="perplexity-api_key",
        ),
        pytest.param(
            {
                "model": "databricks/databricks-gpt-6-sol",
                "api_base": f"{_BRIDGED_HOST}/serving-endpoints",
                "api_key": "unit-api-key",
            },
            _API_KEY_BEARER,
            {"model": "databricks-gpt-6-sol"},
            id="databricks-api_key",
        ),
        pytest.param(
            {
                "model": "hosted_vllm/responses/served-model",
                "api_base": f"{_BRIDGED_HOST}/v1",
                "api_key": "unit-api-key",
            },
            _API_KEY_BEARER,
            {"model": "served-model"},
            id="hosted_vllm-api_key",
        ),
        pytest.param(
            {"model": "litellm_proxy/responses/gpt-6.2-sol", "api_base": _BRIDGED_HOST, "api_key": "unit-api-key"},
            _API_KEY_BEARER,
            {"model": "gpt-6.2-sol"},
            id="litellm_proxy-api_key",
        ),
    ],
)
@pytest.mark.usefixtures("_static_cloud_logins")
async def test_bridged_responses_request_carries_credentials_only_in_its_auth_headers(
    call: dict[str, object], sent_headers: dict[str, str], sent_fields: dict[str, object], sync: bool
) -> None:
    request_fields: Final = {
        **call,
        "messages": [{"role": "user", "content": "hi"}],
        "extra_body": {"custom_key": "kept"},
        "num_retries": 0,
    }
    with respx.mock(assert_all_called=True) as router:
        route: Final = router.post(url__startswith=_BRIDGED_HOST).mock(
            return_value=httpx.Response(200, json=_AZURE_RESPONSES_REPLY)
        )
        if sync:
            litellm.completion(**request_fields)
        else:
            await litellm.acompletion(**request_fields)

    request: Final = route.calls.last.request
    assert request.url.path.endswith("/responses"), request.url
    assert {name: request.headers.get(name, "")[: len(value)] for name, value in sent_headers.items()} == sent_headers
    assert json.loads(request.content) == {
        **sent_fields,
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        "custom_key": "kept",
    }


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
