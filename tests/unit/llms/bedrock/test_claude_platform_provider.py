import json
import os
from collections.abc import Callable, Mapping
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
from botocore.credentials import Credentials
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.router import GenericLiteLLMParams
from tests.unit.llms.bedrock.event_loop_probe import host_in_loop_probing_vault

WORKSPACE_ALIASES: Final = ("workspace_id", "aws_workspace_id", "anthropic_workspace_id", "anthropic-workspace-id")


class ClaudePlatformMessagesBody(BaseModel):
    """Messages API fields per https://docs.anthropic.com/en/api/messages (2026-09) minus context_management, which
    the AWS endpoint rejects with 400"""

    model_config = ConfigDict(extra="forbid")

    model: str
    messages: list[dict]
    max_tokens: int
    system: str | list[dict] | None = None
    metadata: dict | None = None
    stop_sequences: list[str] | None = None
    stream: bool | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    tools: list[dict] | None = None
    tool_choice: dict | None = None
    thinking: dict | None = None
    service_tier: str | None = None
    mcp_servers: list[dict] | None = None
    output_format: dict | None = None
    container: str | dict | None = None


def _gateway_reject(url: str, message: str) -> httpx.Response:
    return httpx.Response(
        status_code=400,
        json={"type": "error", "error": {"type": "invalid_request_error", "message": message}},
        request=httpx.Request("POST", url),
    )


def _fake_claude_platform_gateway(url: str, headers: Mapping[str, str], data: bytes | str | None) -> httpx.Response:
    if "anthropic-workspace-id" not in headers:
        return _gateway_reject(url, "missing anthropic-workspace-id header")
    if "x-api-key" not in headers and not headers.get("Authorization", "").startswith("AWS4-HMAC-SHA256 "):
        return _gateway_reject(url, "missing x-api-key or SigV4 Authorization")
    try:
        ClaudePlatformMessagesBody.model_validate_json(data or "{}")
    except ValidationError as exc:
        return _gateway_reject(url, "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))
    return _anthropic_response(url)


def _anthropic_response(url: str) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
        request=httpx.Request("POST", url),
    )


def _capture_request(url: str, headers: Mapping[str, str], data: bytes | str | None) -> dict:
    raw_body = data.decode("utf-8") if isinstance(data, bytes) else data or "{}"
    return {
        "path": httpx.URL(url).path,
        "headers": httpx.Headers(dict(headers)),
        "body": json.loads(raw_body),
    }


GatewayResponder = Callable[[str, Mapping[str, str], bytes], httpx.Response]


def _gateway_transport(requests: list[dict], respond: GatewayResponder) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(_capture_request(url=str(request.url), headers=request.headers, data=request.content))
        return respond(str(request.url), request.headers, request.content)

    return httpx.MockTransport(handle)


def _sync_gateway_client(
    requests: list[dict],
    respond: GatewayResponder = _fake_claude_platform_gateway,
) -> HTTPHandler:
    return HTTPHandler(client=httpx.Client(transport=_gateway_transport(requests, respond)))


def _async_gateway_client(
    requests: list[dict],
    respond: GatewayResponder = _fake_claude_platform_gateway,
) -> AsyncHTTPHandler:
    handler: Final = AsyncHTTPHandler()
    handler.client = httpx.AsyncClient(transport=_gateway_transport(requests, respond))
    return handler


def test_claude_platform_builds_default_messages_url_from_region():
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    config = BedrockClaudePlatformConfig()

    assert (
        config.get_complete_url(
            api_base=None,
            api_key=None,
            model="claude-sonnet-4-6",
            optional_params={"aws_region_name": "us-west-2"},
            litellm_params={},
        )
        == "https://aws-external-anthropic.us-west-2.api.aws/v1/messages"
    )


def test_claude_platform_ignores_standard_anthropic_base_url(monkeypatch):
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.example")
    monkeypatch.setenv("ANTHROPIC_API_BASE", "https://api.anthropic-api.example")

    config = BedrockClaudePlatformConfig()

    assert (
        config.get_complete_url(
            api_base=None,
            api_key=None,
            model="claude-sonnet-4-6",
            optional_params={"aws_region_name": "us-west-2"},
            litellm_params={},
        )
        == "https://aws-external-anthropic.us-west-2.api.aws/v1/messages"
    )


def test_claude_platform_uses_bedrock_subroute():
    import litellm
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    model, provider, _, _ = litellm.get_llm_provider(model="bedrock/claude_platform/claude-sonnet-4-6")

    assert provider == "bedrock"
    assert model == "claude_platform/claude-sonnet-4-6"
    assert BedrockModelInfo.get_bedrock_route(model) == "claude_platform"
    assert BedrockModelInfo.get_claude_platform_model(model) == "claude-sonnet-4-6"


def test_claude_platform_requires_workspace_header():
    from litellm import AuthenticationError
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    config = BedrockClaudePlatformConfig()

    with pytest.raises(AuthenticationError) as exc_info:
        config.validate_environment(
            api_key="fake-platform-key",
            headers={},
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hello"}],
            optional_params={},
            litellm_params={},
        )

    assert "workspace" in str(exc_info.value).lower()


def test_claude_platform_api_key_auth_sets_workspace_and_key_headers():
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    config = BedrockClaudePlatformConfig()
    headers = config.validate_environment(
        api_key="fake-platform-key",
        headers={"anthropic-beta": "skills-2025-10-02"},
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={"workspace_id": "wrkspc_test"},
        litellm_params={},
    )

    assert headers["x-api-key"] == "fake-platform-key"
    assert headers["anthropic-workspace-id"] == "wrkspc_test"
    assert headers["anthropic-beta"] == "skills-2025-10-02"


def test_claude_platform_chat_sends_the_binding_beta_when_thinking_carries_block_binding():
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    headers: Final = BedrockClaudePlatformConfig().validate_environment(
        api_key="fake-platform-key",
        headers={},
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={
            "workspace_id": "wrkspc_test",
            "thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}},
        },
        litellm_params={},
    )

    assert "thinking-binding-controls-2026-08-01" in headers["anthropic-beta"].split(",")


def test_claude_platform_does_not_use_standard_anthropic_api_key(monkeypatch):
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "standard-anthropic-key")

    config = BedrockClaudePlatformConfig()
    headers = config.validate_environment(
        api_key=None,
        headers={},
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={"workspace_id": "wrkspc_test"},
        litellm_params={},
    )

    assert "x-api-key" not in headers


def test_claude_platform_sigv4_signs_transformed_request_body():
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    config = BedrockClaudePlatformConfig()
    request_body = {
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 10,
    }

    with patch.object(
        config,
        "_sign_request",
        return_value=({"Authorization": "signed"}, json.dumps(request_body).encode()),
    ) as mock_sign_request:
        headers, signed_body = config.sign_request(
            headers={"anthropic-workspace-id": "wrkspc_test"},
            optional_params={"aws_region_name": "us-west-2"},
            request_data=request_body,
            api_base="https://aws-external-anthropic.us-west-2.api.aws/v1/messages",
            api_key=None,
            model="claude-sonnet-4-6",
        )

    assert signed_body == json.dumps(request_body).encode()
    assert headers["Authorization"] == "signed"
    mock_sign_request.assert_called_once()
    assert mock_sign_request.call_args.kwargs["service_name"] == "aws-external-anthropic"
    assert mock_sign_request.call_args.kwargs["request_data"] == request_body


def test_claude_platform_standard_anthropic_api_key_does_not_skip_sigv4(monkeypatch):
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "standard-anthropic-key")
    config = BedrockClaudePlatformConfig()
    request_body = {
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 10,
    }

    with patch.object(
        config,
        "_sign_request",
        return_value=({"Authorization": "signed"}, json.dumps(request_body).encode()),
    ) as mock_sign_request:
        headers, signed_body = config.sign_request(
            headers={"anthropic-workspace-id": "wrkspc_test"},
            optional_params={"aws_region_name": "us-west-2"},
            request_data=request_body,
            api_base="https://aws-external-anthropic.us-west-2.api.aws/v1/messages",
            api_key=None,
            model="claude-sonnet-4-6",
        )

    assert signed_body == json.dumps(request_body).encode()
    assert headers["Authorization"] == "signed"
    mock_sign_request.assert_called_once()


def test_claude_platform_strips_auth_params_from_request_body():
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    config = BedrockClaudePlatformConfig()
    optional_params = {
        "workspace_id": "wrkspc_test",
        "aws_region_name": "us-west-2",
        "max_tokens": 10,
    }

    request_body = config.transform_request(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request_body == EXPECTED_CHAT_BODY
    assert optional_params == {"workspace_id": "wrkspc_test", "aws_region_name": "us-west-2", "max_tokens": 10}


def test_claude_platform_strips_unsupported_context_management_param(caplog):
    import logging

    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    config = BedrockClaudePlatformConfig()
    optional_params = {
        "workspace_id": "wrkspc_test",
        "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
        "max_tokens": 10,
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        request_body = config.transform_request(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hello"}],
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

    assert "context_management" not in request_body
    assert request_body["max_tokens"] == 10
    assert "context_management" in optional_params
    assert any(
        "context_management" in record.message and record.levelno == logging.WARNING for record in caplog.records
    )


@pytest.mark.parametrize("override_in", ["litellm_params", "optional_params"])
def test_claude_platform_unsupported_override_allows_context_management(override_in):
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    config = BedrockClaudePlatformConfig()
    override = {"claude_platform_unsupported_params": []}
    context_management = {"edits": [{"type": "clear_tool_uses_20250919"}]}

    request_body = config.transform_request(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={
            "context_management": context_management,
            "max_tokens": 10,
            **(override if override_in == "optional_params" else {}),
        },
        litellm_params=override if override_in == "litellm_params" else {},
        headers={},
    )

    assert request_body == {
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "max_tokens": 10,
        "context_management": context_management,
    }


def test_claude_platform_unsupported_override_ignores_invalid_type():
    from litellm.llms.bedrock.claude_platform import common_utils
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    config = BedrockClaudePlatformConfig()
    with patch.object(common_utils.verbose_logger, "warning") as mock_warning:
        request_body = config.transform_request(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hello"}],
            optional_params={
                "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
                "max_tokens": 10,
            },
            litellm_params={"claude_platform_unsupported_params": "not_a_list"},
            headers={},
        )

    assert "context_management" not in request_body
    assert request_body["max_tokens"] == 10
    warned = [call.args[0] for call in mock_warning.call_args_list]
    assert any("claude_platform_unsupported_params" in message for message in warned)


def test_claude_platform_messages_override_keeps_beta_for_context_management():
    import litellm
    from litellm.types.utils import LlmProviders

    config = litellm.ProviderConfigManager.get_provider_anthropic_messages_config(
        model="claude_platform/claude-sonnet-4-6",
        provider=LlmProviders.BEDROCK,
    )
    assert config is not None

    headers, _ = config.validate_anthropic_messages_environment(
        api_key="fake-platform-key",
        headers={},
        model="claude_platform/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={
            "max_tokens": 10,
            "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
        },
        litellm_params={
            "workspace_id": "wrkspc_test",
            "claude_platform_unsupported_params": [],
        },
    )

    assert "context-management-2025-06-27" in headers.get("anthropic-beta", "")


def test_claude_platform_messages_unsupported_override_allows_context_management():
    import litellm
    from litellm.types.utils import LlmProviders

    config = litellm.ProviderConfigManager.get_provider_anthropic_messages_config(
        model="claude_platform/claude-sonnet-4-6",
        provider=LlmProviders.BEDROCK,
    )
    assert config is not None

    request_body = config.transform_anthropic_messages_request(
        model="claude_platform/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        anthropic_messages_optional_request_params={
            "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
            "max_tokens": 10,
        },
        litellm_params=GenericLiteLLMParams.model_validate({"claude_platform_unsupported_params": []}),
        headers={},
    )

    assert "context_management" in request_body
    assert request_body["max_tokens"] == 10


SIGV4_KWARGS: Final = {
    "aws_region_name": "us-west-2",
    "aws_access_key_id": "AKIATEST",
    "aws_secret_access_key": "test-secret",
    "aws_session_token": "test-token",
}
API_KEY_KWARGS: Final = {"api_key": "fake-platform-key", "aws_region_name": "us-west-2"}
EXPECTED_CHAT_BODY: Final = {
    "model": "claude-sonnet-4-6",
    "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
    "max_tokens": 10,
}
EXPECTED_NATIVE_BODY: Final = {
    "model": "claude-sonnet-4-6",
    "messages": [{"role": "user", "content": "hello"}],
    "max_tokens": 10,
    "stream": False,
}


def _assert_gateway_accepted(request: dict, auth_kwargs: dict) -> None:
    assert request["path"] == "/v1/messages"
    assert request["headers"]["anthropic-workspace-id"] == "wrkspc_test"
    if "api_key" in auth_kwargs:
        assert request["headers"]["x-api-key"] == auth_kwargs["api_key"]
        assert "Authorization" not in request["headers"]
    else:
        assert request["headers"]["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIATEST/")
        assert "/us-west-2/aws-external-anthropic/aws4_request" in request["headers"]["Authorization"]


@pytest.mark.parametrize("auth_kwargs", [API_KEY_KWARGS, SIGV4_KWARGS], ids=["api_key", "sigv4"])
@pytest.mark.parametrize("workspace_alias", WORKSPACE_ALIASES)
def test_chat_completion_claude_platform_sends_exact_body_through_strict_gateway(auth_kwargs, workspace_alias):
    import litellm

    requests: list[dict] = []

    response = litellm.completion(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=10,
        client=_sync_gateway_client(requests),
        **{workspace_alias: "wrkspc_test"},
        **auth_kwargs,
    )

    assert response.choices[0].message.content == "ok"
    assert len(requests) == 1, requests
    assert requests[0]["body"] == EXPECTED_CHAT_BODY
    _assert_gateway_accepted(requests[0], auth_kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_kwargs", [API_KEY_KWARGS, SIGV4_KWARGS], ids=["api_key", "sigv4"])
@pytest.mark.parametrize("workspace_alias", WORKSPACE_ALIASES)
async def test_anthropic_messages_claude_platform_sends_exact_body_through_strict_gateway(auth_kwargs, workspace_alias):
    import litellm

    requests: list[dict] = []

    response = await litellm.anthropic_messages(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=10,
        client=_async_gateway_client(requests),
        **{workspace_alias: "wrkspc_test"},
        **auth_kwargs,
    )

    assert response["content"][0]["text"] == "ok"
    assert len(requests) == 1, requests
    assert requests[0]["body"] == EXPECTED_NATIVE_BODY
    _assert_gateway_accepted(requests[0], auth_kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_base", "anthropic_base_url"),
    [("https://aws-external-anthropic.us-west-2.api.aws", None), (None, "https://api.deepseek.com/anthropic")],
    ids=["explicit_api_base", "anthropic_base_url_elsewhere"],
)
async def test_anthropic_messages_claude_platform_drops_another_models_unsigned_thought(
    monkeypatch, api_base, anthropic_base_url
):
    import litellm

    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    if anthropic_base_url is not None:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", anthropic_base_url)
    requests: Final[list[dict]] = []

    await litellm.anthropic_messages(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=[
            {"role": "user", "content": "Pick a number."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Gemini's plan", "signature": ""},
                    {"type": "text", "text": "Seven."},
                ],
            },
            {"role": "user", "content": "Double it."},
        ],
        max_tokens=10,
        api_base=api_base,
        client=_async_gateway_client(requests),
        workspace_id="wrkspc_test",
        **API_KEY_KWARGS,
    )

    assert [request["body"]["messages"][1]["content"] for request in requests] == [[{"type": "text", "text": "Seven."}]]


@pytest.mark.asyncio
async def test_anthropic_messages_claude_platform_workspace_and_region_lookups_leave_the_event_loop_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm

    monkeypatch.setenv("ANTHROPIC_AWS_WORKSPACE_ID", "wrkspc_test")
    monkeypatch.setenv("AWS_REGION_NAME", "us-west-2")
    vault: Final = host_in_loop_probing_vault(monkeypatch, "ANTHROPIC_AWS_WORKSPACE_ID", "AWS_REGION_NAME")
    sigv4_without_region: Final = {key: value for key, value in SIGV4_KWARGS.items() if key != "aws_region_name"}
    requests: list[dict] = []

    response = await litellm.anthropic_messages(
        model="bedrock/claude_platform/claude-sonnet-5-5",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=10,
        client=_async_gateway_client(requests),
        **sigv4_without_region,
    )

    assert vault.read.is_set()
    assert not vault.read_on_loop.is_set()
    assert response["content"][0]["text"] == "ok"
    _assert_gateway_accepted(requests[0], sigv4_without_region)


def test_chat_completion_claude_platform_drops_context_management_and_gateway_accepts():
    import litellm

    requests: list[dict] = []

    litellm.completion(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=10,
        workspace_id="wrkspc_test",
        context_management={"edits": [{"type": "clear_tool_uses_20250919"}]},
        client=_sync_gateway_client(requests),
        **API_KEY_KWARGS,
    )

    assert requests[0]["body"] == EXPECTED_CHAT_BODY


def test_chat_completion_claude_platform_override_kwarg_is_honoured_and_not_sent():
    import litellm

    requests: list[dict] = []
    context_management = {"edits": [{"type": "clear_tool_uses_20250919"}]}

    litellm.completion(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=10,
        workspace_id="wrkspc_test",
        context_management=context_management,
        claude_platform_unsupported_params=[],
        client=_sync_gateway_client(requests, respond=lambda url, headers, data: _anthropic_response(url)),
        **API_KEY_KWARGS,
    )

    assert requests[0]["body"] == {**EXPECTED_CHAT_BODY, "context_management": context_management}


@pytest.mark.parametrize(
    "nested",
    [
        {"aws_probe": 1},
        *({alias: "wrkspc_test"} for alias in WORKSPACE_ALIASES),
        {"aws_region_name": "us-west-2"},
        {"aws_role_name": None},
        {"claude_platform_unsupported_params": []},
    ],
    ids=["aws_param", *WORKSPACE_ALIASES, "same_region", "unset_role", "override_key"],
)
def test_chat_completion_claude_platform_drops_rejected_keys_nested_under_extra_body(
    nested: Mapping[str, object],
) -> None:
    import litellm

    requests: Final[list[dict[str, object]]] = []

    litellm.completion(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=10,
        workspace_id="wrkspc_test",
        extra_body={**nested, "top_k": 5},
        client=_sync_gateway_client(requests),
        **API_KEY_KWARGS,
    )

    assert requests[0]["body"] == {**EXPECTED_CHAT_BODY, "top_k": 5}
    assert requests[0]["headers"]["anthropic-workspace-id"] == "wrkspc_test"


WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
}


@pytest.mark.parametrize(
    ("top_level", "nested", "sent"),
    [
        (
            {"temperature": 0.5},
            {"temperature": 0.5, "claude_platform_unsupported_params": ["temperature"]},
            {"temperature": 0.5},
        ),
        (
            {"claude_platform_unsupported_params": ["max_tokens"]},
            {"max_tokens": 20, "claude_platform_unsupported_params": ["max_tokens"]},
            {"max_tokens": 20},
        ),
    ],
    ids=["extra_body_sends_the_param_itself", "same_override"],
)
def test_chat_completion_claude_platform_accepts_nested_override_that_changes_nothing(
    top_level: Mapping[str, object], nested: Mapping[str, object], sent: Mapping[str, object]
) -> None:
    import litellm

    requests: Final[list[dict[str, object]]] = []

    litellm.completion(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=10,
        workspace_id="wrkspc_test",
        extra_body=nested,
        client=_sync_gateway_client(requests),
        **top_level,
        **API_KEY_KWARGS,
    )

    assert requests[0]["body"] == {**EXPECTED_CHAT_BODY, **sent}


@pytest.mark.parametrize(
    ("top_level", "nested"),
    [
        *(({}, {alias: "wrkspc_other"}) for alias in WORKSPACE_ALIASES),
        ({}, {"aws_region_name": "eu-west-1"}),
        ({}, {"aws_role_name": "other-role"}),
        (
            {"context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}},
            {"claude_platform_unsupported_params": []},
        ),
        (
            {
                "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
                "claude_platform_unsupported_params": [],
            },
            {"claude_platform_unsupported_params": ["context_management"]},
        ),
        (
            {"tools": [WEATHER_TOOL], "drop_params": True},
            {"claude_platform_unsupported_params": ["tools"], "tools": [WEATHER_TOOL]},
        ),
        (
            {"drop_params": True},
            {"claude_platform_unsupported_params": ["max_tokens"], "max_tokens": 20},
        ),
        (
            {"claude_platform_unsupported_params": ["max_tokens"]},
            {"claude_platform_unsupported_params": [], "max_tokens": 20},
        ),
    ],
    ids=[
        *WORKSPACE_ALIASES,
        "region",
        "role",
        "override_keeps_param",
        "override_drops_param",
        "override_drops_guarded_param",
        "override_drops_capped_param",
        "override_keeps_cap",
    ],
)
def test_chat_completion_claude_platform_rejects_extra_body_settings_it_would_ignore(
    top_level: Mapping[str, object], nested: Mapping[str, object]
) -> None:
    import litellm

    requests: Final[list[dict[str, object]]] = []

    with pytest.raises(litellm.BadRequestError, match=f"{next(iter(nested))} inside 'extra_body'") as raised:
        litellm.completion(
            model="bedrock/claude_platform/claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=10,
            workspace_id="wrkspc_test",
            extra_body={**nested, "top_k": 5},
            client=_sync_gateway_client(requests, respond=lambda url, headers, data: _anthropic_response(url)),
            **top_level,
            **API_KEY_KWARGS,
        )

    assert raised.value.status_code == 400
    assert requests == []


@pytest.mark.parametrize("override", [None, ["context_management"], []], ids=["default", "listed", "empty"])
def test_chat_completion_claude_platform_passes_context_management_nested_under_extra_body_through(
    override: list[str] | None,
) -> None:
    import litellm

    requests: Final[list[dict[str, object]]] = []
    context_management: Final = {"edits": [{"type": "clear_tool_uses_20250919"}]}

    litellm.completion(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=10,
        workspace_id="wrkspc_test",
        extra_body={"context_management": context_management, "aws_probe": 1},
        client=_sync_gateway_client(requests, respond=lambda url, headers, data: _anthropic_response(url)),
        **({} if override is None else {"claude_platform_unsupported_params": override}),
        **API_KEY_KWARGS,
    )

    assert requests[0]["body"] == {**EXPECTED_CHAT_BODY, "context_management": context_management}


@pytest.mark.parametrize("malformed", ["not-an-object", ["context_management"]], ids=["string", "list"])
def test_chat_completion_claude_platform_rejects_non_object_extra_body_with_a_400(malformed: object) -> None:
    import litellm

    requests: Final[list[dict[str, object]]] = []

    with pytest.raises(litellm.BadRequestError, match="Invalid type for 'extra_body': expected an object") as raised:
        litellm.completion(
            model="bedrock/claude_platform/claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=10,
            workspace_id="wrkspc_test",
            extra_body=malformed,
            client=_sync_gateway_client(requests),
            **API_KEY_KWARGS,
        )

    assert raised.value.status_code == 400
    assert requests == []


_RISK_ANSWER: Final = {"tier": 2, "summary": "ok"}
_JSON_SCHEMA_STREAM_KWARGS: Final = {
    "model": "bedrock/claude_platform/claude-scripted-9",
    "messages": [{"role": "user", "content": "hello"}],
    "max_tokens": 10,
    "workspace_id": "wrkspc_test",
    "stream": True,
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "Risk",
            "schema": {
                "type": "object",
                "properties": {"tier": {"type": "integer"}, "summary": {"type": "string"}},
                "required": ["tier", "summary"],
                "additionalProperties": False,
            },
        },
    },
    **API_KEY_KWARGS,
}


def _wrapped_json_tool_stream(url: str, headers: Mapping[str, str], data: bytes) -> httpx.Response:
    wrapper: Final = json.dumps({"$PARAMETER_NAME": _RISK_ANSWER})
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-scripted-9",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "toolu_test", "name": "json_tool_call", "input": {}},
        },
        *(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": wrapper[start : start + 20]},
            }
            for start in range(0, len(wrapper), 20)
        ),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    )
    return httpx.Response(
        status_code=200,
        headers={"content-type": "text/event-stream"},
        content="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode(),
        request=httpx.Request("POST", url),
    )


def _streamed_answer(chunks: tuple) -> dict:
    deltas: Final = tuple(chunk.choices[0].delta for chunk in chunks)
    return {
        "content": json.loads("".join(delta.content or "" for delta in deltas)),
        "tool_call_deltas": sum(1 for delta in deltas if delta.tool_calls),
        "finish_reasons": tuple(chunk.choices[0].finish_reason for chunk in chunks if chunk.choices[0].finish_reason),
    }


_BARE_STREAMED_ANSWER: Final = {"content": _RISK_ANSWER, "tool_call_deltas": 0, "finish_reasons": ("stop",)}


def test_chat_completion_claude_platform_streams_a_wrapped_json_schema_answer_as_the_bare_object():
    import litellm

    chunks: Final = tuple(
        litellm.completion(
            **_JSON_SCHEMA_STREAM_KWARGS,
            client=_sync_gateway_client([], respond=_wrapped_json_tool_stream),
        )
    )

    assert _streamed_answer(chunks) == _BARE_STREAMED_ANSWER


@pytest.mark.asyncio
async def test_async_chat_completion_claude_platform_streams_a_wrapped_json_schema_answer_as_the_bare_object():
    import litellm

    stream: Final = await litellm.acompletion(
        **_JSON_SCHEMA_STREAM_KWARGS,
        client=_async_gateway_client([], respond=_wrapped_json_tool_stream),
    )
    chunks: Final = tuple([chunk async for chunk in stream])

    assert _streamed_answer(chunks) == _BARE_STREAMED_ANSWER


def test_fake_claude_platform_gateway_rejects_leaked_internal_fields():
    leaked = json.dumps({**EXPECTED_NATIVE_BODY, "workspace_id": "wrkspc_test", "aws_region_name": "us-west-2"})
    response = _fake_claude_platform_gateway(
        url="https://aws-external-anthropic.us-west-2.api.aws/v1/messages",
        headers={"anthropic-workspace-id": "wrkspc_test", "x-api-key": "k"},
        data=leaked,
    )
    assert response.status_code == 400
    assert response.json()["error"]["message"] == (
        "workspace_id: Extra inputs are not permitted; aws_region_name: Extra inputs are not permitted"
    )


def test_sigv4_no_duplicate_content_type_when_caller_sets_lowercase():
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    llm = BaseAWSLLM()
    mock_credentials = Credentials("key", "secret", "token")
    mock_sigv4 = MagicMock()
    captured: list[dict] = []

    def fake_aws_request(method, url, data, headers):
        captured.append(dict(headers))
        req = MagicMock()
        req.headers = {"Authorization": "AWS4-HMAC-SHA256 Credential=test"}
        req.body = data.encode() if isinstance(data, str) else data
        return req

    with (
        patch("botocore.auth.SigV4Auth", return_value=mock_sigv4),
        patch("botocore.awsrequest.AWSRequest", side_effect=fake_aws_request),
        patch.object(llm, "get_credentials", return_value=mock_credentials),
        patch.object(llm, "_get_aws_region_name", return_value="us-east-1"),
    ):
        llm._sign_request(
            service_name="aws-external-anthropic",
            headers={"content-type": "application/json"},
            optional_params={"aws_region_name": "us-east-1"},
            request_data={
                "model": "claude-sonnet-4-6",
                "messages": [],
                "max_tokens": 10,
            },
            api_base="https://aws-external-anthropic.us-east-1.api.aws/v1/messages",
        )

    signed = captured[0]
    ct_keys = [k for k in signed if k.lower() == "content-type"]
    assert ct_keys == ["content-type"], (
        f"Expected exactly one 'content-type' key, got {ct_keys}. "
        "Duplicate keys produce 'application/json, application/json' in the "
        "SigV4 canonical string and cause a 401."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "thread",
    ({"type": "create"}, {"type": "continue", "previous_message_id": "msg_01previous"}),
    ids=("create", "continue"),
)
async def test_anthropic_messages_bedrock_claude_platform_forwards_a_message_thread(thread: dict[str, str]) -> None:
    import litellm

    requests: list[dict] = []

    await litellm.anthropic_messages(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "what did I just say"}],
        max_tokens=10,
        api_base="https://aws-external-anthropic.us-west-2.api.aws",
        api_key="fake-platform-key",
        workspace_id="wrkspc_test",
        thread=dict(thread),
        client=_async_gateway_client(requests, lambda url, headers, data: _anthropic_response(url)),
    )

    assert len(requests) == 1
    assert requests[0]["body"]["thread"] == thread
    assert requests[0]["headers"]["anthropic-beta"] == "message-threads-2026-08-12"


CLAUDE_PLATFORM_COUNT_ENV: Final = (
    "ANTHROPIC_AWS_API_KEY",
    "ANTHROPIC_AWS_BASE_URL",
    "ANTHROPIC_AWS_API_BASE",
    "ANTHROPIC_AWS_WORKSPACE_ID",
    "ANTHROPIC_WORKSPACE_ID",
    "AWS_BEARER_TOKEN_BEDROCK",
)


class ClaudePlatformCountBody(BaseModel):
    """count_tokens fields per https://docs.anthropic.com/en/api/messages-count-tokens (2026-12) minus
    context_management, which inference drops for this provider unless the deployment allows it"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    messages: list[dict]
    system: str | list[dict] | None = None
    tools: list[dict] | None = None
    tool_choice: dict | None = None
    thinking: dict | None = None


BEDROCK_BEARER_TOKEN: Final = "fake-bedrock-bearer-token"


def _sigv4_signature_holds(url: str, headers: Mapping[str, str], data: bytes) -> bool:
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    fields: Final = dict(
        part.strip().split("=", 1) for part in headers["Authorization"].removeprefix("AWS4-HMAC-SHA256 ").split(",")
    )
    _, _, region, service, _ = fields["Credential"].split("/")
    signed: Final = AWSRequest(
        method="POST", url=url, data=data, headers={name: headers[name] for name in fields["SignedHeaders"].split(";")}
    )
    signed.context["timestamp"] = headers["X-Amz-Date"]
    signer: Final = SigV4Auth(
        Credentials(
            SIGV4_KWARGS["aws_access_key_id"], SIGV4_KWARGS["aws_secret_access_key"], SIGV4_KWARGS["aws_session_token"]
        ),
        service,
        region,
    )
    return fields["Signature"] == signer.signature(signer.string_to_sign(signed, signer.canonical_request(signed)), signed)


def _authenticated(url: str, headers: Mapping[str, str], data: bytes) -> bool:
    authorization: Final = headers.get("Authorization", "")
    if "x-api-key" in headers or authorization == f"Bearer {BEDROCK_BEARER_TOKEN}":
        return True
    return authorization.startswith("AWS4-HMAC-SHA256 ") and _sigv4_signature_holds(url, headers, data)


def _fake_claude_platform_count_gateway(url: str, headers: Mapping[str, str], data: bytes) -> httpx.Response:
    if httpx.URL(url).path != "/v1/messages/count_tokens":
        return _gateway_reject(url, f"no count route at {url}")
    if "anthropic-workspace-id" not in headers:
        return _gateway_reject(url, "missing anthropic-workspace-id header")
    if not _authenticated(url, headers, data):
        return _gateway_reject(url, "missing x-api-key, the Bedrock bearer token, or a valid SigV4 signature")
    try:
        ClaudePlatformCountBody.model_validate_json(data or "{}")
    except ValidationError as exc:
        return _gateway_reject(url, "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))
    return httpx.Response(status_code=200, json={"input_tokens": 12}, request=httpx.Request("POST", url))


@pytest.fixture
def claude_platform_count_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in CLAUDE_PLATFORM_COUNT_ENV:
        monkeypatch.delenv(name, raising=False)


async def _count_on_claude_platform(
    params: Mapping[str, object],
    respond: GatewayResponder = _fake_claude_platform_count_gateway,
    context_management: object = None,
    model_to_use: str = "claude_platform/claude-sonnet-4-6",
    messages: list[dict] | None = None,
    tools: list[dict] | None = None,
    messages_format: str = "anthropic",
):
    from litellm.llms.anthropic.count_tokens import handler as anthropic_count_tokens_handler
    from litellm.types.utils import CountContextManagement, LlmProviders
    from litellm.utils import ProviderConfigManager

    requests: list[dict] = []
    counter: Final = ProviderConfigManager.get_provider_token_counter(
        model="bedrock/claude_platform/claude-sonnet-4-6", provider=LlmProviders.BEDROCK
    )
    assert counter is not None
    with patch.object(
        anthropic_count_tokens_handler, "get_async_httpx_client", return_value=_async_gateway_client(requests, respond)
    ):
        result: Final = await counter.count_tokens(
            model_to_use=model_to_use,
            messages=messages or [{"role": "user", "content": "hello"}],
            contents=None,
            deployment={"litellm_params": {"model": "bedrock/claude_platform/claude-sonnet-4-6", **params}},
            request_model="claude-platform",
            tools=tools,
            messages_format=messages_format,
            context_management=(
                None
                if context_management is None
                else CountContextManagement(spec=context_management, drop_invalid_edits=False)
            ),
        )
    assert result is not None
    return result, requests


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
@pytest.mark.parametrize("auth_kwargs", [API_KEY_KWARGS, SIGV4_KWARGS], ids=["api_key", "sigv4"])
@pytest.mark.parametrize("workspace_alias", WORKSPACE_ALIASES)
async def test_claude_platform_counts_tokens_where_inference_sends_the_request(auth_kwargs, workspace_alias):
    result, requests = await _count_on_claude_platform({workspace_alias: "wrkspc_test", **auth_kwargs})

    assert (result.error, result.total_tokens) == (False, 12)
    assert len(requests) == 1, requests
    assert requests[0]["body"] == {"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hello"}]}
    assert requests[0]["headers"]["anthropic-workspace-id"] == "wrkspc_test"
    if "api_key" in auth_kwargs:
        assert requests[0]["headers"]["x-api-key"] == auth_kwargs["api_key"]
        assert "Authorization" not in requests[0]["headers"]
    else:
        assert requests[0]["headers"]["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIATEST/")
        assert "/us-west-2/aws-external-anthropic/aws4_request" in requests[0]["headers"]["Authorization"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
@pytest.mark.parametrize(
    ("params", "env"),
    [
        ({"api_base": "https://claude-platform.example.test"}, {}),
        ({}, {"ANTHROPIC_AWS_BASE_URL": "https://claude-platform.example.test"}),
        ({}, {"ANTHROPIC_AWS_API_BASE": "https://claude-platform.example.test/v1"}),
    ],
    ids=["api_base", "ANTHROPIC_AWS_BASE_URL", "ANTHROPIC_AWS_API_BASE"],
)
async def test_claude_platform_count_goes_to_the_base_url_inference_uses(monkeypatch, params, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    hosts: list[str] = []

    def record_host(url: str, headers: Mapping[str, str], data: bytes) -> httpx.Response:
        hosts.append(httpx.URL(url).host)
        return _fake_claude_platform_count_gateway(url, headers, data)

    result, _ = await _count_on_claude_platform({"workspace_id": "wrkspc_test", **SIGV4_KWARGS, **params}, record_host)

    assert (result.error, result.total_tokens) == (False, 12)
    assert hosts == ["claude-platform.example.test"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
async def test_claude_platform_count_signs_in_the_region_its_host_names():
    result, requests = await _count_on_claude_platform(
        {"workspace_id": "wrkspc_test", **SIGV4_KWARGS, "api_base": "https://aws-external-anthropic.eu-central-1.api.aws"}
    )

    assert (result.error, result.total_tokens) == (False, 12)
    assert "/eu-central-1/aws-external-anthropic/aws4_request" in requests[0]["headers"]["Authorization"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
async def test_claude_platform_count_without_a_key_sends_the_bedrock_bearer_token(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", BEDROCK_BEARER_TOKEN)

    result, requests = await _count_on_claude_platform({"workspace_id": "wrkspc_test", "aws_region_name": "us-west-2"})

    assert (result.error, result.total_tokens) == (False, 12)
    assert requests[0]["headers"]["Authorization"] == f"Bearer {BEDROCK_BEARER_TOKEN}"
    assert "x-api-key" not in requests[0]["headers"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
async def test_claude_platform_count_sends_the_anthropic_aws_api_key_unsigned(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AWS_API_KEY", "fake-platform-env-key")

    result, requests = await _count_on_claude_platform({"workspace_id": "wrkspc_test", **SIGV4_KWARGS})

    assert (result.error, result.total_tokens) == (False, 12)
    assert requests[0]["headers"]["x-api-key"] == "fake-platform-env-key"
    assert "Authorization" not in requests[0]["headers"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
@pytest.mark.parametrize(
    ("params", "sends_context_management"),
    [({}, False), ({"claude_platform_unsupported_params": []}, True)],
    ids=["dropped_by_default", "kept_when_the_deployment_allows_it"],
)
async def test_claude_platform_count_sends_context_management_only_when_inference_does(
    params, sends_context_management
):
    result, requests = await _count_on_claude_platform(
        {"workspace_id": "wrkspc_test", **SIGV4_KWARGS, **params},
        lambda url, headers, data: httpx.Response(200, json={"input_tokens": 12}, request=httpx.Request("POST", url)),
        context_management={"edits": [{"type": "clear_tool_uses_20250919"}]},
    )

    assert result.error is False
    assert ("context_management" in requests[0]["body"]) is sends_context_management
    assert ("context-management" in requests[0]["headers"]["anthropic-beta"]) is sends_context_management


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
async def test_claude_platform_count_without_a_workspace_is_a_401_before_any_request():
    result, requests = await _count_on_claude_platform(dict(SIGV4_KWARGS))

    assert (result.error, result.status_code, requests) == (True, 401, [])
    assert result.error_message is not None and "ANTHROPIC_AWS_WORKSPACE_ID" in result.error_message


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
@pytest.mark.parametrize(
    "model_to_use",
    ["claude_platform/claude-opus-5-6", "bedrock/claude_platform/claude-opus-5-6"],
    ids=["route_prefix", "provider_and_route_prefix"],
)
async def test_claude_platform_count_sends_the_bare_model_id_however_the_count_model_is_spelled(model_to_use):
    result, requests = await _count_on_claude_platform(
        {"workspace_id": "wrkspc_test", **SIGV4_KWARGS}, model_to_use=model_to_use
    )

    assert (result.error, result.total_tokens) == (False, 12)
    assert requests[0]["body"]["model"] == "claude-opus-5-6"


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
async def test_claude_platform_count_without_aws_credentials_is_a_401_before_any_request(monkeypatch, tmp_path):
    credentials_file: Final = tmp_path / "aws-credentials"
    credentials_file.write_text("")
    for name in tuple(name for name in os.environ if name.startswith("AWS_")):
        monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(credentials_file))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")

    result, requests = await _count_on_claude_platform({"workspace_id": "wrkspc_test", "aws_region_name": "us-west-2"})

    assert (result.error, result.status_code, requests) == (True, 401, [])
    assert result.error_message is not None and "No usable AWS credentials" in result.error_message


def test_chat_completion_claude_platform_signs_in_the_region_its_host_names():
    import litellm

    requests: list[dict] = []

    litellm.completion(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=10,
        client=_sync_gateway_client(requests),
        api_base="https://aws-external-anthropic.eu-central-1.api.aws",
        workspace_id="wrkspc_test",
        **SIGV4_KWARGS,
    )

    assert len(requests) == 1, requests
    assert "/eu-central-1/aws-external-anthropic/aws4_request" in requests[0]["headers"]["Authorization"]


_STRICT_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city",
        "strict": True,
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
@pytest.mark.parametrize(
    ("chat_messages", "tools"),
    [
        pytest.param(
            [
                {"role": "user", "content": "What is the weather in Lyon?"},
                {"role": "assistant", "content": "Let me check."},
                {"role": "system", "content": "Answer in one sentence."},
                {"role": "user", "content": "Go ahead."},
            ],
            [_STRICT_WEATHER_TOOL],
            id="system-between-turns-with-strict-tool",
        ),
        pytest.param(
            [
                {"role": "user", "content": "What is the weather in Lyon?"},
                {"role": "assistant", "content": "Let me check."},
                {"role": "system", "content": "Answer in one sentence."},
                {"role": "user", "content": "Go ahead."},
            ],
            None,
            id="system-between-turns-without-tools",
        ),
        pytest.param(
            [
                {"role": "user", "content": "What is the weather in Lyon?"},
                {"role": "assistant", "content": "Let me check."},
                {"role": "user", "content": "Go ahead."},
                {"role": "system", "content": "Answer in one sentence."},
            ],
            None,
            id="system-last-without-tools",
        ),
        pytest.param(
            [
                {"role": "developer", "content": "Answer in one sentence."},
                {"role": "user", "content": "What is the weather in Lyon?"},
            ],
            None,
            id="developer-message-without-tools",
        ),
        pytest.param(
            [
                {"role": "developer", "content": "Answer in one sentence."},
                {"role": "user", "content": "What is the weather in Lyon?"},
            ],
            [_STRICT_WEATHER_TOOL],
            id="developer-message-with-strict-tool",
        ),
        pytest.param(
            [
                {"role": "user", "content": "What is the weather in Lyon?"},
                {"role": "user", "content": "Answer in one sentence."},
            ],
            None,
            id="two-user-messages-in-a-row",
        ),
    ],
)
async def test_claude_platform_chat_format_count_sends_the_messages_and_tools_chat_sends(
    chat_messages: list[dict], tools: list[dict] | None
):
    import litellm

    chat_requests: list[dict] = []
    litellm.completion(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=chat_messages,
        **({"tools": tools} if tools else {}),
        max_tokens=10,
        client=_sync_gateway_client(chat_requests, lambda url, headers, data: _anthropic_response(url)),
        workspace_id="wrkspc_test",
        **SIGV4_KWARGS,
    )

    result, count_requests = await _count_on_claude_platform(
        {"workspace_id": "wrkspc_test", **SIGV4_KWARGS},
        lambda url, headers, data: httpx.Response(200, json={"input_tokens": 12}, request=httpx.Request("POST", url)),
        messages=chat_messages,
        tools=tools,
        messages_format="openai",
    )

    assert result.error is False
    chat_body: Final = chat_requests[0]["body"]
    count_body: Final = count_requests[0]["body"]
    assert count_body["messages"] == chat_body["messages"]
    assert count_body.get("system") == chat_body.get("system")
    assert count_body.get("tools") == chat_body.get("tools")


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
async def test_claude_platform_chat_format_count_drops_what_chat_drops_under_the_deployments_drop_params():
    import litellm

    cached_turns: Final = [
        {"role": role, "content": [{"type": "text", "text": f"Turn {index}", "cache_control": {"type": "ephemeral"}}]}
        for index, role in enumerate(("user", "assistant", "user", "assistant", "user"))
    ]
    deployment: Final = {"workspace_id": "wrkspc_test", "drop_params": True, **SIGV4_KWARGS}
    chat_requests: list[dict] = []
    litellm.completion(
        model="bedrock/claude_platform/claude-sonnet-4-6",
        messages=cached_turns,
        max_tokens=10,
        client=_sync_gateway_client(chat_requests, lambda url, headers, data: _anthropic_response(url)),
        **deployment,
    )

    result, count_requests = await _count_on_claude_platform(
        deployment,
        lambda url, headers, data: httpx.Response(200, json={"input_tokens": 12}, request=httpx.Request("POST", url)),
        messages=cached_turns,
        messages_format="openai",
    )

    assert result.error is False
    assert count_requests[0]["body"]["messages"] == chat_requests[0]["body"]["messages"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
async def test_claude_platform_chat_format_count_of_a_developer_message_without_content_is_a_400():
    result, count_requests = await _count_on_claude_platform(
        {"workspace_id": "wrkspc_test", **SIGV4_KWARGS},
        messages=[{"role": "developer"}, {"role": "user", "content": "What is the weather in Lyon?"}],
        messages_format="openai",
    )

    assert (result.error, result.status_code, count_requests) == (True, 400, [])


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
async def test_claude_platform_count_keeps_a_region_written_in_the_model_id_as_inference_does():
    result, requests = await _count_on_claude_platform(
        {"workspace_id": "wrkspc_test", **SIGV4_KWARGS},
        lambda url, headers, data: httpx.Response(200, json={"input_tokens": 12}, request=httpx.Request("POST", url)),
        model_to_use="us-west-2/claude_platform/claude-sonnet-4-6",
    )

    assert result.error is False
    assert requests[0]["body"]["model"] == "us-west-2/claude-sonnet-4-6"


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
async def test_claude_platform_count_rejection_keeps_its_status_and_message():
    result, requests = await _count_on_claude_platform(
        {"workspace_id": "wrkspc_test", **SIGV4_KWARGS},
        lambda url, headers, data: _gateway_reject(url, "messages.0.content: Field required"),
    )

    assert (result.error, result.status_code, len(requests)) == (True, 400, 1)
    assert result.error_message is not None and "messages.0.content: Field required" in result.error_message


@pytest.mark.asyncio
@pytest.mark.usefixtures("claude_platform_count_env")
async def test_sdk_acount_tokens_counts_a_claude_platform_model_on_claude_platform(monkeypatch):
    import litellm
    from litellm.llms.anthropic.count_tokens import handler as anthropic_count_tokens_handler

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", SIGV4_KWARGS["aws_access_key_id"])
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SIGV4_KWARGS["aws_secret_access_key"])
    monkeypatch.setenv("AWS_SESSION_TOKEN", SIGV4_KWARGS["aws_session_token"])
    monkeypatch.setenv("AWS_REGION_NAME", SIGV4_KWARGS["aws_region_name"])
    monkeypatch.setenv("ANTHROPIC_AWS_WORKSPACE_ID", "wrkspc_test")
    requests: list[dict] = []

    with patch.object(
        anthropic_count_tokens_handler,
        "get_async_httpx_client",
        return_value=_async_gateway_client(requests, _fake_claude_platform_count_gateway),
    ):
        result: Final = await litellm.acount_tokens(
            model="bedrock/claude_platform/claude-sonnet-4-6", messages=[{"role": "user", "content": "hello"}]
        )

    assert (result.total_tokens, result.tokenizer_type, len(requests)) == (12, "anthropic_api", 1)
    assert requests[0]["body"]["model"] == "claude-sonnet-4-6"
