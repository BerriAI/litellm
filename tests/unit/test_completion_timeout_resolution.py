"""Unit tests for litellm.litellm_core_utils.completion_timeout.CompletionTimeout."""

import json
import os
import sys
from collections.abc import Mapping
from typing import Final, Literal

import httpx
import pytest
from openai import Timeout as SDKTimeout

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

import litellm
from google.oauth2.credentials import Credentials
from litellm.constants import (
    ANTHROPIC_RESUMPTION_CLIENT_TIMEOUT_MARGIN_SECONDS,
    COMPLETION_HTTP_FALLBACK_SECONDS,
    DEFAULT_A2A_AGENT_TIMEOUT,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
)
from litellm.litellm_core_utils.completion_timeout import CompletionTimeout, StreamKind
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.custom_llm import CustomLLM
from litellm.main import _completion_supports_httpx_timeout, vertex_partner_models_chat_completion
from litellm.utils import supports_httpx_timeout


def test_explicit_timeout_wins():
    assert (
        CompletionTimeout.resolve(
            12.5,
            {"timeout": 99.0, "request_timeout": 88.0},
            "openai",
            global_timeout=None,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.NOT_STREAMED,
        )
        == 12.5
    )


def test_kwargs_timeout_when_param_none():
    assert (
        CompletionTimeout.resolve(
            None,
            {"timeout": 21.0},
            "azure_ai",
            global_timeout=None,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.NOT_STREAMED,
        )
        == 21.0
    )


def test_request_timeout_alias_in_kwargs():
    assert (
        CompletionTimeout.resolve(
            None,
            {"request_timeout": 33.0},
            "bedrock",
            global_timeout=None,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.NOT_STREAMED,
        )
        == 33.0
    )


def test_global_timeout_from_litellm_settings():
    assert (
        CompletionTimeout.resolve(
            None,
            {},
            "vertex_ai",
            global_timeout=360.0,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.NOT_STREAMED,
        )
        == 360.0
    )


def test_explicit_global_timeout_6000_is_preserved():
    """The caller passes the explicitly-configured value (or None); an explicit
    6000 must be honored, not silently coerced to 600."""
    assert (
        CompletionTimeout.resolve(
            None,
            {},
            "openai",
            global_timeout=6000.0,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.NOT_STREAMED,
        )
        == 6000.0
    )


def test_explicit_request_timeout_6000_preserved():
    """Explicit deployment/request timeout must not be truncated by the package sentinel."""
    assert (
        CompletionTimeout.resolve(
            None,
            {"request_timeout": 6000.0},
            "openai",
            global_timeout=None,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.NOT_STREAMED,
        )
        == 6000.0
    )


def test_explicit_model_timeout_6000_preserved():
    assert (
        CompletionTimeout.resolve(
            6000.0,
            {"timeout": 1.0, "request_timeout": 2.0},
            "openai",
            global_timeout=None,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.NOT_STREAMED,
        )
        == 6000.0
    )


def test_fallback_600_when_no_global_timeout():
    assert (
        CompletionTimeout.resolve(
            None,
            {},
            "azure_ai",
            global_timeout=None,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.NOT_STREAMED,
        )
        == 600.0
    )


@pytest.mark.parametrize("stream_kind", (StreamKind.NOT_STREAMED, StreamKind.LIVE, StreamKind.FAKED))
def test_a2a_agent_called_as_a_model_gets_the_agent_timeout_when_none_is_configured(stream_kind: StreamKind) -> None:
    assert (
        CompletionTimeout.resolve(
            None,
            {},
            "a2a",
            global_timeout=None,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=stream_kind,
        )
        == DEFAULT_A2A_AGENT_TIMEOUT
    )


@pytest.mark.parametrize(
    "model_timeout, kwargs, global_timeout, expected",
    (
        (5.0, {}, None, 5.0),
        (None, {"timeout": 7.0}, None, 7.0),
        (None, {"request_timeout": 9.0}, None, 9.0),
        (None, {}, 11.0, 11.0),
    ),
    ids=("model", "request", "request_alias", "global"),
)
def test_a2a_agent_called_as_a_model_keeps_a_configured_timeout(
    model_timeout: float | None, kwargs: dict[str, float], global_timeout: float | None, expected: float
) -> None:
    assert (
        CompletionTimeout.resolve(
            model_timeout,
            kwargs,
            "a2a",
            global_timeout=global_timeout,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.LIVE,
        )
        == expected
    )


def test_a2a_agent_default_below_the_fallback_bounds_every_phase_of_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.litellm_core_utils.completion_timeout.DEFAULT_A2A_AGENT_TIMEOUT", 20.0)
    assert CompletionTimeout.resolve(
        None,
        {},
        "a2a",
        global_timeout=None,
        supports_httpx_timeout=_completion_supports_httpx_timeout,
        stream_kind=StreamKind.LIVE,
        transport=True,
    ) == httpx.Timeout(20.0)


@pytest.mark.parametrize(
    "kwargs, stream_kind, expected",
    (
        ({"timeout": 1200.0}, StreamKind.NOT_STREAMED, 1200.0),
        ({"stream_timeout": 1200.0}, StreamKind.LIVE, 1200.0),
        (
            {"stream_timeout": httpx.Timeout(30.0)},
            StreamKind.FAKED,
            httpx.Timeout(COMPLETION_HTTP_FALLBACK_SECONDS, read=DEFAULT_A2A_AGENT_TIMEOUT),
        ),
        (
            {"stream_timeout": 900.0},
            StreamKind.FAKED,
            httpx.Timeout(900.0, read=max(900.0, DEFAULT_A2A_AGENT_TIMEOUT)),
        ),
    ),
    ids=("request_above_fallback", "live_stream_above_fallback", "faked_stream_object", "faked_stream_number"),
)
def test_a2a_agent_called_as_a_model_connects_writes_and_pools_within_the_limits_any_provider_gets(
    kwargs: dict[str, float | httpx.Timeout], stream_kind: StreamKind, expected: float | httpx.Timeout
) -> None:
    def transport_timeout(custom_llm_provider: str) -> float | httpx.Timeout:
        return CompletionTimeout.resolve(
            None,
            kwargs,
            custom_llm_provider,
            global_timeout=None,
            supports_httpx_timeout=_completion_supports_httpx_timeout,
            stream_kind=stream_kind,
            transport=True,
        )

    any_provider_limits: Final = httpx.Timeout(transport_timeout("groq"))
    a2a_limits: Final = httpx.Timeout(transport_timeout("a2a"))
    assert (transport_timeout("a2a"), a2a_limits.connect, a2a_limits.write, a2a_limits.pool) == (
        expected,
        any_provider_limits.connect,
        any_provider_limits.write,
        any_provider_limits.pool,
    )


def test_a2a_chat_completion_stream_waits_the_agent_timeout_only_between_reads_when_none_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "request_timeout", DEFAULT_REQUEST_TIMEOUT_SECONDS)
    monkeypatch.setattr(litellm, "request_timeout_explicitly_set", False)
    request_timeouts: Final[list[object]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        request_timeouts.append(request.extensions["timeout"])
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b'data: {"jsonrpc": "2.0", "id": "1", "result": {"kind": "status-update", "taskId": "t", '
            b'"contextId": "c", "status": {"state": "completed"}, "final": true}}\n\n',
        )

    stream: Final = litellm.completion(
        model="a2a/slow-agent",
        api_base="http://slow-agent.invalid/",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer))),
    )
    list(stream)
    assert request_timeouts == [
        {
            "connect": COMPLETION_HTTP_FALLBACK_SECONDS,
            "read": DEFAULT_A2A_AGENT_TIMEOUT,
            "write": COMPLETION_HTTP_FALLBACK_SECONDS,
            "pool": COMPLETION_HTTP_FALLBACK_SECONDS,
        }
    ]


@pytest.mark.asyncio
async def test_a2a_chat_completion_stream_that_fails_reports_its_timeout_as_a_number_when_none_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "request_timeout", DEFAULT_REQUEST_TIMEOUT_SECONDS)
    monkeypatch.setattr(litellm, "request_timeout_explicitly_set", False)
    logged_timeouts: Final[list[object]] = []

    class TimeoutLogger(CustomLogger):
        def log_pre_api_call(self, model: str, messages: object, kwargs: dict[str, dict[str, object]]) -> None:
            logged_timeouts.append(kwargs["litellm_params"]["timeout"])

    monkeypatch.setattr(litellm, "callbacks", [TimeoutLogger()])

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("agent host is down", request=request)

    with pytest.raises(litellm.APIConnectionError) as raised:
        await litellm.acompletion(
            model="a2a/slow-agent",
            api_base="http://slow-agent.invalid/",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            client=AsyncHTTPHandler(transport=httpx.MockTransport(refuse)),
        )

    assert (logged_timeouts, getattr(raised.value, "timeout")) == (
        [DEFAULT_A2A_AGENT_TIMEOUT],
        DEFAULT_A2A_AGENT_TIMEOUT,
    )


def test_httpx_timeout_coerced_for_provider_without_httpx_timeout_support():
    t = httpx.Timeout(50.0, connect=2.0)
    out = CompletionTimeout.resolve(
        t,
        {},
        "azure_ai",
        global_timeout=None,
        supports_httpx_timeout=supports_httpx_timeout,
        stream_kind=StreamKind.NOT_STREAMED,
    )
    assert out == 50.0
    assert not isinstance(out, httpx.Timeout)


def test_httpx_timeout_preserved_for_openai():
    t = httpx.Timeout(40.0, connect=5.0)
    out = CompletionTimeout.resolve(
        t,
        {},
        "openai",
        global_timeout=None,
        supports_httpx_timeout=supports_httpx_timeout,
        stream_kind=StreamKind.NOT_STREAMED,
    )
    assert out is t
    assert isinstance(out, httpx.Timeout)


@pytest.mark.parametrize("source", ("model", "timeout", "request_timeout"))
def test_sdk_timeout_preserves_components_for_httpx_providers(
    source: Literal["model", "timeout", "request_timeout"],
) -> None:
    timeout: Final = SDKTimeout(connect=2.0, read=None, write=5.0, pool=7.0)
    resolved: Final = CompletionTimeout.resolve(
        timeout if source == "model" else None,
        {} if source == "model" else {source: timeout},
        "openai",
        global_timeout=None,
        supports_httpx_timeout=supports_httpx_timeout,
        stream_kind=StreamKind.NOT_STREAMED,
    )
    assert isinstance(resolved, httpx.Timeout)
    assert resolved.as_dict() == timeout.as_dict()


@pytest.mark.parametrize("read_timeout, expected", ((23.0, 23.0), (None, 600.0)))
def test_sdk_timeout_coerces_read_timeout_for_providers_without_httpx_support(
    read_timeout: float | None, expected: float
) -> None:
    assert (
        CompletionTimeout.resolve(
            SDKTimeout(connect=2.0, read=read_timeout, write=5.0, pool=7.0),
            {},
            "azure_ai",
            global_timeout=None,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.NOT_STREAMED,
        )
        == expected
    )


_READ_ONLY_LIMITS: Final = httpx.Timeout(connect=1.0, read=2.0, write=None, pool=None)
_UNBOUNDED_READ_LIMITS: Final = httpx.Timeout(connect=1.0, read=None, write=3.0, pool=4.0)


@pytest.mark.parametrize("provider", ("openai", "azure", "bedrock", "mistral", "azure_ai"))
@pytest.mark.parametrize("timeout", (_READ_ONLY_LIMITS, _UNBOUNDED_READ_LIMITS), ids=("read_only", "unbounded_read"))
def test_completion_keeps_every_httpx_timeout_field_for_providers_that_send_it_whole(
    provider: str, timeout: httpx.Timeout
) -> None:
    resolved: Final = CompletionTimeout.resolve(
        timeout,
        {},
        provider,
        global_timeout=None,
        supports_httpx_timeout=_completion_supports_httpx_timeout,
        stream_kind=StreamKind.NOT_STREAMED,
    )
    assert resolved is timeout


@pytest.mark.parametrize("timeout, expected", ((_READ_ONLY_LIMITS, 2.0), (_UNBOUNDED_READ_LIMITS, 600.0)))
def test_completion_sends_only_the_read_timeout_to_a_registered_custom_provider(
    timeout: httpx.Timeout, expected: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "timeout-recorder", "custom_handler": CustomLLM()}]
    )
    resolved: Final = CompletionTimeout.resolve(
        timeout,
        {},
        "timeout-recorder",
        global_timeout=None,
        supports_httpx_timeout=_completion_supports_httpx_timeout,
        stream_kind=StreamKind.NOT_STREAMED,
    )
    assert resolved == expected
    assert not isinstance(resolved, httpx.Timeout)


@pytest.mark.parametrize(
    "stream_kind, timeout, stream_timeout, expected",
    (
        (StreamKind.NOT_STREAMED, 120.0, 15.0, 120.0),
        (StreamKind.LIVE, 120.0, 15.0, 15.0),
        (StreamKind.LIVE, 1.0, 15.0, 15.0),
        (StreamKind.FAKED, 120.0, 15.0, 120.0),
        (StreamKind.FAKED, 1.0, 15.0, 15.0),
        (StreamKind.FAKED, httpx.Timeout(5.0, read=None), 15.0, httpx.Timeout(15.0, read=None)),
        (StreamKind.FAKED, httpx.Timeout(1.0, read=120.0), 15.0, httpx.Timeout(15.0, read=120.0)),
    ),
)
def test_stream_timeout_bounds_a_live_stream_and_never_shortens_a_fake_one(
    stream_kind: StreamKind, timeout: float | httpx.Timeout, stream_timeout: float, expected: float | httpx.Timeout
) -> None:
    assert (
        CompletionTimeout.resolve(
            timeout,
            {"stream_timeout": stream_timeout},
            "openai",
            global_timeout=None,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=stream_kind,
        )
        == expected
    )


def test_fake_stream_with_only_a_stream_timeout_keeps_the_global_request_timeout() -> None:
    assert (
        CompletionTimeout.resolve(
            None,
            {"stream_timeout": 15.0},
            "bedrock",
            global_timeout=None,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=StreamKind.FAKED,
        )
        == 600.0
    )


_CLAUDE_REPLY: Final = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5-5",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
_CLAUDE_STREAM: Final = b"".join(
    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
    for event in (
        {"type": "message_start", "message": {**_CLAUDE_REPLY, "content": [], "stop_reason": None}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    )
)
_AWS_CREDENTIALS: Final = {
    "aws_access_key_id": "AKIAEXAMPLE",
    "aws_secret_access_key": "fake-secret",
    "aws_region_name": "us-east-1",
}
_ANTHROPIC: Final = {"model": "anthropic/claude-sonnet-5-5", "api_key": "sk-ant-fake"}


def _read_timeout_sent(monkeypatch: pytest.MonkeyPatch, host: Mapping[str, object], **request: object) -> object:
    monkeypatch.setitem(
        vertex_partner_models_chat_completion._credentials_project_mapping,
        ("test-vertex-credentials", "test-project"),
        (Credentials(token="test-vertex-token"), "test-project"),
    )
    sent_timeouts: Final[list[object]] = []

    def answer(sent: httpx.Request) -> httpx.Response:
        sent_timeouts.append(sent.extensions["timeout"]["read"])
        if request.get("stream") is True:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_CLAUDE_STREAM)
        return httpx.Response(200, json=_CLAUDE_REPLY)

    response: Final = litellm.completion(
        messages=[{"role": "user", "content": "Write a long story."}],
        max_tokens=16,
        num_retries=0,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer))),
        **host,
        **request,
    )
    if request.get("stream") is True:
        list(response)
    assert len(sent_timeouts) == 1, sent_timeouts
    return sent_timeouts[0]


@pytest.mark.parametrize(
    "host",
    (
        pytest.param(_ANTHROPIC, id="anthropic"),
        pytest.param({"model": "bedrock/invoke/us.anthropic.claude-haiku-5-5", **_AWS_CREDENTIALS}, id="bedrock_invoke"),
        pytest.param({"model": "bedrock/mantle/anthropic.claude-opus-5-5", **_AWS_CREDENTIALS}, id="bedrock_mantle_route"),
        pytest.param({"model": "bedrock_mantle/anthropic.claude-opus-5-5", **_AWS_CREDENTIALS}, id="bedrock_mantle"),
        pytest.param(
            {
                "model": "vertex_ai/claude-sonnet-5-5",
                "vertex_project": "test-project",
                "vertex_location": "us-east5",
                "vertex_credentials": "test-vertex-credentials",
            },
            id="vertex_ai",
        ),
        pytest.param(
            {
                "model": "azure_ai/claude-sonnet-5-5",
                "api_key": "fake-key",
                "api_base": "https://example-resource.services.ai.azure.com/anthropic",
            },
            id="azure_ai",
        ),
    ),
)
@pytest.mark.parametrize(
    "resumption_fields, server_timeout_minutes",
    (
        ({"resumption": {"type": "enabled"}}, 60),
        ({"server_timeout_minutes": 15}, 15),
        ({"extra_body": {"resumption": {"type": "enabled"}, "server_timeout_minutes": 20}}, 20),
    ),
    ids=("resumption_takes_the_60_minute_default", "server_timeout_minutes", "extra_body"),
)
def test_a_non_streamed_resumable_completion_waits_past_its_server_timeout_on_every_claude_host(
    monkeypatch: pytest.MonkeyPatch,
    host: Mapping[str, object],
    resumption_fields: Mapping[str, object],
    server_timeout_minutes: int,
) -> None:
    """A resumable request can run until its server timeout, 60 minutes unless ``server_timeout_minutes`` shortens
    it (https://platform.claude.com/docs/en/build-with-claude/resumption-requests, read 2026-12-24)."""
    monkeypatch.setattr(litellm, "request_timeout", DEFAULT_REQUEST_TIMEOUT_SECONDS)
    monkeypatch.setattr(litellm, "request_timeout_explicitly_set", False)

    assert (
        _read_timeout_sent(monkeypatch, host, **resumption_fields)
        == server_timeout_minutes * 60 + ANTHROPIC_RESUMPTION_CLIENT_TIMEOUT_MARGIN_SECONDS
    )


@pytest.mark.parametrize(
    "request_fields, expected",
    (
        ({"resumption": {"type": "enabled"}, "timeout": 30.0}, 30.0),
        ({"resumption": {"type": "enabled"}, "stream": True}, COMPLETION_HTTP_FALLBACK_SECONDS),
        ({}, COMPLETION_HTTP_FALLBACK_SECONDS),
    ),
    ids=("caller_timeout", "streamed", "not_resumable"),
)
def test_the_resumable_read_timeout_leaves_caller_timeouts_streams_and_other_calls_alone(
    monkeypatch: pytest.MonkeyPatch, request_fields: Mapping[str, object], expected: float
) -> None:
    monkeypatch.setattr(litellm, "request_timeout", DEFAULT_REQUEST_TIMEOUT_SECONDS)
    monkeypatch.setattr(litellm, "request_timeout_explicitly_set", False)

    assert _read_timeout_sent(monkeypatch, _ANTHROPIC, **request_fields) == expected


def test_a_configured_request_timeout_beats_the_resumable_read_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "request_timeout", 45.0)
    monkeypatch.setattr(litellm, "request_timeout_explicitly_set", True)

    assert _read_timeout_sent(monkeypatch, _ANTHROPIC, resumption={"type": "enabled"}) == 45.0
