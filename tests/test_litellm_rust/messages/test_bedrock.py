import asyncio
import base64
import binascii
import datetime
import itertools
import json
import logging
import math
import struct
import threading
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Final, cast  # noqa: TID251  # narrows the untyped Messages entries to their call shape
from urllib.parse import quote

import httpx
import pytest
from botocore.exceptions import NoCredentialsError, PartialCredentialsError, ProfileNotFound
from pydantic import TypeAdapter

import litellm
from litellm.anthropic_beta_headers_manager import reload_beta_headers_config
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils import model_cost_table
from litellm.llms.bedrock.base_aws_llm import AwsAuthError
from litellm.llms.bedrock import application_inference_profile
from litellm.llms.bedrock.application_inference_profile import PROFILE_LOOKUP_POOL, PROFILE_LOOKUP_WORKERS
from litellm.llms.bedrock.chat.inference_profile_pricing import request_profile_pricing
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.bedrock_mantle.common_utils import BedrockMantleAuthError
from litellm.types.utils import CredentialItem
from litellm.utils import Rules, function_setup
from tests.test_litellm_rust.messages.data import MESSAGES, MESSAGES_EVENTS, MESSAGES_RESPONSE, RATE_LIMITED
from tests.test_litellm_rust.support.isolation import rebound
from tests.test_litellm_rust.support.recording_server import (
    Hold,
    RecordedRequest,
    RecordingServer,
    ResponseSpec,
    recording_service,
    relaxed,
)
from tests.test_litellm_rust.support.routing import assert_served_natively

pytestmark = pytest.mark.requires_rust_extension

BEDROCK_MODEL: Final = "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0"
AWS: Final = {
    "aws_access_key_id": "test-access-key",
    "aws_secret_access_key": "test-secret-key",
    "aws_region_name": "us-east-1",
}
GUARDRAIL_TRACE: Final[dict[str, object]] = {
    "guardrail": {
        "input": {"gr-1": {"invocationMetrics": {"usage": {"contentPolicyUnits": 1, "topicPolicyUnits": 1}}}},
        "outputs": [],
    }
}


@pytest.fixture
def server(server: RecordingServer) -> Iterator[RecordingServer]:
    yield from relaxed(server)


@pytest.fixture(autouse=True)
def no_ambient_bedrock_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_BEARER_TOKEN_BEDROCK", "AWS_BEDROCK_RUNTIME_ENDPOINT", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)


_OBJECT: Final = TypeAdapter(dict[str, object])
_HANG_GUARD_SECONDS: Final = 60.0
_RUST_ENTRY: Final = cast(  # cast-ok: the public entry's call shape, which dispatch sends to Rust
    Callable[..., Awaitable[object]], litellm.anthropic.messages.acreate
)
_INVOKE_WIRE: Final = _OBJECT.validate_json((Path(__file__).parent / "bedrock_invoke_python_wire.json").read_bytes())


def _invoke_wire(key: str) -> dict[str, object]:
    return _OBJECT.validate_python(_INVOKE_WIRE[key])


async def _rust(server: RecordingServer, **kwargs: object) -> object:
    return await _RUST_ENTRY(**_arguments(server, kwargs))


def _arguments(server: RecordingServer, kwargs: Mapping[str, object]) -> dict[str, object]:
    return {
        "model": BEDROCK_MODEL,
        "messages": list(MESSAGES),
        "max_tokens": 64,
        "api_base": server.base_url,
        "litellm_call_id": str(uuid.uuid4()),
        **AWS,
        **kwargs,
    }


def _signed_headers(request: RecordedRequest) -> str:
    authorization: Final = request.headers["authorization"]
    assert authorization.startswith("AWS4-HMAC-SHA256 ")
    return authorization.split("SignedHeaders=", 1)[1].split(",", 1)[0]


def _public(response: object) -> object:
    return {name: value for name, value in _OBJECT.validate_python(response).items() if name != "_hidden_params"}


@pytest.mark.asyncio
async def test_bedrock_invoke_sends_and_answers_what_python_does(server: RecordingServer) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)

    rust_response: Final = await _rust(server)

    [rust_sent] = server.requests
    expected: Final = _invoke_wire("plain")
    assert rust_sent.path == expected["path"]
    assert rust_sent.body == expected["body"]
    assert _signed_headers(rust_sent) == expected["signed_headers"]
    assert _public(rust_response) == expected["response"]
    assert_served_natively(server)


@pytest.mark.asyncio
async def test_bedrock_invoke_upstream_failure_raises_the_bedrock_exception_python_raises(
    server: RecordingServer,
) -> None:
    server.default_response = ResponseSpec(body=RATE_LIMITED, status=429)

    with pytest.raises(litellm.RateLimitError) as rust_raised:
        await _rust(server)

    assert getattr(rust_raised.value, "llm_provider", None) == "bedrock"
    assert rust_raised.value.status_code == 429
    assert_served_natively(server)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thread", "error_class"),
    (
        pytest.param({"type": "create"}, litellm.BadRequestError, id="create"),
        pytest.param({"type": "continue", "previous_message_id": "msg_1"}, litellm.NotFoundError, id="continue"),
    ),
)
async def test_bedrock_invoke_refuses_a_thread_as_python_does(
    server: RecordingServer, thread: Mapping[str, str], error_class: type[Exception]
) -> None:
    with pytest.raises(error_class) as rust_raised:
        await _rust(server, thread=dict(thread))

    assert type(rust_raised.value) is error_class
    assert server.requests == []


@pytest.mark.asyncio
async def test_bedrock_invoke_drops_a_thread_under_drop_params_as_python_does(server: RecordingServer) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)

    await _rust(server, thread={"type": "create"}, drop_params=True)

    [rust_sent] = server.requests
    assert "thread" not in _OBJECT.validate_python(rust_sent.body)
    assert rust_sent.body == _invoke_wire("drop-thread")["body"]
    assert_served_natively(server)


_TTL_PROBE: Final = "anthropic.claude-ttl-probe-9"
_HOUR: Final = {"type": "ephemeral", "ttl": "1h"}
_FIVE_MINUTES: Final = {"type": "ephemeral", "ttl": "5m"}
_UNTIMED: Final = {"type": "ephemeral"}
_HOUR_PRICE: Final = {"cache_creation_input_token_cost_above_1hr": 6e-06}
_TTL_FLAG: Final = "bedrock_supports_prompt_cache_ttl"


@pytest.fixture
def map_ttl_rows(monkeypatch: pytest.MonkeyPatch) -> Callable[[Mapping[str, Mapping[str, object]]], None]:
    def write(rows: Mapping[str, Mapping[str, object]]) -> None:
        for model_cost_key, fields in rows.items():
            monkeypatch.setitem(
                litellm.model_cost, model_cost_key, {"litellm_provider": "bedrock", "mode": "chat", **fields}
            )
        model_cost_table.changed_in_place()

    return write


def _content(block: object) -> tuple[object, ...]:
    return _BLOCKS.validate_python(_OBJECT.validate_python(block)["content"])


def _sent_cache_controls(body: object) -> tuple[object, ...]:
    sent: Final = _OBJECT.validate_python(body)
    messages: Final = _BLOCKS.validate_python(sent["messages"])
    [tool_result] = _content(messages[2])
    blocks: Final = (
        *_BLOCKS.validate_python(sent["tools"]),
        *_BLOCKS.validate_python(sent["system"]),
        *_content(messages[0]),
        tool_result,
        *_content(tool_result),
    )
    return tuple(_OBJECT.validate_python(block).get("cache_control") for block in blocks)


_BLOCKS: Final = TypeAdapter(tuple[object, ...])
_KEPT_TTLS: Final = (_HOUR, _HOUR, _FIVE_MINUTES, _UNTIMED, _UNTIMED, _HOUR, _HOUR)
_STRIPPED_TTLS: Final = (_UNTIMED,) * 7


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_info", "map_row", "sent"),
    (
        pytest.param(_HOUR_PRICE, None, _STRIPPED_TTLS, id="deployment-hour-price-alone"),
        pytest.param({_TTL_FLAG: True}, None, _KEPT_TTLS, id="deployment-declares-support"),
        pytest.param({_TTL_FLAG: False, **_HOUR_PRICE}, _HOUR_PRICE, _STRIPPED_TTLS, id="deployment-declares-none"),
        pytest.param(None, _HOUR_PRICE, _KEPT_TTLS, id="map-prices-the-hour"),
        pytest.param(None, {_TTL_FLAG: True}, _KEPT_TTLS, id="map-flag-without-price"),
        pytest.param(None, {_TTL_FLAG: False, **_HOUR_PRICE}, _STRIPPED_TTLS, id="map-flag-off-over-its-price"),
        pytest.param(None, None, _STRIPPED_TTLS, id="neither"),
    ),
)
async def test_bedrock_invoke_keeps_cache_ttls_where_the_deployment_or_the_map_supports_them(
    server: RecordingServer,
    map_ttl_rows: Callable[[Mapping[str, Mapping[str, object]]], None],
    model_info: Mapping[str, object] | None,
    map_row: Mapping[str, object] | None,
    sent: tuple[object, ...],
) -> None:
    if map_row is not None:
        map_ttl_rows({_TTL_PROBE: map_row})
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)

    await _rust(
        server,
        model=f"bedrock/invoke/us.{_TTL_PROBE}",
        model_info=None if model_info is None else dict(model_info),
        tools=[{"name": "lookup", "input_schema": {"type": "object"}, "cache_control": {**_HOUR, "scope": "global"}}],
        system=[{"type": "text", "text": "You are terse.", "cache_control": dict(_HOUR)}],
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello", "cache_control": dict(_FIVE_MINUTES)},
                    {"type": "text", "text": "again", "cache_control": dict(_UNTIMED)},
                    {"type": "text", "text": "later", "cache_control": {"type": "ephemeral", "ttl": "2h"}},
                ],
            },
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "cache_control": dict(_HOUR),
                        "content": [{"type": "text", "text": "Sunny", "cache_control": {**_HOUR, "scope": "global"}}],
                    }
                ],
            },
        ],
    )

    [rust_sent] = server.requests
    assert _sent_cache_controls(rust_sent.body) == sent
    assert_served_natively(server)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("map_rows", "sent"),
    (
        pytest.param({f"us.{_TTL_PROBE}": {_TTL_FLAG: True}}, _HOUR, id="regional-flag-on-without-a-base-row"),
        pytest.param(
            {f"us.{_TTL_PROBE}": {_TTL_FLAG: False}, _TTL_PROBE: _HOUR_PRICE},
            _UNTIMED,
            id="regional-flag-off-over-the-base-hour-price",
        ),
        pytest.param({f"us.{_TTL_PROBE}": _HOUR_PRICE}, _HOUR, id="regional-hour-price-alone"),
    ),
)
async def test_bedrock_invoke_reads_the_regional_row_before_the_base_row(
    server: RecordingServer,
    map_ttl_rows: Callable[[Mapping[str, Mapping[str, object]]], None],
    map_rows: Mapping[str, Mapping[str, object]],
    sent: Mapping[str, object],
) -> None:
    map_ttl_rows(map_rows)
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)

    await _rust(
        server,
        model=f"bedrock/invoke/us.{_TTL_PROBE}",
        system=[{"type": "text", "text": "You are terse.", "cache_control": dict(_HOUR)}],
        messages=[{"role": "user", "content": [{"type": "text", "text": "Hello", "cache_control": dict(_HOUR)}]}],
    )

    [rust_sent] = server.requests
    body: Final = _OBJECT.validate_python(rust_sent.body)
    [system] = _BLOCKS.validate_python(body["system"])
    [message] = _BLOCKS.validate_python(body["messages"])
    [text] = _content(message)
    assert (_OBJECT.validate_python(system)["cache_control"], _OBJECT.validate_python(text)["cache_control"]) == (
        sent,
        sent,
    )
    assert_served_natively(server)


def _sent_tool_and_system_cache_controls(request: RecordedRequest) -> tuple[object, object]:
    body: Final = _OBJECT.validate_python(request.body)
    [tool] = _BLOCKS.validate_python(body["tools"])
    [system] = _BLOCKS.validate_python(body["system"])
    return _OBJECT.validate_python(tool)["cache_control"], _OBJECT.validate_python(system)["cache_control"]


@pytest.mark.asyncio
async def test_a_router_retry_on_a_bedrock_deployment_that_takes_ttls_sends_the_callers_ttls_after_one_that_drops_them(
    server: RecordingServer, map_ttl_rows: Callable[[Mapping[str, Mapping[str, object]]], None]
) -> None:
    map_ttl_rows({_TTL_PROBE: {}, f"us.{_TTL_PROBE}": {}})
    server.enqueue(ResponseSpec(body=RATE_LIMITED, status=429))
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    deployment: Final = {"model": f"bedrock/invoke/us.{_TTL_PROBE}", "api_base": server.base_url, **AWS}
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "claude-ttl", "litellm_params": {**deployment, "order": 1}, "model_info": {"id": "drops"}},
            {
                "model_name": "claude-ttl",
                "litellm_params": {**deployment, "order": 2},
                "model_info": {"id": "keeps", _TTL_FLAG: True},
            },
        ],
        num_retries=0,
    )
    tools: Final = [{"name": "lookup", "input_schema": {"type": "object"}, "cache_control": dict(_HOUR)}]
    system: Final = [{"type": "text", "text": "You are terse.", "cache_control": dict(_HOUR)}]
    sent: Final = json.loads(json.dumps((tools, system)))

    await router.aanthropic_messages(
        model="claude-ttl", messages=list(MESSAGES), system=system, tools=tools, max_tokens=64
    )

    assert [_sent_tool_and_system_cache_controls(request) for request in server.requests] == [
        (_UNTIMED, _UNTIMED),
        (_HOUR, _HOUR),
    ]
    assert [tools, system] == sent
    assert_served_natively(server, count=2)


class _GuardrailBilling(CustomLogger):
    def __init__(self) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]  # CustomLogger's untyped init
        self.billed: list[object] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.billed.append(_OBJECT.validate_python(kwargs.get("standard_logging_object")).get("guardrail_information"))

    async def wait_for(self, count: int) -> None:
        async with asyncio.timeout(_HANG_GUARD_SECONDS):
            while len(self.billed) < count:
                await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_bedrock_invoke_bills_the_guardrail_trace_as_python_does(server: RecordingServer) -> None:
    server.default_response = ResponseSpec(body={**MESSAGES_RESPONSE, "amazon-bedrock-trace": GUARDRAIL_TRACE})
    guardrail: Final = {"guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}}
    billing: Final = _GuardrailBilling()

    with rebound(litellm, "callbacks", [billing]):
        await _rust(server, **guardrail)
        await billing.wait_for(1)

    [rust_sent] = server.requests
    [rust_billed] = billing.billed
    expected: Final = _invoke_wire("guardrail")
    assert rust_billed
    assert rust_billed == expected["billed"]
    assert {name: value for name, value in rust_sent.headers.items() if name.startswith("x-amzn-bedrock-")} == expected[
        "headers"
    ]
    assert_served_natively(server)


def _aws_header(name: str, value: str) -> bytes:
    return bytes((len(name),)) + name.encode() + b"\x07" + struct.pack("!H", len(value)) + value.encode()


def _wire_frame(message_type: str, kind: str, payload: bytes) -> bytes:
    headers: Final = (
        _aws_header(":exception-type" if message_type == "exception" else ":event-type", kind)
        + _aws_header(":content-type", "application/json")
        + _aws_header(":message-type", message_type)
    )
    prelude: Final = struct.pack("!II", 12 + len(headers) + len(payload) + 4, len(headers))
    prelude_crc: Final = struct.pack("!I", binascii.crc32(prelude) & 0xFFFFFFFF)
    message: Final = prelude + prelude_crc + headers + payload
    return message + struct.pack("!I", binascii.crc32(message) & 0xFFFFFFFF)


def _chunk_frame(text: bytes) -> bytes:
    return _wire_frame("event", "chunk", json.dumps({"bytes": base64.b64encode(text).decode()}).encode())


def _aws_frame(event: Mapping[str, object]) -> bytes:
    return _chunk_frame(json.dumps(event).encode())


def _event_stream(final: Mapping[str, object]) -> bytes:
    *head, (_, stop) = MESSAGES_EVENTS
    events: Final = (*(data for _, data in head), {**_OBJECT.validate_python(stop), **final})
    return b"".join(_aws_frame(event) for event in events)


def _sse_events(chunks: Sequence[bytes]) -> tuple[object, ...]:
    frames: Final = b"".join(chunks).decode().split("\n\n")
    return tuple(json.loads(frame.split("data: ", 1)[1]) for frame in frames if frame)


async def _drain(response: object) -> tuple[bytes, ...]:
    stream: Final = cast(AsyncIterator[bytes], response)  # cast-ok: a streamed Messages answer yields SSE bytes
    return tuple([chunk async for chunk in stream])


@pytest.mark.asyncio
async def test_bedrock_invoke_stream_bills_the_guardrail_trace_of_message_stop_as_python_does(
    server: RecordingServer,
) -> None:
    server.default_response = ResponseSpec(
        body=_event_stream({"amazon-bedrock-trace": GUARDRAIL_TRACE}),
        headers={"content-type": "application/vnd.amazon.eventstream"},
    )
    guardrail: Final = {"guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}}
    billing: Final = _GuardrailBilling()

    with rebound(litellm, "callbacks", [billing]):
        rust_chunks: Final = await _drain(await _rust(server, stream=True, **guardrail))
        await billing.wait_for(1)

    [rust_billed] = billing.billed
    expected: Final = _invoke_wire("stream-guardrail")
    assert rust_billed
    assert rust_billed == expected["billed"]
    assert _sse_events(rust_chunks)[-1] == expected["last_event"]
    assert_served_natively(server)


@pytest.fixture
def no_aws_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_ROLE_NAME", "AWS_WEB_IDENTITY_TOKEN_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_aws_credentials")
@pytest.mark.parametrize(
    ("credentials", "raised", "status", "cause"),
    (
        pytest.param({}, litellm.AuthenticationError, 401, NoCredentialsError, id="no-credentials"),
        pytest.param(
            {"aws_web_identity_token": "os.environ/AWS_WEB_IDENTITY_TOKEN"},
            AwsAuthError,
            400,
            None,
            id="environment-reference",
        ),
        pytest.param(
            {"aws_web_identity_token": "bedrock-web-identity-token-not-set"},
            AwsAuthError,
            401,
            None,
            id="unresolved-token",
        ),
    ),
)
async def test_bedrock_invoke_credential_failure_raises_what_python_raises(
    server: RecordingServer,
    credentials: Mapping[str, str],
    raised: type[Exception],
    status: int | None,
    cause: type[Exception] | None,
) -> None:
    web_identity: Final = (
        {"aws_role_name": "arn:aws:iam::123456789012:role/bedrock", "aws_session_name": "litellm-session"}
        if credentials
        else {}
    )
    unsigned: Final = {"aws_access_key_id": None, "aws_secret_access_key": None, **credentials, **web_identity}

    with pytest.raises(raised) as rust_raised:
        await _rust(server, **unsigned)

    assert type(rust_raised.value) is raised
    assert getattr(rust_raised.value, "status_code", None) == status
    if cause is not None:
        assert type(rust_raised.value.__context__) is cause
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_aws_credentials")
async def test_bedrock_invoke_access_key_without_its_secret_raises_what_python_raises(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
    unsigned: Final = {"aws_access_key_id": None, "aws_secret_access_key": None}

    with pytest.raises(litellm.AuthenticationError) as rust_raised:
        await _rust(server, **unsigned)

    assert rust_raised.value.status_code == 401
    assert type(rust_raised.value.__context__) is PartialCredentialsError
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    (
        pytest.param(
            {"model_id": "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"},
            id="model-id-arn",
        ),
        pytest.param(
            {
                "model": "bedrock/invoke/arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0"
            },
            id="invoke-arn",
        ),
        pytest.param(
            {"model": "bedrock/invoke/us-west-2/anthropic.claude-3-5-sonnet-20240620-v1:0", "aws_region_name": None},
            id="invoke-region-path",
        ),
        pytest.param(
            {
                "model": "bedrock/invoke/us-west-2/arn:aws:bedrock:eu-west-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                "aws_region_name": None,
            },
            id="invoke-region-path-arn",
        ),
        pytest.param({"stream": False, "drop_params": True, "temperature": 0.2}, id="sampling"),
    ),
)
async def test_bedrock_invoke_sends_the_url_and_body_python_sends(
    server: RecordingServer, request: pytest.FixtureRequest, deployment: Mapping[str, object]
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)

    await _rust(server, **deployment)

    [rust_sent] = server.requests
    expected: Final = _invoke_wire(f"url/{request.node.callspec.id}")
    assert rust_sent.path == expected["path"]
    assert rust_sent.body == expected["body"]
    assert_served_natively(server)


_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
_UNKNOWN_OPERATION: Final = "com.amazon.coral.service#UnknownOperationException"


async def _answer(server: RecordingServer, stream: bool, **kwargs: object) -> None:
    response: Final = await _rust(server, stream=stream, **kwargs)
    if stream:
        await _drain(response)


def _declaring(model: str, base_model: str, where: str) -> dict[str, object]:
    declared: Final = {"base_model": base_model}
    return {"model": model, **(declared if where == "litellm_params" else {"model_info": declared})}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_model", "fields"),
    (
        pytest.param(
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            {
                "max_tokens": 32000,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
                        ],
                    }
                ],
                "context_management": {
                    "edits": [{"type": "clear_thinking_20251015", "keep": "all"}, {"type": "clear_tool_uses_20250919"}]
                },
            },
            id="thinking-and-cache-ttl",
        ),
        pytest.param("us.anthropic.claude-opus-4-5-20251101-v1:0", {"output_config": {"effort": "low"}}, id="effort"),
    ),
)
@pytest.mark.parametrize(
    ("model", "where"),
    (
        pytest.param(f"bedrock/invoke/{_PROFILE_ARN}", "litellm_params", id="base-model"),
        pytest.param(f"bedrock/invoke/{_PROFILE_ARN}", "model_info", id="model-info-base-model"),
        pytest.param(f"bedrock/invoke/anthropic/{_PROFILE_ARN}", "litellm_params", id="anthropic-spec"),
    ),
)
@pytest.mark.parametrize("stream", (False, True), ids=("invoke", "stream"))
async def test_bedrock_invoke_arn_of_a_claude_base_model_sends_what_the_model_id_form_sends(
    server: RecordingServer, base_model: str, fields: Mapping[str, object], model: str, where: str, stream: bool
) -> None:
    server.default_response = ResponseSpec(
        body=b"".join(_aws_frame(event) for event in _EVENTS) if stream else MESSAGES_RESPONSE
    )

    await _answer(server, stream, model=f"bedrock/invoke/{base_model}", model_id=_PROFILE_ARN, **fields)
    await _answer(server, stream, **_declaring(model, base_model, where), **fields)

    [by_model_id, by_arn] = server.requests
    action: Final = "invoke-with-response-stream" if stream else "invoke"
    assert by_arn.path == f"/model/{quote(_PROFILE_ARN, safe='')}/{action}"
    assert (by_arn.path, by_arn.body) == (by_model_id.path, by_model_id.body)
    assert_served_natively(server, count=2)


_PROFILE_MODEL: Final = "anthropic.claude-sonnet-4-5-20250929-v1:0"


class _Billing(CustomLogger):
    def __init__(self) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]  # CustomLogger's untyped init
        self.billed: list[Mapping[str, object]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.billed.append(_OBJECT.validate_python(kwargs.get("standard_logging_object")))

    async def wait_for(self, count: int) -> None:
        async with asyncio.timeout(_HANG_GUARD_SECONDS):
            while len(self.billed) < count:
                await asyncio.sleep(0.01)


def _lookups_wait_for_their_release() -> AbstractContextManager[None]:
    return rebound(application_inference_profile, "PROFILE_LOOKUP_TIMEOUTS", httpx.Timeout(_HANG_GUARD_SECONDS))


def _fresh_profile_arn() -> str:
    return f"arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/{uuid.uuid4().hex}"


def _profile_running(model_id: str) -> ResponseSpec:
    return ResponseSpec(
        body={
            "models": [{"modelArn": f"arn:aws:bedrock:us-east-1::foundation-model/{model_id}"}],
            "type": "APPLICATION",
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("invoke", "stream"))
async def test_bedrock_invoke_profile_arn_without_base_model_costs_what_its_model_costs(
    server: RecordingServer, stream: bool
) -> None:
    looked_up: Final = threading.Event()
    server.default_response = _answered(stream)
    server.enqueue(replace(_answered(stream), hold=Hold(looked_up, _HANG_GUARD_SECONDS)))
    arn: Final = _fresh_profile_arn()
    billing: Final = _Billing()

    with recording_service() as control_plane, rebound(litellm, "callbacks", [billing]):
        control_plane.expected_requests = None
        control_plane.default_response = _profile_running(_PROFILE_MODEL)
        by_arn: Final = {
            "model": f"bedrock/invoke/anthropic/{arn}",
            "aws_bedrock_control_plane_endpoint": control_plane.base_url,
        }
        profile: Final = request_profile_pricing(str(by_arn["model"]), "bedrock", {**AWS, **by_arn})
        assert profile is not None
        first_call: Final = asyncio.create_task(_answer(server, stream, **by_arn))
        await _until(lambda: profile.settled_model_id() is not None)
        looked_up.set()
        await first_call
        await _answer(server, stream, **by_arn)
        await _answer(server, stream, model=f"bedrock/invoke/{_PROFILE_MODEL}")
        await billing.wait_for(3)
        lookups: Final = [sent.path for sent in control_plane.requests]

    first, again, by_model_id = (float(str(billed["response_cost"])) for billed in billing.billed)
    assert by_model_id > 0
    assert math.isclose(first, by_model_id)
    assert math.isclose(again, by_model_id)
    assert lookups == [f"/inference-profiles/{quote(arn, safe='')}"]
    assert_served_natively(server, count=3)


async def _lookup_pool_drained() -> None:
    every_worker: Final = threading.Barrier(PROFILE_LOOKUP_WORKERS + 1)
    for _ in range(PROFILE_LOOKUP_WORKERS):
        PROFILE_LOOKUP_POOL.submit(lambda: every_worker.wait(_HANG_GUARD_SECONDS))
    await asyncio.to_thread(every_worker.wait, _HANG_GUARD_SECONDS)


@pytest.mark.asyncio
async def test_bedrock_invoke_profile_arn_call_the_sdk_budget_refuses_never_looks_up_its_profile(
    server: RecordingServer,
) -> None:
    arn: Final = _fresh_profile_arn()

    with (
        recording_service() as control_plane,
        rebound(litellm, "max_budget", 1.0),
        rebound(litellm, "_current_cost", 2.0),
    ):
        control_plane.expected_requests = None
        control_plane.default_response = _profile_running(_PROFILE_MODEL)
        with pytest.raises(litellm.BudgetExceededError):
            await _rust(
                server,
                model=f"bedrock/invoke/anthropic/{arn}",
                aws_bedrock_control_plane_endpoint=control_plane.base_url,
            )
        await _lookup_pool_drained()
        lookups: Final = [sent.path for sent in control_plane.requests]

    assert lookups == []
    assert server.requests == []


_MOVED_PROFILE_MODEL: Final = "anthropic.claude-opus-4-5-20251101-v1:0"


class _MovesTo(CustomLogger):
    def __init__(self, model: str) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]  # CustomLogger's untyped init
        self.model: Final = model

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: object) -> dict[str, object]:
        return {**kwargs, "model": self.model}


class _LooksUpProfilesAt(CustomLogger):
    def __init__(self, control_plane: str) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]  # CustomLogger's untyped init
        self.control_plane: Final = control_plane

    async def async_pre_request_hook(
        self, model: str, messages: list[dict[str, object]], kwargs: dict[str, object]
    ) -> dict[str, object]:
        return {**kwargs, "aws_bedrock_control_plane_endpoint": self.control_plane}


async def _model_id_cost(server: RecordingServer, billing: _Billing, model_id: str) -> float:
    with rebound(litellm, "callbacks", [billing]):
        await _rust(server, model=f"bedrock/invoke/{model_id}")
        await billing.wait_for(2)
    return float(str(billing.billed[1]["response_cost"]))


@pytest.mark.asyncio
async def test_bedrock_invoke_profile_arn_is_priced_as_the_profile_a_deployment_hook_moves_the_call_to(
    server: RecordingServer,
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    requested, moved = _fresh_profile_arn(), _fresh_profile_arn()
    billing: Final = _Billing()

    with recording_service() as control_plane:
        control_plane.expected_requests = None
        control_plane.default_response = _profile_running(_MOVED_PROFILE_MODEL)
        with rebound(litellm, "callbacks", [billing, _MovesTo(f"bedrock/invoke/anthropic/{moved}")]):
            await _rust(
                server,
                model=f"bedrock/invoke/anthropic/{requested}",
                aws_bedrock_control_plane_endpoint=control_plane.base_url,
            )
            await billing.wait_for(1)
        lookups: Final = [sent.path for sent in control_plane.requests]
    by_model_id: Final = await _model_id_cost(server, billing, _MOVED_PROFILE_MODEL)

    assert server.requests[0].path == f"/model/{quote(moved, safe='')}/invoke"
    assert lookups == [f"/inference-profiles/{quote(moved, safe='')}"]
    assert by_model_id > 0
    assert math.isclose(float(str(billing.billed[0]["response_cost"])), by_model_id)
    assert_served_natively(server, count=2)


@pytest.mark.asyncio
async def test_bedrock_invoke_profile_arn_is_looked_up_at_the_control_plane_a_pre_request_hook_sets(
    server: RecordingServer,
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    arn: Final = _fresh_profile_arn()
    billing: Final = _Billing()

    with recording_service() as denied, recording_service() as granted:
        denied.expected_requests = None
        denied.default_response = ResponseSpec(body={"message": "not authorized"}, status=403)
        granted.expected_requests = None
        granted.default_response = _profile_running(_PROFILE_MODEL)
        with rebound(litellm, "callbacks", [billing, _LooksUpProfilesAt(granted.base_url)]):
            await _rust(
                server, model=f"bedrock/invoke/anthropic/{arn}", aws_bedrock_control_plane_endpoint=denied.base_url
            )
            await billing.wait_for(1)
        refused: Final = list(denied.requests)
        lookups: Final = [sent.path for sent in granted.requests]
    by_model_id: Final = await _model_id_cost(server, billing, _PROFILE_MODEL)

    assert not refused
    assert lookups == [f"/inference-profiles/{quote(arn, safe='')}"]
    assert by_model_id > 0
    assert math.isclose(float(str(billing.billed[0]["response_cost"])), by_model_id)
    assert_served_natively(server, count=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("invoke", "stream"))
async def test_bedrock_invoke_profile_arn_returns_while_its_lookup_hangs_and_a_later_call_is_priced(
    server: RecordingServer, stream: bool
) -> None:
    server.default_response = ResponseSpec(
        body=b"".join(_aws_frame(event) for event in _EVENTS) if stream else MESSAGES_RESPONSE
    )
    arn: Final = _fresh_profile_arn()
    billing: Final = _Billing()
    released: Final = threading.Event()

    with (
        recording_service() as control_plane,
        rebound(litellm, "callbacks", [billing]),
        _lookups_wait_for_their_release(),
    ):
        control_plane.expected_requests = None
        control_plane.enqueue(replace(_profile_running(_PROFILE_MODEL), hold=Hold(released, _HANG_GUARD_SECONDS)))
        by_arn: Final = {
            "model": f"bedrock/invoke/anthropic/{arn}",
            "aws_bedrock_control_plane_endpoint": control_plane.base_url,
        }
        await _answer(server, stream, model=f"bedrock/invoke/{_PROFILE_MODEL}")
        await billing.wait_for(1)
        await _answer(server, stream, **by_arn)
        await billing.wait_for(2)
        released.set()
        await _until(lambda: _settled(str(by_arn["model"]), by_arn))
        await _answer(server, stream, **by_arn)
        await billing.wait_for(3)
        lookups: Final = [sent.path for sent in control_plane.requests]

    by_model_id, _, later = (billed["response_cost"] for billed in billing.billed)
    assert isinstance(by_model_id, float) and by_model_id > 0
    assert isinstance(later, float) and math.isclose(later, by_model_id)
    assert lookups == [f"/inference-profiles/{quote(arn, safe='')}"]
    assert_served_natively(server, count=3)


async def _billed_answer(server: RecordingServer, billing: _Billing, billed: int, **kwargs: object) -> None:
    await _answer(server, False, **kwargs)
    await billing.wait_for(billed)


def test_bedrock_invoke_profile_lookup_outlives_the_event_loop_of_the_call_that_started_it(
    server: RecordingServer,
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    arn: Final = _fresh_profile_arn()
    billing: Final = _Billing()
    released: Final = threading.Event()

    with (
        recording_service() as control_plane,
        rebound(litellm, "callbacks", [billing]),
        _lookups_wait_for_their_release(),
    ):
        control_plane.expected_requests = None
        control_plane.enqueue(replace(_profile_running(_PROFILE_MODEL), hold=Hold(released, _HANG_GUARD_SECONDS)))
        by_arn: Final = {
            "model": f"bedrock/invoke/anthropic/{arn}",
            "aws_bedrock_control_plane_endpoint": control_plane.base_url,
        }
        asyncio.run(_billed_answer(server, billing, 1, model=f"bedrock/invoke/{_PROFILE_MODEL}"))
        asyncio.run(_billed_answer(server, billing, 2, **by_arn))
        released.set()
        asyncio.run(_until(lambda: _settled(str(by_arn["model"]), by_arn)))
        asyncio.run(_billed_answer(server, billing, 3, **by_arn))
        lookups: Final = [sent.path for sent in control_plane.requests]

    by_model_id, _, later = (billed["response_cost"] for billed in billing.billed)
    assert isinstance(by_model_id, float) and by_model_id > 0
    assert isinstance(later, float) and math.isclose(later, by_model_id)
    assert lookups == [f"/inference-profiles/{quote(arn, safe='')}"]
    assert_served_natively(server, count=3)


def _answered(stream: bool) -> ResponseSpec:
    return ResponseSpec(body=b"".join(_aws_frame(event) for event in _EVENTS) if stream else MESSAGES_RESPONSE)


def _named(values: Mapping[str, object]) -> list[CredentialItem]:
    return [CredentialItem(credential_name="bedrock-deployment", credential_values=dict(values), credential_info={})]


async def _answer_through_router(
    server: RecordingServer,
    stream: bool,
    asked: Mapping[str, object],
    model_info: Mapping[str, object] = MappingProxyType({}),
    **litellm_params: object,
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "profile",
                "litellm_params": {"api_base": server.base_url, **AWS, **litellm_params},
                "model_info": dict(model_info),
            }
        ]
    )
    response: Final = await router.aanthropic_messages(
        model="profile", messages=list(MESSAGES), max_tokens=64, stream=stream, **asked
    )
    if stream:
        await _drain(response)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("invoke", "stream"))
@pytest.mark.parametrize("where", ("call", "named-credential", "router", "router-caller"))
async def test_bedrock_invoke_profile_arn_with_a_model_id_costs_what_that_model_costs(
    server: RecordingServer, stream: bool, where: str
) -> None:
    server.default_response = _answered(stream)
    billing: Final = _Billing()
    model_id: Final = {"model_id": _PROFILE_MODEL}
    named: Final = {"litellm_credential_name": "bedrock-deployment"}
    by_arn: Final = {
        "model": f"bedrock/invoke/anthropic/{_fresh_profile_arn()}",
        **(named if where == "named-credential" else {} if where == "router-caller" else model_id),
    }

    with recording_service() as control_plane, rebound(litellm, "credential_list", _named({**AWS, **model_id})):
        control_plane.expected_requests = None
        plane: Final = {"aws_bedrock_control_plane_endpoint": control_plane.base_url}
        with rebound(litellm, "callbacks", [billing]):
            if where.startswith("router"):
                await _answer_through_router(
                    server, stream, model_id if where == "router-caller" else {}, **plane, **by_arn
                )
            else:
                await _answer(server, stream, **plane, **by_arn)
            await _answer(server, stream, model=f"bedrock/invoke/{_PROFILE_MODEL}")
            await billing.wait_for(2)

    by_arn_cost, by_model_id_cost = (float(str(billed["response_cost"])) for billed in billing.billed)
    assert by_model_id_cost > 0
    assert math.isclose(by_arn_cost, by_model_id_cost)
    assert_served_natively(server, count=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("invoke", "stream"))
async def test_bedrock_invoke_profile_arn_on_a_deployment_with_a_pricing_provider_costs_what_its_model_costs(
    server: RecordingServer, stream: bool
) -> None:
    server.default_response = _answered(stream)
    arn: Final = _fresh_profile_arn()
    billing: Final = _Billing()
    priced_by: Final = {"pricing_provider": "bedrock"}

    with (
        recording_service() as control_plane,
        rebound(litellm, "callbacks", [billing]),
        _lookups_wait_for_their_release(),
    ):
        control_plane.expected_requests = None
        control_plane.default_response = _profile_running(_PROFILE_MODEL)
        by_arn: Final = {
            "model": f"bedrock/invoke/anthropic/{arn}",
            "aws_bedrock_control_plane_endpoint": control_plane.base_url,
        }
        await _answer_through_router(server, stream, {}, priced_by, **by_arn)
        await _answer_through_router(server, stream, {}, priced_by, **by_arn)
        await _answer(server, stream, model=f"bedrock/invoke/{_PROFILE_MODEL}")
        await billing.wait_for(3)
        lookups: Final = [sent.path for sent in control_plane.requests]

    first, again, by_model_id = (float(str(billed["response_cost"])) for billed in billing.billed)
    assert by_model_id > 0
    assert math.isclose(first, by_model_id)
    assert math.isclose(again, by_model_id)
    assert lookups == [f"/inference-profiles/{quote(arn, safe='')}"]
    assert_served_natively(server, count=3)


async def _ask(stream: bool, where: str, server: RecordingServer, **deployment: object) -> None:
    if where == "router":
        await _answer_through_router(server, stream, {}, **deployment)
    else:
        await _answer(server, stream, **deployment)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("invoke", "stream"))
@pytest.mark.parametrize("where", ("call", "named-credential", "router"))
async def test_bedrock_profile_arn_given_as_the_model_id_is_priced_as_the_model_the_profile_runs(
    server: RecordingServer, stream: bool, where: str
) -> None:
    server.default_response = _answered(stream)
    server.expected_requests = 2
    arn: Final = _fresh_profile_arn()
    billing: Final = _Billing()
    model_id: Final = {"model_id": arn}

    with (
        recording_service() as control_plane,
        rebound(litellm, "credential_list", _named({**AWS, **model_id})),
        rebound(litellm, "callbacks", [billing]),
    ):
        control_plane.expected_requests = None
        control_plane.default_response = _profile_running(_PROFILE_MODEL)
        await _ask(
            stream,
            where,
            server,
            model=f"bedrock/invoke/anthropic/my-claude-{uuid.uuid4().hex}",
            aws_bedrock_control_plane_endpoint=control_plane.base_url,
            **({"litellm_credential_name": "bedrock-deployment"} if where == "named-credential" else model_id),
        )
        await _ask(stream, "call", server, model=f"bedrock/invoke/{_PROFILE_MODEL}")
        await billing.wait_for(2)
        lookups: Final = [sent.path for sent in control_plane.requests]
        invoked: Final = [sent.path for sent in server.requests]

    by_arn_cost, by_model_id_cost = (float(str(billed["response_cost"])) for billed in billing.billed)
    assert by_model_id_cost > 0
    assert math.isclose(by_arn_cost, by_model_id_cost)
    assert lookups == [f"/inference-profiles/{quote(arn, safe='')}"]
    assert invoked[0].startswith(f"/model/{quote(arn, safe='')}/invoke")
    assert_served_natively(server, count=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("invoke", "stream"))
@pytest.mark.parametrize(
    ("where", "model"),
    (
        pytest.param("call", "anthropic/{arn}", id="call"),
        pytest.param("named-credential", "anthropic/{arn}", id="named-credential"),
        pytest.param("named-credential", "us.anthropic.claude-haiku-5-5", id="named-credential-mapped-model"),
    ),
)
async def test_bedrock_invoke_costs_the_rates_its_call_sets(
    server: RecordingServer, stream: bool, where: str, model: str
) -> None:
    server.default_response = _answered(stream)
    billing: Final = _Billing()
    rates: Final = {"input_cost_per_token": 3e-05, "output_cost_per_token": 7e-05}
    usage: Final = _OBJECT.validate_python(MESSAGES_RESPONSE["usage"])

    with recording_service() as control_plane, rebound(litellm, "credential_list", _named({**AWS, **rates})):
        control_plane.expected_requests = None
        with rebound(litellm, "callbacks", [billing]):
            await _answer(
                server,
                stream,
                model=f"bedrock/invoke/{model.format(arn=_fresh_profile_arn())}",
                aws_bedrock_control_plane_endpoint=control_plane.base_url,
                **(rates if where == "call" else {"litellm_credential_name": "bedrock-deployment"}),
            )
            await billing.wait_for(1)

    [billed] = billing.billed
    assert math.isclose(
        float(str(billed["response_cost"])),
        int(str(usage["input_tokens"])) * rates["input_cost_per_token"]
        + int(str(usage["output_tokens"])) * rates["output_cost_per_token"],
    )
    assert_served_natively(server)


async def _until(happened: Callable[[], bool]) -> None:
    async with asyncio.timeout(_HANG_GUARD_SECONDS):
        while not happened():
            await asyncio.sleep(0.01)


async def _answer_by(server: RecordingServer, stream: bool, through: str, **by_arn: object) -> None:
    if through.startswith("router"):
        await _answer_through_router(server, stream, {}, **by_arn)
    else:
        await _answer(server, stream, **by_arn)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("invoke", "stream"))
@pytest.mark.parametrize("through", ("call", "router", "call-with-pre-request-hook", "router-with-pre-request-hook"))
async def test_bedrock_invoke_profile_arn_is_priced_by_a_lookup_that_settles_before_bedrock_answers(
    server: RecordingServer, stream: bool, through: str
) -> None:
    looked_up: Final = threading.Event()
    answered: Final = threading.Event()
    server.enqueue(_answered(stream))
    server.enqueue(replace(_answered(stream), hold=Hold(answered, _HANG_GUARD_SECONDS)))
    billing: Final = _Billing()

    with recording_service() as control_plane, _lookups_wait_for_their_release():
        hooks: Final = (_LooksUpProfilesAt(control_plane.base_url),) if through.endswith("pre-request-hook") else ()
        control_plane.expected_requests = None
        control_plane.enqueue(replace(_profile_running(_PROFILE_MODEL), hold=Hold(looked_up, _HANG_GUARD_SECONDS)))
        by_arn: Final = {
            "model": f"bedrock/invoke/anthropic/{_fresh_profile_arn()}",
            "aws_bedrock_control_plane_endpoint": control_plane.base_url,
        }
        profile: Final = request_profile_pricing(str(by_arn["model"]), "bedrock", {**AWS, **by_arn})
        assert profile is not None
        with rebound(litellm, "callbacks", [billing, *hooks]):
            await _answer(server, stream, model=f"bedrock/invoke/{_PROFILE_MODEL}")
            late: Final = asyncio.create_task(_answer_by(server, stream, through, **by_arn))
            await _until(lambda: len(server.requests) == 2)
            looked_up.set()
            await _until(lambda: profile.settled_model_id() is not None)
            answered.set()
            await late
            await billing.wait_for(2)

    by_model_id, by_arn_cost = (float(str(billed["response_cost"])) for billed in billing.billed)
    assert by_model_id > 0
    assert math.isclose(by_arn_cost, by_model_id)
    assert_served_natively(server, count=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", (123, [_PROFILE_MODEL]), ids=("number", "list"))
@pytest.mark.parametrize("stream", (False, True), ids=("invoke", "stream"))
async def test_bedrock_invoke_with_a_model_id_that_is_not_a_string_answers_400_without_calling_bedrock(
    server: RecordingServer, stream: bool, model_id: object
) -> None:
    server.expected_requests = 0

    with recording_service() as control_plane:
        control_plane.expected_requests = 0
        with pytest.raises(litellm.BadRequestError) as rejected:
            await _answer(
                server,
                stream,
                model=f"bedrock/invoke/anthropic/{_fresh_profile_arn()}",
                model_id=model_id,
                aws_bedrock_control_plane_endpoint=control_plane.base_url,
            )

    assert rejected.value.status_code == 400


def _as_session(model: str, control_plane: RecordingServer, token: str) -> dict[str, object]:
    return {"model": model, "aws_session_token": token, "aws_bedrock_control_plane_endpoint": control_plane.base_url}


def _settled(model: str, session: Mapping[str, object]) -> bool:
    pricing: Final = request_profile_pricing(model, "bedrock", {**AWS, **session})
    return pricing is not None and pricing.settled_model_id() is not None


@pytest.mark.asyncio
async def test_bedrock_invoke_profile_lookups_for_many_aws_sessions_never_run_more_than_the_cap_at_once(
    server: RecordingServer,
) -> None:
    server.expected_requests = None
    stalled: Final = threading.Event()
    model: Final = f"bedrock/invoke/anthropic/{_fresh_profile_arn()}"
    tokens: Final = tuple(f"session-{index}" for index in range(PROFILE_LOOKUP_WORKERS + 1))

    with recording_service() as control_plane, _lookups_wait_for_their_release():
        control_plane.expected_requests = len(tokens) + 1
        control_plane.default_response = replace(
            _profile_running(_PROFILE_MODEL), hold=Hold(stalled, _HANG_GUARD_SECONDS)
        )
        sessions: Final = tuple(_as_session(model, control_plane, token) for token in tokens)
        await asyncio.gather(*(_answer(server, False, **session) for session in sessions))
        await _until(lambda: len(control_plane.requests) >= PROFILE_LOOKUP_WORKERS)
        stalled_lookups: Final = len(control_plane.requests)
        stalled.set()
        await _until(lambda: all(_settled(model, session) for session in sessions))
        await _answer(server, False, **_as_session(model, control_plane, "session-after-the-stall"))

    assert stalled_lookups == PROFILE_LOOKUP_WORKERS
    assert_served_natively(server, count=len(tokens) + 1)


_FALLBACK_MODEL: Final = "anthropic.claude-haiku-4-5-20251001-v1:0"


def _proxy_logger(**asked: object) -> object:
    started: Final = datetime.datetime.now()
    return function_setup("aanthropic_messages", Rules(), started, litellm_call_id=str(uuid.uuid4()), **asked)[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lookup_answers", (True, False), ids=("looked-up-profile-then-model-id", "model-id-then-unpriced-profile")
)
async def test_bedrock_invoke_fallback_sharing_the_proxys_logger_costs_what_its_own_deployment_costs(
    server: RecordingServer, lookup_answers: bool
) -> None:
    billing: Final = _Billing()
    asked: Final[dict[str, object]] = {"model": "profile", "messages": list(MESSAGES), "max_tokens": 64}

    with (
        recording_service() as control_plane,
        rebound(litellm, "callbacks", [billing]),
        _lookups_wait_for_their_release(),
    ):
        control_plane.expected_requests = None
        control_plane.default_response = (
            _profile_running(_PROFILE_MODEL)
            if lookup_answers
            else ResponseSpec(body={"message": "not authorized"}, status=403)
        )
        profile: Final = {
            "model": f"bedrock/invoke/anthropic/{_fresh_profile_arn()}",
            "aws_bedrock_control_plane_endpoint": control_plane.base_url,
        }
        by_model_id: Final = {
            "model": f"bedrock/invoke/anthropic/my-claude-{uuid.uuid4().hex}",
            "model_id": _FALLBACK_MODEL,
        }
        failing, fallback = (profile, by_model_id) if lookup_answers else (by_model_id, profile)
        await _answer(server, False, **failing)
        await billing.wait_for(1)
        await _answer(server, False, **fallback)
        await billing.wait_for(2)
        if lookup_answers:
            await _until(lambda: _settled(profile["model"], profile))
        server.enqueue(ResponseSpec(body=RATE_LIMITED, status=429))
        router: Final = litellm.Router(
            model_list=[
                {"model_name": "profile", "litellm_params": {"api_base": server.base_url, **AWS, **failing}},
                {"model_name": "fallback", "litellm_params": {"api_base": server.base_url, **AWS, **fallback}},
            ],
            fallbacks=[{"profile": ["fallback"]}],
            num_retries=0,
        )
        await router.aanthropic_messages(**asked, litellm_logging_obj=_proxy_logger(**asked))
        await billing.wait_for(3)

    alone, routed = (float(str(billed["response_cost"])) for billed in billing.billed[1:])
    assert math.isclose(routed, alone), f"the fallback cost {routed}, while its deployment alone costs {alone}"
    assert [sent.path for sent in server.requests[2:]] == [sent.path for sent in server.requests[:2]]
    assert_served_natively(server, count=4)


_ROW_RATES: Final = {"input_cost_per_token": 1e-03, "output_cost_per_token": 2e-03}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "stream", "given_as"),
    (
        *itertools.product(("{arn}", "bedrock/{arn}", "bedrock/converse/{arn}"), (False, True), ("model", "model_id")),
        *(("{model}", stream, "model_id") for stream in (False, True)),
    ),
)
async def test_bedrock_profile_arn_costs_the_cost_map_row_that_spares_it_the_lookup(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch, key: str, stream: bool, given_as: str
) -> None:
    arn: Final = _fresh_profile_arn()
    named: Final = (
        {"model": f"bedrock/invoke/anthropic/{arn}"}
        if given_as == "model"
        else {"model": f"bedrock/invoke/anthropic/my-claude-{uuid.uuid4().hex}", "model_id": arn}
    )
    monkeypatch.setitem(
        litellm.model_cost,
        key.format(arn=arn, model=named["model"]),
        {**_ROW_RATES, "litellm_provider": "bedrock", "mode": "chat"},
    )
    model_cost_table.changed_in_place()
    server.default_response = _answered(stream)
    server.expected_requests = 1
    billing: Final = _Billing()

    with (
        recording_service() as control_plane,
        rebound(litellm, "callbacks", [billing]),
    ):
        control_plane.expected_requests = 0
        await _answer(server, stream, **named, aws_bedrock_control_plane_endpoint=control_plane.base_url)
        await billing.wait_for(1)

    [billed] = billing.billed
    usage: Final = _OBJECT.validate_python(MESSAGES_RESPONSE["usage"])
    assert math.isclose(
        float(str(billed["response_cost"])),
        int(str(usage["input_tokens"])) * _ROW_RATES["input_cost_per_token"]
        + int(str(usage["output_tokens"])) * _ROW_RATES["output_cost_per_token"],
    )
    assert_served_natively(server, count=1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream", "raised"),
    ((False, litellm.BadGatewayError), (True, BedrockError)),
    ids=("invoke", "stream"),
)
async def test_bedrock_invoke_answering_200_with_a_service_error_raises_a_502_naming_it(
    server: RecordingServer, stream: bool, raised: type[Exception]
) -> None:
    server.default_response = ResponseSpec(
        body={"Output": {"__type": _UNKNOWN_OPERATION}, "Version": "1.0"},
        headers={"x-amzn-RequestId": "bedrock-request-1"},
    )

    with pytest.raises(raised) as rust_raised:
        await _answer(server, stream)

    assert getattr(rust_raised.value, "status_code", None) == 502
    assert getattr(rust_raised.value, "response").headers["x-amzn-requestid"] == "bedrock-request-1"
    assert f"Bedrock answered HTTP 200 with the error {_UNKNOWN_OPERATION}, which usually means" in str(
        rust_raised.value
    )
    assert_served_natively(server)


def _signing(request: RecordedRequest) -> tuple[object, ...]:
    authorization: Final = request.headers["authorization"]
    return (
        request.path,
        authorization.split(", Signature=", 1)[0].split("/", 2)[2],
        request.headers.get("x-amz-security-token"),
        "x-amz-date" in request.headers,
        "date" in request.headers,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_headers",
    (
        pytest.param(
            {
                "x-amz-date": "20200101T000000Z",
                "x-amz-security-token": "caller-token",
                "date": "Wed, 01 Jan 2020 00:00:00 GMT",
            },
            id="all",
        ),
        pytest.param({"x-amz-security-token": "caller-token"}, id="security-token"),
        pytest.param({"x-amz-date": "20200101T000000Z"}, id="amz-date"),
        pytest.param({"Date": "Wed, 01 Jan 2020 00:00:00 GMT"}, id="date"),
    ),
)
@pytest.mark.parametrize("session_token", (None, "deployment-session"), ids=("static", "session"))
async def test_bedrock_invoke_signs_caller_amz_headers_as_python_does(
    server: RecordingServer,
    request: pytest.FixtureRequest,
    caller_headers: Mapping[str, str],
    session_token: str | None,
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    deployment: Final = {
        "model": "bedrock/invoke/us-west-2/anthropic.claude-3-5-sonnet-20240620-v1:0",
        "aws_region_name": None,
        "aws_session_token": session_token,
        "extra_headers": dict(caller_headers),
    }

    await _rust(server, **deployment)

    [rust_sent] = server.requests
    session: Final = "static" if session_token is None else "session"
    caller: Final = request.node.callspec.id.split("-", 1)[1]
    assert list(_signing(rust_sent)) == _INVOKE_WIRE[f"signing/{session}-{caller}"]
    assert_served_natively(server)


@pytest.mark.asyncio
async def test_bedrock_invoke_refuses_an_invalid_guardrail_config_as_python_does(server: RecordingServer) -> None:
    invalid: Final = {"guardrailConfig": {"guardrailVersion": "1"}}

    with pytest.raises(litellm.BadRequestError) as rust_raised:
        await _rust(server, **invalid)

    assert type(rust_raised.value) is litellm.BadRequestError
    assert rust_raised.value.status_code == 400
    assert server.requests == []


@pytest.mark.asyncio
async def test_bedrock_invoke_refuses_a_web_search_tool_as_python_does(server: RecordingServer) -> None:
    web_search: Final = {"tools": [{"type": "web_search_20250305", "name": "web_search"}]}

    with pytest.raises(litellm.BadRequestError) as rust_raised:
        await _rust(server, **web_search)

    assert type(rust_raised.value) is litellm.BadRequestError
    assert rust_raised.value.status_code == 400
    assert getattr(rust_raised.value, "llm_provider", None) == "bedrock"
    assert server.requests == []


_EVENTS: Final = tuple(data for _, data in MESSAGES_EVENTS)


class _Recorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]  # CustomLogger's untyped init
        self.logged: list[tuple[str, dict[str, object]]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.logged.append(("success", _OBJECT.validate_python(kwargs.get("standard_logging_object"))))

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.logged.append(("failure", _OBJECT.validate_python(kwargs.get("standard_logging_object"))))

    async def wait_for(self, count: int) -> None:
        async with asyncio.timeout(5):
            while len(self.logged) < count:
                await asyncio.sleep(0.01)


def _billed(logged: tuple[str, Mapping[str, object]]) -> tuple[str, object, object]:
    kind, record = logged
    response: Final = record.get("response")
    return (
        kind,
        {name: value for name, value in _OBJECT.validate_python(response).items() if name != "created"}
        if isinstance(response, dict)
        else response,
        record.get("error_str"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events",
    (
        pytest.param(_EVENTS, id="complete"),
        pytest.param(_EVENTS[:5], id="no-message-stop"),
        pytest.param(_EVENTS[:3], id="no-message-delta"),
        pytest.param(
            (*_EVENTS[:2], {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hé"}}),
            id="non-ascii",
        ),
    ),
)
async def test_bedrock_invoke_stream_relays_the_frames_and_bills_what_python_does(
    server: RecordingServer, request: pytest.FixtureRequest, events: Sequence[Mapping[str, object]]
) -> None:
    server.default_response = ResponseSpec(body=b"".join(_aws_frame(event) for event in events))
    recorder: Final = _Recorder()

    with rebound(litellm, "callbacks", [recorder]):
        rust_chunks: Final = await _drain(await _rust(server, stream=True))
        await recorder.wait_for(1)

    expected: Final = _invoke_wire(f"stream/{request.node.callspec.id}")
    assert [chunk.decode() for chunk in rust_chunks] == expected["chunks"]
    [rust_logged] = recorder.logged
    assert list(_billed(rust_logged)) == expected["billed"]
    assert_served_natively(server)


_STREAM_HEAD: Final = b"".join(_aws_frame(event) for event in _EVENTS[:3])


async def _failed_stream(
    entry: Callable[..., Awaitable[object]], server: RecordingServer
) -> tuple[tuple[bytes, ...], Exception]:
    chunks: Final[list[bytes]] = []
    try:
        async for chunk in cast(
            AsyncIterator[bytes], await entry(server, stream=True)
        ):  # cast-ok: a streamed Messages answer yields SSE bytes
            chunks.append(chunk)
    except Exception as error:  # noqa: BLE001  # each lane's failure class is what the test compares
        return tuple(chunks), error
    raise AssertionError("the stream ended without a failure")


def _raised(error: BaseException | None) -> list[list[object]]:
    if error is None:
        return []
    return [[type(error).__name__, getattr(error, "status_code", None)], *_raised(error.__cause__)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    (
        pytest.param(
            ResponseSpec(body=_STREAM_HEAD + _wire_frame("event", "internalServerException", b'{"message": "boom"}')),
            id="error-event-mid-stream",
        ),
        pytest.param(
            ResponseSpec(body=_wire_frame("exception", "throttlingException", b'{"message": "slow"}')),
            id="exception-frame-first",
        ),
        pytest.param(ResponseSpec(body=b""), id="empty-body"),
        pytest.param(ResponseSpec(body=_wire_frame("event", "somethingNew", b'{"message": "x"}')), id="unknown-event"),
        pytest.param(ResponseSpec(body=MESSAGES_RESPONSE), id="json-body"),
        pytest.param(ResponseSpec(body=_STREAM_HEAD + _chunk_frame(b'{"type": ')), id="invalid-json-chunk"),
        pytest.param(ResponseSpec(body=_STREAM_HEAD + _chunk_frame(b"[1]")), id="list-chunk"),
        pytest.param(ResponseSpec(body=_STREAM_HEAD + _STREAM_HEAD, body_chunks=2, cut_after=1), id="cut-body"),
    ),
)
async def test_bedrock_invoke_stream_failure_raises_and_logs_what_python_does(
    server: RecordingServer, request: pytest.FixtureRequest, response: ResponseSpec
) -> None:
    server.default_response = response
    recorder: Final = _Recorder()

    with rebound(litellm, "callbacks", [recorder]):
        rust_chunks, rust_error = await _failed_stream(_rust, server)
        await recorder.wait_for(1)

    expected: Final = _invoke_wire(f"stream-failure/{request.node.callspec.id}")
    assert [chunk.decode() for chunk in rust_chunks] == expected["chunks"]
    assert _raised(rust_error) == expected["raised"]
    [rust_logged] = recorder.logged
    kind, logged_response, _ = _billed(rust_logged)
    assert [kind, logged_response] == expected["billed"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools",
    (
        pytest.param(
            [
                {
                    "name": "a",
                    "description": "A",
                    "input_schema": {"type": "object"},
                    "custom": {"defer_loading": True},
                },
                {
                    "name": "b",
                    "description": "B",
                    "input_schema": {"type": "object"},
                    "custom": {"defer_loading": "no"},
                },
            ],
            id="custom-field",
        ),
        pytest.param(
            [
                {
                    "type": "custom",
                    "name": "n",
                    "input_schema": {"type": "custom", "properties": {"o": {"type": "custom"}}},
                }
            ],
            id="custom-schema-type",
        ),
        pytest.param(
            [{"name": " ", "input_schema": {"type": "object"}}, {"name": "", "input_schema": {"type": "object"}}],
            id="unnamed",
        ),
    ),
)
async def test_bedrock_invoke_logs_the_tools_python_shaped(
    server: RecordingServer, request: pytest.FixtureRequest, tools: Sequence[Mapping[str, object]]
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    recorder: Final = _Recorder()
    rust_tools: Final = json.loads(json.dumps(tools))

    with rebound(litellm, "callbacks", [recorder]):
        await _rust(server, tools=rust_tools)
        await recorder.wait_for(1)

    [(_, rust_logged)] = recorder.logged
    shaped: Final = _INVOKE_WIRE[f"tools/{request.node.callspec.id}"]
    assert rust_tools == shaped != tools
    assert _OBJECT.validate_python(rust_logged["model_parameters"])["tools"] == shaped
    assert_served_natively(server)


class _Warnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


_SCHEMA: Final = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
        "additionalProperties": False,
    },
}
_NATIVE_OUTPUT_REJECTED: Final = ResponseSpec(
    body={"message": "output_config.format: Extra inputs are not permitted"}, status=400
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_params", "rejected"),
    (
        pytest.param({"output_config": {"format": _SCHEMA}}, False, id="native-output"),
        pytest.param({"output_config": {"format": _SCHEMA}}, True, id="native-output-rejected"),
        pytest.param(
            {"model": "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0", "output_format": _SCHEMA},
            False,
            id="inlined-schema",
        ),
        pytest.param(
            {"max_tokens": 1000, "context_management": {"edits": [{"type": "clear_thinking_20251015"}]}},
            False,
            id="clear-thinking",
        ),
        pytest.param({"service_tier": "auto"}, False, id="service-tier"),
    ),
)
async def test_bedrock_invoke_warns_what_python_warns(
    server: RecordingServer, request: pytest.FixtureRequest, request_params: Mapping[str, object], rejected: bool
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    warnings: Final = _Warnings()
    logger: Final = logging.getLogger("LiteLLM")
    logger.addHandler(warnings)
    try:
        if rejected:
            server.enqueue(_NATIVE_OUTPUT_REJECTED)
        await _rust(server, **request_params)
    finally:
        logger.removeHandler(warnings)

    assert warnings.messages == _INVOKE_WIRE[f"warnings/{request.node.callspec.id}"]


@pytest.mark.asyncio
async def test_bedrock_invoke_stream_bills_the_terminal_usage_after_the_caller_detaches(
    server: RecordingServer,
) -> None:
    start, *middle, (_, delta), stop = MESSAGES_EVENTS
    events: Final = (start[1], *(data for _, data in middle), {**delta, "usage": {"output_tokens": 412}}, stop[1])
    server.default_response = ResponseSpec(
        body=b"".join(_aws_frame(event) for event in events), body_chunks=len(events), chunk_delay=0.1
    )
    recorder: Final = _Recorder()

    with rebound(litellm, "callbacks", [recorder]):
        stream: Final = cast(
            AsyncGenerator[bytes], await _rust(server, stream=True)
        )  # cast-ok: a streamed Messages answer is an async generator
        await anext(stream)
        await stream.aclose()
        await recorder.wait_for(1)

    [rust_logged] = recorder.logged
    assert list(_billed(rust_logged)) == _INVOKE_WIRE["detached"]
    assert (
        _OBJECT.validate_python(_OBJECT.validate_python(rust_logged[1]["response"])["usage"])["completion_tokens"]
        == 412
    )


_SPLIT_MODEL: Final = "anthropic.claude-fixture-mantle-split"
_CLEAR_THINKING: Final = {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bedrock_adaptive", "thinking"),
    [
        pytest.param(True, {"type": "adaptive"}, id="bedrock-adaptive"),
        pytest.param(False, None, id="bedrock-not-adaptive"),
    ],
)
async def test_bedrock_mantle_runs_the_invoke_helpers_on_the_bedrock_capabilities(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch, bedrock_adaptive: bool, thinking: object
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        _SPLIT_MODEL,
        {"litellm_provider": "bedrock", "mode": "chat", "supports_adaptive_thinking": bedrock_adaptive},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        f"bedrock_mantle/{_SPLIT_MODEL}",
        {"litellm_provider": "bedrock_mantle", "mode": "chat", "supports_adaptive_thinking": not bedrock_adaptive},
    )
    model_cost_table.changed_in_place()

    await _RUST_ENTRY(
        model=f"bedrock_mantle/{_SPLIT_MODEL}",
        messages=list(MESSAGES),
        max_tokens=32000,
        api_key="test-key",
        api_base=server.base_url,
        context_management=_CLEAR_THINKING,
    )

    assert_served_natively(server)
    body: Final = _OBJECT.validate_python(server.requests[0].body)
    assert body.get("thinking") == thinking


MANTLE_MODEL: Final = "bedrock_mantle/anthropic.claude-sonnet-5"
_MANTLE_HEADERS: Final = (
    "authorization",
    "anthropic-version",
    "anthropic-beta",
    "anthropic-workspace-id",
    "x-api-key",
)


@pytest.fixture
def local_beta_headers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
    reload_beta_headers_config()
    yield
    monkeypatch.delenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS")
    reload_beta_headers_config()


def _mantle_arguments(server: RecordingServer, kwargs: Mapping[str, object]) -> dict[str, object]:
    return {
        "model": MANTLE_MODEL,
        "messages": list(MESSAGES),
        "max_tokens": 8,
        "api_base": server.base_url,
        "api_key": "test-bearer",
        "litellm_call_id": str(uuid.uuid4()),
        **kwargs,
    }


async def _mantle(entry: Callable[..., Awaitable[object]], server: RecordingServer, **kwargs: object) -> object:
    return await entry(**_mantle_arguments(server, kwargs))


def _mantle_wire(request: RecordedRequest) -> dict[str, object]:
    return {
        "path": request.path,
        "body": request.body,
        "headers": {name: request.headers.get(name) for name in _MANTLE_HEADERS},
    }


_PYTHON_WIRE: Final = _OBJECT.validate_json((Path(__file__).parent / "bedrock_mantle_python_wire.json").read_bytes())


def _betas(request: RecordedRequest) -> list[str] | None:
    header: Final = request.headers.get("anthropic-beta")
    return None if header is None else header.split(",")


_SAFEGUARDS: Final = [{"type": "dangerous_tool_use", "classifier_context": {"v": 1, "permission_mode": "auto"}}]
_CLEAR_TOOL_USES: Final = {"edits": [{"type": "clear_tool_uses_20250919"}]}
_WEATHER_TOOL: Final = {
    "name": "get_weather",
    "description": "Look up the weather",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_beta_headers")
@pytest.mark.parametrize(
    ("request_params", "betas"),
    (
        pytest.param({}, None, id="plain"),
        pytest.param(
            {
                "extra_headers": {
                    "anthropic-beta": "claude-code-20250219,interleaved-thinking-2025-05-14,context-management-2025-06-27"
                }
            },
            ["claude-code-20250219", "context-management-2025-06-27", "interleaved-thinking-2025-05-14"],
            id="accepted-betas",
        ),
        pytest.param(
            {
                "extra_headers": {
                    "anthropic-beta": "code-execution-2025-08-25,context-1m-2025-08-07,files-api-2025-04-14"
                }
            },
            ["context-1m-2025-08-07"],
            id="rejected-betas-dropped",
        ),
        pytest.param(
            {"extra_headers": {"anthropic-beta": "code-execution-2025-08-25"}}, None, id="every-beta-rejected"
        ),
        pytest.param(
            {"extra_headers": {"anthropic-beta": "advanced-tool-use-2025-11-20"}},
            ["tool-search-tool-2025-10-19"],
            id="advanced-tool-use-renamed",
        ),
        pytest.param(
            {"extra_headers": {"anthropic-beta": "context-1m-2025-08-07"}, "context_management": _CLEAR_TOOL_USES},
            ["context-1m-2025-08-07", "context-management-2025-06-27"],
            id="feature-beta-joins",
        ),
        pytest.param({"safeguards": _SAFEGUARDS}, ["dangerous-tool-use-2026-09-03"], id="safeguards-beta"),
        pytest.param(
            {"extra_headers": {"anthropic-beta": "dangerous-tool-use-2026-09-03"}},
            ["dangerous-tool-use-2026-09-03"],
            id="client-dangerous-tool-use",
        ),
        pytest.param(
            {
                "extra_headers": {"anthropic-beta": "context-1m-2025-08-07"},
                "context_management": _CLEAR_TOOL_USES,
                "anthropic_version": "bedrock-2023-05-31",
            },
            ["context-1m-2025-08-07", "context-management-2025-06-27"],
            id="version-stays-out-of-the-body",
        ),
        pytest.param(
            {
                "context_management": {
                    "edits": [{"type": "clear_thinking_20251015", "keep": "all"}, {"type": "clear_tool_uses_20250919"}]
                },
                "thinking": {"type": "adaptive"},
            },
            ["context-management-2025-06-27"],
            id="clear-thinking-with-thinking",
        ),
        pytest.param({"tools": [_WEATHER_TOOL], "tool_choice": {"type": "auto"}}, None, id="tools"),
        pytest.param({"aws_bedrock_project_id": "proj_abc123def456"}, None, id="workspace"),
    ),
)
async def test_bedrock_mantle_sends_the_request_python_sends(
    server: RecordingServer,
    request: pytest.FixtureRequest,
    request_params: Mapping[str, object],
    betas: list[str] | None,
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)

    rust_response: Final = await _mantle(_RUST_ENTRY, server, **request_params)

    [rust_sent] = server.requests
    assert _mantle_wire(rust_sent) == _PYTHON_WIRE[f"request/{request.node.callspec.id}"]
    assert rust_sent.path.endswith("/anthropic/v1/messages")
    assert rust_sent.headers["authorization"] == "Bearer test-bearer"
    assert rust_sent.headers["anthropic-version"] == "2023-06-01"
    assert _betas(rust_sent) == betas
    body: Final = _OBJECT.validate_python(rust_sent.body)
    assert body["model"] == "anthropic.claude-sonnet-5"
    assert {"anthropic_version", "anthropic_beta", "aws_bedrock_project_id"}.isdisjoint(body)
    assert _public(rust_response) == MESSAGES_RESPONSE


@pytest.mark.asyncio
async def test_bedrock_mantle_sends_a_proxy_clients_betas_filtered_as_python_does(
    server: RecordingServer, local_beta_headers: None
) -> None:
    from litellm.proxy.litellm_pre_call_utils import add_provider_specific_headers_to_request

    proxy_request: Final[dict[str, object]] = {}  # mutable-ok: the proxy helper fills the request it is handed
    add_provider_specific_headers_to_request(
        data=proxy_request,
        headers={
            "anthropic-beta": "claude-code-20250219,fast-mode-2026-02-01,interleaved-thinking-2025-05-14",
            "anthropic-version": "2023-06-01",
            "user-agent": "claude-cli/2.1.239",
        },
    )

    await _mantle(_RUST_ENTRY, server, **proxy_request)

    [rust_sent] = server.requests
    assert _mantle_wire(rust_sent) == _PYTHON_WIRE["proxy_betas"]
    assert _betas(rust_sent) == ["claude-code-20250219", "interleaved-thinking-2025-05-14"]


@pytest.mark.asyncio
async def test_bedrock_mantle_strips_the_region_prefix_from_the_model_as_python_does(server: RecordingServer) -> None:
    model: Final = "bedrock_mantle/us-east-2/anthropic.claude-haiku-4-5"

    await _mantle(_RUST_ENTRY, server, model=model)

    [rust_sent] = server.requests
    assert _mantle_wire(rust_sent) == _PYTHON_WIRE["region_prefix"]
    assert _OBJECT.validate_python(rust_sent.body)["model"] == "anthropic.claude-haiku-4-5"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    (
        pytest.param(MANTLE_MODEL, id="bedrock-mantle"),
        pytest.param("bedrock/mantle/anthropic.claude-mythos-preview", id="mantle-route"),
    ),
)
async def test_bedrock_mantle_signs_against_the_messages_url_as_python_does(
    server: RecordingServer, model: str
) -> None:
    sigv4: Final = {"model": model, "api_key": None, **AWS}

    await _mantle(_RUST_ENTRY, server, **sigv4)

    [rust_sent] = server.requests
    expected: Final = _OBJECT.validate_python(_PYTHON_WIRE[f"signing/{model}"])
    assert list(_signing(rust_sent)) == expected["signing"]
    assert rust_sent.body == expected["body"]
    assert "/us-east-1/bedrock/aws4_request" in rust_sent.headers["authorization"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    (
        pytest.param(MANTLE_MODEL, id="bedrock-mantle"),
        pytest.param("bedrock/mantle/anthropic.claude-mythos-preview", id="mantle-route"),
    ),
)
async def test_bedrock_mantle_stream_passes_the_sse_through_as_python_does(server: RecordingServer, model: str) -> None:
    server.default_response = ResponseSpec(body=None, events=MESSAGES_EVENTS)
    route: Final = {"model": model, **({} if model == MANTLE_MODEL else {"api_key": None, **AWS})}

    rust_chunks: Final = await _drain(await _mantle(_RUST_ENTRY, server, stream=True, **route))

    [rust_sent] = server.requests
    assert _OBJECT.validate_python(rust_sent.body)["stream"] is True
    assert rust_sent.body == _PYTHON_WIRE[f"stream/{model}"]
    assert _sse_events(rust_chunks) == tuple(event for _, event in MESSAGES_EVENTS)
    assert b"event: message_stop" in b"".join(rust_chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "usage"),
    (
        pytest.param(
            {name: value for name, value in MESSAGES_RESPONSE.items() if name != "usage"},
            {"input_tokens": 0, "output_tokens": 0},
            id="usage-backfilled",
        ),
        pytest.param(
            {**MESSAGES_RESPONSE, "usage": {"input_tokens": 42, "output_tokens": 7, "cache_read_input_tokens": 5}},
            {"input_tokens": 42, "output_tokens": 7, "cache_read_input_tokens": 5},
            id="usage-kept",
        ),
    ),
)
async def test_bedrock_mantle_route_answers_the_usage_python_answers(
    server: RecordingServer, answer: Mapping[str, object], usage: Mapping[str, int]
) -> None:
    server.default_response = ResponseSpec(body=dict(answer))
    route: Final = {"model": "bedrock/mantle/anthropic.claude-opus-4-8", "api_key": None, **AWS}

    rust_response: Final = await _mantle(_RUST_ENTRY, server, **route)

    assert _public(rust_response) == {**answer, "usage": usage}
    rust_usage: Final = _OBJECT.validate_python(_OBJECT.validate_python(rust_response)["usage"])
    assert {name: rust_usage.get(name) for name in usage} == usage


@pytest.mark.asyncio
@pytest.mark.parametrize("model", (MANTLE_MODEL, "bedrock/mantle/anthropic.claude-opus-4-8"))
@pytest.mark.parametrize("usage", ([1], "", 0), ids=("array", "string", "number"))
async def test_bedrock_mantle_refuses_a_usage_that_is_not_an_object(
    server: RecordingServer, model: str, usage: object
) -> None:
    server.default_response = ResponseSpec(body={**MESSAGES_RESPONSE, "usage": usage})
    route: Final = {"model": model, "api_key": None, **AWS}

    with pytest.raises(litellm.APIError) as raised:
        await _mantle(_RUST_ENTRY, server, **route)

    assert type(raised.value) is litellm.APIError
    assert raised.value.status_code == 500
    assert raised.value.llm_provider == model.split("/")[0]  # pyright: ignore[reportUnknownMemberType]  # the public error leaves llm_provider untyped
    assert_served_natively(server)


_REFUSED_MODELS: Final = (
    # (model, the model Python main's handler logs, the model its Bedrock invoke transform names)
    pytest.param(
        "bedrock_mantle/us-west-2/anthropic.claude-sonnet-5",
        "anthropic.claude-sonnet-5",
        "anthropic.claude-sonnet-5",
        id="region-prefix",
    ),
    pytest.param(
        "bedrock_mantle/us-west-2/mantle/anthropic.claude-sonnet-5",
        "mantle/anthropic.claude-sonnet-5",
        "anthropic.claude-sonnet-5",
        id="region-prefix-mantle-segment",
    ),
    pytest.param(
        "bedrock/mantle/anthropic.claude-opus-4-8",
        "mantle/anthropic.claude-opus-4-8",
        "anthropic.claude-opus-4-8",
        id="mantle-route",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "logged_model", "raised_model"), _REFUSED_MODELS)
async def test_bedrock_mantle_refusal_logs_and_names_the_model_python_does(
    server: RecordingServer, model: str, logged_model: str, raised_model: str
) -> None:
    recorder: Final = _Recorder()
    refused: Final = {"model": model, "tools": [{"type": "web_search_20250305", "name": "web_search"}]}

    with rebound(litellm, "callbacks", [recorder]), pytest.raises(litellm.BadRequestError) as raised:
        await _mantle(_RUST_ENTRY, server, **refused)
    await recorder.wait_for(1)

    assert type(raised.value) is litellm.BadRequestError
    assert raised.value.model == raised_model  # pyright: ignore[reportUnknownMemberType]  # the public error leaves model untyped
    assert raised.value.llm_provider == "bedrock"  # pyright: ignore[reportUnknownMemberType]  # the public error leaves llm_provider untyped
    # Python main raises the Bedrock invoke transform's own error, unwrapped by an HTTP handler.
    assert str(raised.value).startswith("litellm.BadRequestError: Bedrock does not support")
    [(kind, logged)] = recorder.logged
    assert (kind, logged["model"]) == ("failure", logged_model)
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "logged_model", "raised_model"),
    (
        # (model, the model Python main's failure log names once the call was sent, the model Rust raises)
        pytest.param(
            "bedrock_mantle/us-west-2/anthropic.claude-sonnet-5",
            "anthropic.claude-sonnet-5",
            "anthropic.claude-sonnet-5",
            id="region-prefix",
        ),
        pytest.param(
            "bedrock_mantle/us-west-2/mantle/anthropic.claude-sonnet-5",
            "anthropic.claude-sonnet-5",
            "anthropic.claude-sonnet-5",
            id="region-prefix-mantle-segment",
        ),
        pytest.param(
            "bedrock/mantle/anthropic.claude-opus-4-8",
            "bedrock/anthropic.claude-opus-4-8",
            "anthropic.claude-opus-4-8",
            id="mantle-route",
        ),
    ),
)
async def test_bedrock_mantle_unbillable_usage_names_the_model_it_sent(
    server: RecordingServer, model: str, logged_model: str, raised_model: str
) -> None:
    server.default_response = ResponseSpec(body={**MESSAGES_RESPONSE, "usage": [1]})
    recorder: Final = _Recorder()

    with rebound(litellm, "callbacks", [recorder]), pytest.raises(litellm.APIError) as raised:
        await _mantle(_RUST_ENTRY, server, model=model, api_key=None, **AWS)
    await recorder.wait_for(1)

    # Python main raises a bare TypeError here; Rust raises an APIError naming the model it sent.
    assert type(raised.value) is litellm.APIError
    assert raised.value.status_code == 500
    assert raised.value.model == raised_model  # pyright: ignore[reportUnknownMemberType]  # the public error leaves model untyped
    assert raised.value.llm_provider == model.split("/")[0]  # pyright: ignore[reportUnknownMemberType]  # the public error leaves llm_provider untyped
    [(kind, logged)] = recorder.logged
    assert (kind, logged["model"]) == ("failure", logged_model)
    assert_served_natively(server)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", (MANTLE_MODEL, "bedrock/mantle/anthropic.claude-opus-4-8"))
async def test_bedrock_mantle_logs_the_tools_rust_shaped_and_leaves_the_callers_alone(
    server: RecordingServer, model: str
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    recorder: Final = _Recorder()
    tools: Final = [{"type": "custom", "name": "", "description": "d", "input_schema": {"type": "custom"}}]
    sent_tools: Final = json.loads(json.dumps(tools))

    with rebound(litellm, "callbacks", [recorder]):
        await _mantle(_RUST_ENTRY, server, model=model, tools=sent_tools)
        await recorder.wait_for(1)

    [(_, logged)] = recorder.logged
    shaped: Final = [
        {"type": "custom", "name": "litellm_unnamed_tool_0", "description": "d", "input_schema": {"type": "object"}}
    ]
    assert _OBJECT.validate_python(logged["model_parameters"])["tools"] == shaped
    assert _OBJECT.validate_python(server.requests[0].body)["tools"] == shaped
    assert sent_tools == tools


_SIGV4_ONLY: Final = {
    "api_key": None,
    "aws_access_key_id": "test-access-key",
    "aws_secret_access_key": "test-secret-key",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "raised"),
    (
        pytest.param({"aws_region_name": "US_WEST_2"}, litellm.BadRequestError, id="bedrock-mantle-region"),
        pytest.param(
            {"model": "bedrock/mantle/anthropic.claude-opus-4-8", **_SIGV4_ONLY, "aws_region_name": "US_WEST_2"},
            ValueError,
            id="mantle-route-region",
        ),
    ),
)
async def test_bedrock_mantle_invalid_region_raises_what_python_raises(
    server: RecordingServer, route: Mapping[str, object], raised: type[Exception]
) -> None:
    with pytest.raises(raised) as rust_raised:
        await _mantle(_RUST_ENTRY, server, **route)

    assert type(rust_raised.value) is raised
    assert getattr(rust_raised.value, "status_code", None) == (400 if raised is litellm.BadRequestError else None)
    if raised is litellm.BadRequestError:
        # Python refuses the region while resolving the provider, so its error names no provider and the request's model.
        assert getattr(rust_raised.value, "llm_provider", None) == ""
        assert getattr(rust_raised.value, "model", None) == MANTLE_MODEL
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_aws_credentials")
@pytest.mark.parametrize(
    ("route", "raised", "status", "cause"),
    (
        pytest.param({}, litellm.AuthenticationError, 401, BedrockMantleAuthError, id="bedrock-mantle"),
        pytest.param(
            {"aws_web_identity_token": "os.environ/AWS_WEB_IDENTITY_TOKEN"},
            AwsAuthError,
            400,
            None,
            id="bedrock-mantle-web-identity",
        ),
        pytest.param(
            {"model": "bedrock/mantle/anthropic.claude-opus-4-8"},
            litellm.AuthenticationError,
            401,
            NoCredentialsError,
            id="mantle-route",
        ),
    ),
)
async def test_bedrock_mantle_credential_failure_raises_what_python_raises(
    server: RecordingServer,
    monkeypatch: pytest.MonkeyPatch,
    route: Mapping[str, object],
    raised: type[Exception],
    status: int,
    cause: type[Exception] | None,
) -> None:
    monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
    identity: Final = (
        {"aws_role_name": "arn:aws:iam::123456789012:role/bedrock", "aws_session_name": "litellm-session"}
        if "aws_web_identity_token" in route
        else {}
    )
    unsigned: Final = {"api_key": None, "aws_region_name": "us-east-1", **route, **identity}

    with pytest.raises(raised) as rust_raised:
        await _mantle(_RUST_ENTRY, server, **unsigned)

    assert type(rust_raised.value) is raised
    assert getattr(rust_raised.value, "status_code", None) == status
    if cause is not None:
        assert type(rust_raised.value.__context__) is cause
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_aws_credentials")
async def test_bedrock_invoke_missing_profile_raises_what_python_raises(server: RecordingServer) -> None:
    unsigned: Final = {"aws_access_key_id": None, "aws_secret_access_key": None, "aws_profile_name": "absent-profile"}

    with pytest.raises(litellm.AuthenticationError) as rust_raised:
        await _rust(server, **unsigned)

    assert rust_raised.value.status_code == 401
    profile_not_found: Final = rust_raised.value.__context__
    assert isinstance(profile_not_found, ProfileNotFound)
    assert profile_not_found.kwargs == {"profile": "absent-profile"}
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_aws_credentials")
@pytest.mark.parametrize(
    ("route", "cause"),
    (
        pytest.param({}, BedrockMantleAuthError, id="bedrock-mantle"),
        pytest.param({"model": "bedrock/mantle/anthropic.claude-opus-4-8"}, ProfileNotFound, id="mantle-route"),
    ),
)
async def test_bedrock_mantle_missing_profile_raises_what_python_raises(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch, route: Mapping[str, object], cause: type[Exception]
) -> None:
    monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
    unsigned: Final = {"api_key": None, "aws_region_name": "us-east-1", "aws_profile_name": "absent-profile", **route}

    with pytest.raises(litellm.AuthenticationError) as rust_raised:
        await _mantle(_RUST_ENTRY, server, **unsigned)

    assert rust_raised.value.status_code == 401
    underlying: Final = rust_raised.value.__context__
    assert type(underlying) is cause
    if isinstance(underlying, ProfileNotFound):
        assert underlying.kwargs == {"profile": "absent-profile"}
    assert server.requests == []


_STS_ACCESS_DENIED: Final = ResponseSpec(
    body=(
        b'<ErrorResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><Error><Type>Sender</Type>'
        b"<Code>AccessDenied</Code><Message>denied</Message></Error><RequestId>r</RequestId></ErrorResponse>"
    ),
    status=403,
    headers={"content-type": "text/xml"},
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_aws_credentials")
async def test_bedrock_mantle_denied_assume_role_raises_the_botocore_client_error(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from botocore.exceptions import ClientError

    monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
    server.default_response = _STS_ACCESS_DENIED
    route: Final = {
        "api_key": None,
        "aws_region_name": "us-east-1",
        **_SIGV4_ONLY,
        "aws_role_name": "arn:aws:iam::123456789012:role/bedrock",
        "aws_session_name": "litellm-session",
        "aws_sts_endpoint": server.base_url,
    }

    with pytest.raises(ClientError) as raised:
        await _mantle(_RUST_ENTRY, server, **route)

    assert raised.value.response.get("Error", {}).get("Code") == "AccessDenied"
    assert raised.value.operation_name == "AssumeRole"
    assert all(request.method == "POST" and "/v1/messages" not in request.path for request in server.requests)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_aws_credentials")
async def test_bedrock_mantle_refusal_without_credentials_raises_the_transforms_bad_request(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
    refused: Final = {"api_key": None, "tools": [{"type": "web_search_20250305", "name": "web_search"}]}

    with pytest.raises(litellm.BadRequestError) as rust_raised:
        await _mantle(_RUST_ENTRY, server, **refused)

    assert type(rust_raised.value) is litellm.BadRequestError
    assert rust_raised.value.status_code == 400
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model", (MANTLE_MODEL, "bedrock/mantle/anthropic.claude-opus-4-8"))
async def test_bedrock_mantle_reads_its_capabilities_from_the_rust_catalog(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    from litellm.rust_bridge.host import model_capabilities

    def python_probe(*_args: object) -> object:
        raise AssertionError("a Mantle call reads its capabilities from the Rust catalog")

    monkeypatch.setattr(model_capabilities, "anthropic_model_capabilities", python_probe)
    route: Final = {"model": model, **({} if model == MANTLE_MODEL else {"api_key": None, **AWS})}

    await _mantle(_RUST_ENTRY, server, **route)

    assert_served_natively(server)


@pytest.mark.asyncio
async def test_bedrock_mantle_route_sends_the_project_id_as_the_workspace_header(server: RecordingServer) -> None:
    await _mantle(
        _RUST_ENTRY,
        server,
        model="bedrock/mantle/anthropic.claude-opus-4-8",
        api_key=None,
        aws_bedrock_project_id="proj_abc123def456",
        **AWS,
    )

    [sent] = server.requests
    assert sent.headers["anthropic-workspace-id"] == "proj_abc123def456"
    assert "aws_bedrock_project_id" not in _OBJECT.validate_python(sent.body)


PLATFORM_MODEL: Final = "bedrock/claude_platform/claude-sonnet-4-5"
_PLATFORM_WIRE: Final = _OBJECT.validate_json(
    (Path(__file__).parent / "bedrock_claude_platform_python_wire.json").read_bytes()
)
_PLATFORM_HEADERS: Final = (
    "anthropic-beta",
    "anthropic-version",
    "anthropic-workspace-id",
    "authorization",
    "x-api-key",
)
_PLATFORM_ENVS: Final = (
    "ANTHROPIC_AWS_API_KEY",
    "ANTHROPIC_AWS_BASE_URL",
    "ANTHROPIC_AWS_API_BASE",
    "ANTHROPIC_AWS_WORKSPACE_ID",
    "ANTHROPIC_WORKSPACE_ID",
    "AWS_REGION",
    "AWS_REGION_NAME",
    "AWS_DEFAULT_REGION",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
)
_PLATFORM_TOOL: Final = {
    "name": "get_weather",
    "description": "w",
    "input_schema": {"type": "object", "properties": {"c": {"type": "string"}}},
}
_PLATFORM_AWS: Final = {
    "aws_access_key_id": "AKIDEXAMPLE",
    "aws_secret_access_key": "secret-example",
    "aws_region_name": "us-east-1",
}


@pytest.fixture
def no_platform_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _PLATFORM_ENVS:
        monkeypatch.delenv(name, raising=False)


async def _platform(server: RecordingServer, **kwargs: object) -> object:
    return await _RUST_ENTRY(
        **{
            "model": PLATFORM_MODEL,
            "messages": list(MESSAGES),
            "max_tokens": 64,
            "api_base": server.base_url,
            "workspace_id": "ws-1",
            "litellm_call_id": str(uuid.uuid4()),
            **kwargs,
        }
    )


def _platform_wire(request: RecordedRequest) -> dict[str, object]:
    headers: Final = {name: request.headers.get(name) for name in _PLATFORM_HEADERS}
    authorization: Final = headers["authorization"] or ""
    signed: Final = authorization.startswith("AWS4-HMAC-SHA256")
    scope: Final = authorization.split("Credential=", 1)[-1].split(",", 1)[0].split("/", 2)[-1]
    return {
        "path": request.path,
        "body": json.loads(request.raw_body),
        "headers": {**headers, "authorization": f"SigV4 {scope}" if signed else headers["authorization"]},
    }


_KEY: Final = {"api_key": "k"}
_CONTEXT_MANAGEMENT: Final = {"edits": [{"type": "clear_tool_uses_20250919"}]}


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_platform_env", "no_aws_credentials")
@pytest.mark.parametrize(
    ("case", "request_params", "env"),
    (
        pytest.param("auth_api_key", {"api_key": "k-explicit"}, {}, id="api-key"),
        pytest.param("auth_env_key", {}, {"ANTHROPIC_AWS_API_KEY": "k-env"}, id="env-key"),
        pytest.param(
            "auth_bearer_env",
            {"aws_region_name": "us-east-1"},
            {"AWS_BEARER_TOKEN_BEDROCK": "bedrock-bearer"},
            id="bedrock-bearer",
        ),
        pytest.param("auth_sigv4_params", _PLATFORM_AWS, {}, id="sigv4"),
        pytest.param(
            "auth_fwd_xapikey_sigv4",
            {**_PLATFORM_AWS, "extra_headers": {"x-api-key": "caller-key"}},
            {},
            id="forwarded-key-still-signed",
        ),
        pytest.param(
            "auth_fwd_authorization_key",
            {"api_key": "k1", "extra_headers": {"authorization": "Bearer caller"}},
            {},
            id="forwarded-authorization-beside-key",
        ),
        pytest.param(
            "auth_fwd_xapikey_and_key",
            {"api_key": "k1", "extra_headers": {"x-api-key": "caller-key"}},
            {},
            id="forwarded-key-wins",
        ),
        pytest.param(
            "ws_aws_workspace_id", {**_KEY, "workspace_id": None, "aws_workspace_id": "ws-aws"}, {}, id="aws-workspace"
        ),
        pytest.param(
            "ws_anthropic_workspace_id",
            {**_KEY, "workspace_id": None, "anthropic_workspace_id": "ws-ant"},
            {},
            id="anthropic-workspace",
        ),
        pytest.param(
            "ws_env", {**_KEY, "workspace_id": None}, {"ANTHROPIC_AWS_WORKSPACE_ID": "ws-env"}, id="env-workspace"
        ),
        pytest.param(
            "ws_header_and_param",
            {**_KEY, "extra_headers": {"anthropic-workspace-id": "ws-hdr"}},
            {},
            id="workspace-over-caller-header",
        ),
        pytest.param("ws_int", {**_KEY, "workspace_id": 123}, {}, id="numeric-workspace"),
        pytest.param("shape_context_management", {**_KEY, "context_management": _CONTEXT_MANAGEMENT}, {}, id="cm"),
        pytest.param(
            "shape_override_unsupported",
            {
                **_KEY,
                "context_management": _CONTEXT_MANAGEMENT,
                "temperature": 0.5,
                "claude_platform_unsupported_params": ["temperature"],
            },
            {},
            id="override-unsupported",
        ),
        pytest.param(
            "shape_override_keeps_cm",
            {**_KEY, "context_management": _CONTEXT_MANAGEMENT, "claude_platform_unsupported_params": []},
            {},
            id="override-keeps-cm",
        ),
        pytest.param(
            "shape_tools_cache_ttl",
            {**_KEY, "tools": [{**_PLATFORM_TOOL, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]},
            {},
            id="tool-cache-ttl",
        ),
        pytest.param(
            "shape_betas",
            {**_KEY, "extra_headers": {"anthropic-beta": "context-1m-2025-08-07,code-execution-2025-08-25"}},
            {},
            id="betas-unfiltered",
        ),
        pytest.param("shape_safeguards", {**_KEY, "safeguards": [{"type": "dangerous_tool_use"}]}, {}, id="safeguards"),
        pytest.param(
            "shape_thinking",
            {**_KEY, "thinking": {"type": "enabled", "budget_tokens": 1024}, "max_tokens": 2048},
            {},
            id="thinking",
        ),
        pytest.param("url_v1", {**_KEY, "api_base": "{base}/v1"}, {}, id="base-v1"),
        pytest.param("url_v1_messages", {**_KEY, "api_base": "{base}/v1/messages"}, {}, id="base-full-route"),
        pytest.param("url_env_base", {**_KEY, "api_base": None}, {"ANTHROPIC_AWS_BASE_URL": "{base}"}, id="env-base"),
    ),
)
async def test_claude_platform_sends_the_request_python_sends(
    server: RecordingServer,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    request_params: Mapping[str, object],
    env: Mapping[str, str],
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    for name, value in env.items():
        monkeypatch.setenv(name, value.format(base=server.base_url))
    sent_params: Final = {
        name: value.format(base=server.base_url) if isinstance(value, str) else value
        for name, value in request_params.items()
        if value is not None
    }
    workspace: Final = {} if request_params.get("workspace_id", "") is None else {"workspace_id": "ws-1"}
    api_base: Final = {} if "api_base" in request_params else {"api_base": server.base_url}

    response: Final = await _RUST_ENTRY(
        **{
            "model": PLATFORM_MODEL,
            "messages": list(MESSAGES),
            "max_tokens": 64,
            "litellm_call_id": str(uuid.uuid4()),
            **api_base,
            **workspace,
            **sent_params,
        }
    )

    [sent] = server.requests
    assert _platform_wire(sent) == _PLATFORM_WIRE[case]
    assert _public(response) == MESSAGES_RESPONSE
    assert_served_natively(server)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_platform_env")
async def test_claude_platform_falls_back_to_the_module_api_base(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    monkeypatch.setattr(litellm, "api_base", server.base_url)

    await _platform(server, api_base=None, api_key="k")

    [sent] = server.requests
    assert _platform_wire(sent) == _PLATFORM_WIRE["url_module_global"]
    assert_served_natively(server)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_platform_env")
@pytest.mark.parametrize("stream", (False, True), ids=("message", "stream"))
async def test_claude_platform_bills_the_claude_platform_row(server: RecordingServer, stream: bool) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE, events=MESSAGES_EVENTS if stream else ())
    billing: Final = _Billing()

    with rebound(litellm, "callbacks", [billing]):
        response: Final = await _platform(server, api_key="k", stream=stream)
        if stream:
            await _drain(response)
        await billing.wait_for(1)

    [billed] = billing.billed
    prompt_cost, completion_cost = litellm.cost_per_token(
        model="claude_platform/claude-sonnet-4-5",
        custom_llm_provider="bedrock",
        prompt_tokens=int(str(billed["prompt_tokens"])),
        completion_tokens=int(str(billed["completion_tokens"])),
    )
    assert_served_natively(server)
    assert billed["custom_llm_provider"] == "bedrock"
    assert math.isclose(float(str(billed["response_cost"])), prompt_cost + completion_cost)
    assert prompt_cost + completion_cost > 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_platform_env")
@pytest.mark.parametrize("stream", (False, True), ids=("message", "stream"))
async def test_claude_platform_bills_its_own_row_over_a_bedrock_row_for_its_region(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "bedrock/us-east-1/claude_platform/claude-sonnet-4-5",
        {"litellm_provider": "bedrock", "mode": "chat"},
    )
    model_cost_table.changed_in_place()
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE, events=MESSAGES_EVENTS if stream else ())
    billing: Final = _Billing()

    with rebound(litellm, "callbacks", [billing]):
        response: Final = await _platform(server, api_key="k", aws_region_name="us-east-1", stream=stream)
        if stream:
            await _drain(response)
        await billing.wait_for(1)

    [billed] = billing.billed
    prompt_cost, completion_cost = litellm.cost_per_token(
        model="claude_platform/claude-sonnet-4-5",
        custom_llm_provider="bedrock",
        prompt_tokens=int(str(billed["prompt_tokens"])),
        completion_tokens=int(str(billed["completion_tokens"])),
    )
    assert_served_natively(server)
    assert prompt_cost + completion_cost > 0
    assert math.isclose(float(str(billed["response_cost"])), prompt_cost + completion_cost)


@pytest.mark.asyncio
async def test_bedrock_invoke_bills_the_bedrock_row_for_its_region(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    invoked: Final = BEDROCK_MODEL.removeprefix("bedrock/")
    regional_input_cost: Final = 7e-06
    regional_output_cost: Final = 3e-05
    monkeypatch.setitem(
        litellm.model_cost,
        f"bedrock/us-east-1/{invoked}",
        {
            **litellm.model_cost[invoked],
            "input_cost_per_token": regional_input_cost,
            "output_cost_per_token": regional_output_cost,
        },
    )
    model_cost_table.changed_in_place()
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    billing: Final = _Billing()

    with rebound(litellm, "callbacks", [billing]):
        await _rust(server)
        await billing.wait_for(1)

    [billed] = billing.billed
    expected: Final = (
        int(str(billed["prompt_tokens"])) * regional_input_cost
        + int(str(billed["completion_tokens"])) * regional_output_cost
    )
    assert_served_natively(server)
    assert expected > 0
    assert math.isclose(float(str(billed["response_cost"])), expected)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_platform_env")
@pytest.mark.parametrize(
    ("route", "raised", "status"),
    (
        pytest.param({"workspace_id": None}, litellm.AuthenticationError, 401, id="missing-workspace"),
        pytest.param(
            {"workspace_id": None, "extra_headers": {"anthropic-workspace-id": "ws-hdr"}},
            litellm.AuthenticationError,
            401,
            id="caller-header-is-no-workspace",
        ),
        pytest.param({"api_base": None}, litellm.AuthenticationError, 401, id="missing-region"),
        pytest.param(
            {"api_base": None, "aws_region_name": "us-east-1.attacker.test/x?"}, ValueError, None, id="injected-region"
        ),
    ),
)
async def test_claude_platform_refusals_raise_what_python_raises(
    server: RecordingServer, route: Mapping[str, object], raised: type[Exception], status: int | None
) -> None:
    with pytest.raises(raised) as rust_raised:
        await _platform(server, api_key="k", **route)

    assert type(rust_raised.value) is raised
    assert getattr(rust_raised.value, "status_code", None) == status
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_platform_env")
async def test_claude_platform_missing_region_names_no_model_as_python_does(server: RecordingServer) -> None:
    with pytest.raises(litellm.AuthenticationError) as rust_raised:
        await _platform(server, api_key="k", api_base=None)

    assert getattr(rust_raised.value, "model", None) == ""
    assert server.requests == []


_DROPPED_CONTEXT_MANAGEMENT: Final = (
    "bedrock/claude_platform: dropping unsupported Messages API param(s) ('context_management',) from the request "
    "body; the Claude Platform on AWS endpoint rejects unknown fields. The request will proceed without them."
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_platform_env")
@pytest.mark.parametrize(
    ("request_params", "expected"),
    (
        pytest.param({}, [], id="nothing-dropped"),
        pytest.param({"context_management": _CONTEXT_MANAGEMENT}, [_DROPPED_CONTEXT_MANAGEMENT], id="default-drop"),
        pytest.param(
            {"context_management": _CONTEXT_MANAGEMENT, "claude_platform_unsupported_params": []},
            [],
            id="override-keeps-it",
        ),
        pytest.param(
            {"context_management": _CONTEXT_MANAGEMENT, "claude_platform_unsupported_params": "context_management"},
            [
                "bedrock/claude_platform: ignoring claude_platform_unsupported_params of type str; expected a list "
                "of param names. Using the default unsupported-param set.",
                _DROPPED_CONTEXT_MANAGEMENT,
            ],
            id="override-not-a-list",
        ),
    ),
)
async def test_claude_platform_warns_what_python_warns(
    server: RecordingServer, request_params: Mapping[str, object], expected: list[str]
) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    warnings: Final = _Warnings()
    logger: Final = logging.getLogger("LiteLLM")
    logger.addHandler(warnings)
    try:
        await _platform(server, api_key="k", **request_params)
    finally:
        logger.removeHandler(warnings)

    assert [message for message in warnings.messages if "claude_platform" in message] == expected
    assert_served_natively(server)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_platform_env")
async def test_claude_platform_upstream_failure_raises_the_bedrock_exception(server: RecordingServer) -> None:
    server.default_response = ResponseSpec(body=RATE_LIMITED, status=429)

    with pytest.raises(litellm.RateLimitError) as rust_raised:
        await _platform(server, api_key="k")

    assert rust_raised.value.status_code == 429
    assert getattr(rust_raised.value, "llm_provider", None) == "bedrock"
    assert "BedrockException" in str(rust_raised.value)
    assert_served_natively(server)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_platform_env", "no_aws_credentials")
async def test_claude_platform_signs_over_a_forwarded_authorization(server: RecordingServer) -> None:
    server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)

    await _platform(server, extra_headers={"authorization": "Bearer caller"}, **_PLATFORM_AWS)

    [sent] = server.requests
    assert _platform_wire(sent) == _PLATFORM_WIRE["auth_sigv4_params"]
    assert_served_natively(server)
