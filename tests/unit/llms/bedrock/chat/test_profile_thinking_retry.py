import asyncio
import binascii
import json
import logging
import struct
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final
from unittest.mock import MagicMock, patch
from urllib.parse import quote

import httpx
import pytest
import respx

import litellm
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
)
from litellm.types.llms.anthropic import (
    ANTHROPIC_FINE_GRAINED_TOOL_STREAMING_BETA_HEADER,
    ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
)

ACCOUNT: Final = "123456789012"
REGION: Final = "us-east-1"
HAIKU_5_5: Final = "anthropic.claude-haiku-5-5"
SONNET_4_5: Final = "anthropic.claude-sonnet-4-5-20250929-v1:0"
GPT_OSS: Final = "openai.gpt-oss-120b-1:0"
SONNET_PROFILE_ID: Final = "jqy2h5vdsnqk"
HAIKU_PROFILE_ARN: Final = f"arn:aws:bedrock:{REGION}:{ACCOUNT}:application-inference-profile/a5md7k8bk571"
SONNET_PROFILE_ARN: Final = f"arn:aws:bedrock:{REGION}:{ACCOUNT}:application-inference-profile/{SONNET_PROFILE_ID}"
GPT_OSS_PROFILE_ARN: Final = f"arn:aws:bedrock:{REGION}:{ACCOUNT}:application-inference-profile/g7p0ss120b01"
MISREPORTED_PROFILE_ARN: Final = f"arn:aws:bedrock:{REGION}:{ACCOUNT}:application-inference-profile/m1sr3p0rt3d1"
PROFILE_MODELS: Final = {
    HAIKU_PROFILE_ARN: HAIKU_5_5,
    SONNET_PROFILE_ARN: SONNET_4_5,
    GPT_OSS_PROFILE_ARN: GPT_OSS,
    MISREPORTED_PROFILE_ARN: SONNET_4_5,
}
ACCESS_KEY: Final = "TESTACCESSKEYID"
SECRET_KEY: Final = "test-secret-access-key"
DENIED_ACCESS_KEY: Final = "DENIEDACCESSKEYID"
BEARER_TOKEN: Final = "bedrock-api-key-for-tests"
STATIC_KEYS: Final = {"aws_access_key_id": ACCESS_KEY, "aws_secret_access_key": SECRET_KEY}
NO_STATIC_KEYS: Final = {"aws_access_key_id": None, "aws_secret_access_key": None}
INVOCATION_ROLE: Final = f"arn:aws:iam::{ACCOUNT}:role/invocation"
RUNTIME_HOST: Final = f"bedrock-runtime.{REGION}.amazonaws.com"
CONTROL_PLANE_HOST: Final = f"bedrock.{REGION}.amazonaws.com"
CONTROL_PLANE_ENDPOINT_HOST: Final = f"vpce-0a1b2c3d4e5f67890-abcdefgh.bedrock.{REGION}.vpce.amazonaws.com"
BUDGET_THINKING_REJECTION: Final = (
    r'{"message":"The model returned the following errors: \"thinking.type.enabled\" is not supported for this '
    r'model. Use \"thinking.type.adaptive\" and \"output_config.effort\" to control thinking behavior."}'
)
RUNTIME_ENDPOINT: Final = {"aws_bedrock_runtime_endpoint": f"https://{RUNTIME_HOST}"}
WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
NATIVE_OUTPUT_REJECTION: Final = b'{"message":"compilation exceeded limits: Schema is too complex"}'
JSON_SCHEMA_RESPONSE_FORMAT: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer",
        "schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
    },
}


def _converse_answer(text: str) -> Mapping[str, object]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }


def _event_stream_frame(event_type: str, payload: Mapping[str, object]) -> bytes:
    def header(name: str, value: str) -> bytes:
        return bytes([len(name)]) + name.encode() + bytes([7]) + struct.pack(">H", len(value)) + value.encode()

    frame_headers: Final = {":event-type": event_type, ":content-type": "application/json", ":message-type": "event"}
    headers: Final = b"".join(header(name, value) for name, value in frame_headers.items())
    body_bytes: Final = json.dumps(payload).encode()
    prelude: Final = struct.pack(">II", 12 + len(headers) + len(body_bytes) + 4, len(headers))
    frame: Final = prelude + struct.pack(">I", binascii.crc32(prelude)) + headers + body_bytes
    return frame + struct.pack(">I", binascii.crc32(frame))


CONVERSE_STREAM_ANSWER: Final = b"".join(
    (
        _event_stream_frame("messageStart", {"role": "assistant"}),
        _event_stream_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "hi"}}),
        _event_stream_frame("contentBlockStop", {"contentBlockIndex": 0}),
        _event_stream_frame("messageStop", {"stopReason": "end_turn"}),
        _event_stream_frame(
            "metadata", {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}
        ),
    )
)


def _body(request: httpx.Request) -> Mapping[str, object]:
    return json.loads(request.content)


def _model_fields(body: Mapping[str, object]) -> Mapping[str, object]:
    fields: Final = body.get("additionalModelRequestFields")
    return fields if isinstance(fields, dict) else {}


def _thinking_of(body: Mapping[str, object]) -> Mapping[str, object]:
    thinking: Final = _model_fields(body).get("thinking", body.get("thinking"))
    return thinking if isinstance(thinking, dict) else {}


def _fronts_sonnet(request: httpx.Request) -> bool:
    return SONNET_PROFILE_ID in request.url.path or "claude-sonnet" in request.url.path


def _rejects_budget_thinking(request: httpx.Request) -> bool:
    return _thinking_of(_body(request)).get("type") == "enabled" and not _fronts_sonnet(request)


def _runtime_answering(text: str) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        if _rejects_budget_thinking(request):
            return httpx.Response(400, content=BUDGET_THINKING_REJECTION.encode())
        if request.url.path.endswith("/converse-stream"):
            return httpx.Response(
                200, content=CONVERSE_STREAM_ANSWER, headers={"content-type": "application/vnd.amazon.eventstream"}
            )
        return httpx.Response(200, json=_converse_answer(text))

    return answer


def _runtime_rejecting_native_output(request: httpx.Request) -> httpx.Response:
    output_config: Final = _body(request).get("outputConfig")
    if isinstance(output_config, dict) and "textFormat" in output_config:
        return httpx.Response(400, content=NATIVE_OUTPUT_REJECTION)
    return _runtime_answering(json.dumps({"answer": "hi"}))(request)


def _profile_path(profile_arn: str) -> str:
    return f"/inference-profiles/{quote(profile_arn, safe='')}"


def _raw_path(request: httpx.Request) -> str:
    return request.url.raw_path.decode().partition("?")[0]


def _control_plane_at(host: str) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        model_id: Final = next(
            (model for arn, model in PROFILE_MODELS.items() if _raw_path(request) == _profile_path(arn)), None
        )
        if request.url.host != host or model_id is None:
            return httpx.Response(404, json={"message": f"no inference profile at {request.url}"})
        model_arn: Final = f"arn:aws:bedrock:{REGION}::foundation-model/{model_id}"
        return httpx.Response(200, json={"models": [{"modelArn": model_arn}]})

    return answer


_control_plane: Final = _control_plane_at(CONTROL_PLANE_HOST)


def _control_plane_denying(access_key: str) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        if f"Credential={access_key}/" in request.headers.get("authorization", ""):
            return httpx.Response(403, json={"message": "not authorized to perform: bedrock:GetInferenceProfile"})
        return _control_plane(request)

    return answer


def _deny(request: httpx.Request) -> httpx.Response:
    return httpx.Response(403, json={"message": "not authorized to perform: bedrock:GetInferenceProfile"})


def _time_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectTimeout("no answer", request=request)


def _fail(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, json={"message": "internal failure"})


@dataclass(frozen=True, slots=True)
class _Bedrock:
    lookups: respx.Route
    runtime: respx.Route

    def bodies(self) -> tuple[Mapping[str, object], ...]:
        return tuple(_body(call.request) for call in self.runtime.calls)

    def statuses(self) -> tuple[int, ...]:
        return tuple(call.response.status_code for call in self.runtime.calls)


def _bedrock(
    router: respx.MockRouter,
    lookup_answer: Callable[[httpx.Request], httpx.Response] = _control_plane,
    runtime_answer: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]] = _runtime_answering("hi"),
) -> _Bedrock:
    return _Bedrock(
        lookups=router.get(host__regex=r"^bedrock\.").mock(side_effect=lookup_answer),
        runtime=router.post(host=RUNTIME_HOST).mock(side_effect=runtime_answer),
    )


@pytest.fixture
def router(monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.MockRouter]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    with respx.mock(assert_all_called=False) as mocked:
        yield mocked


def _request(model: str, stream: bool, params: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4096,
        "stream": stream,
        "aws_region_name": REGION,
        **STATIC_KEYS,
        **params,
    }


async def _acomplete(model: str, params: Mapping[str, object], *, stream: bool = False) -> str:
    response: Final = await litellm.acompletion(**_request(model, stream, params))
    if stream:
        return "".join([chunk.choices[0].delta.content or "" async for chunk in response])
    return response.choices[0].message.content


def _complete(model: str, params: Mapping[str, object], *, asynchronous: bool = False, stream: bool = False) -> str:
    if asynchronous:
        return asyncio.run(_acomplete(model, params, stream=stream))
    response: Final = litellm.completion(**_request(model, stream, params))
    if stream:
        return "".join(chunk.choices[0].delta.content or "" for chunk in response)
    return response.choices[0].message.content


def _adaptive(effort: str | None) -> Mapping[str, object]:
    return {"thinking": {"type": "adaptive"}, **({"output_config": {"effort": effort}} if effort else {})}


def _summarized(effort: str) -> Mapping[str, object]:
    return {"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": effort}}


def _warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "GetInferenceProfile" in record.getMessage()
    )


MODES: Final = [
    pytest.param(False, False, id="sync"),
    pytest.param(True, False, id="async"),
    pytest.param(False, True, id="sync_stream"),
    pytest.param(True, True, id="async_stream"),
]


@pytest.mark.parametrize(("asynchronous", "stream"), MODES)
@pytest.mark.parametrize("route", ["bedrock/", "bedrock/converse/"])
@pytest.mark.parametrize(
    ("thinking_params", "budget"),
    [
        pytest.param({"reasoning_effort": "high"}, DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET, id="effort_high"),
        pytest.param({"thinking": {"type": "enabled", "budget_tokens": 2048}}, 2048, id="enabled_2048"),
    ],
)
def test_profile_that_rejects_budget_thinking_is_retried_as_the_claude_model_it_fronts(
    router: respx.MockRouter,
    route: str,
    thinking_params: Mapping[str, object],
    budget: int,
    asynchronous: bool,
    stream: bool,
) -> None:
    bedrock: Final = _bedrock(router)

    through_profile: Final = _complete(
        f"{route}{HAIKU_PROFILE_ARN}", thinking_params, asynchronous=asynchronous, stream=stream
    )
    through_model: Final = _complete(
        f"bedrock/converse/{HAIKU_5_5}", thinking_params, asynchronous=asynchronous, stream=stream
    )

    first, retry, named = bedrock.bodies()
    assert _thinking_of(first) == {"type": "enabled", "budget_tokens": budget}
    assert retry == named
    assert bedrock.statuses() == (400, 200, 200)
    assert (through_profile, through_model) == ("hi", "hi")
    (lookup,) = bedrock.lookups.calls
    assert lookup.request.url.host == CONTROL_PLANE_HOST
    assert _raw_path(lookup.request) == _profile_path(HAIKU_PROFILE_ARN)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("thinking_params", "budget"),
    [
        pytest.param({"reasoning_effort": "high"}, DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET, id="effort_high"),
        pytest.param({"thinking": {"type": "enabled", "budget_tokens": 2048}}, 2048, id="enabled_2048"),
    ],
)
def test_profile_fronting_a_model_that_takes_budget_thinking_sends_it_once_with_no_lookup(
    router: respx.MockRouter, thinking_params: Mapping[str, object], budget: int, asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router)

    answer: Final = _complete(f"bedrock/converse/{SONNET_PROFILE_ARN}", thinking_params, asynchronous=asynchronous)

    (body,) = bedrock.bodies()
    assert _model_fields(body) == {"thinking": {"type": "enabled", "budget_tokens": budget}}
    assert (answer, bedrock.statuses(), bedrock.lookups.call_count) == ("hi", (200,), 0)


@pytest.mark.parametrize(
    ("thinking_params", "retried_fields"),
    [
        *(
            pytest.param({"reasoning_effort": effort}, _summarized(output_effort), id=effort)
            for effort, output_effort in (
                ("minimal", "low"),
                ("low", "low"),
                ("medium", "medium"),
                ("high", "high"),
                ("xhigh", "xhigh"),
            )
        ),
        pytest.param({"thinking": {"type": "enabled", "budget_tokens": 2048}}, _adaptive("medium"), id="enabled_2048"),
        pytest.param({"thinking": {"type": "adaptive"}}, _adaptive(None), id="adaptive"),
        pytest.param(
            {
                "thinking": {"type": "enabled", "budget_tokens": 2048},
                "reasoning_effort": {"effort": "high", "summary": "detailed"},
            },
            _adaptive("high"),
            id="enabled_2048_with_effort_and_summary",
        ),
        pytest.param(
            {"reasoning_effort": "high", "output_config": {"effort": "low"}},
            _summarized("low"),
            id="caller_output_config_effort_wins",
        ),
    ],
)
def test_denied_lookup_retries_with_adaptive_thinking_at_the_effort_the_caller_asked_for(
    router: respx.MockRouter, thinking_params: Mapping[str, object], retried_fields: Mapping[str, object]
) -> None:
    bedrock: Final = _bedrock(router, _deny)

    answer: Final = _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", thinking_params)

    first, retry = bedrock.bodies()
    assert _thinking_of(first).get("type") == "enabled"
    assert _model_fields(retry) == retried_fields
    assert (answer, bedrock.statuses(), bedrock.lookups.call_count) == ("hi", (400, 200), 1)


def test_denied_lookup_retry_under_drop_params_drops_a_non_numeric_budget_and_adds_no_effort(
    router: respx.MockRouter,
) -> None:
    bedrock: Final = _bedrock(router, _deny)

    answer: Final = _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        {"thinking": {"type": "enabled", "budget_tokens": "lots"}, "drop_params": True},
    )

    _, retry = bedrock.bodies()
    assert _model_fields(retry) == _adaptive(None)
    assert (answer, bedrock.statuses()) == ("hi", (400, 200))


def test_denied_lookup_retry_keeps_the_thinking_fields_the_caller_set(router: respx.MockRouter) -> None:
    bedrock: Final = _bedrock(router, _deny)
    block_binding: Final = {"prefix_mismatch_behavior": "error"}

    _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        {
            "thinking": {
                "type": "enabled",
                "budget_tokens": 2048,
                "display": "summarized",
                "block_binding": block_binding,
            }
        },
    )

    _, retry = bedrock.bodies()
    assert _thinking_of(retry) == {"type": "adaptive", "display": "summarized", "block_binding": block_binding}


@pytest.mark.parametrize(
    "params",
    [pytest.param({}, id="lookup_denied"), pytest.param(RUNTIME_ENDPOINT, id="lookup_skipped")],
)
@pytest.mark.parametrize("display", ["summarized", "omitted"])
def test_retry_without_a_found_model_keeps_the_display_of_the_adaptive_thinking_the_caller_sent(
    router: respx.MockRouter, params: Mapping[str, object], display: str
) -> None:
    bedrock: Final = _bedrock(router, _deny)
    thinking: Final = {"type": "adaptive", "display": display}

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", {"thinking": thinking, **params})
    _complete(f"bedrock/converse/{HAIKU_5_5}", {"thinking": thinking})

    _, retry, named = bedrock.bodies()
    assert _model_fields(retry) == _model_fields(named) == {"thinking": thinking}
    assert bedrock.statuses() == (400, 200, 200)


@pytest.mark.parametrize("drop_params", [False, True], ids=["drop_params_off", "drop_params_on"])
@pytest.mark.parametrize(
    "extra",
    [
        pytest.param({"budget_tokens": 2048}, id="budget_tokens"),
        pytest.param({"cadence": "fast"}, id="unknown_key"),
        pytest.param({"effort": "high"}, id="effort"),
        pytest.param({"display": "verbose"}, id="invalid_display"),
        pytest.param({"block_binding": "error"}, id="malformed_block_binding"),
    ],
)
def test_retry_without_a_found_model_sends_only_the_type_and_a_valid_display_of_the_callers_adaptive_thinking(
    router: respx.MockRouter, extra: Mapping[str, object], drop_params: bool
) -> None:
    bedrock: Final = _bedrock(router, _deny)

    answer: Final = _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        {"thinking": {"type": "adaptive", "display": "summarized", **extra}, "drop_params": drop_params},
    )

    _, retry = bedrock.bodies()
    expected_display: Final = {} if "display" in extra else {"display": "summarized"}
    assert _model_fields(retry) == {"thinking": {"type": "adaptive", **expected_display}}
    assert (answer, bedrock.statuses()) == ("hi", (400, 200))


@pytest.mark.parametrize("behavior", ["error", "drop_block"])
def test_retry_without_a_found_model_keeps_the_callers_adaptive_block_binding(
    router: respx.MockRouter, behavior: str
) -> None:
    bedrock: Final = _bedrock(router, _deny)
    thinking: Final = {
        "type": "adaptive",
        "display": "summarized",
        "block_binding": {"prefix_mismatch_behavior": behavior},
    }

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", {"thinking": thinking})

    _, retry = bedrock.bodies()
    assert _thinking_of(retry) == thinking


@pytest.mark.parametrize(
    "params",
    [pytest.param({}, id="lookup_denied"), pytest.param(RUNTIME_ENDPOINT, id="lookup_skipped")],
)
def test_retry_without_a_found_model_drops_the_display_named_in_additional_drop_params(
    router: respx.MockRouter, params: Mapping[str, object]
) -> None:
    bedrock: Final = _bedrock(router, _deny)

    _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        {
            "thinking": {"type": "adaptive", "display": "summarized"},
            "additional_drop_params": ["thinking.display"],
            **params,
        },
    )

    _, retry = bedrock.bodies()
    assert _model_fields(retry) == {"thinking": {"type": "adaptive"}}


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_streamed_json_schema_retry_waits_only_the_stream_timeout(router: respx.MockRouter, asynchronous: bool) -> None:
    bedrock: Final = _bedrock(router, _deny)
    request: Final = {
        "reasoning_effort": "high",
        "response_format": JSON_SCHEMA_RESPONSE_FORMAT,
        "timeout": 61,
        "stream_timeout": 7,
    }

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", request, asynchronous=asynchronous, stream=True)
    _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        {**request, "base_model": f"bedrock/{HAIKU_5_5}"},
        asynchronous=asynchronous,
        stream=True,
    )

    _, retry, with_base_model = (call.request for call in bedrock.runtime.calls)
    assert retry.url.path.endswith("/converse-stream")
    assert retry.extensions["timeout"]["read"] == with_base_model.extensions["timeout"]["read"] == 7


@pytest.mark.parametrize(
    "budget",
    [
        1024,
        DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
        DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
        DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET - 1,
        DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
    ],
)
def test_denied_lookup_retry_sends_the_effort_the_named_model_gets_for_a_budget(
    router: respx.MockRouter, budget: int
) -> None:
    bedrock: Final = _bedrock(router, _deny)
    thinking: Final = {"thinking": {"type": "enabled", "budget_tokens": budget}}

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", thinking)
    _complete(f"bedrock/converse/{HAIKU_5_5}", thinking)

    _, retry, named = bedrock.bodies()
    assert _model_fields(retry) == _model_fields(named)


@pytest.mark.parametrize("lookup_answer", [_control_plane, _deny], ids=["found", "denied"])
def test_retry_on_a_rejecting_profile_sends_the_beta_its_block_binding_needs(
    router: respx.MockRouter, lookup_answer: Callable[[httpx.Request], httpx.Response]
) -> None:
    bedrock: Final = _bedrock(router, lookup_answer)
    thinking: Final = {"type": "enabled", "budget_tokens": 2048, "block_binding": {"prefix_mismatch_behavior": "error"}}

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", {"thinking": thinking})
    _complete(f"bedrock/converse/{HAIKU_5_5}", {"thinking": thinking})

    first, retry, named = bedrock.bodies()
    named_betas: Final = _model_fields(named).get("anthropic_beta")
    assert isinstance(named_betas, list) and ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER in named_betas
    assert "anthropic_beta" not in _model_fields(first)
    assert _model_fields(retry) == _model_fields(named)
    assert bedrock.statuses() == (400, 200, 200)
    if lookup_answer is _control_plane:
        assert retry == named


def test_denied_lookup_keeps_the_callers_betas_beside_the_thinking_beta_on_the_retry_and_later(
    router: respx.MockRouter,
) -> None:
    bedrock: Final = _bedrock(router, _deny)
    params: Final = {
        "thinking": {"type": "enabled", "budget_tokens": 2048, "block_binding": {"prefix_mismatch_behavior": "error"}},
        "anthropic_beta": [ANTHROPIC_FINE_GRAINED_TOOL_STREAMING_BETA_HEADER],
    }

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", params)
    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", params)
    _complete(f"bedrock/converse/{HAIKU_5_5}", params)

    _, retry, later, named = bedrock.bodies()
    named_betas: Final = _model_fields(named).get("anthropic_beta")
    assert isinstance(named_betas, list)
    assert {ANTHROPIC_FINE_GRAINED_TOOL_STREAMING_BETA_HEADER, ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER} <= set(
        named_betas
    )
    assert _model_fields(retry) == _model_fields(named)
    assert _model_fields(later) == _model_fields(named)
    assert bedrock.statuses() == (400, 200, 200, 200)


@pytest.mark.parametrize(
    "tool_params",
    [
        pytest.param({"tools": [WEATHER_TOOL], "parallel_tool_calls": False}, id="parallel_tool_calls_off"),
        pytest.param({"tools": [{**WEATHER_TOOL, "eager_input_streaming": True}]}, id="eager_input_streaming"),
    ],
)
def test_retry_as_the_found_model_sends_the_tool_settings_the_named_model_gets(
    router: respx.MockRouter, tool_params: Mapping[str, object]
) -> None:
    bedrock: Final = _bedrock(router)

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", {"reasoning_effort": "high", **tool_params})
    _complete(f"bedrock/converse/{HAIKU_5_5}", {"reasoning_effort": "high", **tool_params})

    _, retry, named = bedrock.bodies()
    assert retry == named


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_denied_lookup_warns_once_while_later_requests_go_straight_to_adaptive_thinking(
    router: respx.MockRouter, caplog: pytest.LogCaptureFixture, asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router, _deny)

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        answers: Final = tuple(
            _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", {"reasoning_effort": "high"}, asynchronous=asynchronous)
            for _ in range(3)
        )

    assert answers == ("hi", "hi", "hi")
    assert bedrock.statuses() == (400, 200, 200, 200)
    assert tuple(_model_fields(body) for body in bedrock.bodies()[1:]) == tuple(_summarized("high") for _ in range(3))
    (warning,) = _warnings(caplog)
    assert HAIKU_PROFILE_ARN in warning
    assert "HTTP 403" in warning


@pytest.mark.parametrize(
    ("profile_arn", "lookup_answer"),
    [
        pytest.param(HAIKU_PROFILE_ARN, _time_out, id="connect_timeout"),
        pytest.param(HAIKU_PROFILE_ARN, _fail, id="server_error"),
        pytest.param(GPT_OSS_PROFILE_ARN, _control_plane, id="profile_fronts_a_model_other_than_claude"),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_lookup_that_finds_no_claude_model_retries_with_adaptive_thinking(
    router: respx.MockRouter,
    profile_arn: str,
    lookup_answer: Callable[[httpx.Request], httpx.Response],
    asynchronous: bool,
) -> None:
    bedrock: Final = _bedrock(router, lookup_answer)

    answer: Final = _complete(
        f"bedrock/converse/{profile_arn}", {"reasoning_effort": "high"}, asynchronous=asynchronous
    )

    _, retry = bedrock.bodies()
    assert _model_fields(retry) == _summarized("high")
    assert (answer, bedrock.statuses(), bedrock.lookups.call_count) == ("hi", (400, 200), 1)


@pytest.mark.parametrize(
    ("deployment", "environment"),
    [
        pytest.param(
            {"api_base": f"https://{RUNTIME_HOST}", "api_key": BEARER_TOKEN, **NO_STATIC_KEYS},
            {},
            id="bearer_api_base",
        ),
        pytest.param({"aws_bedrock_runtime_endpoint": f"https://{RUNTIME_HOST}"}, {}, id="runtime_endpoint_param"),
        pytest.param({}, {"AWS_BEDROCK_RUNTIME_ENDPOINT": f"https://{RUNTIME_HOST}"}, id="runtime_endpoint_env"),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_deployment_on_its_own_runtime_endpoint_retries_with_adaptive_thinking_and_no_lookup(
    router: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    deployment: Mapping[str, object],
    environment: Mapping[str, str],
    asynchronous: bool,
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    bedrock: Final = _bedrock(router)

    answer: Final = _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}", {"reasoning_effort": "high", **deployment}, asynchronous=asynchronous
    )

    _, retry = bedrock.bodies()
    assert _model_fields(retry) == _summarized("high")
    assert (answer, bedrock.statuses(), bedrock.lookups.call_count) == ("hi", (400, 200), 0)


def test_bedrock_api_key_deployment_looks_up_the_profile_with_its_bearer_token(router: respx.MockRouter) -> None:
    bedrock: Final = _bedrock(router)

    answer: Final = _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        {"reasoning_effort": "high", "api_key": BEARER_TOKEN, **NO_STATIC_KEYS},
    )
    _complete(f"bedrock/converse/{HAIKU_5_5}", {"reasoning_effort": "high"})

    _, retry, named = bedrock.bodies()
    assert (answer, retry) == ("hi", named)
    (lookup,) = bedrock.lookups.calls
    assert lookup.request.url.host == CONTROL_PLANE_HOST
    assert lookup.request.headers["authorization"] == f"Bearer {BEARER_TOKEN}"


@pytest.mark.parametrize(
    "runtime",
    [
        pytest.param({}, id="regional_runtime"),
        pytest.param({"aws_bedrock_runtime_endpoint": f"https://{RUNTIME_HOST}"}, id="runtime_endpoint"),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_deployment_with_a_control_plane_endpoint_looks_up_the_profile_through_that_endpoint(
    router: respx.MockRouter, runtime: Mapping[str, object], asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router)
    endpoint_lookups: Final = router.get(host=CONTROL_PLANE_ENDPOINT_HOST).mock(
        side_effect=_control_plane_at(CONTROL_PLANE_ENDPOINT_HOST)
    )
    deployment: Final = {"aws_bedrock_control_plane_endpoint": f"https://{CONTROL_PLANE_ENDPOINT_HOST}", **runtime}

    answer: Final = _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}", {"reasoning_effort": "high", **deployment}, asynchronous=asynchronous
    )
    _complete(f"bedrock/converse/{HAIKU_5_5}", {"reasoning_effort": "high"})

    _, retry, named = bedrock.bodies()
    assert (answer, retry) == ("hi", named)
    assert (endpoint_lookups.call_count, bedrock.lookups.call_count) == (1, 0)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_later_request_on_a_profile_that_rejected_budget_thinking_skips_the_doomed_attempt(
    router: respx.MockRouter, asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router)
    _complete(f"bedrock/{HAIKU_PROFILE_ARN}", {"reasoning_effort": "high"}, asynchronous=asynchronous)

    later: Final = _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        {"thinking": {"type": "enabled", "budget_tokens": 2048}},
        asynchronous=asynchronous,
    )
    _complete(f"bedrock/converse/{HAIKU_5_5}", {"thinking": {"type": "enabled", "budget_tokens": 2048}})

    *_, later_body, named = bedrock.bodies()
    assert (later, later_body) == ("hi", named)
    assert bedrock.statuses() == (400, 200, 200, 200)
    assert bedrock.lookups.call_count == 1


async def _acost(model: str, params: Mapping[str, object], *, stream: bool) -> float:
    response: Final = await litellm.acompletion(**_request(model, stream, params))
    if not stream:
        return response._hidden_params["response_cost"]
    chunks: Final = [chunk async for chunk in response]
    return response.logging_obj.response_cost_calculator(litellm.stream_chunk_builder(chunks))


def _cost(model: str, params: Mapping[str, object], *, asynchronous: bool = False, stream: bool = False) -> float:
    if asynchronous:
        return asyncio.run(_acost(model, params, stream=stream))
    response: Final = litellm.completion(**_request(model, stream, params))
    if not stream:
        return response._hidden_params["response_cost"]
    return response.logging_obj.response_cost_calculator(litellm.stream_chunk_builder(list(response)))


BUDGET_THINKING: Final = {"thinking": {"type": "enabled", "budget_tokens": 2048}}


@pytest.mark.parametrize(("asynchronous", "stream"), MODES)
@pytest.mark.parametrize("route", ["bedrock/", "bedrock/converse/"])
def test_profile_with_no_base_model_is_billed_as_the_model_its_lookup_found(
    router: respx.MockRouter, route: str, asynchronous: bool, stream: bool
) -> None:
    _bedrock(router)

    retried: Final = _cost(f"{route}{HAIKU_PROFILE_ARN}", BUDGET_THINKING, asynchronous=asynchronous, stream=stream)
    later_without_thinking: Final = _cost(f"{route}{HAIKU_PROFILE_ARN}", {}, asynchronous=asynchronous, stream=stream)
    named: Final = _cost(f"bedrock/converse/{HAIKU_5_5}", BUDGET_THINKING, asynchronous=asynchronous, stream=stream)

    assert named > 0
    assert (retried, later_without_thinking) == pytest.approx((named, named))


@pytest.mark.parametrize(
    "runtime",
    [
        pytest.param({}, id="regional_runtime"),
        pytest.param({"aws_bedrock_runtime_endpoint": f"https://{RUNTIME_HOST}"}, id="runtime_endpoint"),
    ],
)
def test_profile_looked_up_through_its_own_control_plane_endpoint_is_billed_only_where_that_endpoint_is_set(
    router: respx.MockRouter, runtime: Mapping[str, object]
) -> None:
    _bedrock(router)
    router.get(host=CONTROL_PLANE_ENDPOINT_HOST).mock(side_effect=_control_plane_at(CONTROL_PLANE_ENDPOINT_HOST))
    deployment: Final = {"aws_bedrock_control_plane_endpoint": f"https://{CONTROL_PLANE_ENDPOINT_HOST}/", **runtime}
    profile: Final = f"bedrock/converse/{HAIKU_PROFILE_ARN}"

    retried: Final = _cost(profile, {**BUDGET_THINKING, **deployment})
    later_without_thinking: Final = _cost(profile, deployment)
    without_that_endpoint: Final = _cost(profile, runtime)
    named: Final = _cost(f"bedrock/converse/{HAIKU_5_5}", BUDGET_THINKING)

    assert named > 0
    assert (retried, later_without_thinking) == pytest.approx((named, named))
    assert not without_that_endpoint


def test_a_profile_looked_up_through_a_control_plane_endpoint_aws_does_not_serve_is_not_billed_from_that_answer(
    router: respx.MockRouter,
) -> None:
    gateway: Final = "bedrock-gateway.example.com"
    _bedrock(router)
    gateway_lookups: Final = router.get(host=gateway).mock(side_effect=_control_plane_at(gateway))
    deployment: Final = {"aws_bedrock_control_plane_endpoint": f"https://{gateway}"}
    profile: Final = f"bedrock/converse/{HAIKU_PROFILE_ARN}"

    retried: Final = _cost(profile, {**BUDGET_THINKING, **deployment})
    later_without_thinking: Final = _cost(profile, deployment)

    assert gateway_lookups.called
    assert not retried and not later_without_thinking


def _control_plane_listing(*regions: str) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        model_id: Final = next(
            (model for arn, model in PROFILE_MODELS.items() if _raw_path(request) == _profile_path(arn)), None
        )
        if model_id is None:
            return httpx.Response(404, json={"message": f"no inference profile at {request.url}"})
        listed: Final = [{"modelArn": f"arn:aws:bedrock:{region}::foundation-model/{model_id}"} for region in regions]
        return httpx.Response(200, json={"models": listed})

    return answer


@pytest.mark.parametrize(
    ("regions", "copied_from"),
    [
        pytest.param((REGION,), HAIKU_5_5, id="copy_of_the_model"),
        pytest.param(("us-east-1", "us-east-2", "us-west-2"), f"us.{HAIKU_5_5}", id="copy_of_the_us_profile"),
        pytest.param(("ap-northeast-1", "ap-northeast-3"), f"jp.{HAIKU_5_5}", id="copy_of_the_jp_profile"),
        pytest.param(("us-gov-west-1", "us-gov-east-1"), f"us-gov.{HAIKU_5_5}", id="copy_of_the_us_gov_profile"),
    ],
)
def test_profile_with_no_base_model_is_billed_as_the_profile_it_was_copied_from(
    router: respx.MockRouter, regions: tuple[str, ...], copied_from: str
) -> None:
    _bedrock(router, _control_plane_listing(*regions))

    retried: Final = _cost(f"bedrock/converse/{HAIKU_PROFILE_ARN}", BUDGET_THINKING)
    named: Final = _cost(f"bedrock/converse/{copied_from}", {})

    assert named > 0
    assert retried == pytest.approx(named)


@pytest.mark.parametrize(
    "registered_as",
    [
        HAIKU_PROFILE_ARN,
        f"bedrock/{HAIKU_PROFILE_ARN}",
        f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        f"converse/{HAIKU_PROFILE_ARN}",
    ],
)
def test_profile_lookup_never_outprices_a_price_registered_for_the_profile(
    router: respx.MockRouter, registered_as: str
) -> None:
    _bedrock(router)
    profile: Final = f"bedrock/converse/{HAIKU_PROFILE_ARN}"
    _cost(profile, BUDGET_THINKING)
    litellm.register_model(
        {
            registered_as: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.5,
                "output_cost_per_token": 0.25,
            }
        }
    )
    try:
        registered_price: Final = _cost(profile, {})
    finally:
        litellm.model_cost.pop(registered_as, None)

    assert registered_price == pytest.approx(0.5 + 0.25)


def test_a_profile_call_that_runs_another_model_through_model_id_is_billed_as_that_model(
    router: respx.MockRouter,
) -> None:
    _bedrock(router)
    profile: Final = f"bedrock/converse/{HAIKU_PROFILE_ARN}"
    _cost(profile, BUDGET_THINKING)
    looked_up: Final = _cost(profile, {})
    sonnet: Final = _cost(f"bedrock/converse/{SONNET_4_5}", {})

    through_the_profile_arn: Final = _cost(profile, {"model_id": HAIKU_PROFILE_ARN})
    through_another_model: Final = _cost(profile, {"model_id": SONNET_4_5})

    assert sonnet != pytest.approx(looked_up)
    assert (through_the_profile_arn, through_another_model) == pytest.approx((looked_up, sonnet))


def test_a_pass_through_call_on_a_looked_up_profile_is_billed_as_the_model_its_deployment_model_id_names(
    router: respx.MockRouter,
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.utils import ModelResponse, Usage

    _bedrock(router)
    profile: Final = f"bedrock/converse/{HAIKU_PROFILE_ARN}"
    _cost(profile, BUDGET_THINKING)

    def pass_through_cost(model_id: str) -> float | None:
        logging_obj: Final = Logging(
            model=profile,
            messages=[],
            stream=False,
            call_type="pass_through_endpoint",
            start_time=1.0,
            litellm_call_id=f"pass-through-{model_id}",
            function_id="pass-through",
        )
        logging_obj.update_environment_variables(
            model=profile, litellm_params={"model_id": model_id}, optional_params={}, custom_llm_provider="bedrock"
        )
        return logging_obj.response_cost_calculator(
            ModelResponse(model=profile, usage=Usage(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000))
        )

    def priced(model: str) -> float:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model, custom_llm_provider="bedrock", prompt_tokens=1000, completion_tokens=1000
        )
        return prompt_cost + completion_cost

    assert priced(HAIKU_5_5) != pytest.approx(priced(SONNET_4_5))
    assert (pass_through_cost(HAIKU_PROFILE_ARN), pass_through_cost(SONNET_4_5)) == pytest.approx(
        (priced(HAIKU_5_5), priced(SONNET_4_5))
    )


def test_a_direct_cost_estimate_for_a_profile_ignores_the_model_a_served_call_looked_up(
    router: respx.MockRouter,
) -> None:
    from litellm.exceptions import ModelNotMappedError
    from litellm.types.utils import ModelResponse, Usage

    _bedrock(router)
    profile: Final = f"bedrock/converse/{HAIKU_PROFILE_ARN}"

    def estimate() -> float:
        return litellm.completion_cost(
            completion_response=ModelResponse(
                model=profile, usage=Usage(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000)
            ),
            model=profile,
            custom_llm_provider="bedrock",
        )

    with pytest.raises(ModelNotMappedError) as before_the_lookup:
        estimate()
    served: Final = _cost(profile, BUDGET_THINKING)

    assert served > 0
    with pytest.raises(type(before_the_lookup.value)):
        estimate()


def test_profile_lookup_never_outprices_the_deployment_price_or_base_model_or_the_profile_row(
    router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bedrock(router)
    profile: Final = f"bedrock/converse/{HAIKU_PROFILE_ARN}"
    _cost(profile, BUDGET_THINKING)
    sonnet: Final = _cost(f"bedrock/converse/{SONNET_4_5}", {})

    deployment_price: Final = _cost(profile, {"input_cost_per_token": 0.2, "output_cost_per_token": 0.1})
    base_model: Final = _cost(profile, {"base_model": SONNET_4_5})
    profile_row_rates: Final = {"input_cost_per_token": 0.5, "output_cost_per_token": 0.25}
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {**litellm.model_cost, HAIKU_PROFILE_ARN: {"litellm_provider": "bedrock", "mode": "chat", **profile_row_rates}},
    )
    profile_row: Final = _cost(profile, {})

    assert (deployment_price, base_model, profile_row) == pytest.approx((0.2 + 0.1, sonnet, 0.5 + 0.25))


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({}, id="no_thinking"),
        pytest.param({"reasoning_effort": "none"}, id="effort_none"),
        pytest.param({"thinking": {"type": "disabled"}}, id="disabled"),
    ],
)
@pytest.mark.parametrize(
    "earlier_lookup",
    [None, _control_plane, _deny],
    ids=["fresh_profile", "after_a_rejection_and_a_found_model", "after_a_rejection_and_a_denied_lookup"],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_request_without_budget_thinking_goes_out_once_unchanged_and_makes_no_lookup(
    router: respx.MockRouter,
    params: Mapping[str, object],
    earlier_lookup: Callable[[httpx.Request], httpx.Response] | None,
    asynchronous: bool,
) -> None:
    bedrock: Final = _bedrock(router, earlier_lookup or _control_plane)
    if earlier_lookup is not None:
        _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", {"reasoning_effort": "high"}, asynchronous=asynchronous)
    calls_before: Final = bedrock.runtime.call_count
    lookups_before: Final = bedrock.lookups.call_count

    answer: Final = _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", params, asynchronous=asynchronous)
    _complete(f"bedrock/converse/{SONNET_PROFILE_ARN}", params)

    sent, on_an_untouched_profile = bedrock.bodies()[calls_before:]
    assert (answer, sent) == ("hi", on_an_untouched_profile)
    assert bedrock.statuses()[calls_before:] == (200, 200)
    assert bedrock.lookups.call_count == lookups_before


def test_concurrent_async_rejections_on_one_profile_share_one_lookup(router: respx.MockRouter) -> None:
    concurrent_requests: Final = 4
    rejections_arrived: Final = asyncio.Barrier(concurrent_requests)
    answer_runtime: Final = _runtime_answering("hi")

    async def reject_together(request: httpx.Request) -> httpx.Response:
        if _rejects_budget_thinking(request):
            await rejections_arrived.wait()
        return answer_runtime(request)

    bedrock: Final = _bedrock(router, runtime_answer=reject_together)

    async def complete_together() -> tuple[str, ...]:
        answers: Final = await asyncio.wait_for(
            asyncio.gather(
                *(
                    _acomplete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", {"reasoning_effort": "high"})
                    for _ in range(concurrent_requests)
                )
            ),
            timeout=30,
        )
        return (*answers, await _acomplete(f"bedrock/converse/{HAIKU_5_5}", {"reasoning_effort": "high"}))

    answers: Final = asyncio.run(complete_together())

    *retries, named = bedrock.bodies()[concurrent_requests:]
    assert answers == tuple("hi" for _ in range(concurrent_requests + 1))
    assert bedrock.statuses() == (*(400 for _ in range(concurrent_requests)), *(200 for _ in retries), 200)
    assert retries == [named for _ in range(concurrent_requests)]
    assert bedrock.lookups.call_count == 1


@pytest.mark.parametrize(
    ("status", "body", "error_type"),
    [
        pytest.param(
            400,
            b'{"message":"The model returned the following errors: top_k is not supported for this model."}',
            litellm.BadRequestError,
            id="another_unsupported_field",
        ),
        pytest.param(
            400,
            b'{"message":"thinking.type.enabled requires thinking.budget_tokens to be at least 1024"}',
            litellm.BadRequestError,
            id="malformed_budget_thinking",
        ),
        pytest.param(500, BUDGET_THINKING_REJECTION.encode(), litellm.ServiceUnavailableError, id="server_error"),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_failure_other_than_the_budget_thinking_rejection_reaches_the_caller_with_no_retry_or_lookup(
    router: respx.MockRouter, status: int, body: bytes, error_type: type[Exception], asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router, runtime_answer=lambda request: httpx.Response(status, content=body))

    with pytest.raises(error_type) as raised:
        _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", {"reasoning_effort": "high"}, asynchronous=asynchronous)

    assert body.decode() in str(raised.value)
    assert (bedrock.runtime.call_count, bedrock.lookups.call_count) == (1, 0)


@pytest.mark.parametrize(
    ("model", "params"),
    [
        pytest.param(
            f"bedrock/converse/{HAIKU_PROFILE_ARN}",
            {"base_model": SONNET_4_5, "reasoning_effort": "high"},
            id="base_model",
        ),
        pytest.param(
            f"bedrock/converse/{HAIKU_PROFILE_ARN}",
            {"model_info": {"base_model": SONNET_4_5}, "reasoning_effort": "high"},
            id="model_info_base_model",
        ),
        pytest.param(
            f"bedrock/converse_like/{HAIKU_PROFILE_ARN}",
            {"api_base": f"https://{RUNTIME_HOST}", "reasoning_effort": "high"},
            id="converse_like_route",
        ),
    ],
)
def test_budget_thinking_rejection_reaches_the_caller_when_the_deployment_names_its_model_or_skips_converse(
    router: respx.MockRouter, model: str, params: Mapping[str, object]
) -> None:
    bedrock: Final = _bedrock(router)

    with pytest.raises(litellm.BadRequestError) as raised:
        _complete(model, params)

    assert "thinking.type.enabled" in str(raised.value)
    assert (bedrock.runtime.call_count, bedrock.lookups.call_count) == (1, 0)


@pytest.mark.parametrize(
    ("profile_arn", "lookup_answer", "params"),
    [
        pytest.param(
            MISREPORTED_PROFILE_ARN,
            _control_plane,
            {"reasoning_effort": "high"},
            id="found_model_mapping_still_sends_budget_thinking",
        ),
        pytest.param(
            HAIKU_PROFILE_ARN,
            _deny,
            {"extra_body": {"thinking": {"type": "enabled", "budget_tokens": 2048}}},
            id="budget_thinking_sent_raw_past_the_adaptive_rewrite",
        ),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_profile_still_rejecting_after_its_one_retry_gives_the_caller_the_rejection(
    router: respx.MockRouter,
    profile_arn: str,
    lookup_answer: Callable[[httpx.Request], httpx.Response],
    params: Mapping[str, object],
    asynchronous: bool,
) -> None:
    bedrock: Final = _bedrock(router, lookup_answer)

    with pytest.raises(litellm.BadRequestError) as raised:
        _complete(f"bedrock/converse/{profile_arn}", params, asynchronous=asynchronous)

    assert "thinking.type.enabled" in str(raised.value)
    assert (bedrock.statuses(), bedrock.lookups.call_count) == ((400, 400), 1)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_native_output_rejection_inside_the_retry_falls_back_to_the_json_tool_of_the_found_model(
    router: respx.MockRouter, asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router, runtime_answer=_runtime_rejecting_native_output)
    request: Final = {"reasoning_effort": "high", "response_format": JSON_SCHEMA_RESPONSE_FORMAT}

    through_profile: Final = _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", request, asynchronous=asynchronous)
    profile_calls: Final = bedrock.runtime.call_count
    through_model: Final = _complete(f"bedrock/converse/{HAIKU_5_5}", request, asynchronous=asynchronous)

    retried: Final = bedrock.bodies()[1:profile_calls]
    named: Final = bedrock.bodies()[profile_calls:]
    assert json.loads(through_profile) == json.loads(through_model) == {"answer": "hi"}
    assert retried == named
    assert bedrock.statuses() == (400, 400, 200, 400, 200)
    assert bedrock.lookups.call_count == 1


@pytest.mark.parametrize(("asynchronous", "stream"), MODES)
def test_denied_lookup_retry_answers_json_schema_with_bedrocks_native_output(
    router: respx.MockRouter, asynchronous: bool, stream: bool
) -> None:
    bedrock: Final = _bedrock(router, _deny)
    request: Final = {"reasoning_effort": "high", "response_format": JSON_SCHEMA_RESPONSE_FORMAT}

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", request, asynchronous=asynchronous, stream=stream)
    _complete(f"bedrock/converse/{HAIKU_5_5}", request, asynchronous=asynchronous, stream=stream)

    first, retry, named = bedrock.bodies()
    assert "outputConfig" not in first
    assert (retry["outputConfig"], _model_fields(retry)) == (named["outputConfig"], _summarized("high"))
    assert "toolConfig" not in retry
    assert bedrock.runtime.calls[1].request.url.path.endswith("/converse-stream") is stream


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_native_output_rejection_inside_the_denied_lookup_retry_falls_back_to_the_json_tool(
    router: respx.MockRouter, asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router, _deny, runtime_answer=_runtime_rejecting_native_output)
    request: Final = {"reasoning_effort": "high", "response_format": JSON_SCHEMA_RESPONSE_FORMAT}

    answer: Final = _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", request, asynchronous=asynchronous)

    _, native, tool = bedrock.bodies()
    assert "textFormat" in native["outputConfig"]
    assert ("outputConfig" in tool, "toolConfig" in tool) == (False, True)
    assert _model_fields(tool) == _model_fields(native) == _summarized("high")
    assert (json.loads(answer), bedrock.statuses()) == ({"answer": "hi"}, (400, 400, 200))


@pytest.mark.parametrize(
    "native_output_flag", ["supports_bedrock_native_structured_output", "supports_native_structured_output"]
)
def test_denied_lookup_retry_keeps_the_json_tool_when_the_deployment_turns_native_output_off(
    router: respx.MockRouter, native_output_flag: str
) -> None:
    bedrock: Final = _bedrock(router, _deny)
    request: Final = {
        "reasoning_effort": "high",
        "response_format": JSON_SCHEMA_RESPONSE_FORMAT,
        "model_info": {native_output_flag: False},
    }

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", request)
    _complete(
        f"bedrock/converse/{HAIKU_5_5}",
        {
            **request,
            "model_info": dict.fromkeys(
                ("supports_native_structured_output", "supports_bedrock_native_structured_output"), False
            ),
        },
    )

    _, retry, named = bedrock.bodies()
    assert ("outputConfig" in retry, retry["toolConfig"]) == (False, named["toolConfig"])
    assert bedrock.statuses() == (400, 200, 200)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_deployment_that_opts_out_of_native_output_keeps_the_json_tool_in_the_retry(
    router: respx.MockRouter, asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router)
    request: Final = {
        "reasoning_effort": "high",
        "response_format": JSON_SCHEMA_RESPONSE_FORMAT,
        "model_info": {"supports_bedrock_native_structured_output": False},
    }

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", request, asynchronous=asynchronous)
    _complete(f"bedrock/converse/{HAIKU_5_5}", request, asynchronous=asynchronous)

    _, retried, named = bedrock.bodies()
    assert "toolConfig" in named
    assert retried == named
    assert (bedrock.statuses(), bedrock.lookups.call_count) == ((400, 200, 200), 1)


def test_async_request_skipping_the_doomed_attempt_waits_for_its_lookup_without_holding_a_thread(
    router: respx.MockRouter,
) -> None:
    budget_thinking: Final = {"thinking": {"type": "enabled", "budget_tokens": 2048}}
    deny_or_find: Final = _control_plane_denying(DENIED_ACCESS_KEY)

    async def complete_in_turn() -> tuple[_Bedrock, str]:
        loop: Final = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))

        def look_up_once_the_default_executor_runs_a_job(request: httpx.Request) -> httpx.Response:
            asyncio.run_coroutine_threadsafe(asyncio.to_thread(str, "default executor"), loop).result(timeout=30)
            return deny_or_find(request)

        bedrock: Final = _bedrock(router, look_up_once_the_default_executor_runs_a_job)
        await _acomplete(
            f"bedrock/converse/{HAIKU_PROFILE_ARN}", {**budget_thinking, "aws_access_key_id": DENIED_ACCESS_KEY}
        )
        skipping: Final = await _acomplete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", budget_thinking)
        await _acomplete(f"bedrock/converse/{HAIKU_5_5}", budget_thinking)
        return bedrock, skipping

    bedrock, skipping = asyncio.run(complete_in_turn())

    *_, skipping_body, named = bedrock.bodies()
    assert (skipping, skipping_body) == ("hi", named)
    assert bedrock.statuses() == (400, 200, 200, 200)
    assert bedrock.lookups.call_count == 2


def _assumed_role_keys_by_team(
    *, RoleArn: str, RoleSessionName: str, Tags: Sequence[Mapping[str, str]] = (), ExternalId: str | None = None
) -> Mapping[str, object]:
    denied: Final = {"Key": "user_api_key_team_alias", "Value": "team-one"} in Tags
    return {
        "Credentials": {
            "AccessKeyId": DENIED_ACCESS_KEY if denied else ACCESS_KEY,
            "SecretAccessKey": "denied-secret" if denied else SECRET_KEY,
            "SessionToken": "assumed-token",
            "Expiration": datetime(2099, 1, 1, tzinfo=timezone.utc),
        }
    }


def test_role_session_tagged_from_the_request_metadata_looks_up_with_its_own_credentials(
    router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "bedrock_session_tag_fields", ["user_api_key_team_alias"])
    sts: Final = MagicMock()
    sts.assume_role.side_effect = _assumed_role_keys_by_team
    bedrock: Final = _bedrock(router, _control_plane_denying(DENIED_ACCESS_KEY))

    with patch("boto3.client", return_value=sts):
        answers: Final = tuple(
            _complete(
                f"bedrock/converse/{HAIKU_PROFILE_ARN}",
                {
                    "reasoning_effort": "high",
                    "aws_role_name": INVOCATION_ROLE,
                    "metadata": {"request_id": f"request-from-{team}", "user_api_key_team_alias": team},
                    **NO_STATIC_KEYS,
                },
            )
            for team in ("team-one", "team-two")
        )
    _complete(f"bedrock/converse/{HAIKU_5_5}", {"reasoning_effort": "high"})

    _, denied_retry, permitted, named = bedrock.bodies()
    assert answers == ("hi", "hi")
    assert _model_fields(denied_retry) == _summarized("high")
    assert permitted == named
    assert [
        call.request.headers["authorization"].partition("Credential=")[2].partition("/")[0]
        for call in bedrock.lookups.calls
    ] == [DENIED_ACCESS_KEY, ACCESS_KEY]


@pytest.mark.parametrize(("lookup_answer", "denied"), [(_control_plane, False), (_deny, True)], ids=["found", "denied"])
def test_responses_api_reasoning_effort_carries_into_the_retry(
    router: respx.MockRouter, lookup_answer: Callable[[httpx.Request], httpx.Response], denied: bool
) -> None:
    bedrock: Final = _bedrock(router, lookup_answer)

    def respond(model: str) -> None:
        litellm.responses(
            model=model,
            input="hi",
            reasoning={"effort": "low", "summary": "auto"},
            max_output_tokens=4096,
            aws_region_name=REGION,
            **STATIC_KEYS,
        )

    respond(f"bedrock/converse/{HAIKU_PROFILE_ARN}")
    respond(f"bedrock/converse/{HAIKU_5_5}")

    first, retry, named = bedrock.bodies()
    assert _thinking_of(first) == {"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET}
    assert bedrock.statuses() == (400, 200, 200)
    if denied:
        assert _model_fields(retry) == _model_fields(named)
    else:
        assert retry == named


@pytest.mark.parametrize("route", ["bedrock/", "bedrock/converse/"])
def test_anthropic_messages_on_a_rejecting_profile_is_retried_as_the_claude_model_it_fronts(
    router: respx.MockRouter, route: str
) -> None:
    bedrock: Final = _bedrock(router)

    async def send(model: str) -> None:
        await litellm.anthropic_messages(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=4096,
            thinking={"type": "enabled", "budget_tokens": 2048},
            aws_region_name=REGION,
            litellm_router=litellm.Router(),
            **STATIC_KEYS,
        )

    asyncio.run(send(f"{route}{HAIKU_PROFILE_ARN}"))
    asyncio.run(send(f"bedrock/converse/{HAIKU_5_5}"))

    _, retry, named = bedrock.bodies()
    assert retry == named
    assert bedrock.statuses() == (400, 200, 200)
    assert bedrock.lookups.call_count == 1


def test_async_request_with_an_invalid_provider_param_gets_the_sync_error_and_makes_no_lookup(
    router: respx.MockRouter,
) -> None:
    bedrock: Final = _bedrock(router)
    rejected: Final = {"custom_llm_provider": "bedrock", "aws_region_name": 5, "reasoning_effort": "high"}

    with pytest.raises(litellm.BadRequestError) as sync_error:
        _complete(HAIKU_PROFILE_ARN, rejected)
    with pytest.raises(litellm.BadRequestError) as async_error:
        _complete(HAIKU_PROFILE_ARN, rejected, asynchronous=True)

    assert str(async_error.value) == str(sync_error.value)
    assert "aws_region_name" in str(async_error.value)
    assert bedrock.lookups.call_count == 0


@pytest.mark.parametrize("lookup_answer", [_control_plane, _deny], ids=["found", "denied"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_retry_keeps_the_deployments_user_continue_message_and_extra_body(
    router: respx.MockRouter, lookup_answer: Callable[[httpx.Request], httpx.Response], asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router, lookup_answer)
    guardrail: Final = {"guardrailIdentifier": "gr-profile", "guardrailVersion": "3"}

    answer: Final = _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        {
            "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello"}],
            "user_continue_message": {"role": "user", "content": "Please go on."},
            "extra_body": {"guardrailConfig": guardrail},
        },
        asynchronous=asynchronous,
    )

    assert answer == "hi"
    assert bedrock.statuses() == (400, 200)
    assert [(body["messages"][-1], body.get("guardrailConfig")) for body in bedrock.bodies()] == [
        ({"role": "user", "content": [{"text": "Please go on."}]}, guardrail),
        ({"role": "user", "content": [{"text": "Please go on."}]}, guardrail),
    ]


def _carries_reasoning(message: Mapping[str, object]) -> bool:
    content: Final = message["content"]
    return isinstance(content, list) and any("reasoningContent" in block for block in content)


def _runtime_rejecting_signed_thinking(request: httpx.Request) -> httpx.Response:
    if _rejects_budget_thinking(request):
        return httpx.Response(400, content=BUDGET_THINKING_REJECTION.encode())
    if any(map(_carries_reasoning, _body(request)["messages"])):
        return httpx.Response(
            400, json={"message": "The model returned the following errors: invalid encrypted reasoning"}
        )
    return _runtime_answering("hi")(request)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_denied_lookup_retry_resends_without_the_signed_thinking_the_profile_rejects(
    router: respx.MockRouter, asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router, _deny, _runtime_rejecting_signed_thinking)
    signed: Final = {"type": "thinking", "thinking": "Greet them back.", "signature": "signed-elsewhere"}

    answer: Final = _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        {
            "reasoning_effort": "high",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Hello", "thinking_blocks": [signed]},
                {"role": "user", "content": "And now?"},
            ],
        },
        asynchronous=asynchronous,
    )

    _, adaptive, resent = bedrock.bodies()
    assert answer == "hi"
    assert bedrock.statuses() == (400, 400, 200)
    assert [any(map(_carries_reasoning, body["messages"])) for body in bedrock.bodies()] == [True, True, False]
    assert _model_fields(adaptive) == _model_fields(resent) == _summarized("high")
