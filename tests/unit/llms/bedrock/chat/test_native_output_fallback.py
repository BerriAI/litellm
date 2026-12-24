import asyncio
import json
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import count
from typing import Final

import pytest

from litellm.litellm_core_utils.litellm_logging import Logging, get_standard_logging_object_payload
from litellm.llms.bedrock.chat.native_output_fallback import NativeOutputAttemptResult, call_with_native_output_fallback
from litellm.llms.bedrock.common_utils import BedrockError, NativeOutputFallback
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.types.utils import ModelResponse

_MODEL: Final = "us.anthropic.claude-opus-4-8"
_FALLBACK: Final = NativeOutputFallback(
    optional_params={"tools": "json_tool_call"}, litellm_params={"model_info": {"opted_out": True}}
)
_NATIVE_RETRY_WITH_STRICT_TOOLS: Final = NativeOutputFallback(
    optional_params={
        "tools": (
            {"function": {"name": "json_schema", "strict": True}},
            {"function": {"name": "custom", "strict": True}},
        )
    },
    litellm_params={
        "model_info": {
            "supports_native_structured_output": False,
            "supports_bedrock_native_structured_output": False,
        }
    },
)
_COMPOSED_FALLBACK: Final = NativeOutputFallback(
    optional_params={"tools": [{"function": {"name": "json_schema"}}, {"function": {"name": "custom"}}]},
    litellm_params=_NATIVE_RETRY_WITH_STRICT_TOOLS.litellm_params,
)
_REJECTION: Final = BedrockError(
    status_code=400,
    message='{"message":"The model returned the following errors: output_config.format: Extra inputs are not permitted"}',
)
_CONFIG_REJECTION: Final = BedrockError(
    status_code=400,
    message='{"message":"The model returned the following errors: output_config: Extra inputs are not permitted"}',
)
_GRAMMAR_REJECTION: Final = BedrockError(
    status_code=400,
    message='{"message":"The model returned the following errors: The compiled grammar is too large, which would cause '
    'performance issues. Simplify your tool schemas or reduce the number of strict tools."}',
)
_SCHEMA_REFUSAL: Final = BedrockError(
    status_code=400, message='{"message":"output_config.format.schema: pattern is too complex for structured output"}'
)
_OTHER_400: Final = BedrockError(status_code=400, message='{"message":"messages.0.content: Field required"}')


@dataclass(slots=True)
class ScriptedBedrock:
    errors: tuple[BedrockError | None, ...]
    asynchronous: bool
    sent: tuple[NativeOutputFallback | None, ...] = ()

    def _answer(self, error: BedrockError | None) -> ModelResponse:
        if error is not None:
            raise error
        return ModelResponse(id=f"answer-{len(self.sent)}")

    async def _answer_later(self, error: BedrockError | None) -> ModelResponse:
        await asyncio.sleep(0)
        return self._answer(error)

    def __call__(self, fallback: NativeOutputFallback | None) -> NativeOutputAttemptResult:
        self.sent = (*self.sent, fallback)
        error: Final = self.errors[len(self.sent) - 1]
        return self._answer_later(error) if self.asynchronous else self._answer(error)


def _resolve(result: NativeOutputAttemptResult) -> object:
    if isinstance(result, Coroutine):
        return asyncio.run(result)
    return result


def _call(bedrock: ScriptedBedrock, fallback: NativeOutputFallback | None) -> object:
    return _resolve(call_with_native_output_fallback(bedrock, None if fallback is None else lambda: fallback, _MODEL))


_MODES: Final = pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])


@_MODES
@pytest.mark.parametrize(
    "rejection",
    [_REJECTION, _CONFIG_REJECTION, _GRAMMAR_REJECTION],
    ids=["format_not_permitted", "config_not_permitted", "compiled_grammar_too_large"],
)
def test_a_native_output_rejection_is_sent_again_once_with_the_fallback_params(
    asynchronous: bool, rejection: BedrockError
) -> None:
    bedrock: Final = ScriptedBedrock(errors=(rejection, None), asynchronous=asynchronous)

    response: Final = _call(bedrock, _FALLBACK)

    assert isinstance(response, ModelResponse) and response.id == "answer-2"
    assert bedrock.sent == (None, _FALLBACK)


@_MODES
def test_a_second_native_output_rejection_reaches_the_caller(asynchronous: bool) -> None:
    bedrock: Final = ScriptedBedrock(errors=(_REJECTION, _REJECTION), asynchronous=asynchronous)

    with pytest.raises(BedrockError):
        _call(bedrock, _FALLBACK)

    assert len(bedrock.sent) == 2


@_MODES
def test_a_grammar_rejection_after_a_native_retry_reaches_the_caller_without_strict_tools_fallback(
    asynchronous: bool,
) -> None:
    bedrock: Final = ScriptedBedrock(errors=(_GRAMMAR_REJECTION, _GRAMMAR_REJECTION), asynchronous=asynchronous)

    with pytest.raises(BedrockError) as raised:
        _resolve(call_with_native_output_fallback(bedrock, lambda: _FALLBACK, _MODEL))

    assert raised.value is _GRAMMAR_REJECTION
    assert bedrock.sent == (None, _FALLBACK)


@_MODES
@pytest.mark.parametrize(
    ("error", "fallback"),
    [(_OTHER_400, _FALLBACK), (_REJECTION, None)],
    ids=["other_400", "no_fallback"],
)
def test_no_second_request_without_both_a_rejection_and_a_fallback(
    asynchronous: bool, error: BedrockError, fallback: NativeOutputFallback | None
) -> None:
    bedrock: Final = ScriptedBedrock(errors=(error,), asynchronous=asynchronous)

    with pytest.raises(BedrockError) as raised:
        _call(bedrock, fallback)

    assert raised.value is error
    assert bedrock.sent == (None,)


@_MODES
def test_a_rejection_reaches_the_caller_when_the_retry_would_send_native_output_again(asynchronous: bool) -> None:
    bedrock: Final = ScriptedBedrock(errors=(_REJECTION,), asynchronous=asynchronous)

    with pytest.raises(BedrockError) as raised:
        _resolve(call_with_native_output_fallback(bedrock, lambda: None, _MODEL))

    assert raised.value is _REJECTION
    assert bedrock.sent == (None,)


# Bedrock's 403 for a role without the streaming action, seen live on us.anthropic.claude-sonnet-5 on 2026-11-06
_STREAM_PERMISSION_DENIAL: Final = BedrockError(
    status_code=403,
    message='{"Message":"User: arn:aws:sts::123456789012:assumed-role/invoke-only/qa is not authorized to perform: '
    "bedrock:InvokeModelWithResponseStream on resource: arn:aws:bedrock:us-west-2:123456789012:inference-profile/"
    "us.anthropic.claude-sonnet-5 because no identity-based policy allows the "
    'bedrock:InvokeModelWithResponseStream action"}',
)
_INVOKE_PERMISSION_DENIAL: Final = BedrockError(
    status_code=403,
    message='{"Message":"User: arn:aws:sts::123456789012:assumed-role/no-bedrock/qa is not authorized to perform: '
    'bedrock:InvokeModel because no identity-based policy allows the bedrock:InvokeModel action"}',
)
_BUFFERED_NATIVE_STREAM: Final = NativeOutputFallback(
    optional_params={"outputConfig": "native", "fake_stream": True}, litellm_params={}
)


def _buffered(fallback: NativeOutputFallback) -> NativeOutputFallback:
    return NativeOutputFallback(
        optional_params={**fallback.optional_params, "fake_stream": True}, litellm_params=fallback.litellm_params
    )


def _call_with_buffered_stream_fallback(
    bedrock: ScriptedBedrock, fallback: NativeOutputFallback | None, buffered_stream_fallback: NativeOutputFallback
) -> object:
    return _resolve(
        call_with_native_output_fallback(
            bedrock,
            None if fallback is None else lambda: fallback,
            _MODEL,
            buffered_stream_fallback=lambda: buffered_stream_fallback,
        )
    )


@_MODES
def test_a_denied_native_stream_is_sent_again_once_as_a_buffered_native_request(
    asynchronous: bool, caplog: pytest.LogCaptureFixture
) -> None:
    bedrock: Final = ScriptedBedrock(errors=(_STREAM_PERMISSION_DENIAL, None), asynchronous=asynchronous)

    with caplog.at_level("WARNING", logger="LiteLLM"):
        response: Final = _call_with_buffered_stream_fallback(bedrock, _FALLBACK, _BUFFERED_NATIVE_STREAM)

    assert isinstance(response, ModelResponse) and response.id == "answer-2"
    assert bedrock.sent == (None, _BUFFERED_NATIVE_STREAM)
    assert "bedrock:InvokeModelWithResponseStream" in caplog.text and _MODEL in caplog.text


@_MODES
def test_a_buffered_native_request_bedrock_rejects_is_sent_again_buffered_with_the_fallback_params(
    asynchronous: bool,
) -> None:
    bedrock: Final = ScriptedBedrock(
        errors=(_STREAM_PERMISSION_DENIAL, _GRAMMAR_REJECTION, None), asynchronous=asynchronous
    )

    response: Final = _call_with_buffered_stream_fallback(bedrock, _FALLBACK, _BUFFERED_NATIVE_STREAM)

    assert isinstance(response, ModelResponse) and response.id == "answer-3"
    assert bedrock.sent == (None, _BUFFERED_NATIVE_STREAM, _buffered(_FALLBACK))


@_MODES
def test_strict_tools_bedrock_rejects_after_a_buffered_native_retry_are_dropped_on_the_buffered_json_tool_retry(
    asynchronous: bool,
) -> None:
    bedrock: Final = ScriptedBedrock(
        errors=(_STREAM_PERMISSION_DENIAL, _GRAMMAR_REJECTION, _GRAMMAR_REJECTION, None), asynchronous=asynchronous
    )

    response: Final = _resolve(
        call_with_native_output_fallback(
            bedrock,
            lambda: _NATIVE_RETRY_WITH_STRICT_TOOLS,
            "us.anthropic.claude-sonnet-4-6",
            strict_tools_fallback=lambda: _STRICT_FALLBACK,
            buffered_stream_fallback=lambda: _BUFFERED_NATIVE_STREAM,
        )
    )

    assert isinstance(response, ModelResponse) and response.id == "answer-4"
    assert bedrock.sent == (
        None,
        _BUFFERED_NATIVE_STREAM,
        _buffered(_NATIVE_RETRY_WITH_STRICT_TOOLS),
        _buffered(_COMPOSED_FALLBACK),
    )


@_MODES
@pytest.mark.parametrize(
    ("error", "buffered_stream_fallback"),
    [
        (
            _STREAM_PERMISSION_DENIAL,
            NativeOutputFallback(optional_params={"outputConfig": "native"}, litellm_params={}),
        ),
        (_INVOKE_PERMISSION_DENIAL, _BUFFERED_NATIVE_STREAM),
    ],
    ids=["retry_would_stream_again", "invoke_denied"],
)
def test_a_permission_denial_reaches_the_caller_unless_the_retry_buffers_the_stream(
    asynchronous: bool, error: BedrockError, buffered_stream_fallback: NativeOutputFallback
) -> None:
    bedrock: Final = ScriptedBedrock(errors=(error,), asynchronous=asynchronous)

    with pytest.raises(BedrockError) as raised:
        _call_with_buffered_stream_fallback(bedrock, _FALLBACK, buffered_stream_fallback)

    assert raised.value is error
    assert bedrock.sent == (None,)


@pytest.mark.parametrize(
    ("error", "advises_opting_out"),
    [(_REJECTION, True), (_CONFIG_REJECTION, True), (_SCHEMA_REFUSAL, False)],
    ids=["native_output_unsupported", "output_config_unsupported", "schema_refused"],
)
def test_a_rejection_logs_the_retry_and_advises_opting_out_only_when_native_output_is_unsupported(
    error: BedrockError, advises_opting_out: bool, caplog: pytest.LogCaptureFixture
) -> None:
    bedrock: Final = ScriptedBedrock(errors=(error, None), asynchronous=False)

    with caplog.at_level("WARNING", logger="LiteLLM"):
        _call(bedrock, _FALLBACK)

    assert _MODEL in caplog.text
    assert ("supports_native_structured_output: false" in caplog.text) is advises_opting_out


_STRICT_FALLBACK: Final = NativeOutputFallback(optional_params={"tools": "without_strict"}, litellm_params={})
# Bedrock's 400s for strict tools, seen live on us.anthropic.claude-sonnet-4-6 from 2026-10-20 to 2026-10-28 and quoted
# in issue #34388, each answered 200 once the request dropped strict
_GRAMMAR_REJECTIONS: Final = tuple(
    BedrockError(status_code=400, message=f'{{"message":"The model returned the following errors: {text}"}}')
    for text in (
        "Too many strict tools (21). The maximum number of strict tools supported is 20.",
        "Schemas contains too many optional parameters (27), which would make grammar compilation inefficient.",
        "Schemas contains too many parameters with union types (18 parameters with type arrays or anyOf). "
        "This causes exponential compilation cost.",
        "The compiled grammar is too large, which would cause performance issues.",
        "tools.0.custom: Invalid schema: Schema type is missing for schema: {'description': 'tag'}",
        "tools.3.custom: For 'integer' type, property 'minimum' is not supported",
        "Compiled grammar size (410.4MB) exceeds maximum allowed size (300MB)",
        "tools.1.custom.strict: Extra inputs are not permitted",
        "Grammar compilation timed out.",
    )
)
_TOO_MANY_STRICT_TOOLS: Final = _GRAMMAR_REJECTIONS[0]
# Bedrock's 400s for requests with a strict tool that fail for other reasons, seen live on
# us.anthropic.claude-sonnet-4-6 on 2026-10-21, which echo tool names and tool call ids
_OTHER_400S_WITH_A_STRICT_TOOL: Final = tuple(
    BedrockError(status_code=400, message=f'{{"message":"{text}"}}')
    for text in (
        "The tool check_grammar is already defined at toolConfig.tools.1.",
        "Expected toolResult blocks at messages.0.content for the following Ids: call_grammar_9",
        "tool_use ids were found without tool_result blocks immediately after: call_grammar_1",
    )
)


def _call_with_strict_tools_fallback(
    bedrock: ScriptedBedrock,
    fallback: NativeOutputFallback | None,
    strict_tools_fallback: NativeOutputFallback | None,
    model: str = _MODEL,
) -> object:
    return _resolve(
        call_with_native_output_fallback(
            bedrock,
            None if fallback is None else lambda: fallback,
            model,
            strict_tools_fallback=None if strict_tools_fallback is None else lambda: strict_tools_fallback,
        )
    )


@_MODES
@pytest.mark.parametrize("rejection", _GRAMMAR_REJECTIONS, ids=lambda error: error.message[60:100])
def test_a_strict_tools_rejection_is_sent_again_once_with_the_strict_tools_fallback(
    asynchronous: bool, rejection: BedrockError
) -> None:
    bedrock: Final = ScriptedBedrock(errors=(rejection, None), asynchronous=asynchronous)

    response: Final = _call_with_strict_tools_fallback(bedrock, None, _STRICT_FALLBACK)

    assert isinstance(response, ModelResponse) and response.id == "answer-2"
    assert bedrock.sent == (None, _STRICT_FALLBACK)


@_MODES
@pytest.mark.parametrize(
    ("error", "strict_tools_fallback"),
    [
        (_OTHER_400, _STRICT_FALLBACK),
        *((error, _STRICT_FALLBACK) for error in _OTHER_400S_WITH_A_STRICT_TOOL),
        (BedrockError(status_code=500, message=_TOO_MANY_STRICT_TOOLS.message), _STRICT_FALLBACK),
        (_TOO_MANY_STRICT_TOOLS, None),
    ],
    ids=[
        "other_400",
        "duplicate_tool_name",
        "missing_tool_result",
        "orphan_tool_use",
        "server_error",
        "no_strict_tools_fallback",
    ],
)
def test_no_second_request_without_both_a_strict_tools_rejection_and_a_strict_tools_fallback(
    asynchronous: bool, error: BedrockError, strict_tools_fallback: NativeOutputFallback | None
) -> None:
    bedrock: Final = ScriptedBedrock(errors=(error,), asynchronous=asynchronous)

    with pytest.raises(BedrockError) as raised:
        _call_with_strict_tools_fallback(bedrock, None, strict_tools_fallback)

    assert raised.value is error
    assert bedrock.sent == (None,)


@pytest.mark.parametrize(
    ("error", "retried_with"),
    [(_REJECTION, _FALLBACK), (_TOO_MANY_STRICT_TOOLS, _STRICT_FALLBACK)],
    ids=["native_output_rejection", "strict_tools_rejection"],
)
def test_each_rejection_is_sent_again_with_its_own_fallback_when_both_are_set(
    error: BedrockError, retried_with: NativeOutputFallback
) -> None:
    bedrock: Final = ScriptedBedrock(errors=(error, None), asynchronous=False)

    _call_with_strict_tools_fallback(bedrock, _FALLBACK, _STRICT_FALLBACK)

    assert bedrock.sent == (None, retried_with)


@_MODES
def test_a_strict_tools_rejection_after_native_retry_composes_both_fallbacks(asynchronous: bool) -> None:
    bedrock: Final = ScriptedBedrock(
        errors=(_GRAMMAR_REJECTION, _GRAMMAR_REJECTION, None),
        asynchronous=asynchronous,
    )

    response: Final = _call_with_strict_tools_fallback(
        bedrock, _NATIVE_RETRY_WITH_STRICT_TOOLS, _STRICT_FALLBACK, "us.anthropic.claude-sonnet-4-6"
    )

    assert isinstance(response, ModelResponse) and response.id == "answer-3"
    assert bedrock.sent == (None, _NATIVE_RETRY_WITH_STRICT_TOOLS, _COMPOSED_FALLBACK)


def _new_logging_obj(model: str = _MODEL) -> Logging:
    messages: Final = [{"role": "user", "content": "hello"}]
    logging_obj: Final = Logging(
        model=model,
        messages=messages,
        stream=False,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="bedrock-fallback-test",
        function_id="bedrock-fallback-test",
    )
    logging_obj.model_call_details["messages"] = messages
    return logging_obj


@dataclass(slots=True)
class _LoggingScriptedBedrock:
    errors: tuple[BedrockError | None, ...]
    asynchronous: bool
    logging_obj: Logging
    serialize_body: bool
    bodies: tuple[Mapping[str, object], ...]
    sent: tuple[NativeOutputFallback | None, ...] = ()

    def _run_attempt(self, attempt_idx: int) -> ModelResponse:
        raw_body: Final = self.bodies[attempt_idx]
        complete_input: Final[object] = json.dumps(raw_body) if self.serialize_body else dict(raw_body)
        self.logging_obj.pre_call(
            input=self.logging_obj.messages,
            api_key="",
            additional_args={
                "complete_input_dict": complete_input,
                "api_base": f"https://bedrock-runtime.us-east-1.amazonaws.com/attempt-{attempt_idx + 1}",
                "headers": {"content-type": "application/json"},
            },
        )
        error: Final = self.errors[attempt_idx]
        if error is not None:
            raise error
        self.logging_obj.post_call(
            input=self.logging_obj.messages,
            api_key="",
            original_response='{"output":{"message":{"content":[{"text":"ok"}]}}}',
            additional_args={"complete_input_dict": complete_input},
        )
        return ModelResponse(id=f"answer-{attempt_idx + 1}")

    async def _run_attempt_async(self, attempt_idx: int) -> ModelResponse:
        await asyncio.sleep(0)
        return self._run_attempt(attempt_idx)

    def __call__(self, fallback: NativeOutputFallback | None) -> NativeOutputAttemptResult:
        attempt_idx: Final = len(self.sent)
        self.sent = (*self.sent, fallback)
        return self._run_attempt_async(attempt_idx) if self.asynchronous else self._run_attempt(attempt_idx)


@_MODES
@pytest.mark.parametrize("serialize_body", [True, False], ids=["converse_json_str", "invoke_dict"])
@pytest.mark.parametrize(
    ("error", "trigger", "expected_status"),
    [
        (_REJECTION, "native_output_fallback", 400),
        (_STREAM_PERMISSION_DENIAL, "buffered_stream_fallback", 403),
        (_TOO_MANY_STRICT_TOOLS, "strict_tools_drop", 400),
    ],
    ids=["native_output_rejection", "stream_permission_denial", "strict_tools_rejection"],
)
def test_fallback_retry_records_recovered_error_logs_warning_and_preserves_original_request(
    asynchronous: bool,
    serialize_body: bool,
    error: BedrockError,
    trigger: str,
    expected_status: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    logging_obj: Final = _new_logging_obj()
    pre_call_events: Final[list[object]] = []
    logging_obj.logger_fn = lambda details: pre_call_events.append(
        (details.get("log_event_type"), (details.get("additional_args") or {}).get("complete_input_dict"))
    )
    original_body: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": "hello"}],
        "outputConfig": {"textFormat": {"type": "json_schema"}},
    }
    retried_body: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": "hello"}],
        "toolConfig": {"tools": [{"toolSpec": {"name": "json_tool_call"}}]},
    }
    bedrock: Final = _LoggingScriptedBedrock(
        errors=(error, None),
        asynchronous=asynchronous,
        logging_obj=logging_obj,
        serialize_body=serialize_body,
        bodies=(original_body, retried_body),
    )

    with caplog.at_level("WARNING", logger="LiteLLM"):
        response: Final = _resolve(
            call_with_native_output_fallback(
                bedrock,
                lambda: _FALLBACK,
                _MODEL,
                strict_tools_fallback=lambda: _STRICT_FALLBACK,
                buffered_stream_fallback=lambda: _BUFFERED_NATIVE_STREAM,
                logging_obj=logging_obj,
            )
        )

    assert isinstance(response, ModelResponse) and response.id == "answer-2"
    assert f"status={expected_status}" in caplog.text
    assert f"trigger={trigger}" in caplog.text
    assert f"model={_MODEL}" in caplog.text
    assert "attempt=2" in caplog.text

    recorded: Final = logging_obj.recovered_provider_errors
    assert recorded is not None and len(recorded) == 1
    assert recorded[0]["attempt"] == 1
    assert recorded[0]["status_code"] == expected_status
    assert recorded[0]["trigger"] == trigger
    assert recorded[0]["error_message"]

    expected_original: Final[object] = json.dumps(original_body) if serialize_body else original_body
    assert logging_obj.model_call_details["additional_args"]["complete_input_dict"] == expected_original
    assert logging_obj.model_call_details["retried_request_body"] == retried_body
    assert [ev for ev in pre_call_events if ev[0] == "pre_api_call"] == [("pre_api_call", expected_original)]

    payload: Final = get_standard_logging_object_payload(
        kwargs=logging_obj.model_call_details,
        init_response_obj=response,
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 1),
        logging_obj=logging_obj,
        status="success",
    )
    assert payload is not None
    assert payload.get("recovered_provider_errors") == list(recorded)

    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=UserAPIKeyAuth(api_key="test"),
        call_id="bedrock-fallback-test",
        litellm_logging_obj=logging_obj,
    )
    assert headers["x-litellm-recovered-provider-errors"] == "1"


@_MODES
def test_chained_three_retries_record_all_recovered_errors_and_preserve_first_request(
    asynchronous: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model: Final = "us.anthropic.claude-sonnet-4-6"
    logging_obj: Final = _new_logging_obj(model=model)
    bodies: Final = (
        {"attempt": 1, "stream": True, "outputConfig": "native", "strict": True},
        {"attempt": 2, "stream": False, "outputConfig": "native", "strict": True},
        {"attempt": 3, "stream": False, "tools": "json_tool_call", "strict": True},
        {"attempt": 4, "stream": False, "tools": "json_tool_call", "strict": False},
    )
    bedrock: Final = _LoggingScriptedBedrock(
        errors=(_STREAM_PERMISSION_DENIAL, _GRAMMAR_REJECTION, _GRAMMAR_REJECTION, None),
        asynchronous=asynchronous,
        logging_obj=logging_obj,
        serialize_body=True,
        bodies=bodies,
    )

    with caplog.at_level("WARNING", logger="LiteLLM"):
        response: Final = _resolve(
            call_with_native_output_fallback(
                bedrock,
                lambda: _NATIVE_RETRY_WITH_STRICT_TOOLS,
                model,
                strict_tools_fallback=lambda: _STRICT_FALLBACK,
                buffered_stream_fallback=lambda: _BUFFERED_NATIVE_STREAM,
                logging_obj=logging_obj,
            )
        )

    assert isinstance(response, ModelResponse) and response.id == "answer-4"
    assert "attempt=2" in caplog.text and "attempt=3" in caplog.text and "attempt=4" in caplog.text

    recorded: Final = logging_obj.recovered_provider_errors
    assert recorded is not None and len(recorded) == 3
    assert [(e["attempt"], e["status_code"], e["trigger"]) for e in recorded] == [
        (1, 403, "buffered_stream_fallback"),
        (2, 400, "native_output_fallback"),
        (3, 400, "strict_tools_drop"),
    ]
    assert logging_obj.model_call_details["additional_args"]["complete_input_dict"] == json.dumps(bodies[0])
    assert logging_obj.model_call_details["retried_request_body"] == bodies[3]

    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=UserAPIKeyAuth(api_key="test"),
        call_id="bedrock-fallback-test",
        litellm_logging_obj=logging_obj,
    )
    assert headers["x-litellm-recovered-provider-errors"] == "3"


@_MODES
def test_no_recovered_errors_or_header_when_first_attempt_succeeds(asynchronous: bool) -> None:
    logging_obj: Final = _new_logging_obj()
    original_body: Final[dict[str, object]] = {"messages": [{"role": "user", "content": "hello"}]}
    bedrock: Final = _LoggingScriptedBedrock(
        errors=(None,),
        asynchronous=asynchronous,
        logging_obj=logging_obj,
        serialize_body=True,
        bodies=(original_body,),
    )

    response: Final = _resolve(
        call_with_native_output_fallback(
            bedrock,
            lambda: _FALLBACK,
            _MODEL,
            logging_obj=logging_obj,
        )
    )

    assert isinstance(response, ModelResponse) and response.id == "answer-1"
    assert logging_obj.recovered_provider_errors is None
    assert "recovered_provider_errors" not in logging_obj.model_call_details
    assert "retried_request_body" not in logging_obj.model_call_details

    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=UserAPIKeyAuth(api_key="test"),
        call_id="bedrock-fallback-test",
        litellm_logging_obj=logging_obj,
    )
    assert "x-litellm-recovered-provider-errors" not in headers


@_MODES
def test_retry_preserves_original_request_without_copying_pre_call_headers_into_post_call(
    asynchronous: bool,
) -> None:
    logging_obj: Final = _new_logging_obj()
    original_body: Final[dict[str, object]] = {"messages": [{"role": "user", "content": "hello"}], "strict": True}
    retried_body: Final[dict[str, object]] = {"messages": [{"role": "user", "content": "hello"}], "strict": False}
    pre_call_headers: Final[dict[str, str]] = {
        "Authorization": "sigv4-placeholder",
        "X-Amz-Security-Token": "session-placeholder",
    }
    attempt_counter: Final = count(1)

    def _run(fallback: NativeOutputFallback | None) -> ModelResponse:
        if next(attempt_counter) == 1:
            logging_obj.pre_call(
                input=[{"role": "user", "content": "hello"}],
                api_key="",
                additional_args={
                    "complete_input_dict": original_body,
                    "headers": pre_call_headers,
                    "api_base": "https://bedrock-runtime.us-east-1.amazonaws.com/model/claude/converse-stream",
                },
            )
            raise _GRAMMAR_REJECTION
        logging_obj.pre_call(
            input=[{"role": "user", "content": "hello"}],
            api_key="",
            additional_args={
                "complete_input_dict": retried_body,
                "headers": pre_call_headers,
                "api_base": "https://bedrock-runtime.us-east-1.amazonaws.com/model/claude/converse",
            },
        )
        attempt_response: Final = ModelResponse(id="answer-2")
        logging_obj.post_call(
            input=[{"role": "user", "content": "hello"}],
            api_key="",
            original_response=attempt_response,
            additional_args={"complete_input_dict": retried_body},
        )
        return attempt_response

    def _attempt(fallback: NativeOutputFallback | None) -> NativeOutputAttemptResult:
        if not asynchronous:
            return _run(fallback)

        async def _coro() -> ModelResponse:
            return _run(fallback)

        return _coro()

    response: Final = _resolve(
        call_with_native_output_fallback(
            _attempt,
            None,
            _MODEL,
            strict_tools_fallback=lambda: _STRICT_FALLBACK,
            logging_obj=logging_obj,
        )
    )
    assert isinstance(response, ModelResponse) and response.id == "answer-2"
    post_additional_args: Final = logging_obj.model_call_details["additional_args"]
    assert post_additional_args["complete_input_dict"] == original_body
    assert "headers" not in post_additional_args
    assert logging_obj.model_call_details["retried_request_body"] == retried_body


@_MODES
def test_failed_retry_does_not_record_recovered_provider_errors_or_emit_header(asynchronous: bool) -> None:
    logging_obj: Final = _new_logging_obj()
    unrecoverable: Final = BedrockError(status_code=400, message='{"message": "Invalid model parameter"}')
    bedrock: Final = _LoggingScriptedBedrock(
        errors=(_GRAMMAR_REJECTION, unrecoverable),
        asynchronous=asynchronous,
        logging_obj=logging_obj,
        serialize_body=True,
        bodies=(
            {"messages": [{"role": "user", "content": "hello"}], "strict": True},
            {"messages": [{"role": "user", "content": "hello"}], "strict": False},
        ),
    )

    with pytest.raises(BedrockError) as exc_info:
        _resolve(
            call_with_native_output_fallback(
                bedrock,
                None,
                _MODEL,
                strict_tools_fallback=lambda: _STRICT_FALLBACK,
                logging_obj=logging_obj,
            )
        )

    assert exc_info.value is unrecoverable
    assert logging_obj.recovered_provider_errors is None
    assert "recovered_provider_errors" not in logging_obj.model_call_details
    assert "retried_request_body" not in logging_obj.model_call_details

    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=UserAPIKeyAuth(api_key="test"),
        call_id="bedrock-fallback-test",
        litellm_logging_obj=logging_obj,
    )
    assert "x-litellm-recovered-provider-errors" not in headers


def test_bedrock_amzn_errortype_header_populates_recovered_error_type() -> None:
    logging_obj: Final = _new_logging_obj()
    header_error: Final = BedrockError(
        status_code=400,
        message='{"message": "The compiled grammar is too large."}',
        headers={"x-amzn-errortype": "ValidationException:http://internal.amazon.com/coral/com.amazon.coral.validate/"},
    )
    bedrock: Final = _LoggingScriptedBedrock(
        errors=(header_error, None),
        asynchronous=False,
        logging_obj=logging_obj,
        serialize_body=False,
        bodies=(
            {"outputConfig": {"textFormat": {"type": "json_schema"}}},
            {"messages": [{"role": "user", "content": "hello"}]},
        ),
    )

    response: Final = _resolve(
        call_with_native_output_fallback(
            bedrock,
            lambda: _FALLBACK,
            _MODEL,
            logging_obj=logging_obj,
        )
    )
    assert isinstance(response, ModelResponse) and response.id == "answer-2"
    recorded: Final = logging_obj.recovered_provider_errors
    assert recorded is not None and len(recorded) == 1
    assert recorded[0]["error_type"] == "ValidationException"


def test_retry_pre_call_refreshes_attempt_target_and_start_time() -> None:
    logging_obj: Final = _new_logging_obj()
    initial_start: Final = datetime(2025, 1, 1, 0, 0, 0)
    stream_url: Final = "https://bedrock-runtime.us-east-1.amazonaws.com/model/claude/converse-stream"
    converse_url: Final = "https://bedrock-runtime.us-east-1.amazonaws.com/model/claude/converse"
    attempt_counter: Final = count(1)

    def _attempt(fallback: NativeOutputFallback | None) -> NativeOutputAttemptResult:
        if next(attempt_counter) == 1:
            logging_obj.pre_call(
                input=[{"role": "user", "content": "hello"}],
                api_key="",
                additional_args={"complete_input_dict": {"stream": True}, "api_base": stream_url},
            )
            logging_obj.model_call_details["first_api_call_start_time"] = initial_start
            logging_obj.model_call_details["api_call_start_time"] = initial_start
            logging_obj.model_call_details["current_attempt_api_call_start_time"] = initial_start
            raise _STREAM_PERMISSION_DENIAL
        logging_obj.pre_call(
            input=[{"role": "user", "content": "hello"}],
            api_key="",
            additional_args={"complete_input_dict": {"stream": False}, "api_base": converse_url},
        )
        return ModelResponse(id="answer-2")

    response: Final = _resolve(
        call_with_native_output_fallback(
            _attempt,
            None,
            _MODEL,
            buffered_stream_fallback=lambda: _BUFFERED_NATIVE_STREAM,
            logging_obj=logging_obj,
        )
    )
    assert isinstance(response, ModelResponse) and response.id == "answer-2"
    assert logging_obj.model_call_details["litellm_params"]["api_base"] == converse_url
    assert logging_obj.model_call_details["first_api_call_start_time"] == initial_start
    assert logging_obj.model_call_details["api_call_start_time"] != initial_start
    assert (
        logging_obj.model_call_details["current_attempt_api_call_start_time"]
        == (logging_obj.model_call_details["api_call_start_time"])
    )


def test_outer_pre_call_after_failed_fallback_clears_stale_retry_state() -> None:
    logging_obj: Final = _new_logging_obj()
    unrecoverable: Final = BedrockError(status_code=400, message='{"message": "Invalid model parameter"}')
    first_outer_body: Final[dict[str, object]] = {"messages": [{"role": "user", "content": "first"}], "strict": True}
    failed_retry_body: Final[dict[str, object]] = {"messages": [{"role": "user", "content": "first"}], "strict": False}
    second_outer_body: Final[dict[str, object]] = {"messages": [{"role": "user", "content": "second"}]}

    bedrock: Final = _LoggingScriptedBedrock(
        errors=(_GRAMMAR_REJECTION, unrecoverable),
        asynchronous=False,
        logging_obj=logging_obj,
        serialize_body=False,
        bodies=(first_outer_body, failed_retry_body),
    )

    with pytest.raises(BedrockError):
        _resolve(
            call_with_native_output_fallback(
                bedrock,
                None,
                _MODEL,
                strict_tools_fallback=lambda: _STRICT_FALLBACK,
                logging_obj=logging_obj,
            )
        )

    logging_obj.pre_call(
        input=[{"role": "user", "content": "second"}],
        api_key="",
        additional_args={"complete_input_dict": second_outer_body},
    )
    outer_response: Final = ModelResponse(id="outer-2")
    logging_obj.post_call(
        input=[{"role": "user", "content": "second"}],
        api_key="",
        original_response=outer_response,
        additional_args={"complete_input_dict": second_outer_body},
    )
    assert logging_obj.model_call_details["additional_args"]["complete_input_dict"] == second_outer_body
    assert "retried_request_body" not in logging_obj.model_call_details
