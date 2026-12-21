import json
from typing import Final

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.exception_mapping_utils import ExceptionCheckers, exception_type
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.cohere.common_utils import CohereError
from litellm.llms.base_llm.unparseable_response import (
    UnparseableReplyError,
    parse_failure_reason,
    relayed_provider_error,
    unparseable_response_message,
    without_reply_content,
)
from litellm.llms.vertex_ai.common_utils import VertexAIError

_REPLY_TEXT: Final = "CANARY-REPLY-TEXT"
_UTF8_BOM: Final = "\ufeff".encode()
_CUT_REPLY: Final = f'{{"choices":[{{"message":{{"content":"My account number is {_REPLY_TEXT} and'.encode()


def _reply(status_code: int, content: bytes, content_type: str = "application/json") -> httpx.Response:
    return httpx.Response(
        status_code,
        content=content,
        headers={"content-type": content_type},
        request=httpx.Request("POST", "https://example.invalid"),
    )


def _json_decode_error(content: bytes) -> json.JSONDecodeError:
    try:
        _ = json.loads(content)
    except json.JSONDecodeError as error:
        return error
    raise AssertionError("expected the body to fail to decode")


def _validation_error(content: bytes) -> ValidationError:
    try:
        _ = TypeAdapter(dict[str, object]).validate_json(content)
    except ValidationError as error:
        return error
    raise AssertionError("expected the body to fail validation")


def _invalid(adapter: TypeAdapter[object], reply: object) -> ValidationError:
    try:
        _ = adapter.validate_python(reply)
    except ValidationError as error:
        return error
    raise AssertionError("expected the reply to fail validation")


@pytest.mark.parametrize(
    ("reason", "expected_reason"),
    [
        pytest.param(
            _json_decode_error(_CUT_REPLY),
            f"JSONDecodeError: {_json_decode_error(_CUT_REPLY)}",
            id="json-decode-error",
        ),
        pytest.param(_validation_error(_CUT_REPLY), "ValidationError (json_invalid)", id="validation-error"),
        pytest.param(
            _invalid(TypeAdapter(dict[str, dict[str, int]]), {"usage": {"prompt_tokens": _REPLY_TEXT}}),
            "ValidationError (int_parsing at usage.prompt_tokens)",
            id="validation-error-names-the-field",
        ),
        pytest.param(
            _invalid(TypeAdapter(dict[str, int]), {f"my account number is {_REPLY_TEXT}": 1.5}),
            "ValidationError (int_from_float at ?)",
            id="validation-error-hides-a-key-that-is-not-a-field-name",
        ),
        pytest.param(
            _invalid(TypeAdapter(list[int]), [_REPLY_TEXT] * 7),
            "ValidationError (int_parsing at 0; int_parsing at 1; int_parsing at 2; int_parsing at 3; "
            "int_parsing at 4; and 2 more)",
            id="validation-error-lists-the-first-five-problems",
        ),
        pytest.param(KeyError("id"), "KeyError: 'id'", id="missing-key"),
        pytest.param(KeyError(f"my account number is {_REPLY_TEXT}"), "KeyError", id="key-that-is-not-a-field-name"),
        pytest.param(ValueError(f"bad value {_REPLY_TEXT}"), "ValueError", id="other-error"),
        pytest.param(
            UnparseableReplyError("Failed to parse chunk: KeyError: 'id'"),
            "Failed to parse chunk: KeyError: 'id'",
            id="already-described-without-the-reply",
        ),
        pytest.param(
            httpx.ConnectError("Connection refused"), "ConnectError: Connection refused", id="network-error"
        ),
        pytest.param("no image in the response", "no image in the response", id="literal-reason"),
    ],
)
def test_a_2xx_reply_that_fails_to_parse_is_described_without_its_body(
    reason: Exception | str, expected_reason: str
) -> None:
    message: Final = unparseable_response_message(_reply(200, _CUT_REPLY), reason)

    assert message == (
        f"The provider's 200 response could not be parsed (application/json, {len(_CUT_REPLY)} bytes): "
        f"{expected_reason}"
    )
    assert _REPLY_TEXT not in message


def _raised_by_the_parser(error: Exception) -> Exception:
    try:
        raise error
    except Exception as raised:
        return raised


def test_an_unrecognized_error_names_where_it_was_raised_without_its_message() -> None:
    reason: Final = parse_failure_reason(_raised_by_the_parser(TypeError(f"bad chunk {_REPLY_TEXT}")))

    assert reason == "TypeError in _raised_by_the_parser (test_unparseable_response.py)"


@pytest.mark.parametrize(
    ("content", "reads_as_rate_limit"),
    [
        pytest.param(b"Rate limit reached for requests. Please try again in 20s.", True, id="rate-limit-page"),
        pytest.param(b"  service tier capacity exceeded for this model", True, id="capacity-page"),
        pytest.param(
            b'{"choices":[{"message":{"content":"You hit the rate limit because', False, id="cut-reply-about-limits"
        ),
        pytest.param(b"<html>Service Unavailable</html>", False, id="other-page"),
    ],
)
def test_a_2xx_text_page_reporting_a_rate_limit_is_still_classified_as_one(
    content: bytes, reads_as_rate_limit: bool
) -> None:
    message: Final = unparseable_response_message(_reply(200, content), _json_decode_error(content))

    assert ExceptionCheckers.is_error_str_rate_limit(message, status_code=200) is reads_as_rate_limit
    assert content.decode().strip() not in message


@pytest.mark.parametrize(
    ("content", "reads_as_context_window"),
    [
        pytest.param(
            b"This model's maximum context length is 8192 tokens. However, you requested 9000 tokens.",
            True,
            id="context-window-page",
        ),
        pytest.param(b"Input tokens exceed the configured limit of 4096 tokens", True, id="configured-limit-page"),
        pytest.param(
            b'{"choices":[{"message":{"content":"This model\'s maximum context length is', False, id="cut-reply"
        ),
        pytest.param(b"<html>Service Unavailable</html>", False, id="other-page"),
    ],
)
def test_a_2xx_text_page_reporting_a_context_window_overflow_is_still_classified_as_one(
    content: bytes, reads_as_context_window: bool
) -> None:
    message: Final = unparseable_response_message(_reply(200, content), _json_decode_error(content))

    assert ExceptionCheckers.is_error_str_context_window_exceeded(message) is reads_as_context_window
    assert ExceptionCheckers.is_error_str_rate_limit(message, status_code=200) is False
    assert content.decode().strip() not in message


def _mapped_parse_failure(content: bytes) -> Exception:
    return _mapped(unparseable_response_message(_reply(200, content), _json_decode_error(content)))


def _mapped(message: str) -> Exception:
    return _mapped_from("anthropic", "claude-haiku-5-5", AnthropicError(status_code=200, message=message))


def _mapped_from(provider: str, model: str, error: BaseLLMException) -> Exception:
    try:
        exception_type(model=model, original_exception=error, custom_llm_provider=provider)
    except Exception as mapped:
        return mapped
    raise AssertionError("expected exception_type to raise")


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        pytest.param(f"Request timed out. {_REPLY_TEXT}".encode(), litellm.Timeout, id="timeout-page"),
        pytest.param(f"Overloaded {_REPLY_TEXT}".encode(), litellm.InternalServerError, id="overloaded-page"),
        pytest.param(f"Invalid API Key {_REPLY_TEXT}".encode(), litellm.AuthenticationError, id="invalid-key-page"),
    ],
)
def test_a_2xx_text_page_keeps_the_error_class_its_wording_implies(content: bytes, expected: type[Exception]) -> None:
    mapped: Final = _mapped_parse_failure(content)

    assert isinstance(mapped, expected)
    assert _REPLY_TEXT not in str(mapped)


@pytest.mark.parametrize("prefix", [pytest.param(b"", id="plain"), pytest.param(_UTF8_BOM, id="bom")])
def test_a_cut_json_reply_quoting_error_wording_keeps_the_parse_failure_class(prefix: bytes) -> None:
    content: Final = prefix + b'{"choices":[{"message":{"content":"Request timed out. Overloaded. Invalid API Key'

    mapped: Final = _mapped_parse_failure(content)

    assert isinstance(mapped, litellm.APIConnectionError)
    assert not isinstance(mapped, litellm.Timeout)


_QUOTING_DELTA: Final = b'data: {"delta":"Rate limit reached. Request timed out. Overloaded. Invalid API Key"}'


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"event: response.output_text.delta\n" + _QUOTING_DELTA + b"\n\n", id="lf-lines"),
        pytest.param(b"id: 1\revent: response.output_text.delta\r" + _QUOTING_DELTA + b"\r\r", id="cr-lines"),
        pytest.param(_UTF8_BOM + _QUOTING_DELTA, id="bom-before-first-field"),
    ],
)
@pytest.mark.parametrize("content_type", ["text/event-stream; charset=utf-8", "text/plain"])
def test_a_cut_event_stream_quoting_error_wording_keeps_the_parse_failure_class(
    content: bytes, content_type: str
) -> None:
    reply: Final = _reply(200, content, content_type)
    message: Final = unparseable_response_message(reply, "no completed event in the stream")

    mapped: Final = _mapped(message)

    assert isinstance(mapped, litellm.APIConnectionError)
    assert not isinstance(mapped, litellm.Timeout)
    assert ExceptionCheckers.is_error_str_rate_limit(message, status_code=200) is False


@pytest.mark.parametrize(
    ("error", "reads_as_rate_limit", "reads_as_context_window"),
    [
        pytest.param(
            {"message": "Rate limit reached for requests", "type": "requests", "code": "rate_limit_exceeded"},
            True,
            False,
            id="rate-limit-object",
        ),
        pytest.param(
            {
                "message": "This model's maximum context length is 8192 tokens. However, you requested 9000 tokens.",
                "code": "context_length_exceeded",
            },
            False,
            True,
            id="context-window-object",
        ),
        pytest.param("Rate limit reached for requests", True, False, id="rate-limit-string"),
    ],
)
@pytest.mark.parametrize("prefix", [pytest.param(b"", id="plain"), pytest.param(_UTF8_BOM, id="bom")])
def test_a_2xx_json_reply_holding_a_provider_error_keeps_that_error_in_the_message(
    error: dict[str, str] | str, reads_as_rate_limit: bool, reads_as_context_window: bool, prefix: bytes
) -> None:
    content: Final = prefix + json.dumps({"error": error, "trace": _REPLY_TEXT}).encode()

    message: Final = unparseable_response_message(_reply(200, content), KeyError("choices"))

    assert relayed_provider_error(message) == error if isinstance(error, dict) else json.dumps(error) in message
    assert _REPLY_TEXT not in message
    assert ExceptionCheckers.is_error_str_rate_limit(message, status_code=200) is reads_as_rate_limit
    assert ExceptionCheckers.is_error_str_context_window_exceeded(message) is reads_as_context_window


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(json.dumps({"error": None, "detail": f"Rate limit {_REPLY_TEXT}"}).encode(), id="null-error"),
        pytest.param(json.dumps({"result": f"Rate limit {_REPLY_TEXT}"}).encode(), id="no-error-member"),
    ],
)
def test_a_2xx_json_reply_without_a_provider_error_adds_nothing_from_its_body(content: bytes) -> None:
    message: Final = unparseable_response_message(_reply(200, content), KeyError("choices"))

    assert message.endswith(f"(application/json, {len(content)} bytes): KeyError: 'choices'")


def test_a_reply_without_a_content_type_is_described_by_its_size_alone() -> None:
    reply: Final = httpx.Response(200, content=_CUT_REPLY, request=httpx.Request("POST", "https://example.invalid"))

    message: Final = unparseable_response_message(reply, _json_decode_error(_CUT_REPLY))

    assert message.startswith(f"The provider's 200 response could not be parsed ({len(_CUT_REPLY)} bytes): ")


def test_a_non_2xx_reply_keeps_the_providers_error_text() -> None:
    error_body: Final = b"<html>502 Bad Gateway</html>"

    message: Final = unparseable_response_message(_reply(502, error_body), _json_decode_error(error_body))

    assert message == error_body.decode()


def test_a_validation_error_without_reply_content_keeps_each_problem_but_not_the_reply() -> None:
    reply: Final = {"usage": {"prompt_tokens": _REPLY_TEXT}, "scores": {f"my account number is {_REPLY_TEXT}": 1.5}}
    original: Final = _invalid(TypeAdapter(dict[str, dict[str, int]]), reply)

    hidden: Final = without_reply_content(original)

    assert [(detail["type"], detail["loc"], detail["msg"]) for detail in hidden.errors()] == [
        ("int_parsing", ("usage", "prompt_tokens"), original.errors()[0]["msg"]),
        ("int_from_float", ("scores", "?"), original.errors()[1]["msg"]),
    ]
    assert _REPLY_TEXT not in str(hidden)
    assert _REPLY_TEXT not in repr(hidden.errors())


def test_a_text_page_labeled_as_an_event_stream_keeps_the_error_class_its_wording_implies() -> None:
    content: Final = f"Request timed out. {_REPLY_TEXT}".encode()
    reply: Final = _reply(200, content, "text/event-stream")

    mapped: Final = _mapped(unparseable_response_message(reply, _json_decode_error(content)))

    assert isinstance(mapped, litellm.Timeout)
    assert _REPLY_TEXT not in str(mapped)


@pytest.mark.parametrize(
    ("content", "reads_as_rate_limit", "reads_as_context_window"),
    [
        pytest.param(
            f'data: {{"delta": "{_REPLY_TEXT}"}}\n\n'
            'data: {"error": {"message": "Rate limit reached for requests", "code": "rate_limit_exceeded"}}\n\n'.encode(),
            True,
            False,
            id="rate-limit-after-a-delta",
        ),
        pytest.param(
            b'data: {"error": {"message": "This model\'s maximum context length is 8192 tokens.", '
            b'"code": "context_length_exceeded"}}\r\r',
            False,
            True,
            id="context-window-cr-lines",
        ),
        pytest.param(
            f'event: response.output_text.delta\ndata: {{"type": "response.output_text.delta", "delta": "{_REPLY_TEXT}"}}'
            '\n\nevent: error\ndata: {"type": "error", "code": "rate_limit_exceeded", '
            '"message": "Rate limit reached for requests", "param": null, "sequence_number": 2}\n\n'.encode(),
            True,
            False,
            id="responses-error-event-rate-limit",
        ),
        pytest.param(
            b'event: error\ndata: {"type": "error", "code": "context_length_exceeded", '
            b'"message": "Your input exceeds the context window of this model.", "param": null}\n\n',
            False,
            True,
            id="responses-error-event-context-window",
        ),
        pytest.param(
            b'data: {"object": "error", "message": "This model\'s maximum context length is 4096 tokens.", '
            b'"type": "BadRequestError", "param": null, "code": 400}\n\n',
            False,
            True,
            id="vllm-flat-error-line",
        ),
    ],
)
def test_a_2xx_event_stream_holding_a_provider_error_keeps_that_error_in_the_message(
    content: bytes, reads_as_rate_limit: bool, reads_as_context_window: bool
) -> None:
    reply: Final = _reply(200, content, "text/event-stream")

    message: Final = unparseable_response_message(reply, _json_decode_error(content))

    assert ExceptionCheckers.is_error_str_rate_limit(message, status_code=200) is reads_as_rate_limit
    assert ExceptionCheckers.is_error_str_context_window_exceeded(message) is reads_as_context_window
    assert _REPLY_TEXT not in message


_CONTEXT_LENGTH_ERROR_MESSAGE: Final = "Your input exceeds the context window of this model."


@pytest.mark.parametrize("separators", [pytest.param((",", ":"), id="compact"), pytest.param((", ", ": "), id="spaced")])
@pytest.mark.parametrize(
    ("document", "content_type", "frame"),
    [
        pytest.param(
            {"error": {"message": _CONTEXT_LENGTH_ERROR_MESSAGE, "param": "input", "code": "context_length_exceeded"}},
            "application/json",
            "{}",
            id="error-object",
        ),
        pytest.param(
            {"type": "error", "code": "context_length_exceeded", "message": _CONTEXT_LENGTH_ERROR_MESSAGE},
            "text/event-stream",
            "event: error\ndata: {}\n\n",
            id="error-event",
        ),
    ],
)
def test_a_2xx_reply_holding_a_context_length_code_reads_as_an_overflow_exactly_when_its_own_text_does(
    separators: tuple[str, str], document: dict[str, object], content_type: str, frame: str
) -> None:
    content: Final = frame.format(json.dumps(document, separators=separators))

    message: Final = unparseable_response_message(_reply(200, content.encode(), content_type), KeyError("output"))

    assert ExceptionCheckers.is_error_str_context_window_exceeded(
        message
    ) is ExceptionCheckers.is_error_str_context_window_exceeded(content)


def test_a_2xx_event_stream_carrying_an_overloaded_error_event_is_classified_as_overloaded() -> None:
    content: Final = (
        b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}\n\n'
    )

    mapped: Final = _mapped(
        unparseable_response_message(_reply(200, content, "text/event-stream"), "no completed event in the stream")
    )

    assert isinstance(mapped, litellm.InternalServerError)


@pytest.mark.parametrize(
    ("provider", "model", "error_class", "page"),
    [
        pytest.param("cohere", "command-a-03-2025", CohereError, "internal server error", id="cohere"),
        pytest.param("vertex_ai", "gemini-3-pro", VertexAIError, "<h1>500 Internal Server Error</h1>", id="vertex"),
    ],
)
def test_a_2xx_internal_server_error_page_keeps_the_providers_internal_server_error_class(
    provider: str, model: str, error_class: type[CohereError] | type[VertexAIError], page: str
) -> None:
    content: Final = f"{page} {_REPLY_TEXT}".encode()
    message: Final = unparseable_response_message(_reply(200, content, "text/html"), _json_decode_error(content))

    mapped: Final = _mapped_from(provider, model, error_class(status_code=200, message=message))

    assert isinstance(mapped, litellm.InternalServerError)
    assert _REPLY_TEXT not in str(mapped)
