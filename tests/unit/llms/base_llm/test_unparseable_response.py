import json
from typing import Final

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

from litellm.llms.base_llm.unparseable_response import unparseable_response_message, without_reply_content

_REPLY_TEXT: Final = "CANARY-REPLY-TEXT"
_CUT_REPLY: Final = f'{{"choices":[{{"message":{{"content":"My account number is {_REPLY_TEXT} and'.encode()


def _reply(status_code: int, content: bytes) -> httpx.Response:
    return httpx.Response(
        status_code,
        content=content,
        headers={"content-type": "application/json"},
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
