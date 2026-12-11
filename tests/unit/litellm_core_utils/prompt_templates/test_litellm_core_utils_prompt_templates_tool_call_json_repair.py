import json
import logging
from typing import Final

import pytest

import litellm
from litellm.constants import REDACTED_BY_LITELLM
from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
    parse_tool_call_arguments,
    salvage_concatenated_tool_arguments,
    split_concatenated_json_objects,
)


def test_split_concatenated_json_single_object():
    """A single valid JSON object is returned as a one-element list."""
    result = split_concatenated_json_objects('{"location": "Boston"}')
    assert result == [{"location": "Boston"}]


def test_split_concatenated_json_multiple_objects():
    """
    Multiple JSON objects concatenated without separators are split correctly.
    This is the exact pattern from issue #20543 where Bedrock Claude Sonnet 4.5
    returns concatenated JSON in a single tool call arguments string.
    """
    raw = (
        '{"command": ["curl", "-i", "http://localhost:9009"]}'
        '{"command": ["curl", "-i", "http://localhost:9009/robots.txt"]}'
        '{"command": ["curl", "-i", "http://localhost:9009/sitemap.xml"]}'
    )
    result = split_concatenated_json_objects(raw)
    assert len(result) == 3
    assert result[0] == {"command": ["curl", "-i", "http://localhost:9009"]}
    assert result[1] == {"command": ["curl", "-i", "http://localhost:9009/robots.txt"]}
    assert result[2] == {"command": ["curl", "-i", "http://localhost:9009/sitemap.xml"]}


def test_split_concatenated_json_with_whitespace():
    """Objects separated by whitespace are handled correctly."""
    raw = '{"a": 1}  {"b": 2}\n{"c": 3}'
    result = split_concatenated_json_objects(raw)
    assert len(result) == 3
    assert result[0] == {"a": 1}
    assert result[1] == {"b": 2}
    assert result[2] == {"c": 3}


def test_split_concatenated_json_empty_string():
    """Empty or whitespace-only strings return an empty list."""
    assert split_concatenated_json_objects("") == []
    assert split_concatenated_json_objects("   ") == []


def test_split_concatenated_json_non_dict_value():
    """Non-dict JSON values (e.g. arrays, strings) are replaced with {}."""
    result = split_concatenated_json_objects("[1, 2, 3]")
    assert result == [{}]


def test_split_concatenated_json_wholly_invalid_returns_empty():
    """
    Wholly unparseable JSON degrades to an empty list instead of raising.

    Regression for https://github.com/BerriAI/litellm/issues/18667: a raise
    here propagated out of `_convert_to_bedrock_tool_call_invoke` and turned
    every replayed conversation into a 500.
    """
    assert split_concatenated_json_objects("not json at all") == []


def test_split_concatenated_json_malformed_object_returns_empty():
    """
    A single malformed object (missing comma between keys) degrades to an
    empty list rather than raising `Expecting ',' delimiter`.
    """
    assert split_concatenated_json_objects('{"location": "Boston" "unit": "celsius"}') == []


def test_split_concatenated_json_salvages_prefix_before_truncated_tail():
    """
    Complete objects parsed before an unparseable/truncated tail are kept;
    only the bad tail is discarded.
    """
    result = split_concatenated_json_objects('{"a": 1}{"b": 2}{"c":')
    assert result == [{"a": 1}, {"b": 2}]


def test_parse_tool_call_arguments_rejects_concatenated_json() -> None:
    with pytest.raises(ValueError, match="Failed to parse tool call arguments"):
        parse_tool_call_arguments('{"a":1}{"b":2}')


def _distinct_json_objects(count: int) -> str:
    return "".join(json.dumps({"n": index}, separators=(",", ":")) for index in range(count))


@pytest.mark.parametrize(
    ("raw", "expected"),
    (
        ('{"a":1}{"b":2}', ({"a": 1}, {"b": 2})),
        ('{"a":1}{"a":1}{"a":1}', ({"a": 1},)),
        ('{"a":1}{"a":1}{"b":2}', ({"a": 1}, {"a": 1}, {"b": 2})),
        (_distinct_json_objects(8), tuple({"n": index} for index in range(8))),
        (_distinct_json_objects(9), ()),
        (_distinct_json_objects(9) + " junk", ()),
        ('{"a":1}' * 7 + '{"b":2}', tuple({"a": 1} for _ in range(7)) + ({"b": 2},)),
        ('{"a":1}' * 8 + '{"b":2}', ()),
        ('{"a":1}' * 5000, ({"a": 1},)),
        ('{"a":1}' * 20, ({"a": 1},)),
        ('{"a":1}{"b":', ()),
        ('0{"x":1}', ()),
        ('{"x":1}0', ()),
        ('[1]{"x":1}', ()),
        ('{"a":1}{"b":2}}', ()),
        ('{"a":1} junk', ()),
    ),
)
def test_salvage_concatenated_tool_arguments(raw: str, expected: tuple[dict[str, object], ...]) -> None:
    assert salvage_concatenated_tool_arguments(raw) == expected


def test_parse_tool_call_arguments_repair_warning_previews_the_first_200_characters(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    arguments: Final = '{"patient": "Jane Doe", "note": "' + "x" * 300 + '"'
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        result: Final = parse_tool_call_arguments(arguments, tool_name="lookup", context="test")

    assert result == {"patient": "Jane Doe", "note": "x" * 300}
    assert (
        f"Repaired truncated tool call arguments for tool 'lookup' (test). Original ({len(arguments)} chars): "
        f"{arguments[:200]}..." in caplog.text
    )
    assert arguments not in caplog.text


@pytest.mark.parametrize(
    ("arguments", "expected"),
    (
        ('{"patient": "Jane Doe"', {"patient": "Jane Doe"}),
        ('{"note": "' + "x" * 189 + '"', {"note": "x" * 189}),
    ),
)
def test_parse_tool_call_arguments_repair_warning_logs_arguments_up_to_200_characters_whole(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    arguments: str,
    expected: dict[str, str],
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        result: Final = parse_tool_call_arguments(arguments, tool_name="lookup", context="test")

    assert result == expected
    assert f"Original ({len(arguments)} chars): {arguments}\n" in caplog.text


def test_parse_tool_call_arguments_repair_warning_redacts_arguments_when_message_logging_is_off(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    arguments: Final = '{"patient": "Jane Doe"'
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        result: Final = parse_tool_call_arguments(arguments, tool_name="lookup", context="test")

    assert result == {"patient": "Jane Doe"}
    assert (
        f"Repaired truncated tool call arguments for tool '{REDACTED_BY_LITELLM}' "
        f"({REDACTED_BY_LITELLM}). Original ({len(arguments)} chars): {REDACTED_BY_LITELLM}" in caplog.text
    )
    assert "Jane Doe" not in caplog.text
    assert "lookup" not in caplog.text


def test_parse_tool_call_arguments_failure_keeps_full_arguments_when_message_logging_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    arguments: Final = '{"secret_canary_privacy_off": "keep-me'
    with pytest.raises(ValueError) as exc_info:
        parse_tool_call_arguments(arguments, tool_name="secret_tool", context="secret_context")

    error_msg: Final = str(exc_info.value)
    assert "secret_tool" in error_msg
    assert "secret_context" in error_msg
    assert arguments in error_msg
    assert exc_info.value.__cause__ is not None
    assert isinstance(exc_info.value.__cause__, json.JSONDecodeError)


def test_parse_tool_call_arguments_failure_redacts_when_message_logging_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import traceback

    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    arg_canary: Final = "CANARY_ARG_PARSE_FAIL_7f3a9c"
    tool_canary: Final = "CANARY_TOOL_PARSE_FAIL_7f3a9c"
    context_canary: Final = "CANARY_CONTEXT_PARSE_FAIL_7f3a9c"
    arguments: Final = f'{{"{arg_canary}": "unterminated'

    with pytest.raises(ValueError) as exc_info:
        parse_tool_call_arguments(arguments, tool_name=tool_canary, context=context_canary)

    error = exc_info.value
    error_text: Final = f"{error!s}\n{error!r}"
    formatted_tb: Final = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    assert "Failed to parse tool call arguments" in str(error)
    assert REDACTED_BY_LITELLM in str(error)
    assert arg_canary not in error_text
    assert tool_canary not in error_text
    assert context_canary not in error_text
    assert arg_canary not in formatted_tb
    assert tool_canary not in formatted_tb
    assert context_canary not in formatted_tb
    assert error.__cause__ is None
    assert error.__context__ is None


def test_parse_tool_call_arguments_failure_factory_warning_redacts_when_message_logging_is_off(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.litellm_core_utils.prompt_templates.factory import get_tool_calls_from_response

    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    arg_canary: Final = "CANARY_FACTORY_FAIL_ARG_88bc12"
    tool_canary: Final = "CANARY_FACTORY_FAIL_TOOL_88bc12"
    response: Final = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": tool_canary,
                                "arguments": f'{{"{arg_canary}": "unterminated',
                            },
                        }
                    ]
                }
            }
        ]
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        tool_calls: Final = get_tool_calls_from_response(response)

    assert tool_calls == [{"id": "call_1", "name": tool_canary, "arguments": {}}]
    assert "Failed to parse tool call arguments" in caplog.text
    assert REDACTED_BY_LITELLM in caplog.text
    assert arg_canary not in caplog.text
    assert tool_canary not in caplog.text


def test_get_tool_calls_from_response_salvage_warning_redacts_when_message_logging_is_off(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.litellm_core_utils.prompt_templates.factory import get_tool_calls_from_response

    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    tool_canary: Final = "CANARY_SALVAGE_TOOL_55aa01"
    value_canary: Final = "CANARY_SALVAGE_VALUE_55aa01"
    raw: Final = json.dumps({"flag": True}, separators=(",", ":")) + json.dumps(
        {"box": value_canary, "limit": 50}, separators=(",", ":")
    )
    response: Final = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_move",
                            "function": {"name": tool_canary, "arguments": raw},
                        }
                    ]
                }
            }
        ]
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        tool_calls: Final = get_tool_calls_from_response(response)

    assert tool_calls == [
        {"id": "call_move", "name": tool_canary, "arguments": {"flag": True}},
        {
            "id": "call_move__concat_1",
            "name": tool_canary,
            "arguments": {"box": value_canary, "limit": 50},
        },
    ]
    assert "Recovered 2 tool call(s) from concatenated JSON arguments" in caplog.text
    assert tool_canary not in caplog.text
    assert value_canary not in caplog.text
    assert "chat completions" not in caplog.text


def test_split_concatenated_json_objects_discard_warning_redacts_when_message_logging_is_off(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    tail_canary: Final = "CANARY_SPLIT_TAIL_21de44"
    raw: Final = '{"a": 1}{"b": "' + tail_canary

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        result: Final = split_concatenated_json_objects(raw)

    assert result == [{"a": 1}]
    assert "discarding unparseable tool-call arguments tail" in caplog.text
    assert "decode_start=" in caplog.text
    assert tail_canary not in caplog.text
