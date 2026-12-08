import base64
import copy
import functools
import json
import logging
import os
import sys
import tracemalloc
from collections.abc import Callable, Mapping
from typing import Final, cast

import pytest

import litellm
from litellm.constants import REDACTED_BY_LITELLM
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    ENCRYPTED_REASONING_SIGNATURE_PREFIX,
    TOOL_RESULT_IMAGE_BOUNDARY,
    TOOL_RESULT_IMAGE_PLACEHOLDER,
    add_system_prompt_to_messages,
    cache_control_as_prompt_cache_breakpoint,
    converse_redacted_content,
    convert_content_list_to_str,
    convert_text_parts_to_str,
    defs_unpacked,
    encrypted_content_from_signature,
    encrypted_reasoning_signature,
    get_file_ids_from_messages,
    get_format_from_file_id,
    get_semantic_cache_prompt_from_messages,
    get_str_from_messages,
    handle_any_messages_to_chat_completion_str_messages_conversion,
    hoist_images_from_tool_messages,
    is_encrypted_reasoning_block,
    merge_consecutive_system_messages,
    native_redacted_thinking_data,
    parse_tool_call_arguments,
    responses_reasoning_items_from_thinking_blocks,
    salvage_concatenated_tool_arguments,
    schema_grammar_branch_count,
    schema_has_open_object,
    schema_has_unresolvable_ref,
    schema_property_count,
    split_concatenated_json_objects,
    strip_encrypted_reasoning_from_messages,
    strip_litellm_internal_message_fields,
    strip_litellm_response_only_fields,
    system_messages_first,
    update_messages_with_model_file_ids,
    with_prompt_cache_breakpoint,
)
from litellm.types.llms.openai import AllMessageValues

_ARTIFACT_FIELD_PATTERN: Final = r'^(?!__.*__$)[^\p{Cc}\p{Cf}\p{Zl}\p{Zp}"\\./[\]]{1,200}$'
_ARTIFACT_DATA_ID_PATTERN: Final = r"^(?!\.\.?(?:\/|$))[A-Za-z0-9_\-.~:@+]{1,200}$"


def test_get_format_from_file_id():
    unified_file_id = "litellm_proxy:application/pdf;unified_id,cbbe3534-8bf8-4386-af00-f5f6b7e370bf"

    format = get_format_from_file_id(unified_file_id)

    assert format == "application/pdf"


def test_update_messages_with_model_file_ids():
    file_id = "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9wZGY7dW5pZmllZF9pZCxmYzdmMmVhNS0wZjUwLTQ5ZjYtODljMS03ZTZhNTRiMTIxMzg"
    model_id = "my_model_id"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this recording?"},
                {
                    "type": "file",
                    "file": {
                        "file_id": file_id,
                    },
                },
            ],
        },
    ]

    model_file_id_mapping = {file_id: {"my_model_id": "provider_file_id"}}

    updated_messages = update_messages_with_model_file_ids(messages, model_id, model_file_id_mapping)

    assert updated_messages == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this recording?"},
                {
                    "type": "file",
                    "file": {
                        "file_id": "provider_file_id",
                        "format": "application/pdf",
                    },
                },
            ],
        }
    ]


def test_handle_any_messages_to_chat_completion_str_messages_conversion_list():
    # Test with list of messages
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    result = handle_any_messages_to_chat_completion_str_messages_conversion(messages)
    assert len(result) == 2
    assert result[0] == messages[0]
    assert result[1] == messages[1]


def test_handle_any_messages_to_chat_completion_str_messages_conversion_dict():
    # Test with single dictionary message
    message = {"role": "user", "content": "Hello"}
    result = handle_any_messages_to_chat_completion_str_messages_conversion(message)
    assert len(result) == 1
    assert result[0]["input"] == json.dumps(message)


def test_handle_any_messages_to_chat_completion_str_messages_conversion_str():
    # Test with string message
    message = "Hello"
    result = handle_any_messages_to_chat_completion_str_messages_conversion(message)
    assert len(result) == 1
    assert result[0]["input"] == message


def test_handle_any_messages_to_chat_completion_str_messages_conversion_other():
    # Test with non-string/dict/list type
    message = 123
    result = handle_any_messages_to_chat_completion_str_messages_conversion(message)
    assert len(result) == 1
    assert result[0]["input"] == "123"


def test_handle_any_messages_to_chat_completion_str_messages_conversion_complex():
    # Test with complex nested structure
    message = {
        "role": "user",
        "content": {"text": "Hello", "metadata": {"timestamp": "2024-01-01"}},
    }
    result = handle_any_messages_to_chat_completion_str_messages_conversion(message)
    assert len(result) == 1
    assert result[0]["input"] == json.dumps(message)


def test_add_system_prompt_to_messages_prepend():
    """Adds system prompt at beginning when no system message exists."""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    result = add_system_prompt_to_messages(messages, "You are a helpful assistant.")
    assert result == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]


def test_add_system_prompt_to_messages_empty_prompt_unchanged():
    """Returns messages unchanged when system_prompt is empty."""
    messages = [{"role": "user", "content": "Hello"}]
    assert add_system_prompt_to_messages(messages, "") == messages
    assert add_system_prompt_to_messages(messages, None) == messages


def test_add_system_prompt_to_messages_merge_with_first_system():
    """Merges new prompt into first system message when merge_with_first_system=True."""
    messages = [
        {"role": "system", "content": "Existing system prompt."},
        {"role": "user", "content": "Hello"},
    ]
    result = add_system_prompt_to_messages(messages, "You are helpful.", merge_with_first_system=True)
    assert result == [
        {"role": "system", "content": "You are helpful.\n\nExisting system prompt."},
        {"role": "user", "content": "Hello"},
    ]


def test_add_system_prompt_to_messages_merge_with_first_system_adds_new_when_no_system():
    """When merge_with_first_system=True but no system message, adds new one at start."""
    messages = [{"role": "user", "content": "Hello"}]
    result = add_system_prompt_to_messages(messages, "You are helpful.", merge_with_first_system=True)
    assert result == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
    ]


def test_add_system_prompt_to_messages_empty_list():
    """Adds system prompt to empty messages list."""
    result = add_system_prompt_to_messages([], "You are helpful.")
    assert result == [{"role": "system", "content": "You are helpful."}]


def test_convert_prefix_message_to_non_prefix_messages():
    from litellm.litellm_core_utils.prompt_templates.common_utils import (
        convert_prefix_message_to_non_prefix_messages,
    )

    messages = [
        {"role": "assistant", "content": "value", "prefix": True},
    ]
    result = convert_prefix_message_to_non_prefix_messages(messages)
    assert result == [
        {
            "role": "system",
            "content": "You are a helpful assistant. You are given a message and you need to respond to it. You are also given a generated content. You need to respond to the message in continuation of the generated content. Do not repeat the same content. Your response should be in continuation of this text: ",
        },
        {"role": "assistant", "content": "value"},
    ]


# ── split_concatenated_json_objects tests ──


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


# ---------------------------------------------------------------------------
# Regression tests for non-OpenAI file content blocks.
#
# `type: "file"` is a public content-block discriminator. Several producers
# (LangChain v1, provider-native shapes, custom user code) emit blocks with
# `type: "file"` but without the OpenAI Chat Completions `file` sub-dict.
# The discovery helpers below are used unconditionally inside
# `AnthropicConfig.validate_environment`, so any crash there surfaces as a
# `500 InternalServerError` before the request is even dispatched.
# ---------------------------------------------------------------------------


def test_get_file_ids_from_messages_skips_langchain_v1_file_block():
    """A LangChain v1 standardized file block must not crash file-id discovery."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "summarise this PDF"},
                # LangChain v1 shape produced by `_normalize_messages`.
                # No `file` sub-dict: the discriminator is `type: "file"` but
                # the payload lives on `base64`/`mime_type` siblings.
                {
                    "type": "file",
                    "id": "lc_1",
                    "base64": "JVBERi0xLjQK",
                    "mime_type": "application/pdf",
                    "extras": {"file_format": "application/pdf"},
                },
            ],
        }
    ]

    assert get_file_ids_from_messages(messages) == []


def test_get_file_ids_from_messages_still_extracts_from_openai_shape():
    """Well-formed OpenAI file blocks still yield their file_id."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "file", "file": {"file_id": "file-abc"}},
            ],
        }
    ]

    assert get_file_ids_from_messages(messages) == ["file-abc"]


def test_get_file_ids_from_messages_mixed_shapes():
    """Mixed OpenAI and non-OpenAI file blocks: extract from the former,
    ignore the latter."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "file", "file": {"file_id": "file-keep"}},
                {
                    "type": "file",
                    "id": "lc_2",
                    "base64": "AAA",
                    "mime_type": "application/pdf",
                },
            ],
        }
    ]

    assert get_file_ids_from_messages(messages) == ["file-keep"]


def test_get_file_ids_from_messages_file_field_not_dict():
    """`file` set to a non-dict value (e.g. stringified payload) must not crash."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "file", "file": "unexpectedly-a-string"},
            ],
        }
    ]

    assert get_file_ids_from_messages(messages) == []


def test_get_file_ids_from_messages_skips_bare_string_content_items():
    messages = [
        {
            "role": "user",
            "content": [
                "what type of file is this?",
                {"type": "file", "file": {"file_id": "file-abc"}},
            ],
        }
    ]

    assert get_file_ids_from_messages(messages) == ["file-abc"]


def test_update_messages_with_model_file_ids_skips_non_openai_file_blocks():
    """`update_messages_with_model_file_ids` is also called on user content
    before provider dispatch. It must tolerate non-OpenAI file blocks the same
    way."""
    langchain_v1_block = {
        "type": "file",
        "id": "lc_3",
        "base64": "AAA",
        "mime_type": "application/pdf",
    }
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                langchain_v1_block,
            ],
        }
    ]

    updated = update_messages_with_model_file_ids(messages, "model-1", {})

    # Messages pass through unchanged when there is no `file` sub-dict to remap.
    assert updated == messages


# Reusable fixture (decodes to: litellm_proxy:application/pdf;unified_id,...;
# target_model_names,gpt-4o;llm_output_file_id,file-ECBPW7ML9g7XHdwGgUPZaM;
# llm_output_file_model_id,...)
UNIFIED_FILE_ID_B64 = (
    "bGl0ZWxsbV9wcm94eTphcHBsaWNhdGlvbi9wZGY7dW5pZmllZF9pZCw2YzBiNTg5MC04OTE0"
    "LTQ4ZTAtYjhmNC0wYWU1ZWQzYzE0YTU7dGFyZ2V0X21vZGVsX25hbWVzLGdwdC00bztsbG1f"
    "b3V0cHV0X2ZpbGVfaWQsZmlsZS1FQ0JQVzdNTDlnN1hIZHdHZ1VQWmFNO2xsbV9vdXRwdXRf"
    "ZmlsZV9tb2RlbF9pZCxlMjY0NTNmOWU3NmU3OTkzNjgwZDAwNjhkOThjMWY0Y2MyMDViYmFk"
    "MDk2N2EzM2M2NjQ4OTM1NjhjYTc0M2My"
)


def test_update_messages_with_model_file_ids_decodes_unified_id_when_mapping_empty():
    """When the mapping is empty (e.g. multi-replica cache miss), the function
    must decode the base64-encoded unified file id and substitute the embedded
    llm_output_file_id — mirroring the Responses-API sibling."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this recording?"},
                {
                    "type": "file",
                    "file": {
                        "file_id": UNIFIED_FILE_ID_B64,
                        "format": "audio/wav",
                    },
                },
            ],
        }
    ]

    updated = update_messages_with_model_file_ids(messages, "any-model-id", {})

    assert updated[0]["content"][1]["file"]["file_id"] == "file-ECBPW7ML9g7XHdwGgUPZaM"
    # Customer-supplied format is preserved (this is the field whose absence
    # the misleading error message used to complain about).
    assert updated[0]["content"][1]["file"]["format"] == "audio/wav"


def test_update_messages_with_model_file_ids_mapping_takes_precedence_over_decode():
    """When both mapping and decode would resolve, the mapping must win
    (preserves per-deployment routing precision)."""
    mapping = {UNIFIED_FILE_ID_B64: {"model-A": "mapped-provider-file-id"}}
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_id": UNIFIED_FILE_ID_B64,
                        "format": "application/pdf",
                    },
                },
            ],
        }
    ]

    updated = update_messages_with_model_file_ids(messages, "model-A", mapping)

    assert updated[0]["content"][0]["file"]["file_id"] == "mapped-provider-file-id"


def test_update_messages_with_model_file_ids_non_unified_passes_through():
    """A raw provider id (e.g. gs:// URI or a random string) must be left
    untouched when the mapping doesn't resolve it. The decode fallback must
    not corrupt non-unified ids."""
    raw_id = "gs://my-bucket/uploads/abc-123.wav"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "file", "file": {"file_id": raw_id, "format": "audio/wav"}},
            ],
        }
    ]

    updated = update_messages_with_model_file_ids(messages, "model-A", {})

    assert updated[0]["content"][0]["file"]["file_id"] == raw_id


def test_update_messages_with_model_file_ids_mapping_miss_falls_back_to_decode():
    """A mapping that exists but doesn't contain this file_id should still
    trigger the decode fallback — covers the case where the hook resolved
    *some* ids but not this one."""
    other_id = "some-other-file-id"
    mapping = {other_id: {"model-A": "other-provider-id"}}
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {"file_id": UNIFIED_FILE_ID_B64, "format": "audio/wav"},
                },
            ],
        }
    ]

    updated = update_messages_with_model_file_ids(messages, "model-A", mapping)

    assert updated[0]["content"][0]["file"]["file_id"] == "file-ECBPW7ML9g7XHdwGgUPZaM"


def test_update_messages_with_model_file_ids_tolerates_non_dict_content_items():
    """Content list items aren't always dicts. text_completion forwards
    token-ids (list of ints, or list of list of ints for batch) through
    this path. The function must skip non-dict items instead of indexing
    into them."""
    messages_token_ids = [{"role": "user", "content": [15496, 995]}]
    messages_token_ids_batch = [{"role": "user", "content": [[15496, 995], [9906, 0]]}]

    # Both should pass through unchanged without raising.
    assert update_messages_with_model_file_ids(messages_token_ids, "model-A", {}) == messages_token_ids
    assert update_messages_with_model_file_ids(messages_token_ids_batch, "model-A", {}) == messages_token_ids_batch


class TestExtractFileDataBareStr:
    """``extract_file_data`` used to accept bare ``str`` values and ``open()``
    them server-side. When the helper runs inside a proxy request handler the
    value is attacker-controlled, so the open() call was a textbook arbitrary
    local file read. Lock the new contract: bare ``str`` is rejected with a
    clear migration message; ``pathlib.Path`` is still accepted for SDK
    ergonomics because it's a Python-level type that HTTP form values can't
    fabricate."""

    def test_rejects_bare_str(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            extract_file_data,
        )

        with pytest.raises(ValueError, match="does not accept bare str inputs"):
            extract_file_data("/etc/passwd")

    def test_accepts_pathlib_path(self):
        import tempfile
        from pathlib import Path

        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            extract_file_data,
        )

        content = b"hello"
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            tmp_path = Path(f.name)

        try:
            extracted = extract_file_data(tmp_path)
            assert extracted.get("content") == content
        finally:
            os.unlink(str(tmp_path))

    def test_accepts_bytes(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            extract_file_data,
        )

        extracted = extract_file_data(b"raw bytes content")
        assert extracted.get("content") == b"raw bytes content"

    def test_accepts_tuple(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            extract_file_data,
        )

        extracted = extract_file_data(("foo.txt", b"raw bytes content"))
        assert extracted.get("filename") == "foo.txt"
        assert extracted.get("content") == b"raw bytes content"


class TestUnpackLegacyDefs:
    """Cover the public ``unpack_legacy_defs`` helper directly so the no-op
    branches (non-dict input, schema with no legacy/OpenAPI defs) are exercised
    without needing a provider-specific entry point.
    """

    @pytest.mark.parametrize(
        "value",
        [None, [], "string-not-a-dict", 42, 1.5, True, set(), tuple()],
    )
    def test_non_dict_returns_unchanged_no_op(self, value):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        # Should never raise; returns the input unchanged.
        assert unpack_legacy_defs(value) is value
        assert unpack_legacy_defs(value, copy=True) is value

    def test_dict_without_legacy_defs_is_no_op(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        schema = {
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/A"}},
            "$defs": {"A": {"type": "string"}},
        }
        snapshot = json.loads(json.dumps(schema))

        # No `definitions` and no `components.schemas` -> early return, no work.
        out = unpack_legacy_defs(schema)
        assert out is schema
        assert schema == snapshot, "schema mutated despite no legacy defs"

    def test_components_with_no_schemas_block_is_no_op(self):
        """``components`` without a ``schemas`` sub-key must not be popped."""
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "components": {"securitySchemes": {"foo": "bar"}},
        }
        snapshot = json.loads(json.dumps(schema))

        unpack_legacy_defs(schema)
        assert schema == snapshot, "components without schemas was incorrectly popped"

    def test_legitimate_schema_within_budget_succeeds(self):
        """A flat schema with many distinct ``$ref``s into small targets must
        inline cleanly under the default budget -- the budget rejects bombs,
        not legitimately-shaped schemas.
        """
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        n = 200
        schema = {
            "type": "object",
            "properties": {f"f{i}": {"$ref": f"#/definitions/T{i}"} for i in range(n)},
            "definitions": {f"T{i}": {"type": "string"} for i in range(n)},
        }

        out = unpack_legacy_defs(schema)
        assert "definitions" not in out
        for i in range(n):
            assert out["properties"][f"f{i}"] == {"type": "string"}

    # Schema-bomb amplification vectors. ``max_inlined_bytes`` is the universal
    # measure of expansion: every other dimension (ref count, node count,
    # scalar size) reduces to bytes-on-the-wire, so a single byte budget
    # closes all three vectors at once.

    def test_rejects_fan_out_bomb(self):
        """Each level multiplies refs (cycle detection only stops re-entry
        along the *same* path). Must trip the byte budget."""
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        depth, fanout = 12, 2  # 2**12 = 4096 leaves
        definitions = {
            f"L{i}": {
                "type": "object",
                "properties": {f"x{j}": {"$ref": f"#/definitions/L{i + 1}"} for j in range(fanout)},
            }
            for i in range(depth)
        }
        definitions[f"L{depth}"] = {"type": "string"}
        schema = {
            "type": "object",
            "properties": {"root": {"$ref": "#/definitions/L0"}},
            "definitions": definitions,
        }

        with pytest.raises(ValueError, match="byte budget"):
            unpack_legacy_defs(schema, max_inlined_bytes=100_000)

    def test_rejects_target_amplification_bomb(self):
        """Few refs each deep-copying one large target -- bounded total
        expanded bytes catches it even though ref count is small."""
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        big = {
            "type": "object",
            "properties": {f"p{i}": {"type": "string"} for i in range(100)},
        }
        schema = {
            "type": "object",
            "properties": {f"r{i}": {"$ref": "#/definitions/Big"} for i in range(50)},
            "definitions": {"Big": big},
        }

        with pytest.raises(ValueError, match="byte budget"):
            unpack_legacy_defs(schema, max_inlined_bytes=10_000)

    def test_rejects_scalar_byte_amplification_bomb(self):
        """Many ``$ref``s to a target containing one large scalar (e.g. a
        long ``description``, ``const`` value, or ``enum`` entry). A
        node-counter would treat this as 1 node per resolution and miss it;
        a byte budget catches the actual wire-size amplification.
        """
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        big_description = "x" * 100_000  # 100KB string
        schema = {
            "type": "object",
            "properties": {f"r{i}": {"$ref": "#/definitions/Big"} for i in range(50)},
            "definitions": {
                "Big": {"type": "string", "description": big_description},
            },
        }
        # 50 refs * ~100KB string == ~5MB cumulative; 1MB budget trips.
        with pytest.raises(ValueError, match="byte budget"):
            unpack_legacy_defs(schema, max_inlined_bytes=1_000_000)

    def test_budget_does_not_trip_for_legitimate_large_schema(self):
        """An OpenAPI-derived tool with ~50 small targets must inline cleanly
        under the default ``max_inlined_bytes`` budget."""
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        schema = {
            "type": "object",
            "properties": {f"r{i}": {"$ref": f"#/components/schemas/T{i}"} for i in range(50)},
            "components": {
                "schemas": {
                    f"T{i}": {
                        "type": "object",
                        "properties": {f"p{j}": {"type": "string"} for j in range(5)},
                    }
                    for i in range(50)
                }
            },
        }

        out = unpack_legacy_defs(schema)
        assert "components" not in out
        assert out["properties"]["r0"]["properties"]["p0"] == {"type": "string"}

    def test_a_defs_ref_is_inlined_from_the_legacy_block_beside_it(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        address: Final = {"type": "object", "properties": {"city": {"type": "string"}}}
        schema: Final = {
            "type": "object",
            "properties": {"home": {"$ref": "#/$defs/Address"}},
            "definitions": {"Address": address},
        }

        out: Final = unpack_legacy_defs(schema)

        assert out["properties"]["home"] == address

    def test_a_boolean_definition_is_inlined_as_the_schema_it_means(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        schema: Final = {
            "type": "object",
            "properties": {"anything": {"$ref": "#/definitions/Anything"}, "nothing": {"$ref": "#/definitions/Nothing"}},
            "definitions": {"Anything": True, "Nothing": False},
        }

        out: Final = unpack_legacy_defs(schema)

        assert out == {"type": "object", "properties": {"anything": {}, "nothing": {"not": {}}}}

    @pytest.mark.parametrize(
        "legacy_blocks",
        [
            {"definitions": 5},
            {"definitions": {"A": {"type": "string"}}, "components": {"schemas": ["not", "a", "map"]}},
            {"definitions": {"A": {"type": "string"}}, "components": 5},
        ],
        ids=["definitions_is_a_number", "components_schemas_is_a_list", "components_is_a_number"],
    )
    def test_a_malformed_legacy_block_is_left_for_the_provider_to_judge(self, legacy_blocks):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        schema: Final = {"type": "object", "properties": {"a": {"$ref": "#/definitions/A"}}, **legacy_blocks}

        out: Final = unpack_legacy_defs(copy.deepcopy(schema))

        assert out == schema

    def test_memory_stays_linear_in_schema_size_with_many_definitions(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        n: Final = 2_000
        schema: Final = {
            "type": "object",
            "properties": {f"f{i}": {"$ref": f"#/definitions/T{i}"} for i in range(n)},
            "definitions": {f"T{i}": {"type": "string"} for i in range(n)},
        }
        schema_bytes: Final = len(json.dumps(schema))

        tracemalloc.start()
        try:
            out: Final = unpack_legacy_defs(schema)
            peak_bytes: Final = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        assert all(out["properties"][f"f{i}"] == {"type": "string"} for i in range(n))
        assert peak_bytes < 50 * schema_bytes

    def test_nested_definitions_shadow_outer_ones_of_the_same_name(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_legacy_defs,
        )

        schema: Final = {
            "type": "object",
            "properties": {
                "outer": {"$ref": "#/definitions/T"},
                "inner": {
                    "type": "object",
                    "properties": {"value": {"$ref": "#/definitions/T"}},
                    "definitions": {"T": {"type": "integer"}},
                },
            },
            "definitions": {"T": {"type": "string"}},
        }

        out: Final = unpack_legacy_defs(schema)

        assert out["properties"]["outer"] == {"type": "string"}
        assert out["properties"]["inner"]["properties"]["value"] == {"type": "integer"}

    def test_a_defs_block_that_is_not_a_map_is_ignored(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_defs,
        )

        schema: Final = {
            "type": "object",
            "properties": {
                "item": {
                    "type": "object",
                    "properties": {"value": {"$ref": "#/definitions/T"}},
                    "$defs": ["not", "a", "map"],
                }
            },
        }

        unpack_defs(schema, {"T": {"type": "string"}})

        assert schema["properties"]["item"]["properties"]["value"] == {"type": "string"}

    def test_a_ref_that_is_not_a_string_is_left_as_is(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            unpack_defs,
        )

        schema: Final = {
            "type": "object",
            "properties": {
                "odd": {"$ref": 5},
                "value": {"$ref": "#/definitions/T"},
            },
        }

        unpack_defs(schema, {"T": {"type": "string"}})

        assert schema["properties"] == {"odd": {"$ref": 5}, "value": {"type": "string"}}


class TestTextCompletionPromptToMessages:
    """`/v1/completions` prompt wrapping, shared by the real-time and batch paths."""

    def test_string_prompt_becomes_single_user_message(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            text_completion_prompt_to_messages,
        )

        assert text_completion_prompt_to_messages("summarize this") == ({"role": "user", "content": "summarize this"},)

    def test_list_of_strings_becomes_one_message_each(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            text_completion_prompt_to_messages,
        )

        assert text_completion_prompt_to_messages(["first", "second"]) == (
            {"role": "user", "content": "first"},
            {"role": "user", "content": "second"},
        )

    @pytest.mark.parametrize(
        "prompt",
        [
            [1, 2, 3],
            [[1, 2], [3, 4]],
            ["ok", 7],
            [],
            "",
            None,
            {"role": "user"},
        ],
    )
    def test_unsupported_prompt_shapes_raise(self, prompt):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            text_completion_prompt_to_messages,
        )

        with pytest.raises(ValueError, match="non-empty string or a non-empty list of strings"):
            text_completion_prompt_to_messages(prompt)


DATA_URI_PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
BOUNDARY_PART = {"type": "text", "text": TOOL_RESULT_IMAGE_BOUNDARY}


def _tool_msg(content, tool_call_id="call_1"):
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


def _assistant_tool_call_msg(*tool_call_ids):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": tid, "type": "function", "function": {"name": "read_image", "arguments": "{}"}}
            for tid in tool_call_ids
        ],
    }


def test_hoist_images_from_tool_messages_bare_data_uri_string_passes_through():
    messages = [
        {"role": "user", "content": "read the image"},
        _assistant_tool_call_msg("call_1"),
        _tool_msg(DATA_URI_PNG),
    ]

    result = hoist_images_from_tool_messages(messages)

    assert result is messages


def test_hoist_images_from_tool_messages_structured_image_part():
    messages = [
        _assistant_tool_call_msg("call_1"),
        _tool_msg([{"type": "image_url", "image_url": {"url": DATA_URI_PNG}}]),
    ]

    result = hoist_images_from_tool_messages(messages)

    assert len(result) == 3
    assert result[1]["content"] == TOOL_RESULT_IMAGE_PLACEHOLDER
    assert result[2]["role"] == "user"
    assert result[2]["content"] == [BOUNDARY_PART, {"type": "image_url", "image_url": {"url": DATA_URI_PNG}}]


def test_hoist_images_from_tool_messages_keeps_text_parts_in_tool_message():
    messages = [
        _assistant_tool_call_msg("call_1"),
        _tool_msg(
            [
                {"type": "text", "text": "screenshot follows"},
                {"type": "image_url", "image_url": {"url": DATA_URI_PNG}},
            ]
        ),
    ]

    result = hoist_images_from_tool_messages(messages)

    assert result[1]["content"] == [{"type": "text", "text": "screenshot follows"}]
    assert result[2]["content"] == [BOUNDARY_PART, {"type": "image_url", "image_url": {"url": DATA_URI_PNG}}]


def test_hoist_images_from_tool_messages_parallel_tool_calls_insert_after_run():
    messages = [
        _assistant_tool_call_msg("call_1", "call_2"),
        _tool_msg([{"type": "image_url", "image_url": {"url": DATA_URI_PNG}}], tool_call_id="call_1"),
        _tool_msg([{"type": "image_url", "image_url": {"url": "https://example.com/pic.png"}}], tool_call_id="call_2"),
        {"role": "assistant", "content": "looking"},
    ]

    result = hoist_images_from_tool_messages(messages)

    roles = [m["role"] for m in result]
    assert roles == ["assistant", "tool", "tool", "user", "assistant"]
    assert result[1]["content"] == TOOL_RESULT_IMAGE_PLACEHOLDER
    assert result[2]["content"] == TOOL_RESULT_IMAGE_PLACEHOLDER
    assert result[3]["content"] == [
        BOUNDARY_PART,
        {"type": "image_url", "image_url": {"url": DATA_URI_PNG}},
        {"type": "image_url", "image_url": {"url": "https://example.com/pic.png"}},
    ]


def test_hoist_images_from_tool_messages_no_tool_messages_returns_input_unchanged():
    messages = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": DATA_URI_PNG}}]},
        {"role": "assistant", "content": "a cat"},
    ]

    result = hoist_images_from_tool_messages(messages)

    assert result is messages


def test_hoist_images_from_tool_messages_text_only_tool_message_unchanged():
    messages = [
        _assistant_tool_call_msg("call_1"),
        _tool_msg("plain text result"),
        _tool_msg([{"type": "text", "text": "another"}], tool_call_id="call_2"),
    ]

    result = hoist_images_from_tool_messages(messages)

    assert result is messages


def test_hoist_images_from_tool_messages_does_not_mutate_input():
    tool_message = _tool_msg([{"type": "image_url", "image_url": {"url": DATA_URI_PNG}}])
    messages = [_assistant_tool_call_msg("call_1"), tool_message]

    hoist_images_from_tool_messages(messages)

    assert tool_message["content"] == [{"type": "image_url", "image_url": {"url": DATA_URI_PNG}}]
    assert len(messages) == 2


@pytest.mark.parametrize(
    "sibling_content",
    [None, [{"type": "text", "text": "42 files"}]],
    ids=["none_content", "text_only_list"],
)
def test_hoist_images_from_tool_messages_imageless_sibling_in_image_run_unchanged(sibling_content):
    imageless_tool_msg = _tool_msg(sibling_content, tool_call_id="call_2")
    messages = [
        _assistant_tool_call_msg("call_1", "call_2"),
        _tool_msg([{"type": "image_url", "image_url": {"url": DATA_URI_PNG}}]),
        imageless_tool_msg,
    ]

    result = hoist_images_from_tool_messages(messages)

    assert [m["role"] for m in result] == ["assistant", "tool", "tool", "user"]
    assert result[1]["content"] == TOOL_RESULT_IMAGE_PLACEHOLDER
    assert result[2] is imageless_tool_msg
    assert result[3]["content"] == [BOUNDARY_PART, {"type": "image_url", "image_url": {"url": DATA_URI_PNG}}]


def test_hoist_images_from_tool_messages_earlier_tool_run_without_images_unchanged():
    messages = [
        _assistant_tool_call_msg("call_1"),
        _tool_msg("plain text result"),
        _assistant_tool_call_msg("call_2"),
        _tool_msg([{"type": "image_url", "image_url": {"url": DATA_URI_PNG}}], tool_call_id="call_2"),
    ]

    result = hoist_images_from_tool_messages(messages)

    assert [m["role"] for m in result] == ["assistant", "tool", "assistant", "tool", "user"]
    assert result[1]["content"] == "plain text result"
    assert result[3]["content"] == TOOL_RESULT_IMAGE_PLACEHOLDER
    assert result[4]["content"] == [BOUNDARY_PART, {"type": "image_url", "image_url": {"url": DATA_URI_PNG}}]


class TestCustomToolFormatShapeConversion:
    def test_flat_grammar_to_chat_shape(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            convert_custom_tool_format_to_chat_shape,
        )

        assert convert_custom_tool_format_to_chat_shape(
            {"type": "grammar", "definition": "start: patch", "syntax": "lark"}
        ) == {"type": "grammar", "grammar": {"definition": "start: patch", "syntax": "lark"}}

    def test_nested_grammar_to_responses_shape(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            convert_custom_tool_format_to_responses_shape,
        )

        assert convert_custom_tool_format_to_responses_shape(
            {"type": "grammar", "grammar": {"definition": "start: patch", "syntax": "regex"}}
        ) == {"type": "grammar", "definition": "start: patch", "syntax": "regex"}

    def test_both_directions_are_idempotent_and_pass_text_through(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            convert_custom_tool_format_to_chat_shape,
            convert_custom_tool_format_to_responses_shape,
        )

        flat = {"type": "grammar", "definition": "d", "syntax": "lark"}
        nested = {"type": "grammar", "grammar": {"definition": "d", "syntax": "lark"}}
        text = {"type": "text"}
        assert convert_custom_tool_format_to_chat_shape(nested) == nested
        assert convert_custom_tool_format_to_responses_shape(flat) == flat
        assert convert_custom_tool_format_to_chat_shape(text) == text
        assert convert_custom_tool_format_to_responses_shape(text) == text
        assert convert_custom_tool_format_to_chat_shape(convert_custom_tool_format_to_responses_shape(nested)) == nested

    def test_unrecognized_formats_pass_through(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            convert_custom_tool_format_to_chat_shape,
            convert_custom_tool_format_to_responses_shape,
        )

        for weird in ({}, {"type": "grammar"}, {"type": "future_format", "x": 1}):
            assert convert_custom_tool_format_to_chat_shape(dict(weird)) in (weird, {"type": "grammar", "grammar": {}})
            assert convert_custom_tool_format_to_responses_shape(dict(weird)) == weird


# --- x-litellm-model upload-path decoding (litellm #29830) -------------------


def _xlitellm_encoded(raw_id: str, model: str) -> str:
    from litellm.proxy.openai_files_endpoints.common_utils import (
        encode_file_id_with_model,
    )

    return encode_file_id_with_model(raw_id, model)


def test_update_messages_with_model_file_ids_decodes_xlitellm_encoded_id():
    """x-litellm-model upload returns `file-<b64(litellm:<raw>;model,<m>)>`.
    Without decoding, the encoded id leaks to upstream OpenAI and errors as
    'Files [...] were not found'. Decode it back to raw provider id."""
    raw_id = "file-ExTuCawUqxEMjVFK6xwR9B"
    encoded_id = _xlitellm_encoded(raw_id, "gpt-5.1")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this."},
                {"type": "file", "file": {"file_id": encoded_id}},
            ],
        }
    ]

    updated = update_messages_with_model_file_ids(messages, "model-A", {})

    assert updated[0]["content"][1]["file"]["file_id"] == raw_id


def test_update_responses_input_with_model_file_ids_decodes_xlitellm_encoded_id():
    """Same bug on /v1/responses path. Without decoding the encoded id (>64
    chars), OpenAI rejects with 'string too long. Expected ... maximum length
    64'."""
    from litellm.litellm_core_utils.prompt_templates.common_utils import (
        update_responses_input_with_model_file_ids,
    )

    raw_id = "file-ExTuCawUqxEMjVFK6xwR9B"
    encoded_id = _xlitellm_encoded(raw_id, "gpt-5.1")
    input_items = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Summarize."},
                {"type": "input_file", "file_id": encoded_id},
            ],
        }
    ]

    updated = update_responses_input_with_model_file_ids(input_items)

    assert updated[0]["content"][1]["file_id"] == raw_id


def test_update_messages_xlitellm_decode_does_not_override_mapping():
    """If the call-site already resolved a provider id via the mapping, that
    wins. The new decode fallback runs only when no mapping match."""
    raw_id = "file-ExTuCawUqxEMjVFK6xwR9B"
    encoded_id = _xlitellm_encoded(raw_id, "gpt-5.1")
    mapping = {encoded_id: {"model-A": "provider-explicit-id"}}
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "file", "file": {"file_id": encoded_id}},
            ],
        }
    ]

    updated = update_messages_with_model_file_ids(messages, "model-A", mapping)

    assert updated[0]["content"][0]["file"]["file_id"] == "provider-explicit-id"


_CACHED_TEXT: Final = {"type": "text", "text": "loaded", "cache_control": {"type": "ephemeral"}}
_IMAGE_PART: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}


@pytest.mark.parametrize(
    ("content", "expected_content"),
    [
        pytest.param(
            [
                {"type": "text", "text": "WebFetch tool loaded successfully."},
                {"type": "tool_reference", "tool_name": "WebFetch"},
            ],
            [
                {"type": "text", "text": "WebFetch tool loaded successfully."},
                {"type": "text", "text": "\nLoaded tool WebFetch."},
            ],
            id="text-then-reference",
        ),
        pytest.param(
            [
                {"type": "text", "text": "foo"},
                {"type": "text", "text": "bar"},
                {"type": "tool_reference", "tool_name": "get_weather"},
            ],
            [
                {"type": "text", "text": "foo"},
                {"type": "text", "text": "bar"},
                {"type": "text", "text": "\nLoaded tool get_weather."},
            ],
            id="split-text-then-reference",
        ),
        pytest.param(
            [{"type": "tool_reference", "tool_name": "WebFetch"}, _CACHED_TEXT],
            [{"type": "text", "text": "Loaded tool WebFetch.\n"}, _CACHED_TEXT],
            id="reference-then-cached-text",
        ),
        pytest.param(
            [{"type": "tool_reference", "tool_name": ""}, {"type": "text", "text": "1 tool found"}],
            [{"type": "text", "text": "1 tool found"}],
            id="nameless-reference-beside-text",
        ),
        pytest.param(
            [_IMAGE_PART, {"type": "tool_reference", "tool_name": "get_weather"}],
            [_IMAGE_PART, {"type": "text", "text": "Loaded tool get_weather."}],
            id="image-then-reference",
        ),
    ],
)
def test_a_tool_result_with_other_parts_keeps_its_list_with_each_reference_in_place(
    content: list[object], expected_content: list[object]
):
    from litellm.litellm_core_utils.prompt_templates.common_utils import (
        tool_reference_parts_as_text_in_tool_messages,
    )

    messages: Final = [_assistant_tool_call_msg("call_1"), _tool_msg(content)]

    result: Final = tool_reference_parts_as_text_in_tool_messages(messages)

    assert result[1] == {"role": "tool", "tool_call_id": "call_1", "content": expected_content}


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(
            [
                {"type": "tool_reference", "tool_name": "get_weather"},
                {"type": "text", "text": "Loaded tool get_[KEYWORD_REDACTED]_forecast."},
            ],
            id="kept-reference-then-masked-line",
        ),
        pytest.param(
            [
                {"type": "text", "text": "Matches:"},
                {"type": "tool_reference", "tool_name": "get_weather"},
                {"type": "tool_reference", "tool_name": "get_forecast"},
            ],
            id="text-then-references",
        ),
        pytest.param(
            [
                {"type": "tool_reference", "tool_name": "get_weather"},
                {"type": "text", "text": "a"},
                {"type": "text", "text": "b"},
                {"type": "tool_reference", "tool_name": "get_forecast"},
            ],
            id="references-around-split-text",
        ),
    ],
)
def test_a_provider_joining_the_text_parts_reads_each_loaded_tool_on_its_own_line(content: list[object]):
    from litellm.litellm_core_utils.prompt_templates.common_utils import (
        tool_reference_parts_as_text_in_tool_messages,
    )

    rendered: Final = tool_reference_parts_as_text_in_tool_messages(
        [_assistant_tool_call_msg("call_1"), _tool_msg(content)]
    )[1]

    assert isinstance(rendered["content"], list)
    assert convert_text_parts_to_str(rendered) == convert_content_list_to_str(
        cast(AllMessageValues, _tool_msg(content))
    )


def test_reference_only_tool_result_names_each_loaded_tool():
    from litellm.litellm_core_utils.prompt_templates.common_utils import (
        tool_reference_parts_as_text_in_tool_messages,
    )

    messages = [
        _assistant_tool_call_msg("call_1"),
        _tool_msg(
            [
                {"type": "tool_reference", "tool_name": "WebFetch"},
                {"type": "tool_reference", "tool_name": "WebSearch"},
            ]
        ),
    ]

    result: Final = tool_reference_parts_as_text_in_tool_messages(messages)

    assert result[1] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "Loaded tool WebFetch.\nLoaded tool WebSearch.",
    }


def test_nameless_tool_references_leave_an_empty_tool_result():
    from litellm.litellm_core_utils.prompt_templates.common_utils import (
        tool_reference_parts_as_text_in_tool_messages,
    )

    messages = [
        _assistant_tool_call_msg("call_1"),
        _tool_msg([{"type": "tool_reference", "tool_name": ""}, {"type": "tool_reference"}]),
    ]

    result: Final = tool_reference_parts_as_text_in_tool_messages(messages)

    assert result[1] == {"role": "tool", "tool_call_id": "call_1", "content": ""}


@pytest.mark.parametrize(
    ("content", "flattened"),
    [
        pytest.param(
            [
                {"type": "text", "text": "Matches:"},
                {"type": "tool_reference", "tool_name": "get_weather"},
                {"type": "tool_reference", "tool_name": "get_forecast"},
            ],
            "Matches:\nLoaded tool get_weather.\nLoaded tool get_forecast.",
            id="text-then-references",
        ),
        pytest.param(
            [
                {"type": "tool_reference", "tool_name": "WebFetch"},
                {"type": "text", "text": "loaded", "cache_control": {"type": "ephemeral"}},
            ],
            "Loaded tool WebFetch.\nloaded",
            id="reference-then-cached-text",
        ),
        pytest.param(
            [
                {"type": "text", "text": "Matches:", "cache_control": {"type": "ephemeral"}},
                {"type": "tool_reference", "tool_name": "get_weather"},
            ],
            "Matches:\nLoaded tool get_weather.",
            id="cached-text-then-reference",
        ),
        pytest.param(
            [
                {"type": "tool_reference", "tool_name": "get_weather"},
                {"type": "text", "text": "a"},
                {"type": "text", "text": "b"},
                {"type": "tool_reference", "tool_name": "get_forecast"},
            ],
            "Loaded tool get_weather.\nab\nLoaded tool get_forecast.",
            id="references-around-split-text",
        ),
        pytest.param(
            [{"type": "tool_reference", "tool_name": ""}, {"type": "tool_reference"}],
            "",
            id="nameless-references",
        ),
    ],
)
def test_a_tool_result_flattened_to_text_names_each_loaded_tool(content: list[object], flattened: str):
    assert convert_content_list_to_str(cast(AllMessageValues, _tool_msg(content))) == flattened


@pytest.mark.parametrize(
    "text_parts",
    [
        pytest.param([{"type": "text", "text": "kept"}], id="one-text-part"),
        pytest.param([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], id="two-text-parts"),
        pytest.param([{"type": "input_text", "text": "kept?"}], id="input-text-part"),
    ],
)
def test_a_tool_reference_leaves_the_flattened_text_of_the_other_parts_unchanged(text_parts: list[object]):
    reference: Final = {"type": "tool_reference", "tool_name": "get_weather"}
    text_only: Final = convert_content_list_to_str(cast(AllMessageValues, _tool_msg(text_parts)))

    flattened: Final = convert_content_list_to_str(cast(AllMessageValues, _tool_msg([*text_parts, reference])))

    assert text_only
    assert flattened == f"{text_only}\nLoaded tool get_weather."


def test_tool_messages_without_references_pass_through():
    from litellm.litellm_core_utils.prompt_templates.common_utils import (
        tool_reference_parts_as_text_in_tool_messages,
    )

    messages = [
        _assistant_tool_call_msg("call_1"),
        _tool_msg([{"type": "text", "text": "plain result"}]),
    ]

    assert tool_reference_parts_as_text_in_tool_messages(messages) is messages


def test_tool_reference_rewrite_leaves_non_tool_messages_alone():
    from litellm.litellm_core_utils.prompt_templates.common_utils import (
        tool_reference_parts_as_text_in_tool_messages,
    )

    user_message = {"role": "user", "content": [{"type": "tool_reference", "tool_name": "WebFetch"}]}
    messages = [
        user_message,
        _assistant_tool_call_msg("call_1"),
        _tool_msg([{"type": "tool_reference", "tool_name": "WebFetch"}]),
    ]

    result: Final = tool_reference_parts_as_text_in_tool_messages(messages)

    assert result[0] == user_message
    assert result[2]["content"] == "Loaded tool WebFetch."


class TestSystemMessagesFirst:
    def test_stable_partition_keeps_order_within_each_group(self):
        messages = [
            {"role": "user", "content": "u1"},
            {"role": "system", "content": "s1"},
            {"role": "assistant", "content": "a1"},
            {"role": "developer", "content": "d1"},
            {"role": "tool", "tool_call_id": "c1", "content": "t1"},
            {"role": "system", "content": "s2"},
        ]

        result = system_messages_first(messages)

        assert [m["content"] for m in result] == ["s1", "d1", "s2", "u1", "a1", "t1"]
        assert [m["content"] for m in messages] == ["u1", "s1", "a1", "d1", "t1", "s2"]
        assert all(
            result_message is original for result_message, original in zip(result[3:], messages[::2], strict=True)
        )

    @pytest.mark.parametrize(
        "messages",
        [
            [],
            [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}],
            [{"role": "system", "content": "s1"}, {"role": "user", "content": "u1"}],
            [{"role": "system", "content": "s1"}, {"role": "system", "content": "s2"}],
        ],
    )
    def test_already_ordered_messages_come_back_unchanged(self, messages):
        assert system_messages_first(messages) == messages


class TestFlattenTopLevelSchemaCombinators:
    def _customer_anyof_schema(self):
        return {
            "type": "object",
            "anyOf": [
                {
                    "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}},
                    "required": ["id", "enabled"],
                },
                {
                    "properties": {"id": {"type": "string"}, "schedule": {"type": "string"}},
                    "required": ["id", "schedule"],
                },
            ],
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        }

    def test_merges_anyof_branches_into_object_schema(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        result = flatten_top_level_schema_combinators(self._customer_anyof_schema())

        assert "anyOf" not in result
        assert result["type"] == "object"
        assert set(result["properties"]) == {"id", "enabled", "schedule"}
        assert result["properties"]["enabled"] == {"type": "boolean"}
        assert result["required"] == ["id"]

    def test_typeless_anyof_of_object_branches_gets_intersected_required(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "anyOf": [
                {
                    "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}},
                    "required": ["id", "enabled"],
                },
                {
                    "properties": {"id": {"type": "string"}, "schedule": {"type": "string"}},
                    "required": ["id", "schedule"],
                },
            ]
        }

        result = flatten_top_level_schema_combinators(schema)

        assert result["type"] == "object"
        assert "anyOf" not in result
        assert result["required"] == ["id"]

    def test_allof_required_is_the_union_of_branches(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "allOf": [
                {"properties": {"id": {"type": "string"}}, "required": ["id"]},
                {"properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]},
            ],
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "allOf" not in result
        assert result["required"] == ["enabled", "id"]
        assert set(result["properties"]) == {"id", "enabled"}

    def test_top_level_schema_wins_property_collisions(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "anyOf": [
                {"properties": {"id": {"type": "integer"}}},
                {"properties": {"id": {"type": "number"}}},
            ],
            "properties": {"id": {"type": "string"}},
        }

        result = flatten_top_level_schema_combinators(schema)

        assert result["properties"]["id"] == {"type": "string"}

    def test_drops_openai_rejected_scalar_keys_on_object_schema(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "enum": [{"id": "a"}],
            "const": {"id": "a"},
            "not": {"required": ["other"]},
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "enum" not in result
        assert "const" not in result
        assert "not" not in result
        assert result["properties"] == {"id": {"type": "string"}}

    def test_resolves_local_ref_branches_from_defs(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "anyOf": [{"$ref": "#/$defs/Enable"}, {"$ref": "#/$defs/Schedule"}],
            "$defs": {
                "Enable": {
                    "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}},
                    "required": ["id", "enabled"],
                },
                "Schedule": {
                    "properties": {"id": {"type": "string"}, "schedule": {"type": "string"}},
                    "required": ["id", "schedule"],
                },
            },
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "anyOf" not in result
        assert result["type"] == "object"
        assert set(result["properties"]) == {"id", "enabled", "schedule"}
        assert result["required"] == ["id"]
        assert "$defs" in result

    def test_flattens_nested_combinator_branch_from_definitions(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "oneOf": [
                {"$ref": "#/definitions/Toggle"},
                {"allOf": [{"properties": {"schedule": {"type": "string"}}, "required": ["schedule"]}]},
            ],
            "definitions": {"Toggle": {"properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]}},
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "oneOf" not in result
        assert set(result["properties"]) == {"enabled", "schedule"}
        assert "required" not in result

    def test_unresolvable_ref_branch_leaves_schema_untouched(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "anyOf": [{"$ref": "https://example.com/schemas/automation.json"}],
            "properties": {"id": {"type": "string"}},
        }

        assert flatten_top_level_schema_combinators(schema) is schema

    def test_self_referencing_ref_branch_leaves_schema_untouched(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "anyOf": [{"$ref": "#/$defs/Node"}],
            "$defs": {"Node": {"type": "object", "anyOf": [{"$ref": "#/$defs/Node"}]}},
        }

        assert flatten_top_level_schema_combinators(schema) is schema

    @pytest.mark.parametrize("boolean_branch", [True, False])
    def test_boolean_branch_leaves_schema_untouched(self, boolean_branch):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "type": "object",
            "anyOf": [boolean_branch, {"properties": {"id": {"type": "string"}}, "required": ["id"]}],
        }

        assert flatten_top_level_schema_combinators(schema) is schema

    def test_root_required_is_combined_with_branch_required(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        allof_schema = {
            "type": "object",
            "required": ["id"],
            "properties": {"id": {"type": "string"}},
            "allOf": [{"properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]}],
        }
        anyof_schema = {
            "type": "object",
            "required": ["id"],
            "properties": {"id": {"type": "string"}},
            "anyOf": [
                {"properties": {"name": {"type": "string"}, "a": {"type": "string"}}, "required": ["name", "a"]},
                {"properties": {"name": {"type": "string"}, "b": {"type": "string"}}, "required": ["name", "b"]},
            ],
        }

        assert flatten_top_level_schema_combinators(allof_schema)["required"] == ["enabled", "id"]
        assert flatten_top_level_schema_combinators(anyof_schema)["required"] == ["id", "name"]

    def test_repeated_refs_are_expanded_once(self):
        import time

        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        fan_out, chain_length = 8, 8
        schema = {
            "type": "object",
            "anyOf": [{"$ref": "#/$defs/Level0"}],
            "$defs": {
                **{
                    f"Level{level}": {"anyOf": [{"$ref": f"#/$defs/Level{level + 1}"}] * fan_out}
                    for level in range(chain_length)
                },
                f"Level{chain_length}": {"type": "object", "properties": {"id": {"type": "string"}}},
            },
        }

        started = time.perf_counter()
        result = flatten_top_level_schema_combinators(schema)

        assert time.perf_counter() - started < 5
        assert "anyOf" not in result
        assert result["properties"] == {"id": {"type": "string"}}

    def test_nesting_past_the_depth_cap_leaves_schema_untouched(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        def nested(levels):
            leaf = {"type": "object", "properties": {"id": {"type": "string"}}}
            return functools.reduce(lambda inner, _: {"type": "object", "anyOf": [inner]}, range(levels), leaf)

        shallow, deep = nested(20), nested(40)

        assert "anyOf" not in flatten_top_level_schema_combinators(shallow)
        assert flatten_top_level_schema_combinators(deep) is deep

    @pytest.mark.parametrize(
        "branches",
        [
            [{"required": ["enabled"]}, {"required": ["schedule"]}],
            [{"type": "object", "required": ["enabled"]}, {"type": "object", "required": ["schedule"]}],
        ],
    )
    def test_typeless_root_with_properties_flattens_branches_without_properties(self, branches):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}, "schedule": {"type": "string"}},
            "required": ["id"],
            "anyOf": branches,
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "anyOf" not in result
        assert result["type"] == "object"
        assert set(result["properties"]) == {"id", "enabled", "schedule"}
        assert result["required"] == ["id"]

    def test_typeless_root_flattens_typed_object_branches_without_properties(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {
            "anyOf": [
                {"type": "object", "properties": {"id": {"type": "string"}}},
                {"type": "object", "required": ["id"]},
            ]
        }

        result = flatten_top_level_schema_combinators(schema)

        assert "anyOf" not in result
        assert result["type"] == "object"
        assert result["properties"] == {"id": {"type": "string"}}
        assert "required" not in result

    def test_non_object_union_passes_through_unchanged(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {"anyOf": [{"type": "string"}, {"type": "number"}]}

        assert flatten_top_level_schema_combinators(schema) is schema

    def test_schema_without_rejected_keys_is_returned_as_is(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = {"type": "object", "properties": {"nested": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}

        assert flatten_top_level_schema_combinators(schema) is schema

    def test_input_schema_is_never_mutated(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_top_level_schema_combinators,
        )

        schema = self._customer_anyof_schema()
        snapshot = json.loads(json.dumps(schema))

        flatten_top_level_schema_combinators(schema)

        assert schema == snapshot


class TestToolWithSanitizedParameters:
    def _anyof_tool(self):
        return {
            "type": "function",
            "function": {
                "name": "automation_update",
                "description": "Update an automation",
                "parameters": {
                    "type": "object",
                    "anyOf": [
                        {
                            "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}},
                            "required": ["id", "enabled"],
                        },
                        {
                            "properties": {"id": {"type": "string"}, "schedule": {"type": "string"}},
                            "required": ["id", "schedule"],
                        },
                    ],
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                },
            },
        }

    def test_flattens_anyof_parameters_into_new_tool(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_combinators_and_drop_non_python_regex_patterns,
            tool_with_sanitized_parameters,
        )

        tool = self._anyof_tool()
        result = tool_with_sanitized_parameters(tool, flatten_combinators_and_drop_non_python_regex_patterns)

        assert result is not tool
        parameters = result["function"]["parameters"]
        assert "anyOf" not in parameters
        assert parameters["type"] == "object"
        assert set(parameters["properties"]) == {"id", "enabled", "schedule"}
        assert parameters["required"] == ["id"]
        assert result["function"]["name"] == "automation_update"
        assert tool == self._anyof_tool()

    def test_clean_parameters_return_the_same_tool_object(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_combinators_and_drop_non_python_regex_patterns,
            tool_with_sanitized_parameters,
        )

        tool = {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
            },
        }

        assert tool_with_sanitized_parameters(tool, flatten_combinators_and_drop_non_python_regex_patterns) is tool

    def test_pattern_only_sanitizer_drops_the_regex_and_keeps_the_union(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_non_python_regex_patterns,
            tool_with_sanitized_parameters,
        )

        tool = self._anyof_tool()
        tool["function"]["parameters"]["properties"]["id"]["pattern"] = _ARTIFACT_FIELD_PATTERN

        result = tool_with_sanitized_parameters(tool, drop_non_python_regex_patterns)

        parameters = result["function"]["parameters"]
        assert parameters["properties"]["id"] == {"type": "string"}
        assert parameters["anyOf"] == self._anyof_tool()["function"]["parameters"]["anyOf"]
        assert tool["function"]["parameters"]["properties"]["id"]["pattern"] == _ARTIFACT_FIELD_PATTERN

    @pytest.mark.parametrize(
        "tool",
        [
            {"type": "function"},
            {"type": "function", "function": "not-a-dict"},
            {"type": "function", "function": {"name": "no_params"}},
            {"type": "function", "function": {"name": "bad_params", "parameters": "not-a-dict"}},
        ],
    )
    def test_non_dict_function_or_parameters_return_the_same_tool_object(self, tool):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            flatten_combinators_and_drop_non_python_regex_patterns,
            tool_with_sanitized_parameters,
        )

        assert tool_with_sanitized_parameters(tool, flatten_combinators_and_drop_non_python_regex_patterns) is tool

    def test_sanitizes_the_input_schema_of_an_anthropic_tool(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_lookaround_regex_patterns,
            tool_with_sanitized_parameters,
        )

        tool = {
            "name": "ArtifactData",
            "description": "Read a shared database",
            "input_schema": {
                "type": "object",
                "properties": {"doc_id": {"type": "string", "pattern": _ARTIFACT_DATA_ID_PATTERN}},
            },
        }

        result = tool_with_sanitized_parameters(tool, drop_lookaround_regex_patterns)

        assert result == {
            "name": "ArtifactData",
            "description": "Read a shared database",
            "input_schema": {"type": "object", "properties": {"doc_id": {"type": "string"}}},
        }
        assert tool["input_schema"]["properties"]["doc_id"]["pattern"] == _ARTIFACT_DATA_ID_PATTERN

    def test_returns_the_same_anthropic_tool_when_its_schema_has_nothing_to_drop(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_lookaround_regex_patterns,
            tool_with_sanitized_parameters,
        )

        tool = {"name": "Read", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}

        assert tool_with_sanitized_parameters(tool, drop_lookaround_regex_patterns) is tool


def _regex_schema(pattern):
    return {
        "type": "object",
        "properties": {
            "field": {"type": "string", "pattern": pattern},
            "writes": {
                "type": "array",
                "items": {"properties": {"doc_id": {"type": "string", "pattern": pattern}}},
            },
            "query": {"anyOf": [{"type": "string", "pattern": pattern}, {"type": "null"}]},
            "pair": {"type": "array", "prefixItems": [{"type": "string", "pattern": pattern}]},
            "extra": {"type": "object", "additionalProperties": {"type": "string", "pattern": pattern}},
            "tagged": {
                "type": "object",
                "patternProperties": {pattern: {"type": "string"}, "^x_": {"type": "integer"}},
            },
        },
        "$defs": {"segment": {"type": "string", "pattern": pattern}},
        "required": ["field"],
    }


class TestDropNonPythonRegexPatterns:
    """Claude Code's Artifact tool declares ECMA-262 ``\\p{..}`` escapes that OpenAI's
    validator, which compiles ``pattern`` values and ``patternProperties`` keys with
    Python ``re``, refuses as "not a 'regex'"."""

    def test_drops_every_regex_python_re_rejects_from_every_schema_position(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_non_python_regex_patterns,
        )

        schema = _regex_schema(_ARTIFACT_FIELD_PATTERN)

        result = drop_non_python_regex_patterns(schema)

        assert '"pattern"' not in json.dumps(result)
        properties = result["properties"]
        assert properties["field"] == {"type": "string"}
        assert properties["writes"]["items"]["properties"]["doc_id"] == {"type": "string"}
        assert properties["query"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
        assert properties["pair"]["prefixItems"] == [{"type": "string"}]
        assert properties["extra"]["additionalProperties"] == {"type": "string"}
        assert properties["tagged"]["patternProperties"] == {"^x_": {"type": "integer"}}
        assert result["$defs"]["segment"] == {"type": "string"}
        assert result["required"] == ["field"]
        assert schema == _regex_schema(_ARTIFACT_FIELD_PATTERN)

    def test_keeps_regexes_python_re_compiles_and_returns_the_same_object(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_non_python_regex_patterns,
        )

        schema = _regex_schema(r'^(?!__.*__$)[^"\\./[\]]{1,200}$')

        assert drop_non_python_regex_patterns(schema) is schema

    def test_pattern_keys_inside_data_positions_are_not_regexes(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_non_python_regex_patterns,
        )

        schema = {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "template": {"type": "object", "default": {"pattern": _ARTIFACT_FIELD_PATTERN}},
                "samples": {"type": "array", "examples": [{"pattern": _ARTIFACT_FIELD_PATTERN}]},
                "fixed": {"const": {"pattern": _ARTIFACT_FIELD_PATTERN}},
                "vendor": {"type": "string", "x-litellm": {"pattern": _ARTIFACT_FIELD_PATTERN}},
            },
            "required": ["pattern"],
        }

        assert drop_non_python_regex_patterns(schema) is schema

    def test_regex_nested_past_what_python_re_can_parse_is_dropped_not_raised(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_non_python_regex_patterns,
        )

        schema = {
            "type": "object",
            "properties": {"deep": {"type": "string", "pattern": "(" * 2000 + "a" + ")" * 2000}},
        }

        assert drop_non_python_regex_patterns(schema)["properties"]["deep"] == {"type": "string"}

    def test_walks_schemas_deeper_than_the_interpreter_recursion_limit(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_non_python_regex_patterns,
        )

        depth = sys.getrecursionlimit()
        leaf = {"type": "string", "pattern": _ARTIFACT_FIELD_PATTERN}
        schema = functools.reduce(
            lambda inner, _: {"type": "object", "properties": {"child": inner}}, range(depth), leaf
        )

        result = drop_non_python_regex_patterns(schema)

        assert functools.reduce(lambda node, _: node["properties"]["child"], range(depth), result) == {"type": "string"}
        assert functools.reduce(lambda node, _: node["properties"]["child"], range(depth), schema) is leaf

    def test_leaves_levels_past_the_json_nesting_limit_alone(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_non_python_regex_patterns,
        )

        leaf = {"type": "string", "pattern": _ARTIFACT_FIELD_PATTERN}
        schema = functools.reduce(
            lambda inner, _: {"type": "object", "properties": {"child": inner}}, range(1100), leaf
        )

        assert drop_non_python_regex_patterns(schema) is schema


class TestDropLookaroundRegexPatterns:
    """Kimi K3 and Grok 4.6/4.7 on Bedrock Converse reject every tool schema regex that
    uses a lookaround assertion, Claude Code's ``ArtifactData`` ``pattern`` included."""

    @pytest.mark.parametrize(
        "pattern",
        [r"^(?!x).*$", r"^(?=.*a).*$", r"^.*(?<!x)$", r"^.*(?<=a)$", _ARTIFACT_DATA_ID_PATTERN],
        ids=["negative-lookahead", "positive-lookahead", "negative-lookbehind", "positive-lookbehind", "ArtifactData"],
    )
    def test_drops_every_lookaround_regex_from_every_schema_position(self, pattern):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_lookaround_regex_patterns,
        )

        schema = _regex_schema(pattern)

        result = drop_lookaround_regex_patterns(schema)

        assert '"pattern"' not in json.dumps(result)
        properties = result["properties"]
        assert properties["field"] == {"type": "string"}
        assert properties["writes"]["items"]["properties"]["doc_id"] == {"type": "string"}
        assert properties["query"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
        assert properties["pair"]["prefixItems"] == [{"type": "string"}]
        assert properties["extra"]["additionalProperties"] == {"type": "string"}
        assert properties["tagged"]["patternProperties"] == {"^x_": {"type": "integer"}}
        assert result["$defs"]["segment"] == {"type": "string"}
        assert result["required"] == ["field"]
        assert schema == _regex_schema(pattern)

    @pytest.mark.parametrize(
        "pattern",
        [r"^[A-Za-z0-9_\-.~:@+]{1,200}$", r"^(?:a|b)+$", r"^(?P<name>\w+)$", r"^(?i)abc$", r"^[^\p{Cc}\p{Cf}]{1,200}$"],
        ids=["plain", "non-capturing-group", "named-group", "inline-flag", "non-python-without-lookaround"],
    )
    def test_keeps_regexes_without_lookaround_and_returns_the_same_object(self, pattern):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_lookaround_regex_patterns,
        )

        schema = _regex_schema(pattern)

        assert drop_lookaround_regex_patterns(schema) is schema

    def test_lookaround_inside_data_positions_is_not_a_regex(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_lookaround_regex_patterns,
        )

        schema = {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "template": {"type": "object", "default": {"pattern": _ARTIFACT_DATA_ID_PATTERN}},
                "hint": {"type": "string", "description": "ids match " + _ARTIFACT_DATA_ID_PATTERN},
            },
            "required": ["pattern"],
        }

        assert drop_lookaround_regex_patterns(schema) is schema


@pytest.mark.parametrize(
    ("dropper", "patterns"),
    [
        ("drop_non_python_regex_patterns", (_ARTIFACT_FIELD_PATTERN, r"^\p{L}+$")),
        ("drop_lookaround_regex_patterns", (_ARTIFACT_DATA_ID_PATTERN, r"^(?=.*[a-z])\w+$")),
    ],
    ids=["non-python", "lookaround"],
)
class TestDroppedPatternPropertiesKeepTheirNamesAllowed:
    """Dropping a ``patternProperties`` key from an object closed by ``additionalProperties:
    false`` must not ban the names that key allowed: its value schema takes over as the
    object's ``additionalProperties``."""

    @staticmethod
    def _drop(dropper):
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            drop_lookaround_regex_patterns,
            drop_non_python_regex_patterns,
        )

        return {
            "drop_non_python_regex_patterns": drop_non_python_regex_patterns,
            "drop_lookaround_regex_patterns": drop_lookaround_regex_patterns,
        }[dropper]

    def test_closed_object_takes_the_dropped_value_schema(self, dropper, patterns):
        schema = {
            "type": "object",
            "patternProperties": {patterns[0]: {"type": "string", "pattern": patterns[0]}},
            "additionalProperties": False,
        }

        assert self._drop(dropper)(schema) == {
            "type": "object",
            "patternProperties": {},
            "additionalProperties": {"type": "string"},
        }

    def test_closed_object_losing_two_entries_accepts_either_value_schema(self, dropper, patterns):
        schema = {
            "type": "object",
            "patternProperties": {
                patterns[0]: {"type": "string"},
                patterns[1]: {"type": "integer"},
                "^x_": {"type": "boolean"},
            },
            "additionalProperties": False,
        }

        assert self._drop(dropper)(schema) == {
            "type": "object",
            "patternProperties": {"^x_": {"type": "boolean"}},
            "additionalProperties": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        }

    def test_object_with_its_own_additional_properties_schema_keeps_it(self, dropper, patterns):
        schema = {
            "type": "object",
            "patternProperties": {patterns[0]: {"type": "string"}},
            "additionalProperties": {"type": "integer"},
        }

        assert self._drop(dropper)(schema) == {
            "type": "object",
            "patternProperties": {},
            "additionalProperties": {"type": "integer"},
        }


class TestRequestContainsImageContent:
    """One detector for every dialect that reaches pre-routing hooks untranslated."""

    @pytest.mark.parametrize(
        "part",
        [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
            {"type": "input_image", "image_url": "data:image/png;base64,aGk="},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
            {
                "type": "tool_result",
                "tool_use_id": "tu_1",
                "content": [{"type": "image", "source": {"type": "base64", "data": "aGk="}}],
            },
        ],
    )
    def test_detects_every_image_dialect_including_tool_results(self, part):
        from litellm.litellm_core_utils.prompt_templates.common_utils import request_contains_image_content

        messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}, part]}]
        assert request_contains_image_content(messages) is True

    @pytest.mark.parametrize(
        "messages",
        [
            [{"role": "user", "content": "plain string"}],
            [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "x"}}]}],
            [{"role": "user", "content": [{"type": "tool_result", "content": [{"type": "text", "text": "ok"}]}]}],
            [{"role": "user", "content": None}],
            [],
        ],
    )
    def test_ignores_text_audio_and_degenerate_shapes(self, messages):
        from litellm.litellm_core_utils.prompt_templates.common_utils import request_contains_image_content

        assert request_contains_image_content(messages) is False

    def test_hostile_nesting_is_depth_bounded(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import request_contains_image_content

        nested: dict = {"type": "image", "source": {"type": "base64", "data": "aGk="}}
        for _ in range(50):
            nested = {"type": "tool_result", "content": [nested]}
        assert request_contains_image_content([{"role": "user", "content": [nested]}]) is False


class TestEncryptedReasoningReplay:
    """Regression for https://github.com/BerriAI/litellm/issues/40288."""

    def test_signature_round_trips_the_encrypted_content(self):
        assert encrypted_content_from_signature(encrypted_reasoning_signature("gAAAA_bytes")) == "gAAAA_bytes"

    @pytest.mark.parametrize(
        "signature", [None, "", "ErcBCkgIValidAnthropicSignature", "litellm_encrypted_reasoning:", 7]
    )
    def test_anything_else_is_not_encrypted_content(self, signature):
        assert encrypted_content_from_signature(signature) is None

    def test_encrypted_thinking_block_replays_its_own_item(self):
        items = responses_reasoning_items_from_thinking_blocks(
            [{"type": "thinking", "thinking": "Plan.", "signature": encrypted_reasoning_signature("gAAAA_1")}]
        )
        assert items == (
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Plan."}],
                "encrypted_content": "gAAAA_1",
            },
        )

    def test_encrypted_redacted_block_replays_with_an_empty_summary(self):
        items = responses_reasoning_items_from_thinking_blocks(
            [{"type": "redacted_thinking", "data": encrypted_reasoning_signature("gAAAA_1")}]
        )
        assert items == ({"type": "reasoning", "summary": [], "encrypted_content": "gAAAA_1"},)

    def test_plain_blocks_collapse_into_one_summary_item_around_encrypted_ones(self):
        items = responses_reasoning_items_from_thinking_blocks(
            [
                {"type": "thinking", "thinking": "A.", "signature": None},
                {"type": "thinking", "thinking": "B.", "signature": ""},
                {"type": "thinking", "thinking": "C.", "signature": encrypted_reasoning_signature("gAAAA_c")},
                {"type": "redacted_thinking", "data": "anthropic-minted-opaque-data"},
                {"type": "thinking", "thinking": "D."},
            ]
        )
        assert items == (
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "A."}, {"type": "summary_text", "text": "B."}],
            },
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "C."}], "encrypted_content": "gAAAA_c"},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "D."}]},
        )
        assert all("id" not in item for item in items)

    def test_blocks_without_text_or_encrypted_content_produce_nothing(self):
        assert responses_reasoning_items_from_thinking_blocks([{"type": "thinking", "thinking": ""}]) == ()
        assert responses_reasoning_items_from_thinking_blocks([]) == ()

    @pytest.mark.parametrize(
        ("block", "expected"),
        [
            ({"type": "thinking", "thinking": "x", "signature": encrypted_reasoning_signature("g")}, True),
            ({"type": "redacted_thinking", "data": encrypted_reasoning_signature("g")}, True),
            ({"type": "thinking", "thinking": "x", "signature": ENCRYPTED_REASONING_SIGNATURE_PREFIX}, True),
            ({"type": "redacted_thinking", "data": ENCRYPTED_REASONING_SIGNATURE_PREFIX}, True),
            ({"type": "thinking", "thinking": "x", "signature": "ErcBCkgIValid"}, False),
            ({"type": "redacted_thinking", "data": "EmwKAhgBEgy"}, False),
            ({"type": "text", "text": encrypted_reasoning_signature("g")}, False),
            ("not a block", False),
        ],
    )
    def test_is_encrypted_reasoning_block(self, block, expected):
        assert is_encrypted_reasoning_block(block) is expected

    def test_strip_drops_every_bridge_tagged_block_and_leaves_no_unsigned_thinking_behind(self):
        assistant_content = [
            {"type": "thinking", "thinking": "minted by Anthropic", "signature": "ErcBCkgIValid"},
            {"type": "thinking", "thinking": "packed by the bridge", "signature": encrypted_reasoning_signature("g1")},
            {"type": "redacted_thinking", "data": encrypted_reasoning_signature("g2")},
            {"type": "thinking", "thinking": "", "signature": encrypted_reasoning_signature("g3")},
            {"type": "text", "text": "answer"},
        ]
        messages = [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": assistant_content},
            {"role": "user", "content": [{"type": "text", "text": "follow-up"}]},
        ]

        strip_encrypted_reasoning_from_messages(messages)

        assert messages[1]["content"] is assistant_content
        assert assistant_content == [
            {"type": "thinking", "thinking": "minted by Anthropic", "signature": "ErcBCkgIValid"},
            {"type": "text", "text": "answer"},
        ]
        assert all(block["signature"] for block in assistant_content if block["type"] == "thinking")
        assert messages[0] == {"role": "user", "content": "question"}
        assert messages[2] == {"role": "user", "content": [{"type": "text", "text": "follow-up"}]}

    def test_strip_uses_predicate_to_keep_selected_encrypted_blocks(self):
        kept_signature = encrypted_reasoning_signature("keep")
        stripped_signature = encrypted_reasoning_signature("strip")
        content = [
            {"type": "thinking", "thinking": "keep", "signature": kept_signature},
            {"type": "thinking", "thinking": "strip", "signature": stripped_signature},
        ]
        messages = [{"role": "assistant", "content": content}]

        strip_encrypted_reasoning_from_messages(messages, should_strip=lambda block: block.get("thinking") == "strip")

        assert messages[0]["content"] is content
        assert content == [{"type": "thinking", "thinking": "keep", "signature": kept_signature}]

    @pytest.mark.parametrize(
        "messages",
        [
            "not a list",
            None,
            [{"role": "user", "content": None}],
            [{"role": "user", "content": "plain string"}],
            ["not a message"],
            [{"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "signature": "ErcBCkgIValid"}]}],
        ],
    )
    def test_strip_leaves_history_without_bridge_reasoning_untouched(self, messages):
        before = copy.deepcopy(messages)

        strip_encrypted_reasoning_from_messages(messages)

        assert messages == before


class TestMergeConsecutiveSystemMessages:
    def test_merges_each_run_of_string_system_messages_with_a_blank_line(self):
        messages = [
            {"role": "system", "content": "You are terse.", "cache_control": {"type": "ephemeral"}},
            {"role": "system", "content": "Skills: none."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "system", "content": "Reminder A"},
            {"role": "system", "content": "Reminder B"},
            {"role": "user", "content": "Bye"},
        ]

        merged = merge_consecutive_system_messages(messages)

        assert merged == [
            {"role": "system", "content": "You are terse.\n\nSkills: none.", "cache_control": {"type": "ephemeral"}},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "system", "content": "Reminder A\n\nReminder B"},
            {"role": "user", "content": "Bye"},
        ]

    def test_merges_into_text_parts_when_any_system_content_is_a_list(self):
        cached_part = {"type": "text", "text": "Skills: none.", "cache_control": {"type": "ephemeral"}}
        messages = [
            {"role": "system", "content": "You are terse."},
            {"role": "system", "content": [cached_part, {"type": "text", "text": "Be brief."}]},
            {"role": "system", "content": "Answer in English."},
            {"role": "user", "content": "Hello"},
        ]

        merged = merge_consecutive_system_messages(messages)

        assert merged == [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "You are terse."},
                    cached_part,
                    {"type": "text", "text": "Be brief."},
                    {"type": "text", "text": "Answer in English."},
                ],
            },
            {"role": "user", "content": "Hello"},
        ]
        assert merged[0]["content"][1] is cached_part

    @pytest.mark.parametrize(
        "messages",
        [
            [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hello"}],
            [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}],
            [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": "Reminder"},
            ],
            [],
        ],
        ids=["single-system", "no-system", "separated-systems", "empty"],
    )
    def test_leaves_messages_without_consecutive_system_messages_untouched(self, messages):
        before = copy.deepcopy(messages)

        merged = merge_consecutive_system_messages(messages)

        assert merged == before
        assert [message is original for message, original in zip(merged, messages)] == [True] * len(messages)

    @pytest.mark.parametrize(
        ("messages", "expected_content"),
        [
            ([{"role": "system"}, {"role": "system", "content": "Skills: none."}], "Skills: none."),
            ([{"role": "system", "content": "You are terse."}, {"role": "system"}], "You are terse."),
            (
                [{"role": "system"}, {"role": "system", "content": [{"type": "text", "text": "Be brief."}]}],
                [{"type": "text", "text": "Be brief."}],
            ),
        ],
        ids=["missing-then-str", "str-then-missing", "missing-then-list"],
    )
    def test_skips_system_messages_without_content_when_merging(self, messages, expected_content):
        merged = merge_consecutive_system_messages([*messages, {"role": "user", "content": "Hello"}])

        assert merged == [{"role": "system", "content": expected_content}, {"role": "user", "content": "Hello"}]

    def test_keeps_the_first_message_when_no_system_message_in_the_run_has_content(self):
        merged = merge_consecutive_system_messages(
            [{"role": "system"}, {"role": "system"}, {"role": "user", "content": "Hi"}]
        )

        assert merged == [{"role": "system"}, {"role": "user", "content": "Hi"}]


_CLAUDE_CODE_TOOL_TURN: Final = [
    {"role": "user", "content": "list the files"},
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "ls"}}],
    },
    {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "calc.py test_calc.py"}],
    },
]


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        pytest.param(_CLAUDE_CODE_TOOL_TURN, "list the filescalc.py test_calc.py", id="tool-result-string"),
        pytest.param(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [
                                {"type": "text", "text": "x = 1"},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}},
                            ],
                        }
                    ],
                }
            ],
            "x = 1",
            id="tool-result-blocks",
        ),
        pytest.param(
            [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1"}]}],
            "",
            id="tool-result-without-content",
        ),
        pytest.param(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [{"type": "tool_reference", "tool_name": "WebFetch"}],
                        }
                    ],
                }
            ],
            "Loaded tool WebFetch.",
            id="tool-result-tool-reference",
        ),
    ],
)
def test_get_semantic_cache_prompt_from_messages_keeps_tool_result_text(
    messages: list[dict[str, object]], expected: str
) -> None:
    assert get_semantic_cache_prompt_from_messages(messages) == expected


def test_get_semantic_cache_prompt_from_messages_differs_from_the_turn_before_it() -> None:
    assert get_str_from_messages(_CLAUDE_CODE_TOOL_TURN) == get_str_from_messages(_CLAUDE_CODE_TOOL_TURN[:1])
    assert get_semantic_cache_prompt_from_messages(_CLAUDE_CODE_TOOL_TURN) != get_semantic_cache_prompt_from_messages(
        _CLAUDE_CODE_TOOL_TURN[:1]
    )


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([{"role": "system", "content": "be brief. "}, {"role": "user", "content": "hello"}], id="strings"),
        pytest.param(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is "},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                        {"type": "text", "text": "this?"},
                    ],
                }
            ],
            id="text-parts",
        ),
        pytest.param(
            [
                {"role": "assistant"},
                {"role": "assistant", "content": None},
                {"role": "user", "content": ""},
                {"role": "tool", "content": "small", "search_results": [{"source": "s", "title": "t", "content": []}]},
            ],
            id="empty-content-and-search-results",
        ),
    ],
)
def test_get_semantic_cache_prompt_from_messages_matches_get_str_from_messages_without_tool_results(
    messages: list[dict[str, object]],
) -> None:
    assert get_semantic_cache_prompt_from_messages(messages) == get_str_from_messages(messages)


def test_get_str_from_messages_keeps_the_text_a_fallback_block_carries_like_a_text_block() -> None:
    user_turn: Final = {"role": "user", "content": "Hi"}
    reply: Final = {"type": "text", "text": "Hello"}
    with_fallback: Final = [user_turn, {"role": "assistant", "content": [{"type": "fallback", "text": "carried"}, reply]}]
    with_text: Final = [user_turn, {"role": "assistant", "content": [{"type": "text", "text": "carried"}, reply]}]

    assert get_str_from_messages(with_fallback) == get_str_from_messages(with_text)


def test_cache_control_is_replaced_by_an_explicit_prompt_cache_breakpoint_on_the_same_block() -> None:
    marked: Final = {"type": "text", "text": "rules", "cache_control": {"type": "ephemeral", "ttl": "1h"}}

    assert cache_control_as_prompt_cache_breakpoint(marked) == {
        "type": "text",
        "text": "rules",
        "prompt_cache_breakpoint": {"mode": "explicit"},
    }


def test_a_block_without_cache_control_is_returned_untouched() -> None:
    unmarked: Final = {"type": "text", "text": "rules"}

    assert cache_control_as_prompt_cache_breakpoint(unmarked) is unmarked


def test_a_breakpoint_the_client_wrote_survives_a_message_level_mark_ttl_included() -> None:
    block: Final = {
        "type": "input_text",
        "text": "rules",
        "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"},
    }

    assert with_prompt_cache_breakpoint(block, {"mode": "explicit"}) is block


def test_a_breakpoint_the_client_wrote_survives_a_per_part_cache_control() -> None:
    both: Final = {
        "type": "input_text",
        "text": "rules",
        "cache_control": {"type": "ephemeral"},
        "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"},
    }

    assert cache_control_as_prompt_cache_breakpoint(both) == {
        "type": "input_text",
        "text": "rules",
        "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"},
    }


_NATIVE_REDACTED_DATA: Final = "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3rAFBa8cr3qpP"
_CONVERSE_REDACTED_DATA: Final = base64.b64encode(_NATIVE_REDACTED_DATA.encode()).decode()


@pytest.mark.parametrize(
    "data, native",
    [
        pytest.param(_NATIVE_REDACTED_DATA, _NATIVE_REDACTED_DATA, id="claude-native"),
        pytest.param(_CONVERSE_REDACTED_DATA, _NATIVE_REDACTED_DATA, id="converse-wrapped-legacy-history"),
        pytest.param(
            encrypted_reasoning_signature("gAAAA_1"), encrypted_reasoning_signature("gAAAA_1"), id="openai-encrypted"
        ),
        pytest.param("", "", id="blank"),
        pytest.param(base64.b64encode(b"not base64!").decode(), base64.b64encode(b"not base64!").decode(), id="b64-once"),
    ],
)
def test_native_redacted_thinking_data_only_unwraps_the_converse_base64_layer(data: str, native: str) -> None:
    assert native_redacted_thinking_data(data) == native


@pytest.mark.parametrize("data", [_NATIVE_REDACTED_DATA, _CONVERSE_REDACTED_DATA], ids=["native", "legacy-wrapped"])
def test_converse_redacted_content_wraps_claude_native_data_exactly_once(data: str) -> None:
    assert converse_redacted_content(data) == _CONVERSE_REDACTED_DATA


def test_strip_litellm_response_only_fields_drops_nested_tool_call_provider_fields() -> None:
    message: Final = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "provider_specific_fields": {"namespace": "ns"},
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "Paris"}',
                    "provider_specific_fields": {"namespace": "ns"},
                },
            }
        ],
    }

    stripped: Final = strip_litellm_response_only_fields(message)

    tool_call: Final = cast("dict[str, object]", stripped["tool_calls"][0])
    assert "provider_specific_fields" not in tool_call
    function: Final = cast("dict[str, object]", tool_call["function"])
    assert "provider_specific_fields" not in function
    assert function["name"] == "get_weather"
    assert function["arguments"] == '{"city": "Paris"}'


@pytest.mark.parametrize("strip", [strip_litellm_response_only_fields, strip_litellm_internal_message_fields])
def test_strip_litellm_fields_drops_generated_image_provider_fields(
    strip: Callable[[AllMessageValues], AllMessageValues],
) -> None:
    image: Final = {"image_url": {"url": "data:image/png;base64,Y2F0"}, "index": 0, "type": "image_url"}
    unsigned_image: Final = {"image_url": {"url": "data:image/png;base64,ZG9n"}, "index": 1, "type": "image_url"}
    message: Final = cast(
        AllMessageValues,
        {
            "role": "assistant",
            "content": "Here is your cat.",
            "images": [{**image, "provider_specific_fields": {"thought_signature": "sig-cat"}}, unsigned_image],
            "provider_specific_fields": {"thought_signatures": ["sig-cat"]},
        },
    )

    assert strip(message) == {"role": "assistant", "content": "Here is your cat.", "images": [image, unsigned_image]}


@pytest.mark.parametrize(
    ("schema", "is_open"),
    [
        ({"type": "object", "properties": {"a": {"type": "string"}}}, False),
        ({"type": "object", "properties": {}}, False),
        ({"type": "object", "additionalProperties": False}, False),
        ({"type": "string"}, False),
        ({"type": "object"}, True),
        ({"type": ["object", "null"]}, True),
        ({"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": True}, True),
        ({"type": "object", "additionalProperties": {"type": "integer"}}, True),
        ({"type": "object", "properties": {}, "patternProperties": {"^x": {"type": "string"}}}, True),
        ({"type": "object", "properties": {"inner": {"anyOf": [{"type": "object"}, {"type": "null"}]}}}, True),
        ({"type": "array", "items": {"type": "object", "additionalProperties": {"type": "string"}}}, True),
    ],
)
def test_schema_has_open_object_flags_any_node_that_accepts_unlisted_keys(schema, is_open):
    assert schema_has_open_object(schema) is is_open


def _object_with(properties: Mapping[str, object], **defs: Mapping[str, object]) -> Mapping[str, object]:
    return {"type": "object", "properties": properties, **defs}


@pytest.mark.parametrize(
    ("schema", "unresolvable"),
    [
        (_object_with({"a": {"type": "string"}}), False),
        (_object_with({"a": {"$ref": "#/$defs/A"}, "b": {"$ref": "#/$defs/A"}}, **{"$defs": {"A": {"type": "string"}}}), False),
        (_object_with({"a": {"$ref": "#/definitions/A"}}, definitions={"A": {"$ref": "#/definitions/B"}, "B": {"type": "integer"}}), False),
        (_object_with({"a": {"$ref": "/$defs/A"}}, **{"$defs": {"A": {"items": {"$ref": "/$defs/B"}}, "B": {"type": "string"}}}), False),
        (_object_with({"a": {"$ref": "#/$defs/Missing"}}, **{"$defs": {"A": {"type": "string"}}}), True),
        (_object_with({"a": {"$ref": "other.json#/A"}}), True),
        (_object_with({"parent": {"$ref": "#"}}), True),
        (_object_with({"a": {"$ref": "#/$defs/A"}}, **{"$defs": {"A": {"type": "array", "items": {"$ref": "#/$defs/A"}}}}), True),
        (_object_with({"a": {"$ref": "/$defs/A"}}, **{"$defs": {"A": {"type": "array", "items": {"$ref": "/$defs/A"}}}}), True),
        (
            _object_with(
                {"a": {"$ref": "#/$defs/A"}},
                **{"$defs": {"A": {"properties": {"b": {"$ref": "#/$defs/B"}}}, "B": {"properties": {"a": {"$ref": "#/$defs/A"}}}}},
            ),
            True,
        ),
    ],
    ids=["no-refs", "shared-def", "chained-definitions", "root-path-defs", "missing-def", "external", "root", "self-cycle", "root-path-self-cycle", "mutual-cycle"],
)
def test_schema_has_unresolvable_ref_flags_refs_that_cannot_be_inlined(schema, unresolvable):
    assert schema_has_unresolvable_ref(schema) is unresolvable


@pytest.mark.parametrize(
    ("schema", "properties", "branches"),
    [
        (_object_with({"a": {"type": "string"}, "b": {"type": "string"}, "c": {"type": "string"}}, required=["a"]), 3, 8),
        (
            _object_with(
                {"x": {"$ref": "#/$defs/Pair"}, "y": {"$ref": "#/$defs/Pair"}},
                required=["x", "y"],
                **{"$defs": {"Pair": _object_with({"l": {"type": "string"}, "r": {"type": "string"}}, required=["l"])}},
            ),
            4,
            7,
        ),
        (_object_with({"inner": _object_with({"z": {"type": "string"}})}, required=["inner"]), 2, 4),
    ],
    ids=["flat", "shared-def-counted-once", "nested"],
)
def test_schema_size_counts_every_written_object_once(schema, properties, branches):
    assert schema_property_count(schema) == properties
    assert schema_grammar_branch_count(schema) == branches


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
    assert f"Original ({len(arguments)} chars): {REDACTED_BY_LITELLM}" in caplog.text
    assert "Jane Doe" not in caplog.text


def test_defs_unpacked_keeps_memory_flat_for_a_schema_with_many_unused_defs() -> None:
    schema: Final = {
        "type": "object",
        "properties": {f"p{i}": {"type": "string"} for i in range(2000)},
        "$defs": {f"D{i}": {"type": "string"} for i in range(2000)},
    }
    tracemalloc.start()
    try:
        defs_unpacked(schema)
        peak_bytes: Final = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak_bytes < 10_000_000


def test_defs_unpacked_keeps_memory_flat_when_every_property_adds_its_own_defs() -> None:
    schema: Final = {
        "type": "object",
        "properties": {
            f"p{i}": {"type": "array", "items": {"$ref": f"#/$defs/D{i}"}, "$defs": {"Local": {}}} for i in range(2000)
        },
        "$defs": {f"D{i}": {"type": "string"} for i in range(2000)},
    }
    tracemalloc.start()
    try:
        unpacked: Final = defs_unpacked(schema)
        peak_bytes: Final = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak_bytes < 10_000_000
    assert unpacked["properties"]["p1999"]["items"] == {"type": "string"}


def test_defs_unpacked_resolves_each_ref_against_its_nearest_defs() -> None:
    nested: Final = {
        "$defs": {"Leaf": {"type": "integer"}},
        "type": "object",
        "properties": {"leaf": {"$ref": "#/$defs/Leaf"}},
    }
    schema: Final = {
        "type": "object",
        "properties": {"outer": {"$ref": "#/$defs/Leaf"}, "nested": nested},
        "$defs": {"Leaf": {"type": "string"}},
    }
    assert defs_unpacked(schema) == {
        "type": "object",
        "properties": {
            "outer": {"type": "string"},
            "nested": {**nested, "properties": {"leaf": {"type": "integer"}}},
        },
    }


def test_defs_unpacked_resolves_refs_into_both_defs_and_definitions() -> None:
    schema: Final = {
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/A"}, "b": {"$ref": "#/definitions/B"}},
        "$defs": {"A": {"type": "string"}},
        "definitions": {"B": {"type": "integer"}},
    }
    assert defs_unpacked(schema) == {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
    }


def test_defs_unpacked_resolves_a_name_both_blocks_define_to_its_defs_schema() -> None:
    schema: Final = {
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/T"}},
        "$defs": {"T": {"type": "string"}},
        "definitions": {"T": {"type": "integer"}},
    }
    assert defs_unpacked(schema) == {"type": "object", "properties": {"a": {"type": "string"}}}


def test_defs_unpacked_resolves_each_ref_to_the_block_it_points_at_when_both_define_a_name() -> None:
    schema: Final = {
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/T"}, "b": {"$ref": "#/definitions/T"}},
        "$defs": {"T": {"type": "string"}},
        "definitions": {"T": {"type": "integer"}},
    }
    assert defs_unpacked(schema) == {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
    }


def test_defs_unpacked_inlines_a_defs_entry_that_refs_the_definitions_entry_of_the_same_name() -> None:
    schema: Final = {
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/T"}},
        "$defs": {"T": {"type": "object", "properties": {"n": {"$ref": "#/definitions/T"}}}},
        "definitions": {"T": {"type": "integer"}},
    }
    assert defs_unpacked(schema) == {
        "type": "object",
        "properties": {"a": {"type": "object", "properties": {"n": {"type": "integer"}}}},
    }


@pytest.mark.parametrize("block", ["$defs", "definitions"])
def test_defs_unpacked_resolves_a_ref_target_that_is_itself_a_ref_into_its_own_defs(block: str) -> None:
    outer: Final = {"$ref": f"#/{block}/Inner", block: {"Inner": {"type": "string"}}}
    schema: Final = {"type": "object", "properties": {"x": {"$ref": "#/$defs/Outer"}}, "$defs": {"Outer": outer}}
    assert defs_unpacked(schema) == {"type": "object", "properties": {"x": {"type": "string"}}}


def test_defs_unpacked_prefers_a_ref_targets_own_def_over_an_outer_def_of_the_same_name() -> None:
    outer: Final = {"$ref": "#/$defs/Id", "$defs": {"Id": {"type": "integer"}}}
    schema: Final = {
        "type": "object",
        "properties": {"x": {"$ref": "#/$defs/Outer"}},
        "$defs": {"Outer": outer, "Id": {"type": "string"}},
    }
    assert defs_unpacked(schema) == {"type": "object", "properties": {"x": {"type": "integer"}}}


@pytest.mark.parametrize("target", [1, "string", ["a"]])
def test_defs_unpacked_raises_attribute_error_for_a_ref_to_a_def_that_is_not_a_schema(target: object) -> None:
    schema: Final = {"type": "object", "properties": {"x": {"$ref": "#/$defs/T"}}, "$defs": {"T": target}}
    with pytest.raises(AttributeError):
        defs_unpacked(schema)


@pytest.mark.parametrize(("target", "meaning"), [(True, {}), (False, {"not": {}})])
def test_defs_unpacked_inlines_a_boolean_def_as_the_schema_it_means(target: bool, meaning: object) -> None:
    schema: Final = {"type": "object", "properties": {"x": {"$ref": "#/$defs/T"}}, "$defs": {"T": target}}
    assert defs_unpacked(schema) == {"type": "object", "properties": {"x": meaning}}


def test_defs_unpacked_inlines_a_ref_target_alone_unless_asked_to_keep_its_siblings() -> None:
    city: Final = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    schema: Final = {
        "type": "object",
        "properties": {"capital": {"$ref": "#/$defs/City", "description": "The capital", "required": ["country"]}},
        "$defs": {"City": city},
    }
    assert defs_unpacked(schema) == {"type": "object", "properties": {"capital": city}}


def test_defs_unpacked_keeps_the_annotations_next_to_a_ref() -> None:
    city: Final = {"type": "object", "properties": {"name": {"type": "string"}}, "description": "A city"}
    schema: Final = {
        "type": "object",
        "properties": {"capital": {"$ref": "#/$defs/City", "description": "The capital city"}},
        "$defs": {"City": city},
    }
    assert defs_unpacked(schema, keep_ref_siblings=True) == {
        "type": "object",
        "properties": {"capital": {**city, "description": "The capital city"}},
    }


def test_defs_unpacked_adds_a_required_next_to_a_ref_to_the_target_constraints() -> None:
    city: Final = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "country": {"type": "string"}},
        "required": ["name"],
    }
    town: Final = {"type": "object", "properties": {"name": {"type": "string"}}}
    schema: Final = {
        "type": "object",
        "properties": {
            "capital": {"$ref": "#/$defs/City", "required": ["country", "name", "country"], "type": "string"},
            "town": {"$ref": "#/$defs/Town", "required": ["name"]},
        },
        "$defs": {"City": city, "Town": town},
    }
    assert defs_unpacked(schema, keep_ref_siblings=True) == {
        "type": "object",
        "properties": {
            "capital": {**city, "required": ["name", "country"]},
            "town": {**town, "required": ["name"]},
        },
    }


def test_defs_unpacked_drops_a_required_next_to_a_ref_when_either_side_is_not_a_list_of_names() -> None:
    city: Final = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "country": {"type": "string"}},
        "required": ["name"],
    }
    town: Final = {"type": "object", "properties": {"name": {"type": "string"}}, "required": "name"}
    schema: Final = {
        "type": "object",
        "properties": {
            "capital": {"$ref": "#/$defs/City", "required": ["country", {"name": True}]},
            "town": {"$ref": "#/$defs/Town", "required": ["name"]},
        },
        "$defs": {"City": city, "Town": town},
    }
    assert defs_unpacked(schema, keep_ref_siblings=True) == {"type": "object", "properties": {"capital": city, "town": town}}


def test_defs_unpacked_counts_the_annotations_next_to_a_ref_against_the_inlining_budget() -> None:
    hops: Final = 120
    chain: Final = {f"D{i}": {"$ref": f"#/$defs/D{i + 1}"} for i in range(hops)}
    schema: Final = {
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/D0", "description": "x" * 100_000}},
        "$defs": {**chain, f"D{hops}": {"type": "string"}},
    }
    with pytest.raises(ValueError, match="byte budget"):
        defs_unpacked(schema, keep_ref_siblings=True)


_DROPPED_KEYWORDS: Final = frozenset({"propertyNames", "uniqueItems", "if", "then"})


def _keyword_schema():
    return {
        "type": "object",
        "properties": {
            "answers": {
                "type": "object",
                "propertyNames": {"type": "string"},
                "additionalProperties": {"type": "string"},
            },
            "tags": {
                "type": "array",
                "uniqueItems": True,
                "items": {"type": "object", "propertyNames": {"maxLength": 3}},
            },
            "choice": {"anyOf": [{"type": "array", "uniqueItems": False}, {"type": "null"}]},
            "uniqueItems": {"type": "boolean", "default": {"uniqueItems": True}},
            "if": {"type": "string", "examples": [{"propertyNames": "data"}]},
        },
        "if": {"properties": {"tags": {"const": []}}},
        "then": {"required": ["answers"]},
        "$defs": {"propertyNames": {"type": "object", "propertyNames": {"pattern": "^a"}}},
        "patternProperties": {"(?<!x)y": {"type": "array", "uniqueItems": True}},
        "required": ["answers"],
    }


class TestDropSchemaKeywords:
    def test_drops_the_keywords_from_every_schema_position_and_keeps_names_and_data(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import drop_schema_keywords

        schema = _keyword_schema()

        result = drop_schema_keywords(schema, _DROPPED_KEYWORDS)

        assert result == {
            "type": "object",
            "properties": {
                "answers": {"type": "object", "additionalProperties": {"type": "string"}},
                "tags": {"type": "array", "items": {"type": "object"}},
                "choice": {"anyOf": [{"type": "array"}, {"type": "null"}]},
                "uniqueItems": {"type": "boolean", "default": {"uniqueItems": True}},
                "if": {"type": "string", "examples": [{"propertyNames": "data"}]},
            },
            "$defs": {"propertyNames": {"type": "object"}},
            "patternProperties": {"(?<!x)y": {"type": "array"}},
            "required": ["answers"],
        }
        assert schema == _keyword_schema()

    def test_keeps_a_not_subschema_as_sent_while_dropping_the_keywords_around_it(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import drop_schema_keywords

        tags_not: Final = {"uniqueItems": True, "items": {"type": "object", "propertyNames": {"maxLength": 3}}}
        root_not: Final = {"if": {"type": "object"}, "then": {"required": ["tags"]}}
        schema: Final = {
            "type": "object",
            "properties": {"tags": {"type": "array", "uniqueItems": True, "not": tags_not}},
            "not": root_not,
        }

        result: Final = drop_schema_keywords(schema, _DROPPED_KEYWORDS)

        assert result == {
            "type": "object",
            "properties": {"tags": {"type": "array", "not": tags_not}},
            "not": root_not,
        }
        assert tags_not == {"uniqueItems": True, "items": {"type": "object", "propertyNames": {"maxLength": 3}}}

    def test_drops_every_not_holding_a_reference_once_a_keyword_is_dropped(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import drop_schema_keywords

        plain_not: Final = {"maxItems": 0}
        definitions: Final = {"a/b": {"type": "array", "items": {"$ref": "#/components/schemas/Unique"}}}
        schema: Final = {
            "type": "object",
            "properties": {
                "tags": {"type": "array", "uniqueItems": True, "not": {"$ref": "#/components/schemas/Unique"}},
                "labels": {"type": "array", "not": {"anyOf": [{"maxItems": 1}, {"$ref": "#/$defs/a~1b"}]}},
                "names": {"type": "array", "not": {"$ref": "#/properties/tags"}},
                "anchored": {"type": "array", "not": {"$dynamicRef": "#items"}},
                "recursive": {"type": "array", "not": {"$recursiveRef": "#"}},
                "nested": {"type": "array", "not": {"not": {"not": {"$ref": "#/components/schemas/Unique"}}}},
                "owners": {"type": "object", "not": {"dependencies": {"id": {"$ref": "#/components/schemas/Unique"}}}},
                "plain": {"type": "array", "not": plain_not},
            },
            "$defs": definitions,
            "components": {"schemas": {"Unique": {"type": "array", "uniqueItems": True}}},
        }

        result: Final = drop_schema_keywords(schema, _DROPPED_KEYWORDS)

        assert result == {
            "type": "object",
            "properties": {
                "tags": {"type": "array"},
                "labels": {"type": "array"},
                "names": {"type": "array"},
                "anchored": {"type": "array"},
                "recursive": {"type": "array"},
                "nested": {"type": "array"},
                "owners": {"type": "object"},
                "plain": {"type": "array", "not": plain_not},
            },
            "$defs": definitions,
            "components": {"schemas": {"Unique": {"type": "array"}}},
        }

    def test_keeps_a_not_as_sent_when_its_schema_object_is_also_used_elsewhere(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import drop_schema_keywords

        shared: Final = {"type": "array", "uniqueItems": True}
        schema: Final = {"type": "object", "properties": {"tags": shared, "labels": {"not": shared}}}

        result: Final = drop_schema_keywords(schema, _DROPPED_KEYWORDS)

        assert result == {"type": "object", "properties": {"tags": {"type": "array"}, "labels": {"not": shared}}}
        assert shared == {"type": "array", "uniqueItems": True}

    def test_keeps_a_not_holding_a_reference_when_no_keyword_is_dropped(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import drop_schema_keywords

        schema: Final = {
            "type": "object",
            "properties": {"tags": {"type": "array", "not": {"$ref": "#/$defs/Short"}}},
            "$defs": {"Short": {"maxItems": 0}},
        }

        assert drop_schema_keywords(schema, _DROPPED_KEYWORDS) is schema

    def test_drops_the_keywords_from_the_component_schemas_a_ref_reaches(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import drop_schema_keywords

        parameters: Final = {"p": {"name": "p", "schema": {"type": "array", "uniqueItems": True}}}
        schema: Final = {
            "type": "object",
            "properties": {"v": {"$ref": "#/components/schemas/T"}},
            "components": {
                "schemas": {
                    "T": {"type": "array", "uniqueItems": True, "items": {"type": "object", "propertyNames": {}}},
                    "Anything": True,
                },
                "parameters": parameters,
            },
        }

        result: Final = drop_schema_keywords(schema, _DROPPED_KEYWORDS)

        assert result == {
            "type": "object",
            "properties": {"v": {"$ref": "#/components/schemas/T"}},
            "components": {
                "schemas": {"T": {"type": "array", "items": {"type": "object"}}, "Anything": True},
                "parameters": parameters,
            },
        }
        assert schema["components"]["schemas"]["T"]["uniqueItems"] is True

    def test_returns_the_same_object_when_no_keyword_is_in_a_schema_position(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import drop_schema_keywords

        schema: Final = {
            "type": "object",
            "properties": {"uniqueItems": {"type": "array", "items": {"type": "string"}}},
            "$defs": {"if": {"type": "string", "default": "propertyNames"}},
            "components": {"schemas": {"uniqueItems": {"type": "string"}}, "parameters": {"if": {"name": "if"}}},
        }

        assert drop_schema_keywords(schema, _DROPPED_KEYWORDS) is schema


class TestWithSanitizedSchemaAt:
    @staticmethod
    def _drop(schema):
        from litellm.litellm_core_utils.prompt_templates.common_utils import drop_schema_keywords

        return drop_schema_keywords(schema, _DROPPED_KEYWORDS)

    def test_sanitizes_the_schema_under_the_path_and_keeps_its_siblings(self):
        from litellm.litellm_core_utils.prompt_templates.common_utils import with_sanitized_schema_at

        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": _keyword_schema()},
        }

        result = with_sanitized_schema_at(response_format, ("json_schema", "schema"), self._drop)

        assert result == {
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": self._drop(_keyword_schema())},
        }
        assert response_format["json_schema"]["schema"] == _keyword_schema()

    @pytest.mark.parametrize(
        "container",
        [
            {"type": "json_object"},
            {"type": "json_schema", "json_schema": "not-a-mapping"},
            {"type": "json_schema", "json_schema": {"name": "reply", "schema": None}},
            {"type": "json_schema", "json_schema": {"name": "reply", "schema": {"type": "object"}}},
        ],
        ids=["no-json-schema", "json-schema-not-a-mapping", "schema-not-a-mapping", "nothing-to-drop"],
    )
    def test_returns_the_same_container_when_nothing_under_the_path_changes(self, container):
        from litellm.litellm_core_utils.prompt_templates.common_utils import with_sanitized_schema_at

        assert with_sanitized_schema_at(container, ("json_schema", "schema"), self._drop) is container
