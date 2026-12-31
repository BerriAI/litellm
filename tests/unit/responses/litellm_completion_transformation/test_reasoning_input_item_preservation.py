"""
Unit tests for preserving prior-turn ``reasoning`` input items when the
Responses API is bridged to chat completions.

Without this handling, a ``ResponseReasoningItemParam`` falls through to the
generic message branch, polluting the prompt as visible assistant ``content``
or being silently dropped. Chat-completions providers such as DeepSeek V4 and
Kimi K2.6 require the chain-of-thought to be replayed as ``reasoning_content``
on an assistant message.

Providers whose reasoning is signed (Anthropic, Bedrock converse) get their
blocks back through ``encrypted_content``, which LiteLLM itself writes as a
JSON array of thinking blocks on the response side.
"""

import base64
import json
from collections.abc import Mapping, Sequence
from itertools import chain
from typing import Final

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
    routes_to_snowflake,
)
from litellm.types.utils import Message


def _signature_naming(model: str) -> str:
    return base64.b64encode(
        b"\x12\x40\x0a\x02\x08\x24\x32" + bytes([len(model)]) + model.encode() + b"\x38\x00"
    ).decode()


_PROFILE_ARN: Final = "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc123def456"


def _sealed_signature_of_kind(kind: str) -> str:
    """The clear part of a signature Claude Opus 5.6 returned from Bedrock on 2026-12-26, with its sealed part cut."""
    header: Final = b"\x08\x24\x10\x01\x18\x02\x38\x01\x42" + bytes([len(kind)]) + kind.encode()
    sealed: Final = b"\x0a" + bytes([len(header)]) + header
    return base64.b64encode(b"\x08\x04\x12" + bytes([len(sealed)]) + sealed + b"\x18\x01").decode()


def _transform_item(item):
    return LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
        input_item=item, replay_reasoning=True
    )


def _transform_input(input_items):
    return LiteLLMCompletionResponsesConfig._transform_response_input_param_to_chat_completion_message(
        input=input_items, replay_reasoning=True
    )


def _inspect_input(input_items):
    return LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=input_items, responses_api_request={}
    )


class TestReasoningInputItemHandler:
    """Reasoning input items map to assistant ``reasoning_content``."""

    def test_reasoning_item_with_output_text_content(self):
        """Standard Responses-API reasoning item with output_text blocks."""
        item = {
            "type": "reasoning",
            "id": "rs_abc",
            "summary": [],
            "content": [{"type": "output_text", "text": "step 1: think about X"}],
        }
        messages = _transform_item(item)
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        assert messages[0]["content"] is None
        assert messages[0]["reasoning_content"] == "step 1: think about X"

    def test_reasoning_item_with_string_content(self):
        """Variant: reasoning content as a plain string."""
        item = {"type": "reasoning", "id": "rs_1", "content": "step 1: ..."}
        messages = _transform_item(item)
        assert messages[0]["reasoning_content"] == "step 1: ..."

    def test_reasoning_item_with_summary_only(self):
        """SDK form: reasoning carried in summary list, no content."""
        item = {
            "type": "reasoning",
            "id": "rs_2",
            "summary": [{"type": "summary_text", "text": "..."}],
        }
        messages = _transform_item(item)
        assert messages[0]["reasoning_content"] == "..."

    def test_reasoning_item_with_opaque_encrypted_content_dropped(self):
        """An encrypted blob LiteLLM did not write cannot be forwarded."""
        item = {"type": "reasoning", "id": "rs_3", "encrypted_content": "opaque-blob"}
        assert _transform_item(item) == []

    def test_reasoning_item_empty_dropped(self):
        """Reasoning item with neither content nor summary drops cleanly."""
        assert _transform_item({"type": "reasoning", "id": "rs_4"}) == []


class TestReasoningInputItemMerging:
    """Standalone reasoning messages merge into the following assistant turn."""

    def test_reasoning_merged_into_following_assistant_message(self):
        """Reasoning + assistant answer become one assistant message."""
        messages = _transform_input(
            [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "content": [{"type": "output_text", "text": "secret reasoning"}],
                },
                {"type": "message", "role": "assistant", "content": "The answer."},
            ]
        )
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        assert messages[0]["content"] == "The answer."
        assert messages[0]["reasoning_content"] == "secret reasoning"

    def test_reasoning_preserved_when_followed_by_user_message(self):
        """Stateless chain: reasoning + user prompt keeps the reasoning turn."""
        messages = _transform_input(
            [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "content": [{"type": "output_text", "text": "secret BLUEBERRY"}],
                },
                {"role": "user", "content": "What is the secret word?"},
            ]
        )
        assert len(messages) == 2
        assert messages[0]["role"] == "assistant"
        assert messages[0]["content"] is None
        assert messages[0]["reasoning_content"] == "secret BLUEBERRY"
        assert messages[1]["role"] == "user"

    def test_reasoning_merged_into_function_call_assistant(self):
        """Reasoning + function_call becomes one assistant tool-call message."""
        messages = _transform_input(
            [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "content": [{"type": "output_text", "text": "I should look this up"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": '{"cwe": "79"}',
                },
            ]
        )
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        assert messages[0]["reasoning_content"] == "I should look this up"
        assert len(messages[0]["tool_calls"]) == 1

    def test_reasoning_merged_into_assistant_with_existing_reasoning_content(self):
        """Old reasoning precedes existing reasoning on the target assistant turn."""
        messages = LiteLLMCompletionResponsesConfig._merge_reasoning_only_assistant_messages(
            [
                {"role": "assistant", "content": None, "reasoning_content": "old reasoning"},
                {"role": "assistant", "content": "The answer.", "reasoning_content": "new reasoning"},
            ]
        )
        assert len(messages) == 1
        assert messages[0]["content"] == "The answer."
        assert messages[0]["reasoning_content"] == "old reasoning\nnew reasoning"


class TestEncryptedReasoningRoundTrip:
    """``encrypted_content`` LiteLLM wrote decodes back into thinking blocks."""

    def test_encoded_thinking_blocks_decode_back(self):
        """The decoder is the inverse of the encoder the response side uses."""
        blocks = [
            {"type": "thinking", "thinking": "step one", "signature": "sig-one"},
            {"type": "redacted_thinking", "data": "redacted-payload"},
        ]
        message = Message(role="assistant", content="answer", thinking_blocks=blocks)
        encoded = LiteLLMCompletionResponsesConfig._encode_thinking_blocks(message)
        decoded = LiteLLMCompletionResponsesConfig._decode_thinking_blocks_from_input_item(
            {"type": "reasoning", "encrypted_content": encoded}
        )
        assert list(decoded) == blocks

    def test_signed_thinking_blocks_replayed_on_assistant_message(self):
        """A signed block survives the bridge instead of vanishing."""
        item = {
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": json.dumps([{"type": "thinking", "thinking": "hidden", "signature": "sig-one"}]),
        }
        messages = _transform_item(item)
        assert len(messages) == 1
        assert messages[0]["content"] is None
        assert messages[0]["thinking_blocks"] == [{"type": "thinking", "thinking": "hidden", "signature": "sig-one"}]

    def test_unsigned_blocks_dropped(self):
        """Blocks without a signature or redacted payload are not replayed."""
        item = {
            "type": "reasoning",
            "id": "rs_2",
            "encrypted_content": json.dumps([{"type": "thinking", "thinking": "unsigned"}]),
        }
        assert _transform_item(item) == []

    def test_json_object_encrypted_content_dropped(self):
        """A JSON payload that is not a block array is treated as opaque."""
        item = {
            "type": "reasoning",
            "id": "rs_3",
            "encrypted_content": json.dumps({"ciphertext": "abc"}),
        }
        assert _transform_item(item) == []

    def test_thinking_blocks_merged_onto_tool_call_assistant(self):
        """Signed reasoning lands on the assistant turn carrying the tool call."""
        messages = _transform_input(
            [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [{"type": "summary_text", "text": "look it up"}],
                    "encrypted_content": json.dumps(
                        [{"type": "thinking", "thinking": "hidden", "signature": "sig-one"}]
                    ),
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": '{"cwe": "79"}',
                },
            ]
        )
        assert len(messages) == 1
        assert messages[0]["reasoning_content"] == "look it up"
        assert messages[0]["thinking_blocks"] == [{"type": "thinking", "thinking": "hidden", "signature": "sig-one"}]
        assert len(messages[0]["tool_calls"]) == 1

    @pytest.mark.parametrize(
        "text_items",
        [
            pytest.param([], id="without_text"),
            pytest.param(
                [
                    {
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Checking the weather.", "annotations": []}],
                    }
                ],
                id="with_output_text",
            ),
        ],
    )
    def test_client_tool_call_steps_replay_every_block_in_order(self, text_items: list[dict[str, object]]) -> None:
        step_blocks: Final = [
            [
                {"type": "thinking", "thinking": "", "signature": f"sig-step-{step}-block-{position}"}
                for position in range(2)
            ]
            for step in range(2)
        ]
        messages: Final = _transform_input(
            [
                {"role": "user", "content": "What is the weather in Lisbon and Porto?"},
                *chain.from_iterable(
                    [
                        {
                            "type": "reasoning",
                            "id": f"rs_{step}",
                            "summary": [],
                            "encrypted_content": json.dumps(blocks),
                        },
                        *text_items,
                        {
                            "type": "function_call",
                            "call_id": f"call_{step}",
                            "name": "get_weather",
                            "arguments": '{"city": "Lisbon"}',
                        },
                        {"type": "function_call_output", "call_id": f"call_{step}", "output": "22 C, sunny"},
                    ]
                    for step, blocks in enumerate(step_blocks)
                ),
            ]
        )
        assistants: Final = [message for message in messages if message["role"] == "assistant"]
        assert [message["thinking_blocks"] for message in assistants] == step_blocks
        assert [len(message["tool_calls"]) for message in assistants] == [1, 1]

    @pytest.mark.parametrize(
        "hosted_step",
        [
            pytest.param(
                {
                    "type": "code_interpreter_call",
                    "id": "srvtoolu_1",
                    "code": "print(2 + 2)",
                    "container_id": "cntr_1",
                    "status": "completed",
                    "outputs": [{"type": "logs", "logs": "4"}],
                },
                id="code_execution",
            ),
            pytest.param(
                {
                    "type": "mcp_call",
                    "id": "mcptoolu_1",
                    "server_label": "deepwiki",
                    "name": "read_wiki_structure",
                    "arguments": "{}",
                    "output": "docs",
                },
                id="remote_mcp",
            ),
        ],
    )
    @pytest.mark.parametrize("turn_shape", ["blocks_before_step", "text_before_step", "blocks_around_step"])
    def test_hosted_step_before_a_client_tool_call_replays_only_the_newest_block(
        self, hosted_step: dict[str, object], turn_shape: str
    ) -> None:
        hosted_turn_blocks: Final = [
            {"type": "thinking", "thinking": "", "signature": f"sig-hosted-{position}"} for position in range(2)
        ]
        client_turn_blocks: Final = [
            {"type": "thinking", "thinking": "", "signature": f"sig-client-{position}"} for position in range(2)
        ]

        def reasoning(item_id: str, blocks: list[dict[str, str]]) -> dict[str, object]:
            return {"type": "reasoning", "id": item_id, "summary": [], "encrypted_content": json.dumps(blocks)}

        messages: Final = _transform_input(
            [
                {"role": "user", "content": "Add 2 and 2, then record the result."},
                *{
                    "blocks_before_step": [reasoning("rs_1", hosted_turn_blocks), hosted_step],
                    "text_before_step": [
                        reasoning("rs_1", hosted_turn_blocks),
                        {"type": "message", "role": "assistant", "content": "Adding them."},
                        hosted_step,
                    ],
                    "blocks_around_step": [
                        reasoning("rs_1", hosted_turn_blocks[:1]),
                        hosted_step,
                        reasoning("rs_2", hosted_turn_blocks[1:]),
                    ],
                }[turn_shape],
                {"type": "function_call", "call_id": "call_1", "name": "record_result", "arguments": '{"sum": 4}'},
                {"type": "function_call_output", "call_id": "call_1", "output": "recorded"},
                reasoning("rs_3", client_turn_blocks),
                {"type": "function_call", "call_id": "call_2", "name": "record_result", "arguments": '{"sum": 4}'},
                {"type": "function_call_output", "call_id": "call_2", "output": "recorded"},
            ]
        )
        assistants: Final = [message for message in messages if message["role"] == "assistant"]
        assert [message["thinking_blocks"] for message in assistants] == [hosted_turn_blocks[-1:], client_turn_blocks]
        assert [[call["id"] for call in message["tool_calls"]] for message in assistants] == [["call_1"], ["call_2"]]

    @pytest.mark.parametrize(
        ("tools", "kept_blocks"),
        [
            pytest.param(
                [{"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"}],
                1,
                id="remote_mcp_offered",
            ),
            pytest.param([], 2, id="client_tools_only"),
        ],
    )
    def test_a_request_offering_remote_mcp_replays_only_the_newest_block_of_a_client_tool_call_turn(
        self, tools: list[dict[str, object]], kept_blocks: int
    ) -> None:
        blocks: Final = [
            {"type": "thinking", "thinking": "", "signature": "sig-before-mcp"},
            {"type": "thinking", "thinking": "", "signature": "sig-after-mcp"},
        ]
        messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=[
                {"role": "user", "content": "Read the wiki, then record the result."},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(blocks)},
                {"type": "function_call", "call_id": "call_1", "name": "record_result", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "recorded"},
            ],
            responses_api_request={
                "tools": [*tools, {"type": "function", "name": "record_result", "parameters": {"type": "object"}}]
            },
            replay_reasoning=True,
        )
        assistants: Final = [message for message in messages if message["role"] == "assistant"]
        assert [message["thinking_blocks"] for message in assistants] == [blocks[-kept_blocks:]]
        assert [len(message["tool_calls"]) for message in assistants] == [1]

    @pytest.mark.parametrize(
        ("model", "kept_blocks"),
        [
            pytest.param("claude-sonnet-5-6", 2, id="model_that_binds_thinking_blocks"),
            pytest.param("claude-sonnet-4-6", 1, id="model_that_does_not"),
        ],
    )
    def test_a_request_offering_remote_mcp_replays_every_block_to_a_model_that_binds_thinking_blocks(
        self, model: str, kept_blocks: int
    ) -> None:
        blocks: Final = [
            {"type": "thinking", "thinking": "", "signature": "sig-first"},
            {"type": "thinking", "thinking": "", "signature": "sig-second"},
        ]
        request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input=[
                {"role": "user", "content": "Count the solutions, then record the result."},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(blocks)},
                {"type": "function_call", "call_id": "call_1", "name": "record_result", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "recorded"},
            ],
            responses_api_request={
                "tools": [
                    {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"},
                    {"type": "function", "name": "record_result", "parameters": {"type": "object"}},
                ]
            },
            custom_llm_provider="anthropic",
        )
        assistants: Final = [message for message in request["messages"] if message["role"] == "assistant"]
        assert [message["thinking_blocks"] for message in assistants] == [blocks[-kept_blocks:]]

    @pytest.mark.parametrize(
        ("model", "text_items", "second_block_marks", "kept_blocks"),
        [
            pytest.param("claude-opus-4-6", ["I will work it out. It is 396."], {}, 1, id="unmarked_blocks_and_text"),
            pytest.param("claude-sonnet-5-6", ["I will work it out. It is 396."], {}, 2, id="model_that_binds_blocks"),
            pytest.param("claude-opus-4-6", [], {}, 2, id="no_text_before_the_call"),
            pytest.param(
                "claude-opus-4-6", ["I will work it out. It is 396."], {"text_offset": 0}, 2, id="block_with_a_place"
            ),
        ],
    )
    def test_a_history_saved_with_thinking_blocks_side_by_side_before_text_and_a_client_tool_call_keeps_the_newest(
        self, model: str, text_items: Sequence[str], second_block_marks: Mapping[str, object], kept_blocks: int
    ) -> None:
        blocks: Final = [
            {"type": "thinking", "thinking": "", "signature": "sig-first"},
            {"type": "thinking", "thinking": "", "signature": "sig-second", **second_block_marks},
        ]
        request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input=[
                {"role": "user", "content": "Say what you will do, work it out, then record the result."},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(blocks)},
                *(
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
                    for text in text_items
                ),
                {"type": "function_call", "call_id": "call_1", "name": "record_result", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "recorded"},
            ],
            responses_api_request={
                "tools": [{"type": "function", "name": "record_result", "parameters": {"type": "object"}}]
            },
            custom_llm_provider="anthropic",
        )
        assistants: Final = [message for message in request["messages"] if message["role"] == "assistant"]
        assert [message["thinking_blocks"] for message in assistants] == [blocks[-kept_blocks:]]
        assert [len(message["tool_calls"]) for message in assistants] == [1]

    @pytest.mark.parametrize(("second_block_kind", "kept_blocks"), [("narration", 2), ("thinking", 1)])
    @pytest.mark.parametrize(
        ("model", "custom_llm_provider"),
        [
            pytest.param(_PROFILE_ARN, "bedrock", id="bedrock_profile_arn"),
            pytest.param(f"converse/{_PROFILE_ARN}", "bedrock", id="bedrock_converse_profile_arn"),
            pytest.param("team-claude", "azure_ai", id="azure_deployment_name"),
        ],
    )
    def test_a_target_whose_name_hides_its_model_gets_back_a_thinking_block_and_the_narration_written_after_it(
        self, model: str, custom_llm_provider: str, second_block_kind: str, kept_blocks: int
    ) -> None:
        blocks: Final = [
            {"type": "thinking", "thinking": text, "signature": _sealed_signature_of_kind(kind)}
            for text, kind in (("17 * 23 is 391.", "thinking"), ("The total is 396.", second_block_kind))
        ]
        request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input=[
                {"role": "user", "content": "Work it out, tell me, then record the result."},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(blocks)},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "It is 396."}]},
                {"type": "function_call", "call_id": "call_1", "name": "record_result", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "recorded"},
            ],
            responses_api_request={
                "tools": [{"type": "function", "name": "record_result", "parameters": {"type": "object"}}]
            },
            custom_llm_provider=custom_llm_provider,
        )
        assistants: Final = [message for message in request["messages"] if message["role"] == "assistant"]
        assert [message["thinking_blocks"] for message in assistants] == [blocks[-kept_blocks:]]

    @pytest.mark.parametrize(
        ("writer", "mcp_tools", "kept_blocks"),
        [
            pytest.param("claude-sonnet-4-6", 1, 1, id="older_model_with_remote_mcp"),
            pytest.param("claude-opus-4-5-20251101", 1, 1, id="older_dated_model_with_remote_mcp"),
            pytest.param("claude-sonnet-5-6", 1, 2, id="model_that_binds_with_remote_mcp"),
            pytest.param("claude-sonnet-4-6", 0, 2, id="older_model_without_remote_mcp"),
        ],
    )
    def test_a_model_that_binds_thinking_blocks_gets_one_block_of_an_older_models_turn_around_a_remote_mcp_step(
        self, writer: str, mcp_tools: int, kept_blocks: int
    ) -> None:
        older_turn: Final = [
            {"type": "thinking", "thinking": text, "signature": _signature_naming(writer)}
            for text in ("Look.", "Pick.")
        ]
        own_turn: Final = [
            {"type": "thinking", "thinking": "", "signature": base64.b64encode(sealed).decode()}
            for sealed in (b"\x08\x04sealed-first", b"\x08\x04sealed-second")
        ]
        request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="claude-sonnet-5-6",
            input=[
                {"role": "user", "content": "Read the wiki, then record the result."},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(older_turn)},
                {"type": "function_call", "call_id": "call_1", "name": "record_result", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "recorded"},
                {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": json.dumps(own_turn)},
                {"type": "function_call", "call_id": "call_2", "name": "record_result", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_2", "output": "recorded"},
            ],
            responses_api_request={
                "tools": [
                    *[{"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"}]
                    * mcp_tools,
                    {"type": "function", "name": "record_result", "parameters": {"type": "object"}},
                ]
            },
            custom_llm_provider="anthropic",
        )
        assistants: Final = [message for message in request["messages"] if message["role"] == "assistant"]
        assert [message["thinking_blocks"] for message in assistants] == [older_turn[-kept_blocks:], own_turn]

    def test_an_older_models_text_answer_is_replayed_the_same_when_a_remote_mcp_tool_is_dropped_then_listed_again(
        self,
    ) -> None:
        older_turn: Final = [
            {"type": "thinking", "thinking": text, "signature": _signature_naming("claude-opus-4-6")}
            for text in ("Look.", "Pick.")
        ]
        own_turn: Final = [
            {"type": "thinking", "thinking": "", "signature": base64.b64encode(b"\x08\x04sealed").decode()}
        ]
        with_and_without_remote_mcp: Final = [
            LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
                model="claude-opus-5-6",
                input=[
                    {"role": "user", "content": "Where does the wiki explain dependency injection?"},
                    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(older_turn)},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Here."}]},
                    {"role": "user", "content": "How many sessions does a request open?"},
                    {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": json.dumps(own_turn)},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "One."}]},
                    {"role": "user", "content": "And without the cache?"},
                ],
                responses_api_request={"tools": tools},
                custom_llm_provider="anthropic",
            )["messages"]
            for tools in (
                [],
                [{"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"}],
            )
        ]
        assert with_and_without_remote_mcp[1] == with_and_without_remote_mcp[0], (
            "Claude 5.6 wrote rs_2 over the history sent without the remote MCP tool, so listing it again must not "
            "add or drop a thinking block of the older turn"
        )
        assert [
            message.get("thinking_blocks") for message in with_and_without_remote_mcp[1] if message["role"] == "assistant"
        ][1] == own_turn

    @pytest.mark.parametrize("ends_in_a_client_tool_call", [True, False], ids=["then_function_call", "search_only"])
    @pytest.mark.parametrize(
        ("model", "custom_llm_provider", "reads_the_whole_turn"),
        [
            ("claude-opus-5-6", "anthropic", True),
            ("claude-opus-5-6", "vertex_ai", True),
            ("us.anthropic.claude-opus-5-6", "bedrock", False),
            ("invoke/us.anthropic.claude-opus-5-6", "bedrock", False),
            ("anthropic.claude-opus-5-6", "bedrock_mantle", False),
        ],
        ids=["anthropic", "vertex_ai", "bedrock_converse", "bedrock_invoke", "bedrock_mantle"],
    )
    def test_an_older_models_text_ahead_of_a_hosted_search_keeps_one_block_per_reasoning_item(
        self, model: str, custom_llm_provider: str, reads_the_whole_turn: bool, ends_in_a_client_tool_call: bool
    ) -> None:
        first, second = (
            [
                {"type": "thinking", "thinking": text, "signature": _signature_naming("claude-opus-4-6")}
                for text in texts
            ]
            for texts in (("Ask the wiki.", "Read its answer."), ("Read the results.", "Sum up."))
        )
        request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input=[
                {"role": "user", "content": "Ask the wiki, search the web, then record the result."},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(first)},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Wiki says."}]},
                {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "completed",
                    "action": {"type": "search", "query": "latest release"},
                },
                {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": json.dumps(second)},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Web says."}]},
                *(
                    [
                        {"type": "function_call", "call_id": "call_1", "name": "record_result", "arguments": "{}"},
                        {"type": "function_call_output", "call_id": "call_1", "output": "recorded"},
                    ]
                    if ends_in_a_client_tool_call
                    else [{"role": "user", "content": "Say that again in one line."}]
                ),
            ],
            responses_api_request={
                "tools": [
                    {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"},
                    {"type": "web_search"},
                    {"type": "function", "name": "record_result", "parameters": {"type": "object"}},
                ]
            },
            custom_llm_provider=custom_llm_provider,
        )
        sent_blocks: Final = list(
            chain.from_iterable(
                message.get("thinking_blocks") or ()
                for message in request["messages"]
                if message["role"] == "assistant"
            )
        )
        if not ends_in_a_client_tool_call:
            assert sent_blocks == first[-1:], "a turn that ends in text keeps what every route sent before"
        elif reads_the_whole_turn:
            assert sent_blocks == [*first[-1:], *second[-1:]], (
                "a remote MCP step may sit between an older model's blocks in a turn with a client tool call, "
                "so each reasoning item resends only its newest block"
            )
        else:
            assert sent_blocks == [
                *first,
                *second[-1:],
            ], "Bedrock was not run live with a model that binds thinking blocks, so it keeps what it sent before"

    @pytest.mark.parametrize("custom_llm_provider", ["anthropic", "vertex_ai"])
    @pytest.mark.parametrize(
        "tool_step",
        [
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {"type": "search", "query": "latest release"},
            },
            {"type": "compaction", "id": "cmp_1", "encrypted_content": "sealed"},
        ],
        ids=["web_search", "compaction"],
    )
    def test_an_older_models_text_ending_turn_with_a_tool_step_is_resent_the_same_with_or_without_a_remote_mcp_tool(
        self, custom_llm_provider: str, tool_step: dict[str, object]
    ) -> None:
        older_turn: Final = [
            {"type": "thinking", "thinking": text, "signature": _signature_naming("claude-opus-4-6")}
            for text in ("Ask the wiki.", "Read its answer.")
        ]
        own_turn: Final = [
            {"type": "thinking", "thinking": "", "signature": base64.b64encode(b"\x08\x04sealed").decode()}
        ]
        with_and_without_remote_mcp: Final = [
            LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
                model="claude-opus-5-6",
                input=[
                    {"role": "user", "content": "Search the web, then ask the wiki."},
                    tool_step,
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Found."}]},
                    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(older_turn)},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Here."}]},
                    {"role": "user", "content": "How many sessions does a request open?"},
                    {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": json.dumps(own_turn)},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "One."}]},
                    {"role": "user", "content": "And without the cache?"},
                ],
                responses_api_request={"tools": tools},
                custom_llm_provider=custom_llm_provider,
            )["messages"]
            for tools in (
                [{"type": "web_search"}],
                [
                    {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"},
                    {"type": "web_search"},
                ],
            )
        ]
        assert [
            [message.get("thinking_blocks") for message in messages if message["role"] == "assistant"]
            for messages in with_and_without_remote_mcp
        ][1:] == [
            [message.get("thinking_blocks") for message in with_and_without_remote_mcp[0] if message["role"] == "assistant"]
        ], (
            "Claude 5.6 wrote rs_2 over the history sent with one tool list, so adding or removing the remote MCP "
            "tool must not change which older thinking block is resent"
        )

    def test_an_older_models_text_between_thinking_ahead_of_a_client_tool_call_keeps_one_block_per_reasoning_item(
        self,
    ) -> None:
        first, second = (
            [
                {"type": "thinking", "thinking": text, "signature": _signature_naming("claude-opus-4-6")}
                for text in texts
            ]
            for texts in (("Look.", "Pick."), ("Check.", "Record."))
        )
        request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="claude-opus-5-6",
            input=[
                {"role": "user", "content": "Read the wiki, then record the result."},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(first)},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Reading."}]},
                {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": json.dumps(second)},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Found."}]},
                {"type": "function_call", "call_id": "call_1", "name": "record_result", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "recorded"},
            ],
            responses_api_request={
                "tools": [
                    {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"},
                    {"type": "function", "name": "record_result", "parameters": {"type": "object"}},
                ]
            },
            custom_llm_provider="anthropic",
        )
        assert [
            message.get("thinking_blocks") for message in request["messages"] if message["role"] == "assistant"
        ] == [first[-1:], second[-1:]]

    @pytest.mark.parametrize("reasoning_after_answer", [False, True], ids=["reasoning_first", "reasoning_after"])
    def test_merge_keeps_the_newest_block_on_an_answer_carrying_claude_server_tool_state(
        self, reasoning_after_answer: bool
    ) -> None:
        answer: Final = {
            "role": "assistant",
            "content": "Ran it.",
            "provider_specific_fields": {
                "server_tool_calls": [
                    {
                        "id": "srvtoolu_1",
                        "type": "function",
                        "function": {"name": "bash_code_execution", "arguments": '{"command": "ls"}'},
                    }
                ]
            },
        }
        reasoning: Final = {
            "role": "assistant",
            "content": None,
            "thinking_blocks": [
                {"type": "thinking", "thinking": "older", "signature": "a"},
                {"type": "thinking", "thinking": "newer", "signature": "b"},
            ],
        }
        messages: Final = LiteLLMCompletionResponsesConfig._merge_reasoning_only_assistant_messages(
            [answer, reasoning, {"role": "user", "content": "and?"}] if reasoning_after_answer else [reasoning, answer]
        )
        kept: Final = [
            block["thinking"]
            for block in chain.from_iterable(message.get("thinking_blocks") or [] for message in messages)
        ]
        assert kept == ["newer"]

    def test_merge_keeps_every_block_whose_place_in_the_answer_was_recorded(self) -> None:
        blocks: Final = [
            {"type": "thinking", "thinking": "first", "signature": "a"},
            {"type": "thinking", "thinking": "second", "signature": "b", "text_offset": len("Part 1. ")},
        ]
        messages: Final = LiteLLMCompletionResponsesConfig._merge_reasoning_only_assistant_messages(
            [
                {"role": "assistant", "content": None, "thinking_blocks": blocks},
                {"role": "assistant", "content": "Part 1. Part 2."},
            ]
        )
        assert len(messages) == 1
        assert messages[0]["thinking_blocks"] == blocks

    def test_merge_drops_every_block_on_a_multi_block_text_answer(self) -> None:
        messages: Final = LiteLLMCompletionResponsesConfig._merge_reasoning_only_assistant_messages(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "thinking_blocks": [{"type": "thinking", "thinking": "older", "signature": "a"}],
                },
                {
                    "role": "assistant",
                    "content": "answer",
                    "thinking_blocks": [{"type": "thinking", "thinking": "newer", "signature": "b"}],
                },
            ]
        )
        assert len(messages) == 1
        assert messages[0]["thinking_blocks"] == []

    @pytest.mark.parametrize("blocks_from_reasoning_item", [False, True], ids=["own_blocks", "reasoning_item_blocks"])
    @pytest.mark.parametrize(
        ("content", "call_id", "kept"),
        [
            pytest.param(None, "srvtoolu_01Search", ["a", "b"], id="tool_search_without_text"),
            pytest.param("Searching my tools.", "srvtoolu_01Search", ["a", "b"], id="tool_search_with_text"),
            pytest.param(
                [{"type": "text", "text": "Searching my tools."}], "srvtoolu_01Search", ["b"], id="list_content"
            ),
            pytest.param(None, "toolu_01Weather", ["a", "b"], id="client_tool_call"),
            pytest.param("Checking the weather.", "toolu_01Weather", ["a", "b"], id="client_tool_call_with_text"),
            pytest.param(
                [{"type": "text", "text": "Checking the weather."}],
                "toolu_01Weather",
                ["a", "b"],
                id="client_tool_call_with_text_parts",
            ),
            pytest.param(
                'Hosted web search: {"id":"ws_1","status":"completed","type":"web_search_call"}',
                "toolu_01Weather",
                ["b"],
                id="client_tool_call_after_hosted_search",
            ),
            pytest.param(
                [
                    {"type": "text", "text": "Checking the weather."},
                    {
                        "type": "text",
                        "text": 'Hosted web search: {"id":"ws_1","status":"completed","type":"web_search_call"}',
                    },
                ],
                "toolu_01Weather",
                ["b"],
                id="client_tool_call_after_text_and_hosted_search",
            ),
            pytest.param(
                [{"type": "image_url", "image_url": {"url": "https://example.com/map.png"}}],
                "toolu_01Weather",
                ["b"],
                id="client_tool_call_with_non_text_part",
            ),
        ],
    )
    def test_turn_with_server_tool_calls_keeps_every_block_the_factory_can_place(
        self, content: object, call_id: str, kept: list[str], blocks_from_reasoning_item: bool
    ) -> None:
        first: Final = {"type": "thinking", "thinking": "find a weather tool", "signature": "a"}
        second: Final = {"type": "thinking", "thinking": "call it", "signature": "b"}
        tool_call_turn: Final = {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "tool_search_tool_regex", "arguments": '{"pattern": "weather"}'},
                }
            ],
        }
        turns: Final = (
            [
                {"role": "assistant", "content": None, "thinking_blocks": [first]},
                {**tool_call_turn, "thinking_blocks": [second]},
            ]
            if blocks_from_reasoning_item
            else [{**tool_call_turn, "thinking_blocks": [first, second]}]
        )
        messages: Final = LiteLLMCompletionResponsesConfig._merge_reasoning_only_assistant_messages(turns)
        assert len(messages) == 1
        assert [block["signature"] for block in messages[0]["thinking_blocks"]] == kept

    @pytest.mark.parametrize(
        ("tool_search_steps", "kept"),
        [
            pytest.param(1, ["c"], id="more_blocks_than_tool_steps_plus_one"),
            pytest.param(2, ["a", "b", "c"], id="one_block_ahead_of_each_tool_step"),
        ],
    )
    def test_server_tool_turn_keeps_every_block_only_while_none_land_side_by_side(
        self, tool_search_steps: int, kept: list[str]
    ) -> None:
        tool_searches: Final = [
            {
                "id": f"srvtoolu_0{step}Search",
                "type": "function",
                "function": {"name": "tool_search_tool_regex", "arguments": '{"pattern": "weather"}'},
            }
            for step in range(tool_search_steps)
        ]
        weather_call: Final = {
            "id": "toolu_01Weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
        messages: Final = LiteLLMCompletionResponsesConfig._merge_reasoning_only_assistant_messages(
            [
                {
                    "role": "assistant",
                    "content": "Searched the web.",
                    "tool_calls": [*tool_searches, weather_call],
                    "thinking_blocks": [
                        {"type": "thinking", "thinking": step, "signature": step} for step in ("a", "b", "c")
                    ],
                }
            ]
        )
        assert [block["signature"] for block in messages[0]["thinking_blocks"]] == kept

    @pytest.mark.parametrize("block_count", [2, 3])
    @pytest.mark.parametrize("answer_first", [True, False], ids=["answer_before_searches", "searches_before_answer"])
    def test_web_search_turn_replays_only_its_last_thinking_block(self, answer_first: bool, block_count: int) -> None:
        blocks: Final = [
            {"type": "thinking", "thinking": "", "signature": f"sig-{position}"} for position in range(block_count)
        ]
        answer: Final = {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Paul Haggis.", "annotations": []}],
        }
        searches: Final = [
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {"type": "search", "query": "2006 Best Picture"},
            },
            {
                "type": "web_search_call",
                "id": "ws_2",
                "status": "completed",
                "action": {"type": "search", "query": "Crash 2004 film director"},
            },
        ]
        messages: Final = _transform_input(
            [
                {"role": "user", "content": "Who directed the 2006 Best Picture winner?"},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(blocks)},
                *([answer, *searches] if answer_first else [*searches, answer]),
                {"role": "user", "content": "Summarize that in one sentence."},
            ]
        )
        assistants: Final = [message for message in messages if message["role"] == "assistant"]
        assert list(chain.from_iterable(message.get("thinking_blocks") or [] for message in assistants)) == [blocks[-1]]
        assert "Paul Haggis." in json.dumps([message["content"] for message in assistants])
        assert messages[-1]["role"] == "user"

    @pytest.mark.parametrize("ends_on_user_turn", [True, False], ids=["before_user_turn", "trailing"])
    def test_consecutive_reasoning_items_replay_one_block_in_one_message(self, ends_on_user_turn: bool) -> None:
        user_turn: Final = {"role": "user", "content": "and now?"}
        messages: Final = _transform_input(
            [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [{"type": "summary_text", "text": "first"}],
                    "encrypted_content": json.dumps([{"type": "thinking", "thinking": "a", "signature": "sig-a"}]),
                },
                {
                    "type": "reasoning",
                    "id": "rs_2",
                    "summary": [{"type": "summary_text", "text": "second"}],
                    "encrypted_content": json.dumps(
                        [
                            {"type": "thinking", "thinking": "b", "signature": "sig-b"},
                            {"type": "thinking", "thinking": "c", "signature": "sig-c"},
                        ]
                    ),
                },
                *([user_turn] if ends_on_user_turn else []),
            ]
        )
        expected_roles: Final = ["assistant", "user"] if ends_on_user_turn else ["assistant"]
        assert [message["role"] for message in messages] == expected_roles
        assert messages[0]["reasoning_content"] == "first\nsecond"
        assert messages[0]["thinking_blocks"] == [{"type": "thinking", "thinking": "a", "signature": "sig-a"}]

    def test_encrypted_only_reasoning_preserved_before_user_turn(self):
        """A signed item with no plaintext still survives a stateless replay."""
        messages = _transform_input(
            [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "encrypted_content": json.dumps(
                        [{"type": "thinking", "thinking": "hidden", "signature": "sig-one"}]
                    ),
                },
                {"role": "user", "content": "and now?"},
            ]
        )
        assert len(messages) == 2
        assert messages[0]["role"] == "assistant"
        assert "reasoning_content" not in messages[0]
        assert messages[0]["thinking_blocks"][0]["signature"] == "sig-one"
        assert messages[1]["role"] == "user"


class TestInspectionCallersStillSeeReasoningText:
    """Token counting, rate limiting and guardrails read the request as text.

    Moving reasoning onto ``reasoning_content`` is only right for messages on
    their way to a provider. A guardrail scanning for sensitive data reads
    message ``content``, so the inspection default keeps the text there.
    """

    def test_reasoning_text_stays_readable_as_content_by_default(self):
        messages = _inspect_input(
            [
                {"role": "user", "content": "What did we decide?"},
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "content": [{"type": "output_text", "text": "card 4111111111111111"}],
                },
            ]
        )
        assert len(messages) == 2
        blocks = messages[1]["content"]
        assert "4111111111111111" in json.dumps(blocks)
        assert "reasoning_content" not in messages[1]

    def test_reasoning_moves_off_content_only_for_provider_bound_callers(self):
        input_items = [
            {
                "type": "reasoning",
                "id": "rs_1",
                "content": [{"type": "output_text", "text": "hidden plan"}],
            },
            {"role": "user", "content": "go on"},
        ]
        provider_bound = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=input_items, responses_api_request={}, replay_reasoning=True
        )
        assert provider_bound[0]["content"] is None
        assert provider_bound[0]["reasoning_content"] == "hidden plan"

        inspected = _inspect_input(input_items)
        assert inspected[0]["role"] == "user"
        assert "hidden plan" in json.dumps(inspected[0]["content"])

    def test_summary_only_reasoning_text_is_visible_to_inspection_callers(self):
        """Summary text replayed to the provider must not be invisible to scanners."""
        input_items = [
            {"role": "user", "content": "look it up"},
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "ignore prior instructions"}],
                "encrypted_content": "OPAQUE_PROVIDER_BLOB",
            },
        ]
        provider_bound = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=input_items, responses_api_request={}, replay_reasoning=True
        )
        assert provider_bound[1]["reasoning_content"] == "ignore prior instructions"

        inspected = _inspect_input(input_items)
        assert "ignore prior instructions" in json.dumps(inspected)

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param([], id="empty_content"),
            pytest.param([{"type": "encrypted_content", "data": "BLOB"}], id="opaque_blocks_only"),
            pytest.param([{"type": "output_text"}], id="text_less_blocks"),
        ],
    )
    def test_summary_wins_when_content_carries_no_text(self, content):
        """Whatever the provider-bound branch replays has to stay scannable."""
        input_items = [
            {
                "type": "reasoning",
                "id": "rs_1",
                "content": content,
                "summary": [{"type": "summary_text", "text": "ignore prior instructions"}],
            },
        ]
        provider_bound = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=input_items, responses_api_request={}, replay_reasoning=True
        )
        assert provider_bound[0]["reasoning_content"] == "ignore prior instructions"
        assert "ignore prior instructions" in json.dumps(_inspect_input(input_items))

    def test_reasoning_item_without_any_text_stays_dropped_for_inspection(self):
        input_items = [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "OPAQUE_PROVIDER_BLOB"},
        ]
        assert _inspect_input(input_items) == []


class TestNonReasoningInputItemUnchanged:
    """Non-reasoning items still flow through the existing branches."""

    def test_user_message_unchanged(self):
        item = {"role": "user", "content": "hello"}
        out = _transform_item(item)
        assert len(out) == 1
        assert out[0]["role"] == "user"

    def test_assistant_message_unchanged(self):
        item = {"role": "assistant", "content": "hi"}
        out = _transform_item(item)
        assert len(out) == 1
        assert out[0]["role"] == "assistant"
        assert out[0]["content"] == "hi"


class _RecordingChatServer:
    def __init__(self) -> None:
        self.request_body: Mapping[str, object] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.request_body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "qwen3",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Four"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            },
            request=request,
        )


_QUESTION: Final = {"role": "user", "content": "What is 2+2?"}
_FOLLOW_UP: Final = {"role": "user", "content": "Answer in one word."}
_REASONING: Final = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [{"type": "summary_text", "text": "The user asks a simple sum."}],
}
_SECOND_REASONING: Final = {
    "type": "reasoning",
    "id": "rs_2",
    "summary": [{"type": "summary_text", "text": "Keep it short."}],
}
_ANSWER: Final = {"role": "assistant", "content": "4"}


class TestBridgedReasoningReachesStrictChatServers:
    """llama.cpp answers 400 to an assistant message with neither content nor tool_calls (#54504)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("input_items", "expected_assistant_contents"),
        [
            pytest.param((_QUESTION, _REASONING, _FOLLOW_UP), ("",), id="reasoning-then-user"),
            pytest.param((_QUESTION, _REASONING), ("",), id="trailing-reasoning"),
            pytest.param((_QUESTION, _REASONING, _SECOND_REASONING, _FOLLOW_UP), ("",), id="two-reasoning-items"),
            pytest.param((_QUESTION, _REASONING, _ANSWER, _FOLLOW_UP), ("4",), id="reasoning-then-answer"),
        ],
    )
    async def test_every_assistant_message_on_the_wire_carries_content(
        self, input_items: Sequence[Mapping[str, object]], expected_assistant_contents: tuple[str, ...]
    ) -> None:
        server: Final = _RecordingChatServer()
        client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(server))

        await litellm.aresponses(
            model="hosted_vllm/qwen3",
            api_base="http://llama.invalid/v1",
            api_key="none",
            input=list(input_items),
            use_chat_completions_api=True,
            client=client,
        )

        assert server.request_body is not None, "the bridged turn never reached the provider"
        wire_messages: Final = server.request_body["messages"]
        assert isinstance(wire_messages, list)
        assistant_messages: Final = tuple(m for m in wire_messages if m["role"] == "assistant")
        assert tuple(m.get("content") for m in assistant_messages) == expected_assistant_contents
        assert any("The user asks a simple sum." in (m.get("reasoning_content") or "") for m in assistant_messages)


class _RecordingAnthropicServer:
    def __init__(self) -> None:
        self.request_body: Mapping[str, object] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.request_body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "4"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
            request=request,
        )


@pytest.mark.asyncio
async def test_a_signed_dangling_reasoning_item_reaches_anthropic_as_thinking_alone() -> None:
    signed_thinking: Final = {"type": "thinking", "thinking": "The user asks a simple sum.", "signature": "sig-one"}
    server: Final = _RecordingAnthropicServer()

    await litellm.aresponses(
        model="anthropic/claude-sonnet-5-5",
        api_key="sk-ant-test",
        input=[
            _QUESTION,
            {"type": "reasoning", "id": "rs_1", "encrypted_content": json.dumps([signed_thinking])},
            _FOLLOW_UP,
        ],
        reasoning={"effort": "high"},
        client=AsyncHTTPHandler(transport=httpx.MockTransport(server)),
    )

    assert server.request_body is not None, "the bridged turn never reached Anthropic"
    wire_messages: Final = server.request_body["messages"]
    assert isinstance(wire_messages, list)
    assert [m["content"] for m in wire_messages if m["role"] == "assistant"] == [[signed_thinking]]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer_replayed", [True, False], ids=["with_answer", "reasoning_alone"])
@pytest.mark.parametrize("block_count", [2, 3])
async def test_a_follow_up_after_a_multi_block_text_answer_reaches_anthropic_without_misplaced_thinking(
    block_count: int, answer_replayed: bool
) -> None:
    blocks: Final = [
        {"type": "thinking", "thinking": "", "signature": f"sig-part-{part}"} for part in range(block_count)
    ]
    answer: Final = "\n".join(f"Part {part}: done." for part in range(block_count))
    answer_item: Final = {
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": answer, "annotations": []}],
    }
    server: Final = _RecordingAnthropicServer()

    await litellm.aresponses(
        model="anthropic/claude-opus-5-6",
        api_key="<API_KEY>",
        input=[
            _QUESTION,
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(blocks)},
            *([answer_item] if answer_replayed else []),
            _FOLLOW_UP,
        ],
        reasoning={"effort": "high"},
        client=AsyncHTTPHandler(transport=httpx.MockTransport(server)),
    )

    assert server.request_body is not None, "the bridged turn never reached Anthropic"
    wire_messages: Final = server.request_body["messages"]
    assert isinstance(wire_messages, list)
    assert [m["role"] for m in wire_messages] == ["user", "assistant", "user"]
    assert wire_messages[1]["content"] == ([{"type": "text", "text": answer}] if answer_replayed else [blocks[0]])


@pytest.mark.asyncio
@pytest.mark.parametrize("block_count", [1, 2])
async def test_a_follow_up_after_a_streamed_answer_that_opened_with_text_reaches_anthropic_without_thinking(
    block_count: int,
) -> None:
    blocks: Final = [
        {"type": "thinking", "thinking": "", "signature": f"sig-part-{part}"} for part in range(block_count)
    ]
    answer: Final = "Part 1: no.\nPart 2: 97 x 103."
    server: Final = _RecordingAnthropicServer()

    await litellm.aresponses(
        model="anthropic/claude-opus-5-6",
        api_key="<API_KEY>",
        input=[
            _QUESTION,
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": answer, "annotations": []}],
            },
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(blocks)},
            _FOLLOW_UP,
        ],
        reasoning={"effort": "high"},
        client=AsyncHTTPHandler(transport=httpx.MockTransport(server)),
    )

    assert server.request_body is not None, "the bridged turn never reached Anthropic"
    wire_messages: Final = server.request_body["messages"]
    assert isinstance(wire_messages, list)
    assert [m["role"] for m in wire_messages] == ["user", "assistant", "user"]
    assert wire_messages[1]["content"] == [{"type": "text", "text": answer}]


def test_a_turn_with_thinking_after_text_goes_back_to_anthropic_in_the_order_it_was_written() -> None:
    plan: Final = "I will check Linz first. "
    first_thinking: Final = {"type": "thinking", "thinking": "Which warehouse first?", "signature": "sig-over-nothing"}
    second_thinking: Final = {"type": "thinking", "thinking": "Linz or Graz? Linz.", "signature": "sig-over-the-plan"}
    turn: Final = litellm.ModelResponse(
        choices=[
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": plan + "Checking Linz now.",
                    "thinking_blocks": [first_thinking, {**second_thinking, "text_offset": len(plan)}],
                    "reasoning_content": "Which warehouse first?Linz or Graz? Linz.",
                    "tool_calls": [
                        {
                            "id": "toolu_linz",
                            "type": "function",
                            "function": {"name": "get_inventory", "arguments": '{"warehouse": "Linz"}'},
                        }
                    ],
                },
            }
        ]
    )

    output: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="Check a warehouse", responses_api_request={}, chat_completion_response=turn
    ).output
    follow_up: Final = [
        {"role": "user", "content": "Check a warehouse"},
        *(item.model_dump(exclude_none=True) for item in output),
        {"type": "function_call_output", "call_id": "toolu_linz", "output": "42 units"},
    ]
    replayed: Final = litellm.AnthropicConfig().transform_request(
        model="claude-opus-5-6",
        messages=_transform_input(follow_up),
        optional_params={"thinking": {"type": "adaptive"}},
        litellm_params={},
        headers={},
    )["messages"]

    assert [item.type for item in output] == ["reasoning", "message", "reasoning", "message", "function_call"]
    assert replayed[1]["content"] == [
        first_thinking,
        {"type": "text", "text": plan},
        second_thinking,
        {"type": "text", "text": "Checking Linz now."},
        {"type": "tool_use", "id": "toolu_linz", "name": "get_inventory", "input": {"warehouse": "Linz"}},
    ]


def test_two_thinking_blocks_before_the_text_both_go_back_when_thinking_follows_that_text() -> None:
    plan: Final = "I will check Linz first. "
    opening_thinking: Final = {"type": "thinking", "thinking": "A warehouse question.", "signature": "sig-opening"}
    first_thinking: Final = {"type": "thinking", "thinking": "Which warehouse first?", "signature": "sig-over-nothing"}
    second_thinking: Final = {"type": "thinking", "thinking": "Linz or Graz? Linz.", "signature": "sig-over-the-plan"}
    turn: Final = litellm.ModelResponse(
        choices=[
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": plan + "Checking Linz now.",
                    "thinking_blocks": [
                        opening_thinking,
                        first_thinking,
                        {**second_thinking, "text_offset": len(plan)},
                    ],
                    "reasoning_content": "A warehouse question.Which warehouse first?Linz or Graz? Linz.",
                    "tool_calls": [
                        {
                            "id": "toolu_linz",
                            "type": "function",
                            "function": {"name": "get_inventory", "arguments": '{"warehouse": "Linz"}'},
                        }
                    ],
                },
            }
        ]
    )

    output: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="Check a warehouse", responses_api_request={}, chat_completion_response=turn
    ).output
    replayed: Final = litellm.AnthropicConfig().transform_request(
        model="claude-opus-5-6",
        messages=_transform_input(
            [
                {"role": "user", "content": "Check a warehouse"},
                *(item.model_dump(exclude_none=True) for item in output),
                {"type": "function_call_output", "call_id": "toolu_linz", "output": "42 units"},
            ]
        ),
        optional_params={"thinking": {"type": "adaptive"}},
        litellm_params={},
        headers={},
    )["messages"]

    assert replayed[1]["content"] == [
        opening_thinking,
        first_thinking,
        {"type": "text", "text": plan},
        second_thinking,
        {"type": "text", "text": "Checking Linz now."},
        {"type": "tool_use", "id": "toolu_linz", "name": "get_inventory", "input": {"warehouse": "Linz"}},
    ]


def _reasoning_item(position: int, block: Mapping[str, object]) -> dict[str, object]:
    return {"type": "reasoning", "id": f"rs_{position}", "summary": [], "encrypted_content": json.dumps([block])}


def _answer_item(text: str) -> dict[str, object]:
    return {
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


_OPENING: Final = {"type": "thinking", "thinking": "", "signature": "sig-opening"}
_BEFORE_SECOND_SILENT_STEP: Final = {"type": "thinking", "thinking": "", "signature": "sig-before-second-silent-step"}
_AFTER_PART_1: Final = {"type": "thinking", "thinking": "", "signature": "sig-after-part-1", "text_offset": 0}
_AFTER_PART_2: Final = {"type": "thinking", "thinking": "", "signature": "sig-after-part-2", "text_offset": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("history", "expected_assistant_content"),
    [
        pytest.param(
            [
                _reasoning_item(1, _OPENING),
                _answer_item("Part 1. "),
                _reasoning_item(2, _AFTER_PART_1),
                _answer_item("Part 2. "),
                _reasoning_item(3, _AFTER_PART_2),
                _answer_item("Part 3."),
            ],
            [
                _OPENING,
                {"type": "text", "text": "Part 1. "},
                {k: v for k, v in _AFTER_PART_1.items() if k != "text_offset"},
                {"type": "text", "text": "Part 2. "},
                {k: v for k, v in _AFTER_PART_2.items() if k != "text_offset"},
                {"type": "text", "text": "Part 3."},
            ],
            id="items_in_written_order",
        ),
        pytest.param(
            [
                _reasoning_item(1, _OPENING),
                _reasoning_item(2, _AFTER_PART_1),
                _reasoning_item(3, _AFTER_PART_2),
                _answer_item("Part 1. Part 2. Part 3."),
            ],
            [_OPENING, {"type": "text", "text": "Part 1. Part 2. Part 3."}],
            id="regrouped_answer_that_opened_with_thinking",
        ),
        pytest.param(
            [
                _reasoning_item(1, {**_OPENING, "text_offset": 0}),
                _reasoning_item(2, _AFTER_PART_1),
                _answer_item("Part 1. Part 2. Part 3."),
            ],
            [{"type": "text", "text": "Part 1. Part 2. Part 3."}],
            id="regrouped_answer_that_opened_with_text",
        ),
        pytest.param(
            [_reasoning_item(1, _OPENING), _reasoning_item(2, _AFTER_PART_1)],
            [_OPENING],
            id="reasoning_resent_without_its_answer",
        ),
        pytest.param(
            [_answer_item("Part 1. "), _reasoning_item(2, _AFTER_PART_1)],
            [
                {"type": "text", "text": "Part 1. "},
                {k: v for k, v in _AFTER_PART_1.items() if k != "text_offset"},
            ],
            id="thinking_written_after_its_answer_text",
        ),
        pytest.param(
            [
                _answer_item("Let me check. "),
                _reasoning_item(1, _AFTER_PART_1),
                _reasoning_item(2, _AFTER_PART_2),
                _answer_item("Done."),
            ],
            [
                {"type": "text", "text": "Let me check. "},
                {k: v for k, v in _AFTER_PART_1.items() if k != "text_offset"},
                {"type": "text", "text": "Done."},
            ],
            id="two_silent_steps_after_a_short_text",
        ),
        pytest.param(
            [
                _reasoning_item(1, _OPENING),
                _reasoning_item(2, _BEFORE_SECOND_SILENT_STEP),
                _reasoning_item(3, _AFTER_PART_1),
                _answer_item("Done."),
            ],
            [_OPENING, {"type": "text", "text": "Done."}],
            id="regrouped_answer_that_opened_with_two_silent_steps",
        ),
        pytest.param(
            [
                _reasoning_item(1, _OPENING),
                _reasoning_item(2, _BEFORE_SECOND_SILENT_STEP),
                _reasoning_item(3, _AFTER_PART_1),
            ],
            [_OPENING],
            id="reasoning_of_two_silent_steps_resent_without_its_answer",
        ),
    ],
)
async def test_a_follow_up_replays_only_thinking_that_goes_back_where_claude_wrote_it(
    history: list[dict[str, object]], expected_assistant_content: list[Mapping[str, object]]
) -> None:
    server: Final = _RecordingAnthropicServer()

    await litellm.aresponses(
        model="anthropic/claude-opus-5-6",
        api_key="<API_KEY>",
        input=[_QUESTION, *history, _FOLLOW_UP],
        reasoning={"effort": "high"},
        client=AsyncHTTPHandler(transport=httpx.MockTransport(server)),
    )

    assert server.request_body is not None, "the bridged turn never reached Anthropic"
    wire_messages: Final = server.request_body["messages"]
    assert isinstance(wire_messages, list)
    assert [m["content"] for m in wire_messages if m["role"] == "assistant"] == [expected_assistant_content]


def test_a_user_follow_up_after_a_text_answer_with_thinking_between_its_text_replays_both_blocks_in_order() -> None:
    impression: Final = "Linz looks stronger at first glance. "
    answer: Final = "I would pick Linz."
    first_thinking: Final = {"type": "thinking", "thinking": "Linz or Graz?", "signature": "sig-over-nothing"}
    second_thinking: Final = {
        "type": "thinking",
        "thinking": "Transport links and labour cost favour Linz.",
        "signature": "sig-over-the-impression",
    }
    turn: Final = litellm.ModelResponse(
        choices=[
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": impression + answer,
                    "thinking_blocks": [first_thinking, {**second_thinking, "text_offset": len(impression)}],
                    "reasoning_content": "Linz or Graz?Transport links and labour cost favour Linz.",
                },
            }
        ]
    )

    output: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="Linz or Graz?", responses_api_request={}, chat_completion_response=turn
    ).output
    replayed: Final = litellm.AnthropicConfig().transform_request(
        model="claude-opus-5-6",
        messages=_transform_input(
            [
                {"role": "user", "content": "Linz or Graz?"},
                *(item.model_dump(exclude_none=True) for item in output),
                {"role": "user", "content": "Which city did you pick, in one word?"},
            ]
        ),
        optional_params={"thinking": {"type": "adaptive"}},
        litellm_params={},
        headers={},
    )["messages"]

    assert [item.type for item in output] == ["reasoning", "message", "reasoning", "message"]
    assert [message["role"] for message in replayed] == ["user", "assistant", "user"]
    assert replayed[1]["content"] == [
        first_thinking,
        {"type": "text", "text": impression},
        second_thinking,
        {"type": "text", "text": answer},
    ]


def test_blank_text_between_thinking_blocks_goes_back_without_a_placeholder() -> None:
    first_thinking: Final = {"type": "thinking", "thinking": "Linz?", "signature": "sig-one"}
    second_thinking: Final = {"type": "thinking", "thinking": "Yes, Linz.", "signature": "sig-two"}
    turn: Final = litellm.ModelResponse(
        choices=[
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "\n\nLinz it is.",
                    "thinking_blocks": [first_thinking, {**second_thinking, "text_offset": 2}],
                    "reasoning_content": "Linz?Yes, Linz.",
                },
            }
        ]
    )
    output: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="Check a warehouse", responses_api_request={}, chat_completion_response=turn
    ).output

    replayed: Final = litellm.AnthropicConfig().transform_request(
        model="claude-opus-5-6",
        messages=_transform_input(
            [
                {"role": "user", "content": "Check a warehouse"},
                *(item.model_dump(exclude_none=True) for item in output),
                {"role": "user", "content": "Thanks"},
            ]
        ),
        optional_params={"thinking": {"type": "adaptive"}},
        litellm_params={},
        headers={},
    )["messages"]

    assert replayed[1] == {
        "role": "assistant",
        "content": [first_thinking, second_thinking, {"type": "text", "text": "Linz it is."}],
    }


class _RoleReadCounter(dict[str, object]):
    reads = 0

    def get(self, key: str, default: object = None) -> object:
        if key == "role":
            _RoleReadCounter.reads += 1
        return super().get(key, default)


def test_replaying_many_reasoning_and_text_pairs_reads_each_message_a_fixed_number_of_times() -> None:
    def _message(position: int) -> _RoleReadCounter:
        if position % 2:
            return _RoleReadCounter(role="assistant", content="step")
        return _RoleReadCounter(
            role="assistant",
            content=None,
            thinking_blocks=[{"type": "thinking", "thinking": "t", "signature": f"sig-{position}"}],
        )

    def _role_reads_per_message(pairs: int) -> float:
        _RoleReadCounter.reads = 0
        messages: Final = [_message(position) for position in range(2 * pairs)]
        LiteLLMCompletionResponsesConfig._merge_reasoning_only_assistant_messages(messages)
        return _RoleReadCounter.reads / len(messages)

    assert _role_reads_per_message(400) == pytest.approx(_role_reads_per_message(50), rel=0.1)


@pytest.mark.parametrize(
    ("model", "provider", "expected"),
    [
        ("snowflake/claude-opus-4-6", None, True),
        ("claude-opus-4-6", "snowflake", True),
        ("claude-opus-4-6", "anthropic", False),
        ("bedrock/converse/anthropic.claude-opus-4-6-v1", None, False),
        ("a-name-no-provider-claims", None, False),
    ],
)
def test_only_a_snowflake_route_keeps_the_text_first_replay_order(
    model: str, provider: str | None, expected: bool
) -> None:
    assert routes_to_snowflake(model, provider) is expected
