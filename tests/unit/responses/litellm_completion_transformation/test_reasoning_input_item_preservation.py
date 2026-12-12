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

import json
from collections.abc import Mapping, Sequence
from itertools import chain
from typing import Final

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.prompt_templates.factory import anthropic_messages_pt
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.types.utils import Choices, Message, ModelResponse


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


def _block_order(content):
    return [(block["type"], block.get("signature") or block.get("text")) for block in content]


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

    def test_tool_call_turn_with_several_blocks_replays_only_the_newest(self) -> None:
        blocks: Final = [
            {"type": "thinking", "thinking": "", "signature": "sig-before-call-1"},
            {"type": "thinking", "thinking": "", "signature": "sig-before-call-2"},
        ]
        messages: Final = _transform_input(
            [
                {"role": "user", "content": "What is the weather in Lisbon?"},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(blocks)},
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city": "Lisbon"}',
                },
                {"type": "function_call_output", "call_id": "call_1", "output": "22 C, sunny"},
            ]
        )
        assistants: Final = [message for message in messages if message["role"] == "assistant"]
        assert len(assistants) == 1
        assert assistants[0]["thinking_blocks"] == [blocks[-1]]
        assert len(assistants[0]["tool_calls"]) == 1

    def test_merge_keeps_only_the_newest_block(self) -> None:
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
        assert [block["thinking"] for block in messages[0]["thinking_blocks"]] == ["newer"]

    @pytest.mark.parametrize("blocks_from_reasoning_item", [False, True], ids=["own_blocks", "reasoning_item_blocks"])
    @pytest.mark.parametrize(
        ("content", "call_id", "kept"),
        [
            pytest.param(None, "srvtoolu_01Search", ["a", "b"], id="tool_search_without_text"),
            pytest.param("Searching my tools.", "srvtoolu_01Search", ["a", "b"], id="tool_search_with_text"),
            pytest.param(
                [{"type": "text", "text": "Searching my tools."}], "srvtoolu_01Search", ["b"], id="list_content"
            ),
            pytest.param(None, "toolu_01Weather", ["b"], id="client_tool_call"),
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
        assert messages[0]["thinking_blocks"] == [{"type": "thinking", "thinking": "c", "signature": "sig-c"}]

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


def _responses_output_for_answer(thinking_blocks, text, segments=None):
    """Build a Responses API output from a chat-completion answer."""
    message = Message(
        role="assistant",
        content=text,
        thinking_blocks=thinking_blocks,
        reasoning_content="".join(
            block["thinking"] for block in thinking_blocks if isinstance(block.get("thinking"), str)
        ),
        provider_specific_fields={"thinking_text_segments": segments} if segments is not None else {},
    )
    response = ModelResponse(
        id="resp_test",
        created=0,
        model="claude-sonnet-5-5",
        object="chat.completion",
        choices=[Choices(finish_reason="stop", index=0, message=message)],
    )
    return LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test question",
        responses_api_request={},
        chat_completion_response=response,
    ).output


class TestInterleavedThinkingReplay:
    """The Responses output keeps the thinking/text segment order."""

    def test_output_emits_one_reasoning_and_message_item_per_segment(self):
        blocks = [
            {"type": "thinking", "thinking": "Analyse eins.", "signature": "sig1"},
            {"type": "thinking", "thinking": "Analyse zwei.", "signature": "sig2"},
        ]
        segments = [
            {"type": "thinking", "index": 0},
            {"type": "text", "text": "Erster Teil."},
            {"type": "thinking", "index": 1},
            {"type": "text", "text": "Zweiter Teil."},
        ]
        output = _responses_output_for_answer(blocks, "Erster Teil.Zweiter Teil.", segments)

        assert [item.type for item in output] == ["reasoning", "message", "reasoning", "message"]
        assert [item.content[0].text for item in output] == [
            "Analyse eins.",
            "Erster Teil.",
            "Analyse zwei.",
            "Zweiter Teil.",
        ]
        assert [json.loads(item.encrypted_content)[0]["signature"] for item in output if item.type == "reasoning"] == [
            "sig1",
            "sig2",
        ]

    def test_replaying_interleaved_output_restores_the_original_block_order(self):
        blocks = [
            {"type": "thinking", "thinking": "Analyse eins.", "signature": "sig1"},
            {"type": "thinking", "thinking": "Analyse zwei.", "signature": "sig2"},
        ]
        segments = [
            {"type": "thinking", "index": 0},
            {"type": "text", "text": "Erster Teil."},
            {"type": "thinking", "index": 1},
            {"type": "text", "text": "Zweiter Teil."},
        ]
        output = _responses_output_for_answer(blocks, "Erster Teil.Zweiter Teil.", segments)
        messages = _transform_input(
            [{"role": "user", "content": "first question"}]
            + [item.model_dump() for item in output]
            + [{"role": "user", "content": "second question"}]
        )

        assistant_messages = [m for m in messages if m["role"] == "assistant"]
        assert [m["thinking_blocks"][0]["signature"] for m in assistant_messages] == ["sig1", "sig2"]
        assert [m["content"][0]["text"] for m in assistant_messages] == ["Erster Teil.", "Zweiter Teil."]

        anthropic_turns = anthropic_messages_pt(
            messages=list(messages), model="claude-sonnet-5-5", llm_provider="anthropic"
        )
        assistant_turn = next(turn for turn in anthropic_turns if turn["role"] == "assistant")
        assert _block_order(assistant_turn["content"]) == [
            ("thinking", "sig1"),
            ("text", "Erster Teil."),
            ("thinking", "sig2"),
            ("text", "Zweiter Teil."),
        ]

    def test_single_thinking_block_output_is_unchanged(self):
        block = {"type": "thinking", "thinking": "hidden analysis", "signature": "sig-one"}
        output = _responses_output_for_answer(
            [block],
            "The answer.",
            [{"type": "thinking", "index": 0}, {"type": "text", "text": "The answer."}],
        )

        assert [item.type for item in output] == ["reasoning", "message"]
        assert output[0].content[0].text == "hidden analysis"
        assert json.loads(output[0].encrypted_content) == [block]
        assert output[1].content[0].text == "The answer."

    def test_output_without_segment_layout_keeps_the_single_pair_shape(self):
        blocks = [
            {"type": "thinking", "thinking": "Analyse eins.", "signature": "sig1"},
            {"type": "thinking", "thinking": "Analyse zwei.", "signature": "sig2"},
        ]
        output = _responses_output_for_answer(blocks, "Erster Teil.Zweiter Teil.")

        assert [item.type for item in output] == ["reasoning", "message"]
        assert output[0].content[0].text == "Analyse eins.Analyse zwei."
        assert json.loads(output[0].encrypted_content) == blocks
        assert output[1].content[0].text == "Erster Teil.Zweiter Teil."

    def test_single_thinking_block_replay_keeps_the_joined_answer(self):
        block = {"type": "thinking", "thinking": "hidden analysis", "signature": "sig-one"}
        messages = _transform_input(
            [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "encrypted_content": json.dumps([block]),
                },
                {"type": "message", "role": "assistant", "content": "The answer."},
            ]
        )

        assert messages[0]["content"] == "The answer."
        assert messages[0]["thinking_blocks"] == [block]

        anthropic_turns = anthropic_messages_pt(
            messages=list(messages), model="claude-sonnet-5-5", llm_provider="anthropic"
        )
        assert _block_order(anthropic_turns[0]["content"]) == [
            ("thinking", "sig-one"),
            ("text", "The answer."),
        ]

    def test_unmatched_thinking_text_never_invents_text_boundaries(self):
        blocks = [
            {"type": "thinking", "thinking": "analysis one", "signature": "sig1"},
            {"type": "thinking", "thinking": "analysis two", "signature": "sig2"},
        ]
        messages = _transform_input(
            [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "encrypted_content": json.dumps(blocks),
                },
                {"type": "message", "role": "assistant", "content": "The answer."},
            ]
        )

        assert messages[0]["content"] == "The answer."
        assert [block["signature"] for block in messages[0]["thinking_blocks"]] == ["sig2"]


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
