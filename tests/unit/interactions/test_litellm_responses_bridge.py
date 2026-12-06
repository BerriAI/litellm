"""
Tests for LiteLLM Responses bridge provider.

Inherits from BaseInteractionsTest to run the same test suite against
the litellm_responses bridge provider, which calls litellm.responses() internally.
"""

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.exceptions import BadRequestError
from litellm.interactions.litellm_responses_transformation.transformation import (
    LiteLLMResponsesInteractionsConfig,
)
from litellm.types.interactions import Turn
from litellm.types.llms.openai import ResponsesAPIResponse


class TestBridgeInputTransformation:
    """Regression tests for translating Interactions input into Responses API input.

    The bridge used to pass Google content parts through raw ({"type": "text"}),
    which the Responses API rejects with a 400, and it dropped the role encoded
    in step types and in the legacy "model" turn role.
    """

    def test_step_input_maps_roles_and_content_types(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [
                {"type": "user_input", "content": [{"type": "text", "text": "I like apples."}]},
                {"type": "model_output", "content": [{"type": "text", "text": "I like oranges."}]},
                {"type": "user_input", "content": [{"type": "text", "text": "What did you say?"}]},
            ]
        )
        assert transformed == [
            {"role": "user", "content": [{"type": "input_text", "text": "I like apples."}]},
            {"role": "assistant", "content": [{"type": "output_text", "text": "I like oranges."}]},
            {"role": "user", "content": [{"type": "input_text", "text": "What did you say?"}]},
        ]

    def test_legacy_turn_input_maps_model_role_to_assistant(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [
                {"role": "user", "content": [{"type": "text", "text": "I like apples."}]},
                {"role": "model", "content": [{"type": "text", "text": "I like oranges."}]},
            ]
        )
        assert transformed == [
            {"role": "user", "content": [{"type": "input_text", "text": "I like apples."}]},
            {"role": "assistant", "content": [{"type": "output_text", "text": "I like oranges."}]},
        ]

    def test_turn_pydantic_model_with_string_content(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [Turn(role="model", content="I like oranges.")]
        )
        assert transformed == [{"role": "assistant", "content": [{"type": "output_text", "text": "I like oranges."}]}]

    def test_string_input_passes_through(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input("Hello")
        assert transformed == "Hello"

    def test_content_list_input_becomes_single_user_message(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [{"type": "text", "text": "Hello"}, "world"]
        )
        assert transformed == [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Hello"},
                    {"type": "input_text", "text": "world"},
                ],
            }
        ]

    def test_non_text_content_passes_through_unchanged(self):
        image_part = {"type": "image", "data": "base64data", "mime_type": "image/png"}
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [{"type": "user_input", "content": [image_part]}]
        )
        assert transformed == [{"role": "user", "content": [image_part]}]

    def test_system_input_step_becomes_system_message_in_place(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [
                {"type": "user_input", "content": [{"type": "text", "text": "Hi"}]},
                {"type": "model_output", "content": [{"type": "text", "text": "Hello"}]},
                {"type": "system_input", "content": [{"type": "text", "text": "Reply in French."}]},
                {"type": "user_input", "content": [{"type": "text", "text": "How are you?"}]},
            ]
        )
        assert transformed == [
            {"role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
            {"role": "assistant", "content": [{"type": "output_text", "text": "Hello"}]},
            {"role": "system", "content": [{"type": "input_text", "text": "Reply in French."}]},
            {"role": "user", "content": [{"type": "input_text", "text": "How are you?"}]},
        ]

    def test_system_input_without_content_adds_no_message(self):
        transformed = LiteLLMResponsesInteractionsConfig._transform_interactions_input_to_responses_input(
            [
                {"type": "system_input", "removed_tools": [{"type": "function", "name": "issue_refund"}]},
                {"type": "user_input", "content": [{"type": "text", "text": "Refund me."}]},
            ]
        )
        assert transformed == [{"role": "user", "content": [{"type": "input_text", "text": "Refund me."}]}]


def _function_tool(name: str, description: str = "") -> Mapping[str, object]:
    return {"type": "function", "name": name, "description": description, "parameters": {"type": "object"}}


def _tool_names(request: Mapping[str, object]) -> list[object]:
    tools = request.get("tools")
    assert isinstance(tools, (list, tuple))
    return [tool["name"] for tool in tools]


def _bridge_request(tools: list[Mapping[str, object]] | None, steps: list[Mapping[str, object]]) -> dict[str, object]:
    return LiteLLMResponsesInteractionsConfig.transform_interactions_request_to_responses_request(
        model="claude-haiku-5-5",
        input=[*steps, {"type": "user_input", "content": [{"type": "text", "text": "Refund order 1."}]}],
        optional_params={} if tools is None else {"tools": tools},
    )


class TestBridgeSystemInputToolChanges:
    def test_removed_and_added_tools_change_request_tools(self):
        request = _bridge_request(
            [_function_tool("get_store_hours"), _function_tool("issue_refund")],
            [
                {
                    "type": "system_input",
                    "content": [{"type": "text", "text": "Refunds are paused."}],
                    "removed_tools": [{"type": "function", "name": "issue_refund"}],
                    "added_tools": [_function_tool("create_escalation_ticket")],
                }
            ],
        )
        assert _tool_names(request) == ["get_store_hours", "create_escalation_ticket"]

    def test_later_system_input_can_restore_a_removed_tool(self):
        request = _bridge_request(
            [_function_tool("issue_refund")],
            [
                {"type": "system_input", "removed_tools": [{"type": "function", "name": "issue_refund"}]},
                {"type": "user_input", "content": [{"type": "text", "text": "ok"}]},
                {"type": "system_input", "added_tools": [_function_tool("issue_refund", "Refunds are back.")]},
            ],
        )
        tools = request["tools"]
        assert isinstance(tools, (list, tuple))
        assert [(tool["name"], tool["description"]) for tool in tools] == [("issue_refund", "Refunds are back.")]

    def test_adding_a_tool_that_already_exists_replaces_it(self):
        request = _bridge_request(
            [_function_tool("issue_refund", "old"), _function_tool("get_store_hours")],
            [{"type": "system_input", "added_tools": [_function_tool("issue_refund", "new")]}],
        )
        tools = request["tools"]
        assert isinstance(tools, (list, tuple))
        assert [(tool["name"], tool["description"]) for tool in tools] == [
            ("get_store_hours", ""),
            ("issue_refund", "new"),
        ]

    def test_added_tools_work_without_request_tools(self):
        request = _bridge_request(None, [{"type": "system_input", "added_tools": [_function_tool("lookup")]}])
        assert _tool_names(request) == ["lookup"]

    def test_removing_every_tool_sends_no_tools(self):
        request = _bridge_request(
            [_function_tool("issue_refund")],
            [{"type": "system_input", "removed_tools": [{"type": "function", "name": "issue_refund"}]}],
        )
        assert "tools" not in request

    def test_tools_are_unchanged_without_system_input(self):
        tools = [_function_tool("issue_refund"), {"type": "web_search"}]
        request = _bridge_request(tools, [])
        assert list(request["tools"]) == tools


def _responses_api_response(status: str, usage: Mapping[str, int] | None) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_123",
        created_at=1700000000,
        model="gpt-4o",
        object="response",
        status=status,
        output=[
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Hello there", "annotations": []}],
            }
        ],
        usage=usage,
    )


class TestBridgeResponseTransformation:
    @pytest.mark.parametrize(
        ("status", "usage", "model", "expected_model", "expected_usage"),
        [
            (
                "completed",
                {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
                None,
                "gpt-4o",
                {"total_input_tokens": 3, "total_output_tokens": 4},
            ),
            ("in_progress", None, "bridge-model", "bridge-model", None),
        ],
    )
    def test_responses_response_becomes_interaction(
        self,
        status: str,
        usage: Mapping[str, int] | None,
        model: str | None,
        expected_model: str,
        expected_usage: Mapping[str, int] | None,
    ):
        interaction: Final = LiteLLMResponsesInteractionsConfig.transform_responses_response_to_interactions_response(
            _responses_api_response(status, usage), model
        )

        assert interaction.id == "resp_123"
        assert interaction.object == "interaction"
        assert interaction.status == status
        assert interaction.model == expected_model
        assert interaction.outputs == [{"type": "text", "text": "Hello there"}]
        assert interaction.steps == [{"type": "model_output", "content": [{"type": "text", "text": "Hello there"}]}]
        assert interaction.usage == expected_usage
        assert interaction.created is not None
        assert datetime.fromisoformat(interaction.created).timestamp() == 1700000000
        assert interaction.updated == interaction.created

    @pytest.mark.parametrize(
        ("created_at", "expected_created"),
        [
            (datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), "2026-01-02T03:04:05+00:00"),
            (None, None),
        ],
        ids=["datetime", "missing"],
    )
    def test_responses_response_created_at_that_is_not_a_timestamp(
        self, created_at: datetime | None, expected_created: str | None
    ):
        reply: Final = _responses_api_response("completed", None).model_copy(update={"created_at": created_at})

        interaction: Final = LiteLLMResponsesInteractionsConfig.transform_responses_response_to_interactions_response(
            reply, None
        )

        assert interaction.created == expected_created
        assert interaction.updated == expected_created

    def test_responses_response_with_a_status_that_is_not_text_is_refused(self):
        reply: Final = _responses_api_response("completed", None).model_copy(update={"status": 7})

        with pytest.raises(ValidationError):
            LiteLLMResponsesInteractionsConfig.transform_responses_response_to_interactions_response(reply, None)

    @pytest.mark.parametrize("field", ["added_tools", "removed_tools"])
    def test_malformed_tool_change_is_rejected(self, field: str):
        with pytest.raises(BadRequestError, match=field):
            _bridge_request(
                [_function_tool("issue_refund")],
                [
                    {
                        "type": "system_input",
                        "removed_tools": [{"type": "function", "name": "issue_refund"}],
                        field: "issue_refund",
                    }
                ],
            )
