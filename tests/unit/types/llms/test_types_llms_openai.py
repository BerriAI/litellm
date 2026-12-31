import copy
import json
import warnings
from collections.abc import Mapping
from itertools import chain
from typing import Final

import pytest
from pydantic import TypeAdapter

from litellm.types.llms.openai import (
    ContentPartDoneEvent,
    ContentPartDonePartOutputText,
    ContentPartDonePartReasoningText,
    HttpxBinaryResponseContent,
    OpenAIChatCompletionLogprobsContent,
    OpenAIModerationResponse,
    OutputTextDeltaEvent,
    OutputTextDoneEvent,
    ResponseCompletedEvent,
    ResponsesAPIResponse,
    ResponsesAPIResponseToolChoice,
    ResponsesAPIStreamEvents,
)


@pytest.mark.parametrize("stream", (False, True))
def test_completion_response_reasoning_summary_round_trip(stream: bool) -> None:
    from typing import Final

    from litellm.types.llms.openai import (
        ChatCompletionReasoningItem,
        ChatCompletionReasoningSummaryTextBlock,
    )
    from litellm.types.utils import (
        Choices,
        Delta,
        Message,
        ModelResponse,
        ModelResponseStream,
        StreamingChoices,
    )

    reasoning_item: Final = ChatCompletionReasoningItem(
        type="reasoning",
        id="rs_123",
        encrypted_content="encrypted",
        summary=[ChatCompletionReasoningSummaryTextBlock(type="summary_text", text="Reasoning summary")],
    )
    response: Final = (
        ModelResponseStream(choices=[StreamingChoices(delta=Delta(reasoning_items=[reasoning_item]))])
        if stream
        else ModelResponse(choices=[Choices(message=Message(reasoning_items=[reasoning_item]))])
    )
    message_key: Final = "delta" if stream else "message"
    assert response.model_dump()["choices"][0][message_key]["reasoning_items"] == [reasoning_item]

    restored: Final = type(response).model_validate_json(response.model_dump_json())
    assert restored.model_dump()["choices"][0][message_key]["reasoning_items"] == [reasoning_item]


def test_generic_event():
    from litellm.types.llms.openai import GenericEvent

    event = {"type": "test", "test": "test"}
    event = GenericEvent(**event)
    assert event.type == "test"
    assert event.test == "test"


def test_output_item_added_event():
    from litellm.types.llms.openai import OutputItemAddedEvent

    event = {
        "type": "response.output_item.added",
        "sequence_number": 4,
        "output_index": 1,
        "item": None,
    }
    event = OutputItemAddedEvent(**event)
    assert event.type == "response.output_item.added"
    assert event.sequence_number == 4
    assert event.output_index == 1
    assert event.item is None


@pytest.mark.parametrize(
    ("include_logprobs", "logprobs"),
    (
        (False, None),
        (True, None),
        (True, []),
        (True, [{"token": "hello", "logprob": -0.5, "top_logprobs": []}]),
    ),
    ids=("missing", "null", "empty", "values"),
)
def test_content_part_done_preserves_typed_text_with_optional_logprobs(
    include_logprobs: bool, logprobs: list[OpenAIChatCompletionLogprobsContent] | None
) -> None:
    event: Final = ContentPartDoneEvent.model_validate(
        {
            "type": "response.content_part.done",
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "part": {
                "type": "output_text",
                "text": "hello",
                "annotations": [],
                **({"logprobs": logprobs} if include_logprobs else {}),
            },
        }
    )
    assert isinstance(event.part, ContentPartDonePartOutputText)
    assert event.part.text == "hello"
    assert event.part.logprobs == logprobs


@pytest.mark.parametrize(
    "logprob",
    (
        {"token": "hi", "logprob": -0.1},
        {"token": "hi", "logprob": -0.1, "top_logprobs": None},
        {"token": "hi", "logprob": -0.1, "top_logprobs": [{"token": None, "logprob": None}]},
    ),
    ids=("no_top_logprobs", "null_top_logprobs", "null_top_entry"),
)
@pytest.mark.parametrize(
    ("event_type", "text_fields"),
    (
        (OutputTextDeltaEvent, {"type": "response.output_text.delta", "delta": "hi"}),
        (OutputTextDoneEvent, {"type": "response.output_text.done", "text": "hi"}),
    ),
    ids=("delta", "done"),
)
def test_text_events_accept_every_logprob_shape_the_openai_sdk_allows(
    event_type: type[OutputTextDeltaEvent] | type[OutputTextDoneEvent],
    text_fields: Mapping[str, str],
    logprob: Mapping[str, object],
) -> None:
    event: Final = event_type.model_validate(
        {**text_fields, "item_id": "msg_1", "output_index": 0, "content_index": 0, "logprobs": [logprob]}
    )

    assert event.model_dump()["logprobs"] == [logprob]


class TestResponsesAPIResponseOutputText:
    """Tests for the output_text property on ResponsesAPIResponse"""

    def test_output_text_with_single_message(self):
        """Test output_text with a single message containing text output"""
        from litellm.types.llms.openai import ResponsesAPIResponse

        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            output=[
                {
                    "type": "message",
                    "id": "msg_123",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Hello, world!",
                        }
                    ],
                }
            ],
        )

        assert response.output_text == "Hello, world!"

    def test_output_text_with_multiple_messages(self):
        """Test output_text with multiple messages aggregates all text"""
        from litellm.types.llms.openai import ResponsesAPIResponse

        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            output=[
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "First part. ",
                        }
                    ],
                },
                {
                    "type": "message",
                    "id": "msg_2",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Second part.",
                        }
                    ],
                },
            ],
        )

        assert response.output_text == "First part. Second part."

    def test_output_text_with_no_text_content(self):
        """Test output_text returns empty string when no output_text content exists"""
        from litellm.types.llms.openai import ResponsesAPIResponse

        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            output=[
                {
                    "type": "function_call",
                    "id": "call_123",
                    "status": "completed",
                    "name": "get_weather",
                    "arguments": "{}",
                }
            ],
        )

        assert response.output_text == ""

    def test_output_text_with_mixed_content(self):
        """Test output_text only aggregates output_text type content"""
        from litellm.types.llms.openai import ResponsesAPIResponse

        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            output=[
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "The weather is sunny. ",
                        },
                        {
                            "type": "refusal",
                            "refusal": "I cannot do that.",
                        },
                    ],
                },
                {
                    "type": "function_call",
                    "id": "call_123",
                    "status": "completed",
                    "name": "get_weather",
                    "arguments": "{}",
                },
            ],
        )

        assert response.output_text == "The weather is sunny. "

    def test_output_text_with_empty_output(self):
        """Test output_text returns empty string with empty output list"""
        from litellm.types.llms.openai import ResponsesAPIResponse

        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            output=[],
        )

        assert response.output_text == ""


class TestAssistantMessageImageUrlContent:
    """
    Regression tests for image_url blocks in assistant message content.

    Bug: ChatCompletionAssistantMessage.content did not include
    ChatCompletionImageObject in its union, so Pydantic v2 silently dropped
    image_url blocks (content → []) when serialising via AllMessageValues.
    This affects users who store conversation history as JSON (e.g. in a DB)
    and read it back typed as list[AllMessageValues].
    """

    ASSISTANT_MESSAGE_WITH_IMAGE = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Here is the image you requested:"},
            {
                "type": "image_url",
                "image_url": {
                    "url": (
                        "data:image/png;base64,"
                        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAA"
                        "DUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
                    )
                },
            },
        ],
    }

    def test_assistant_message_image_url_preserved_single(self):
        """
        TypeAdapter(ChatCompletionAssistantMessage): image_url block must survive
        validate_python → dump_python without being dropped or raising an error.
        """

        from pydantic import TypeAdapter

        from litellm.types.llms.openai import ChatCompletionAssistantMessage

        adapter = TypeAdapter(ChatCompletionAssistantMessage)
        validated = adapter.validate_python(self.ASSISTANT_MESSAGE_WITH_IMAGE)
        dumped = adapter.dump_python(validated)

        raw_content = dumped.get("content")
        # Pydantic may return a lazy SerializationIterator for Iterable fields;
        # convert to list to consume it — this must not raise ValidationError.
        content_blocks = list(raw_content) if raw_content is not None else []

        assert (
            len(content_blocks) == 2
        ), f"Expected 2 content blocks (text + image_url), got {len(content_blocks)}: {content_blocks}"
        types = [b.get("type") for b in content_blocks if isinstance(b, dict)]
        assert (
            "image_url" in types
        ), f"image_url block was silently dropped; blocks: {content_blocks}"

    def test_assistant_message_image_url_preserved_in_all_message_values(self):
        """
        TypeAdapter(List[AllMessageValues]) DB round-trip: image_url blocks in an
        assistant message must not be silently dropped during dump_python(mode='json').

        This is the primary failing path: conversation history stored as JSON in a
        database and read back typed as list[AllMessageValues].
        """
        from typing import List

        from pydantic import TypeAdapter

        from litellm.types.llms.openai import AllMessageValues

        conversation = [
            {
                "role": "user",
                "content": "Generate an image of a banana wearing a LiteLLM costume",
            },
            self.ASSISTANT_MESSAGE_WITH_IMAGE,
        ]

        adapter = TypeAdapter(List[AllMessageValues])
        validated = adapter.validate_python(conversation)
        dumped = adapter.dump_python(validated, mode="json")

        assistant = next((m for m in dumped if m.get("role") == "assistant"), None)
        assert assistant is not None, "Assistant message missing after serialisation"

        content = assistant.get("content", [])
        assert isinstance(
            content, list
        ), f"content should be a list, got {type(content)}"
        assert (
            len(content) == 2
        ), f"Expected 2 content blocks (text + image_url), got {len(content)}: {content}"
        types = [b.get("type") for b in content if isinstance(b, dict)]
        assert (
            "image_url" in types
        ), f"image_url block was silently dropped during AllMessageValues serialisation; blocks: {content}"


class TestResponsesAPIReasoningNullFields:
    """
    Tests for issue #16824: reasoning output items should not include null
    status/content/encrypted_content fields.

    When a provider returns reasoning items without these fields, LiteLLM's
    Pydantic parsing adds them as Optional defaults (None). Serializing them
    as null breaks downstream SDKs (e.g., the OpenAI C# SDK crashes on
    status=null).

    The fix uses a field_serializer on ResponsesAPIResponse.output that
    mirrors the request-side filtering in
    OpenAIResponsesAPIConfig._handle_reasoning_item().
    """

    def _make_response(self, output):
        from litellm.types.llms.openai import ResponsesAPIResponse

        return ResponsesAPIResponse(
            id="resp_test",
            created_at=1741476542,
            model="gpt-5-mini",
            object="response",
            status="completed",
            output=output,
        )

    def test_reasoning_item_null_fields_removed_model_dump(self):
        """Null status/content/encrypted_content should be absent from model_dump."""
        response = self._make_response(
            output=[{"id": "rs_abc", "type": "reasoning", "summary": []}]
        )
        dumped = response.model_dump()
        reasoning = dumped["output"][0]
        assert "status" not in reasoning
        assert "content" not in reasoning
        assert "encrypted_content" not in reasoning

    def test_reasoning_item_null_fields_removed_model_dump_json(self):
        """Null fields should also be absent from model_dump_json."""
        response = self._make_response(
            output=[{"id": "rs_abc", "type": "reasoning", "summary": []}]
        )
        parsed = json.loads(response.model_dump_json())
        reasoning = parsed["output"][0]
        assert "status" not in reasoning
        assert "content" not in reasoning
        assert "encrypted_content" not in reasoning

    def test_reasoning_item_non_null_values_preserved(self):
        """Non-null values on reasoning items should be kept."""
        response = self._make_response(
            output=[
                {
                    "id": "rs_abc",
                    "type": "reasoning",
                    "summary": [],
                    "status": "completed",
                    "encrypted_content": "gAAAA...",
                }
            ]
        )
        dumped = response.model_dump()
        reasoning = dumped["output"][0]
        assert reasoning["status"] == "completed"
        assert reasoning["encrypted_content"] == "gAAAA..."

    def test_message_item_not_affected(self):
        """Non-reasoning output items should keep all their fields."""
        response = self._make_response(
            output=[
                {
                    "id": "msg_abc",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Hello!",
                            "annotations": [],
                        }
                    ],
                }
            ]
        )
        dumped = response.model_dump()
        message = dumped["output"][0]
        assert message["status"] == "completed"
        assert message["type"] == "message"
        assert len(message["content"]) == 1

    def test_mixed_output_reasoning_and_message(self):
        """Reasoning items cleaned, message items untouched in same response."""
        response = self._make_response(
            output=[
                {"id": "rs_abc", "type": "reasoning", "summary": []},
                {
                    "id": "msg_abc",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Answer",
                            "annotations": [],
                        }
                    ],
                },
            ]
        )
        dumped = response.model_dump()
        reasoning = [
            o
            for o in dumped["output"]
            if isinstance(o, dict) and o.get("type") == "reasoning"
        ][0]
        message = [
            o
            for o in dumped["output"]
            if isinstance(o, dict) and o.get("type") == "message"
        ][0]
        assert "status" not in reasoning
        assert "content" not in reasoning
        assert message["status"] == "completed"
        assert len(message["content"]) == 1

    def test_reasoning_core_fields_preserved(self):
        """id, type, summary should always be present on reasoning items."""
        response = self._make_response(
            output=[{"id": "rs_abc", "type": "reasoning", "summary": ["thinking..."]}]
        )
        dumped = response.model_dump()
        reasoning = dumped["output"][0]
        assert reasoning["id"] == "rs_abc"
        assert reasoning["type"] == "reasoning"
        assert reasoning["summary"] == ["thinking..."]

    def test_top_level_null_fields_unaffected(self):
        """Top-level response fields with None should not be affected."""
        response = self._make_response(
            output=[{"id": "rs_abc", "type": "reasoning", "summary": []}]
        )
        dumped = response.model_dump()
        assert "error" in dumped
        assert dumped["error"] is None
        assert "instructions" in dumped
        assert dumped["instructions"] is None


_OUTPUT_ITEMS_OPENAI_SENDS_WITHOUT_CREATED_BY: Final = (
    {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA"},
    {
        "id": "apc_1",
        "type": "apply_patch_call",
        "call_id": "call_1",
        "status": "completed",
        "operation": {"type": "delete_file", "path": "a.py"},
    },
    {"id": "apco_1", "type": "apply_patch_call_output", "call_id": "call_1", "status": "completed"},
    {
        "id": "sh_1",
        "type": "shell_call",
        "call_id": "call_2",
        "status": "completed",
        "action": {"commands": ["ls"], "max_output_length": None, "timeout_ms": None},
    },
    {
        "id": "sho_1",
        "type": "shell_call_output",
        "call_id": "call_2",
        "status": "completed",
        "output": [{"stdout": "a.py", "stderr": "", "outcome": {"type": "exit", "exit_code": 0}}],
    },
    {"id": "tsc_1", "type": "tool_search_call", "arguments": {}, "execution": "server", "status": "completed"},
    {"id": "fco_1", "type": "function_call_output", "call_id": "call_3", "output": "42", "status": "completed"},
    {
        "id": "cco_1",
        "type": "computer_call_output",
        "call_id": "call_4",
        "output": {"type": "computer_screenshot", "image_url": "data:image/png;base64,AAAA"},
        "status": "completed",
    },
)


def _created_by_paths_under_key(key: object, child: object, path: str) -> tuple[str, ...]:
    return (f"{path}.{key}",) if key == "created_by" else _created_by_paths(child, f"{path}.{key}")


def _created_by_paths(value: object, path: str = "") -> tuple[str, ...]:
    if isinstance(value, dict):
        return tuple(chain.from_iterable(_created_by_paths_under_key(k, v, path) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(chain.from_iterable(_created_by_paths(v, f"{path}[{i}]") for i, v in enumerate(value)))
    return ()


@pytest.mark.parametrize("item", _OUTPUT_ITEMS_OPENAI_SENDS_WITHOUT_CREATED_BY, ids=lambda item: item["type"])
def test_output_item_replays_without_a_created_by_the_provider_never_sent(item: Mapping[str, object]):
    response: Final = ResponsesAPIResponse.model_validate(
        {"id": "resp_1", "created_at": 1741476542, "object": "response", "status": "completed", "output": [item]}
    )

    assert _created_by_paths(json.loads(response.model_dump_json())["output"]) == ()
    assert _created_by_paths(response.model_dump()["output"]) == ()


def test_output_item_keeps_a_created_by_the_provider_sent():
    item: Final = {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA", "created_by": "user_1"}
    response: Final = ResponsesAPIResponse.model_validate(
        {"id": "resp_1", "created_at": 1741476542, "object": "response", "status": "completed", "output": [item]}
    )

    assert json.loads(response.model_dump_json())["output"] == [item]


def test_shell_call_output_the_sdk_cannot_type_serializes_as_sent():
    item: Final = {"id": "sho_1", "type": "shell_call_output", "output": ["a.py"]}
    response: Final = ResponsesAPIResponse.model_validate(
        {"id": "resp_1", "created_at": 1741476542, "object": "response", "status": "completed", "output": [item]}
    )

    assert json.loads(response.model_dump_json())["output"] == [item]


def test_normalize_fine_tuning_job_dict_maps_azure_pending():
    from litellm.llms.openai.fine_tuning.handler import _normalize_fine_tuning_job_dict

    out = _normalize_fine_tuning_job_dict(
        {"organization_id": None, "result_files": None, "status": "pending"},
        is_azure=True,
    )
    assert out["organization_id"] == ""
    assert out["result_files"] == []
    assert out["status"] == "queued"


def test_normalize_fine_tuning_job_dict_openai_unchanged():
    from litellm.llms.openai.fine_tuning.handler import _normalize_fine_tuning_job_dict

    data = {"organization_id": None, "result_files": None, "status": "pending"}
    out = _normalize_fine_tuning_job_dict(data, is_azure=False)
    assert out is data


def test_openai_file_object_accepts_pending_status():
    from litellm.types.llms.openai import OpenAIFileObject

    file_obj = OpenAIFileObject(
        id="file-123",
        bytes=1024,
        created_at=1677610602,
        filename="train.jsonl",
        object="file",
        purpose="fine-tune",
        status="pending",
    )
    assert file_obj.status == "pending"


@pytest.mark.parametrize("object_type", ({}, {"object": None}), ids=["missing", "null"])
def test_openai_file_object_without_an_object_type_validates_as_a_file(object_type: dict[str, None]) -> None:
    from litellm.types.llms.openai import OpenAIFileObject

    server_file: Final = {
        "id": "file-b73f4c",
        "bytes": 156,
        "created_at": 1793238707,
        "filename": "batch_requests.jsonl",
        "purpose": "batch",
    }

    file_obj: Final = OpenAIFileObject.model_validate({**server_file, **object_type})

    assert file_obj.model_dump(exclude_none=True) == {**server_file, "object": "file"}


class TestOpenAIFileObjectBatchGuardrailSerialization:
    """The proxy-only `litellm_batch_guardrail` key must reach the wire only when something set it."""

    @staticmethod
    def _file_object(**overrides):
        from litellm.types.llms.openai import OpenAIFileObject

        return OpenAIFileObject(
            id="file-123",
            object="file",
            bytes=1024,
            created_at=1677610602,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
            **overrides,
        )

    @staticmethod
    def _report():
        from litellm.types.llms.openai import BatchGuardrailRecord, BatchGuardrailReport

        return BatchGuardrailReport(
            submitted_records=3,
            modified_records=(BatchGuardrailRecord(line=2, custom_id="dirty", action="redacted"),),
        )

    @pytest.mark.parametrize("mode", ["python", "json"])
    def test_key_absent_when_unset(self, mode):
        assert "litellm_batch_guardrail" not in self._file_object().model_dump(mode=mode)

    @pytest.mark.parametrize("mode", ["python", "json"])
    def test_key_present_when_set(self, mode):
        dumped = self._file_object(litellm_batch_guardrail=self._report()).model_dump(mode=mode)
        assert dumped["litellm_batch_guardrail"]["submitted_records"] == 3

    def test_nested_nulls_of_a_set_report_survive(self):
        """`exclude_none=True` was rejected as the fix because it would strip these."""
        dumped = self._file_object(litellm_batch_guardrail=self._report()).model_dump(mode="json")
        assert dumped["litellm_batch_guardrail"]["modified_records"] == [
            {"line": 2, "custom_id": "dirty", "action": "redacted", "guardrail": None}
        ]

    def test_by_alias_dump_also_omits_the_key(self):
        """Tripwire: the serializer filters a literal key name, which an added alias would bypass."""
        assert "litellm_batch_guardrail" not in self._file_object().model_dump(mode="json", by_alias=True)

    def test_other_optional_fields_still_serialize_as_null(self):
        dumped = self._file_object().model_dump(mode="json")
        assert dumped["expires_at"] is None
        assert dumped["status_details"] is None

    def test_round_trip_of_a_set_report_is_lossless(self):
        from litellm.types.llms.openai import OpenAIFileObject

        original = self._file_object(litellm_batch_guardrail=self._report())
        assert OpenAIFileObject(**original.model_dump()) == original

    def test_details_fallback_marker_is_omitted_when_unset_and_round_trips_when_set(self):
        from litellm.types.llms.openai import OpenAIFileObject

        without_marker = self._file_object()
        assert "litellm_details_fallback" not in without_marker.model_dump()
        assert "litellm_details_fallback" not in without_marker.model_dump_json()

        with_marker = self._file_object(litellm_details_fallback=True)
        assert with_marker.model_dump()["litellm_details_fallback"] is True
        assert OpenAIFileObject.model_validate_json(with_marker.model_dump_json()) == with_marker

    def test_serialization_json_schema_still_describes_the_model(self):
        """A return annotation on the wrap serializer would collapse this to a bare object."""
        from litellm.types.llms.openai import OpenAIFileObject

        schema = OpenAIFileObject.model_json_schema(mode="serialization")
        assert "litellm_batch_guardrail" in schema["properties"]

    def test_key_omitted_inside_a_file_list_page(self):
        from litellm.types.llms.openai import FileListPage

        page = FileListPage(object="list", data=[self._file_object()], has_more=False)
        assert "litellm_batch_guardrail" not in page.model_dump(mode="json")["data"][0]

    def test_file_object_hidden_params_public_accessor_preserves_identity(self):
        file_object: Final = self._file_object()
        assert file_object.hidden_params is file_object._hidden_params

        replacement: Final[dict[str, object]] = {"public_key": "visible"}
        file_object.hidden_params = replacement
        assert file_object._hidden_params is replacement


def _binary_content(payload: bytes) -> HttpxBinaryResponseContent:
    import httpx

    return HttpxBinaryResponseContent(httpx.Response(200, content=payload))


def test_httpx_binary_response_content_hidden_params_are_per_instance():
    first = _binary_content(b"first")
    second = _binary_content(b"second")

    first.hidden_params["response_cost"] = 0.5

    assert second.hidden_params == {}

    replacement: Final[dict[str, object]] = {"public_key": "visible"}
    first.hidden_params = replacement
    assert first._hidden_params is replacement
    assert first.hidden_params is replacement


def test_set_response_cost_none_leaves_hidden_params_empty():
    binary_response = _binary_content(b"audio")

    binary_response.set_response_cost(None)

    assert "response_cost" not in binary_response._hidden_params

    binary_response.set_response_cost(0.25)

    assert binary_response._hidden_params["response_cost"] == 0.25

    binary_response.set_response_cost(None)

    assert "response_cost" not in binary_response._hidden_params


def test_responses_api_response_hidden_params_public_accessor_is_instance_scoped() -> None:
    first: Final = ResponsesAPIResponse(id="resp_first", created_at=1, output=[])
    second: Final = ResponsesAPIResponse(id="resp_second", created_at=2, output=[])

    assert first.hidden_params is first._hidden_params

    first.hidden_params["public_key"] = "visible"
    assert first._hidden_params["public_key"] == "visible"
    assert first.hidden_params is not second.hidden_params
    assert "public_key" not in second.hidden_params

    replacement: Final = {"replacement_key": "replacement_value"}
    first.hidden_params = replacement
    assert first._hidden_params is replacement
    assert first.hidden_params is replacement


def test_response_completed_event_hidden_params_public_accessor_preserves_identity() -> None:
    response: Final = ResponsesAPIResponse(id="resp_event", created_at=1, output=[])
    event: Final = ResponseCompletedEvent(type="response.completed", response=response)

    assert event.hidden_params is event._hidden_params

    replacement: Final[dict[str, object]] = {"public_key": "visible"}
    event.hidden_params = replacement
    assert event._hidden_params is replacement


def test_moderation_response_hidden_params_public_accessor_preserves_identity() -> None:
    response: Final = OpenAIModerationResponse(id="modr_test", model="moderation", results=[])

    assert response.hidden_params is response._hidden_params

    replacement: Final[dict[str, object]] = {"public_key": "visible"}
    response.hidden_params = replacement
    assert response._hidden_params is replacement




@pytest.mark.parametrize("extra_keys", ({}, {"created_by": "server"}), ids=("bridge-item", "openai-item"))
def test_rebuilding_a_dumped_responses_answer_keeps_the_tool_search_call_keys(extra_keys: dict[str, str]) -> None:
    search_call: Final = {
        "id": "tsc_1",
        "arguments": {"query": "weather"},
        "call_id": None,
        "execution": "server",
        "status": "completed",
        "type": "tool_search_call",
        **extra_keys,
    }
    answer: Final = ResponsesAPIResponse(id="resp_1", created_at=1, output=[search_call])

    rebuilt: Final = ResponsesAPIResponse(**answer.model_dump())

    assert rebuilt.model_dump()["output"] == [search_call]


@pytest.mark.parametrize(
    "tools",
    [
        pytest.param([{"type": "function", "name": "get_weather"}], id="objects"),
        pytest.param(["get_weather"], id="names"),
        pytest.param([{"type": "function", "name": "get_weather"}, None], id="object-and-null"),
    ],
)
def test_allowed_tools_tool_choice_echo_survives_every_serialization(tools: list[object]) -> None:
    choice: Final = {"type": "allowed_tools", "mode": "auto", "tools": tools}
    response: Final = ResponsesAPIResponse.model_validate(
        {
            "id": "resp_1",
            "created_at": 1741476542,
            "object": "response",
            "status": "completed",
            "output": [],
            "tool_choice": choice,
        }
    )

    assert [json.loads(response.model_dump_json())["tool_choice"] for _ in range(2)] == [choice, choice]
    assert json.loads(json.dumps(response.model_dump()))["tool_choice"] == choice
    assert copy.deepcopy(response).model_dump() == response.model_dump()


def test_allowed_tools_tool_choice_validates_when_warnings_are_errors():
    choice: Final = {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "get_weather"}]}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validated: Final = TypeAdapter(ResponsesAPIResponseToolChoice).validate_python(choice)

    assert validated == choice


def _text_delta() -> OutputTextDeltaEvent:
    return OutputTextDeltaEvent(
        type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA, item_id="msg_1", output_index=0, content_index=0, delta="hi"
    )


def test_stream_event_dict_reads_see_a_field_set_after_construction():
    event: Final = _text_delta().model_copy(update={"sequence_number": 3})

    assert event["sequence_number"] == 3
    assert event.get("sequence_number") == 3
    assert "sequence_number" in event
    assert dict(event.items())["sequence_number"] == 3
    assert event["delta"] == "hi"


def test_stream_event_dict_reads_see_an_undeclared_field_named_keys():
    assert _text_delta().model_copy(update={"keys": "value"})["keys"] == "value"


def test_stream_event_dict_reads_still_miss_absent_keys():
    event: Final = _text_delta()

    assert event.get("sequence_number", "fallback") == "fallback"
    assert "sequence_number" not in event
    with pytest.raises(KeyError):
        event["sequence_number"]


def test_unknown_openai_types_attribute_raises_attribute_error() -> None:
    from litellm.types.llms import openai as openai_types

    with pytest.raises(AttributeError, match="not_an_openai_type"):
        getattr(openai_types, "not_an_openai_type")


def test_a_reasoning_text_part_built_with_the_deprecated_reasoning_field_carries_it_as_text() -> None:
    part = ContentPartDonePartReasoningText.model_validate({"type": "reasoning_text", "reasoning": "a persimmon"})

    assert (part.model_dump(), part.reasoning) == ({"type": "reasoning_text", "text": "a persimmon"}, "a persimmon")


def test_a_reasoning_text_part_keeps_its_text_when_the_deprecated_reasoning_field_is_also_sent() -> None:
    part = ContentPartDonePartReasoningText.model_validate(
        {"type": "reasoning_text", "text": "a persimmon", "reasoning": "a quince"}
    )

    assert (part.model_dump(), part.reasoning) == ({"type": "reasoning_text", "text": "a persimmon"}, "a persimmon")


def test_writing_the_deprecated_reasoning_attribute_of_a_reasoning_text_part_rewrites_its_text() -> None:
    part = ContentPartDonePartReasoningText(type="reasoning_text", text="a persimmon")
    part.reasoning = "a quince"

    assert part.model_dump() == {"type": "reasoning_text", "text": "a quince"}
