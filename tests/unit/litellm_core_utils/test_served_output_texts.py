import json
from typing import Final

import pytest
from pydantic import TypeAdapter

from litellm.litellm_core_utils.served_output_texts import (
    SERVED_OUTPUT_TEXTS_KEY,
    ServedChoiceText,
    ServedTexts,
    overlay_served_output_texts,
    record_served_output_texts,
    served_output_texts,
    served_stream_output_texts,
    with_served_output_texts,
)
from litellm.types.llms.openai import (
    OutputTextDeltaEvent,
    ResponseAPIUsage,
    ResponseCompletedEvent,
    ResponseIncompleteEvent,
    ResponsesAPIResponse,
)
from litellm.types.utils import (
    Choices,
    Delta,
    Message,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    TextChoices,
    TextCompletionResponse,
)

RAW = "Card: 4111 1111 1111 1111"
MASKED = "Card: <CREDIT_CARD>"


def _chat_response(*texts: str) -> ModelResponse:
    return ModelResponse(
        choices=[Choices(index=i, message=Message(content=text, role="assistant")) for i, text in enumerate(texts)]
    )


def _chat_dict(*texts: str) -> dict[str, object]:
    return {
        "id": "x",
        "choices": [
            {"index": i, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
            for i, text in enumerate(texts)
        ],
    }


def _served(*contents: str | None) -> ServedTexts:
    return tuple(ServedChoiceText(content) for content in contents)


def _choice_texts(response: object) -> ServedTexts:
    texts = served_output_texts(response)
    assert texts is not None, response
    return texts


def _stream_chunk(text: str, index: int = 0) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=index, delta=Delta(content=text))])


def test_served_output_texts_reads_each_response_shape():
    assert served_output_texts(_chat_response(MASKED, "second")) == _served(MASKED, "second")
    assert served_output_texts(_chat_dict(MASKED)) == _served(MASKED)
    assert served_output_texts(
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
        }
    ) == _served("ab")
    responses_api: dict[str, object] = {
        "object": "response",
        "output": [
            {"type": "reasoning", "content": []},
            {"type": "message", "content": [{"type": "output_text", "text": MASKED}]},
        ],
    }
    logged_responses_api: Final = json.loads(json.dumps(responses_api).replace(MASKED, RAW))
    assert overlay_served_output_texts(logged_responses_api, served_output_texts(responses_api)) == responses_api
    assert served_output_texts({"data": [{"embedding": [0.1]}]}) is None
    assert served_output_texts("plain") is None


def test_served_stream_output_texts_joins_chat_chunks_and_reads_anthropic_sse():
    assert served_stream_output_texts([_stream_chunk("Card: "), _stream_chunk("<CREDIT_CARD>")]) == _served(MASKED)
    sse = (
        'event: message_start\ndata: {"type":"message_start","message":{"id":"m","type":"message","role":"assistant",'
        '"content":[],"model":"x","usage":{"input_tokens":1,"output_tokens":1}}}\n\n',
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
        f'event: content_block_delta\ndata: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"{MASKED}"}}}}\n\n',
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )
    assert served_stream_output_texts(tuple(chunk.encode() for chunk in sse)) == _served(MASKED)
    assert served_stream_output_texts([]) is None
    assert served_stream_output_texts([b"not sse"]) is None


def test_served_stream_output_texts_keeps_every_choice_index_when_chunks_carry_one_choice_each():
    chunks = [_stream_chunk("first ", 0), _stream_chunk(MASKED, 1), _stream_chunk("choice", 0)]
    assert served_stream_output_texts(chunks) == _served("first choice", MASKED)


def _text_completion_chunk(text: str | None, index: int = 0) -> TextCompletionResponse:
    return TextCompletionResponse(object="text_completion", choices=[TextChoices(index=index, text=text)])


def test_served_stream_output_texts_joins_text_completion_chunks_per_choice():
    chunks = [
        _text_completion_chunk("Card: ", 0),
        _text_completion_chunk("second", 1),
        _text_completion_chunk("<CREDIT_CARD>", 0),
        _text_completion_chunk(None, 1),
        TextCompletionResponse(object="text_completion", choices=[]),
    ]
    assert served_stream_output_texts(chunks) == _served(MASKED, "second")


def test_overlay_replaces_text_completion_choice_text_with_served_text():
    logged = {"id": "x", "object": "text_completion", "choices": [{"index": 0, "text": RAW}, {"index": 1, "text": RAW}]}
    assert overlay_served_output_texts(logged, _served(MASKED)) == {
        "id": "x",
        "object": "text_completion",
        "choices": [{"index": 0, "text": MASKED}, {"index": 1, "text": RAW}],
    }


@pytest.mark.parametrize("content", (None, "", "first"))
def test_null_choice_index_joins_choice_zero_without_changing_other_choices(content: str | None) -> None:
    chunks: Final = (
        _stream_chunk("other", 1),
        ModelResponseStream(
            choices=[StreamingChoices(index=None, delta=Delta(content=content, reasoning_content="loading"))]
        ),
        _stream_chunk(" answer"),
    )
    assert served_stream_output_texts(chunks) == _served((content or "") + " answer", "other")
    assert chunks[1].choices[0].index is None


@pytest.mark.parametrize("content, expected", ((None, None), ("", _served("")), ("answer", _served("answer"))))
def test_null_choice_index_preserves_empty_text_and_ignores_reasoning(
    content: str | None, expected: ServedTexts | None
) -> None:
    chunk: Final = ModelResponseStream(
        choices=[StreamingChoices(index=None, delta=Delta(content=content, reasoning_content="loading"))]
    )
    assert served_stream_output_texts((chunk,)) == expected


def test_blanked_output_is_served_as_empty_text_and_overlaid():
    assert served_output_texts(_chat_response("")) == _served("")
    assert served_output_texts(
        {"type": "message", "role": "assistant", "content": [{"type": "text", "text": ""}]}
    ) == _served("")
    assert served_stream_output_texts([_stream_chunk("")]) == _served("")
    assert _choice_texts(overlay_served_output_texts(_chat_dict(RAW), _served(""))) == _served("")


def test_overlay_replaces_logged_choice_text_with_served_text():
    logged = _chat_dict(RAW, RAW)
    overlaid = overlay_served_output_texts(logged, _served(MASKED))
    assert _choice_texts(overlaid) == _served(MASKED, RAW)
    assert isinstance(overlaid, dict)
    assert overlaid["id"] == "x"
    assert _choice_texts(logged) == _served(RAW, RAW)


RAW_TOKEN_IDS: Final = [7, 8, 9]
RAW_LOGPROBS: Final = {"content": [{"token": RAW, "logprob": -0.1, "bytes": None, "top_logprobs": []}]}


def _choice_token_ids(choice: dict[str, object]) -> tuple[object, object, object]:
    message: Final = choice.get("message")
    message_fields: Final = message.get("provider_specific_fields") if isinstance(message, dict) else None
    choice_fields: Final = choice.get("provider_specific_fields")
    return (
        choice.get("token_ids"),
        choice_fields.get("token_ids") if isinstance(choice_fields, dict) else None,
        message_fields.get("token_ids") if isinstance(message_fields, dict) else None,
    )


@pytest.mark.parametrize(
    "logged_choice",
    (
        {
            "index": 0,
            "provider_specific_fields": {"token_ids": RAW_TOKEN_IDS},
            "message": {"content": RAW},
            "logprobs": RAW_LOGPROBS,
        },
        {
            "index": 0,
            "message": {"content": RAW, "provider_specific_fields": {"token_ids": RAW_TOKEN_IDS}},
            "logprobs": RAW_LOGPROBS,
        },
        {"index": 0, "text": RAW, "token_ids": RAW_TOKEN_IDS, "logprobs": RAW_LOGPROBS},
    ),
    ids=("chat-choice-fields", "chat-message-fields", "text-completion"),
)
@pytest.mark.parametrize(
    ("served", "keeps_token_data"),
    ((MASKED, False), (RAW, True), (f"{RAW} (verified)", True), (f"Note: {RAW}", False)),
    ids=("rewritten", "unchanged", "appended", "prepended"),
)
def test_overlay_drops_logged_token_data_only_when_it_rewrites_the_choice_text(
    logged_choice: dict[str, object], served: str, keeps_token_data: bool
) -> None:
    overlaid: Final = overlay_served_output_texts({"id": "x", "choices": [logged_choice]}, _served(served))
    assert isinstance(overlaid, dict)
    choices: Final = overlaid["choices"]
    assert isinstance(choices, list)
    assert (RAW_TOKEN_IDS in _choice_token_ids(choices[0])) is keeps_token_data
    assert (choices[0].get("logprobs") == RAW_LOGPROBS) is keeps_token_data


def test_overlay_leaves_unreadable_inputs_untouched():
    logged = _chat_dict(RAW)
    assert overlay_served_output_texts(logged, None) is logged
    assert overlay_served_output_texts(logged, "not a tuple") is logged
    assert overlay_served_output_texts(logged, (MASKED,)) is logged
    assert overlay_served_output_texts(logged, _served(None)) == logged
    assert overlay_served_output_texts("text", _served(MASKED)) == "text"
    assert overlay_served_output_texts({"data": []}, _served(MASKED)) == {"data": []}


def test_record_served_output_texts_only_writes_readable_texts():
    details: dict[str, object] = {}
    record_served_output_texts(details, None)
    assert SERVED_OUTPUT_TEXTS_KEY not in details
    record_served_output_texts(details, _served(MASKED))
    assert details[SERVED_OUTPUT_TEXTS_KEY] == _served(MASKED)


def _refusal_chunk(refusal: str, index: int = 0) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=index, delta=Delta(content=None, refusal=refusal))])


def test_a_served_refusal_stream_overwrites_the_logged_refusal_and_drops_its_token_data():
    served: Final = served_stream_output_texts([_refusal_chunk("I can't "), _refusal_chunk(MASKED)])
    assert served == (ServedChoiceText(None, f"I can't {MASKED}"),)
    logged: Final = {
        "id": "x",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": None, "refusal": f"I can't {RAW}"},
                "logprobs": RAW_LOGPROBS,
            }
        ],
    }
    overlaid: Final = overlay_served_output_texts(logged, served)
    assert isinstance(overlaid, dict)
    choices: Final = overlaid["choices"]
    assert isinstance(choices, list)
    assert choices[0]["message"] == {"role": "assistant", "content": None, "refusal": f"I can't {MASKED}"}
    assert choices[0]["logprobs"] is None


def test_a_served_refusal_keeps_its_place_beside_the_served_content_of_each_choice():
    response: Final = ModelResponse(
        choices=[
            Choices(index=0, message=Message(content=None, refusal=MASKED, role="assistant")),
            Choices(index=1, message=Message(content="second", role="assistant")),
        ]
    )
    assert served_output_texts(response) == (ServedChoiceText(None, MASKED), ServedChoiceText("second"))
    assert served_stream_output_texts([_refusal_chunk(MASKED), _stream_chunk("second", 1)]) == (
        ServedChoiceText(None, MASKED),
        ServedChoiceText("second"),
    )


def test_an_unchanged_refusal_beside_empty_served_content_leaves_the_logged_choice_alone():
    logged: Final = {
        "id": "x",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": None, "refusal": RAW},
                "logprobs": RAW_LOGPROBS,
            }
        ],
    }
    assert overlay_served_output_texts(logged, (ServedChoiceText("", RAW),)) == logged


def test_a_served_anthropic_refusal_stream_fills_the_logged_content_without_adding_a_refusal():
    refusal = "I'm sorry, but I can't help with that."
    sse = (
        'event: message_start\ndata: {"type":"message_start","message":{"id":"m","type":"message","role":"assistant",'
        '"content":[],"model":"x","usage":{"input_tokens":1,"output_tokens":1}}}\n\n',
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
        f'event: content_block_delta\ndata: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"{refusal}"}}}}\n\n',
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":'
        f'{{"type":"refusal","explanation":"{refusal}"}}}},"usage":{{"output_tokens":9}}}}\n\n',
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )
    logged: Final = {
        "id": "x",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "", "refusal": None}}],
    }

    overlaid: Final = overlay_served_output_texts(
        logged, served_stream_output_texts(tuple(chunk.encode() for chunk in sse))
    )

    assert isinstance(overlaid, dict)
    assert overlaid["choices"][0]["message"] == {"role": "assistant", "content": refusal, "refusal": None}


def test_an_embedding_response_serves_no_output_text() -> None:
    from litellm.types.utils import EmbeddingResponse

    response: Final = EmbeddingResponse(model="text-embedding-3-small", data=[{"index": 0, "embedding": [0.5]}])

    assert served_output_texts(response) is None


_TEXT_ITEM_ID: Final = "msg-1"
_CALL_ITEM_ID: Final = "fc-1"


def _responses_reply(
    text: str,
    city: str,
    *,
    response_id: str = "resp-1",
    input_tokens: int = 12,
    logprobs: tuple[dict[str, object], ...] = (),
) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id=response_id,
        created_at=1,
        object="response",
        status="completed",
        model="gpt-6.3-astra",
        output=[
            {
                "type": "message",
                "id": _TEXT_ITEM_ID,
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": list(logprobs)}],
            },
            {
                "type": "function_call",
                "id": _CALL_ITEM_ID,
                "call_id": "call-1",
                "name": "get_weather",
                "arguments": json.dumps({"city": city}),
                "status": "completed",
            },
        ],
        usage=ResponseAPIUsage(input_tokens=input_tokens, output_tokens=9, total_tokens=input_tokens + 9),
    )


def _served_reply_stream(reply: ResponsesAPIResponse) -> tuple[object, ...]:
    return (
        OutputTextDeltaEvent(
            type="response.output_text.delta", item_id=_TEXT_ITEM_ID, output_index=0, content_index=0, delta="Card"
        ),
        ResponseCompletedEvent(type="response.completed", response=reply),
    )


def _output_texts(response: object) -> tuple[object, ...]:
    reply: Final = TypeAdapter(dict[str, object]).validate_python(
        response.model_dump() if isinstance(response, ResponsesAPIResponse) else response
    )
    items: Final = TypeAdapter(list[dict[str, object]]).validate_python(reply["output"])
    return tuple(_item_text(item) for item in items)


def _item_text(item: dict[str, object]) -> object:
    if item["type"] != "message":
        return item.get("arguments")
    parts: Final = TypeAdapter(list[dict[str, object]]).validate_python(item["content"])
    return parts[0]["text"]


def test_a_served_responses_stream_overwrites_the_text_and_arguments_of_each_logged_item_it_matches():
    served: Final = served_stream_output_texts(_served_reply_stream(_responses_reply(MASKED, "<CITY>")))
    logged: Final = _responses_reply(RAW, "Paris", response_id="resp-provider", input_tokens=40)

    overlaid: Final = with_served_output_texts(logged, served)
    overlaid_dict: Final = overlay_served_output_texts(logged.model_dump(), served)

    served_texts: Final = (MASKED, json.dumps({"city": "<CITY>"}))
    assert _output_texts(overlaid) == served_texts
    assert _output_texts(overlaid_dict) == served_texts
    assert overlaid.id == "resp-provider" and overlaid.usage == logged.usage
    assert isinstance(overlaid_dict, dict) and overlaid_dict["usage"] == logged.model_dump()["usage"]
    assert _output_texts(logged) == (RAW, json.dumps({"city": "Paris"}))


@pytest.mark.parametrize("field, served_value", [("id", "msg-other"), ("type", "reasoning")])
def test_a_served_responses_item_with_another_type_or_id_leaves_the_logged_item_alone(
    field: str, served_value: str
) -> None:
    served_reply: Final = _responses_reply(MASKED, "<CITY>")
    mismatched: Final = served_reply.model_copy(
        update={"output": [{**served_reply.model_dump()["output"][0], field: served_value}]}
    )
    logged: Final = _responses_reply(RAW, "Paris")
    served: Final = served_stream_output_texts(_served_reply_stream(mismatched))

    assert with_served_output_texts(logged, served) is logged
    assert _output_texts(overlay_served_output_texts(logged.model_dump(), served)) == _output_texts(logged)


def test_a_served_responses_stream_fills_the_text_and_refusal_of_a_chat_shaped_log():
    served_reply: Final = ResponsesAPIResponse(
        id="resp-1",
        created_at=1,
        object="response",
        status="completed",
        output=[
            {"type": "reasoning", "id": "rs-1", "summary": []},
            {
                "type": "message",
                "id": _TEXT_ITEM_ID,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": MASKED, "annotations": []},
                    {"type": "refusal", "refusal": "No <CITY>."},
                ],
            },
        ],
    )
    served: Final = served_stream_output_texts(_served_reply_stream(served_reply))
    logged: Final = ModelResponse(
        choices=[Choices(index=0, message=Message(content=RAW, refusal="No Paris.", role="assistant"))]
    )

    overlaid: Final = with_served_output_texts(logged, served)
    overlaid_dict: Final = overlay_served_output_texts(_chat_dict(RAW), served)

    assert (overlaid.choices[0].message.content, overlaid.choices[0].message.refusal) == (MASKED, "No <CITY>.")
    assert served_output_texts(overlaid_dict) == _served(MASKED)


@pytest.mark.parametrize(
    "terminal",
    [
        ResponseCompletedEvent(type="response.completed", response=_responses_reply(RAW, "Paris")),
        ResponseIncompleteEvent(type="response.incomplete", response=_responses_reply(MASKED, "<CITY>")),
    ],
)
def test_a_responses_stream_is_served_as_its_last_terminal_event(terminal: object) -> None:
    final_reply: Final = _responses_reply(MASKED, "<CITY>")
    chunks: Final = (terminal, *_served_reply_stream(final_reply))

    served: Final = served_stream_output_texts(chunks)

    assert _output_texts(with_served_output_texts(_responses_reply(RAW, "Paris"), served)) == _output_texts(final_reply)
    assert served_stream_output_texts(chunks[1:2]) is None


def test_a_served_responses_item_is_found_by_its_id_when_the_served_output_adds_or_reorders_items():
    served_reply: Final = _responses_reply(MASKED, "<CITY>")
    served_items: Final = served_reply.model_dump()["output"]
    shifted: Final = served_reply.model_copy(
        update={"output": [{"type": "mcp_list_tools", "id": "mcpl-1", "server_label": "s", "tools": []}, *reversed(served_items)]}
    )
    logged: Final = _responses_reply(RAW, "Paris")
    served: Final = served_stream_output_texts(_served_reply_stream(shifted))

    served_texts: Final = (MASKED, json.dumps({"city": "<CITY>"}))
    assert _output_texts(with_served_output_texts(logged, served)) == served_texts
    assert _output_texts(overlay_served_output_texts(logged.model_dump(), served)) == served_texts


def test_a_responses_terminal_event_takes_the_served_output():
    served: Final = served_stream_output_texts(_served_reply_stream(_responses_reply(MASKED, "<CITY>")))
    logged: Final = ResponseCompletedEvent(type="response.completed", response=_responses_reply(RAW, "Paris"))

    overlaid: Final = with_served_output_texts(logged, served)

    assert _output_texts(overlaid.response) == (MASKED, json.dumps({"city": "<CITY>"}))
    assert _output_texts(logged.response) == (RAW, json.dumps({"city": "Paris"}))


def _text_logprobs(response: object) -> object:
    reply: Final = TypeAdapter(dict[str, object]).validate_python(
        response.model_dump() if isinstance(response, ResponsesAPIResponse) else response
    )
    items: Final = TypeAdapter(list[dict[str, object]]).validate_python(reply["output"])
    parts: Final = TypeAdapter(list[dict[str, object]]).validate_python(items[0]["content"])
    return parts[0].get("logprobs")


RAW_TEXT_LOGPROBS: Final = ({"token": "Paris", "logprob": -0.1, "bytes": [80, 97, 114, 105, 115], "top_logprobs": []},)


def test_a_served_responses_item_the_guardrail_rewrote_drops_the_logprobs_that_spell_the_provider_text():
    served: Final = served_stream_output_texts(
        _served_reply_stream(_responses_reply(MASKED, "<CITY>", logprobs=RAW_TEXT_LOGPROBS))
    )
    logged: Final = _responses_reply(RAW, "Paris", logprobs=RAW_TEXT_LOGPROBS)

    overlaid: Final = with_served_output_texts(logged, served)
    overlaid_dict: Final = overlay_served_output_texts(logged.model_dump(), served)

    assert _output_texts(overlaid)[0] == MASKED and _text_logprobs(overlaid) == []
    assert _output_texts(overlaid_dict)[0] == MASKED and _text_logprobs(overlaid_dict) == []


def test_a_served_responses_item_the_guardrail_left_alone_keeps_its_logprobs():
    unchanged: Final = _responses_reply(RAW, "Paris", logprobs=RAW_TEXT_LOGPROBS)
    served: Final = served_stream_output_texts(_served_reply_stream(unchanged))
    logged: Final = _responses_reply(RAW, "Paris", logprobs=RAW_TEXT_LOGPROBS)

    assert _text_logprobs(with_served_output_texts(logged, served)) == list(RAW_TEXT_LOGPROBS)
    assert _text_logprobs(overlay_served_output_texts(logged.model_dump(), served)) == list(RAW_TEXT_LOGPROBS)


def _bridged_chat_log(text: str, city: str, call_id: str = "call-1") -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                finish_reason="tool_calls",
                message=Message(
                    content=text,
                    role="assistant",
                    tool_calls=[
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": json.dumps({"city": city})},
                        }
                    ],
                ),
            )
        ]
    )


def _logged_call_arguments(response: object) -> tuple[object, ...]:
    reply: Final = TypeAdapter(dict[str, object]).validate_python(
        response.model_dump() if isinstance(response, ModelResponse) else response
    )
    choices: Final = TypeAdapter(list[dict[str, object]]).validate_python(reply["choices"])
    message: Final = TypeAdapter(dict[str, object]).validate_python(choices[0]["message"])
    calls: Final = TypeAdapter(list[dict[str, object]]).validate_python(message["tool_calls"])
    functions: Final = TypeAdapter(list[dict[str, object]]).validate_python([call["function"] for call in calls])
    return tuple(function["arguments"] for function in functions)


def test_a_served_responses_function_call_overwrites_the_arguments_of_the_chat_tool_call_with_its_call_id():
    served: Final = served_stream_output_texts(_served_reply_stream(_responses_reply(MASKED, "<CITY>")))
    logged: Final = _bridged_chat_log(RAW, "Paris")

    overlaid: Final = with_served_output_texts(logged, served)
    overlaid_dict: Final = overlay_served_output_texts(logged.model_dump(), served)

    masked_arguments: Final = (json.dumps({"city": "<CITY>"}),)
    assert _logged_call_arguments(overlaid) == masked_arguments
    assert _logged_call_arguments(overlaid_dict) == masked_arguments
    assert overlaid.choices[0].message.content == MASKED
    assert overlaid.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert _logged_call_arguments(logged) == (json.dumps({"city": "Paris"}),)


def test_a_served_responses_function_call_with_another_call_id_leaves_the_chat_tool_call_alone():
    served: Final = served_stream_output_texts(_served_reply_stream(_responses_reply(RAW, "<CITY>")))
    logged: Final = _bridged_chat_log(RAW, "Paris", call_id="call-other")

    assert _logged_call_arguments(with_served_output_texts(logged, served)) == (json.dumps({"city": "Paris"}),)
    assert _logged_call_arguments(overlay_served_output_texts(logged.model_dump(), served)) == (
        json.dumps({"city": "Paris"}),
    )


def test_a_served_responses_tool_call_without_text_still_overwrites_the_chat_tool_call_arguments():
    served_reply: Final = _responses_reply(MASKED, "<CITY>")
    tool_only: Final = served_reply.model_copy(update={"output": [served_reply.model_dump()["output"][1]]})
    served: Final = served_stream_output_texts(_served_reply_stream(tool_only))
    logged: Final = _bridged_chat_log("", "Paris")

    assert _logged_call_arguments(with_served_output_texts(logged, served)) == (json.dumps({"city": "<CITY>"}),)


def _served_custom_tool_reply(served_input: str) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp-1",
        created_at=1,
        object="response",
        status="completed",
        output=[
            {
                "type": "custom_tool_call",
                "id": "ctc-1",
                "call_id": "call-1",
                "name": "apply_patch",
                "input": served_input,
                "status": "completed",
            }
        ],
    )


def _bridged_custom_tool_log(arguments: str) -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                finish_reason="tool_calls",
                message=Message(
                    content=None,
                    role="assistant",
                    tool_calls=[
                        {"id": "call-1", "type": "function", "function": {"name": "apply_patch", "arguments": arguments}}
                    ],
                ),
            )
        ]
    )


@pytest.mark.parametrize(
    "logged_arguments, expected",
    [
        (json.dumps({"content": "move to Paris"}), json.dumps({"content": "move to <CITY>"})),
        ("move to Paris", "move to <CITY>"),
    ],
)
def test_a_served_custom_tool_input_overwrites_the_bridged_chat_tool_call_in_its_wrapper(
    logged_arguments: str, expected: str
) -> None:
    served: Final = served_stream_output_texts(_served_reply_stream(_served_custom_tool_reply("move to <CITY>")))
    logged: Final = _bridged_custom_tool_log(logged_arguments)

    assert _logged_call_arguments(with_served_output_texts(logged, served)) == (expected,)
    assert _logged_call_arguments(overlay_served_output_texts(logged.model_dump(), served)) == (expected,)


@pytest.mark.parametrize(
    "logged_arguments, served_input, expected",
    [
        ('{"note": "x", "content": "Zürich"}', "Zürich", '{"note": "x", "content": "Zürich"}'),
        ('{"note": "Zürich", "content": "move to Paris"}', "move to <CITY>", '{"note": "Zürich", "content": "move to <CITY>"}'),
    ],
)
def test_a_bridged_custom_tool_call_keeps_the_logged_key_order_and_characters(
    logged_arguments: str, served_input: str, expected: str
) -> None:
    served: Final = served_stream_output_texts(_served_reply_stream(_served_custom_tool_reply(served_input)))
    logged: Final = _bridged_custom_tool_log(logged_arguments)

    assert _logged_call_arguments(with_served_output_texts(logged, served)) == (expected,)
    assert _logged_call_arguments(overlay_served_output_texts(logged.model_dump(), served)) == (expected,)


def _served_thinking_reply(thinking: str, signature: str) -> ResponsesAPIResponse:
    return _served_thinking_blocks_reply(((thinking, signature),))


def _served_thinking_blocks_reply(blocks: tuple[tuple[str, str], ...]) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp-1",
        created_at=1,
        object="response",
        status="completed",
        output=[
            {
                "type": "reasoning",
                "id": "rs-1",
                "summary": [],
                "encrypted_content": json.dumps(
                    [{"type": "thinking", "thinking": thinking, "signature": signature} for thinking, signature in blocks]
                ),
            },
            {
                "type": "message",
                "id": "msg-1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": MASKED, "annotations": []}],
            },
        ],
    )


def _bridged_thinking_log(thinking: str) -> ModelResponse:
    return _bridged_thinking_blocks_log(((thinking, "sig-1"),))


def _bridged_thinking_blocks_log(blocks: tuple[tuple[str, str], ...]) -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(
                    content=RAW,
                    role="assistant",
                    reasoning_content="".join(thinking for thinking, _ in blocks),
                    thinking_blocks=[
                        {"type": "thinking", "thinking": thinking, "signature": signature}
                        for thinking, signature in blocks
                    ],
                ),
            )
        ]
    )


def _logged_thinking(response: object) -> tuple[object, tuple[object, ...]]:
    reply: Final = TypeAdapter(dict[str, object]).validate_python(
        response.model_dump() if isinstance(response, ModelResponse) else response
    )
    choices: Final = TypeAdapter(list[dict[str, object]]).validate_python(reply["choices"])
    message: Final = TypeAdapter(dict[str, object]).validate_python(choices[0]["message"])
    blocks: Final = TypeAdapter(list[dict[str, object]]).validate_python(message["thinking_blocks"])
    return message["reasoning_content"], tuple(block["thinking"] for block in blocks)


def test_a_served_thinking_block_overwrites_the_bridged_chat_reasoning_with_its_signature():
    served: Final = served_stream_output_texts(_served_reply_stream(_served_thinking_reply("They mean <CITY>.", "sig-1")))
    logged: Final = _bridged_thinking_log("They mean Paris.")

    expected: Final = ("They mean <CITY>.", ("They mean <CITY>.",))
    assert _logged_thinking(with_served_output_texts(logged, served)) == expected
    assert _logged_thinking(overlay_served_output_texts(logged.model_dump(), served)) == expected


def test_a_served_thinking_block_with_another_signature_leaves_the_bridged_chat_reasoning_alone():
    served: Final = served_stream_output_texts(_served_reply_stream(_served_thinking_reply("They mean <CITY>.", "sig-2")))
    logged: Final = _bridged_thinking_log("They mean Paris.")

    expected: Final = ("They mean Paris.", ("They mean Paris.",))
    assert _logged_thinking(with_served_output_texts(logged, served)) == expected
    assert _logged_thinking(overlay_served_output_texts(logged.model_dump(), served)) == expected


@pytest.mark.parametrize(
    ("logged_blocks", "served_blocks", "expected_reasoning"),
    [
        (
            (("Paris", "sig-1"), ("Paris and Berlin", "sig-2")),
            (("<CITY>", "sig-1"), ("<CITY> and <CITY>", "sig-2")),
            "<CITY><CITY> and <CITY>",
        ),
        (
            (("Paris and Berlin", "sig-1"), ("Paris", "sig-2")),
            (("Paris and Berlin", "sig-1"), ("<CITY>", "sig-2")),
            "Paris and Berlin<CITY>",
        ),
    ],
)
def test_bridged_chat_reasoning_takes_each_served_thinking_block_in_place_when_block_texts_overlap(
    logged_blocks: tuple[tuple[str, str], ...],
    served_blocks: tuple[tuple[str, str], ...],
    expected_reasoning: str,
) -> None:
    served: Final = served_stream_output_texts(_served_reply_stream(_served_thinking_blocks_reply(served_blocks)))
    logged: Final = _bridged_thinking_blocks_log(logged_blocks)

    expected: Final = (expected_reasoning, tuple(thinking for thinking, _ in served_blocks))
    assert _logged_thinking(with_served_output_texts(logged, served)) == expected
    assert _logged_thinking(overlay_served_output_texts(logged.model_dump(), served)) == expected


def _web_search_action(query: str) -> dict[str, object]:
    return {
        "type": "search",
        "query": query,
        "queries": [query],
        "sources": [{"type": "url", "url": "https://example.com/paris"}],
    }


def _served_web_search_reply(query: str, text: str) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp-1",
        created_at=1,
        object="response",
        status="completed",
        output=[
            {
                "type": "web_search_call",
                "id": "ws_srvtoolu_1",
                "status": "completed",
                "action": _web_search_action(query),
            },
            {
                "type": "message",
                "id": "msg-1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            },
        ],
    )


def _bridged_web_search_log(arguments: str, query: str, citations: object = None) -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(
                    content=RAW,
                    role="assistant",
                    provider_specific_fields={
                        "server_tool_calls": [
                            {
                                "id": "srvtoolu_1",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": arguments},
                                "index": 0,
                                "tool_calls_before": 0,
                            }
                        ],
                        "web_search_calls": {
                            "srvtoolu_1": {
                                "id": "ws_srvtoolu_1",
                                "type": "web_search_call",
                                "status": "completed",
                                "action": _web_search_action(query),
                            }
                        },
                        **({"citations": citations} if citations is not None else {}),
                    },
                ),
            )
        ]
    )


def _logged_provider_fields(response: object) -> dict[str, object]:
    reply: Final = TypeAdapter(dict[str, object]).validate_python(
        response.model_dump() if isinstance(response, ModelResponse) else response
    )
    choices: Final = TypeAdapter(list[dict[str, object]]).validate_python(reply["choices"])
    message: Final = TypeAdapter(dict[str, object]).validate_python(choices[0]["message"])
    return TypeAdapter(dict[str, object]).validate_python(message["provider_specific_fields"])


def _logged_web_search(response: object) -> tuple[object, object]:
    fields: Final = _logged_provider_fields(response)
    server_tool_calls: Final = TypeAdapter(list[object]).validate_python(fields["server_tool_calls"])
    web_search_calls: Final = TypeAdapter(dict[str, dict[str, object]]).validate_python(fields["web_search_calls"])
    return server_tool_calls[0], web_search_calls["srvtoolu_1"]["action"]


def test_a_served_web_search_query_overwrites_both_logged_copies_of_the_bridged_search():
    served: Final = served_stream_output_texts(
        _served_reply_stream(_served_web_search_reply("<CITY> population", MASKED))
    )
    logged: Final = _bridged_web_search_log('{"query": "Paris population"}', "Paris population")

    expected: Final = (
        {
            "id": "srvtoolu_1",
            "type": "function",
            "function": {"name": "web_search", "arguments": '{"query": "<CITY> population"}'},
            "index": 0,
            "tool_calls_before": 0,
        },
        _web_search_action("<CITY> population"),
    )
    assert _logged_web_search(with_served_output_texts(logged, served)) == expected
    assert _logged_web_search(overlay_served_output_texts(logged.model_dump(), served)) == expected


def test_a_web_search_query_the_guardrail_left_alone_keeps_the_logged_arguments_string():
    served: Final = served_stream_output_texts(
        _served_reply_stream(_served_web_search_reply("Zürich population", MASKED))
    )
    logged: Final = _bridged_web_search_log('{"query":"Zürich population"}', "Zürich population")

    expected: Final = _logged_web_search(logged)
    assert _logged_web_search(with_served_output_texts(logged, served)) == expected
    assert _logged_web_search(overlay_served_output_texts(logged.model_dump(), served)) == expected


def _citation(supported_text: str) -> dict[str, object]:
    return {
        "type": "web_search_result_location",
        "url": "https://example.com/paris",
        "title": "Paris",
        "supported_text": supported_text,
    }


CITATION_WITHOUT_ANSWER_TEXT: Final = {
    "type": "web_search_result_location",
    "url": "https://example.com/paris",
    "title": "Paris",
}


@pytest.mark.parametrize(
    ("served_text", "supported_text", "expected_citation"),
    [
        (MASKED, RAW, CITATION_WITHOUT_ANSWER_TEXT),
        (MASKED, "Card:", _citation("Card:")),
        (RAW, RAW, _citation(RAW)),
    ],
)
def test_a_bridged_citation_keeps_its_copy_of_the_answer_only_while_the_served_answer_contains_it(
    served_text: str, supported_text: str, expected_citation: dict[str, object]
) -> None:
    served: Final = served_stream_output_texts(
        _served_reply_stream(_served_web_search_reply("Paris population", served_text))
    )
    logged: Final = _bridged_web_search_log(
        '{"query": "Paris population"}', "Paris population", [[_citation(supported_text)]]
    )

    for overlaid in (
        with_served_output_texts(logged, served),
        overlay_served_output_texts(logged.model_dump(), served),
    ):
        assert _logged_provider_fields(overlaid)["citations"] == [[expected_citation]]


PLAIN_QUERY = "Paris population"
MASKED_QUERY = "[KEYWORD_REDACTED] population"


def _grounding_metadata(query: str) -> list[dict[str, object]]:
    return [
        {
            "webSearchQueries": [query],
            "searchEntryPoint": {"renderedContent": f"<div>{query}</div>"},
            "groundingSupports": [
                {"segment": {"startIndex": 0, "endIndex": len(RAW), "text": RAW}, "groundingChunkIndices": [0]}
            ],
            "groundingChunks": [{"web": {"uri": "https://example.com/paris", "title": "example.com"}}],
        }
    ]


def _served_grounding(*, query: str, keeps_entry_point: bool, keeps_segment_text: bool) -> list[dict[str, object]]:
    segment: Final = {"startIndex": 0, "endIndex": len(RAW), **({"text": RAW} if keeps_segment_text else {})}
    return [
        {
            "webSearchQueries": [query],
            **({"searchEntryPoint": {"renderedContent": f"<div>{query}</div>"}} if keeps_entry_point else {}),
            "groundingSupports": [{"segment": segment, "groundingChunkIndices": [0]}],
            "groundingChunks": [{"web": {"uri": "https://example.com/paris", "title": "example.com"}}],
        }
    ]


def _server_side_search_invocation(query: str) -> dict[str, object]:
    return {
        "tool_type": "GOOGLE_SEARCH_WEB",
        "id": "call_1",
        "args": {"queries": [query]},
        "thought_signature": "sig-1",
        "response": {"search_suggestions": f"<div>{query}</div>"},
    }


def _bridged_gemini_search_log(content: str = RAW) -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(
                    content=content,
                    role="assistant",
                    provider_specific_fields={
                        "web_search_calls": [
                            {
                                "id": "ws_srvtoolu_1",
                                "type": "web_search_call",
                                "status": "completed",
                                "action": _web_search_action(PLAIN_QUERY),
                            }
                        ],
                        "server_side_tool_invocations": [_server_side_search_invocation(PLAIN_QUERY)],
                    },
                ),
            )
        ],
        vertex_ai_grounding_metadata=_grounding_metadata(PLAIN_QUERY),
    )


def _logged_grounding(response: object) -> object:
    reply: Final = TypeAdapter(dict[str, object]).validate_python(
        response.model_dump() if isinstance(response, ModelResponse) else response
    )
    return reply["vertex_ai_grounding_metadata"]


@pytest.mark.parametrize(
    ("served_query", "served_text", "expected_grounding"),
    [
        (PLAIN_QUERY, RAW, _grounding_metadata(PLAIN_QUERY)),
        (PLAIN_QUERY, MASKED, _served_grounding(query=PLAIN_QUERY, keeps_entry_point=True, keeps_segment_text=False)),
        (MASKED_QUERY, RAW, _served_grounding(query=MASKED_QUERY, keeps_entry_point=False, keeps_segment_text=True)),
        (
            MASKED_QUERY,
            MASKED,
            _served_grounding(query=MASKED_QUERY, keeps_entry_point=False, keeps_segment_text=False),
        ),
    ],
)
def test_each_grounding_copy_of_a_bridged_gemini_reply_follows_the_served_query_and_answer(
    served_query: str, served_text: str, expected_grounding: list[dict[str, object]]
) -> None:
    served: Final = served_stream_output_texts(
        _served_reply_stream(_served_web_search_reply(served_query, served_text))
    )
    logged: Final = _bridged_gemini_search_log()

    assert _logged_grounding(with_served_output_texts(logged, served)) == expected_grounding
    assert _logged_grounding(overlay_served_output_texts(logged.model_dump(), served)) == expected_grounding


@pytest.mark.parametrize(("logged_content", "served_content"), [(RAW, MASKED), (RAW + RAW[-8:], RAW)])
def test_a_chat_reply_logs_the_grounding_and_citations_the_client_got_as_they_came(
    logged_content: str, served_content: str
) -> None:
    gemini_log: Final = _bridged_gemini_search_log(content=logged_content)
    claude_log: Final = _bridged_web_search_log('{"query": "Paris population"}', "Paris population", [[_citation(RAW)]])
    served: Final = (ServedChoiceText(served_content),)

    for overlaid in (
        with_served_output_texts(gemini_log, served),
        overlay_served_output_texts(gemini_log.model_dump(), served),
    ):
        assert _logged_message(overlaid)["content"] == served_content
        assert _logged_grounding(overlaid) == _grounding_metadata(PLAIN_QUERY)
    for overlaid in (
        with_served_output_texts(claude_log, served),
        overlay_served_output_texts(claude_log.model_dump(), served),
    ):
        assert _logged_message(overlaid)["content"] == served_content
        assert _logged_provider_fields(overlaid)["citations"] == [[_citation(RAW)]]


@pytest.mark.parametrize(
    ("served_query", "expected_invocation"),
    [
        (
            MASKED_QUERY,
            {**_server_side_search_invocation(MASKED_QUERY), "response": {}},
        ),
        (PLAIN_QUERY, _server_side_search_invocation(PLAIN_QUERY)),
    ],
)
def test_a_gemini_server_side_search_logs_the_served_queries_and_drops_its_suggestions_only_when_they_changed(
    served_query: str, expected_invocation: dict[str, object]
) -> None:
    served: Final = served_stream_output_texts(_served_reply_stream(_served_web_search_reply(served_query, MASKED)))
    logged: Final = _bridged_gemini_search_log()

    for served_reply in (with_served_output_texts(logged, served), overlay_served_output_texts(logged.model_dump(), served)):
        invocations = TypeAdapter(list[object]).validate_python(
            _logged_provider_fields(served_reply)["server_side_tool_invocations"]
        )
        assert invocations == [expected_invocation]


def _served_reasoning_text_reply(reasoning: str) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp-1",
        created_at=1,
        object="response",
        status="completed",
        output=[
            {
                "type": "reasoning",
                "id": "rs-1",
                "summary": [],
                "content": [{"type": "output_text", "text": reasoning, "annotations": []}],
            },
            {
                "type": "message",
                "id": "msg-1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": MASKED, "annotations": []}],
            },
        ],
    )


def _bridged_unsigned_thinking_log(blocks: tuple[str, ...]) -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(
                    content=RAW,
                    role="assistant",
                    reasoning_content="".join(blocks) if blocks else "The capital is Paris.",
                    thinking_blocks=[{"type": "thinking", "thinking": block} for block in blocks] or None,
                ),
            )
        ]
    )


def _logged_message(response: object) -> dict[str, object]:
    reply: Final = TypeAdapter(dict[str, object]).validate_python(
        response.model_dump() if isinstance(response, ModelResponse) else response
    )
    choices: Final = TypeAdapter(list[dict[str, object]]).validate_python(reply["choices"])
    return TypeAdapter(dict[str, object]).validate_python(choices[0]["message"])


@pytest.mark.parametrize(
    ("logged_blocks", "served_reasoning", "expected_blocks"),
    [
        (
            ("The capital is Paris. ", "Paris it is."),
            "The capital is [KEYWORD_REDACTED]. [KEYWORD_REDACTED] it is.",
            [{"type": "thinking", "thinking": "The capital is [KEYWORD_REDACTED]. [KEYWORD_REDACTED] it is."}],
        ),
        ((), "The capital is [KEYWORD_REDACTED].", None),
        (
            ("The capital is Paris. ", "Paris it is."),
            "The capital is Paris. Paris it is.",
            [{"type": "thinking", "thinking": "The capital is Paris. "}, {"type": "thinking", "thinking": "Paris it is."}],
        ),
    ],
)
def test_bridged_reasoning_without_signed_blocks_logs_the_served_reasoning_text(
    logged_blocks: tuple[str, ...], served_reasoning: str, expected_blocks: list[dict[str, object]] | None
) -> None:
    served: Final = served_stream_output_texts(_served_reply_stream(_served_reasoning_text_reply(served_reasoning)))
    logged: Final = _bridged_unsigned_thinking_log(logged_blocks)

    for served_reply in (with_served_output_texts(logged, served), overlay_served_output_texts(logged.model_dump(), served)):
        message = _logged_message(served_reply)
        assert message["reasoning_content"] == served_reasoning
        assert message.get("thinking_blocks") == expected_blocks
