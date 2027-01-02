from typing import Final

import pytest

from litellm.litellm_core_utils.served_output_texts import (
    SERVED_OUTPUT_TEXTS_KEY,
    ServedChoiceText,
    ServedTexts,
    overlay_served_output_texts,
    record_served_output_texts,
    served_output_texts,
    served_stream_output_texts,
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


def _served_stream(*contents: str | None) -> ServedTexts:
    return tuple(ServedChoiceText(content, tool_calls=()) for content in contents)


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
    assert served_output_texts(responses_api) == _served(MASKED)
    assert served_output_texts({"data": [{"embedding": [0.1]}]}) is None
    assert served_output_texts("plain") is None


def test_served_stream_output_texts_joins_chat_chunks_and_reads_anthropic_sse():
    assert served_stream_output_texts([_stream_chunk("Card: "), _stream_chunk("<CREDIT_CARD>")]) == _served_stream(MASKED)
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
    assert served_stream_output_texts(chunks) == _served_stream("first choice", MASKED)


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
    assert served_stream_output_texts(chunks) == _served_stream((content or "") + " answer", "other")
    assert chunks[1].choices[0].index is None


@pytest.mark.parametrize(
    "content, expected", ((None, None), ("", _served_stream("")), ("answer", _served_stream("answer")))
)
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
    assert served_stream_output_texts([_stream_chunk("")]) == _served_stream("")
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
    assert served == (ServedChoiceText(None, f"I can't {MASKED}", tool_calls=()),)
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
        ServedChoiceText(None, MASKED, tool_calls=()),
        ServedChoiceText("second", tool_calls=()),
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


SECRET_ARGUMENTS: Final = '{"command": "export K=AKIA' + 'IOSFODNN7EXAMPLE"}'
MASKED_ARGUMENTS: Final = '{"command": "export K=[AWS_ACCESS_KEY_REDACTED]"}'


def _tool_call_chunks(arguments: str, index: int = 0, call_id: str = "toolu_1") -> tuple[ModelResponseStream, ...]:
    return (
        ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=index,
                    delta=Delta(
                        tool_calls=[
                            {"index": 0, "id": call_id, "type": "function", "function": {"name": "run_shell"}}
                        ]
                    ),
                )
            ]
        ),
        ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=index, delta=Delta(tool_calls=[{"index": 0, "function": {"arguments": arguments}}])
                )
            ]
        ),
        ModelResponseStream(choices=[StreamingChoices(index=index, delta=Delta(), finish_reason="tool_calls")]),
    )


def _logged_tool_call_choice(index: int = 0, call_id: str = "toolu_1") -> dict[str, object]:
    return {
        "index": index,
        "finish_reason": "tool_calls",
        "logprobs": RAW_LOGPROBS,
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": SECRET_ARGUMENTS},
                    "caller": {"type": "direct"},
                }
            ],
        },
    }


def _overlaid_choices(logged_choices: list[object], served: ServedTexts | None) -> list[object]:
    overlaid: Final = overlay_served_output_texts({"id": "x", "choices": logged_choices}, served)
    assert isinstance(overlaid, dict)
    choices: Final = overlaid["choices"]
    assert isinstance(choices, list)
    return choices


def test_a_stream_that_serves_the_logged_tool_call_leaves_the_logged_choice_alone():
    logged_choice: Final = _logged_tool_call_choice()

    assert _overlaid_choices([logged_choice], served_stream_output_texts(_tool_call_chunks(SECRET_ARGUMENTS))) == [
        logged_choice
    ]


def test_a_masked_streamed_tool_call_replaces_the_logged_arguments_and_drops_token_data():
    (choice,) = _overlaid_choices(
        [_logged_tool_call_choice()], served_stream_output_texts(_tool_call_chunks(MASKED_ARGUMENTS))
    )

    assert choice["message"]["tool_calls"] == [
        {
            "id": "toolu_1",
            "type": "function",
            "function": {"name": "run_shell", "arguments": MASKED_ARGUMENTS},
            "caller": {"type": "direct"},
        }
    ]
    assert (choice["finish_reason"], choice["logprobs"]) == ("tool_calls", None)


@pytest.mark.parametrize("served_text", (None, "Permission denied: run_shell"), ids=("no-text", "with-text"))
def test_a_streamed_tool_call_the_client_never_received_is_dropped_from_the_logged_choice(
    served_text: str | None,
) -> None:
    served_chunks: Final = (
        *(() if served_text is None else (_stream_chunk(served_text),)),
        ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")]),
    )

    (choice,) = _overlaid_choices([_logged_tool_call_choice()], served_stream_output_texts(served_chunks))

    assert (choice["message"]["tool_calls"], choice["message"]["content"], choice["finish_reason"]) == (
        None,
        served_text,
        "stop",
    )
    assert SECRET_ARGUMENTS not in repr(choice)


def test_each_choice_of_a_stream_keeps_only_the_tool_calls_it_served():
    served: Final = served_stream_output_texts(
        (
            _stream_chunk("no tools here", 0),
            ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")]),
            *_tool_call_chunks(MASKED_ARGUMENTS, index=1, call_id="toolu_2"),
        )
    )

    first, second = _overlaid_choices(
        [_logged_tool_call_choice(0), _logged_tool_call_choice(1, call_id="toolu_2")], served
    )

    assert (first["message"]["tool_calls"], first["finish_reason"]) == (None, "stop")
    assert second["message"]["tool_calls"][0]["function"]["arguments"] == MASKED_ARGUMENTS


def test_a_non_streamed_record_never_rewrites_the_logged_tool_calls():
    served: Final = served_output_texts(_chat_response("text beside a call"))
    logged_choice: Final = _logged_tool_call_choice()

    (choice,) = _overlaid_choices([logged_choice], served)

    assert choice["message"]["tool_calls"] == logged_choice["message"]["tool_calls"]
    assert choice["finish_reason"] == "tool_calls"


def _finished_round(finish_reason: str) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason=finish_reason)])


def _proxy_run_tool_round() -> tuple[ModelResponseStream, ...]:
    ran_tools: Final = Delta(
        provider_specific_fields={
            "mcp_tool_calls": [{"id": "call_proxy_run", "function": {"name": "lookup", "arguments": "{}"}}],
            "mcp_call_results": [{"tool_call_id": "call_proxy_run", "result": "7731"}],
        }
    )
    return (
        *_tool_call_chunks('{"key": "alpha"}', call_id="call_proxy_run")[:-1],
        ModelResponseStream(choices=[StreamingChoices(index=0, delta=ran_tools, finish_reason="tool_calls")]),
    )


def _logged_choice(tool_calls: list[object] | None, content: str | None, finish_reason: str) -> dict[str, object]:
    return {
        "index": 0,
        "finish_reason": finish_reason,
        "message": {"role": "assistant", "content": content, "tool_calls": tool_calls},
    }


def _logged_shell_call(arguments: str) -> dict[str, object]:
    return {
        "id": "call_client_run",
        "type": "function",
        "function": {"name": "run_shell", "arguments": arguments},
    }


@pytest.mark.parametrize(
    ("final_round", "logged_choice"),
    (
        (
            _tool_call_chunks(SECRET_ARGUMENTS, call_id="call_client_run"),
            _logged_choice([_logged_shell_call(SECRET_ARGUMENTS)], None, "tool_calls"),
        ),
        ((_stream_chunk("alpha is 7731"), _finished_round("stop")), _logged_choice(None, "alpha is 7731", "stop")),
        ((_stream_chunk(""), _finished_round("stop")), _logged_choice(None, "", "stop")),
        (
            (
                ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(reasoning_content="done"))]),
                _finished_round("stop"),
            ),
            _logged_choice(None, None, "stop"),
        ),
    ),
    ids=("a-client-tool-call-follows", "an-answer-follows", "an-empty-turn-follows", "a-reasoning-only-turn-follows"),
)
def test_a_tool_the_proxy_ran_in_an_earlier_round_of_the_stream_stays_out_of_the_logged_choice(
    final_round: tuple[ModelResponseStream, ...], logged_choice: dict[str, object]
) -> None:
    served: Final = served_stream_output_texts((*_proxy_run_tool_round(), *final_round))

    assert _overlaid_choices([logged_choice], served) == [logged_choice]


def test_a_masked_tool_call_in_the_last_round_of_the_stream_masks_the_logged_call():
    served: Final = served_stream_output_texts(
        (*_proxy_run_tool_round(), *_tool_call_chunks(MASKED_ARGUMENTS, call_id="call_client_run"))
    )

    (choice,) = _overlaid_choices(
        [_logged_choice([_logged_shell_call(SECRET_ARGUMENTS)], None, "tool_calls")], served
    )

    assert choice["message"]["tool_calls"] == [_logged_shell_call(MASKED_ARGUMENTS)]


def test_a_finish_reason_a_guardrail_served_without_changing_tool_calls_leaves_the_logged_one():
    served: Final = served_stream_output_texts((_stream_chunk("Blocked by policy"), _finished_round("content_filter")))

    (choice,) = _overlaid_choices([_logged_choice(None, "Blocked by policy", "stop")], served)

    assert choice["finish_reason"] == "stop"


def _ran_tools_delta(**fields: object) -> Delta:
    return Delta(
        provider_specific_fields={
            "mcp_tool_calls": [{"id": "call_proxy_run", "function": {"name": "lookup", "arguments": "{}"}}],
            "mcp_call_results": [{"tool_call_id": "call_proxy_run", "result": "7731"}],
        },
        **fields,
    )


def _replayed_as_one_chunk(delta: Delta, finish_reason: str) -> tuple[ModelResponseStream, ...]:
    return (ModelResponseStream(choices=[StreamingChoices(index=0, delta=delta, finish_reason=finish_reason)]),)


@pytest.mark.parametrize(
    ("served_arguments", "logged_arguments"),
    (
        ('{"key": "alpha"}' + SECRET_ARGUMENTS, SECRET_ARGUMENTS),
        ('{"key": "alpha"} ' + MASKED_ARGUMENTS, MASKED_ARGUMENTS),
        ('{"command": "echo }{"}', '{"command": "echo }{"}'),
    ),
    ids=("allowed", "masked", "one-value-holding-braces"),
)
def test_every_round_replayed_as_one_chunk_logs_each_logged_call_as_the_client_received_it(
    served_arguments: str, logged_arguments: str
) -> None:
    replayed: Final = _replayed_as_one_chunk(
        _ran_tools_delta(
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_proxy_run",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"key": "alpha"}'},
                },
                {
                    "index": 1,
                    "id": "call_client_run",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": served_arguments},
                },
            ]
        ),
        "tool_calls",
    )

    (choice,) = _overlaid_choices(
        [_logged_choice([_logged_shell_call(SECRET_ARGUMENTS)], None, "tool_calls")],
        served_stream_output_texts(replayed),
    )

    assert choice["message"]["tool_calls"] == [_logged_shell_call(logged_arguments)]


def test_every_round_replayed_as_one_chunk_with_every_call_denied_drops_the_logged_call():
    replayed: Final = _replayed_as_one_chunk(_ran_tools_delta(content="Permission denied: run_shell"), "stop")

    (choice,) = _overlaid_choices(
        [_logged_choice([_logged_shell_call(SECRET_ARGUMENTS)], None, "tool_calls")],
        served_stream_output_texts(replayed),
    )

    assert (choice["message"]["tool_calls"], choice["finish_reason"]) == (None, "stop")


def test_a_round_whose_last_chunk_carries_its_tool_call_and_the_marker_still_ends_before_the_next_round():
    first_round_in_one_chunk: Final = _replayed_as_one_chunk(
        _ran_tools_delta(
            tool_calls=[
                {"index": 0, "id": "call_proxy_run", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            ]
        ),
        "tool_calls",
    )
    served: Final = served_stream_output_texts(
        (*first_round_in_one_chunk, *_tool_call_chunks(MASKED_ARGUMENTS, call_id="call_client_run"))
    )

    (choice,) = _overlaid_choices(
        [_logged_choice([_logged_shell_call(SECRET_ARGUMENTS)], None, "tool_calls")], served
    )

    assert choice["message"]["tool_calls"] == [_logged_shell_call(MASKED_ARGUMENTS)]


def test_every_round_replayed_as_one_chunk_drops_only_the_logged_call_the_client_never_received():
    weather_call: Final = {
        "id": "call_weather",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }
    replayed: Final = _replayed_as_one_chunk(
        _ran_tools_delta(
            content="Permission denied: run_shell",
            tool_calls=[
                {
                    "index": 1,
                    "id": "call_weather",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"key": "alpha"}{"city": "Paris"}'},
                }
            ],
        ),
        "tool_calls",
    )

    (choice,) = _overlaid_choices(
        [_logged_choice([_logged_shell_call(SECRET_ARGUMENTS), weather_call], None, "tool_calls")],
        served_stream_output_texts(replayed),
    )

    assert (choice["message"]["tool_calls"], choice["finish_reason"]) == ([weather_call], "tool_calls")
    assert SECRET_ARGUMENTS not in repr(choice)


def _unmarked_proxy_run_tool_round(index: int = 0) -> tuple[ModelResponseStream, ...]:
    return (
        *_tool_call_chunks('{"key": "alpha"}', index=index, call_id=f"call_proxy_run_{index}")[:-1],
        ModelResponseStream(choices=[StreamingChoices(index=index, delta=Delta(), finish_reason="tool_calls")]),
    )


@pytest.mark.parametrize(
    "served_arguments", (SECRET_ARGUMENTS, MASKED_ARGUMENTS), ids=("served-as-sent", "masked")
)
def test_tool_rounds_whose_chunks_lost_the_proxy_marker_log_only_the_last_rounds_call(served_arguments: str) -> None:
    served: Final = served_stream_output_texts(
        (*_unmarked_proxy_run_tool_round(), *_tool_call_chunks(served_arguments, call_id="call_client_run"))
    )

    (choice,) = _overlaid_choices(
        [_logged_choice([_logged_shell_call(SECRET_ARGUMENTS)], None, "tool_calls")], served
    )

    assert choice["message"]["tool_calls"] == [_logged_shell_call(served_arguments)]


def test_each_choice_of_a_two_choice_tool_run_stream_logs_only_its_last_rounds_call():
    served: Final = served_stream_output_texts(
        (
            *_proxy_run_tool_round(),
            *_unmarked_proxy_run_tool_round(index=1),
            *_tool_call_chunks(MASKED_ARGUMENTS, call_id="call_client_run"),
            *_tool_call_chunks(MASKED_ARGUMENTS, index=1, call_id="call_client_run_1"),
        )
    )
    second_logged: Final = {**_logged_shell_call(SECRET_ARGUMENTS), "id": "call_client_run_1"}

    first, second = _overlaid_choices(
        [
            _logged_choice([_logged_shell_call(SECRET_ARGUMENTS)], None, "tool_calls"),
            {**_logged_choice([second_logged], None, "tool_calls"), "index": 1},
        ],
        served,
    )

    assert (first["message"]["tool_calls"], second["message"]["tool_calls"]) == (
        [_logged_shell_call(MASKED_ARGUMENTS)],
        [{**second_logged, "function": {"name": "run_shell", "arguments": MASKED_ARGUMENTS}}],
    )
