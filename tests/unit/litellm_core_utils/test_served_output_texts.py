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


_AVAILABLE: Final = {"type": "max_tokens", "resumption": {"type": "available", "token": "state"}}
_UNAVAILABLE: Final = {"type": "max_tokens", "resumption": {"type": "unavailable"}}


def _paused_chat_response(content: str | None, fields: dict[str, object]) -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                finish_reason="length",
                message=Message(content=content, role="assistant", provider_specific_fields=fields),
            )
        ]
    )


def _logged_paused_answer() -> dict[str, object]:
    return _paused_chat_response(
        "Step one.", {"stop_details": _AVAILABLE, "incomplete_content": [{"type": "incomplete_text", "text": RAW}]}
    ).model_dump()


def _logged_message(overlaid: object) -> dict[str, object]:
    assert isinstance(overlaid, dict)
    return overlaid["choices"][0]["message"]


@pytest.mark.parametrize(
    ("served", "served_content", "served_fields"),
    [
        pytest.param(
            _paused_chat_response(
                "Step one.",
                {"stop_details": _AVAILABLE, "incomplete_content": [{"type": "incomplete_text", "text": MASKED}]},
            ),
            "Step one.",
            {"stop_details": _AVAILABLE, "incomplete_content": [{"type": "incomplete_text", "text": MASKED}]},
            id="cut_off_text_masked_in_place",
        ),
        pytest.param(
            _paused_chat_response(f"Step one.{MASKED}", {"stop_details": _UNAVAILABLE}),
            f"Step one.{MASKED}",
            {"stop_details": _AVAILABLE},
            id="masked_as_an_ordinary_cut_off_answer",
        ),
        pytest.param(
            {
                "type": "message",
                "role": "assistant",
                "content": [],
                "stop_details": _UNAVAILABLE,
                "incomplete_content": [{"type": "incomplete_text", "text": MASKED}],
            },
            "Step one.",
            {"stop_details": _AVAILABLE, "incomplete_content": [{"type": "incomplete_text", "text": MASKED}]},
            id="messages_answer_masked",
        ),
    ],
)
def test_the_logged_paused_answer_keeps_only_the_cut_off_text_the_client_got(
    served: object, served_content: str, served_fields: dict[str, object]
) -> None:
    message: Final = _logged_message(overlay_served_output_texts(_logged_paused_answer(), served_output_texts(served)))

    assert message["content"] == served_content
    assert message["provider_specific_fields"] == served_fields


def test_an_answer_with_no_resumption_fields_leaves_the_logged_cut_off_content_alone() -> None:
    logged: Final = _logged_paused_answer()

    overlaid: Final = overlay_served_output_texts(logged, served_output_texts(_chat_response("Step one.")))

    assert _logged_message(overlaid)["provider_specific_fields"] == logged["choices"][0]["message"][
        "provider_specific_fields"
    ]
