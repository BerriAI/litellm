import json
from typing import Final

import pytest

from litellm.litellm_core_utils.served_output_texts import (
    SERVED_OUTPUT_TEXTS_KEY,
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


def _choice_texts(response: object) -> tuple[str | None, ...]:
    texts = served_output_texts(response)
    assert texts is not None, response
    return texts


def _stream_chunk(text: str, index: int = 0) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=index, delta=Delta(content=text))])


def test_served_output_texts_reads_each_response_shape():
    assert served_output_texts(_chat_response(MASKED, "second")) == (MASKED, "second")
    assert served_output_texts(_chat_dict(MASKED)) == (MASKED,)
    assert served_output_texts(
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
        }
    ) == ("ab",)
    responses_api: dict[str, object] = {
        "object": "response",
        "output": [
            {"type": "reasoning", "content": []},
            {"type": "message", "content": [{"type": "output_text", "text": MASKED}]},
        ],
    }
    assert served_output_texts(responses_api) == (MASKED,)
    assert served_output_texts({"data": [{"embedding": [0.1]}]}) is None
    assert served_output_texts("plain") is None


def test_served_stream_output_texts_joins_chat_chunks_and_reads_anthropic_sse():
    assert served_stream_output_texts([_stream_chunk("Card: "), _stream_chunk("<CREDIT_CARD>")]) == (MASKED,)
    sse = (
        'event: message_start\ndata: {"type":"message_start","message":{"id":"m","type":"message","role":"assistant",'
        '"content":[],"model":"x","usage":{"input_tokens":1,"output_tokens":1}}}\n\n',
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
        f'event: content_block_delta\ndata: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"{MASKED}"}}}}\n\n',
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )
    assert served_stream_output_texts(tuple(chunk.encode() for chunk in sse)) == (MASKED,)
    assert served_stream_output_texts([]) is None
    assert served_stream_output_texts([b"not sse"]) is None


def test_served_stream_output_texts_keeps_every_choice_index_when_chunks_carry_one_choice_each():
    chunks = [_stream_chunk("first ", 0), _stream_chunk(MASKED, 1), _stream_chunk("choice", 0)]
    assert served_stream_output_texts(chunks) == ("first choice", MASKED)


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
    assert served_stream_output_texts(chunks) == (MASKED, "second")


def test_overlay_replaces_text_completion_choice_text_with_served_text():
    logged = {"id": "x", "object": "text_completion", "choices": [{"index": 0, "text": RAW}, {"index": 1, "text": RAW}]}
    assert overlay_served_output_texts(logged, (MASKED,)) == {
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
    assert served_stream_output_texts(chunks) == ((content or "") + " answer", "other")
    assert chunks[1].choices[0].index is None


@pytest.mark.parametrize("content, expected", ((None, None), ("", ("",)), ("answer", ("answer",))))
def test_null_choice_index_preserves_empty_text_and_ignores_reasoning(
    content: str | None, expected: tuple[str, ...] | None
) -> None:
    chunk: Final = ModelResponseStream(
        choices=[StreamingChoices(index=None, delta=Delta(content=content, reasoning_content="loading"))]
    )
    assert served_stream_output_texts((chunk,)) == expected


def test_blanked_output_is_served_as_empty_text_and_overlaid():
    assert served_output_texts(_chat_response("")) == ("",)
    assert served_output_texts({"type": "message", "role": "assistant", "content": [{"type": "text", "text": ""}]}) == (
        "",
    )
    assert served_stream_output_texts([_stream_chunk("")]) == ("",)
    assert _choice_texts(overlay_served_output_texts(_chat_dict(RAW), ("",))) == ("",)


def test_overlay_replaces_logged_choice_text_with_served_text():
    logged = _chat_dict(RAW, RAW)
    overlaid = overlay_served_output_texts(logged, (MASKED,))
    assert _choice_texts(overlaid) == (MASKED, RAW)
    assert isinstance(overlaid, dict)
    assert overlaid["id"] == "x"
    assert _choice_texts(logged) == (RAW, RAW)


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
    overlaid: Final = overlay_served_output_texts({"id": "x", "choices": [logged_choice]}, (served,))
    assert isinstance(overlaid, dict)
    choices: Final = overlaid["choices"]
    assert isinstance(choices, list)
    assert (RAW_TOKEN_IDS in _choice_token_ids(choices[0])) is keeps_token_data
    assert (choices[0].get("logprobs") == RAW_LOGPROBS) is keeps_token_data


RAW_REFUSAL: Final = "I'm sorry, but I can't assist with that request."
MASKED_REFUSAL: Final = "I'm [KEYWORD_REDACTED], but I can't [KEYWORD_REDACTED] with that request."


def _refusal_response(refusal: str, content: str | None) -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                message=Message(content=content, refusal=refusal, role="assistant"),
                logprobs={"refusal": [{"token": refusal, "logprob": -0.1, "bytes": None, "top_logprobs": []}]},
            )
        ]
    )


def _refusal_chunk(refusal: str, content: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(content=content, refusal=refusal))])


def _overlaid_message(logged: ModelResponse, served_texts: object) -> dict[str, object]:
    overlaid: Final = overlay_served_output_texts(logged.model_dump(), served_texts)
    assert isinstance(overlaid, dict)
    assert RAW_REFUSAL not in json.dumps(overlaid, default=str)
    choices: Final = overlaid["choices"]
    assert isinstance(choices, list)
    return choices[0]["message"]


@pytest.mark.parametrize("content", ("", None))
def test_overlay_logs_the_refusal_a_guardrail_rewrote_without_its_raw_tokens(content: str | None) -> None:
    served: Final = served_output_texts(_refusal_response(MASKED_REFUSAL, content))
    message: Final = _overlaid_message(_refusal_response(RAW_REFUSAL, content), served)
    assert message["refusal"] == MASKED_REFUSAL
    assert message["content"] == content


def test_overlay_logs_the_whole_streamed_refusal_a_guardrail_rewrote() -> None:
    chunks: Final = (_refusal_chunk(MASKED_REFUSAL[:5]), _refusal_chunk(MASKED_REFUSAL[5:]))
    message: Final = _overlaid_message(_refusal_response(RAW_REFUSAL, None), served_stream_output_texts(chunks))
    assert message["refusal"] == MASKED_REFUSAL
    assert message["content"] is None


def test_empty_streamed_refusal_deltas_leave_the_served_text_plain() -> None:
    assert served_stream_output_texts((_refusal_chunk("", content=MASKED), _refusal_chunk(""))) == (MASKED,)


def test_overlay_leaves_unreadable_inputs_untouched():
    logged = _chat_dict(RAW)
    assert overlay_served_output_texts(logged, None) is logged
    assert overlay_served_output_texts(logged, "not a tuple") is logged
    assert overlay_served_output_texts(logged, (None,)) == logged
    assert overlay_served_output_texts("text", (MASKED,)) == "text"
    assert overlay_served_output_texts({"data": []}, (MASKED,)) == {"data": []}


def test_record_served_output_texts_only_writes_readable_texts():
    details: dict[str, object] = {}
    record_served_output_texts(details, None)
    assert SERVED_OUTPUT_TEXTS_KEY not in details
    record_served_output_texts(details, (MASKED,))
    assert details[SERVED_OUTPUT_TEXTS_KEY] == (MASKED,)
