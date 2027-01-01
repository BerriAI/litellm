import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
from itertools import chain
from typing import Final

import httpx
import pytest
from openai.types.completion import Completion

import litellm
from litellm.exceptions import APIConnectionError, MidStreamFallbackError
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.main import _async_streaming
from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper
from litellm.types.utils import Choices, Delta, ModelResponseStream, StreamingChoices, TextCompletionResponse, Usage


def test_reasoning_content_preserved_in_text_completion_wrapper():
    """Ensure reasoning_content is copied from delta to text_choices."""
    chunk = ModelResponseStream(
        id="test-id",
        created=1234567890,
        model="test-model",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    content="Some answer text",
                    role="assistant",
                    reasoning_content="Here's my chain of thought...",
                ),
            )
        ],
    )

    wrapper = TextCompletionStreamWrapper(
        completion_stream=None,  # Not used in convert_to_text_completion_object
        model="test-model",
        stream_options=None,
    )

    transformed = wrapper.convert_to_text_completion_object(chunk)

    assert "choices" in transformed
    assert len(transformed["choices"]) == 1
    choice = transformed["choices"][0]
    assert choice["text"] == "Some answer text"
    assert choice["reasoning_content"] == "Here's my chain of thought..."


def test_text_completion_stream_carries_a_reasoning_details_piece_on_its_frame() -> None:
    signature_piece: Final = {"type": "reasoning.text", "signature": "sig", "index": 0}
    chunks: Final = tuple(
        ModelResponseStream(
            id="chatcmpl-1",
            model="test-model",
            object="chat.completion.chunk",
            choices=[StreamingChoices(finish_reason=None, index=0, delta=delta)],
        )
        for delta in (Delta(content="391"), Delta(reasoning_details=[signature_piece]))
    )

    frames: Final = tuple(
        TextCompletionStreamWrapper(completion_stream=iter(chunks), model="test-model", stream_options=None)
    )

    assert [(frame.choices[0].text, "reasoning_details" in frame.choices[0]) for frame in frames] == [
        ("391", False),
        (None, True),
    ]
    assert frames[1].choices[0]["reasoning_details"] == [signature_piece]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_stream", (False, True))
@pytest.mark.parametrize("empty_choices", (False, True))
@pytest.mark.parametrize("stream_options", (None, {}, {"include_usage": False}, {"include_usage": True}))
@pytest.mark.parametrize("usage", (None, Usage(prompt_tokens=7, completion_tokens=2, total_tokens=9), Usage()))
async def test_text_completion_stream_usage_is_opt_in(
    async_stream: bool, empty_choices: bool, stream_options: dict[str, bool] | None, usage: Usage | None
) -> None:
    chunk: Final = ModelResponseStream(
        id="test-id",
        created=1234567890,
        model="test-model",
        choices=[] if empty_choices else [StreamingChoices(index=0, delta=Delta(content="Hello"))],
        usage=usage,
    )

    async def chunks() -> AsyncIterator[ModelResponseStream]:
        yield chunk

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=chunks() if async_stream else iter((chunk,)),
        model="test-model",
        stream_options=stream_options,
    )
    responses: Final = [response async for response in wrapper] if async_stream else list(wrapper)
    expected_usage: Final = (
        {"usage": usage.model_dump(exclude_none=True)}
        if stream_options and stream_options.get("include_usage") is True and usage is not None
        else {}
    )
    assert [response.model_dump(exclude_none=True) for response in responses] == [
        {
            "id": "test-id",
            "object": "text_completion",
            "created": 1234567890,
            "model": "test-model",
            "choices": [] if empty_choices else [{"index": 0, "text": "Hello"}],
            **expected_usage,
        }
    ]


def _completion_chunk(text: str, finish_reason: str | None, **choice_extras: object) -> Completion:
    return Completion.construct(
        id="cmpl-1",
        created=1,
        model="m",
        object="text_completion",
        choices=[{"index": 0, "text": text, "finish_reason": finish_reason, "logprobs": None, **choice_extras}],
    )


def _text_completion_frames(upstream: Sequence[Completion]) -> TextCompletionStreamWrapper:
    logging_obj: Final = Logging(
        model="m",
        messages=[{"role": "user", "content": "1, 2, 3, 4"}],
        stream=True,
        call_type="text_completion",
        start_time=0.0,
        litellm_call_id="call-1",
        function_id="function-1",
    )
    chat_stream: Final = CustomStreamWrapper(
        completion_stream=iter(upstream),
        model="m",
        custom_llm_provider="text-completion-openai",
        logging_obj=logging_obj,
    )
    return TextCompletionStreamWrapper(completion_stream=chat_stream, model="m")


def _text_completion_stream(upstream: Sequence[Completion]) -> list[TextCompletionResponse]:
    return list(_text_completion_frames(upstream))


@pytest.mark.parametrize("final_text", [", 5, 6", ""], ids=["text-then-finish", "finish-only"])
def test_text_completion_stream_keeps_stop_reason_on_the_finish_chunk(final_text: str) -> None:
    responses: Final = _text_completion_stream(
        (_completion_chunk(", 5", None), _completion_chunk(final_text, "stop", stop_reason=", 7"))
    )

    assert responses[-1].choices[0].model_dump(exclude_none=True) == {
        "finish_reason": "stop",
        "index": 0,
        "stop_reason": ", 7",
    }


def test_text_completion_stream_puts_stop_reason_on_the_final_text_chunk() -> None:
    responses: Final = _text_completion_stream(
        (_completion_chunk(", 5", None), _completion_chunk(", 6", "stop", stop_reason=", 7"))
    )

    assert [(response.choices[0].get("text"), response.choices[0].get("stop_reason")) for response in responses] == [
        (", 5", None),
        (", 6", ", 7"),
        (None, ", 7"),
    ]


@pytest.mark.parametrize("final_text", [", 6", ""], ids=["text-then-finish", "finish-only"])
def test_text_completion_stream_keeps_held_back_token_ids_and_the_stop_reason(final_text: str) -> None:
    responses: Final = _text_completion_stream(
        (
            _completion_chunk("", None, token_ids=[11]),
            _completion_chunk("", None, token_ids=[220]),
            _completion_chunk(", 5", None, token_ids=[20]),
            _completion_chunk(final_text, "stop", stop_reason=", 7", token_ids=[11, 220, 21]),
        )
    )
    choices: Final = [response.choices[0] for response in responses]

    assert list(chain.from_iterable(choice.get("token_ids") or () for choice in choices)) == [11, 220, 20, 11, 220, 21]
    assert [choice.get("stop_reason") for choice in choices if choice.finish_reason is not None] == [", 7"]


def test_text_completion_stream_sends_empty_text_on_token_id_only_chunks() -> None:
    responses: Final = _text_completion_stream(
        (
            _completion_chunk("", None, token_ids=[11]),
            _completion_chunk("", None, token_ids=[220]),
            _completion_chunk(", 5", None, token_ids=[20]),
        )
    )

    choices: Final = [response.choices[0] for response in responses]

    assert [(choice.text, choice.get("token_ids")) for choice in choices if choice.get("token_ids")] == [
        ("", [11]),
        ("", [220]),
        (", 5", [20]),
    ]


def test_text_completion_stream_keeps_each_choices_text_and_token_ids_on_its_own_index() -> None:
    responses: Final = _text_completion_stream(
        (
            _completion_chunk(" 5", None, index=0, token_ids=[20]),
            _completion_chunk(" 7", None, index=1, token_ids=[22]),
            _completion_chunk(", 6", None, index=0, token_ids=[11, 21]),
            _completion_chunk("", None, index=1, token_ids=[11]),
            _completion_chunk("", "stop", index=0, stop_reason=", 9", token_ids=[11, 220]),
            _completion_chunk(", 8", "length", index=1, token_ids=[220, 23]),
        )
    )
    choices: Final = tuple(chain.from_iterable(response.choices for response in responses))

    assert {
        index: (
            "".join(choice.text or "" for choice in choices if choice.index == index),
            list(chain.from_iterable(choice.get("token_ids") or () for choice in choices if choice.index == index)),
        )
        for index in (0, 1)
    } == {0: (" 5, 6", [20, 11, 21, 11, 220]), 1: (" 7, 8", [22, 11, 220, 23])}


_SAY_HI_PROMPT_IDS: Final = [45764, 15588, 13]
_COUNT_PROMPT_IDS: Final = [2507, 311, 2326, 25]


@pytest.mark.parametrize(
    ("upstream", "expected"),
    [
        (
            (
                _completion_chunk(" What", None, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[3555]),
                _completion_chunk(" is", "length", prompt_token_ids=None, token_ids=[374]),
            ),
            [(0, _SAY_HI_PROMPT_IDS)],
        ),
        (
            (_completion_chunk(" What", "length", prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[3555]),),
            [(0, _SAY_HI_PROMPT_IDS)],
        ),
        (
            (
                _completion_chunk("", None, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[11]),
                _completion_chunk(" 5", "stop", prompt_token_ids=None, token_ids=[20]),
            ),
            [(0, _SAY_HI_PROMPT_IDS)],
        ),
        (
            (
                _completion_chunk(" What", None, index=0, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[3555]),
                _completion_chunk(" 1", None, index=1, prompt_token_ids=_COUNT_PROMPT_IDS, token_ids=[220]),
                _completion_chunk(" is", "length", index=0, prompt_token_ids=None, token_ids=[374]),
                _completion_chunk(",", "length", index=1, prompt_token_ids=None, token_ids=[16]),
            ),
            [(0, _SAY_HI_PROMPT_IDS), (1, _COUNT_PROMPT_IDS)],
        ),
        (
            (
                _completion_chunk(" What", "length", index=0, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[3555]),
                _completion_chunk("", None, index=1, prompt_token_ids=_COUNT_PROMPT_IDS, token_ids=[11]),
                _completion_chunk(" 5", "stop", index=1, prompt_token_ids=None, token_ids=[20]),
            ),
            [(0, _SAY_HI_PROMPT_IDS), (1, _COUNT_PROMPT_IDS)],
        ),
        (
            (
                _completion_chunk(" What", "length", index=0, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[3555]),
                _completion_chunk("", None, index=1, prompt_token_ids=_COUNT_PROMPT_IDS, token_ids=[11]),
                _completion_chunk("", None, index=1, prompt_token_ids=_COUNT_PROMPT_IDS, token_ids=[12]),
                _completion_chunk(" 5", "stop", index=1, prompt_token_ids=None, token_ids=[20]),
            ),
            [(0, _SAY_HI_PROMPT_IDS), (1, _COUNT_PROMPT_IDS)],
        ),
        (
            (
                _completion_chunk(" What", "length", index=0, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[3555]),
                _completion_chunk("", None, index=1, prompt_token_ids=_COUNT_PROMPT_IDS, token_ids=[11]),
                _completion_chunk("", None, index=1, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[12]),
                _completion_chunk(" 5", "stop", index=1, prompt_token_ids=None, token_ids=[20]),
            ),
            [(0, _SAY_HI_PROMPT_IDS), (1, _COUNT_PROMPT_IDS)],
        ),
        (
            (_completion_chunk(" What", None, token_ids=[3555]), _completion_chunk(" is", "length", token_ids=[374])),
            [],
        ),
    ],
    ids=[
        "first-text-chunk",
        "first-chunk-also-finishes",
        "token-only-first-chunk",
        "two-prompts-interleaved",
        "second-choice-starts-after-the-first-finishes",
        "held-chunks-repeat-the-ids",
        "held-chunks-send-another-list",
        "not-asked-for",
    ],
)
def test_text_completion_stream_puts_vllm_prompt_token_ids_on_each_choices_first_frame_once(
    upstream: Sequence[Completion], expected: Sequence[tuple[int, Sequence[int]]]
) -> None:
    choices: Final = tuple(chain.from_iterable(response.choices for response in _text_completion_stream(upstream)))

    assert sorted(
        (choice.index, choice.get("prompt_token_ids"))
        for choice in choices
        if choice.get("prompt_token_ids") is not None
    ) == list(expected)


def _accepts_any_text(text: str) -> bool:
    return True


@pytest.mark.parametrize(
    ("upstream", "expected"),
    [
        (
            (
                _completion_chunk(" What", None, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[3555]),
                _completion_chunk(" is", "length", prompt_token_ids=None, token_ids=[374]),
            ),
            [(0, _SAY_HI_PROMPT_IDS)],
        ),
        (
            (
                _completion_chunk("", None, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[11]),
                _completion_chunk(" 5", "stop", prompt_token_ids=None, token_ids=[20]),
            ),
            [(0, _SAY_HI_PROMPT_IDS)],
        ),
        (
            (
                _completion_chunk(" What", "length", index=0, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[3555]),
                _completion_chunk("", None, index=1, prompt_token_ids=_COUNT_PROMPT_IDS, token_ids=[11]),
                _completion_chunk(" 5", "stop", index=1, prompt_token_ids=None, token_ids=[20]),
            ),
            [(0, _SAY_HI_PROMPT_IDS), (1, _COUNT_PROMPT_IDS)],
        ),
        (
            (
                _completion_chunk("", "length", index=0, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[11]),
                _completion_chunk("", None, index=1, prompt_token_ids=_COUNT_PROMPT_IDS, token_ids=[12]),
                _completion_chunk(" 5", "stop", index=1, prompt_token_ids=None, token_ids=[20]),
            ),
            [(0, _SAY_HI_PROMPT_IDS), (1, _COUNT_PROMPT_IDS)],
        ),
    ],
    ids=[
        "first-text-chunk",
        "token-only-first-chunk",
        "second-choice-starts-after-the-first-finishes",
        "second-choice-starts-after-the-first-finishes-with-no-text",
    ],
)
def test_text_completion_stream_relays_vllm_prompt_token_ids_but_holds_back_token_ids_under_post_call_rules(
    upstream: Sequence[Completion], expected: Sequence[tuple[int, Sequence[int]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "post_call_rules", [_accepts_any_text])

    choices: Final = tuple(chain.from_iterable(response.choices for response in _text_completion_stream(upstream)))

    assert sorted(
        (choice.index, choice.get("prompt_token_ids"))
        for choice in choices
        if choice.get("prompt_token_ids") is not None
    ) == list(expected)
    assert [choice.index for choice in choices if "token_ids" in choice] == []
    assert all(
        choice.get("text") or choice.get("finish_reason")
        for choice in choices
        if choice.get("prompt_token_ids") is not None
    )


def _rejects_a_two(text: str) -> bool:
    return "2" not in text


def test_text_completion_stream_sends_nothing_before_a_post_call_rule_rejects_its_first_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "post_call_rules", [_rejects_a_two])
    frames: Final = _text_completion_frames(
        (
            _completion_chunk("", None, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[11]),
            _completion_chunk(" 2", "stop", prompt_token_ids=None, token_ids=[17]),
        )
    )

    with pytest.raises(MidStreamFallbackError, match="post-call-rule"):
        next(frames)


def test_text_completion_stream_sends_no_prompt_token_ids_of_a_choice_whose_first_text_a_post_call_rule_rejects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "post_call_rules", [_rejects_a_two])
    frames: Final = _text_completion_frames(
        (
            _completion_chunk("", "length", index=0, prompt_token_ids=_SAY_HI_PROMPT_IDS, token_ids=[11]),
            _completion_chunk("", None, index=1, prompt_token_ids=_COUNT_PROMPT_IDS, token_ids=[12]),
            _completion_chunk(" 2", "stop", index=1, prompt_token_ids=None, token_ids=[17]),
        )
    )
    first_frame: Final = next(frames)

    with pytest.raises(MidStreamFallbackError, match="post-call-rule"):
        next(frames)
    assert [choice.get("prompt_token_ids") for choice in first_frame.choices if choice.index == 1] == []


@pytest.mark.parametrize(
    "upstream",
    [
        (
            _completion_chunk(" a", None, index=0),
            _completion_chunk(" b", None, index=1),
            _completion_chunk("", "length", index=2),
            _completion_chunk(" red", "stop", index=1, stop_reason=","),
            _completion_chunk(" s", "stop", index=0, stop_reason=","),
        ),
        (
            _completion_chunk(" a", None, index=0),
            _completion_chunk(" b", None, index=1),
            _completion_chunk(" s", "stop", index=0, stop_reason=","),
            _completion_chunk("", "length", index=2),
            _completion_chunk(" red", "stop", index=1, stop_reason=","),
        ),
    ],
    ids=["other-choices-finish-first", "choice-0-finishes-first"],
)
def test_text_completion_stream_finishes_each_choice_on_its_own_index(upstream: Sequence[Completion]) -> None:
    finished: Final = [
        (choice.index, choice.finish_reason, choice.get("stop_reason"))
        for choice in chain.from_iterable(response.choices for response in _text_completion_stream(upstream))
        if choice.finish_reason is not None
    ]

    assert sorted(finished) == [(0, "stop", ","), (1, "stop", ","), (2, "length", None)]


def test_text_completion_conversion_rejects_non_streaming_choices() -> None:
    chunk: Final = Choices()
    wrapper: Final = TextCompletionStreamWrapper(completion_stream=None, model="test-model")

    with pytest.raises(Exception, match="Error occurred converting to text completion object") as error:
        wrapper.convert_to_text_completion_object(chunk)

    assert str(chunk) in str(error.value)


@pytest.mark.parametrize("chunk", (None, "None"))
def test_sync_text_completion_stream_rejects_invalid_chunks(chunk: str | None) -> None:
    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=iter((chunk,)), model="test-model", custom_llm_provider="openai"
    )

    with pytest.raises(APIConnectionError, match="OpenAIException") as error:
        next(wrapper)

    assert (error.value.model, error.value.llm_provider) == ("test-model", "openai")


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk", (None, "None"))
async def test_async_text_completion_stream_rejects_invalid_chunks(chunk: str | None) -> None:
    async def chunks() -> AsyncIterator[str | None]:
        yield chunk

    wrapper: Final = TextCompletionStreamWrapper(completion_stream=chunks(), model="test-model")

    with pytest.raises(Exception, match=r"^$") as error:
        await anext(wrapper)

    assert not isinstance(error.value, StopAsyncIteration)


def test_sync_text_completion_stream_maps_upstream_failure_after_content() -> None:
    chunk: Final = ModelResponseStream(
        id="test-id",
        created=1234567890,
        model="test-model",
        choices=[StreamingChoices(index=0, delta=Delta(content="Hello"))],
    )

    def chunks() -> Iterator[ModelResponseStream]:
        yield chunk
        raise RuntimeError("upstream disconnected")

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=chunks(), model="test-model", custom_llm_provider="openai"
    )
    assert next(wrapper).choices[0].text == "Hello"

    with pytest.raises(APIConnectionError, match="upstream disconnected") as error:
        next(wrapper)

    assert (error.value.model, error.value.llm_provider) == ("test-model", "openai")


class _StreamWithFailedClose:
    def __init__(self, exhausted: bool, provider_close_fails: bool) -> None:
        self.exhausted: Final = exhausted
        self.provider_close_fails: Final = provider_close_fails
        self.released = False

    def __iter__(self) -> "_StreamWithFailedClose":
        return self

    def __next__(self) -> ModelResponseStream:
        if self.exhausted:
            raise StopIteration
        raise RuntimeError("upstream disconnected")

    def __aiter__(self) -> "_StreamWithFailedClose":
        return self

    async def __anext__(self) -> ModelResponseStream:
        if self.exhausted:
            raise StopAsyncIteration
        raise RuntimeError("upstream disconnected")

    def close(self) -> None:
        if self.provider_close_fails:
            raise OSError("provider close failed")

    async def aclose(self) -> None:
        self.close()

    def release(self) -> None:
        self.released = True
        if not self.provider_close_fails:
            raise OSError("release callback failed")

    async def arelease(self) -> None:
        self.release()


@pytest.mark.parametrize("exhausted", (False, True), ids=("failure", "exhaustion"))
@pytest.mark.parametrize("provider_close_fails", (False, True), ids=("release", "provider-close"))
def test_sync_text_stream_cleanup_cannot_replace_iteration_outcome(exhausted: bool, provider_close_fails: bool) -> None:
    source: Final = _StreamWithFailedClose(exhausted, provider_close_fails)
    stream: Final = TextCompletionStreamWrapper(source, model="test-model", custom_llm_provider="openai")
    stream.set_close_callback(source.release)
    with pytest.raises(StopIteration if exhausted else APIConnectionError, match=None if exhausted else "upstream"):
        next(stream)
    assert source.released


@pytest.mark.asyncio
@pytest.mark.parametrize("exhausted", (False, True), ids=("failure", "exhaustion"))
@pytest.mark.parametrize("provider_close_fails", (False, True), ids=("release", "provider-close"))
async def test_async_text_stream_cleanup_cannot_replace_iteration_outcome(
    exhausted: bool, provider_close_fails: bool
) -> None:
    source: Final = _StreamWithFailedClose(exhausted, provider_close_fails)
    stream: Final = TextCompletionStreamWrapper(source, model="test-model")
    stream.set_async_close_callback(source.arelease)
    with pytest.raises(StopAsyncIteration if exhausted else RuntimeError, match=None if exhausted else "upstream"):
        await anext(stream)
    assert source.released


_DEPLOYMENT_PARAMS: Final = {
    "api_base": "https://relay.example/v1",
    "metadata": {"model_group": "instruct-alias", "deployment": "text-completion-openai/gpt-instruct"},
}


@pytest.mark.asyncio
async def test_async_text_completion_upstream_cut_names_the_deployment() -> None:
    async def cut_stream() -> AsyncIterator[ModelResponseStream]:
        raise httpx.ReadError("Response payload is not completed")
        yield

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=_async_streaming(cut_stream(), "test-model", None, _DEPLOYMENT_PARAMS),
        model="test-model",
    )

    with pytest.raises(APIConnectionError, match="OpenAIException") as error:
        await anext(wrapper)

    debug_info: Final = error.value.litellm_debug_info
    assert isinstance(debug_info, str)
    assert "API Base: `https://relay.example/v1`" in debug_info
    assert "model_group: `instruct-alias`" in debug_info
    assert "deployment: `text-completion-openai/gpt-instruct`" in debug_info


def _stream_with_trailing_usage_chunk() -> tuple[ModelResponseStream, ...]:
    return (
        ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(content="Hi"))]),
        ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="length")]),
        ModelResponseStream(
            choices=[StreamingChoices(index=0, delta=Delta())],
            usage=Usage(prompt_tokens=19, completion_tokens=5, total_tokens=24),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("async_stream", (False, True))
@pytest.mark.parametrize(
    ("usage_injected_by_proxy", "expected_frames", "expected_usage"),
    (
        (True, [("Hi", None), (None, "length")], [None, None]),
        (False, [("Hi", None), (None, "length"), (None, None)], [None, None, (19, 5)]),
    ),
)
async def test_text_completion_stream_hides_only_the_usage_chunk_the_proxy_asked_for(
    async_stream: bool,
    usage_injected_by_proxy: bool,
    expected_frames: list[tuple[str | None, str | None]],
    expected_usage: list[tuple[int, int] | None],
) -> None:
    async def chunks() -> AsyncIterator[ModelResponseStream]:
        for chunk in _stream_with_trailing_usage_chunk():
            yield chunk

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=chunks() if async_stream else iter(_stream_with_trailing_usage_chunk()),
        model="gpt-5.4-mini",
        stream_options={"include_usage": True},
        usage_injected_by_proxy=usage_injected_by_proxy,
    )
    frames: Final = [frame async for frame in wrapper] if async_stream else list(wrapper)

    assert [(frame.choices[0].text, frame.choices[0].finish_reason) for frame in frames] == expected_frames
    assert [
        None if frame.usage is None else (frame.usage.prompt_tokens, frame.usage.completion_tokens) for frame in frames
    ] == expected_usage


@pytest.mark.asyncio
@pytest.mark.parametrize("async_stream", (False, True))
async def test_text_completion_stream_keeps_a_prompt_token_ids_only_frame_when_the_proxy_asked_for_usage(
    async_stream: bool,
) -> None:
    prompt_only_frame: Final = ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(), prompt_token_ids=_SAY_HI_PROMPT_IDS)]
    )
    upstream: Final = (prompt_only_frame, *_stream_with_trailing_usage_chunk())

    async def chunks() -> AsyncIterator[ModelResponseStream]:
        for chunk in upstream:
            yield chunk

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=chunks() if async_stream else iter(upstream),
        model="Qwen/Qwen3-0.6B",
        stream_options={"include_usage": True},
        usage_injected_by_proxy=True,
    )
    frames: Final = [frame async for frame in wrapper] if async_stream else list(wrapper)

    assert [
        (frame.choices[0].get("prompt_token_ids"), frame.choices[0].text, frame.choices[0].finish_reason)
        for frame in frames
    ] == [(_SAY_HI_PROMPT_IDS, None, None), (None, "Hi", None), (None, None, "length")]


def test_text_completion_stream_keeps_a_finish_frame_but_hides_the_usage_the_proxy_asked_for() -> None:
    finish_with_usage: Final = ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")],
        usage=Usage(prompt_tokens=27, completion_tokens=5, total_tokens=32),
    )
    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=iter((finish_with_usage,)),
        model="claude-haiku-4-5",
        stream_options={"include_usage": True},
        usage_injected_by_proxy=True,
    )

    frames: Final = list(wrapper)

    assert [(frame.choices[0].finish_reason, frame.usage) for frame in frames] == [("stop", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_stream", (False, True))
async def test_text_completion_stream_hides_the_empty_prompt_filter_frame_when_the_proxy_asked_for_usage(
    async_stream: bool,
) -> None:
    prompt_filter_frame: Final = ModelResponseStream(id="", choices=[])
    upstream: Final = (prompt_filter_frame, *_stream_with_trailing_usage_chunk())

    async def chunks() -> AsyncIterator[ModelResponseStream]:
        for chunk in upstream:
            yield chunk

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=chunks() if async_stream else iter(upstream),
        model="gpt-5.4-mini",
        stream_options={"include_usage": True},
        usage_injected_by_proxy=True,
    )
    frames: Final = [frame async for frame in wrapper] if async_stream else list(wrapper)

    assert [(frame.choices[0].text, frame.choices[0].finish_reason) for frame in frames] == [
        ("Hi", None),
        (None, "length"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("read_first_chunk", (False, True))
async def test_async_text_completion_early_close_closes_provider_stream_before_callback(
    read_first_chunk: bool,
) -> None:
    events: Final[list[str]] = []

    class ProviderStream:
        def __init__(self) -> None:
            self._items = iter(_stream_with_trailing_usage_chunk())

        def __aiter__(self) -> "ProviderStream":
            return self

        async def __anext__(self) -> ModelResponseStream:
            try:
                return next(self._items)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def aclose(self) -> None:
            events.append("provider_closed")

    async def on_aclose() -> None:
        events.append("callback_ran")

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=_async_streaming(ProviderStream(), "test-model", None, _DEPLOYMENT_PARAMS),
        model="test-model",
    )
    wrapper.set_async_close_callback(on_aclose)

    if read_first_chunk:
        frame: Final = await anext(wrapper)
        assert frame.choices[0].text == "Hi"

    await wrapper.aclose()

    assert events == ["provider_closed", "callback_ran"]


@pytest.mark.asyncio
async def test_async_text_completion_cancel_closes_provider_stream() -> None:
    waiting: Final = asyncio.Event()
    closed: Final[list[bool]] = []

    class BlockedProviderStream:
        def __aiter__(self) -> "BlockedProviderStream":
            return self

        async def __anext__(self) -> ModelResponseStream:
            waiting.set()
            await asyncio.Event().wait()
            raise StopAsyncIteration

        async def aclose(self) -> None:
            closed.append(True)

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=_async_streaming(BlockedProviderStream(), "test-model", None, _DEPLOYMENT_PARAMS),
        model="test-model",
    )
    reader: Final = asyncio.create_task(anext(wrapper))
    await waiting.wait()
    reader.cancel()

    with pytest.raises(asyncio.CancelledError):
        await reader

    assert closed == [True]


@pytest.mark.asyncio
async def test_async_text_completion_end_ignores_provider_close_error() -> None:
    closed: Final[list[bool]] = []

    class FailingCloseProviderStream:
        def __init__(self) -> None:
            self._items = iter(_stream_with_trailing_usage_chunk()[:1])

        def __aiter__(self) -> "FailingCloseProviderStream":
            return self

        async def __anext__(self) -> ModelResponseStream:
            try:
                return next(self._items)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def aclose(self) -> None:
            closed.append(True)
            raise RuntimeError("close failed")

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=_async_streaming(FailingCloseProviderStream(), "test-model", None, _DEPLOYMENT_PARAMS),
        model="test-model",
    )
    frames: Final = [frame async for frame in wrapper]

    assert [frame.choices[0].text for frame in frames] == ["Hi"]
    assert closed == [True]


@pytest.mark.asyncio
async def test_async_text_completion_early_close_awaits_async_close_method() -> None:
    events: Final[list[str]] = []

    class AsyncCloseProviderStream:
        def __init__(self) -> None:
            self._items = iter(_stream_with_trailing_usage_chunk())

        def __aiter__(self) -> "AsyncCloseProviderStream":
            return self

        async def __anext__(self) -> ModelResponseStream:
            try:
                return next(self._items)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def close(self) -> None:
            events.append("provider_async_closed")

    async def on_aclose() -> None:
        events.append("callback_ran")

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=_async_streaming(AsyncCloseProviderStream(), "test-model", None, _DEPLOYMENT_PARAMS),
        model="test-model",
    )
    wrapper.set_async_close_callback(on_aclose)

    frame: Final = await anext(wrapper)
    assert frame.choices[0].text == "Hi"
    await wrapper.aclose()

    assert events == ["provider_async_closed", "callback_ran"]


@pytest.mark.asyncio
async def test_async_text_completion_close_during_startup_cancels_in_flight_response() -> None:
    started: Final = asyncio.Event()
    cancelled: Final[list[bool]] = []

    async def pending_provider_stream() -> AsyncIterator[ModelResponseStream]:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        raise AssertionError("unreachable")

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=_async_streaming(pending_provider_stream(), "test-model", None, _DEPLOYMENT_PARAMS),
        model="test-model",
    )
    reader: Final = asyncio.create_task(anext(wrapper))
    await started.wait()
    await wrapper.aclose()

    with pytest.raises(StopAsyncIteration):
        await reader

    assert cancelled == [True]


@pytest.mark.asyncio
async def test_async_text_completion_cancel_during_startup_cancels_in_flight_response() -> None:
    started: Final = asyncio.Event()
    cancelled: Final[list[bool]] = []

    async def pending_provider_stream() -> AsyncIterator[ModelResponseStream]:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        raise AssertionError("unreachable")

    wrapper: Final = TextCompletionStreamWrapper(
        completion_stream=_async_streaming(pending_provider_stream(), "test-model", None, _DEPLOYMENT_PARAMS),
        model="test-model",
    )
    reader: Final = asyncio.create_task(anext(wrapper))
    await started.wait()
    reader.cancel()

    with pytest.raises(asyncio.CancelledError):
        await reader

    assert cancelled == [True]
