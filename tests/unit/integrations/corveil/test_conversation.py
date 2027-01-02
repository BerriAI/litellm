import json
from typing import Final

import pytest

import litellm
from litellm.constants import SESSION_ID_GENERATED_METADATA_KEY
from litellm.integrations.corveil.conversation import (
    caller_conversation_id,
    compacted_messages,
    conversation_after,
    logged_request,
)

NOW = 1_760_000_000.0
MAX_CHARS = 2000
UNLISTED_MODEL = "corveil-test-model-not-in-the-price-map"


def _payload(model: str, cost: object, **fields: object) -> dict[str, object]:
    return {
        "trace_id": "conv",
        "messages": [{"role": "user", "content": "hi"}],
        "model": model,
        "custom_llm_provider": "openai",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "response_cost": cost,
        **fields,
    }


def _cost(payload: dict[str, object]) -> float | None:
    request = logged_request(payload, "conv", NOW, MAX_CHARS)
    assert request is not None
    return request.cost


def test_zero_cost_counts_only_for_a_model_the_price_map_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(litellm.model_cost, "corveil-test-free-model", {"input_cost_per_token": 0.0})

    assert _cost(_payload("corveil-test-free-model", 0.0)) == 0.0
    assert _cost(_payload(UNLISTED_MODEL, 0.0)) is None


def test_a_cost_litellm_could_not_compute_is_unknown() -> None:
    failure = {"error_str": "This model isn't mapped yet.", "model": UNLISTED_MODEL}

    assert _cost(_payload(UNLISTED_MODEL, 0.0, response_cost_failure_debug_info=failure)) is None


@pytest.mark.parametrize("cost", [float("nan"), float("inf"), -1.0, True, "0.5", None])
def test_a_cost_that_is_not_a_real_amount_is_unknown(cost: object) -> None:
    assert _cost(_payload(UNLISTED_MODEL, cost)) is None


def test_a_positive_cost_counts_for_any_model() -> None:
    assert _cost(_payload(UNLISTED_MODEL, 0.25)) == 0.25


def test_unknown_costs_add_no_cost_and_bad_token_counts_add_nothing() -> None:
    priced = logged_request(_payload(UNLISTED_MODEL, 0.25), "conv", NOW, MAX_CHARS)
    unpriced = logged_request(
        _payload(UNLISTED_MODEL, 0.0, prompt_tokens="many", completion_tokens=-3, total_tokens=None),
        "conv",
        NOW,
        MAX_CHARS,
    )
    assert priced is not None
    assert unpriced is not None

    only_unpriced = conversation_after(None, unpriced, NOW)
    both = conversation_after(only_unpriced, priced, NOW)

    assert (only_unpriced.cost, only_unpriced.total_tokens) == (None, 0)
    assert (both.cost, both.total_tokens, both.calls) == (0.25, 15, 2)


def test_a_payload_without_a_conversation_is_ignored() -> None:
    assert logged_request(_payload(UNLISTED_MODEL, 0.1), "", NOW, MAX_CHARS) is None
    assert logged_request(_payload(UNLISTED_MODEL, 0.1, messages=[]), "conv", NOW, MAX_CHARS) is None
    assert logged_request(_payload(UNLISTED_MODEL, 0.1, messages="hi"), "conv", NOW, MAX_CHARS) is None


GENERATED = {SESSION_ID_GENERATED_METADATA_KEY: True}


@pytest.mark.parametrize(
    ("payload", "litellm_params", "expected"),
    [
        # request_correlation_in_logs on: session_id is the caller's, trace_id names one request
        ({"session_id": "conv-s", "trace_id": "request-1"}, {"litellm_session_id": "conv-s"}, "conv-s"),
        # off (the default): the caller's session id is logged as trace_id
        ({"trace_id": "conv-t"}, {"litellm_session_id": "conv-t"}, "conv-t"),
        # the router gives every request a trace id of its own, so a trace id alone names nothing
        ({"trace_id": "request-1"}, {"litellm_trace_id": "request-1"}, ""),
        # the caller named nothing, so trace_id is a fresh id for this request alone
        ({"trace_id": "request-1"}, {}, ""),
        ({"trace_id": "request-1"}, {"litellm_session_id": None, "litellm_trace_id": ""}, ""),
        # missing_session_id: generate minted an id for this one request
        ({"session_id": "minted"}, {"litellm_session_id": "minted", "metadata": GENERATED}, ""),
        ({"trace_id": "minted"}, {"litellm_session_id": "minted", "litellm_metadata": GENERATED}, ""),
        ({}, {"litellm_session_id": "conv-t"}, ""),
    ],
)
def test_only_an_id_the_caller_gave_names_a_conversation(
    payload: dict[str, object], litellm_params: dict[str, object], expected: str
) -> None:
    assert caller_conversation_id(payload, litellm_params) == expected


class _Counted:
    """Message content that counts how often it is turned into JSON."""

    def __init__(self) -> None:
        self.serialized = 0

    def __str__(self) -> str:
        self.serialized += 1
        return "the opening question"


def test_a_replayed_history_is_measured_once_however_many_turns_replay_it() -> None:
    """Clients like Claude Code resend the whole history every turn, so only the turns a request adds are measured."""
    opening: Final = _Counted()
    history: list[dict[str, object]] = [{"role": "user", "content": opening}]
    conversation = None
    for turn in range(5):
        answer = f"answer {turn}"
        response = {"choices": [{"message": {"role": "assistant", "content": answer}}]}
        request = logged_request(_payload("gpt-5", 0.01, messages=history, response=response), "conv", NOW, MAX_CHARS)
        assert request is not None
        conversation = conversation_after(conversation, request, NOW)
        history = [*history, {"role": "assistant", "content": answer}, {"role": "user", "content": f"next {turn}"}]

    assert conversation is not None
    assert (conversation.calls, len(conversation.messages), opening.serialized) == (5, 9, 1)
    whole: Final = len(json.dumps(conversation.messages, default=str)) + len(conversation.final)
    assert conversation.size == whole + len("conv")


def test_tool_output_made_of_text_blocks_is_measured_without_serializing_it() -> None:
    """Agents replay their tool output on every request, so recording it must not re-serialize it each time."""
    marker: Final = _Counted()
    output: Final = {"type": "text", "text": "ls output", "cache_control": marker}
    messages: Final = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [output]}]}]

    kept = [compacted_messages(messages, MAX_CHARS) for _ in range(3)]

    assert marker.serialized == 0
    assert (
        kept[0]
        == kept[2]
        == ({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [output]}]},)
    )


def test_long_tool_output_made_of_blocks_is_cut_as_text_with_its_images_as_placeholders() -> None:
    screenshot: Final = {"type": "image", "source": {"type": "base64", "data": "A" * 50_000}}
    short: Final = [{"type": "text", "text": "a"}, screenshot]
    long: Final = [{"type": "text", "text": "a" * 1500}, screenshot, {"type": "text", "text": "b" * 1500}]

    def tool_content(content: list[dict[str, object]]) -> object:
        message = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}]}
        (kept,) = compacted_messages([message], MAX_CHARS)
        return kept["content"][0]["content"]

    whole: Final = "a" * 1500 + "\n[image]\n" + "b" * 1500
    assert tool_content(short) == [{"type": "text", "text": "a"}, {"type": "text", "text": "[image]"}]
    assert tool_content(long) == whole[:MAX_CHARS] + f"\n[cut {len(whole) - MAX_CHARS} chars]"


@pytest.mark.parametrize(
    ("kind", "placeholder"),
    [
        ("image", "[image]"),
        ("image_url", "[image]"),
        ("image_file", "[image]"),
        ("input_image", "[image]"),
        ("audio", "[audio]"),
        ("audio_url", "[audio_url]"),
        ("input_audio", "[input_audio]"),
        ("video", "[video]"),
        ("video_url", "[video_url]"),
        ("input_video", "[input_video]"),
        ("document", "[document]"),
        ("document_url", "[document_url]"),
        ("file", "[file]"),
        ("input_file", "[input_file]"),
    ],
)
@pytest.mark.parametrize("source", ["https://media.example.com/clip?signature=secret", "data:video/mp4;base64,QUJD"])
def test_no_media_url_or_data_is_kept_in_a_message_or_in_tool_output(kind: str, placeholder: str, source: str) -> None:
    """A media url can be signed or carry the file itself, so neither may reach the transcript."""
    media: Final = {"type": kind, kind: {"url": source}}
    messages: Final = [
        {"role": "user", "content": [{"type": "text", "text": "what is this?"}, media]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [media]}]},
    ]

    asked, tool_turn = compacted_messages(messages, MAX_CHARS)

    assert asked["content"] == [{"type": "text", "text": "what is this?"}, {"type": "text", "text": placeholder}]
    assert tool_turn["content"][0]["content"] == [{"type": "text", "text": placeholder}]
    assert source not in json.dumps([asked, tool_turn])
