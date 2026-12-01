import pytest

from litellm.types.logged_response import (
    LoggedChatResponse,
    LoggedItemsResponse,
    LoggedOtherResponse,
    LoggedTextResponse,
    logged_response_to_wire,
    parse_logged_response,
)

CHAT_RESPONSE: dict[str, object] = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "model": "some-model",
    "service_tier": None,
    "system_fingerprint": "fp",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "hi"},
            "provider_specific_fields": {"citations": ["a"]},
        },
        {"index": 1, "finish_reason": None, "message": "not a mapping"},
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 2},
}


def test_chat_response_lifts_known_keys_and_keeps_the_rest_in_extra() -> None:
    logged = parse_logged_response(CHAT_RESPONSE)

    assert isinstance(logged, LoggedChatResponse)
    assert (logged.id, logged.model, logged.service_tier) == ("chatcmpl-1", "some-model", None)
    assert logged.usage == {"prompt_tokens": 1, "completion_tokens": 2}
    assert dict(logged.extra) == {"object": "chat.completion", "service_tier": None, "system_fingerprint": "fp"}
    first, second = logged.choices
    assert (first.message, first.finish_reason) == ({"role": "assistant", "content": "hi"}, "stop")
    assert dict(first.extra) == {"index": 0, "provider_specific_fields": {"citations": ["a"]}}
    assert (second.message, second.finish_reason) == (None, None)
    assert dict(second.extra) == {"index": 1, "finish_reason": None, "message": "not a mapping"}


SHAPES: list[tuple[object, type]] = [
    ("plain text", LoggedTextResponse),
    ([{"embedding": [0.1]}, "x"], LoggedItemsResponse),
    ({"data": [{"url": "u"}], "created": 1}, LoggedOtherResponse),
    ({"choices": "not a list", "id": "x"}, LoggedOtherResponse),
    ({"choices": [{"message": {}}, "not a mapping"]}, LoggedOtherResponse),
    ({"choices": []}, LoggedChatResponse),
    (CHAT_RESPONSE, LoggedChatResponse),
]


@pytest.mark.parametrize(("response", "kind"), SHAPES)
def test_every_shape_gets_one_tag_and_splats_back_to_the_value_it_came_from(response: object, kind: type) -> None:
    logged = parse_logged_response(response)

    assert logged is not None
    assert type(logged) is kind
    assert logged_response_to_wire(logged) == response


@pytest.mark.parametrize("response", [None, 3, 1.5, True])
def test_a_value_that_is_not_text_a_list_or_a_mapping_has_no_typed_view(response: object) -> None:
    assert parse_logged_response(response) is None
