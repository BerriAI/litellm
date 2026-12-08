import pytest

from litellm.types.logged_response import (
    LoggedChatResponse,
    LoggedEmbeddingResponse,
    LoggedImageResponse,
    LoggedItemsResponse,
    LoggedOtherResponse,
    LoggedRerankResponse,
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
    ({"data": [{"url": "u"}, {"b64_json": "b", "revised_prompt": "p"}], "created": 1}, LoggedImageResponse),
    ({"data": [{"url": "u"}, {"embedding": [0.1]}]}, LoggedOtherResponse),
    ({"data": [], "object": "list"}, LoggedOtherResponse),
    (
        {"data": [{"embedding": [0.1, 0.2], "index": 0}, {"embedding": "YmFzZTY0"}], "model": "m"},
        LoggedEmbeddingResponse,
    ),
    ({"data": [{"embedding": [0.1]}, "x"]}, LoggedOtherResponse),
    ({"data": [{"embedding": [], "index": 0}]}, LoggedEmbeddingResponse),
    ({"data": [{"embedding": None, "index": 0}]}, LoggedOtherResponse),
    ({"id": "r", "results": [{"index": 1, "relevance_score": 0.9, "document": {"text": "t"}}]}, LoggedRerankResponse),
    ({"results": [{"index": 1}]}, LoggedOtherResponse),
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


def test_embedding_image_and_rerank_lift_their_known_keys_and_keep_the_rest_in_extra() -> None:
    embedding = parse_logged_response(
        {
            "object": "list",
            "model": "m",
            "usage": {"prompt_tokens": 3},
            "data": [{"embedding": [0.1, 0.2], "index": True}],
        }
    )
    image = parse_logged_response({"created": 7, "background": "auto", "data": [{"url": "u", "revised_prompt": 3}]})
    rerank = parse_logged_response(
        {"id": "r", "meta": {"tokens": 1}, "results": [{"index": 2, "relevance_score": 0.5, "document": {"text": "t"}}]}
    )

    assert isinstance(embedding, LoggedEmbeddingResponse)
    assert (embedding.model, embedding.usage, dict(embedding.extra)) == ("m", {"prompt_tokens": 3}, {"object": "list"})
    assert (embedding.data[0].embedding, embedding.data[0].index) == ([0.1, 0.2], None)
    assert dict(embedding.data[0].extra) == {"index": True}
    assert isinstance(image, LoggedImageResponse)
    assert (image.created, dict(image.extra)) == (7, {"background": "auto"})
    assert (image.data[0].url, image.data[0].revised_prompt, dict(image.data[0].extra)) == (
        "u",
        None,
        {"revised_prompt": 3},
    )
    assert isinstance(rerank, LoggedRerankResponse)
    assert (rerank.id, rerank.meta, dict(rerank.extra)) == ("r", {"tokens": 1}, {})
    assert (rerank.results[0].index, rerank.results[0].relevance_score) == (2, 0.5)
    assert dict(rerank.results[0].extra) == {"document": {"text": "t"}}
