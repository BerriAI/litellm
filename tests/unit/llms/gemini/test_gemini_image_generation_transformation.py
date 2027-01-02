from collections.abc import Mapping
from typing import Final
from unittest.mock import Mock

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.exceptions import UnprocessableEntityError
from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.gemini.image_generation.transformation import GoogleImageGenConfig
from litellm.types.utils import ImageResponse


def test_gemini_image_generation_request_uses_shared_generation_config():
    config = GoogleImageGenConfig()

    request = config.transform_image_generation_request(
        model="gemini-3.1-flash-image-preview",
        prompt="Generate a simple app icon",
        optional_params={
            "sampleCount": 2,
            "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
        },
        litellm_params={},
        headers={},
    )

    assert request["contents"][0]["parts"] == [{"text": "Generate a simple app icon"}]
    assert request["generationConfig"] == {
        "response_modalities": ["IMAGE", "TEXT"],
        "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
    }


def test_gemini_image_generation_map_openai_params_maps_n_size_and_image_config():
    config = GoogleImageGenConfig()

    mapped = config.map_openai_params(
        non_default_params={
            "n": 2,
            "size": "768x1376",
            "imageConfig": {"aspectRatio": "1:1", "imageSize": "512"},
        },
        optional_params={},
        model="gemini-3.1-flash-image-preview",
        drop_params=False,
    )

    assert mapped == {
        "sampleCount": 2,
        "imageConfig": {"aspectRatio": "1:1", "imageSize": "512"},
    }


def test_gemini_image_generation_usage_includes_chat_token_details():
    config = GoogleImageGenConfig()
    raw_response = httpx.Response(
        status_code=200,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "fake-image",
                                }
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 35,
                "candidatesTokenCount": 1716,
                "totalTokenCount": 1751,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 30},
                    {"modality": "IMAGE", "tokenCount": 5},
                ],
                "candidatesTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 213},
                    {"modality": "IMAGE", "tokenCount": 1120},
                ],
            },
        },
    )

    result = config.transform_image_generation_response(
        model="gemini-3.1-flash-image-preview",
        raw_response=raw_response,
        model_response=ImageResponse(data=[]),
        logging_obj=None,
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    usage = result.model_dump()["usage"]

    assert usage["input_tokens"] == 35
    assert usage["output_tokens"] == 1716
    assert usage["prompt_tokens"] == 35
    assert usage["completion_tokens"] == 1716
    assert usage["prompt_tokens_details"]["image_tokens"] == 5
    assert usage["completion_tokens_details"]["text_tokens"] == 596
    assert usage["completion_tokens_details"]["image_tokens"] == 1120
    assert usage["output_tokens_details"]["text_tokens"] == 596
    assert usage["output_tokens_details"]["image_tokens"] == 1120

    logging_usage = StandardLoggingPayloadSetup.get_usage_as_dict(
        response_obj=result.model_dump()
    )
    assert logging_usage["completion_tokens_details"]["text_tokens"] == 596
    assert logging_usage["completion_tokens_details"]["image_tokens"] == 1120


def test_gemini_image_generation_web_search_options_maps_to_google_search_tool():
    config = GoogleImageGenConfig()

    mapped = config.map_openai_params(
        non_default_params={"web_search_options": {}},
        optional_params={},
        model="gemini-3.1-flash-image-preview",
        drop_params=False,
    )

    assert "tools" in mapped
    assert mapped["tools"] == [{"googleSearch": {}}]

    request = config.transform_image_generation_request(
        model="gemini-3.1-flash-image-preview",
        prompt="Generate an image of the latest iPhone",
        optional_params=mapped,
        litellm_params={},
        headers={},
    )

    assert request["tools"] == [{"googleSearch": {}}]


def test_gemini_image_generation_openai_web_search_tool_maps_to_google_search():
    config = GoogleImageGenConfig()

    mapped = config.map_openai_params(
        non_default_params={"tools": [{"type": "web_search"}]},
        optional_params={},
        model="gemini-3.1-flash-image-preview",
        drop_params=False,
    )

    assert mapped["tools"] == [{"googleSearch": {}}]

    request = config.transform_image_generation_request(
        model="gemini-3.1-flash-image-preview",
        prompt="Generate an image of the latest iPhone",
        optional_params=mapped,
        litellm_params={},
        headers={},
    )

    assert request["tools"] == [{"googleSearch": {}}]


def test_gemini_image_generation_dedupes_search_tools_from_tools_and_web_search_options():
    config = GoogleImageGenConfig()

    mapped = config.map_openai_params(
        non_default_params={
            "tools": [{"type": "web_search"}],
            "web_search_options": {},
        },
        optional_params={},
        model="gemini-3.1-flash-image-preview",
        drop_params=False,
    )

    assert mapped["tools"] == [{"googleSearch": {}}]


def test_gemini_image_generation_preserves_tool_config_side_effect():
    config = GoogleImageGenConfig()

    mapped = config.map_openai_params(
        non_default_params={
            "tools": [{"googleMaps": {"latitude": 37.7, "longitude": -122.4}}]
        },
        optional_params={},
        model="gemini-3.1-flash-image-preview",
        drop_params=False,
    )

    assert mapped["tools"] == [{"googleMaps": {}}]
    assert mapped["toolConfig"] == {
        "retrievalConfig": {"latLng": {"latitude": 37.7, "longitude": -122.4}}
    }

    request = config.transform_image_generation_request(
        model="gemini-3.1-flash-image-preview",
        prompt="Generate an image of a coffee shop nearby",
        optional_params=mapped,
        litellm_params={},
        headers={},
    )

    assert request["tools"] == [{"googleMaps": {}}]
    assert request["toolConfig"] == {
        "retrievalConfig": {"latLng": {"latitude": 37.7, "longitude": -122.4}}
    }


def test_gemini_image_generation_preserves_unspecified_output_modality():
    config = GoogleImageGenConfig()
    raw_response = httpx.Response(
        status_code=200,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "fake-image",
                                }
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 35,
                "candidatesTokenCount": 1716,
                "totalTokenCount": 1751,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 35}],
            },
        },
    )

    result = config.transform_image_generation_response(
        model="gemini-3.1-flash-image-preview",
        raw_response=raw_response,
        model_response=ImageResponse(data=[]),
        logging_obj=None,
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    usage = result.model_dump()["usage"]
    assert usage["completion_tokens_details"] == {}
    assert usage["output_tokens"] == 1716


def test_gemini_image_generation_response_tracks_web_search_requests():
    config = GoogleImageGenConfig()
    raw_response = httpx.Response(
        status_code=200,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "fake-image",
                                }
                            }
                        ]
                    },
                    "groundingMetadata": {
                        "webSearchQueries": ["latest iphone", "iphone colors"]
                    },
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 35,
                "candidatesTokenCount": 1716,
                "totalTokenCount": 1751,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 35}],
            },
        },
    )

    result = config.transform_image_generation_response(
        model="gemini-3.1-flash-image-preview",
        raw_response=raw_response,
        model_response=ImageResponse(data=[]),
        logging_obj=None,
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert result.usage.web_search_requests == 2


def test_gemini_image_generation_response_without_grounding_has_no_web_search_requests():
    config = GoogleImageGenConfig()
    raw_response = httpx.Response(
        status_code=200,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "fake-image",
                                }
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 35,
                "candidatesTokenCount": 1716,
                "totalTokenCount": 1751,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 35}],
            },
        },
    )

    result = config.transform_image_generation_response(
        model="gemini-3.1-flash-image-preview",
        raw_response=raw_response,
        model_response=ImageResponse(data=[]),
        logging_obj=None,
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert getattr(result.usage, "web_search_requests", None) is None


def test_image_model_without_gemini_in_its_name_uses_the_generate_content_api():
    config: Final = GoogleImageGenConfig()
    model: Final = "next-image-model"

    url: Final = config.get_complete_url(
        api_base="https://generativelanguage.test/v1beta",
        api_key="test-key",
        model=model,
        optional_params={},
        litellm_params={},
    )
    params: Final = config.map_openai_params({"n": 2, "size": "1024x1024"}, {}, model, drop_params=False)
    request: Final = config.transform_image_generation_request(
        model=model, prompt="a lighthouse", optional_params=params, litellm_params={}, headers={}
    )
    response: Final = _transform_response(
        model, {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}}]}
    )

    assert url == "https://generativelanguage.test/v1beta/models/next-image-model:generateContent"
    assert request["contents"] == [{"parts": [{"text": "a lighthouse"}]}]
    assert "instances" not in request
    assert params["imageConfig"]["aspectRatio"] == "1:1"
    assert [image.b64_json for image in response.data] == ["aW1n"]


def _transform_response(model: str, payload: object) -> ImageResponse:
    return GoogleImageGenConfig().transform_image_generation_response(
        model=model,
        raw_response=httpx.Response(200, json=payload),
        model_response=ImageResponse(data=[]),
        logging_obj=Mock(),
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        ("gemini-3.1-flash-image-preview", {"usageMetadata": "not an object"}),
        ("gemini-3.1-flash-image-preview", {"usageMetadata": ["not an object"]}),
        ("gemini-3.1-flash-image-preview", ["not an object"]),
        ("gemini-3.1-flash-image-preview", "not an object"),
    ],
)
def test_image_generation_response_rejects_malformed_payloads_without_echoing_them(model: str, payload: object):
    with pytest.raises(ValidationError) as exc_info:
        _transform_response(model, payload)

    assert "input_value" not in str(exc_info.value)


_GEMINI_IMAGE_MODEL = "gemini-3.1-flash-image-preview"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"candidates": []},
        {"candidates": ""},
        {"candidates": {}},
        {"candidates": [{}]},
        {"candidates": [{"content": {}}]},
        {"candidates": [{"content": {"parts": ""}}]},
        {"candidates": [{"content": {"parts": "plain text"}}]},
        {"candidates": [{"content": {"parts": {"text": "only text"}}}]},
        {"candidates": [{"content": {"parts": [{"text": "only text"}, "plain text", ["text"], [], ""]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png"}}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": "no image"}, {"inlineData": ["mimeType"]}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": ""}, {"inlineData": []}, {"inlineData": {}}]}}]},
        {"candidates": [{"content": {"parts": [{"inline_data": {"data": "snake-case-is-not-read"}}]}}]},
    ],
)
def test_gemini_image_generation_response_without_inline_image_data_is_unprocessable(payload: object):
    with pytest.raises(UnprocessableEntityError):
        _transform_response(_GEMINI_IMAGE_MODEL, payload)


def test_gemini_image_generation_response_keeps_image_order_and_thought_signatures():
    result = _transform_response(
        _GEMINI_IMAGE_MODEL,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "caption"},
                            {"inlineData": {"mimeType": "image/png", "data": "first"}, "thoughtSignature": "sig-1"},
                            "plain text",
                        ]
                    }
                },
                {
                    "content": {
                        "parts": [
                            {"inlineData": {"data": "second"}},
                            {"inlineData": {"data": None}, "thoughtSignature": ""},
                            {"inlineData": {"data": "fourth"}, "thoughtSignature": {"nested": ["sig"]}},
                        ]
                    }
                },
            ]
        },
    )

    assert [(image.b64_json, image.provider_specific_fields) for image in result.data or []] == [
        ("first", {"thought_signature": "sig-1"}),
        ("second", None),
        (None, None),
        ("fourth", {"thought_signature": {"nested": ["sig"]}}),
    ]


@pytest.mark.parametrize(
    "payload",
    [
        ["gemini-secret"],
        "gemini-secret",
        {"candidates": None},
        {"candidates": 7},
        {"candidates": "gemini-secret"},
        {"candidates": ["gemini-secret"]},
        {"candidates": [{"content": None}]},
        {"candidates": [{"content": "gemini-secret"}]},
        {"candidates": [{"content": ["gemini-secret"]}]},
        {"candidates": [{"content": {"parts": None}}]},
        {"candidates": [{"content": {"parts": [None]}}]},
        {"candidates": [{"content": {"parts": [7]}}]},
        {"candidates": [{"content": {"parts": ["inlineData gemini-secret"]}}]},
        {"candidates": [{"content": {"parts": [["inlineData", "gemini-secret"]]}}]},
        {"candidates": [{"content": {"parts": {"inlineData": "gemini-secret"}}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": None}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": 7}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": "data gemini-secret"}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": ["data", "gemini-secret"]}]}}]},
    ],
)
def test_gemini_image_generation_response_rejects_malformed_candidates_without_echoing_them(payload: object):
    with pytest.raises(ValidationError) as exc_info:
        _transform_response(_GEMINI_IMAGE_MODEL, payload)

    assert "gemini-secret" not in str(exc_info.value)


def _rejection_text(payload: object) -> str:
    with pytest.raises(ValidationError) as exc_info:
        _transform_response(_GEMINI_IMAGE_MODEL, payload)

    return str(exc_info.value)


@pytest.mark.parametrize("position", [403, 429])
@pytest.mark.parametrize("malformed_entry", [None, 7, "inlineData"])
def test_gemini_image_generation_response_rejection_text_is_the_same_wherever_the_malformed_entry_sits(
    position: int, malformed_entry: object
):
    late_parts = [*[{"text": "caption"}] * position, malformed_entry]
    late_candidates = [*[{"finishReason": "STOP"}] * position, malformed_entry]

    assert _rejection_text({"candidates": [{"content": {"parts": late_parts}}]}) == _rejection_text(
        {"candidates": [{"content": {"parts": [malformed_entry]}}]}
    )
    assert _rejection_text({"candidates": late_candidates}) == _rejection_text({"candidates": [malformed_entry]})


_SENT_JSON: Final = TypeAdapter(dict[str, object])
_GEMINI_IMAGE_REPLY: Final = {
    "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}}]
}
_GEMINI_IMAGE_ROUTES: Final = ("gemini/gemini-3.1-flash-image", "vertex_ai/gemini-3.1-flash-image")


def _sent_generation_request(model: str, **params: object) -> Mapping[str, object]:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: MockTransport hands each request to a callback

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=_GEMINI_IMAGE_REPLY)

    litellm.image_generation(
        model=model,
        prompt="a lighthouse",
        api_key="test-key",
        api_base="https://google.invalid/v1beta",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reply))),
        **params,
    )
    return _SENT_JSON.validate_json(sent[0].content)


def _sent_image_config(model: str, **params: object) -> object:
    return _SENT_JSON.validate_python(_sent_generation_request(model, **params)["generationConfig"]).get("imageConfig")


@pytest.mark.parametrize("model", _GEMINI_IMAGE_ROUTES)
@pytest.mark.parametrize(
    ("param", "value"),
    (
        ("size", "not-a-size"),
        ("imageConfig", "banana"),
        ("imageConfig", [1, 2]),
        ("image_config", '"9:16"'),
        ("background", "transparent"),
        ("moderation", "low"),
        ("output_compression", 50),
    ),
)
def test_gemini_image_generation_refuses_a_value_gemini_cannot_use_unless_dropping_params(
    model: str, param: str, value: object
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match=f"`{param}`"):
        _sent_generation_request(model, **{param: value})

    assert _sent_image_config(model, **{param: value}, drop_params=True) is None


@pytest.mark.parametrize("model", _GEMINI_IMAGE_ROUTES)
@pytest.mark.parametrize(
    ("param", "value"),
    (("background", "auto"), ("background", "opaque"), ("moderation", "auto"), ("output_compression", 100)),
)
def test_gemini_image_generation_leaves_out_an_openai_default_that_changes_nothing(
    model: str, param: str, value: object
) -> None:
    request: Final = _sent_generation_request(model, **{param: value})

    assert param not in str(request)
    assert "imageConfig" not in _SENT_JSON.validate_python(request["generationConfig"])


@pytest.mark.parametrize("model", _GEMINI_IMAGE_ROUTES)
@pytest.mark.parametrize(
    ("params", "image_config"),
    (
        ({"size": "2048x2048", "imageConfig": {"aspectRatio": "9:16"}}, {"aspectRatio": "9:16", "imageSize": "2K"}),
        ({"size": "2048x2048", "imageConfig": '{"aspect_ratio": "9:16"}'}, {"aspectRatio": "9:16", "imageSize": "2K"}),
        ({"aspect_ratio": "9:16", "image_size": "2K"}, {"aspectRatio": "9:16", "imageSize": "2K"}),
        ({"size": "2048x2048", "aspectRatio": "9:16"}, {"aspectRatio": "9:16", "imageSize": "2K"}),
        (
            {"imageConfig": {"aspectRatio": "1:1"}, "imageSize": "4K", "aspectRatio": "9:16"},
            {"aspectRatio": "9:16", "imageSize": "4K"},
        ),
        ({"size": "auto"}, None),
    ),
)
def test_gemini_image_generation_merges_size_image_config_and_flat_settings(
    model: str, params: Mapping[str, object], image_config: object
) -> None:
    assert _sent_image_config(model, **params) == image_config


_UNLISTED_IMAGE_ROUTES: Final = ("gemini/gemini-unlisted-image", "vertex_ai/gemini-unlisted-image")


@pytest.mark.parametrize("model", _UNLISTED_IMAGE_ROUTES)
@pytest.mark.parametrize(
    ("params", "image_config"),
    (
        ({"aspect_ratio": "landscape_16_9"}, None),
        ({"aspectRatio": 1.5}, None),
        ({"image_size": "3K"}, None),
        ({"image_config": {"aspect_ratio": "banana"}}, None),
        ({"imageConfig": {"aspectRatio": "banana", "imageSize": "2K"}}, {"imageSize": "2K"}),
        ({"size": "2048x2048", "aspect_ratio": "banana"}, {"aspectRatio": "1:1", "imageSize": "2K"}),
        ({"size": "2048x2048", "imageConfig": {"aspectRatio": "banana"}}, {"aspectRatio": "1:1", "imageSize": "2K"}),
        ({"image_size": "1536x1024", "aspect_ratio": "3:2"}, {"imageSize": "1536x1024"}),
        ({"image_size": "2k", "aspect_ratio": "1:8"}, {"aspectRatio": "1:8", "imageSize": "2k"}),
    ),
)
def test_gemini_image_generation_drops_only_a_malformed_setting_for_a_model_without_listed_limits(
    model: str, params: Mapping[str, object], image_config: object
) -> None:
    assert _sent_image_config(model, **params, drop_params=True) == image_config


@pytest.mark.parametrize("model", _UNLISTED_IMAGE_ROUTES)
def test_gemini_image_generation_sends_an_unknown_aspect_ratio_as_asked_without_drop_params(model: str) -> None:
    assert _sent_image_config(model, aspect_ratio="landscape_16_9", image_size="3K") == {
        "aspectRatio": "landscape_16_9",
        "imageSize": "3K",
    }


def _list_image_limits(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    aspect_ratios: tuple[str, ...],
    image_sizes: tuple[str, ...] = ("512", "1K", "2K"),
    custom_image_size: bool = False,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": model.split("/", 1)[0],
            "mode": "image_generation",
            "gemini_image_aspect_ratios": list(aspect_ratios),
            "gemini_image_sizes": list(image_sizes),
            "gemini_supports_custom_image_size": custom_image_size,
        },
    )


@pytest.mark.parametrize(
    ("params", "image_config"),
    (
        ({"aspect_ratio": "1:8", "image_size": "4K"}, None),
        ({"aspect_ratio": "16:9", "image_size": "2k"}, {"aspectRatio": "16:9", "imageSize": "2k"}),
        ({"image_size": "512px"}, {"imageSize": "512px"}),
        ({"image_size": "1536x1024"}, None),
        ({"imageConfig": {"aspectRatio": "1:8", "imageSize": "8K"}}, None),
        ({"size": "4096x4096", "image_size": "4K"}, {"aspectRatio": "1:1", "imageSize": "4K"}),
    ),
)
def test_gemini_image_generation_drops_a_setting_the_models_cost_map_row_does_not_list_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, params: Mapping[str, object], image_config: object
) -> None:
    _list_image_limits(monkeypatch, "gemini/gemini-listed-image", ("1:1", "16:9"))

    assert _sent_image_config("gemini/gemini-listed-image", **params, drop_params=True) == image_config
    assert _sent_image_config("gemini/gemini-listed-image", **params) is not None


@pytest.mark.parametrize("aspect_ratios", ((), ("2:1",)), ids=("empty", "only-unknown"))
def test_gemini_image_generation_sends_no_aspect_ratio_a_models_row_does_not_list(
    monkeypatch: pytest.MonkeyPatch, aspect_ratios: tuple[str, ...]
) -> None:
    _list_image_limits(monkeypatch, "gemini/gemini-listed-image", aspect_ratios)

    assert (
        _sent_image_config("gemini/gemini-listed-image", aspect_ratio="16:9", drop_params=True),
        _sent_image_config("gemini/gemini-listed-image", size="1536x1024", image_size="1K", drop_params=True),
        _sent_image_config("gemini/gemini-listed-image", aspect_ratio="16:9"),
    ) == (None, {"imageSize": "1K"}, {"aspectRatio": "16:9"})


def test_gemini_image_generation_reads_the_limits_of_the_route_it_serves(monkeypatch: pytest.MonkeyPatch) -> None:
    _list_image_limits(monkeypatch, "gemini/gemini-listed-image", ("1:1",))
    _list_image_limits(monkeypatch, "vertex_ai/gemini-listed-image", ("1:1", "1:8"))

    assert _sent_image_config("gemini/gemini-listed-image", aspect_ratio="1:8", drop_params=True) is None
    assert _sent_image_config("vertex_ai/gemini-listed-image", aspect_ratio="1:8", drop_params=True) == {
        "aspectRatio": "1:8"
    }


@pytest.mark.parametrize("model", _UNLISTED_IMAGE_ROUTES)
@pytest.mark.parametrize(
    ("params", "image_config"),
    (
        ({"size": "1024x1024", "imageConfig": {"imageSize": "1536x1024"}}, {"imageSize": "1536x1024"}),
        ({"size": "1024x1024", "image_size": "1536x1024"}, {"imageSize": "1536x1024"}),
        ({"aspect_ratio": "3:2", "image_size": "1536x1024"}, {"aspectRatio": "3:2", "imageSize": "1536x1024"}),
        ({"size": "1024x1024", "image_size": "2K"}, {"aspectRatio": "1:1", "imageSize": "2K"}),
    ),
)
def test_gemini_image_generation_leaves_the_size_derived_aspect_ratio_out_beside_a_pixel_image_size(
    model: str, params: Mapping[str, object], image_config: object
) -> None:
    assert _sent_image_config(model, **params) == image_config


@pytest.mark.parametrize(
    ("custom_image_size", "image_config"),
    ((True, {"imageSize": "1536x1024"}), (False, {"aspectRatio": "3:2", "imageSize": "1536x1024"})),
)
def test_gemini_image_generation_keeps_the_size_derived_aspect_ratio_when_the_model_takes_no_pixel_size(
    monkeypatch: pytest.MonkeyPatch, custom_image_size: bool, image_config: object
) -> None:
    _list_image_limits(monkeypatch, "gemini/gemini-listed-image", ("1:1", "3:2"), custom_image_size=custom_image_size)

    assert _sent_image_config("gemini/gemini-listed-image", size="1536x1024", image_size="1536x1024") == image_config


@pytest.mark.parametrize("prefix", ("gemini/", "vertex_ai/"))
def test_gemini_image_generation_maps_a_size_onto_an_aspect_ratio_the_models_row_lists(
    monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    _list_image_limits(monkeypatch, f"{prefix}gemini-listed-image", ("1:1", "16:9"))

    assert _sent_image_config(f"{prefix}gemini-listed-image", size="1024x4096") == {
        "aspectRatio": "1:1",
        "imageSize": "2K",
    }


def test_gemini_image_generation_drops_every_image_size_when_the_models_row_lists_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _list_image_limits(monkeypatch, "gemini/gemini-listed-image", ("1:1",), image_sizes=())

    assert _sent_image_config("gemini/gemini-listed-image", image_size="2K", drop_params=True) is None
    assert _sent_image_config("gemini/gemini-listed-image", image_size="2K") == {"imageSize": "2K"}
