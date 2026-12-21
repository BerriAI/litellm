import json
import traceback
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest

import litellm

from litellm.llms.openrouter.common_utils import OpenRouterException
from litellm.llms.openrouter.image_generation import get_openrouter_image_generation_config
from litellm.llms.openrouter.image_generation.images_api_transformation import OpenRouterImagesAPIGenerationConfig
from litellm.types.utils import ImageResponse

IMAGES_API_ONLY_MODEL: Final = "openai/gpt-image-2.6-sunburst"
CHAT_MODEL: Final = "google/gemini-2.5-flash-image"


def _url(model: str, api_base: str | None) -> str:
    return get_openrouter_image_generation_config(model).get_complete_url(
        api_base=api_base, api_key="k", model=model, optional_params={}, litellm_params={}
    )


@pytest.mark.parametrize(
    ("model", "api_base", "expected"),
    [
        (IMAGES_API_ONLY_MODEL, None, "https://openrouter.ai/api/v1/images"),
        (f"openrouter/{IMAGES_API_ONLY_MODEL}", None, "https://openrouter.ai/api/v1/images"),
        (IMAGES_API_ONLY_MODEL, "https://openrouter.ai/api/v1", "https://openrouter.ai/api/v1/images"),
        (IMAGES_API_ONLY_MODEL, "https://proxy.example/api/v1/", "https://proxy.example/api/v1/images"),
        (IMAGES_API_ONLY_MODEL, "https://proxy.example/api/v1/images", "https://proxy.example/api/v1/images"),
        (IMAGES_API_ONLY_MODEL, "https://proxy.example/api/v1/chat/completions", "https://proxy.example/api/v1/images"),
        (
            IMAGES_API_ONLY_MODEL,
            "https://proxy.example/api/v1/chat/completions/",
            "https://proxy.example/api/v1/images",
        ),
        (CHAT_MODEL, None, "https://openrouter.ai/api/v1/chat/completions"),
        (CHAT_MODEL, "https://proxy.example/api/v1", "https://proxy.example/api/v1/chat/completions"),
    ],
)
def test_images_api_only_models_are_sent_to_images_and_the_rest_stay_on_chat(
    model: str, api_base: str | None, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)

    assert _url(model, api_base) == expected


@pytest.mark.parametrize(
    ("model", "endpoints", "expected"),
    [
        ("acme/unlisted-image-model", ["/v1/images/generations"], "https://openrouter.ai/api/v1/images"),
        ("acme/unlisted-image-model", ["/v1/chat/completions"], "https://openrouter.ai/api/v1/chat/completions"),
        ("acme/unlisted-image-model", None, "https://openrouter.ai/api/v1/chat/completions"),
        (IMAGES_API_ONLY_MODEL, ["/v1/chat/completions"], "https://openrouter.ai/api/v1/chat/completions"),
        (IMAGES_API_ONLY_MODEL, [], "https://openrouter.ai/api/v1/images"),
    ],
)
def test_cost_map_supported_endpoints_decide_the_route_before_the_name_list(
    model: str, endpoints: list[str] | None, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    entry: Final = {"litellm_provider": "openrouter", "mode": "image_generation"}
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {f"openrouter/{model}": entry if endpoints is None else {**entry, "supported_endpoints": endpoints}},
    )

    assert _url(model, None) == expected
    assert _url(f"openrouter/{model}", None) == expected


def test_chat_model_request_keeps_the_chat_completions_body() -> None:
    body: Final = get_openrouter_image_generation_config(CHAT_MODEL).transform_image_generation_request(
        model=CHAT_MODEL, prompt="A cabin", optional_params={}, litellm_params={}, headers={}
    )

    assert body == {"model": CHAT_MODEL, "messages": [{"role": "user", "content": "A cabin"}]}


@pytest.mark.parametrize(
    ("non_default_params", "drop_params", "expected"),
    [
        ({"size": "1024x1024"}, False, {"aspect_ratio": "1:1"}),
        ({"size": "1536x1024"}, False, {"aspect_ratio": "3:2"}),
        ({"size": "1024x1792"}, False, {"aspect_ratio": "9:16"}),
        ({"quality": "low"}, False, {"quality": "low"}),
        ({"quality": "standard"}, False, {"quality": "medium"}),
        ({"quality": "hd"}, False, {"quality": "high"}),
        ({"quality": "max"}, False, {"quality": "max"}),
        ({"size": "auto", "quality": "auto", "n": 1}, False, {"n": 1}),
        (
            {"size": "1792x1024", "quality": "medium", "n": 2},
            False,
            {"aspect_ratio": "16:9", "quality": "medium", "n": 2},
        ),
        ({"n": 1, "seed": 7}, False, {"n": 1, "seed": 7}),
        ({"n": 1, "seed": 7}, True, {"n": 1}),
    ],
)
def test_openai_params_become_images_api_fields_in_the_request_body(
    non_default_params: dict[str, object], drop_params: bool, expected: str
) -> None:
    config: Final = get_openrouter_image_generation_config(IMAGES_API_ONLY_MODEL)
    optional_params: Final = config.map_openai_params(
        non_default_params=non_default_params, optional_params={}, model=IMAGES_API_ONLY_MODEL, drop_params=drop_params
    )

    body: Final = config.transform_image_generation_request(
        model=IMAGES_API_ONLY_MODEL, prompt="A cabin", optional_params=optional_params, litellm_params={}, headers={}
    )

    assert body == {"model": IMAGES_API_ONLY_MODEL, "prompt": "A cabin", **expected}


def _transform(payload: object) -> ImageResponse:
    return OpenRouterImagesAPIGenerationConfig().transform_image_generation_response(
        model=IMAGES_API_ONLY_MODEL,
        raw_response=httpx.Response(200, json=payload),
        model_response=ImageResponse(data=[]),
        logging_obj=MagicMock(),
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )


def test_images_api_response_maps_images_usage_and_cost() -> None:
    response: Final = _transform(
        {
            "created": 1,
            "data": [{"b64_json": "aGVsbG8="}, {"url": "https://example.com/a.png", "b64_json": None}, {}],
            "usage": {
                "prompt_tokens": 13,
                "completion_tokens": 664,
                "total_tokens": 677,
                "completion_tokens_details": {"image_tokens": 664},
                "cost": 0.019985,
            },
        }
    )

    assert [(image.b64_json, image.url) for image in response.data] == [
        ("aGVsbG8=", None),
        (None, "https://example.com/a.png"),
    ]
    assert (response.usage.input_tokens, response.usage.output_tokens, response.usage.total_tokens) == (13, 664, 677)
    assert response._hidden_params["additional_headers"]["llm_provider-x-litellm-response-cost"] == 0.019985


@pytest.mark.parametrize("payload", [{}, {"data": []}, {"data": None}, {"data": [{"b64_json": "", "url": None}]}])
def test_images_api_response_without_a_usable_image_has_no_images(payload: object) -> None:
    assert _transform(payload).data == []


@pytest.mark.parametrize(
    "payload", [["not", "an", "object"], {"data": 7}, {"data": ["not an object"]}, {"data": [{"b64_json": 7}]}]
)
def test_malformed_images_api_response_is_wrapped_without_echoing_the_payload(payload: object) -> None:
    with pytest.raises(OpenRouterException) as exc_info:
        _transform(payload)

    assert str(exc_info.value).startswith("Error transforming OpenRouter image generation response: ")
    assert "input_value" not in str(exc_info.value)
    assert exc_info.value.status_code == 500


def test_images_api_response_that_is_not_json_keeps_the_provider_status() -> None:
    with pytest.raises(OpenRouterException) as exc_info:
        OpenRouterImagesAPIGenerationConfig().transform_image_generation_response(
            model=IMAGES_API_ONLY_MODEL,
            raw_response=httpx.Response(502, text="<html>bad gateway</html>"),
            model_response=ImageResponse(data=[]),
            logging_obj=MagicMock(),
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

    assert exc_info.value.status_code == 502


_REPLY_TEXT: Final = "CANARY-REPLY-TEXT"


@pytest.mark.parametrize(
    "usage", [{"prompt_tokens": _REPLY_TEXT}, {"cost": _REPLY_TEXT}], ids=["prompt-tokens", "cost"]
)
def test_unreadable_usage_leaves_the_reply_out_of_the_error(usage: dict[str, object]) -> None:
    reply: Final = httpx.Response(
        200,
        content=json.dumps({"data": [], "usage": usage}).encode(),
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )

    with pytest.raises(OpenRouterException) as exc_info:
        OpenRouterImagesAPIGenerationConfig().transform_image_generation_response(
            model=IMAGES_API_ONLY_MODEL,
            raw_response=reply,
            model_response=ImageResponse(data=[]),
            logging_obj=None,
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

    assert exc_info.value.status_code == 500
    assert str(exc_info.value).startswith("Error transforming OpenRouter image generation response: ")
    assert _REPLY_TEXT not in str(exc_info.value)
    assert _REPLY_TEXT not in "".join(traceback.format_exception(exc_info.value))
