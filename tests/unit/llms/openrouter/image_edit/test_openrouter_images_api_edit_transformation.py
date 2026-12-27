import base64
from io import BytesIO
from typing import Final
from unittest.mock import MagicMock

import httpx2 as httpx
import pytest

import litellm

from litellm.llms.openrouter.common_utils import OpenRouterException
from litellm.llms.openrouter.image_edit import get_openrouter_image_edit_config
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import ImageResponse

IMAGES_API_ONLY_MODEL: Final = "openai/gpt-image-2.6-flare"
CHAT_MODEL: Final = "google/gemini-2.5-flash-image"
PNG: Final = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20
JPEG: Final = b"\xff\xd8\xff" + b"\x01" * 20


def _data_url(mime: str, raw: bytes) -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode("utf-8")


@pytest.mark.parametrize(
    ("model", "api_base", "expected"),
    [
        (IMAGES_API_ONLY_MODEL, None, "https://openrouter.ai/api/v1/images"),
        (f"openrouter/{IMAGES_API_ONLY_MODEL}", None, "https://openrouter.ai/api/v1/images"),
        (IMAGES_API_ONLY_MODEL, "https://proxy.example/api/v1", "https://proxy.example/api/v1/images"),
        (IMAGES_API_ONLY_MODEL, "https://proxy.example/api/v1/chat/completions", "https://proxy.example/api/v1/images"),
        (CHAT_MODEL, None, "https://openrouter.ai/api/v1/chat/completions"),
    ],
)
def test_images_api_only_models_are_edited_on_images_and_the_rest_stay_on_chat(
    model: str, api_base: str | None, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)

    config: Final = get_openrouter_image_edit_config(model)

    assert config.get_complete_url(model=model, api_base=api_base, litellm_params={}) == expected


@pytest.mark.parametrize(
    ("model", "endpoints", "expected"),
    [
        ("acme/unlisted-image-model", ["/v1/images/edits"], "https://openrouter.ai/api/v1/images"),
        (IMAGES_API_ONLY_MODEL, ["/v1/chat/completions"], "https://openrouter.ai/api/v1/chat/completions"),
    ],
)
def test_cost_map_supported_endpoints_decide_the_edit_route_before_the_name_list(
    model: str, endpoints: list[str] | None, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {f"openrouter/{model}": {"litellm_provider": "openrouter", "supported_endpoints": endpoints}},
    )

    config: Final = get_openrouter_image_edit_config(model)

    assert config.get_complete_url(model=model, api_base=None, litellm_params={}) == expected


def test_chat_model_edit_request_keeps_the_chat_completions_body() -> None:
    body, _ = get_openrouter_image_edit_config(CHAT_MODEL).transform_image_edit_request(
        model=CHAT_MODEL,
        prompt="Make it blue",
        image=PNG,
        image_edit_optional_request_params={},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert body == {
        "model": CHAT_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _data_url("image/png", PNG)}},
                    {"type": "text", "text": "Make it blue"},
                ],
            }
        ],
        "modalities": ["image", "text"],
    }


@pytest.mark.parametrize(
    ("prompt", "params", "expected_options"),
    [
        ("Make it blue", {}, {"prompt": "Make it blue"}),
        (None, {}, {"prompt": ""}),
        (
            "Make it blue",
            {"size": "1536x1024", "quality": "hd", "n": 2, "mask": b"ignored"},
            {"prompt": "Make it blue", "aspect_ratio": "3:2", "quality": "high", "n": 2},
        ),
    ],
)
def test_images_api_edit_request_sends_source_images_as_input_references(
    prompt: str | None, params: dict[str, object], expected_options: dict[str, object]
) -> None:
    config: Final = get_openrouter_image_edit_config(IMAGES_API_ONLY_MODEL)
    optional_params: Final = config.map_openai_params(
        image_edit_optional_params=params, model=IMAGES_API_ONLY_MODEL, drop_params=False
    )

    body, files = config.transform_image_edit_request(
        model=IMAGES_API_ONLY_MODEL,
        prompt=prompt,
        image=[PNG, None, BytesIO(JPEG)],
        image_edit_optional_request_params=optional_params,
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert body == {
        "model": IMAGES_API_ONLY_MODEL,
        **expected_options,
        "input_references": [
            {"type": "image_url", "image_url": {"url": _data_url("image/png", PNG)}},
            {"type": "image_url", "image_url": {"url": _data_url("image/jpeg", JPEG)}},
        ],
    }
    assert list(files) == []


def test_images_api_edit_request_accepts_a_single_image() -> None:
    body, _ = get_openrouter_image_edit_config(IMAGES_API_ONLY_MODEL).transform_image_edit_request(
        model=IMAGES_API_ONLY_MODEL,
        prompt="Make it blue",
        image=PNG,
        image_edit_optional_request_params={},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert body["input_references"] == [{"type": "image_url", "image_url": {"url": _data_url("image/png", PNG)}}]


def _transform(response: httpx.Response) -> ImageResponse:
    return get_openrouter_image_edit_config(IMAGES_API_ONLY_MODEL).transform_image_edit_response(
        model=IMAGES_API_ONLY_MODEL, raw_response=response, logging_obj=MagicMock()
    )


def test_images_api_edit_response_maps_images_usage_and_cost() -> None:
    response: Final = _transform(
        httpx.Response(
            200,
            json={
                "data": [{"b64_json": "aGVsbG8="}, {"url": "https://example.com/a.png"}],
                "usage": {
                    "prompt_tokens": 1044,
                    "completion_tokens": 962,
                    "total_tokens": 2006,
                    "completion_tokens_details": {"image_tokens": 962},
                    "prompt_tokens_details": {"image_tokens": 1024},
                    "cost": 0.037152,
                },
            },
        )
    )

    assert [(image.b64_json, image.url) for image in response.data] == [
        ("aGVsbG8=", None),
        (None, "https://example.com/a.png"),
    ]
    assert (response.usage.input_tokens, response.usage.output_tokens, response.usage.total_tokens) == (1044, 962, 2006)
    assert (response.usage.input_tokens_details.image_tokens, response.usage.input_tokens_details.text_tokens) == (
        1024,
        20,
    )
    assert response._hidden_params["additional_headers"]["llm_provider-x-litellm-response-cost"] == 0.037152


@pytest.mark.parametrize(
    ("response", "status_code"),
    [
        (httpx.Response(502, text="<html>bad gateway</html>"), 502),
        (httpx.Response(200, json={"data": 7}), 500),
        (httpx.Response(200, json={"data": [{"b64_json": 7}]}), 500),
    ],
)
def test_unusable_images_api_edit_response_raises_an_openrouter_error(
    response: httpx.Response, status_code: int
) -> None:
    with pytest.raises(OpenRouterException) as exc_info:
        _transform(response)

    assert exc_info.value.status_code == status_code
