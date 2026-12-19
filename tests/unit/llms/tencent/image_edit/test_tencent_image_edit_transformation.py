import base64
import io
import json
import traceback
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.tencent.image_edit.transformation import TencentImageEditConfig

PNG_BYTES: Final = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
TOKENHUB_RESPONSE: Final[dict[str, object]] = {
    "created": 1792551838,
    "data": [{"output_format": "jpeg", "size": "2048x2048", "url": "https://cos.example/edited.jpg"}],
    "model": "doubao-seedream-5-0-lite",
    "tokenhub_usage": {"total_tokens": 21875},
    "request_id": "4f795d48-b227-4c35-af2c-1a0ba288b6b6",
}


def _client(captured: dict[str, object]) -> HTTPHandler:
    def respond(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["content_type"] = request.headers.get("content-type")
        captured["authorization"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=TOKENHUB_RESPONSE)

    return HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))


def test_edit_sends_uploaded_images_as_data_urls_in_a_json_body() -> None:
    captured: Final[dict[str, object]] = {}
    png_data_url: Final = f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"

    response: Final = litellm.image_edit(
        model="tencent/seedream-image-v5.0-lite",
        image=[PNG_BYTES, io.BytesIO(PNG_BYTES), "https://ref.example/style.png"],
        prompt="turn the square into a paper lantern",
        size="2K",
        api_key="sk-tokenhub",
        client=_client(captured),
    )

    assert captured["url"] == "https://tokenhub-intl.tencentcloudmaas.com/v1/wand/si-image/generation"
    assert captured["content_type"] == "application/json"
    assert captured["authorization"] == "Bearer sk-tokenhub"
    assert captured["body"] == {
        "model": "seedream-image-v5.0-lite",
        "prompt": "turn the square into a paper lantern",
        "images": [png_data_url, png_data_url, "https://ref.example/style.png"],
        "size": "2K",
    }
    assert response.data[0].url == "https://cos.example/edited.jpg"
    assert response.usage.total_tokens == 21875


def test_edit_rejects_a_mask_without_drop_params() -> None:
    captured: Final[dict[str, object]] = {}

    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.image_edit(
            model="tencent/seedream-image-v5.0-pro",
            image=PNG_BYTES,
            mask=PNG_BYTES,
            prompt="turn the square into a paper lantern",
            api_key="sk-tokenhub",
            client=_client(captured),
        )

    assert captured == {}


def test_edit_drops_a_mask_under_drop_params() -> None:
    captured: Final[dict[str, object]] = {}

    litellm.image_edit(
        model="tencent/seedream-image-v5.0-pro",
        image=PNG_BYTES,
        mask=PNG_BYTES,
        prompt="turn the square into a paper lantern",
        api_key="sk-tokenhub",
        client=_client(captured),
        drop_params=True,
    )

    assert captured["body"] == {
        "model": "seedream-image-v5.0-pro",
        "prompt": "turn the square into a paper lantern",
        "images": [f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"],
    }


def test_edit_is_not_offered_for_tencent_models_outside_seedream() -> None:
    captured: Final[dict[str, object]] = {}

    with pytest.raises(Exception, match="image edit is not supported for tencent"):
        litellm.image_edit(
            model="tencent/hy-image-v3.5-preview",
            image=PNG_BYTES,
            prompt="turn the square into a paper lantern",
            api_key="sk-tokenhub",
            client=_client(captured),
        )

    assert captured == {}


@pytest.mark.parametrize(
    ("form_params", "expected_body_params"),
    [
        ({"watermark": "false", "seed": "7"}, {"watermark": False, "seed": 7}),
        ({"watermark": "True", "seed": "-1"}, {"watermark": True, "seed": -1}),
        ({"watermark": "maybe"}, {"watermark": "maybe"}),
        (
            {"layer_decomposition": "true", "optimize_prompt_options[mode]": "fast"},
            {"layer_decomposition": True, "optimize_prompt_options": {"mode": "fast"}},
        ),
        (
            {"sequential_image_generation_options[max_images]": "3", "user": "12345"},
            {"sequential_image_generation_options": {"max_images": 3}, "user": "12345"},
        ),
    ],
)
def test_edit_parses_tokenhub_values_sent_as_form_strings(
    form_params: dict[str, object], expected_body_params: dict[str, object]
) -> None:
    captured: Final[dict[str, object]] = {}

    litellm.image_edit(
        model="tencent/seedream-image-v5.0-flash",
        image=PNG_BYTES,
        prompt="turn the square into a paper lantern",
        api_key="sk-tokenhub",
        client=_client(captured),
        **form_params,
    )

    assert captured["body"] == {
        "model": "seedream-image-v5.0-flash",
        "prompt": "turn the square into a paper lantern",
        "images": [f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"],
        **expected_body_params,
    }


@pytest.mark.parametrize(
    ("params", "expected_body_params"),
    [
        ({"background": "auto", "watermark": False}, {"watermark": False}),
        ({"watermark": False, "seed": 7, "additional_drop_params": ["watermark"]}, {"seed": 7}),
        ({"extra_body": {"watermark": False}, "additional_drop_params": ["watermark"]}, {}),
    ],
)
def test_edit_keeps_dropped_params_out_of_the_tokenhub_body(
    params: dict[str, object], expected_body_params: dict[str, object]
) -> None:
    captured: Final[dict[str, object]] = {}

    litellm.image_edit(
        model="tencent/seedream-image-v5.0-flash",
        image=PNG_BYTES,
        prompt="turn the square into a paper lantern",
        api_key="sk-tokenhub",
        client=_client(captured),
        **params,
    )

    assert captured["body"] == {
        "model": "seedream-image-v5.0-flash",
        "prompt": "turn the square into a paper lantern",
        "images": [f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"],
        **expected_body_params,
    }


@pytest.mark.parametrize(
    ("params", "expected_body_params"),
    [
        ({"extra_body": {"response_format": "b64_json"}}, {"response_format": "b64_json"}),
        ({"size": "1K", "extra_body": {"size": "2K"}}, {"size": "2K"}),
        ({"extra_body": {"model": "seedream-image-v5.0-pro", "seed": 7}}, {"seed": 7}),
        ({"extra_body": '{"seed": 7}'}, {}),
    ],
)
def test_edit_sends_extra_body_fields_as_given(
    params: dict[str, object], expected_body_params: dict[str, object]
) -> None:
    captured: Final[dict[str, object]] = {}

    litellm.image_edit(
        model="tencent/seedream-image-v5.0-flash",
        image=PNG_BYTES,
        prompt="turn the square into a paper lantern",
        api_key="sk-tokenhub",
        client=_client(captured),
        **params,
    )

    assert captured["body"] == {
        "model": "seedream-image-v5.0-flash",
        "prompt": "turn the square into a paper lantern",
        "images": [f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"],
        **expected_body_params,
    }


def test_edit_forwards_tokenhub_only_params_and_extra_body() -> None:
    captured: Final[dict[str, object]] = {}

    litellm.image_edit(
        model="tencent/seedream-image-v5.0-flash",
        image=PNG_BYTES,
        prompt="turn the square into a paper lantern",
        api_key="sk-tokenhub",
        client=_client(captured),
        user="end-user-42",
        watermark=False,
        seed=7,
        extra_body={"sequential_image_generation": "disabled"},
    )

    assert captured["body"] == {
        "model": "seedream-image-v5.0-flash",
        "prompt": "turn the square into a paper lantern",
        "images": [f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"],
        "user": "end-user-42",
        "watermark": False,
        "seed": 7,
        "sequential_image_generation": "disabled",
    }


def test_edit_reply_that_is_not_a_tokenhub_image_stays_out_of_the_error() -> None:
    reply_text: Final = "CANARY-REPLY-TEXT"
    raw_response: Final = httpx.Response(
        200,
        content=f'{{"created": 1792551838, "data": [{{"revised_prompt": "{reply_text}'.encode(),
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )
    logging_obj: Final = Logging(
        model="seedream-image-v5.0-lite",
        messages=[],
        stream=False,
        call_type="image_edit",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="tencent-edit-transform",
        function_id="tencent-edit-transform",
    )

    with pytest.raises(BaseLLMException) as raised:
        TencentImageEditConfig().transform_image_edit_response(
            model="seedream-image-v5.0-lite", raw_response=raw_response, logging_obj=logging_obj
        )

    assert raised.value.status_code == 200
    assert "could not be parsed" in str(raised.value)
    assert "ValidationError (json_invalid)" in str(raised.value)
    assert reply_text not in str(raised.value)
    assert reply_text not in "".join(traceback.format_exception(raised.value))
