import base64
import json
import uuid
from collections.abc import Mapping
from io import BytesIO
from types import MappingProxyType
from typing import Dict, Final
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
from litellm.litellm_core_utils.prompt_templates import image_handling
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.gemini.image_edit.transformation import GeminiImageEditConfig
from tests.unit.conftest import AsyncOnlyImageFetch


class TestGeminiImageEditTransformation:
    def setup_method(self) -> None:
        self.config = GeminiImageEditConfig()
        self.model = "gemini-2.5-flash-image-preview"
        self.prompt = "Enhance this photo with a dramatic night sky."
        self.logging_obj = MagicMock()

    def test_map_openai_params(self) -> None:
        optional_params: Dict[str, object] = {
            "n": 2,
            "size": "1792x1024",
            "response_format": "b64_json",
            "quality": "high",
        }

        mapped = self.config.map_openai_params(
            image_edit_optional_params=optional_params,  # type: ignore[arg-type]
            model=self.model,
            drop_params=False,
        )

        assert mapped["imageConfig"] == {"aspectRatio": "16:9"}
        assert mapped["sampleCount"] == 2
        assert "response_format" not in mapped
        assert "quality" not in mapped

    def test_map_openai_params_with_image_size_for_gemini_3(self) -> None:
        optional_params: Dict[str, object] = {
            "size": "768x1376",
        }

        mapped = self.config.map_openai_params(
            image_edit_optional_params=optional_params,  # type: ignore[arg-type]
            model="gemini-3-pro-image-preview",
            drop_params=False,
        )

        assert mapped["imageConfig"] == {"aspectRatio": "9:16", "imageSize": "1K"}

    def test_map_openai_params_forwards_image_config_as_is(self) -> None:
        optional_params: Dict[str, object] = {
            "size": "1024x1024",
            "imageConfig": {"aspectRatio": "16:9", "imageSize": "512px"},
        }

        mapped = self.config.map_openai_params(
            image_edit_optional_params=optional_params,  # type: ignore[arg-type]
            model="gemini-3-pro-image-preview",
            drop_params=False,
        )

        assert mapped["imageConfig"] == {"aspectRatio": "16:9", "imageSize": "512px"}

    def test_map_openai_params_parses_form_image_config_json(self) -> None:
        optional_params: Dict[str, object] = {
            "imageConfig": '{"aspectRatio":"16:9","imageSize":"1K"}',
        }

        mapped = self.config.map_openai_params(
            image_edit_optional_params=optional_params,  # type: ignore[arg-type]
            model="gemini-3-pro-image-preview",
            drop_params=False,
        )

        assert mapped["imageConfig"] == {"aspectRatio": "16:9", "imageSize": "1K"}

    def test_transform_image_edit_request(self) -> None:
        image_bytes = b"fake_image_data"
        image = BytesIO(image_bytes)
        optional_params = {
            "sampleCount": 2,
            "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
        }

        request_body, files = self.config.transform_image_edit_request(
            model="gemini-3-pro-image-preview",
            prompt=self.prompt,
            image=[image],  # Gemini pipeline passes list of images
            image_edit_optional_request_params=optional_params,
            litellm_params=MagicMock(),
            headers={},
        )

        assert files == []

        parts = request_body["contents"][0]["parts"]
        assert parts[-1]["text"] == self.prompt

        inline_data = parts[0]["inlineData"]
        assert inline_data["mimeType"] == "image/png"
        assert base64.b64decode(inline_data["data"]) == image_bytes

        generation_config = request_body["generationConfig"]
        assert "candidateCount" not in generation_config
        assert generation_config["imageConfig"]["aspectRatio"] == "16:9"
        assert generation_config["imageConfig"]["imageSize"] == "2K"

    def test_transform_image_edit_request_sends_the_image_size_as_asked_for_gemini_25(self) -> None:
        image = BytesIO(b"fake_image_data")
        optional_params = {
            "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
        }

        request_body, _ = self.config.transform_image_edit_request(
            model=self.model,
            prompt=self.prompt,
            image=[image],
            image_edit_optional_request_params=optional_params,
            litellm_params=MagicMock(),
            headers={},
        )

        assert request_body["generationConfig"]["imageConfig"] == {"aspectRatio": "16:9", "imageSize": "2K"}

    def test_transform_image_edit_request_multiple_images(self) -> None:
        image_one = BytesIO(b"image_one")
        image_two = BytesIO(b"image_two")

        request_body, files = self.config.transform_image_edit_request(
            model=self.model,
            prompt=self.prompt,
            image=[image_one, image_two],
            image_edit_optional_request_params={},
            litellm_params=MagicMock(),
            headers={},
        )

        assert files == []
        parts = request_body["contents"][0]["parts"]

        assert len(parts) == 3  # two images + text prompt
        assert parts[-1]["text"] == self.prompt
        assert base64.b64decode(parts[0]["inlineData"]["data"]) == b"image_one"
        assert base64.b64decode(parts[1]["inlineData"]["data"]) == b"image_two"

    def test_transform_image_edit_response(self) -> None:
        response_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": base64.b64encode(b"image-one").decode(
                                        "utf-8"
                                    ),
                                }
                            }
                        ]
                    }
                },
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": base64.b64encode(b"image-two").decode(
                                        "utf-8"
                                    ),
                                }
                            }
                        ]
                    }
                },
            ],
            "usageMetadata": {
                "promptTokenCount": 35,
                "candidatesTokenCount": 1716,
                "totalTokenCount": 1751,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 30},
                    {"modality": "IMAGE", "tokenCount": 5},
                ],
            },
        }

        mock_response = MagicMock(spec=httpx.Response)
        mock_response.json.return_value = response_payload
        mock_response.status_code = 200
        mock_response.headers = {}

        image_response = self.config.transform_image_edit_response(
            model=self.model,
            raw_response=mock_response,
            logging_obj=self.logging_obj,
        )

        assert image_response.data is not None
        assert len(image_response.data) == 2
        assert image_response.data[0].b64_json == base64.b64encode(b"image-one").decode(
            "utf-8"
        )
        assert image_response.data[1].b64_json == base64.b64encode(b"image-two").decode(
            "utf-8"
        )

        usage = image_response.model_dump()["usage"]
        assert usage["input_tokens"] == 35
        assert usage["output_tokens"] == 1716
        assert usage["prompt_tokens"] == 35
        assert usage["completion_tokens"] == 1716
        assert usage["prompt_tokens_details"]["image_tokens"] == 5
        assert usage["completion_tokens_details"] == {}

        logging_usage = StandardLoggingPayloadSetup.get_usage_as_dict(
            response_obj=image_response.model_dump()
        )
        assert all(value is None for value in logging_usage["completion_tokens_details"].values())

    @pytest.mark.parametrize(
        ("body", "error", "message"),
        [
            (["not", "an", "object"], AttributeError, "'list' object has no attribute 'get'"),
            ({"candidates": None}, TypeError, "'NoneType' object is not iterable"),
            ({"candidates": [{"content": {"parts": None}}]}, TypeError, "'NoneType' object is not iterable"),
        ],
    )
    def test_transform_image_edit_response_malformed_body_raises_the_error_of_the_failing_lookup(
        self, body: object, error: type[Exception], message: str
    ) -> None:
        with pytest.raises(error, match=message) as raised:
            self.config.transform_image_edit_response(
                model=self.model,
                raw_response=httpx.Response(200, json=body),
                logging_obj=self.logging_obj,
            )

        assert raised.type is error

    @pytest.mark.parametrize("image", [None, []])
    def test_transform_image_edit_request_without_image_is_a_bad_request(self, image: list[object] | None) -> None:
        with pytest.raises(litellm.BadRequestError, match="Gemini image edit requires at least one image") as raised:
            self.config.transform_image_edit_request(
                model=self.model,
                prompt=self.prompt,
                image=image,
                image_edit_optional_request_params={},
                litellm_params=MagicMock(),
                headers={},
            )

        assert raised.value.status_code == 400
        assert raised.value.llm_provider == "gemini"

    def test_use_multipart_form_data_returns_false(self) -> None:
        """
        Gemini uses JSON requests, not multipart/form-data.
        This is critical because httpx sends data differently:
        - data=dict sends form-encoded
        - json=dict sends JSON

        Without this, Gemini returns: "Invalid JSON payload received. Unexpected token."
        """
        assert self.config.use_multipart_form_data() is False


_SENT_BODY: Final = TypeAdapter(Mapping[str, object])


def _sent_gemini_edit_generation_config(**params: object) -> Mapping[str, object]:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: MockTransport hands each request to a callback

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}}]},
        )

    litellm.image_edit(
        model="gemini/gemini-3.1-flash-image",
        image=BytesIO(b"\x89PNG\r\n\x1a\nimage"),
        prompt="mountains",
        api_key="test-key",
        api_base="https://gemini.test/v1beta",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reply))),
        **params,
    )
    return _SENT_BODY.validate_python(_SENT_BODY.validate_json(sent[0].content)["generationConfig"])


@pytest.mark.parametrize(
    ("fields", "image_config"),
    (
        (
            {"imageConfig[aspectRatio]": "9:16", "imageConfig[image_size]": "2K"},
            {"aspectRatio": "9:16", "imageSize": "2K"},
        ),
        (
            {"imageConfig": '{"aspectRatio": "1:1", "imageSize": "2K"}', "imageConfig[aspectRatio]": "9:16"},
            {"aspectRatio": "9:16", "imageSize": "2K"},
        ),
        (
            {"imageConfig": '{"aspect_ratio": "9:16"}', "imageConfig[aspectRatio]": "1:1"},
            {"aspectRatio": "1:1"},
        ),
        (
            {
                "imageConfig": '{"imageOutputOptions": {"mimeType": "image/jpeg"}}',
                "imageConfig[image_output_options][mime_type]": "image/png",
            },
            {"imageOutputOptions": {"mimeType": "image/png"}},
        ),
    ),
)
def test_gemini_edit_folds_bracket_image_config_fields(
    fields: Mapping[str, object], image_config: Mapping[str, object]
) -> None:
    assert _sent_gemini_edit_generation_config(**fields)["imageConfig"] == image_config


def test_gemini_edit_rejects_more_than_64_bracket_fields_unless_dropping_params() -> None:
    fields: Final = {f"imageConfig[k{index}]": "v" for index in range(65)}

    with pytest.raises(litellm.UnsupportedParamsError, match="`imageConfig` takes at most 64 form fields"):
        _sent_gemini_edit_generation_config(**fields)

    assert "imageConfig" not in _sent_gemini_edit_generation_config(**fields, drop_params=True)


def test_gemini_edit_rejects_bracket_fields_beside_a_non_object_image_config_unless_dropping_params() -> None:
    fields: Final = {"imageConfig": "[1]", "imageConfig[aspectRatio]": "9:16"}

    with pytest.raises(litellm.UnsupportedParamsError, match="`imageConfig` must be a JSON object"):
        _sent_gemini_edit_generation_config(**fields)

    assert _sent_gemini_edit_generation_config(**fields, drop_params=True)["imageConfig"] == {"aspectRatio": "9:16"}


_REFERENCE_PNG: Final = b"\x89PNG\r\n\x1a\nreference"
_EDITED_IMAGE_REPLY: Final = MappingProxyType(
    {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}}]}
)


def _reference_png_reply(client: object, url: str, **kwargs: object) -> httpx.Response:
    return httpx.Response(
        200, content=_REFERENCE_PNG, headers={"content-type": "image/png"}, request=httpx.Request("GET", url)
    )


def _sent_parts(request: httpx.Request) -> object:
    contents: Final = TypeAdapter(list[Mapping[str, object]]).validate_python(
        _SENT_BODY.validate_json(request.content)["contents"]
    )
    return contents[0]["parts"]


def test_gemini_edit_downloads_json_image_url_references_it_cannot_fetch_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    linked_png: Final = f"https://images.example/{uuid.uuid4()}/subject.png"
    data_url: Final = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xffjpeg").decode()
    monkeypatch.setattr(image_handling, "safe_get", _reference_png_reply)
    sent: Final[list[httpx.Request]] = []  # mutable-ok: MockTransport hands each request to a callback

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=dict(_EDITED_IMAGE_REPLY))

    litellm.image_edit(
        model="gemini/gemini-3-pro-image",
        prompt="add a red hat",
        images=[{"image_url": linked_png}, {"image_url": data_url}],
        api_key="test-key",
        api_base="https://gemini.test/v1beta",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reply))),
    )

    assert _sent_parts(sent[0]) == [
        {"inline_data": {"data": base64.b64encode(_REFERENCE_PNG).decode(), "mime_type": "image/png"}},
        {"inline_data": {"data": base64.b64encode(b"\xff\xd8\xffjpeg").decode(), "mime_type": "image/jpeg"}},
        {"text": "add a red hat"},
    ]


@pytest.mark.asyncio
async def test_gemini_async_edit_downloads_json_image_url_references_off_the_event_loop(
    async_only_image_fetch: AsyncOnlyImageFetch,
) -> None:
    linked_png: Final = f"https://images.example/{uuid.uuid4()}/subject.png"
    sent: Final[list[httpx.Request]] = []  # mutable-ok: MockTransport hands each request to a callback

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=dict(_EDITED_IMAGE_REPLY))

    await litellm.aimage_edit(
        image=None,
        model="gemini/gemini-3-pro-image",
        prompt="add a red hat",
        images=[{"image_url": linked_png}],
        api_key="test-key",
        api_base="https://gemini.test/v1beta",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(reply)),
    )

    assert async_only_image_fetch.fetched == [linked_png]
    assert _sent_parts(sent[0]) == [
        {"inline_data": {"data": async_only_image_fetch.base64_png, "mime_type": "image/png"}},
        {"text": "add a red hat"},
    ]


@pytest.mark.parametrize(
    "images",
    (
        [{"file_id": "file-abc"}],
        [{"image_url": "data:image/png,not-base64"}],
        [{"image_url": "data:application/pdf;base64,JVBERi0xLjc="}],
        [{"image_url": "gs://qa-bucket/subject.png"}],
    ),
)
def test_gemini_edit_rejects_json_images_it_cannot_send_unless_dropping_params(images: object) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="`images` takes only a list of"):
        _sent_gemini_edit_generation_config(images=images)

    assert _sent_gemini_edit_generation_config(images=images, drop_params=True) == {
        "response_modalities": ["IMAGE", "TEXT"]
    }


_GEMINI_IMAGE_ROUTES: Final = ("gemini/gemini-3.1-flash-image", "vertex_ai/gemini-3.1-flash-image")


def _sent_edit_request(model: str, **params: object) -> Mapping[str, object]:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: MockTransport hands each request to a callback

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=dict(_EDITED_IMAGE_REPLY))

    litellm.image_edit(
        model=model,
        image=BytesIO(b"\x89PNG\r\n\x1a\nimage"),
        prompt="mountains",
        api_key="test-key",
        api_base="https://google.invalid/v1beta",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reply))),
        **params,
    )
    return _SENT_BODY.validate_json(sent[0].content)


def _sent_edit_image_config(model: str, **params: object) -> object:
    return _SENT_BODY.validate_python(_sent_edit_request(model, **params)["generationConfig"]).get("imageConfig")


@pytest.mark.parametrize("model", _GEMINI_IMAGE_ROUTES)
@pytest.mark.parametrize(
    ("param", "value"),
    (
        ("size", "not-a-size"),
        ("imageConfig", "{bad"),
        ("imageConfig", "[1, 2]"),
        ("imageConfig", '"16:9"'),
        ("imageConfig", "null"),
        ("background", "transparent"),
        ("output_compression", 50),
        ("output_compression", "50"),
    ),
)
def test_gemini_edit_refuses_a_value_gemini_cannot_use_unless_dropping_params(
    model: str, param: str, value: object
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match=f"`{param}`"):
        _sent_edit_request(model, **{param: value})

    assert _sent_edit_image_config(model, **{param: value}, drop_params=True) is None


@pytest.mark.parametrize("model", _GEMINI_IMAGE_ROUTES)
@pytest.mark.parametrize(
    ("param", "value"),
    (("background", "auto"), ("background", "opaque"), ("output_compression", 100), ("output_compression", "100")),
)
def test_gemini_edit_leaves_out_an_openai_default_that_changes_nothing(model: str, param: str, value: object) -> None:
    request: Final = _sent_edit_request(model, **{param: value})

    assert param not in str(request)
    assert "imageConfig" not in _SENT_BODY.validate_python(request["generationConfig"])


@pytest.mark.parametrize("model", _GEMINI_IMAGE_ROUTES)
@pytest.mark.parametrize(
    ("params", "image_config"),
    (
        ({"size": "2048x2048", "imageConfig[aspectRatio]": "9:16"}, {"aspectRatio": "9:16", "imageSize": "2K"}),
        ({"size": "2048x2048", "imageConfig": '{"aspectRatio": "9:16"}'}, {"aspectRatio": "9:16", "imageSize": "2K"}),
        ({"aspect_ratio": "9:16"}, {"aspectRatio": "9:16"}),
        ({"size": "2048x2048", "image_size": "4K"}, {"aspectRatio": "1:1", "imageSize": "4K"}),
    ),
)
def test_gemini_edit_merges_size_image_config_and_flat_settings(
    model: str, params: Mapping[str, object], image_config: object
) -> None:
    assert _sent_edit_image_config(model, **params) == image_config


@pytest.mark.parametrize("model", ("gemini/gemini-unlisted-image", "vertex_ai/gemini-unlisted-image"))
@pytest.mark.parametrize(
    ("params", "image_config"),
    (
        ({"aspect_ratio": "banana"}, None),
        ({"imageConfig[aspectRatio]": "banana", "imageConfig[imageSize]": "2K"}, {"imageSize": "2K"}),
        ({"size": "2048x2048", "image_size": "3K"}, {"aspectRatio": "1:1", "imageSize": "2K"}),
    ),
)
def test_gemini_edit_drops_an_aspect_ratio_or_image_size_gemini_cannot_take_under_drop_params(
    model: str, params: Mapping[str, object], image_config: object
) -> None:
    assert _sent_edit_image_config(model, **params, drop_params=True) == image_config


@pytest.mark.parametrize("model", ("gemini/gemini-listed-image", "vertex_ai/gemini-listed-image"))
def test_gemini_edit_drops_a_setting_the_models_cost_map_row_does_not_list_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": model.split("/", 1)[0],
            "mode": "image_generation",
            "gemini_image_aspect_ratios": ["1:1"],
            "gemini_image_sizes": ["1K"],
            "gemini_supports_custom_image_size": False,
        },
    )

    assert _sent_edit_image_config(model, aspect_ratio="1:8", image_size="1K", drop_params=True) == {"imageSize": "1K"}
    assert _sent_edit_image_config(model, aspect_ratio="1:1", image_size="1536x1024", drop_params=True) == {
        "aspectRatio": "1:1"
    }
