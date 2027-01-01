import base64
import json
import os
import re
import uuid
from collections.abc import Mapping
from datetime import datetime
from io import BytesIO
from types import MappingProxyType
from typing import Dict, Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.gemini.common_utils import map_openai_size_to_gemini_image_config
from litellm.llms.vertex_ai.image_edit.vertex_gemini_transformation import (
    VertexAIGeminiImageEditConfig,
)
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams
from tests.unit.conftest import AsyncOnlyImageFetch


@pytest.mark.parametrize("traffic_type", ("ON_DEMAND_PRIORITY", "", None))
def test_vertex_gemini_edit_preserves_usage_and_traffic_type(traffic_type: str | None) -> None:
    response: Final = VertexAIGeminiImageEditConfig().transform_image_edit_response(
        model="gemini-3.1-flash-image",
        raw_response=httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}}],
                "usageMetadata": {
                    "promptTokenCount": 1131,
                    "candidatesTokenCount": 0,
                    "totalTokenCount": 1131,
                    "promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 7},
                        {"modality": "IMAGE", "tokenCount": 1124},
                    ],
                    **({"trafficType": traffic_type} if traffic_type is not None else {}),
                },
            },
        ),
        logging_obj=Logging(
            model="gemini-3.1-flash-image",
            messages=[],
            stream=False,
            call_type="image_edit",
            start_time=datetime(2025, 1, 1),
            litellm_call_id="edit",
            function_id="edit",
        ),
    )
    assert response.usage is not None
    assert response.usage.input_tokens == 1131
    assert response.usage.output_tokens == 0
    assert response.usage.input_tokens_details.text_tokens == 7
    assert response.usage.input_tokens_details.image_tokens == 1124
    assert response.hidden_params.get("provider_specific_fields", {}) == (
        {"traffic_type": traffic_type} if traffic_type else {}
    )


@pytest.mark.parametrize("size", ("1536x1024", "1024x1536", "3072x2048", "256x256", "512x512", "4096x4096"))
@pytest.mark.parametrize("model", ("gemini-3.1-flash-image", "gemini-3-pro-image", "gemini-3.1-flash-lite-image"))
def test_vertex_gemini_edit_size_reaches_request(size: str, model: str) -> None:
    config: Final = VertexAIGeminiImageEditConfig()
    payload, _ = config.transform_image_edit_request(
        model,
        "mountains",
        BytesIO(b"image"),
        config.map_openai_params({"size": size}, model, False),
        GenericLiteLLMParams(),
        {},
    )
    request: Final = TypeAdapter(dict[str, JsonValue]).validate_json(TypeAdapter(str).validate_python(payload))
    expected: Final = map_openai_size_to_gemini_image_config(size, model, drop_params=False) or {}
    assert request["generationConfig"] == {
        "responseModalities": ["IMAGE"],
        **({"imageConfig": expected} if expected else {}),
    }


class TestVertexAIGeminiImageEditTransformation:
    def setup_method(self) -> None:
        self.config = VertexAIGeminiImageEditConfig()
        self.model = "vertex_ai/gemini-2.5-flash"
        self.prompt = "Add neon lights in the background"
        self.logging_obj = MagicMock()

    def test_map_openai_params(self) -> None:
        """Test mapping OpenAI parameters to Vertex AI Gemini format"""
        optional_params: Dict[str, object] = {
            "size": "1792x1024",
        }

        mapped = self.config.map_openai_params(
            image_edit_optional_params=optional_params,  # type: ignore[arg-type]
            model=self.model,
            drop_params=False,
        )

        assert mapped["aspectRatio"] == "16:9"

    @pytest.mark.parametrize(
        ("requested", "request_count"),
        [
            (ImageEditOptionalRequestParams(size="1792x1024"), 1),
            (ImageEditOptionalRequestParams(size="1792x1024", n=1), 1),
            (ImageEditOptionalRequestParams(size="1792x1024", n=3), 3),
        ],
    )
    def test_n_is_accepted_and_served_by_single_image_requests(
        self, requested: ImageEditOptionalRequestParams, request_count: int
    ) -> None:
        assert "n" in self.config.get_supported_openai_params(self.model)
        mapped = self.config.map_openai_params(
            image_edit_optional_params=requested,
            model=self.model,
            drop_params=False,
        )

        request_body, _ = self.config.transform_image_edit_request(
            model=self.model,
            prompt=self.prompt,
            image=[BytesIO(b"fake_image_data")],
            image_edit_optional_request_params=mapped,
            litellm_params=MagicMock(),
            headers={},
        )

        assert self.config.get_request_count(self.model, mapped) == request_count
        assert json.loads(request_body)["generationConfig"] == {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": "16:9"},
        }

    def test_get_complete_url(self) -> None:
        """Test URL generation for Vertex AI Gemini"""
        with patch.dict(
            os.environ,
            {
                "VERTEXAI_PROJECT": "test-project",
                "VERTEXAI_LOCATION": "us-central1",
            },
        ):
            url = self.config.get_complete_url(
                model="gemini-2.5-flash",
                api_base=None,
                litellm_params={},
            )
            assert "test-project" in url
            assert "us-central1" in url
            assert "generateContent" in url

    def test_transform_image_edit_request(self) -> None:
        """Test request transformation for Vertex AI Gemini"""
        image_bytes = b"fake_image_data"
        image = BytesIO(image_bytes)
        optional_params = {
            "aspectRatio": "1:1",
        }

        request_body_str, files = self.config.transform_image_edit_request(
            model=self.model,
            prompt=self.prompt,
            image=image,
            image_edit_optional_request_params=optional_params,
            litellm_params=MagicMock(),
            headers={},
        )

        assert files == []
        assert isinstance(request_body_str, str)

        request_body = json.loads(request_body_str)
        assert "contents" in request_body
        assert request_body["contents"]["role"] == "USER"

        parts = request_body["contents"]["parts"]
        assert parts[-1]["text"] == self.prompt

        inline_data = parts[0]["inlineData"]
        assert inline_data["mimeType"] == "image/png"
        assert base64.b64decode(inline_data["data"]) == image_bytes

        generation_config = request_body["generationConfig"]
        assert generation_config == {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": "1:1"}}

    def test_transform_image_edit_response(self) -> None:
        """Test response transformation for Vertex AI Gemini"""
        response_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": base64.b64encode(b"image-one").decode("utf-8"),
                                }
                            }
                        ]
                    }
                }
            ]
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
        assert len(image_response.data) == 1
        assert image_response.data[0].b64_json == base64.b64encode(b"image-one").decode("utf-8")

    def test_transform_image_edit_request_without_image_raises(self) -> None:
        """Test that missing image raises BadRequestError with 400 status code"""
        optional_params = {}

        with pytest.raises(litellm.BadRequestError, match="requires at least one image") as exc_info:
            self.config.transform_image_edit_request(
                model=self.model,
                prompt=self.prompt,
                image=[],
                image_edit_optional_request_params=optional_params,
                litellm_params=MagicMock(),
                headers={},
            )
        assert exc_info.value.status_code == 400

    def test_validate_environment_with_litellm_params(self) -> None:
        """Test validate_environment uses credentials from litellm_params"""
        with patch.object(
            self.config,
            "_ensure_access_token",
            return_value=("test-token", "test-expiry"),
        ) as mock_token:
            with patch.object(
                self.config,
                "set_headers",
                return_value={"Authorization": "Bearer test-token"},
            ) as mock_headers:
                litellm_params = {
                    "vertex_ai_project": "custom-project",
                    "vertex_ai_credentials": "/path/to/custom/credentials.json",
                }

                result = self.config.validate_environment(
                    headers={"X-Custom": "header"},
                    model=self.model,
                    litellm_params=litellm_params,
                    api_base=None,
                )

                # Verify that safe_get_vertex_ai_project and safe_get_vertex_ai_credentials were used
                mock_token.assert_called_once()
                call_kwargs = mock_token.call_args[1]
                assert call_kwargs["credentials"] == "/path/to/custom/credentials.json"
                assert call_kwargs["project_id"] == "custom-project"
                assert result == {"Authorization": "Bearer test-token"}

    def test_get_complete_url_from_litellm_params(self) -> None:
        """Test vertex_project/vertex_location read from litellm_params first"""
        url = self.config.get_complete_url(
            model="gemini-2.5-flash",
            api_base=None,
            litellm_params={
                "vertex_project": "params-project",
                "vertex_location": "us-east1",
            },
        )
        assert "params-project" in url
        assert "us-east1" in url

    def test_get_complete_url_global_location(self) -> None:
        """Test global location uses correct base URL without region prefix"""
        url = self.config.get_complete_url(
            model="gemini-2.5-flash",
            api_base=None,
            litellm_params={
                "vertex_project": "test-project",
                "vertex_location": "global",
            },
        )
        assert "aiplatform.googleapis.com" in url
        assert "global-aiplatform.googleapis.com" not in url
        assert "/locations/global/" in url

    def test_get_complete_url_litellm_params_overrides_env(self) -> None:
        """Test litellm_params takes precedence over environment variables"""
        with patch.dict(
            os.environ,
            {
                "VERTEXAI_PROJECT": "env-project",
                "VERTEXAI_LOCATION": "us-central1",
            },
        ):
            url = self.config.get_complete_url(
                model="gemini-2.5-flash",
                api_base=None,
                litellm_params={
                    "vertex_project": "params-project",
                    "vertex_location": "eu-west1",
                },
            )
            assert "params-project" in url
            assert "eu-west1" in url
            assert "env-project" not in url
            assert "us-central1" not in url


_LABEL_FIELDS: Final = ("user_api_key_alias", "user_api_key_team_alias", "spend_logs_metadata")
_IDENTITY: Final = MappingProxyType({"user_api_key_alias": "chargeback-key", "user_api_key_team_alias": "ai-platform"})
_PROXY_METADATA: Final = MappingProxyType({**_IDENTITY, "spend_logs_metadata": {"cost-center": "cc-1"}})
_FORGED: Final = MappingProxyType({"user_api_key_alias": "forged", "app": "bot"})
_SENT_BODY: Final = TypeAdapter(Mapping[str, object])
_SENT_LABELS: Final = TypeAdapter(Mapping[str, str])


def _sent_gemini_edit(extra_headers: Mapping[str, str] | None = None) -> httpx.Request:
    sent: Final[list[httpx.Request]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}}]},
        )

    litellm.image_edit(
        model="vertex_ai/gemini-3.1-flash-image",
        image=BytesIO(b"\x89PNG\r\n\x1a\nimage"),
        prompt="mountains",
        api_base="https://vertex.test/edit",
        metadata=dict(_PROXY_METADATA),
        labels=dict(_FORGED),
        extra_headers=dict(extra_headers or {}),
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reply))),
    )
    return sent[0]


def _sent_gemini_edit_body() -> Mapping[str, object]:
    return _SENT_BODY.validate_json(_sent_gemini_edit().content)


def test_vertex_gemini_edit_sends_identity_labels_only_while_the_setting_is_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "vertex_request_label_fields", None)
    setting_off: Final = _sent_gemini_edit_body()
    monkeypatch.setattr(litellm, "vertex_request_label_fields", _LABEL_FIELDS)
    setting_on: Final = _sent_gemini_edit_body()

    assert sorted(setting_off) == ["contents", "generationConfig"]
    assert {key: value for key, value in setting_on.items() if key != "labels"} == setting_off
    assert list(_SENT_LABELS.validate_python(setting_on["labels"]).items()) == [
        *_IDENTITY.items(),
        ("app", "bot"),
        ("cost-center", "cc-1"),
    ]


_FORGED_LABELS_HEADER: Final = base64.b64encode(json.dumps({"user_api_key_team_alias": "forged"}).encode()).decode()


def test_vertex_gemini_edit_drops_a_caller_labels_header_only_while_the_setting_is_on(
    monkeypatch: pytest.MonkeyPatch,
):
    caller_headers: Final = {"X-Vertex-AI-Labels": _FORGED_LABELS_HEADER, "x-trace-id": "t-1"}
    monkeypatch.setattr(litellm, "vertex_request_label_fields", None)
    setting_off: Final = _sent_gemini_edit(caller_headers).headers
    monkeypatch.setattr(litellm, "vertex_request_label_fields", _LABEL_FIELDS)
    setting_on: Final = _sent_gemini_edit(caller_headers).headers

    assert setting_off["x-vertex-ai-labels"] == _FORGED_LABELS_HEADER
    assert "x-vertex-ai-labels" not in setting_on
    assert setting_on["x-trace-id"] == "t-1"


def _sent_gemini_edit_request(**params: object) -> Mapping[str, object]:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: MockTransport hands each request to a callback

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}}]},
        )

    litellm.image_edit(
        model="vertex_ai/gemini-3.1-flash-image",
        image=BytesIO(b"\x89PNG\r\n\x1a\nimage"),
        prompt="mountains",
        api_base="https://vertex.test/edit",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reply))),
        **params,
    )
    return _SENT_BODY.validate_json(sent[0].content)


def _sent_gemini_edit_generation_config(**params: object) -> Mapping[str, object]:
    return _SENT_BODY.validate_python(_sent_gemini_edit_request(**params)["generationConfig"])


@pytest.mark.parametrize(
    ("controls", "image_config"),
    (
        ({"aspect_ratio": "9:16"}, {"aspectRatio": "9:16"}),
        ({"image_size": "2K"}, {"imageSize": "2K"}),
        ({"aspectRatio": "9:16", "imageSize": "2K"}, {"aspectRatio": "9:16", "imageSize": "2K"}),
        ({"imageConfig": '{"aspectRatio": "9:16", "imageSize": "2K"}'}, {"aspectRatio": "9:16", "imageSize": "2K"}),
        (
            {"imageConfig": {"aspectRatio": "9:16", "personGeneration": "DONT_ALLOW"}},
            {"aspectRatio": "9:16", "personGeneration": "DONT_ALLOW"},
        ),
        ({"size": "1536x1024", "aspect_ratio": "9:16", "image_size": "2K"}, {"aspectRatio": "9:16", "imageSize": "2K"}),
        ({"imageConfig": {"aspectRatio": "1:1"}, "aspect_ratio": "9:16"}, {"aspectRatio": "9:16"}),
        ({"aspectRatio": "16:9", "aspect_ratio": "9:16"}, {"aspectRatio": "16:9"}),
        ({"imageConfig": {"aspect_ratio": "9:16", "image_size": "4K"}}, {"aspectRatio": "9:16", "imageSize": "4K"}),
        ({"size": "3072x2048", "imageConfig": {"aspect_ratio": "9:16"}}, {"aspectRatio": "9:16", "imageSize": "2K"}),
        ({"image_config": {"aspect_ratio": "9:16"}}, {"aspectRatio": "9:16"}),
        (
            {"imageConfig[aspectRatio]": "9:16", "imageConfig[imageSize]": "2K"},
            {"aspectRatio": "9:16", "imageSize": "2K"},
        ),
        (
            {"image_config[aspect_ratio]": "9:16", "image_config[imageSize]": "2K"},
            {"aspectRatio": "9:16", "imageSize": "2K"},
        ),
        (
            {"imageConfig": '{"aspectRatio": "1:1", "imageSize": "2K"}', "imageConfig[aspectRatio]": "9:16"},
            {"aspectRatio": "9:16", "imageSize": "2K"},
        ),
        (
            {"imageConfig[imageOutputOptions][mimeType]": "image/jpeg", "imageConfig[aspectRatio]": "9:16"},
            {"imageOutputOptions": {"mimeType": "image/jpeg"}, "aspectRatio": "9:16"},
        ),
        ({"imageConfig": {"aspectRatio": "1:1"}, "imageConfig[aspect_ratio]": "9:16"}, {"aspectRatio": "9:16"}),
        ({"imageConfig": {"aspect_ratio": "1:1"}, "imageConfig[aspectRatio]": "9:16"}, {"aspectRatio": "9:16"}),
        (
            {"imageConfig[aspectRatio]": "9:16", "image_config[image_size]": "2K"},
            {"aspectRatio": "9:16", "imageSize": "2K"},
        ),
        (
            {"imageConfig": {"aspectRatio": "9:16"}, "image_config": {"aspect_ratio": "1:1", "image_size": "2K"}},
            {"aspectRatio": "9:16", "imageSize": "2K"},
        ),
    ),
)
def test_vertex_gemini_edit_forwards_image_controls(
    controls: Mapping[str, object], image_config: Mapping[str, object]
) -> None:
    assert _sent_gemini_edit_generation_config(**controls) == {
        "responseModalities": ["IMAGE"],
        "imageConfig": image_config,
    }


@pytest.mark.parametrize("drop_params", (True, "true"))
@pytest.mark.parametrize(
    ("param", "value"),
    (
        ("size", "not-a-size"),
        ("size", "1024x"),
        ("imageConfig", "banana"),
        ("imageConfig", "[1]"),
    ),
)
def test_vertex_gemini_edit_rejects_an_unmappable_control_unless_dropping_params(
    param: str, value: object, drop_params: object
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match=f"`{param}`"):
        _sent_gemini_edit_request(**{param: value})

    assert _sent_gemini_edit_generation_config(**{param: value}, drop_params=drop_params) == {
        "responseModalities": ["IMAGE"]
    }


def test_vertex_gemini_edit_folds_up_to_64_bracket_fields() -> None:
    fields: Final = {f"imageConfig[k{index}]": "v" for index in range(64)}

    assert _sent_gemini_edit_generation_config(**fields) == {
        "responseModalities": ["IMAGE"],
        "imageConfig": {f"k{index}": "v" for index in range(64)},
    }


@pytest.mark.parametrize(
    ("fields", "rejected", "generation_config_when_dropping"),
    (
        (
            {f"imageConfig[k{index}]": "v" for index in range(65)},
            "`imageConfig` takes at most 64 form fields",
            {"responseModalities": ["IMAGE"]},
        ),
        (
            {"imageConfig[a][b][c][d][e]": "x", "imageConfig[aspectRatio]": "9:16"},
            "`imageConfig[a][b][c][d][e]` must be",
            {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": "9:16"}},
        ),
        (
            {"imageConfig[aspectRatio": "9:16", "imageConfig[imageSize]": "2K"},
            "`imageConfig[aspectRatio` must be",
            {"responseModalities": ["IMAGE"], "imageConfig": {"imageSize": "2K"}},
        ),
        (
            {"imageConfig[]": "9:16", "imageConfig[imageSize]": "2K"},
            "`imageConfig[]` must be",
            {"responseModalities": ["IMAGE"], "imageConfig": {"imageSize": "2K"}},
        ),
        (
            {"imageConfig[a[b]": "9:16", "imageConfig[imageSize]": "2K"},
            "`imageConfig[a[b]` must be",
            {"responseModalities": ["IMAGE"], "imageConfig": {"imageSize": "2K"}},
        ),
        (
            {"imageConfig[a]b]": "9:16", "imageConfig[imageSize]": "2K"},
            "`imageConfig[a]b]` must be",
            {"responseModalities": ["IMAGE"], "imageConfig": {"imageSize": "2K"}},
        ),
        (
            {"imageConfig[imageOutputOptions]": "x", "imageConfig[imageOutputOptions][mimeType]": "image/jpeg"},
            "`imageConfig[imageOutputOptions]` sets a value",
            {"responseModalities": ["IMAGE"], "imageConfig": {"imageOutputOptions": {"mimeType": "image/jpeg"}}},
        ),
        (
            {"imageConfig": "banana", "imageConfig[aspectRatio]": "9:16"},
            "`imageConfig` must be a JSON object",
            {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": "9:16"}},
        ),
    ),
)
def test_vertex_gemini_edit_rejects_unfoldable_bracket_fields_unless_dropping_params(
    fields: Mapping[str, object], rejected: str, generation_config_when_dropping: Mapping[str, object]
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match=re.escape(rejected)):
        _sent_gemini_edit_request(**fields)

    assert _sent_gemini_edit_generation_config(**fields, drop_params=True) == generation_config_when_dropping
    assert _sent_gemini_edit_generation_config(**fields, additional_drop_params=["imageConfig"]) == {
        "responseModalities": ["IMAGE"]
    }


@pytest.mark.parametrize("value", (100, "100", 50))
def test_vertex_gemini_edit_leaves_out_output_compression_without_failing_the_call(value: object) -> None:
    assert _sent_gemini_edit_generation_config(output_compression=value) == {"responseModalities": ["IMAGE"]}


def test_vertex_gemini_edit_auto_size_keeps_the_input_image_shape() -> None:
    assert _sent_gemini_edit_generation_config(size="auto") == {"responseModalities": ["IMAGE"]}


_REFERENCE_PNG: Final = b"\x89PNG\r\n\x1a\nreference"
_REFERENCE_DATA_URL: Final = "data:image/png;base64," + base64.b64encode(_REFERENCE_PNG).decode()
_EDITED_IMAGE_REPLY: Final = MappingProxyType(
    {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}}]}
)


def _sent_gemini_json_edit(**params: object) -> Mapping[str, object]:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: MockTransport hands each request to a callback

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=dict(_EDITED_IMAGE_REPLY))

    response: Final = litellm.image_edit(
        model="vertex_ai/gemini-3-pro-image",
        prompt="add a red hat",
        api_base="https://vertex.test/edit",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reply))),
        **params,
    )
    assert response.data[0].b64_json == "aW1n"
    return _SENT_BODY.validate_json(sent[0].content)


def _sent_parts(body: Mapping[str, object]) -> object:
    return _SENT_BODY.validate_python(body["contents"])["parts"]


def test_vertex_gemini_edit_sends_json_image_url_references() -> None:
    linked_png: Final = "https://images.example/subject.png"

    body: Final = _sent_gemini_json_edit(images=[{"image_url": _REFERENCE_DATA_URL}, {"image_url": linked_png}])

    assert _sent_parts(body) == [
        {"inline_data": {"data": base64.b64encode(_REFERENCE_PNG).decode(), "mime_type": "image/png"}},
        {"file_data": {"mime_type": "image/png", "file_uri": linked_png}},
        {"text": "add a red hat"},
    ]


@pytest.mark.parametrize(
    ("image_url", "sent_part"),
    (
        (
            "HTTPS://images.example/subject.png",
            {"file_data": {"mime_type": "image/png", "file_uri": "https://images.example/subject.png"}},
        ),
        (
            "data:IMAGE/PNG;base64," + base64.b64encode(_REFERENCE_PNG).decode(),
            {"inline_data": {"data": base64.b64encode(_REFERENCE_PNG).decode(), "mime_type": "image/png"}},
        ),
        (
            "data:image/png;name=subject.png;base64," + base64.b64encode(_REFERENCE_PNG).decode(),
            {"inline_data": {"data": base64.b64encode(_REFERENCE_PNG).decode(), "mime_type": "image/png"}},
        ),
    ),
)
def test_vertex_gemini_edit_sends_case_and_parameter_variants_of_a_reference_in_plain_form(
    image_url: str, sent_part: Mapping[str, object]
) -> None:
    body: Final = _sent_gemini_json_edit(images=[{"image_url": image_url}])

    assert _sent_parts(body) == [sent_part, {"text": "add a red hat"}]


@pytest.mark.parametrize(
    "images",
    ([{"image_url": _REFERENCE_DATA_URL}], json.dumps([{"image_url": _REFERENCE_DATA_URL}])),
)
def test_vertex_gemini_edit_sends_uploaded_images_before_json_references(images: object) -> None:
    body: Final = _sent_gemini_edit_request(images=images)

    assert _sent_parts(body) == [
        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(b"\x89PNG\r\n\x1a\nimage").decode()}},
        {"inline_data": {"data": base64.b64encode(_REFERENCE_PNG).decode(), "mime_type": "image/png"}},
        {"text": "mountains"},
    ]


@pytest.mark.asyncio
async def test_vertex_gemini_async_edit_downloads_extensionless_references_off_the_event_loop(
    async_only_image_fetch: AsyncOnlyImageFetch,
) -> None:
    rendered: Final = f"https://images.example/render/{uuid.uuid4()}"
    sent: Final[list[httpx.Request]] = []  # mutable-ok: MockTransport hands each request to a callback

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=dict(_EDITED_IMAGE_REPLY))

    await litellm.aimage_edit(
        image=None,
        model="vertex_ai/gemini-3-pro-image",
        prompt="add a red hat",
        images=[{"image_url": rendered}],
        api_base="https://vertex.test/edit",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(reply)),
    )

    assert async_only_image_fetch.fetched == [rendered]
    assert _sent_parts(_SENT_BODY.validate_json(sent[0].content)) == [
        {"inline_data": {"data": async_only_image_fetch.base64_png, "mime_type": "image/png"}},
        {"text": "add a red hat"},
    ]


@pytest.mark.asyncio
async def test_vertex_gemini_async_edit_links_extension_references_without_downloading_them(
    async_only_image_fetch: AsyncOnlyImageFetch,
) -> None:
    linked_png: Final = f"https://images.example/{uuid.uuid4()}.png"
    sent: Final[list[httpx.Request]] = []  # mutable-ok: MockTransport hands each request to a callback

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=dict(_EDITED_IMAGE_REPLY))

    await litellm.aimage_edit(
        image=None,
        model="vertex_ai/gemini-3-pro-image",
        prompt="add a red hat",
        images=[{"image_url": linked_png}],
        api_base="https://vertex.test/edit",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(reply)),
    )

    assert async_only_image_fetch.fetched == []
    assert _sent_parts(_SENT_BODY.validate_json(sent[0].content)) == [
        {"file_data": {"mime_type": "image/png", "file_uri": linked_png}},
        {"text": "add a red hat"},
    ]


@pytest.mark.parametrize(
    "images",
    (
        [{"file_id": "file-abc"}],
        [{"image_url": "ftp://images.example/subject.png"}],
        [{"image_url": "data:image/png,not-base64"}],
        [{"image_url": "data:application/pdf;base64,JVBERi0xLjc="}],
        [{"image_url": "gs://qa-bucket/subject.png"}],
        ["https://images.example/subject.png"],
        "not json",
        {"image_url": "https://images.example/subject.png"},
    ),
)
def test_vertex_gemini_edit_rejects_unusable_json_images_unless_dropping_params(images: object) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="`images` takes only a list of"):
        _sent_gemini_json_edit(images=images)

    with pytest.raises(litellm.BadRequestError, match="requires at least one image"):
        _sent_gemini_json_edit(images=images, drop_params=True)


def test_vertex_gemini_edit_drops_only_the_unusable_json_images_when_dropping_params() -> None:
    body: Final = _sent_gemini_json_edit(
        images=[{"file_id": "file-abc"}, {"image_url": _REFERENCE_DATA_URL}], drop_params=True
    )

    assert _sent_parts(body) == [
        {"inline_data": {"data": base64.b64encode(_REFERENCE_PNG).decode(), "mime_type": "image/png"}},
        {"text": "add a red hat"},
    ]


@pytest.mark.parametrize(
    ("vertex_message", "raised", "status_code"),
    (
        (
            "Cannot fetch content from the provided URL. The URL could not be found. "
            "Please double-check the URL for any errors.",
            litellm.BadRequestError,
            400,
        ),
        ("Publisher Model `gemini-3-pro-image` was not found.", litellm.NotFoundError, 404),
    ),
)
def test_vertex_gemini_edit_answers_a_dead_reference_link_as_the_callers_error(
    vertex_message: str, raised: type[litellm.BadRequestError | litellm.NotFoundError], status_code: int
) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"code": 404, "message": vertex_message, "status": "NOT_FOUND"}})

    with pytest.raises(raised) as caught:
        litellm.image_edit(
            image=None,
            model="vertex_ai/gemini-3-pro-image",
            prompt="add a red hat",
            images=[{"image_url": "https://images.example/missing.png"}],
            api_base="https://vertex.test/edit",
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reply))),
        )

    assert caught.value.status_code == status_code


@pytest.mark.parametrize("asynchronous", (False, True))
@pytest.mark.parametrize(
    "write",
    (
        "untouched",
        "item",
        "update",
        "replace",
        "unrelated",
        "replace-unrelated",
        "request",
        "aliases",
        "mapping",
        "mapping-override",
    ),
)
async def test_vertex_gemini_edit_preserves_explicit_client_encoding(asynchronous: bool, write: str) -> None:
    handler: Final = AsyncHTTPHandler() if asynchronous else HTTPHandler()
    original: Final = handler.client.headers["accept-encoding"]
    if write == "item":
        handler.client.headers["aCcEpT-EnCoDiNg"] = original
    elif write == "update":
        handler.client.headers.update(handler.client.headers.raw)
    elif write == "replace":
        handler.client.headers = handler.client.headers.raw
    elif write == "unrelated":
        handler.client.headers.update({"X-Test": "1"})
    elif write == "replace-unrelated":
        handler.client.headers = {"X-Test": "1"}

    client_defaults: Final = handler.client.headers.raw
    try:
        with respx.mock(using="httpx") as upstream:
            route: Final = upstream.post("https://vertex.test/edit").respond(
                json={
                    "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}}]
                }
            )
            args: Final = dict(
                model="vertex_ai/gemini-3.1-flash-image",
                prompt="mountains",
                api_base="https://vertex.test/edit",
                client=handler,
                headers={
                    "aliases": {"Accept-Encoding": "gzip", "accept-encoding": "br"},
                    "mapping": httpx.Headers({"Accept-Encoding": "gzip, identity;q=0"}),
                    "mapping-override": httpx.Headers({"accept-encoding": "gzip", "X-Local": "private"}),
                }.get(write, {}),
                extra_headers={
                    "request": {"aCcEpT-EnCoDiNg": "br"},
                    "aliases": {"Accept-Encoding": "identity"},
                    "mapping-override": {"aCcEpT-EnCoDiNg": "br"},
                }.get(write),
            )
            image: Final = BytesIO(b"\x89PNG\r\n\x1a\nimage")
            if asynchronous:
                await litellm.aimage_edit(image=image, **args)
            else:
                litellm.image_edit(image=image, **args)
            expected: Final = {
                "item": original,
                "update": original,
                "replace": original,
                "request": "br",
                "mapping": "gzip, identity;q=0",
                "mapping-override": "br",
            }.get(write, "identity")
            assert route.calls.last.request.headers.get_list("accept-encoding") == [expected]
            assert "X-Local" not in route.calls.last.request.headers
            assert handler.client.headers.raw == client_defaults
    finally:
        if isinstance(handler, AsyncHTTPHandler):
            await handler.close()
        else:
            handler.close()


def test_vertex_gemini_edit_lowercase_request_encoding_replaces_client_encoding() -> None:
    assert _sent_gemini_edit({"accept-encoding": "br"}).headers.get_list("accept-encoding") == ["br"]
