import base64
import datetime
import json
import threading
from collections.abc import Mapping
from contextlib import AsyncExitStack
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from google.oauth2.credentials import Credentials
from google.auth.transport import Request
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.cost.image.providers.vertex_ai import cost_calculator
from litellm.exceptions import UnprocessableEntityError
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.gemini.image_generation.transformation import GoogleImageGenConfig
from litellm.llms.vertex_ai.image_generation import (
    get_vertex_ai_image_generation_config,
)
from litellm.llms.vertex_ai.image_generation.vertex_gemini_transformation import (
    VertexAIGeminiImageGenerationConfig,
)
from litellm.types.utils import ImageResponse


@pytest.mark.parametrize("size", ("1536x1024", "1024x1536", "3072x2048", "256x256", "512x512", "4096x4096"))
@pytest.mark.parametrize("model", ("gemini-3.1-flash-image", "gemini-3-pro-image", "gemini-3.1-flash-lite-image"))
def test_vertex_gemini_size_matches_direct_gemini_request(size: str, model: str) -> None:
    vertex: Final = VertexAIGeminiImageGenerationConfig()
    direct: Final = GoogleImageGenConfig()
    vertex_request: Final = vertex.transform_image_generation_request(
        model, "mountains", vertex.map_openai_params({"size": size}, {}, model, False), {}, {}
    )
    direct_request: Final = direct.transform_image_generation_request(
        model, "mountains", direct.map_openai_params({"size": size}, {}, model, False), {}, {}
    )
    assert vertex_request["generationConfig"].get("imageConfig") == direct_request["generationConfig"].get(
        "imageConfig"
    )


def test_vertex_generation_warns_when_size_ratio_is_approximated(caplog: pytest.LogCaptureFixture) -> None:
    mapped: Final = VertexAIGeminiImageGenerationConfig().map_openai_params(
        {"size": "100000x1"}, {}, "gemini-3.1-flash-image", False
    )
    assert "100000x1" in caplog.text
    assert str(mapped["aspectRatio"]) in caplog.text


@pytest.mark.parametrize("size_first", (True, False))
@pytest.mark.parametrize(
    "overrides",
    (
        {"aspect_ratio": "9:16", "image_size": "2K"},
        {"imageConfig": {"aspectRatio": "9:16", "imageSize": "2K"}},
    ),
)
def test_vertex_gemini_explicit_image_settings_override_size(size_first: bool, overrides: dict[str, object]) -> None:
    model: Final = "gemini-3.1-flash-image"
    config: Final = VertexAIGeminiImageGenerationConfig()
    params: Final = {"size": "1536x1024", **overrides} if size_first else {**overrides, "size": "1536x1024"}
    request: Final = config.transform_image_generation_request(
        model, "mountains", config.map_openai_params(params, {}, model, False), {}, {}
    )
    assert request["generationConfig"]["imageConfig"] == {"aspectRatio": "9:16", "imageSize": "2K"}


class TestVertexAIGeminiImageGenerationConfig:
    def setup_method(self):
        """Set up test fixtures"""
        self.config = VertexAIGeminiImageGenerationConfig()

    def test_get_supported_openai_params(self):
        """Test get_supported_openai_params returns correct params"""
        supported = self.config.get_supported_openai_params("gemini-2.5-flash-image")
        assert "n" in supported
        assert "size" in supported

    def test_map_openai_params_n(self):
        non_default_params = {"n": 3}
        optional_params = {}
        result = self.config.map_openai_params(non_default_params, optional_params, "gemini-2.5-flash-image", False)
        assert self.config.get_request_count("gemini-2.5-flash-image", result) == 3

    def test_map_openai_params_size(self):
        """Test mapping size parameter to aspectRatio"""
        non_default_params = {"size": "1024x1024"}
        optional_params = {}
        result = self.config.map_openai_params(non_default_params, optional_params, "gemini-2.5-flash-image", False)
        assert result.get("aspectRatio") == "1:1"

    def test_map_openai_params_size_16_9(self):
        """Test mapping 16:9 size"""
        non_default_params = {"size": "1792x1024"}
        optional_params = {}
        result = self.config.map_openai_params(non_default_params, optional_params, "gemini-2.5-flash-image", False)
        assert result.get("aspectRatio") == "16:9"

    @pytest.mark.parametrize(
        "size, expected_ratio",
        (("1024x1024", "1:1"), ("1792x1024", "16:9"), ("1024x1792", "9:16"), ("1280x896", "4:3"), ("896x1280", "3:4")),
    )
    def test_map_openai_params_legacy_sizes(self, size: str, expected_ratio: str) -> None:
        mapped: Final = self.config.map_openai_params({"size": size}, {}, "gemini-3.1-flash-image", False)
        assert mapped["aspectRatio"] == expected_ratio

    def test_get_supported_openai_params_includes_native_gemini_params(self):
        """Test that native Gemini imageConfig params are supported"""
        supported = self.config.get_supported_openai_params("gemini-3-pro-image-preview")
        assert "aspectRatio" in supported
        assert "aspect_ratio" in supported
        assert "imageSize" in supported
        assert "image_size" in supported
        assert "imageConfig" in supported

    def test_map_openai_params_aspect_ratio_camel_case(self):
        """Test mapping native aspectRatio parameter"""
        result = self.config.map_openai_params({"aspectRatio": "9:16"}, {}, "gemini-3-pro-image-preview", False)
        assert result["aspectRatio"] == "9:16"

    def test_map_openai_params_aspect_ratio_snake_case(self):
        """Test mapping native aspect_ratio parameter"""
        result = self.config.map_openai_params({"aspect_ratio": "16:9"}, {}, "gemini-3-pro-image-preview", False)
        assert result["aspectRatio"] == "16:9"

    def test_map_openai_params_image_size_camel_case(self):
        """Test mapping native imageSize parameter"""
        result = self.config.map_openai_params({"imageSize": "4K"}, {}, "gemini-3-pro-image-preview", False)
        assert result["imageSize"] == "4K"

    def test_map_openai_params_image_size_snake_case(self):
        """Test mapping native image_size parameter"""
        result = self.config.map_openai_params({"image_size": "2K"}, {}, "gemini-3-pro-image-preview", False)
        assert result["imageSize"] == "2K"

    def test_map_openai_params_image_config_dict_stored_whole(self):
        """imageConfig dict is stored as-is so all fields survive"""
        result = self.config.map_openai_params(
            {"imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"}},
            {},
            "gemini-3.1-flash-image",
            False,
        )
        assert result["imageConfig"] == {"aspectRatio": "16:9", "imageSize": "2K"}

    def test_map_openai_params_image_config_all_fields(self):
        """All ImageConfig fields (personGeneration, imageOutputOptions) pass through"""
        payload = {
            "imageConfig": {
                "aspectRatio": "9:16",
                "imageSize": "4K",
                "personGeneration": "DONT_ALLOW",
                "imageOutputOptions": {
                    "mimeType": "image/jpeg",
                    "compressionQuality": 80,
                },
            }
        }
        result = self.config.map_openai_params(payload, {}, "gemini-3.1-flash-image", False)
        assert result["imageConfig"] == payload["imageConfig"]

    def test_transform_image_generation_request_from_image_config(self):
        """Full imageConfig dict is forwarded verbatim into generationConfig"""
        full_config = {
            "aspectRatio": "16:9",
            "imageSize": "2K",
            "personGeneration": "DONT_ALLOW",
            "imageOutputOptions": {"mimeType": "image/jpeg", "compressionQuality": 85},
        }
        mapped = self.config.map_openai_params(
            {"imageConfig": full_config},
            {},
            "gemini-3.1-flash-image",
            False,
        )
        request = self.config.transform_image_generation_request(
            model="gemini-3.1-flash-image",
            prompt="A nano banana on a desk",
            optional_params=mapped,
            litellm_params={},
            headers={},
        )
        assert request["generationConfig"]["imageConfig"] == full_config

    def test_transform_image_generation_flat_params_override_image_config(self):
        """Explicit flat params win over the same key inside imageConfig"""
        request = self.config.transform_image_generation_request(
            model="gemini-3.1-flash-image",
            prompt="A nano banana",
            optional_params={
                "imageConfig": {"aspectRatio": "1:1", "personGeneration": "DONT_ALLOW"},
                "aspectRatio": "16:9",  # should win
            },
            litellm_params={},
            headers={},
        )
        assert request["generationConfig"]["imageConfig"]["aspectRatio"] == "16:9"
        assert request["generationConfig"]["imageConfig"]["personGeneration"] == "DONT_ALLOW"

    def test_transform_image_generation_request_basic(self):
        """Test basic request transformation"""
        request = self.config.transform_image_generation_request(
            model="gemini-2.5-flash-image",
            prompt="A nano banana",
            optional_params={},
            litellm_params={},
            headers={},
        )
        assert "contents" in request
        assert "generationConfig" in request
        assert request["generationConfig"]["responseModalities"] == ["IMAGE"]
        assert request["contents"][0]["parts"][0]["text"] == "A nano banana"

    def test_transform_image_generation_request_with_aspect_ratio(self):
        """Test request transformation with aspectRatio"""
        request = self.config.transform_image_generation_request(
            model="gemini-2.5-flash-image",
            prompt="A nano banana",
            optional_params={"aspectRatio": "16:9"},
            litellm_params={},
            headers={},
        )
        assert request["generationConfig"]["imageConfig"]["aspectRatio"] == "16:9"

    def test_transform_image_generation_request_with_image_size(self):
        """Test request transformation with imageSize (Gemini 3 Pro)"""
        request = self.config.transform_image_generation_request(
            model="gemini-3-pro-image-preview",
            prompt="A nano banana",
            optional_params={"imageSize": "4K"},
            litellm_params={},
            headers={},
        )
        assert request["generationConfig"]["imageConfig"]["imageSize"] == "4K"

    def test_map_openai_params_web_search_options(self):
        """Test web_search_options maps to googleSearch tool"""
        result = self.config.map_openai_params({"web_search_options": {}}, {}, "gemini-3.1-flash-image-preview", False)
        assert result["tools"] == [{"googleSearch": {}}]

    def test_transform_image_generation_request_with_web_search_tools(self):
        """Test request transformation includes googleSearch tools"""
        request = self.config.transform_image_generation_request(
            model="gemini-3.1-flash-image-preview",
            prompt="Generate an image of the latest iPhone",
            optional_params={"tools": [{"googleSearch": {}}]},
            litellm_params={},
            headers={},
        )
        assert request["tools"] == [{"googleSearch": {}}]

    def test_transform_image_generation_request_forwards_tool_config(self):
        """Test request transformation forwards toolConfig side-effects from tool mapping"""
        mapped = self.config.map_openai_params(
            {"tools": [{"googleMaps": {"latitude": 37.7, "longitude": -122.4}}]},
            {},
            "gemini-3.1-flash-image-preview",
            False,
        )
        request = self.config.transform_image_generation_request(
            model="gemini-3.1-flash-image-preview",
            prompt="Generate an image of a coffee shop nearby",
            optional_params=mapped,
            litellm_params={},
            headers={},
        )
        assert request["tools"] == [{"googleMaps": {}}]
        assert request["toolConfig"] == {"retrievalConfig": {"latLng": {"latitude": 37.7, "longitude": -122.4}}}

    def test_transform_image_generation_request_with_candidate_count(self):
        """Test request transformation with candidate_count"""
        request = self.config.transform_image_generation_request(
            model="gemini-2.5-flash-image",
            prompt="A nano banana",
            optional_params={"candidate_count": 2},
            litellm_params={},
            headers={},
        )
        assert request["generationConfig"]["candidateCount"] == 2

    def test_transform_image_generation_request_with_n(self):
        request = self.config.transform_image_generation_request(
            model="gemini-2.5-flash-image",
            prompt="A nano banana",
            optional_params=self.config.map_openai_params({"n": 2}, {}, "gemini-2.5-flash-image", False),
            litellm_params={},
            headers={},
        )
        assert "candidateCount" not in request["generationConfig"]

    def test_transform_image_generation_response(self):
        """Test response transformation"""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "base64_encoded_image_data",
                                }
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 93,
                "promptTokensDetails": [
                    {
                        "modality": "TEXT",
                        "tokenCount": 54,
                    },
                    {
                        "modality": "IMAGE",
                        "tokenCount": 39,
                    },
                ],
                "candidatesTokenCount": 17,
                "totalTokenCount": 110,
            },
        }
        mock_response.headers = {}

        from litellm.types.utils import ImageResponse

        model_response = ImageResponse()
        result = self.config.transform_image_generation_response(
            model="gemini-2.5-flash-image",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert len(result.data) == 1
        assert result.data[0].b64_json == "base64_encoded_image_data"
        assert result.data[0].url is None
        assert result.usage.input_tokens == 93
        assert result.usage.input_tokens_details.text_tokens == 54
        assert result.usage.input_tokens_details.image_tokens == 39
        assert result.usage.output_tokens == 17
        assert result.usage.total_tokens == 110

    def test_transform_image_generation_response_preserves_usage_details_and_traffic_type(self):
        mock_response: Final = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "base64_encoded_image_data",
                                }
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 12,
                "candidatesTokenCount": 1300,
                "thoughtsTokenCount": 40,
                "totalTokenCount": 1352,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 12}],
                "candidatesTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 10},
                    {"modality": "IMAGE", "tokenCount": 1290},
                ],
                "trafficType": "ON_DEMAND_PRIORITY",
            },
        }
        mock_response.headers = {}

        model_response: Final = ImageResponse()
        result: Final = self.config.transform_image_generation_response(
            model="gemini-3.1-flash-image",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.usage.output_tokens == 1340
        assert result.usage.input_tokens_details.model_dump() == {
            "text_tokens": 12,
            "image_tokens": 0,
            "cached_tokens": 0,
            "cached_tokens_details": None,
        }
        assert result.usage.completion_tokens_details == {
            "text_tokens": 10,
            "image_tokens": 1290,
            "reasoning_tokens": 40,
        }
        assert result.usage.output_tokens_details == result.usage.completion_tokens_details
        assert result._hidden_params["provider_specific_fields"] == {"traffic_type": "ON_DEMAND_PRIORITY"}

    def test_transform_image_generation_response_multiple_images(self):
        """Test response transformation with multiple images"""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "image1",
                                }
                            },
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "image2",
                                }
                            },
                        ]
                    }
                }
            ]
        }
        mock_response.headers = {}

        from litellm.types.utils import ImageResponse

        model_response = ImageResponse()
        result = self.config.transform_image_generation_response(
            model="gemini-2.5-flash-image",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert len(result.data) == 2
        assert result.data[0].b64_json == "image1"
        assert result.data[1].b64_json == "image2"

    def test_transform_image_generation_response_signature(self):
        """Test response transformation includes thoughtSignature for Gemini 3 Pro"""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "base64_encoded_image_data",
                                },
                                "thoughtSignature": "test_signature_abc123",
                            }
                        ]
                    }
                }
            ]
        }
        mock_response.headers = {}

        from litellm.types.utils import ImageResponse

        model_response = ImageResponse()
        result = self.config.transform_image_generation_response(
            model="gemini-3-pro-image-preview",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert len(result.data) == 1
        assert result.data[0].b64_json == "base64_encoded_image_data"
        assert result.data[0].provider_specific_fields["thought_signature"] == "test_signature_abc123"

    def test_transform_image_generation_response_tracks_web_search_requests(self):
        """Grounding queries are carried onto usage so search spend can be billed"""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "base64_encoded_image_data",
                                }
                            }
                        ]
                    },
                    "groundingMetadata": {"webSearchQueries": ["eiffel tower", "paris skyline"]},
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 93,
                "candidatesTokenCount": 17,
                "totalTokenCount": 110,
            },
        }
        mock_response.headers = {}

        from litellm.types.utils import ImageResponse

        result = self.config.transform_image_generation_response(
            model="gemini-2.5-flash-image",
            raw_response=mock_response,
            model_response=ImageResponse(),
            logging_obj=MagicMock(),
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.usage.web_search_requests == 2


class TestGetVertexAIImageGenerationConfig:
    """Test the router function that selects the correct config"""

    def test_get_gemini_model_config(self):
        """Test that Gemini models return Gemini config"""
        config = get_vertex_ai_image_generation_config("gemini-2.5-flash-image")
        assert isinstance(config, VertexAIGeminiImageGenerationConfig)

        config = get_vertex_ai_image_generation_config("gemini-3-pro-image-preview")
        assert isinstance(config, VertexAIGeminiImageGenerationConfig)

        config = get_vertex_ai_image_generation_config("vertex_ai/gemini-2.5-flash-image")
        assert isinstance(config, VertexAIGeminiImageGenerationConfig)

    def test_image_model_without_gemini_in_its_name_uses_the_generate_content_api(self) -> None:
        config: Final = get_vertex_ai_image_generation_config("next-image-model")
        url: Final = config.get_complete_url(
            api_base=None,
            api_key=None,
            model="next-image-model",
            optional_params={},
            litellm_params={"vertex_project": "test-project", "vertex_location": "us-central1"},
        )
        request: Final = config.transform_image_generation_request(
            model="next-image-model", prompt="a lighthouse", optional_params={}, litellm_params={}, headers={}
        )

        assert url.endswith("/publishers/google/models/next-image-model:generateContent")
        assert "instances" not in request
        assert "contents" in request


class TestVertexAIImageGenerationIntegration:
    """Integration tests for Vertex AI image generation"""

    def test_gemini_get_complete_url(self):
        """Test Gemini config URL generation"""
        config = VertexAIGeminiImageGenerationConfig()
        url = config.get_complete_url(
            api_base=None,
            api_key=None,
            model="gemini-2.5-flash-image",
            optional_params={},
            litellm_params={
                "vertex_project": "test-project",
                "vertex_location": "us-central1",
            },
        )
        assert "test-project" in url
        assert "us-central1" in url
        assert "gemini-2.5-flash-image" in url
        assert "generateContent" in url


def _transform_gemini_response(payload: object) -> ImageResponse:
    logging_obj: Final = Logging(
        model="gemini/gemini-2.5-flash-image",
        messages=[{"role": "user", "content": "Draw a red square."}],
        stream=False,
        call_type="image_generation",
        start_time=datetime.datetime(2024, 1, 1),
        litellm_call_id="vertex-gemini-image-response",
        function_id="vertex-gemini-image-response",
    )
    return VertexAIGeminiImageGenerationConfig().transform_image_generation_response(
        model="gemini-2.5-flash-image",
        raw_response=httpx.Response(200, json=payload),
        model_response=ImageResponse(),
        logging_obj=logging_obj,
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )


def test_gemini_image_generation_response_maps_usage_by_modality():
    response: Final = _transform_gemini_response(
        {
            "candidates": [{"content": {"parts": [{"inlineData": {"data": "aGVsbG8="}}]}}],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 7,
                "totalTokenCount": 12,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 3},
                    {"modality": "IMAGE", "tokenCount": 2},
                ],
            },
        }
    )

    assert [image.b64_json for image in response.data] == ["aGVsbG8="]
    assert response.usage.input_tokens == 5
    assert response.usage.output_tokens == 7
    assert response.usage.total_tokens == 12
    assert response.usage.input_tokens_details.text_tokens == 3
    assert response.usage.input_tokens_details.image_tokens == 2


@pytest.mark.parametrize("usage_metadata", [None, {}, [], "", 0])
def test_gemini_image_generation_response_with_falsy_usage_metadata_keeps_zeroed_usage(usage_metadata: object):
    response: Final = _transform_gemini_response(
        {
            "candidates": [
                {
                    "content": {"parts": [{"inlineData": {"data": "aGVsbG8="}}]},
                    "groundingMetadata": {"webSearchQueries": ["a"]},
                }
            ],
            "usageMetadata": usage_metadata,
        }
    )

    assert (response.usage.input_tokens, response.usage.output_tokens, response.usage.total_tokens) == (0, 0, 0)
    assert response.usage.web_search_requests == 1


@pytest.mark.parametrize("usage_metadata", ["not an object", ["not", "an", "object"], 7, True])
def test_gemini_image_generation_response_rejects_non_object_usage_metadata_without_echoing_it(
    usage_metadata: object,
):
    with pytest.raises(ValidationError) as exc_info:
        _transform_gemini_response(
            {
                "candidates": [{"content": {"parts": [{"inlineData": {"data": "aGVsbG8="}}]}}],
                "usageMetadata": usage_metadata,
            }
        )

    assert "input_value" not in str(exc_info.value)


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
        _transform_gemini_response(payload)


def test_gemini_image_generation_response_keeps_image_order_and_thought_signatures():
    response = _transform_gemini_response(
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
        }
    )

    assert [(image.b64_json, image.provider_specific_fields) for image in response.data or []] == [
        ("first", {"thought_signature": "sig-1"}),
        ("second", None),
        (None, None),
        ("fourth", {"thought_signature": {"nested": ["sig"]}}),
    ]


@pytest.mark.parametrize(
    "payload",
    [
        ["vertex-secret"],
        "vertex-secret",
        {"candidates": None},
        {"candidates": 7},
        {"candidates": "vertex-secret"},
        {"candidates": ["vertex-secret"]},
        {"candidates": [{"content": None}]},
        {"candidates": [{"content": "vertex-secret"}]},
        {"candidates": [{"content": ["vertex-secret"]}]},
        {"candidates": [{"content": {"parts": None}}]},
        {"candidates": [{"content": {"parts": [None]}}]},
        {"candidates": [{"content": {"parts": [7]}}]},
        {"candidates": [{"content": {"parts": ["inlineData vertex-secret"]}}]},
        {"candidates": [{"content": {"parts": [["inlineData", "vertex-secret"]]}}]},
        {"candidates": [{"content": {"parts": {"inlineData": "vertex-secret"}}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": None}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": 7}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": "data vertex-secret"}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": ["data", "vertex-secret"]}]}}]},
    ],
)
def test_gemini_image_generation_response_rejects_malformed_candidates_without_echoing_them(payload: object):
    with pytest.raises(ValidationError) as exc_info:
        _transform_gemini_response(payload)

    assert "vertex-secret" not in str(exc_info.value)


def _gemini_rejection_text(payload: object) -> str:
    with pytest.raises(ValidationError) as exc_info:
        _transform_gemini_response(payload)

    return str(exc_info.value)


@pytest.mark.parametrize("position", [403, 429])
@pytest.mark.parametrize("malformed_entry", [None, 7, "inlineData"])
def test_gemini_image_generation_response_rejection_text_is_the_same_wherever_the_malformed_entry_sits(
    position: int, malformed_entry: object
):
    late_parts = [*[{"text": "caption"}] * position, malformed_entry]
    late_candidates = [*[{"finishReason": "STOP"}] * position, malformed_entry]

    assert _gemini_rejection_text({"candidates": [{"content": {"parts": late_parts}}]}) == _gemini_rejection_text(
        {"candidates": [{"content": {"parts": [malformed_entry]}}]}
    )
    assert _gemini_rejection_text({"candidates": late_candidates}) == _gemini_rejection_text(
        {"candidates": [malformed_entry]}
    )


def test_gemini_image_generation_validation_uses_supplied_vertex_token() -> None:
    config: Final = VertexAIGeminiImageGenerationConfig()
    credentials_json: Final = json.dumps({"type": "authorized_user", "client_id": "test-client"})
    cache_key: Final = (credentials_json, "test-project")
    config._credentials_project_mapping[cache_key] = (
        Credentials(token="test-access-token"),
        "test-project",
    )
    try:
        headers: Final = config.validate_environment(
            headers={"X-Test": "preserved"},
            model="gemini-2.5-flash-image",
            messages=[],
            optional_params={},
            litellm_params={
                "vertex_project": "test-project",
                "vertex_location": "us-central1",
                "vertex_credentials": credentials_json,
            },
        )
    finally:
        config._credentials_project_mapping.pop(cache_key, None)

    assert headers == {
        "Content-Type": "application/json",
        "X-Test": "preserved",
        "Authorization": "Bearer test-access-token",
    }


_LABEL_FIELDS: Final = ("user_api_key_alias", "user_api_key_team_alias")
_FORGED_LABELS_HEADER: Final = base64.b64encode(json.dumps({"user_api_key_team_alias": "forged"}).encode()).decode()


_GEMINI_IMAGE_REPLY: Final = {
    "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}}]
}


def _sent_generation_headers(model: str, reply_json: Mapping[str, object]) -> httpx.Headers:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: MockTransport hands each request to a callback

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=reply_json)

    litellm.image_generation(
        model=model,
        prompt="a lighthouse",
        api_base="https://vertex.invalid/generate",
        metadata={"user_api_key_alias": "chargeback-key", "user_api_key_team_alias": "ai-platform"},
        extra_headers={"X-Vertex-AI-Labels": _FORGED_LABELS_HEADER, "x-trace-id": "t-1"},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reply))),
    )
    return sent[0].headers


def test_vertex_image_generation_drops_a_caller_labels_header_only_while_the_setting_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model: Final = "vertex_ai/gemini-3.1-flash-image"
    monkeypatch.setattr(litellm, "vertex_request_label_fields", None)
    setting_off: Final = _sent_generation_headers(model, _GEMINI_IMAGE_REPLY)
    monkeypatch.setattr(litellm, "vertex_request_label_fields", _LABEL_FIELDS)
    setting_on: Final = _sent_generation_headers(model, _GEMINI_IMAGE_REPLY)

    assert setting_off["x-vertex-ai-labels"] == _FORGED_LABELS_HEADER
    assert "x-vertex-ai-labels" not in setting_on
    assert setting_on["x-trace-id"] == "t-1"


_SENT_JSON: Final = TypeAdapter(Mapping[str, object])


def _sent_gemini_generation_request(**params: object) -> Mapping[str, object]:
    sent: Final[list[httpx.Request]] = []  # mutable-ok: MockTransport hands each request to a callback

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=_GEMINI_IMAGE_REPLY)

    litellm.image_generation(
        model="vertex_ai/gemini-3.1-flash-image",
        prompt="a lighthouse",
        api_base="https://vertex.invalid/generate",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reply))),
        **params,
    )
    return _SENT_JSON.validate_json(sent[0].content)


def _sent_gemini_generation_config(**params: object) -> Mapping[str, object]:
    return _SENT_JSON.validate_python(_sent_gemini_generation_request(**params)["generationConfig"])


@pytest.mark.parametrize(
    "label_params",
    ({"labels": {"team": "qa"}}, {"metadata": {"requester_metadata": {"team": "qa"}}}),
)
def test_vertex_gemini_generation_sends_the_callers_labels_without_the_identity_setting(
    label_params: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", None)

    assert _sent_gemini_generation_request(**label_params)["labels"] == {"team": "qa"}


@pytest.mark.parametrize("size", ("unknown", "0x1024", "-1x1024", "1024x", "3:2", 1024))
def test_vertex_gemini_generation_rejects_an_unmappable_size_unless_dropping_params(size: object) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="`size`"):
        _sent_gemini_generation_request(size=size)

    assert _sent_gemini_generation_config(size=size, drop_params=True) == {"responseModalities": ["IMAGE"]}


def test_vertex_gemini_generation_auto_size_leaves_the_aspect_ratio_to_the_model() -> None:
    assert _sent_gemini_generation_config(size="auto") == {"responseModalities": ["IMAGE"]}


@pytest.mark.parametrize("image_config", ("banana", "[1]", '"9:16"', 5, ["9:16"]))
def test_vertex_gemini_generation_rejects_a_non_object_image_config_unless_dropping_params(
    image_config: object,
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="`imageConfig`"):
        _sent_gemini_generation_request(imageConfig=image_config)

    assert _sent_gemini_generation_config(imageConfig=image_config, drop_params=True) == {
        "responseModalities": ["IMAGE"]
    }


def test_vertex_gemini_generation_reads_an_image_config_sent_as_a_json_string() -> None:
    sent: Final = _sent_gemini_generation_config(
        imageConfig='{"aspectRatio": "9:16", "imageSize": "2K", "personGeneration": "DONT_ALLOW"}', size="1536x1024"
    )
    assert sent == {
        "responseModalities": ["IMAGE"],
        "imageConfig": {"aspectRatio": "9:16", "imageSize": "2K", "personGeneration": "DONT_ALLOW"},
    }


@pytest.mark.parametrize("image_config", ({"aspectRatio": "9:16"}, {"aspect_ratio": "9:16"}))
def test_vertex_gemini_generation_image_config_overrides_the_size_in_either_key_spelling(
    image_config: Mapping[str, object],
) -> None:
    assert _sent_gemini_generation_config(imageConfig=image_config, size="3072x2048") == {
        "responseModalities": ["IMAGE"],
        "imageConfig": {"aspectRatio": "9:16", "imageSize": "2K"},
    }


@pytest.mark.parametrize(
    ("param", "value"),
    (("background", "auto"), ("background", "transparent"), ("moderation", "low"), ("output_compression", 50)),
)
def test_vertex_gemini_generation_leaves_out_openai_only_params_without_failing_the_call(
    param: str, value: object
) -> None:
    assert _sent_gemini_generation_config(**{param: value}) == {"responseModalities": ["IMAGE"]}


def test_vertex_gemini_generation_accepts_the_snake_case_image_config() -> None:
    assert _sent_gemini_generation_config(image_config={"aspect_ratio": "9:16"}) == {
        "responseModalities": ["IMAGE"],
        "imageConfig": {"aspectRatio": "9:16"},
    }
    with pytest.raises(litellm.UnsupportedParamsError, match="`image_config`"):
        _sent_gemini_generation_request(image_config="banana")


@pytest.mark.parametrize(
    ("dispatch", "client_encoding", "forwarded", "extra", "expected"),
    (
        ("sync", None, {}, {}, "identity"),
        ("worker", None, {}, {}, "identity"),
        ("async", None, {}, {}, "identity"),
        ("deleted", None, {}, {}, "identity"),
        ("sync", "gzip, identity;q=0", {}, {}, "gzip, identity;q=0"),
        ("worker", "gzip, identity;q=0", {}, {}, "gzip, identity;q=0"),
        ("async", "gzip, identity;q=0", {}, {}, "gzip, identity;q=0"),
        ("sync", "gzip", {}, {"accept-encoding": "br"}, "br"),
        ("worker", "gzip", {}, {"accept-encoding": "br"}, "br"),
        ("async", "gzip, identity;q=0", {}, {"accept-encoding": "br"}, "br"),
        ("async", "deflate", {"aCcEpT-EnCoDiNg": "gzip, identity;q=0"}, {}, "gzip, identity;q=0"),
        ("async", "deflate", {"Accept-Encoding": "gzip"}, {"X-Test": "1"}, "gzip"),
        ("async", "deflate", {"Accept-Encoding": "gzip"}, {"accept-encoding": "br"}, "br"),
    ),
)
async def test_vertex_gemini_generation_accept_encoding_on_the_wire(
    dispatch: str, client_encoding: str | None, forwarded: dict[str, str], extra: dict[str, str], expected: str
) -> None:
    url: Final = "https://vertex.test/generate"
    async with AsyncExitStack() as stack:
        if client_encoding is not None:
            defaults: Final = {"Accept-Encoding": client_encoding, "X-Image-Client": "supplied"}
            handler = (
                AsyncHTTPHandler(client=await stack.enter_async_context(httpx.AsyncClient(headers=defaults)))
                if dispatch == "async"
                else HTTPHandler(client=stack.enter_context(httpx.Client(headers=defaults)))
            )
        elif dispatch in ("async", "deleted"):
            handler = AsyncHTTPHandler()
            stack.push_async_callback(handler.close)
            if dispatch == "deleted":
                del handler.client.headers["accept-encoding"]
        else:
            handler = None
        original: Final = handler.client.headers.raw if handler else None
        with respx.mock(using="httpx") as upstream:
            route: Final = upstream.post(url).respond(json=_GEMINI_IMAGE_REPLY)
            params: Final = dict(
                model="vertex_ai/gemini-3.1-flash-image",
                prompt="a lighthouse",
                api_base=url,
                client=handler,
                headers=forwarded,
                extra_headers=extra,
            )
            if dispatch == "sync":
                litellm.image_generation(**params)
            else:
                await litellm.aimage_generation(**params)
            sent: Final = route.calls.last.request.headers
            assert sent.get_list("accept-encoding") == [expected]
            if client_encoding is not None:
                assert sent["X-Image-Client"] == "supplied"
            if handler:
                assert handler.client.headers.raw == original


def test_vertex_gemini_generation_keeps_client_encoding_with_dropped_extra_headers() -> None:
    url: Final = "https://vertex.test/generate"
    with httpx.Client(headers={"Accept-Encoding": "deflate"}) as client, respx.mock(using="httpx") as upstream:
        route: Final = upstream.post(url).respond(json=_GEMINI_IMAGE_REPLY)
        litellm.image_generation(
            model="vertex_ai/gemini-3.1-flash-image",
            prompt="test",
            api_base=url,
            client=HTTPHandler(client=client),
            extra_headers={"Accept-Encoding": "gzip"},
            additional_drop_params=["extra_headers"],
        )
    assert route.calls.last.request.headers.get_list("accept-encoding") == ["deflate"]


@pytest.mark.parametrize("asynchronous", (False, True))
async def test_vertex_gemini_generation_reuses_extra_headers_without_stale_encoding(asynchronous: bool) -> None:
    url: Final = "https://vertex.test/generate"
    extra: Final = {"accept-encoding": "gzip"}
    with respx.mock(using="httpx") as upstream:
        route: Final = upstream.post(url).respond(json=_GEMINI_IMAGE_REPLY)
        handler: Final = AsyncHTTPHandler()
        try:
            for encoding in ("gzip", "br"):
                extra["accept-encoding"] = encoding
                params: Final = dict(
                    model="vertex_ai/gemini-3.1-flash-image", prompt="test", api_base=url, extra_headers=extra
                )
                if asynchronous:
                    await litellm.aimage_generation(**params, client=handler)
                else:
                    litellm.image_generation(**params)
            assert [call.request.headers.get_list("accept-encoding") for call in route.calls] == [["gzip"], ["br"]]
            assert extra == {"accept-encoding": "br"}
        finally:
            await handler.close()


async def test_async_vertex_gemini_generation_keeps_client_encoding_on_connection_retry() -> None:
    url: Final = "https://vertex.test/generate"
    encoding: Final = "gzip, identity;q=0"
    with respx.mock(using="httpx") as upstream:
        route: Final = upstream.post(url).mock(
            side_effect=[httpx.ConnectError("scripted retry"), httpx.Response(200, json=_GEMINI_IMAGE_REPLY)]
        )
        handler: Final = AsyncHTTPHandler()
        handler.client.headers["Accept-Encoding"] = encoding
        try:
            await litellm.aimage_generation(
                model="vertex_ai/gemini-3.1-flash-image", prompt="test", api_base=url, client=handler
            )
        finally:
            await handler.close()
        assert [call.request.headers.get_list("accept-encoding") for call in route.calls] == [[encoding], [encoding]]


async def test_async_vertex_gemini_generation_refreshes_credentials_off_event_loop() -> None:
    event_loop_thread: Final = threading.get_ident()
    token: Final = "offline-test"

    class LocalCredentials(Credentials):
        def refresh(self, request: Request) -> None:
            assert threading.get_ident() != event_loop_thread
            self.token = token

    url: Final = "https://us-central1-aiplatform.googleapis.com/v1/projects/local-project/locations/us-central1/publishers/google/models/gemini-3.1-flash-image:generateContent"
    with (
        patch("google.auth.default", return_value=(LocalCredentials(token=None), "local-project")),
        respx.mock(using="httpx") as upstream,
    ):
        route: Final = upstream.post(url).respond(json=_GEMINI_IMAGE_REPLY)
        handler: Final = AsyncHTTPHandler()
        try:
            await litellm.aimage_generation(
                model="vertex_ai/gemini-3.1-flash-image",
                prompt="test",
                vertex_project="local-project",
                vertex_location="us-central1",
                client=handler,
            )
        finally:
            await handler.close()
        assert route.calls.last.request.headers["Authorization"] == f"Bearer {token}"


async def test_async_vertex_gemini_generation_parses_reply_off_event_loop() -> None:
    event_loop_thread: Final = threading.get_ident()

    class ImageReply(httpx.Response):
        parsed_on: int | None = None

        def json(self, **kwargs: object) -> object:
            self.parsed_on = threading.get_ident()
            return super().json(**kwargs)

    reply: Final = ImageReply(200, json=_GEMINI_IMAGE_REPLY)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: reply)) as client:
        await litellm.aimage_generation(
            model="vertex_ai/gemini-3.1-flash-image",
            prompt="a lighthouse",
            api_base="https://vertex.test/generate",
            client=AsyncHTTPHandler(client=client),
        )
    assert reply.parsed_on is not None
    assert reply.parsed_on != event_loop_thread
