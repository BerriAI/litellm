import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from litellm.llms.openrouter.common_utils import OpenRouterException
from litellm.llms.openrouter.image_generation.transformation import (
    OpenRouterImageGenerationConfig,
)
from litellm.types.utils import ImageResponse


class TestOpenRouterImageGenerationTransformation:
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.config = OpenRouterImageGenerationConfig()
        self.model = "google/gemini-2.5-flash-image"
        self.logging_obj = MagicMock()

    def test_get_supported_openai_params(self):
        """Test that get_supported_openai_params returns correct parameters."""
        supported_params = self.config.get_supported_openai_params(self.model)

        assert "size" in supported_params
        assert "quality" in supported_params
        assert "n" in supported_params
        assert len(supported_params) == 3

    def test_map_size_to_aspect_ratio_square(self):
        """Test mapping square sizes to aspect ratio."""
        assert self.config._map_size_to_aspect_ratio("256x256") == "1:1"
        assert self.config._map_size_to_aspect_ratio("512x512") == "1:1"
        assert self.config._map_size_to_aspect_ratio("1024x1024") == "1:1"

    def test_map_size_to_aspect_ratio_landscape(self):
        """Test mapping landscape sizes to aspect ratio."""
        assert self.config._map_size_to_aspect_ratio("1536x1024") == "3:2"
        assert self.config._map_size_to_aspect_ratio("1792x1024") == "16:9"

    def test_map_size_to_aspect_ratio_portrait(self):
        """Test mapping portrait sizes to aspect ratio."""
        assert self.config._map_size_to_aspect_ratio("1024x1536") == "2:3"
        assert self.config._map_size_to_aspect_ratio("1024x1792") == "9:16"

    def test_map_size_to_aspect_ratio_auto(self):
        """Test mapping auto size to default aspect ratio."""
        assert self.config._map_size_to_aspect_ratio("auto") == "1:1"

    def test_map_size_to_aspect_ratio_unknown(self):
        """Test mapping unknown size defaults to 1:1."""
        assert self.config._map_size_to_aspect_ratio("999x999") == "1:1"

    def test_map_quality_to_image_size_low(self):
        """Test mapping low quality values to 1K."""
        assert self.config._map_quality_to_image_size("low") == "1K"
        assert self.config._map_quality_to_image_size("standard") == "1K"
        assert self.config._map_quality_to_image_size("auto") == "1K"

    def test_map_quality_to_image_size_medium(self):
        """Test mapping medium quality to 2K."""
        assert self.config._map_quality_to_image_size("medium") == "2K"

    def test_map_quality_to_image_size_high(self):
        """Test mapping high quality values to 4K."""
        assert self.config._map_quality_to_image_size("high") == "4K"
        assert self.config._map_quality_to_image_size("hd") == "4K"

    def test_map_quality_to_image_size_unknown(self):
        """Test mapping unknown quality returns None."""
        assert self.config._map_quality_to_image_size("unknown") is None

    def test_map_openai_params_size_only(self):
        """Test that map_openai_params correctly maps size parameter."""
        non_default_params = {"size": "1024x1024"}
        optional_params = {}

        result = self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=self.model,
            drop_params=False,
        )

        assert "image_config" in result
        assert result["image_config"]["aspect_ratio"] == "1:1"

    def test_map_openai_params_quality_only(self):
        """Test that map_openai_params correctly maps quality parameter."""
        non_default_params = {"quality": "high"}
        optional_params = {}

        result = self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=self.model,
            drop_params=False,
        )

        assert "image_config" in result
        assert result["image_config"]["image_size"] == "4K"

    def test_map_openai_params_size_and_quality(self):
        """Test that map_openai_params correctly maps both size and quality."""
        non_default_params = {"size": "1792x1024", "quality": "hd"}
        optional_params = {}

        result = self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=self.model,
            drop_params=False,
        )

        assert "image_config" in result
        assert result["image_config"]["aspect_ratio"] == "16:9"
        assert result["image_config"]["image_size"] == "4K"

    def test_map_openai_params_with_n_parameter(self):
        """Test that map_openai_params correctly passes through n parameter."""
        non_default_params = {"size": "1024x1024", "n": 2}
        optional_params = {}

        result = self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=self.model,
            drop_params=False,
        )

        assert "image_config" in result
        assert result["image_config"]["aspect_ratio"] == "1:1"
        assert result["n"] == 2

    def test_map_openai_params_unsupported_param_drop_false(self):
        """Test that unsupported params are passed through when drop_params=False."""
        non_default_params = {"size": "1024x1024", "unsupported_param": "value"}
        optional_params = {}

        result = self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=self.model,
            drop_params=False,
        )

        assert "image_config" in result
        assert result["unsupported_param"] == "value"

    def test_map_openai_params_unsupported_param_drop_true(self):
        """Test that unsupported params are dropped when drop_params=True."""
        non_default_params = {"size": "1024x1024", "unsupported_param": "value"}
        optional_params = {}

        result = self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=self.model,
            drop_params=True,
        )

        assert "image_config" in result
        assert "unsupported_param" not in result

    def test_get_complete_url_default(self):
        """Test that get_complete_url returns default OpenRouter URL."""
        result = self.config.get_complete_url(
            api_base=None,
            api_key="test_key",
            model=self.model,
            optional_params={},
            litellm_params={},
        )

        assert result == "https://openrouter.ai/api/v1/chat/completions"

    def test_get_complete_url_with_custom_base(self):
        """Test that get_complete_url uses custom api_base."""
        custom_base = "https://custom.openrouter.ai/api/v1"

        result = self.config.get_complete_url(
            api_base=custom_base,
            api_key="test_key",
            model=self.model,
            optional_params={},
            litellm_params={},
        )

        assert result == f"{custom_base}/chat/completions"

    def test_get_complete_url_with_base_already_complete(self):
        """Test that get_complete_url doesn't duplicate /chat/completions."""
        custom_base = "https://custom.openrouter.ai/api/v1/chat/completions"

        result = self.config.get_complete_url(
            api_base=custom_base,
            api_key="test_key",
            model=self.model,
            optional_params={},
            litellm_params={},
        )

        assert result == custom_base

    @patch("litellm.llms.openrouter.image_generation.transformation.get_secret_str")
    def test_validate_environment_with_api_key(self, mock_get_secret):
        """Test that validate_environment correctly sets authorization header."""
        headers = {}
        api_key = "test_api_key"

        result = self.config.validate_environment(
            headers=headers,
            model=self.model,
            messages=[],
            optional_params={},
            litellm_params={},
            api_key=api_key,
        )

        assert result["Authorization"] == f"Bearer {api_key}"
        mock_get_secret.assert_not_called()

    @patch("litellm.llms.openrouter.image_generation.transformation.get_secret_str")
    def test_validate_environment_with_secret_key(self, mock_get_secret):
        """Test that validate_environment uses secret API key when api_key is None."""
        mock_get_secret.return_value = "secret_api_key"
        headers = {}

        result = self.config.validate_environment(
            headers=headers,
            model=self.model,
            messages=[],
            optional_params={},
            litellm_params={},
            api_key=None,
        )

        assert result["Authorization"] == "Bearer secret_api_key"
        mock_get_secret.assert_called_once_with("OPENROUTER_API_KEY")

    def test_transform_image_generation_request_basic(self):
        """Test that transform_image_generation_request creates correct request body."""
        prompt = "A beautiful sunset over mountains"
        optional_params = {}

        result = self.config.transform_image_generation_request(
            model=self.model,
            prompt=prompt,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        assert result["model"] == self.model
        assert result["messages"] == [{"role": "user", "content": prompt}]
        assert "modalities" not in result  # modalities should not be added by default

    def test_transform_image_generation_request_with_image_config(self):
        """Test that transform_image_generation_request includes image_config."""
        prompt = "A beautiful sunset"
        optional_params = {
            "image_config": {"aspect_ratio": "16:9", "image_size": "4K"},
            "n": 2,
        }

        result = self.config.transform_image_generation_request(
            model=self.model,
            prompt=prompt,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        assert result["model"] == self.model
        assert result["messages"] == [{"role": "user", "content": prompt}]
        assert result["image_config"]["aspect_ratio"] == "16:9"
        assert result["image_config"]["image_size"] == "4K"
        assert result["n"] == 2

    def test_transform_image_generation_response_with_base64_images(self):
        """Test that transform_image_generation_response correctly extracts base64 images."""
        response_data = {
            "choices": [
                {
                    "message": {
                        "content": "Here is your image!",
                        "role": "assistant",
                        "images": [
                            {
                                "image_url": {
                                    "url": "data:image/png;base64,iVBORw0KGgoAAAANS"
                                },
                                "index": 0,
                                "type": "image_url",
                            }
                        ],
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 1300,
                "total_tokens": 1310,
                "completion_tokens_details": {"image_tokens": 1290},
                "cost": 0.0387243,
            },
            "model": "google/gemini-2.5-flash-image",
        }

        mock_response = MagicMock()
        mock_response.json.return_value = response_data
        mock_response.status_code = 200
        mock_response.headers = {}

        model_response = ImageResponse(data=[])

        result = self.config.transform_image_generation_response(
            model=self.model,
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=self.logging_obj,
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert len(result.data) == 1
        assert result.data[0].b64_json == "iVBORw0KGgoAAAANS"
        assert result.data[0].url is None

    def test_transform_image_generation_response_with_url_images(self):
        """Test that transform_image_generation_response correctly extracts URL images."""
        response_data = {
            "choices": [
                {
                    "message": {
                        "content": "Here is your image!",
                        "role": "assistant",
                        "images": [
                            {
                                "image_url": {"url": "https://example.com/image.png"},
                                "index": 0,
                                "type": "image_url",
                            }
                        ],
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 1300,
                "total_tokens": 1310,
            },
            "model": "google/gemini-2.5-flash-image",
        }

        mock_response = MagicMock()
        mock_response.json.return_value = response_data
        mock_response.status_code = 200
        mock_response.headers = {}

        model_response = ImageResponse(data=[])

        result = self.config.transform_image_generation_response(
            model=self.model,
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=self.logging_obj,
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert len(result.data) == 1
        assert result.data[0].url == "https://example.com/image.png"
        assert result.data[0].b64_json is None

    def test_transform_image_generation_response_with_usage_and_cost(self):
        """Test that transform_image_generation_response correctly extracts usage and cost."""
        response_data = {
            "choices": [
                {
                    "message": {
                        "content": "Here is your image!",
                        "role": "assistant",
                        "images": [
                            {
                                "image_url": {"url": "data:image/png;base64,abc123"},
                                "index": 0,
                                "type": "image_url",
                            }
                        ],
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 1300,
                "total_tokens": 1310,
                "completion_tokens_details": {"image_tokens": 1290},
                "cost": 0.0387243,
                "cost_details": {"input_cost": 0.001, "output_cost": 0.037},
            },
            "model": "google/gemini-2.5-flash-image",
        }

        mock_response = MagicMock()
        mock_response.json.return_value = response_data
        mock_response.status_code = 200
        mock_response.headers = {}

        model_response = ImageResponse(data=[])

        result = self.config.transform_image_generation_response(
            model=self.model,
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=self.logging_obj,
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        # Check usage
        assert result.usage is not None
        assert result.usage.input_tokens == 10
        assert result.usage.output_tokens == 1290
        assert result.usage.total_tokens == 1310
        assert result.usage.input_tokens_details.text_tokens == 10
        assert result.usage.input_tokens_details.image_tokens == 0

        # Check cost
        assert hasattr(result, "_hidden_params")
        assert "additional_headers" in result._hidden_params
        assert (
            result._hidden_params["additional_headers"][
                "llm_provider-x-litellm-response-cost"
            ]
            == 0.0387243
        )

        # Check cost details
        assert "response_cost_details" in result._hidden_params
        assert result._hidden_params["response_cost_details"]["input_cost"] == 0.001
        assert result._hidden_params["response_cost_details"]["output_cost"] == 0.037

        # Check model
        assert result._hidden_params["model"] == "google/gemini-2.5-flash-image"

    def test_transform_image_generation_response_multiple_images(self):
        """Test that transform_image_generation_response handles multiple images."""
        response_data = {
            "choices": [
                {
                    "message": {
                        "content": "Here are your images!",
                        "role": "assistant",
                        "images": [
                            {
                                "image_url": {
                                    "url": "data:image/png;base64,image1data"
                                },
                                "index": 0,
                                "type": "image_url",
                            },
                            {
                                "image_url": {
                                    "url": "data:image/png;base64,image2data"
                                },
                                "index": 1,
                                "type": "image_url",
                            },
                        ],
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2600,
                "total_tokens": 2610,
            },
            "model": "google/gemini-2.5-flash-image",
        }

        mock_response = MagicMock()
        mock_response.json.return_value = response_data
        mock_response.status_code = 200
        mock_response.headers = {}

        model_response = ImageResponse(data=[])

        result = self.config.transform_image_generation_response(
            model=self.model,
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=self.logging_obj,
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert len(result.data) == 2
        assert result.data[0].b64_json == "image1data"
        assert result.data[1].b64_json == "image2data"

    def test_transform_image_generation_response_json_error(self):
        """Test that transform_image_generation_response raises error on invalid JSON."""
        mock_response = MagicMock()
        mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "", 0)
        mock_response.status_code = 500
        mock_response.headers = {}

        model_response = ImageResponse(data=[])

        with pytest.raises(OpenRouterException) as exc_info:
            self.config.transform_image_generation_response(
                model=self.model,
                raw_response=mock_response,
                model_response=model_response,
                logging_obj=self.logging_obj,
                request_data={},
                optional_params={},
                litellm_params={},
                encoding=None,
            )

        assert "Error parsing OpenRouter response" in str(exc_info.value)
        assert exc_info.value.status_code == 500

    def test_transform_image_generation_response_transformation_error(self):
        """Test that transform_image_generation_response handles transformation errors."""
        response_data = {
            "choices": [
                {
                    "message": {
                        "content": "Here is your image!",
                        "role": "assistant",
                        "images": "invalid_format",  # Invalid format
                    }
                }
            ]
        }

        mock_response = MagicMock()
        mock_response.json.return_value = response_data
        mock_response.status_code = 200
        mock_response.headers = {}

        model_response = ImageResponse(data=[])

        with pytest.raises(OpenRouterException) as exc_info:
            self.config.transform_image_generation_response(
                model=self.model,
                raw_response=mock_response,
                model_response=model_response,
                logging_obj=self.logging_obj,
                request_data={},
                optional_params={},
                litellm_params={},
                encoding=None,
            )

        assert "Error transforming OpenRouter image generation response" in str(
            exc_info.value
        )

    def test_get_error_class(self):
        """Test that get_error_class returns OpenRouterException."""
        error = self.config.get_error_class(
            error_message="Test error",
            status_code=400,
            headers={"Content-Type": "application/json"},
        )

        assert isinstance(error, OpenRouterException)
        assert "Test error" in str(error)
        assert error.status_code == 400


def _transform_generation_response(payload: object) -> ImageResponse:
    return OpenRouterImageGenerationConfig().transform_image_generation_response(
        model="google/gemini-2.5-flash-image",
        raw_response=httpx.Response(200, json=payload),
        model_response=ImageResponse(data=[]),
        logging_obj=MagicMock(),
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": ""},
        {"choices": {}},
        {"choices": [{}]},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"images": ""}}]},
        {"choices": [{"message": {"images": [{}]}}]},
        {"choices": [{"message": {"images": [{"image_url": {}}]}}]},
        {"choices": [{"message": {"images": [{"image_url": {"url": None}}]}}]},
        {"choices": [{"message": {"images": [{"image_url": {"url": ""}}]}}]},
        {"choices": [{"message": {"images": [{"image_url": {"url": 0}}]}}]},
    ],
)
def test_transform_image_generation_response_without_usable_image_url_has_no_images(
    payload: dict[str, object],
):
    assert _transform_generation_response(payload).data == []


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("data:image/png;base64,aGVsbG8=", ("aGVsbG8=", None)),
        ("data:image/png;base64,a,b", ("a,b", None)),
        ("data:no-comma", (None, None)),
        ("https://example.com/a.png", (None, "https://example.com/a.png")),
    ],
)
def test_transform_image_generation_response_maps_one_image_url(
    url: str, expected: tuple[str | None, str | None]
):
    response = _transform_generation_response(
        {"choices": [{"message": {"images": [{"image_url": {"url": url}}]}}]}
    )

    assert [(image.b64_json, image.url) for image in response.data] == [expected]


@pytest.mark.parametrize(
    "payload",
    [
        ["not", "an", "object"],
        {"choices": 7},
        {"choices": ["not an object"]},
        {"choices": [{"message": "not an object"}]},
        {"choices": [{"message": {"images": 7}}]},
        {"choices": [{"message": {"images": ["not an object"]}}]},
        {"choices": [{"message": {"images": [{"image_url": "not an object"}]}}]},
        {"choices": [{"message": {"images": [{"image_url": {"url": ["a"]}}]}}]},
        {"choices": [{"message": {"images": [{"image_url": {"url": 7}}]}}]},
    ],
)
def test_transform_image_generation_response_wraps_malformed_payloads_without_echoing_them(
    payload: object,
):
    with pytest.raises(OpenRouterException) as exc_info:
        _transform_generation_response(payload)

    message = str(exc_info.value)
    assert message.startswith(
        "Error transforming OpenRouter image generation response: "
    )
    assert "input_value" not in message
    assert exc_info.value.status_code == 500


class TestOpenRouterDedicatedImagesAPIRouting:
    def test_routing_selects_dedicated_images_endpoint_for_image_only_models(self):
        from litellm.llms.openrouter.image_generation import (
            OpenRouterImageGenerationConfig,
            OpenRouterImagesAPIGenerationConfig,
            get_openrouter_image_generation_config,
        )

        dedicated = get_openrouter_image_generation_config("openai/gpt-image-2.6-sunburst")
        assert isinstance(dedicated, OpenRouterImagesAPIGenerationConfig)
        assert (
            dedicated.get_complete_url(
                api_base="https://openrouter.ai/api/v1",
                api_key="test_key",
                model="openai/gpt-image-2.6-sunburst",
                optional_params={},
                litellm_params={},
            )
            == "https://openrouter.ai/api/v1/images"
        )

        chat_img = get_openrouter_image_generation_config("google/gemini-2.5-flash-image")
        assert isinstance(chat_img, OpenRouterImageGenerationConfig)
        assert (
            chat_img.get_complete_url(
                api_base="https://openrouter.ai/api/v1",
                api_key="test_key",
                model="google/gemini-2.5-flash-image",
                optional_params={},
                litellm_params={},
            )
            == "https://openrouter.ai/api/v1/chat/completions"
        )

    def test_dedicated_images_request_and_response_transformation(self):
        from litellm.llms.openrouter.image_generation.transformation import (
            OpenRouterImagesAPIGenerationConfig,
        )

        cfg = OpenRouterImagesAPIGenerationConfig()
        req = cfg.transform_image_generation_request(
            model="openai/gpt-image-2.6-sunburst",
            prompt="A small red cabin beside a lake",
            optional_params={"n": 1, "size": "1024x1024"},
            litellm_params={},
            headers={},
        )
        assert req == {
            "model": "openai/gpt-image-2.6-sunburst",
            "prompt": "A small red cabin beside a lake",
            "n": 1,
            "size": "1024x1024",
        }
        assert "messages" not in req

        raw = httpx.Response(
            200,
            json={
                "data": [{"b64_json": "iVBORw0KGgoAAAANS", "revised_prompt": "A cabin"}],
                "usage": {"cost": 0.04},
                "model": "openai/gpt-image-2.6-sunburst",
            },
        )
        res = cfg.transform_image_generation_response(
            model="openai/gpt-image-2.6-sunburst",
            raw_response=raw,
            model_response=ImageResponse(data=[]),
            logging_obj=MagicMock(),
            request_data=req,
            optional_params={},
            litellm_params={},
            encoding=None,
        )
        assert len(res.data) == 1
        assert res.data[0].b64_json == "iVBORw0KGgoAAAANS"
        assert res.data[0].revised_prompt == "A cabin"
        assert (
            res._hidden_params["additional_headers"]["llm_provider-x-litellm-response-cost"]
            == 0.04
        )


class TestOpenRouterAllDedicatedImageModelsAndEdit:
    @pytest.mark.parametrize(
        "model_name",
        [
            "openai/gpt-image-2.6-sunburst",
            "recraft/recraft-v3",
            "recraft/recraft-v4",
            "qwen/qwen-image",
            "krea/krea-flux",
            "black-forest-labs/flux.2-pro",
            "bytedance-seed/seedream-4.5",
            "google/imagen-4.0-generate-001",
        ],
    )
    def test_all_dedicated_image_families_route_to_images_endpoint(self, model_name: str):
        from litellm.llms.openrouter.image_edit import (
            OpenRouterImagesAPIImageEditConfig,
            get_openrouter_image_edit_config,
        )
        from litellm.llms.openrouter.image_generation import (
            OpenRouterImagesAPIGenerationConfig,
            get_openrouter_image_generation_config,
        )

        gen_cfg = get_openrouter_image_generation_config(model_name)
        assert isinstance(gen_cfg, OpenRouterImagesAPIGenerationConfig)
        assert gen_cfg.get_complete_url(None, None, model_name, {}, {}) == "https://openrouter.ai/api/v1/images"

        edit_cfg = get_openrouter_image_edit_config(model_name)
        assert isinstance(edit_cfg, OpenRouterImagesAPIImageEditConfig)
        assert edit_cfg.get_complete_url(model_name, None, {}) == "https://openrouter.ai/api/v1/images"

    @pytest.mark.parametrize(
        "chat_image_model",
        [
            "google/gemini-2.5-flash-image",
            "google/gemini-3-pro-image-preview",
            "google/gemini-nano-banana-2.1",
            "openai/gpt-5-image",
            "openai/gpt-5.4-image-2",
            "openrouter/auto",
        ],
    )
    def test_multimodal_chat_image_models_stay_on_chat_completions(self, chat_image_model: str):
        from litellm.llms.openrouter.image_edit import (
            OpenRouterImageEditConfig,
            get_openrouter_image_edit_config,
        )
        from litellm.llms.openrouter.image_generation import (
            OpenRouterImageGenerationConfig,
            get_openrouter_image_generation_config,
        )

        gen_cfg = get_openrouter_image_generation_config(chat_image_model)
        assert isinstance(gen_cfg, OpenRouterImageGenerationConfig)
        assert (
            gen_cfg.get_complete_url(None, None, chat_image_model, {}, {})
            == "https://openrouter.ai/api/v1/chat/completions"
        )

        edit_cfg = get_openrouter_image_edit_config(chat_image_model)
        assert isinstance(edit_cfg, OpenRouterImageEditConfig)
        assert edit_cfg.get_complete_url(chat_image_model, None, {}) == "https://openrouter.ai/api/v1/chat/completions"

    def test_dedicated_image_edit_request_uses_input_references_and_parses_response(self):
        from litellm.llms.openrouter.image_edit import OpenRouterImagesAPIImageEditConfig

        cfg = OpenRouterImagesAPIImageEditConfig()
        body, files = cfg.transform_image_edit_request(
            model="bytedance-seed/seedream-4.5",
            prompt="Make the sky sunset orange",
            image=b"fake-png-bytes",
            image_edit_optional_request_params={"size": "1024x1024"},
            litellm_params=MagicMock(),
            headers={},
        )
        assert files == []
        assert body["model"] == "bytedance-seed/seedream-4.5"
        assert body["prompt"] == "Make the sky sunset orange"
        assert "image" not in body
        refs = body["input_references"]
        assert isinstance(refs, list) and len(refs) == 1
        assert refs[0]["type"] == "image_url"
        assert str(refs[0]["image_url"]["url"]).startswith("data:image/png;base64,")
        assert body["size"] == "1024x1024"

        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.json.return_value = {
            "model": "bytedance-seed/seedream-4.5",
            "data": [{"b64_json": "editedBase64==", "revised_prompt": "Orange sunset sky"}],
            "usage": {"cost": 0.04},
        }
        parsed = cfg.transform_image_edit_response("bytedance-seed/seedream-4.5", mock_resp, MagicMock())
        assert isinstance(parsed, ImageResponse)
        assert len(parsed.data) == 1
        assert parsed.data[0].b64_json == "editedBase64=="
        assert parsed.data[0].revised_prompt == "Orange sunset sky"
        assert parsed.hidden_params["additional_headers"]["llm_provider-x-litellm-response-cost"] == 0.04

    def test_dedicated_image_edit_multiple_images_input_references(self):
        from litellm.llms.openrouter.image_edit import OpenRouterImagesAPIImageEditConfig

        cfg = OpenRouterImagesAPIImageEditConfig()
        body, _ = cfg.transform_image_edit_request(
            model="openai/gpt-image-1",
            prompt="Combine both reference images",
            image=[b"img-1", "https://example.com/ref2.png"],
            image_edit_optional_request_params={},
            litellm_params=MagicMock(),
            headers={},
        )
        refs = body["input_references"]
        assert isinstance(refs, list) and len(refs) == 2
        assert str(refs[0]["image_url"]["url"]).startswith("data:image/png;base64,")
        assert refs[1] == {"type": "image_url", "image_url": {"url": "https://example.com/ref2.png"}}
