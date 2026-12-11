"""
Unit tests for Black Forest Labs image edit transformation functionality.

Note: Polling tests are now in test_bfl_image_edit_handler.py
since polling logic was moved to the handler.
"""

import asyncio
import base64
import json
import threading
import time
from io import BytesIO
from typing import Dict, List
from unittest.mock import MagicMock, patch

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.prompt_templates import image_handling
from litellm.llms.black_forest_labs.image_edit import (
    transformation as bfl_transformation,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.black_forest_labs.image_edit.transformation import (
    BlackForestLabsImageEditConfig,
)
from litellm.llms.black_forest_labs.common_utils import BlackForestLabsError
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import ImageObject, ImageResponse
from tests.unit.litellm_core_utils.image_probe_server import (
    LARGE_IMAGE_REPEATS,
    MEBIBYTE,
    large_chunked_image,
    running_probe_server,
)


class TestBlackForestLabsImageEditTransformation:
    """
    Unit tests for Black Forest Labs image edit transformation functionality.
    """

    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.config = BlackForestLabsImageEditConfig()
        self.model = "flux-kontext-pro"
        self.logging_obj = MagicMock()
        self.prompt = "Add a red hat to the person in the image"

    def test_get_supported_openai_params(self):
        """Test that supported OpenAI params are returned correctly."""
        params = self.config.get_supported_openai_params(self.model)

        # BFL image edit supports BFL-specific params passed through directly
        assert isinstance(params, list)
        assert len(params) > 0
        assert "seed" in params
        assert "output_format" in params
        assert "safety_tolerance" in params

    def test_map_openai_params_basic(self):
        """Test mapping of OpenAI params to BFL params."""
        optional_params = ImageEditOptionalRequestParams()

        result = self.config.map_openai_params(
            image_edit_optional_params=optional_params,
            model=self.model,
            drop_params=False,
        )

        # Should have default output_format
        assert result.get("output_format") == "png"

    def test_map_openai_params_with_bfl_specific(self):
        """Test that BFL-specific params are passed through."""
        # BFL-specific params are passed as dict keys
        optional_params: ImageEditOptionalRequestParams = {
            "seed": 42,
            "safety_tolerance": 2,
            "aspect_ratio": "16:9",
        }

        result = self.config.map_openai_params(
            image_edit_optional_params=optional_params,
            model=self.model,
            drop_params=False,
        )

        assert result.get("seed") == 42
        assert result.get("safety_tolerance") == 2
        assert result.get("aspect_ratio") == "16:9"
        assert result.get("output_format") == "png"

    def test_validate_environment_with_api_key(self):
        """Test environment validation with provided API key."""
        headers = {}

        result = self.config.validate_environment(
            headers=headers,
            model=self.model,
            api_key="test-api-key",
        )

        assert result["x-key"] == "test-api-key"
        assert result["Content-Type"] == "application/json"
        assert result["Accept"] == "application/json"

    def test_validate_environment_missing_api_key(self):
        """Test that missing API key raises error."""
        headers = {}

        with patch(
            "litellm.llms.black_forest_labs.image_edit.transformation.get_secret_str"
        ) as mock_get_secret:
            mock_get_secret.return_value = None

            with pytest.raises(BlackForestLabsError) as exc_info:
                self.config.validate_environment(
                    headers=headers,
                    model=self.model,
                    api_key=None,
                )

            assert exc_info.value.status_code == 401
            assert "BFL_API_KEY is not set" in exc_info.value.message

    def test_get_model_endpoint_kontext_pro(self):
        """Test endpoint resolution for flux-kontext-pro."""
        endpoint = self.config._get_model_endpoint("flux-kontext-pro")
        assert endpoint == "/v1/flux-kontext-pro"

    def test_get_model_endpoint_kontext_max(self):
        """Test endpoint resolution for flux-kontext-max."""
        endpoint = self.config._get_model_endpoint("flux-kontext-max")
        assert endpoint == "/v1/flux-kontext-max"

    def test_get_model_endpoint_with_provider_prefix(self):
        """Test endpoint resolution with provider prefix."""
        endpoint = self.config._get_model_endpoint("black_forest_labs/flux-kontext-pro")
        assert endpoint == "/v1/flux-kontext-pro"

    def test_get_model_endpoint_fill(self):
        """Test endpoint resolution for flux-pro-1.0-fill."""
        endpoint = self.config._get_model_endpoint("flux-pro-1.0-fill")
        assert endpoint == "/v1/flux-pro-1.0-fill"

    def test_get_complete_url(self):
        """Test complete URL generation."""
        url = self.config.get_complete_url(
            model="flux-kontext-pro",
            api_base=None,
            litellm_params={},
        )

        assert url == "https://api.bfl.ai/v1/flux-kontext-pro"

    def test_get_complete_url_custom_base(self):
        """Test complete URL generation with custom base."""
        url = self.config.get_complete_url(
            model="flux-kontext-pro",
            api_base="https://custom.api.com/",
            litellm_params={},
        )

        assert url == "https://custom.api.com/v1/flux-kontext-pro"

    def test_transform_image_edit_request(self):
        """Test request transformation to BFL format."""
        image_data = b"fake_image_data"
        image = BytesIO(image_data)

        image_edit_optional_params = {
            "seed": 123,
            "output_format": "jpeg",
        }

        litellm_params = GenericLiteLLMParams()
        headers = {}

        data, files = self.config.transform_image_edit_request(
            model=self.model,
            prompt=self.prompt,
            image=image,
            image_edit_optional_request_params=image_edit_optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        # Check that data contains the expected parameters
        assert data["prompt"] == self.prompt
        assert "input_image" in data
        # Verify base64 encoding
        decoded = base64.b64decode(data["input_image"])
        assert decoded == image_data
        assert data["seed"] == 123
        assert data["output_format"] == "jpeg"

        # BFL uses JSON, not multipart - files should be empty
        assert files == ()

    def test_transform_image_edit_request_with_mask(self):
        """Test request transformation with mask for inpainting."""
        image_data = b"fake_image_data"
        mask_data = b"fake_mask_data"
        image = BytesIO(image_data)

        image_edit_optional_params = {
            "mask": BytesIO(mask_data),
            "output_format": "png",
        }

        litellm_params = GenericLiteLLMParams()
        headers = {}

        data, files = self.config.transform_image_edit_request(
            model="flux-pro-1.0-fill",
            prompt=self.prompt,
            image=image,
            image_edit_optional_request_params=image_edit_optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        # Check mask is base64 encoded
        assert "mask" in data
        decoded_mask = base64.b64decode(data["mask"])
        assert decoded_mask == mask_data

    def test_read_image_bytes_from_bytes(self):
        """Test reading image bytes from bytes input."""
        image_data = b"test_image_bytes"
        result = self.config._read_image_bytes(image_data)
        assert result == image_data

    def test_read_image_bytes_from_file_like(self):
        """Test reading image bytes from file-like object."""
        image_data = b"test_image_bytes"
        image = BytesIO(image_data)
        result = self.config._read_image_bytes(image)
        assert result == image_data

    def test_read_image_bytes_from_list(self):
        """Test reading image bytes from list (takes first)."""
        image_data = b"test_image_bytes"
        images = [BytesIO(image_data), BytesIO(b"other")]
        result = self.config._read_image_bytes(images)
        assert result == image_data

    def test_transform_image_edit_response_success(self):
        """Test response transformation with final polled response."""
        # The response is now the FINAL polled response from handler
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.json.return_value = {
            "status": "Ready",
            "result": {"sample": "https://example.com/edited_image.png"},
        }
        mock_response.status_code = 200

        result = self.config.transform_image_edit_response(
            model=self.model,
            raw_response=mock_response,
            logging_obj=self.logging_obj,
        )

        assert len(result.data) == 1
        assert result.data[0].url == "https://example.com/edited_image.png"

    def test_transform_image_edit_response_no_image_url(self):
        """Test response transformation when no image URL is present."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.json.return_value = {
            "status": "Ready",
            "result": {},
        }
        mock_response.status_code = 200

        with pytest.raises(BlackForestLabsError, match="No image URL"):
            self.config.transform_image_edit_response(
                model=self.model,
                raw_response=mock_response,
                logging_obj=self.logging_obj,
            )

    def test_transform_image_edit_response_json_parse_error(self):
        """Test response transformation with JSON parse error."""
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.json.side_effect = json.JSONDecodeError("error", "doc", 0)
        mock_response.status_code = 200

        with pytest.raises(BlackForestLabsError, match="Error parsing"):
            self.config.transform_image_edit_response(
                model=self.model,
                raw_response=mock_response,
                logging_obj=self.logging_obj,
            )

    def test_get_error_class(self):
        """Test that get_error_class returns BlackForestLabsError."""
        error = self.config.get_error_class(
            error_message="Test error",
            status_code=400,
            headers={},
        )

        assert isinstance(error, BlackForestLabsError)
        assert error.status_code == 400
        assert "Test error" in str(error.message)

    def test_use_multipart_form_data_returns_false(self):
        """Test that use_multipart_form_data returns False for BFL."""
        assert self.config.use_multipart_form_data() is False


async def test_async_transform_image_edit_request_downloads_url_images_with_the_async_fetcher(monkeypatch):
    served = b"png-bytes-from-cdn"
    fetched = []

    def forbid_sync_fetch(client, url, **kwargs):
        raise AssertionError(f"sync image fetch ran on the event loop: {url}")

    async def serve(client, url, **kwargs):
        fetched.append((url, kwargs.get("timeout")))
        return httpx.Response(200, content=served, request=httpx.Request("GET", url))

    monkeypatch.setattr(bfl_transformation, "fetch_remote_image", forbid_sync_fetch)
    monkeypatch.setattr(bfl_transformation, "async_fetch_remote_image", serve)

    data, files = await BlackForestLabsImageEditConfig().async_transform_image_edit_request(
        model="flux-kontext-pro",
        prompt="Add a red hat",
        image="https://cdn.example/photo.png",
        image_edit_optional_request_params={"mask": "https://cdn.example/mask.png", "seed": 7},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert base64.b64decode(data["input_image"]) == served
    assert base64.b64decode(data["mask"]) == served
    assert data["seed"] == 7
    assert files == ()
    assert fetched == [("https://cdn.example/photo.png", 60.0), ("https://cdn.example/mask.png", 60.0)]


async def test_async_transform_image_edit_request_never_fetches_for_local_images(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("no network fetch expected for local image bytes")

    monkeypatch.setattr(bfl_transformation, "fetch_remote_image", refuse)
    monkeypatch.setattr(bfl_transformation, "async_fetch_remote_image", refuse)

    data, _ = await BlackForestLabsImageEditConfig().async_transform_image_edit_request(
        model="flux-kontext-pro",
        prompt="Add a red hat",
        image=[BytesIO(b"first"), BytesIO(b"other")],
        image_edit_optional_request_params={"mask": b"mask-bytes"},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert base64.b64decode(data["input_image"]) == b"first"
    assert base64.b64decode(data["mask"]) == b"mask-bytes"


async def test_async_transform_image_edit_request_downloads_only_the_first_url_of_a_list(monkeypatch):
    fetched = []

    async def serve(client, url, **kwargs):
        fetched.append(url)
        return httpx.Response(200, content=b"first-bytes", request=httpx.Request("GET", url))

    monkeypatch.setattr(bfl_transformation, "fetch_remote_image", lambda *args, **kwargs: pytest.fail("sync fetch ran"))
    monkeypatch.setattr(bfl_transformation, "async_fetch_remote_image", serve)

    data, _ = await BlackForestLabsImageEditConfig().async_transform_image_edit_request(
        model="flux-kontext-pro",
        prompt="Add a red hat",
        image=["https://cdn.example/a.png", "https://cdn.example/b.png"],
        image_edit_optional_request_params={},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert fetched == ["https://cdn.example/a.png"]
    assert base64.b64decode(data["input_image"]) == b"first-bytes"


async def _edit_image_at(mode, url):
    config = BlackForestLabsImageEditConfig()
    request = {
        "model": "flux-kontext-pro",
        "prompt": "Add a red hat",
        "image": url,
        "image_edit_optional_request_params": {},
        "litellm_params": GenericLiteLLMParams(),
        "headers": {},
    }
    if mode == "sync":
        return config.transform_image_edit_request(**request)
    return await config.async_transform_image_edit_request(**request)


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_image_edit_refuses_a_url_image_over_the_size_limit_without_downloading_all_of_it(monkeypatch, mode):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "module_level_client", HTTPHandler())
    monkeypatch.setattr(litellm, "module_level_aclient", AsyncHTTPHandler())
    monkeypatch.setattr(image_handling, "MAX_IMAGE_URL_DOWNLOAD_SIZE_MB", 1)
    finished = threading.Event()

    with running_probe_server() as server:
        url = server.serve("/photo.png", large_chunked_image(finished))
        with pytest.raises(litellm.ImageFetchError, match="exceeds maximum allowed size"):
            await _edit_image_at(mode, url)
        assert await asyncio.to_thread(finished.wait, 30)

    assert server.sent["/photo.png"] < LARGE_IMAGE_REPEATS * MEBIBYTE // 4
