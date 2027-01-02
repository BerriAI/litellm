"""
Unit tests for extra_headers propagation in OpenAI image generation.

Verifies that extra_headers passed to litellm.image_generation() /
litellm.aimage_generation() are forwarded to the OpenAI API client as
extra_headers in the images.generate() call.
"""

from unittest.mock import MagicMock, AsyncMock, patch

import pytest


from litellm.llms.openai.openai import OpenAIChatCompletion
from litellm.types.utils import ImageResponse


def _image_client() -> MagicMock:
    client = MagicMock()
    client.with_options.return_value.images = client.images
    return client


def _raw_image_response(mock_image_data):
    raw_response = MagicMock()
    raw_response.parse.return_value = mock_image_data
    raw_response.headers = {"x-request-id": "req-image"}
    return raw_response


@pytest.fixture
def openai_chat_completions():
    return OpenAIChatCompletion()


@pytest.fixture
def mock_logging_obj():
    logging_obj = MagicMock()
    logging_obj.pre_call = MagicMock()
    logging_obj.post_call = MagicMock()
    return logging_obj


class TestImageGenerationExtraHeaders:
    """Test that extra_headers are properly injected into OpenAI image generation calls."""

    def test_sync_image_generation_with_headers(self, openai_chat_completions, mock_logging_obj):
        """Sync image_generation should pass headers as extra_headers to images.generate()."""
        mock_image_data = MagicMock()
        mock_image_data.model_dump.return_value = {
            "created": 1700000000,
            "data": [{"url": "https://example.com/image.png"}],
        }

        mock_openai_client = _image_client()
        mock_openai_client.images.with_raw_response.generate.return_value = _raw_image_response(mock_image_data)
        mock_openai_client.api_key = "test-key"
        mock_openai_client._base_url._uri_reference = "https://api.openai.com"

        test_headers = {"cf-aig-authorization": "Bearer custom-token"}

        openai_chat_completions.image_generation(
            model="dall-e-3",
            prompt="A white cat",
            timeout=60.0,
            optional_params={},
            logging_obj=mock_logging_obj,
            api_key="test-key",
            headers=test_headers,
            client=mock_openai_client,
        )

        _, kwargs = mock_openai_client.images.with_raw_response.generate.call_args
        assert kwargs.get("extra_headers") == test_headers

    def test_sync_image_generation_without_headers(self, openai_chat_completions, mock_logging_obj):
        """Sync image_generation without headers should not inject extra_headers."""
        mock_image_data = MagicMock()
        mock_image_data.model_dump.return_value = {
            "created": 1700000000,
            "data": [{"url": "https://example.com/image.png"}],
        }

        mock_openai_client = _image_client()
        mock_openai_client.images.with_raw_response.generate.return_value = _raw_image_response(mock_image_data)
        mock_openai_client.api_key = "test-key"
        mock_openai_client._base_url._uri_reference = "https://api.openai.com"

        openai_chat_completions.image_generation(
            model="dall-e-3",
            prompt="A white cat",
            timeout=60.0,
            optional_params={},
            logging_obj=mock_logging_obj,
            api_key="test-key",
            client=mock_openai_client,
        )

        _, kwargs = mock_openai_client.images.with_raw_response.generate.call_args
        assert "extra_headers" not in kwargs

    @pytest.mark.asyncio
    async def test_async_image_generation_with_headers(self, openai_chat_completions, mock_logging_obj):
        """Async aimage_generation should pass headers as extra_headers to images.generate()."""
        mock_image_data = MagicMock()
        mock_image_data.model_dump.return_value = {
            "created": 1700000000,
            "data": [{"url": "https://example.com/image.png"}],
        }

        mock_openai_client = _image_client()
        mock_openai_client.images.with_raw_response.generate = AsyncMock(
            return_value=_raw_image_response(mock_image_data)
        )
        mock_openai_client.api_key = "test-key"

        test_headers = {"cf-aig-authorization": "Bearer custom-token"}

        await openai_chat_completions.aimage_generation(
            prompt="A white cat",
            data={"model": "dall-e-3", "prompt": "A white cat"},
            model_response=ImageResponse(),
            timeout=60.0,
            logging_obj=mock_logging_obj,
            api_key="test-key",
            headers=test_headers,
            client=mock_openai_client,
        )

        _, kwargs = mock_openai_client.images.with_raw_response.generate.call_args
        assert kwargs.get("extra_headers") == test_headers

    @pytest.mark.asyncio
    async def test_async_image_generation_without_headers(self, openai_chat_completions, mock_logging_obj):
        """Async aimage_generation without headers should not inject extra_headers."""
        mock_image_data = MagicMock()
        mock_image_data.model_dump.return_value = {
            "created": 1700000000,
            "data": [{"url": "https://example.com/image.png"}],
        }

        mock_openai_client = _image_client()
        mock_openai_client.images.with_raw_response.generate = AsyncMock(
            return_value=_raw_image_response(mock_image_data)
        )
        mock_openai_client.api_key = "test-key"

        await openai_chat_completions.aimage_generation(
            prompt="A white cat",
            data={"model": "dall-e-3", "prompt": "A white cat"},
            model_response=ImageResponse(),
            timeout=60.0,
            logging_obj=mock_logging_obj,
            api_key="test-key",
            client=mock_openai_client,
        )

        _, kwargs = mock_openai_client.images.with_raw_response.generate.call_args
        assert "extra_headers" not in kwargs

    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.asyncio
    async def test_caller_headers_never_reach_the_logged_request_body(
        self, openai_chat_completions, mock_logging_obj, is_async
    ):
        """The body handed to pre_call is also what telemetry reads at close time, so
        merging caller headers into that same dict would publish a customer's auth
        header as a span attribute. The upstream call still gets them."""
        mock_image_data = MagicMock()
        mock_image_data.model_dump.return_value = {
            "created": 1700000000,
            "data": [{"url": "https://example.com/image.png"}],
        }

        mock_openai_client = _image_client()
        mock_openai_client.api_key = "test-key"
        mock_openai_client._base_url._uri_reference = "https://api.openai.com"

        test_headers = {"cf-aig-authorization": "Bearer custom-token"}

        if is_async:
            mock_openai_client.images.with_raw_response.generate = AsyncMock(
                return_value=_raw_image_response(mock_image_data)
            )
            await openai_chat_completions.aimage_generation(
                prompt="A white cat",
                data={"model": "dall-e-3", "prompt": "A white cat"},
                model_response=ImageResponse(),
                timeout=60.0,
                logging_obj=mock_logging_obj,
                api_key="test-key",
                headers=test_headers,
                client=mock_openai_client,
            )
        else:
            mock_openai_client.images.with_raw_response.generate.return_value = _raw_image_response(mock_image_data)
            openai_chat_completions.image_generation(
                model="dall-e-3",
                prompt="A white cat",
                timeout=60.0,
                optional_params={},
                logging_obj=mock_logging_obj,
                api_key="test-key",
                headers=test_headers,
                client=mock_openai_client,
            )

        logged_body = mock_logging_obj.pre_call.call_args[1]["additional_args"]["complete_input_dict"]
        assert "extra_headers" not in logged_body
        _, kwargs = mock_openai_client.images.with_raw_response.generate.call_args
        assert kwargs.get("extra_headers") == test_headers

    def test_sync_image_generation_forwards_headers_to_async(self, openai_chat_completions, mock_logging_obj):
        """When aimg_generation=True, image_generation should forward headers to aimage_generation."""
        with patch.object(openai_chat_completions, "aimage_generation") as mock_aimage_gen:
            mock_aimage_gen.return_value = MagicMock()

            test_headers = {"x-custom-header": "value"}

            openai_chat_completions.image_generation(
                model="dall-e-3",
                prompt="A white cat",
                timeout=60.0,
                optional_params={},
                logging_obj=mock_logging_obj,
                api_key="test-key",
                aimg_generation=True,
                headers=test_headers,
            )

            mock_aimage_gen.assert_called_once()
            call_kwargs = mock_aimage_gen.call_args[1]
            assert call_kwargs["headers"] == test_headers


class TestImageGenerationEntryPointHeaders:
    """Test that litellm.image_generation() passes headers through to the OpenAI provider."""

    @pytest.mark.asyncio
    async def test_extra_headers_reach_openai_provider(self):
        """End-to-end: extra_headers from litellm.aimage_generation() reach OpenAI images.generate()."""
        import litellm

        mock_image_data = MagicMock()
        mock_image_data.model_dump.return_value = {
            "created": 1700000000,
            "data": [{"url": "https://example.com/image.png"}],
        }

        mock_openai_client = _image_client()
        mock_openai_client.images.with_raw_response.generate = AsyncMock(
            return_value=_raw_image_response(mock_image_data)
        )
        mock_openai_client.api_key = "test-key"
        mock_openai_client._base_url._uri_reference = "https://api.openai.com"

        test_headers = {"cf-aig-authorization": "Bearer my-secret"}

        await litellm.aimage_generation(
            model="gpt-image-2.5-sunburst",
            prompt="A white cat",
            extra_headers=test_headers,
            client=mock_openai_client,
            api_key="test-key",
        )

        mock_openai_client.images.with_raw_response.generate.assert_called_once()
        _, kwargs = mock_openai_client.images.with_raw_response.generate.call_args
        assert kwargs.get("extra_headers") == test_headers
