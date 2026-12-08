import json
from io import BufferedReader, BytesIO
from typing import Dict, Final, List
from unittest.mock import MagicMock, mock_open, patch

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.recraft.image_edit.transformation import RecraftImageEditConfig
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import ImageObject, ImageResponse


def _multipart_text_fields(request: httpx.Request) -> dict[str, str]:
    boundary: Final = request.headers["content-type"].split("boundary=")[1].encode()
    return {
        part.split(b'name="')[1].split(b'"')[0].decode(): part.partition(b"\r\n\r\n")[2].rstrip(b"\r\n-").decode()
        for part in request.content.split(b"--" + boundary)
        if b'name="' in part and b"filename=" not in part
    }


def _recraft_edit_fields(**params: object) -> dict[str, str]:
    respond: Final = MagicMock(
        return_value=httpx.Response(200, json={"created": 1, "data": [{"url": "https://img.example/out.webp"}]})
    )

    litellm.image_edit(
        model="recraft/recraftv3",
        image=b"\x89PNG\r\n\x1a\nfakepng",
        prompt="make it winter",
        api_key="<API_KEY>",
        api_base="https://recraft.example",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
        **params,
    )
    return _multipart_text_fields(respond.call_args.args[0])


def test_image_edit_sends_the_callers_strength_negative_prompt_and_style_id_to_recraft():
    assert _recraft_edit_fields(strength=0.5, negative_prompt="people", style_id="style-1") == {
        "model": "recraftv3",
        "prompt": "make it winter",
        "strength": "0.5",
        "negative_prompt": "people",
        "style_id": "style-1",
    }


def test_image_edit_sends_the_default_strength_when_the_caller_gives_none():
    assert _recraft_edit_fields() == {
        "model": "recraftv3",
        "prompt": "make it winter",
        "strength": str(RecraftImageEditConfig.DEFAULT_STRENGTH),
    }


def test_image_edit_treats_blank_fields_as_not_sent():
    assert _recraft_edit_fields(strength="", negative_prompt="", style_id="") == {
        "model": "recraftv3",
        "prompt": "make it winter",
        "strength": str(RecraftImageEditConfig.DEFAULT_STRENGTH),
    }


class TestRecraftImageEditTransformation:
    """
    Unit tests for Recraft image edit transformation functionality.
    """

    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.config = RecraftImageEditConfig()
        self.model = "recraft-v3"
        self.logging_obj = MagicMock()
        self.prompt = "Add more trees to this landscape"

    def test_transform_image_edit_request(self):
        """
        Test that transform_image_edit_request correctly transforms request parameters
        and separates files from data.
        """
        # Mock image data
        image_data = b"fake_image_data"
        image = BytesIO(image_data)

        image_edit_optional_params = {
            "n": 2,
            "response_format": "url",
            "strength": 0.5,
            "style": "photographic",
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
        assert data["model"] == self.model
        assert data["prompt"] == self.prompt
        assert data["strength"] == 0.5
        assert data["n"] == 2
        assert data["response_format"] == "url"
        assert data["style"] == "photographic"

        # Check that image is not in data (should be in files)
        assert "image" not in data

        # Check that files contains the image
        assert len(files) == 1
        assert files[0][0] == "image"  # field name
        assert (
            files[0][1][0] == "image.png"
        )  # filename (default for non-BufferedReader)
        assert files[0][1][1] == image  # file object

    def test_get_image_files_for_request_single_image(self):
        """
        Test that _get_image_files_for_request correctly handles a single image.
        """
        image_data = b"fake_image_data"
        image = BytesIO(image_data)

        files = self.config._get_image_files_for_request(image=image)

        assert len(files) == 1
        assert files[0][0] == "image"
        assert files[0][1][0] == "image.png"  # Default filename for non-BufferedReader
        assert files[0][1][1] == image
        assert "image/png" in files[0][1][2]

    def test_get_image_files_for_request_list_with_single_image(self):
        """
        Test that _get_image_files_for_request correctly handles a list containing a single image
        (takes the first image for Recraft API).
        """
        image_data = b"fake_image_data"
        image = BytesIO(image_data)

        # Pass as list (OpenAI format)
        files = self.config._get_image_files_for_request(image=[image])

        assert len(files) == 1
        assert files[0][0] == "image"
        assert files[0][1][0] == "image.png"  # Default filename for non-BufferedReader
        assert files[0][1][1] == image

    def test_get_image_files_for_request_buffered_reader(self):
        """
        Test that _get_image_files_for_request correctly handles BufferedReader objects.
        """
        # Create a mock BufferedReader
        mock_file = MagicMock(spec=BufferedReader)
        mock_file.name = "buffered_image.jpg"

        files = self.config._get_image_files_for_request(image=mock_file)

        assert len(files) == 1
        assert files[0][0] == "image"
        assert files[0][1][0] == "buffered_image.jpg"
        assert files[0][1][1] == mock_file

    def test_get_image_files_for_request_no_image(self):
        """
        Test that _get_image_files_for_request returns empty list when no image is provided.
        """
        files = self.config._get_image_files_for_request(image=None)
        assert files == []

    def test_transform_image_edit_response_success(self):
        """
        Test that transform_image_edit_response correctly transforms a successful response.
        """
        # Mock response data
        response_data = {
            "data": [
                {"url": "https://example.com/edited_image1.jpg", "b64_json": None},
                {"url": None, "b64_json": "base64encodeddata"},
            ]
        }

        # Create mock response
        mock_response = MagicMock()
        mock_response.json.return_value = response_data

        result = self.config.transform_image_edit_response(
            model=self.model, raw_response=mock_response, logging_obj=self.logging_obj
        )

        assert isinstance(result, ImageResponse)
        assert len(result.data) == 2
        assert result.data[0].url == "https://example.com/edited_image1.jpg"
        assert result.data[0].b64_json is None
        assert result.data[1].url is None
        assert result.data[1].b64_json == "base64encodeddata"

    def test_transform_image_edit_response_json_error(self):
        """
        Test that transform_image_edit_response raises appropriate error when response JSON is invalid.
        """
        # Create mock response that raises JSON decode error
        mock_response = MagicMock()
        mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "", 0)
        mock_response.status_code = 500
        mock_response.headers = {}

        with pytest.raises(Exception, match='Error transforming image edit response: Invalid JSON: line') as exc_info:
            self.config.transform_image_edit_response(
                model=self.model,
                raw_response=mock_response,
                logging_obj=self.logging_obj,
            )

        assert "Error transforming image edit response" in str(exc_info.value)

    def test_transform_image_edit_response_rejects_a_body_that_is_not_a_json_object(self):
        with pytest.raises(TypeError, match="'int' object is not subscriptable"):
            self.config.transform_image_edit_response(
                model=self.model,
                raw_response=httpx.Response(200, json=5),
                logging_obj=self.logging_obj,
            )
