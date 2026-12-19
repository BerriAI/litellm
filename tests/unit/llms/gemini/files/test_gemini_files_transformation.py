"""
Test Google AI Studio (Gemini) files transformation functionality
"""

import logging
import traceback
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Final
from unittest.mock import Mock, patch

import httpx
import pytest

from litellm._logging import verbose_logger
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.litellm_logging import Logging, StandardLoggingPayloadSetup
from litellm.llms.gemini.files.transformation import GoogleAIStudioFilesHandler
from litellm.types.llms.openai import OpenAIFileObject


class TestGoogleAIStudioFilesTransformation:
    """Test Google AI Studio files transformation"""

    def setup_method(self):
        """Setup test method"""
        self.handler = GoogleAIStudioFilesHandler()

    def test_transform_retrieve_file_request_with_full_uri(self):
        """
        Test that transform_retrieve_file_request returns empty params dict
        to avoid 'Content-Type' query parameter error

        Regression test for: https://github.com/BerriAI/litellm/issues/XXX
        When retrieving a file, the API was incorrectly trying to pass Content-Type
        as a query parameter, which Gemini API rejected.
        """
        file_id = "https://generativelanguage.googleapis.com/v1beta/files/test123"
        litellm_params = {"api_key": "test-api-key"}

        url, params = self.handler.transform_retrieve_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        # API key is passed via x-goog-api-key header, not in URL
        assert url == "https://generativelanguage.googleapis.com/v1beta/files/test123"
        assert "key=" not in url

        # CRITICAL: params should be empty dict, not contain Content-Type or any other params
        # These would be incorrectly interpreted as query parameters
        assert params == {}, f"Expected empty params dict, got: {params}"
        assert "Content-Type" not in params, "Content-Type should not be in query params"

    def test_transform_retrieve_file_request_with_file_name_only(self):
        """
        Test that transform_retrieve_file_request handles file_id without full URI
        """
        file_id = "files/test123"
        litellm_params = {"api_key": "test-api-key"}

        url, params = self.handler.transform_retrieve_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        # API key is passed via x-goog-api-key header, not in URL
        assert url == "https://generativelanguage.googleapis.com/v1beta/files/test123"
        assert "key=" not in url

        # CRITICAL: params should be empty dict
        assert params == {}, f"Expected empty params dict, got: {params}"
        assert "Content-Type" not in params, "Content-Type should not be in query params"

    def test_transform_retrieve_file_request_with_raw_id_only(self):
        """
        Regression guard: API key must NOT appear in the URL.

        The key is sent via x-goog-api-key header to prevent leaking
        credentials in httpx error tracebacks.
        """
        file_id = "cctqueckiggb"
        litellm_params = {"api_key": "test-api-key"}

        url, params = self.handler.transform_retrieve_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        assert url == "https://generativelanguage.googleapis.com/v1beta/files/cctqueckiggb"
        assert "key=" not in url
        assert params == {}

    def test_transform_retrieve_file_request_encodes_file_id_path_segment(self):
        file_id = "files/../../models/gemini-pro?x=1#frag"
        litellm_params = {"api_key": "test-api-key"}

        url, params = self.handler.transform_retrieve_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        assert (
            url == "https://generativelanguage.googleapis.com/v1beta/files/..%2F..%2Fmodels%2Fgemini-pro%3Fx%3D1%23frag"
        )
        assert params == {}

    def test_transform_retrieve_file_request_rejects_dot_path_segment(self):
        with pytest.raises(ValueError, match="file_id cannot be a dot path segment"):
            self.handler.transform_retrieve_file_request(
                file_id="files/..",
                optional_params={},
                litellm_params={"api_key": "test-api-key"},
            )

    @patch.dict("os.environ", {}, clear=True)
    @patch("litellm.llms.gemini.common_utils.get_secret_str", return_value=None)
    def test_transform_retrieve_file_request_missing_api_key(self, mock_get_secret):
        """Test that transform_retrieve_file_request raises error when API key is missing"""
        file_id = "files/test123"
        litellm_params = {}

        with pytest.raises(ValueError, match="api_key is required"):
            self.handler.transform_retrieve_file_request(
                file_id=file_id,
                optional_params={},
                litellm_params=litellm_params,
            )

    def test_transform_retrieve_file_response_success(self):
        """Test successful transformation of Gemini file retrieval response"""
        # Mock response data from Gemini API
        mock_response_data = {
            "name": "files/test123",
            "displayName": "test_file.pdf",
            "mimeType": "application/pdf",
            "sizeBytes": "1024",
            "createTime": "2024-01-15T10:30:00.123456Z",
            "updateTime": "2024-01-15T10:30:00.123456Z",
            "expirationTime": "2024-01-17T10:30:00.123456Z",
            "sha256Hash": "abcd1234",
            "uri": "https://generativelanguage.googleapis.com/v1beta/files/test123",
            "state": "ACTIVE",
        }

        # Create mock httpx response
        mock_response = Mock(spec=httpx.Response)
        mock_response.json.return_value = mock_response_data

        # Create mock logging object
        mock_logging_obj = Mock()

        # Transform response
        result = self.handler.transform_retrieve_file_response(
            raw_response=mock_response,
            logging_obj=mock_logging_obj,
            litellm_params={},
        )

        # Verify transformation
        assert isinstance(result, OpenAIFileObject)
        assert result.id == mock_response_data["uri"]
        assert result.filename == mock_response_data["displayName"]
        assert result.bytes == int(mock_response_data["sizeBytes"])
        assert result.object == "file"
        assert result.purpose == "user_data"
        assert result.status == "processed"  # ACTIVE state maps to processed
        assert result.status_details is None

    def test_transform_retrieve_file_response_failed_state(self):
        """Test transformation of Gemini file retrieval response with FAILED state"""
        mock_response_data = {
            "name": "files/test123",
            "displayName": "test_file.pdf",
            "mimeType": "application/pdf",
            "sizeBytes": "1024",
            "createTime": "2024-01-15T10:30:00.123456Z",
            "uri": "https://generativelanguage.googleapis.com/v1beta/files/test123",
            "state": "FAILED",
            "error": {"message": "Upload failed", "code": "INTERNAL"},
        }

        mock_response = Mock(spec=httpx.Response)
        mock_response.json.return_value = mock_response_data
        mock_logging_obj = Mock()

        result = self.handler.transform_retrieve_file_response(
            raw_response=mock_response,
            logging_obj=mock_logging_obj,
            litellm_params={},
        )

        # Verify error state handling
        assert result.status == "error"
        assert result.status_details is not None
        assert "message" in result.status_details

    def test_transform_retrieve_file_response_processing_state(self):
        """Test transformation of Gemini file retrieval response with PROCESSING state"""
        mock_response_data = {
            "name": "files/test123",
            "displayName": "test_file.pdf",
            "mimeType": "application/pdf",
            "sizeBytes": "1024",
            "createTime": "2024-01-15T10:30:00.123456Z",
            "uri": "https://generativelanguage.googleapis.com/v1beta/files/test123",
            "state": "PROCESSING",
        }

        mock_response = Mock(spec=httpx.Response)
        mock_response.json.return_value = mock_response_data
        mock_logging_obj = Mock()

        result = self.handler.transform_retrieve_file_response(
            raw_response=mock_response,
            logging_obj=mock_logging_obj,
            litellm_params={},
        )

        # PROCESSING state should map to "uploaded" status
        assert result.status == "uploaded"

    def test_transform_retrieve_file_response_missing_createTime(self):
        """
        Test that transform_retrieve_file_response raises proper error when createTime is missing

        This tests the error scenario that occurs when API returns an error response
        without the expected file metadata fields.
        """
        # Mock error response from Gemini API (missing createTime)
        mock_response_data = {
            "error": {
                "code": 400,
                "message": "Invalid request",
                "status": "INVALID_ARGUMENT",
            }
        }

        mock_response = Mock(spec=httpx.Response)
        mock_response.json.return_value = mock_response_data
        mock_logging_obj = Mock()

        # Should raise ValueError with helpful message
        with pytest.raises(ValueError, match="Error parsing file retrieve response"):
            self.handler.transform_retrieve_file_response(
                raw_response=mock_response,
                logging_obj=mock_logging_obj,
                litellm_params={},
            )

    def test_validate_environment(self):
        """Test that validate_environment properly adds API key to headers"""
        headers = {}
        api_key = "test-gemini-api-key"

        result_headers = self.handler.validate_environment(
            headers=headers,
            model="gemini-pro",
            messages=[],
            optional_params={},
            litellm_params={},
            api_key=api_key,
        )

        # Verify API key is added to headers
        assert "x-goog-api-key" in result_headers
        assert result_headers["x-goog-api-key"] == api_key

    @patch.dict("os.environ", {}, clear=True)
    @patch("litellm.llms.gemini.common_utils.get_secret_str", return_value=None)
    def test_validate_environment_missing_api_key(self, mock_get_secret):
        """Test that validate_environment raises error when API key is missing"""
        headers = {}

        with pytest.raises(
            ValueError,
            match="GEMINI_API_KEY is required for Google AI Studio file operations",
        ):
            self.handler.validate_environment(
                headers=headers,
                model="gemini-pro",
                messages=[],
                optional_params={},
                litellm_params={},
                api_key=None,
            )

    def test_get_complete_url(self):
        """Test that get_complete_url constructs proper upload URL"""
        api_base = "https://generativelanguage.googleapis.com"
        api_key = "test-api-key"

        url = self.handler.get_complete_url(
            api_base=api_base,
            api_key=api_key,
            model="gemini-pro",
            optional_params={},
            litellm_params={},
        )

        # Verify URL structure - API key must NOT be in URL
        assert api_base in url
        assert "upload/v1beta/files" in url
        assert "key=" not in url

    def test_transform_delete_file_request_with_full_uri(self):
        """Test delete file request transformation with full URI"""
        file_id = "https://generativelanguage.googleapis.com/v1beta/files/test123"
        litellm_params = {
            "api_key": "test-api-key",
            "api_base": "https://generativelanguage.googleapis.com",
        }

        url, params = self.handler.transform_delete_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        assert url == "https://generativelanguage.googleapis.com/v1beta/files/test123"

        # Params should be empty (API key goes in header via validate_environment)
        assert params == {}

    def test_transform_delete_file_request_with_file_name_only(self):
        """Test delete file request transformation with file name only"""
        file_id = "files/test123"
        litellm_params = {
            "api_key": "test-api-key",
            "api_base": "https://generativelanguage.googleapis.com",
        }

        url, params = self.handler.transform_delete_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        # Verify URL construction
        assert file_id in url
        assert "generativelanguage.googleapis.com" in url
        assert params == {}

    def test_transform_delete_file_request_encodes_file_id_path_segment(self):
        file_id = "files/../../models/gemini-pro?x=1#frag"
        litellm_params = {
            "api_key": "test-api-key",
            "api_base": "https://generativelanguage.googleapis.com",
        }

        url, params = self.handler.transform_delete_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        assert (
            url == "https://generativelanguage.googleapis.com/v1beta/files/..%2F..%2Fmodels%2Fgemini-pro%3Fx%3D1%23frag"
        )
        assert params == {}


@pytest.mark.parametrize(
    "file_id",
    [
        "batch-la6",
        "files/batch-la6",
        "https://generativelanguage.googleapis.com/v1beta/files/batch-la6",
        "https://generativelanguage.googleapis.com/v1/files/batch-la6",
        "https://example.invalid/batch-la6",
        "http://example.invalid/batch-la6?alt=media#download",
    ],
)
def test_file_content_request_downloads_the_file_as_media(file_id):
    handler = GoogleAIStudioFilesHandler()
    url, params = handler.transform_file_content_request(
        file_content_request={"file_id": file_id},
        optional_params={},
        litellm_params={"api_base": "https://proxy.example"},
    )
    assert (url, params) == ("https://proxy.example/download/v1beta/files/batch-la6:download", {"alt": "media"})


def test_file_content_response_passes_the_jsonl_bytes_through():
    handler = GoogleAIStudioFilesHandler()
    body = b'{"custom_id":"r0","response":{"status_code":200,"body":{"object":"chat.completion"}}}\n'
    raw = httpx.Response(200, content=body, request=httpx.Request("GET", "https://generativelanguage.googleapis.com/x"))
    assert (
        handler.transform_file_content_response(raw_response=raw, logging_obj=Mock(), litellm_params={}).content == body
    )


def test_retrieve_file_response_accepts_nanosecond_create_time():
    handler = GoogleAIStudioFilesHandler()
    raw = httpx.Response(
        200,
        json={
            "name": "files/batch-la6",
            "displayName": "Results of batch la6",
            "mimeType": "application/jsonl",
            "sizeBytes": "1024",
            "createTime": "2026-11-10T21:35:00.902340270Z",
            "updateTime": "2026-11-10T21:35:00.902340270Z",
            "uri": "https://generativelanguage.googleapis.com/v1beta/files/batch-la6",
            "state": "ACTIVE",
        },
        request=httpx.Request("GET", "https://generativelanguage.googleapis.com/v1beta/files/batch-la6"),
    )
    file_object = handler.transform_retrieve_file_response(raw_response=raw, logging_obj=Mock(), litellm_params={})
    assert (file_object.created_at, file_object.bytes, file_object.status) == (1794346500, 1024, "processed")


_REPLY_TEXT: Final = "CANARY-REPLY-TEXT"
_FILE_WITH_UNREADABLE_NAME: Final = {
    "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc",
    "sizeBytes": "1024",
    "createTime": "2026-11-10T21:35:00Z",
    "displayName": [_REPLY_TEXT],
    "state": "ACTIVE",
}


@pytest.mark.parametrize(
    ("body", "transform"),
    [
        (
            {"file": _FILE_WITH_UNREADABLE_NAME},
            lambda handler, raw, logging_obj: handler.transform_create_file_response(
                model=None, raw_response=raw, logging_obj=logging_obj, litellm_params={}
            ),
        ),
        (
            _FILE_WITH_UNREADABLE_NAME,
            lambda handler, raw, logging_obj: handler.transform_retrieve_file_response(
                raw_response=raw, logging_obj=logging_obj, litellm_params={}
            ),
        ),
    ],
    ids=["create", "retrieve"],
)
def test_file_response_that_fails_validation_keeps_the_reply_out_of_the_error(
    body: dict[str, object],
    transform: Callable[[GoogleAIStudioFilesHandler, httpx.Response, Logging], object],
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw_response: Final = httpx.Response(
        200,
        json=body,
        request=httpx.Request("GET", "https://generativelanguage.googleapis.com/v1beta/files/abc"),
    )
    logging_obj: Final = Logging(
        model="gemini-2.5-flash",
        messages=[],
        stream=False,
        call_type="acreate_file",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="gemini-files-transform",
        function_id="gemini-files-transform",
    )

    verbose_logger.addHandler(caplog.handler)
    try:
        with (
            caplog.at_level(logging.ERROR, logger=verbose_logger.name),
            pytest.raises(
                ValueError, match=r"^Error parsing file (upload|retrieve) response: ValidationError"
            ) as raised,
        ):
            transform(GoogleAIStudioFilesHandler(), raw_response, logging_obj)
    finally:
        verbose_logger.removeHandler(caplog.handler)

    assert _REPLY_TEXT not in str(raised.value)
    assert _REPLY_TEXT not in "".join(traceback.format_exception(raised.value))
    assert {record.getMessage() for record in caplog.records} == {str(raised.value)}
    assert _REPLY_TEXT not in caplog.text
    assert StandardLoggingPayloadSetup.get_error_information(raised.value)["error_class"] == "ValueError"
    assert PrometheusLogger._get_exception_class_name(raised.value) == "ValueError"
