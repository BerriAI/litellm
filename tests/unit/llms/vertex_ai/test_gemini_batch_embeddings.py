"""
Test Gemini batch embeddings with custom api_base and extra_headers.

This test ensures that:
1. Authentication headers are properly included when using custom api_base
2. The extra_headers parameter is correctly passed through
3. Both dict-based auth_header (Gemini) and Bearer token (Vertex AI) are handled
"""

import json
from contextlib import AbstractContextManager
from typing import Final
from unittest.mock import MagicMock, patch

import pytest

import litellm
import httpx

from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_transformation import (
    _filter_embed_params,
    _is_multimodal_input,
    _parse_data_url,
    process_embed_content_response,
    process_response,
    transform_openai_input_gemini_content,
    transform_openai_input_gemini_embed_content,
)
from litellm.types.utils import EmbeddingResponse


def test_gemini_batch_embeddings_with_custom_api_base_and_auth_header():
    """
    Test that Gemini batch embeddings include auth_header when using custom api_base.

    This test verifies that when using Gemini embeddings with a custom api_base
    (e.g., Cloudflare AI Gateway), the x-goog-api-key header is properly included
    in the HTTP request.
    """
    client = HTTPHandler()

    def mock_auth_token(*args, **kwargs):
        return None, "test-project"

    with (
        patch.object(client, "post") as mock_post,
        patch(
            "litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler.GoogleBatchEmbeddings._ensure_access_token",
            side_effect=mock_auth_token,
        ),
        patch(
            "litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler.GoogleBatchEmbeddings._get_token_and_url"
        ) as mock_get_token,
    ):
        # Mock the _get_token_and_url to return auth_header dict and URL
        mock_get_token.return_value = (
            {"x-goog-api-key": "test-gemini-api-key"},
            "https://gateway.ai.cloudflare.com/v1/test/noauth/google-ai-studio/v1beta",
        )

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "embeddings": [{"values": [0.1, 0.2, 0.3, 0.4, 0.5]}]
        }
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model="gemini/text-embedding-004",
            input=["Hello, world!"],
            api_key="test-gemini-api-key",
            api_base="https://gateway.ai.cloudflare.com/v1/test/noauth/google-ai-studio/v1beta",
            client=client,
        )

        # Verify the POST was called
        mock_post.assert_called_once()

        # Get the headers that were passed to the POST request
        call_args = mock_post.call_args
        kwargs = call_args.kwargs if hasattr(call_args, "kwargs") else call_args[1]
        headers = kwargs.get("headers", {})

        # Verify auth_header is included
        assert "x-goog-api-key" in headers, f"x-goog-api-key not in headers: {headers}"
        assert headers["x-goog-api-key"] == "test-gemini-api-key"

        # Verify Content-Type is still present
        assert "Content-Type" in headers
        assert headers["Content-Type"] == "application/json; charset=utf-8"


def test_gemini_batch_embeddings_with_extra_headers():
    """
    Test that extra_headers parameter is properly included in the request.

    This test verifies that custom headers passed via extra_headers are
    properly merged into the request headers.
    """
    client = HTTPHandler()

    def mock_auth_token(*args, **kwargs):
        return None, "test-project"

    with (
        patch.object(client, "post") as mock_post,
        patch(
            "litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler.GoogleBatchEmbeddings._ensure_access_token",
            side_effect=mock_auth_token,
        ),
        patch(
            "litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler.GoogleBatchEmbeddings._get_token_and_url"
        ) as mock_get_token,
    ):
        # Mock the _get_token_and_url to return auth_header dict and URL
        mock_get_token.return_value = (
            {"x-goog-api-key": "test-gemini-api-key"},
            "https://gateway.ai.cloudflare.com/v1/test/google-ai-studio/v1beta",
        )

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embeddings": [{"values": [0.1, 0.2, 0.3]}]}
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model="gemini/text-embedding-004",
            input=["Test"],
            api_key="test-gemini-api-key",
            api_base="https://gateway.ai.cloudflare.com/v1/test/google-ai-studio/v1beta",
            headers={"Authorization": "Bearer test-token", "X-Custom": "custom-value"},
            client=client,
        )

        # Verify the POST was called
        mock_post.assert_called_once()

        # Get the headers that were passed to the POST request
        call_args = mock_post.call_args
        kwargs = call_args.kwargs if hasattr(call_args, "kwargs") else call_args[1]
        headers = kwargs.get("headers", {})

        # Verify all headers are included
        assert "x-goog-api-key" in headers
        assert "Authorization" in headers
        assert headers["Authorization"] == "Bearer test-token"
        assert "X-Custom" in headers
        assert headers["X-Custom"] == "custom-value"


def test_is_multimodal_input_detection():
    """Test that _is_multimodal_input correctly detects multimodal inputs."""
    assert _is_multimodal_input("plain text") is False
    assert _is_multimodal_input(["text1", "text2"]) is False

    assert _is_multimodal_input("data:image/png;base64,iVBORw0KGgo=") is True
    assert _is_multimodal_input(["text", "data:image/png;base64,abc"]) is True
    assert _is_multimodal_input(" data:image/png;charset=utf-8;base64,iVBORw0KGgo=") is False
    assert _is_multimodal_input("data:image/png;;base64,iVBORw0KGgo=") is True

    assert _is_multimodal_input("files/abc123") is True
    assert _is_multimodal_input(["text", "files/myfile"]) is True


def test_parse_data_url():
    """Test that _parse_data_url correctly extracts MIME type and base64 data."""
    mime_type, base64_data = _parse_data_url("data:image/png;base64,iVBORw0KGgo=")
    assert mime_type == "image/png"
    assert base64_data == "iVBORw0KGgo="

    mime_type, base64_data = _parse_data_url("data:audio/mpeg;base64,SUQzBAA=")
    assert mime_type == "audio/mpeg"
    assert base64_data == "SUQzBAA="

    mime_type, base64_data = _parse_data_url("data:video/mp4;base64,AAAAIGZ0eXA=")
    assert mime_type == "video/mp4"
    assert base64_data == "AAAAIGZ0eXA="

    mime_type, base64_data = _parse_data_url("data:application/pdf;base64,JVBERi0=")
    assert mime_type == "application/pdf"
    assert base64_data == "JVBERi0="


def test_mime_type_validation():
    """Test that unsupported MIME types raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported MIME type"):
        _parse_data_url("data:text/plain;base64,SGVsbG8=")

    with pytest.raises(ValueError, match="Unsupported MIME type"):
        _parse_data_url("data:application/json;base64,e30=")


def test_parse_data_url_invalid_format():
    """Test that invalid data URL formats raise ValueError."""
    with pytest.raises(ValueError, match="Invalid data URL format"):
        _parse_data_url("not-a-data-url")

    with pytest.raises(ValueError, match="Invalid data URL format"):
        _parse_data_url("data:image/png;base64")


def test_transform_multimodal_text_and_image():
    """Test transformation of mixed text and image input."""
    input_data = [
        "The food was delicious",
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
    ]

    result = transform_openai_input_gemini_embed_content(
        input=input_data,
        model="gemini-embedding-2-preview",
        optional_params={},
        resolved_files=None,
    )

    assert "content" in result
    assert "parts" in result["content"]
    parts = result["content"]["parts"]

    assert len(parts) == 2
    assert parts[0]["text"] == "The food was delicious"
    assert "inline_data" in parts[1]
    assert parts[1]["inline_data"]["mime_type"] == "image/png"
    assert "data" in parts[1]["inline_data"]


def test_transform_multimodal_with_file_reference():
    """Test transformation with Gemini file reference."""
    input_data = ["Some text", "files/abc123"]

    resolved_files = {
        "files/abc123": {
            "mime_type": "image/jpeg",
            "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc123",
        }
    }

    result = transform_openai_input_gemini_embed_content(
        input=input_data,
        model="gemini-embedding-2-preview",
        optional_params={},
        resolved_files=resolved_files,
    )

    assert "content" in result
    parts = result["content"]["parts"]

    assert len(parts) == 2
    assert parts[0]["text"] == "Some text"
    assert "file_data" in parts[1]
    assert parts[1]["file_data"]["mime_type"] == "image/jpeg"
    assert (
        parts[1]["file_data"]["file_uri"]
        == "https://generativelanguage.googleapis.com/v1beta/files/abc123"
    )


def test_embed_content_response_processing():
    """Test processing of embedContent response (single embedding)."""
    response_json = {"embedding": {"values": [0.1, 0.2, 0.3, 0.4, 0.5]}}

    model_response = EmbeddingResponse()
    result = process_embed_content_response(
        input=["test input"],
        model_response=model_response,
        model="gemini-embedding-2-preview",
        response_json=response_json,
    )

    assert len(result.data) == 1
    assert result.data[0].embedding == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert result.data[0].index == 0
    assert result.data[0].object == "embedding"
    assert result.model == "gemini-embedding-2-preview"
    assert result.usage.prompt_tokens > 0


def test_embed_content_response_multimodal_sets_prompt_tokens_zero():
    """Test that multimodal input sets prompt_tokens=0 (cannot accurately count)."""
    response_json = {"embedding": {"values": [0.1, 0.2, 0.3, 0.4, 0.5]}}

    model_response = EmbeddingResponse()
    result = process_embed_content_response(
        input=[
            "text",
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
        ],
        model_response=model_response,
        model="gemini-embedding-2-preview",
        response_json=response_json,
    )

    assert result.usage.prompt_tokens == 0


def test_gemini_multimodal_embedding_e2e():
    """Test end-to-end multimodal embedding call through litellm.embedding()."""
    client = HTTPHandler()

    def mock_auth_token(*args, **kwargs):
        return None, "test-project"

    with (
        patch.object(client, "post") as mock_post,
        patch(
            "litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler.GoogleBatchEmbeddings._ensure_access_token",
            side_effect=mock_auth_token,
        ),
        patch(
            "litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler.GoogleBatchEmbeddings._get_token_and_url"
        ) as mock_get_token,
    ):
        mock_get_token.return_value = (
            {"x-goog-api-key": "test-key"},
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2-preview:batchEmbedContents",
        )

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "embeddings": [
                {"values": [0.1, 0.2, 0.3, 0.4, 0.5]},
                {"values": [0.6, 0.7, 0.8, 0.9, 1.0]},
            ]
        }
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model="gemini/gemini-embedding-2-preview",
            input=[
                "The food was delicious",
                "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
            ],
            api_key="test-key",
            client=client,
        )

        mock_post.assert_called_once()

        call_args = mock_post.call_args
        kwargs = call_args.kwargs if hasattr(call_args, "kwargs") else call_args[1]

        request_body = json.loads(kwargs.get("data", "{}"))

        assert "requests" in request_body
        assert len(request_body["requests"]) == 2

        text_parts = request_body["requests"][0]["content"]["parts"]
        image_parts = request_body["requests"][1]["content"]["parts"]

        assert len(text_parts) == 1
        assert text_parts[0]["text"] == "The food was delicious"
        assert len(image_parts) == 1
        assert "inline_data" in image_parts[0]
        assert image_parts[0]["inline_data"]["mime_type"] == "image/png"

        assert len(response.data) == 2
        assert response.data[0].embedding == [0.1, 0.2, 0.3, 0.4, 0.5]
        assert response.data[1].embedding == [0.6, 0.7, 0.8, 0.9, 1.0]


def test_gemini_multimodal_embedding_with_audio():
    """Test multimodal embedding with audio input."""
    input_data = ["Audio description", "data:audio/mpeg;base64,SUQzBAAAAAA="]

    result = transform_openai_input_gemini_embed_content(
        input=input_data,
        model="gemini-embedding-2-preview",
        optional_params={},
        resolved_files=None,
    )

    parts = result["content"]["parts"]
    assert len(parts) == 2
    assert parts[0]["text"] == "Audio description"
    assert parts[1]["inline_data"]["mime_type"] == "audio/mpeg"


def test_gemini_multimodal_embedding_with_video():
    """Test multimodal embedding with video input."""
    input_data = [
        "data:video/mp4;base64,AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAAAIZnJlZQAA"
    ]

    result = transform_openai_input_gemini_embed_content(
        input=input_data,
        model="gemini-embedding-2-preview",
        optional_params={},
        resolved_files=None,
    )

    parts = result["content"]["parts"]
    assert len(parts) == 1
    assert parts[0]["inline_data"]["mime_type"] == "video/mp4"


def test_transform_with_optional_params():
    """Test that optional params like outputDimensionality are passed through."""
    input_data = ["test text"]

    result = transform_openai_input_gemini_embed_content(
        input=input_data,
        model="gemini-embedding-2-preview",
        optional_params={
            "outputDimensionality": 768,
            "taskType": "SEMANTIC_SIMILARITY",
        },
        resolved_files=None,
    )

    assert result["outputDimensionality"] == 768
    assert result["taskType"] == "SEMANTIC_SIMILARITY"


def test_task_type_mapped_to_camel_case_batch():
    """Test that snake_case task_type is converted to camelCase taskType for batchEmbedContents."""
    result = transform_openai_input_gemini_content(
        input="test text",
        model="text-embedding-004",
        optional_params={"task_type": "RETRIEVAL_DOCUMENT"},
    )
    for request in result["requests"]:
        assert "taskType" in request
        assert request["taskType"] == "RETRIEVAL_DOCUMENT"
        assert "task_type" not in request


def test_task_type_mapped_to_camel_case_embed_content():
    """Test that snake_case task_type is converted to camelCase taskType for embedContent."""
    result = transform_openai_input_gemini_embed_content(
        input=["test text"],
        model="gemini-embedding-2-preview",
        optional_params={"task_type": "RETRIEVAL_DOCUMENT"},
        resolved_files=None,
    )
    assert "taskType" in result
    assert result["taskType"] == "RETRIEVAL_DOCUMENT"
    assert "task_type" not in result


def test_task_type_camel_case_passthrough():
    """Test that camelCase taskType passed directly is preserved."""
    result = transform_openai_input_gemini_embed_content(
        input=["test text"],
        model="gemini-embedding-2-preview",
        optional_params={"taskType": "SEMANTIC_SIMILARITY"},
        resolved_files=None,
    )
    assert result["taskType"] == "SEMANTIC_SIMILARITY"
    assert "task_type" not in result


def test_dimensions_mapped_to_output_dimensionality():
    """Test that OpenAI 'dimensions' param is mapped to Gemini 'outputDimensionality'."""
    input_data = ["test text"]

    result = transform_openai_input_gemini_embed_content(
        input=input_data,
        model="gemini-embedding-2-preview",
        optional_params={"dimensions": 768},
        resolved_files=None,
    )

    assert "outputDimensionality" in result
    assert result["outputDimensionality"] == 768
    assert "dimensions" not in result


def test_is_gcs_url():
    """Test GCS URL detection."""
    from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_transformation import (
        _is_gcs_url,
    )

    assert _is_gcs_url("gs://my-bucket/path/to/file.png") is True
    assert _is_gcs_url("gs://bucket/image.jpg") is True
    assert _is_gcs_url("https://storage.googleapis.com/bucket/file.png") is False
    assert _is_gcs_url("files/abc123") is False
    assert _is_gcs_url("data:image/png;base64,abc") is False
    assert _is_gcs_url("regular text") is False


def test_infer_mime_type_from_gcs_url():
    """Test MIME type inference from GCS URL."""
    from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_transformation import (
        _infer_mime_type_from_gcs_url,
    )

    assert _infer_mime_type_from_gcs_url("gs://bucket/image.png") == "image/png"
    assert _infer_mime_type_from_gcs_url("gs://bucket/photo.jpg") == "image/jpeg"
    assert _infer_mime_type_from_gcs_url("gs://bucket/photo.JPEG") == "image/jpeg"
    assert _infer_mime_type_from_gcs_url("gs://bucket/audio.mp3") == "audio/mpeg"
    assert _infer_mime_type_from_gcs_url("gs://bucket/audio.wav") == "audio/wav"
    assert _infer_mime_type_from_gcs_url("gs://bucket/video.mp4") == "video/mp4"
    assert _infer_mime_type_from_gcs_url("gs://bucket/video.mov") == "video/quicktime"
    assert _infer_mime_type_from_gcs_url("gs://bucket/doc.pdf") == "application/pdf"

    with pytest.raises(ValueError, match="Unable to infer MIME type"):
        _infer_mime_type_from_gcs_url("gs://bucket/file.txt")


def test_transform_multimodal_with_gcs_url():
    """Test transformation with GCS URL."""
    input_data = ["Describe this image", "gs://my-bucket/images/photo.png"]

    result = transform_openai_input_gemini_embed_content(
        input=input_data,
        model="gemini-embedding-2-preview",
        optional_params={},
        resolved_files=None,
    )

    parts = result["content"]["parts"]
    assert len(parts) == 2
    assert parts[0]["text"] == "Describe this image"
    assert parts[1]["file_data"]["mime_type"] == "image/png"
    assert parts[1]["file_data"]["file_uri"] == "gs://my-bucket/images/photo.png"


def test_multimodal_input_detection_with_gcs():
    """Test that GCS URLs are detected as multimodal."""
    from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_transformation import (
        _is_multimodal_input,
    )

    assert _is_multimodal_input(["text", "gs://bucket/file.png"]) is True
    assert _is_multimodal_input("gs://bucket/video.mp4") is True
    assert _is_multimodal_input(["just text", "more text"]) is False


def test_vertex_ai_text_only_embedding_uses_embed_content():
    """
    Test that vertex_ai/gemini-embedding-2-preview with text-only input uses
    embedContent endpoint (not batchEmbedContents) and returns a single embedding.
    """
    client = HTTPHandler()
    embed_content_url = "https://us-central1-aiplatform.googleapis.com/v1/projects/test/locations/us-central1/publishers/google/models/gemini-embedding-2-preview:embedContent"

    def mock_auth_token(*args, **kwargs):
        return "Bearer test-token", "test-project"

    with (
        patch.object(client, "post") as mock_post,
        patch(
            "litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler.GoogleBatchEmbeddings._ensure_access_token",
            side_effect=mock_auth_token,
        ),
        patch(
            "litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler.GoogleBatchEmbeddings._get_token_and_url"
        ) as mock_get_token,
    ):
        mock_get_token.return_value = (
            {"Authorization": "Bearer test-token"},
            embed_content_url,
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "embedding": {"values": [0.1, 0.2, 0.3, 0.4, 0.5]}
        }
        mock_post.return_value = mock_response

        response = litellm.embedding(
            model="vertex_ai/gemini-embedding-2-preview",
            input=["Hello, world!"],
            vertex_project="test-project",
            vertex_location="us-central1",
            client=client,
        )

        mock_post.assert_called_once()
        call_args = mock_post.call_args
        post_url = call_args.kwargs.get(
            "url", call_args.args[0] if call_args.args else ""
        )
        assert "embedContent" in str(post_url)
        data = json.loads(call_args.kwargs["data"])
        assert "content" in data
        assert "parts" in data["content"]
        assert len(data["content"]["parts"]) == 1
        assert data["content"]["parts"][0]["text"] == "Hello, world!"
        assert len(response.data) == 1


# ---------------------------------------------------------------------------
# Unsupported params filtering tests (#24293)
# ---------------------------------------------------------------------------


def test_filter_embed_params_drops_unsupported():
    """Unsupported params like max_tokens should be filtered out."""
    result = _filter_embed_params(
        {"dimensions": 768, "max_tokens": 256, "temperature": 0.5}
    )
    assert result == {"outputDimensionality": 768}


def test_filter_embed_params_keeps_supported():
    """All supported Gemini embedding params should pass through."""
    result = _filter_embed_params(
        {
            "dimensions": 768,
            "task_type": "RETRIEVAL_DOCUMENT",
            "title": "My doc",
        }
    )
    assert result == {
        "outputDimensionality": 768,
        "taskType": "RETRIEVAL_DOCUMENT",
        "title": "My doc",
    }


def test_batch_embed_content_drops_max_tokens():
    """max_tokens in optional_params should not appear in the batch request."""
    result = transform_openai_input_gemini_content(
        input="test text",
        model="text-embedding-004",
        optional_params={"max_tokens": 256},
    )
    for request in result["requests"]:
        assert "max_tokens" not in request


def test_embed_content_drops_max_tokens():
    """max_tokens in optional_params should not appear in the embedContent request."""
    result = transform_openai_input_gemini_embed_content(
        input=["test text"],
        model="gemini-embedding-001",
        optional_params={"max_tokens": 256},
        resolved_files=None,
    )
    assert "max_tokens" not in result


def test_batch_embeddings_response_has_correct_indices_and_order():
    """Test that process_response assigns sequential indices and preserves order."""
    response_json = {
        "embeddings": [
            {"values": [0.1, 0.2, 0.3]},
            {"values": [0.4, 0.5, 0.6]},
            {"values": [0.7, 0.8, 0.9]},
        ]
    }
    expected_values = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]

    model_response = EmbeddingResponse()
    result = process_response(
        input=["first", "second", "third"],
        model_response=model_response,
        model="text-embedding-004",
        _predictions=response_json,
    )

    assert len(result.data) == 3
    for i, embedding in enumerate(result.data):
        assert (
            embedding.index == i
        ), f"embedding {i} has index={embedding.index}, expected {i}"
        assert (
            embedding.embedding == expected_values[i]
        ), f"embedding {i} has wrong values: {embedding.embedding}"


CLIP_BLOCK = {
    "type": "file",
    "file": {
        "file_data": "data:video/mp4;base64,AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAAAIZnJlZQAA",
        "video_metadata": {"fps": 2, "start_offset": "3s", "end_offset": "6s"},
    },
}
CLIP_PART_METADATA = {"fps": 2.0, "startOffset": "3s", "endOffset": "6s"}


def _mock_embedding_call(
    response_json: dict[str, object],
) -> tuple[AbstractContextManager[MagicMock], AbstractContextManager[MagicMock], MagicMock]:
    mock_get_token: Final = patch(
        "litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler.GoogleBatchEmbeddings._get_token_and_url"
    )
    mock_auth: Final = patch(
        "litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler.GoogleBatchEmbeddings._ensure_access_token",
        side_effect=lambda *args, **kwargs: (None, "test-project"),
    )
    mock_response: Final = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = response_json
    return mock_get_token, mock_auth, mock_response


def test_gemini_batch_path_sends_file_block_video_metadata() -> None:
    client: Final = HTTPHandler()
    mock_get_token, mock_auth, mock_response = _mock_embedding_call(
        {"embeddings": [{"values": [0.1, 0.2]}, {"values": [0.3, 0.4]}]}
    )
    with patch.object(client, "post", return_value=mock_response) as mock_post, mock_auth, mock_get_token as token:
        token.return_value = (
            {"x-goog-api-key": "test-key"},
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2-preview:batchEmbedContents",
        )
        response: Final = litellm.embedding(
            model="gemini/gemini-embedding-2-preview",
            input=[CLIP_BLOCK, "a solid color clip"],
            api_key="test-key",
            client=client,
        )

    request_body: Final = json.loads(mock_post.call_args.kwargs["data"])
    clip_part: Final = request_body["requests"][0]["content"]["parts"][0]
    assert clip_part["inline_data"]["mime_type"] == "video/mp4"
    assert clip_part["video_metadata"] == CLIP_PART_METADATA
    assert request_body["requests"][1]["content"]["parts"] == [{"text": "a solid color clip"}]
    assert [row["index"] for row in response.data] == [0, 1]


def test_vertex_embed_content_path_sends_file_block_video_metadata() -> None:
    client: Final = HTTPHandler()
    url: Final = "https://us-central1-aiplatform.googleapis.com/v1/projects/test/locations/us-central1/publishers/google/models/gemini-embedding-2-preview:embedContent"
    mock_get_token, mock_auth, mock_response = _mock_embedding_call({"embedding": {"values": [0.1, 0.2]}})
    with patch.object(client, "post", return_value=mock_response) as mock_post, mock_auth, mock_get_token as token:
        token.return_value = ({"Authorization": "Bearer test-token"}, url)
        response: Final = litellm.embedding(
            model="vertex_ai/gemini-embedding-2-preview",
            input=[[CLIP_BLOCK, "a solid color clip"]],
            vertex_project="test-project",
            vertex_location="us-central1",
            client=client,
        )

    data: Final = json.loads(mock_post.call_args.kwargs["data"])
    assert data["content"]["parts"][0]["video_metadata"] == CLIP_PART_METADATA
    assert data["content"]["parts"][1] == {"text": "a solid color clip"}
    assert len(response.data) == 1


def test_file_block_with_files_reference_is_resolved_through_the_files_api() -> None:
    client: Final = HTTPHandler()
    files_uri: Final = "https://generativelanguage.googleapis.com/v1beta/files/clip123"
    mock_get_token, mock_auth, mock_response = _mock_embedding_call({"embeddings": [{"values": [0.1, 0.2]}]})
    file_lookup: Final = MagicMock()
    file_lookup.status_code = 200
    file_lookup.json.return_value = {"mimeType": "video/mp4", "uri": files_uri}
    with (
        patch.object(client, "post", return_value=mock_response) as mock_post,
        patch.object(client, "get", return_value=file_lookup) as mock_get,
        mock_auth,
        mock_get_token as token,
    ):
        token.return_value = (
            {"x-goog-api-key": "test-key"},
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2-preview:batchEmbedContents",
        )
        litellm.embedding(
            model="gemini/gemini-embedding-2-preview",
            input=[{"type": "file", "file": {"file_id": "files/clip123", "video_metadata": {"fps": 1}}}],
            api_key="test-key",
            client=client,
        )

    assert mock_get.call_args.kwargs["url"] == "https://generativelanguage.googleapis.com/v1beta/files/clip123"
    clip_part: Final = json.loads(mock_post.call_args.kwargs["data"])["requests"][0]["content"]["parts"][0]
    assert clip_part == {
        "file_data": {"mime_type": "video/mp4", "file_uri": files_uri},
        "video_metadata": {"fps": 1.0},
    }


CLIP_BLOCK_WITH_DETAIL: Final = {"type": "file", "file": {**CLIP_BLOCK["file"], "detail": "high"}}


def _recording_client(calls: list[httpx.Request], response_json: dict[str, object]) -> HTTPHandler:
    def route(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=response_json)

    return HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(route)))


def test_gemini_drop_params_strips_the_block_keys_embeddings_do_not_take() -> None:
    calls: Final[list[httpx.Request]] = []
    client: Final = _recording_client(calls, {"embeddings": [{"values": [0.1, 0.2]}]})
    response: Final = litellm.embedding(
        model="gemini/gemini-embedding-2-preview",
        input=[CLIP_BLOCK_WITH_DETAIL],
        api_key="test-key",
        client=client,
        drop_params=True,
    )
    sent_part: Final = json.loads(calls[0].content)["requests"][0]["content"]["parts"][0]
    assert sent_part["video_metadata"] == CLIP_PART_METADATA
    assert "detail" not in calls[0].content.decode()
    assert response.data[0].embedding == [0.1, 0.2]


def test_gemini_block_detail_answers_400_without_drop_params() -> None:
    calls: Final[list[httpx.Request]] = []
    client: Final = _recording_client(calls, {"embeddings": [{"values": [0.1, 0.2]}]})
    with pytest.raises(litellm.BadRequestError, match=r"file\.detail"):
        litellm.embedding(
            model="gemini/gemini-embedding-2-preview", input=[CLIP_BLOCK_WITH_DETAIL], api_key="test-key", client=client
        )
    assert calls == []


def test_vertex_drop_params_strips_the_block_keys_embeddings_do_not_take() -> None:
    client: Final = HTTPHandler()
    url: Final = "https://us-central1-aiplatform.googleapis.com/v1/projects/test/locations/us-central1/publishers/google/models/gemini-embedding-2-preview:embedContent"
    mock_get_token, mock_auth, mock_response = _mock_embedding_call({"embedding": {"values": [0.1, 0.2]}})
    with patch.object(client, "post", return_value=mock_response) as mock_post, mock_auth, mock_get_token as token:
        token.return_value = ({"Authorization": "Bearer test-token"}, url)
        litellm.embedding(
            model="vertex_ai/gemini-embedding-2-preview",
            input=[CLIP_BLOCK_WITH_DETAIL],
            vertex_project="test-project",
            vertex_location="us-central1",
            client=client,
            drop_params=True,
        )

    data: Final = json.loads(mock_post.call_args.kwargs["data"])
    assert data["content"]["parts"][0]["video_metadata"] == CLIP_PART_METADATA
    assert "detail" not in mock_post.call_args.kwargs["data"]
