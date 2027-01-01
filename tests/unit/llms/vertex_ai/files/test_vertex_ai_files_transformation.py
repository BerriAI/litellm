"""
Tests for VertexAIFilesConfig transformation methods (Issues 5-7).
Includes tests for Vertex AI batch output transformation to OpenAI format.
"""

import ast
import base64
import contextlib
import functools
import io
import json
import re
import sys
import urllib.parse
import wave
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from types import MappingProxyType
from typing import Final
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
import respx
from pydantic import TypeAdapter
from unittest.mock import MagicMock

import litellm
from litellm.llms.base_llm.files.transformation import BaseFileUploadStream
from litellm.llms.vertex_ai.common_utils import VertexAIError
from litellm.llms.vertex_ai.files.transformation import (
    _BIGQUERY_MAX_NESTED_LEVELS,
    VertexAIFilesConfig,
    _get_litellm_batch_custom_id_from_labels,
    _openai_batch_jsonl_entry_to_vertex_line,
    _sanitize_gcp_label_value,
)
from litellm.types.llms.openai import OpenAIFileObject, HttpxBinaryResponseContent
from openai.types.file_deleted import FileDeleted


@pytest.fixture
def config():
    return VertexAIFilesConfig()


class TestParseGcsUri:
    """Tests for the _parse_gcs_uri helper used by retrieve / content / delete."""

    def test_should_parse_standard_gs_uri(self, config):
        file_id = "gs://my-bucket/litellm-vertex-files/path/to/object.jsonl"
        bucket, encoded = config._parse_gcs_uri(file_id, litellm_params={"gcs_bucket_name": "my-bucket"})
        assert bucket == "my-bucket"
        assert encoded == urllib.parse.quote("litellm-vertex-files/path/to/object.jsonl", safe="")

    def test_should_parse_uri_with_nested_publisher_path(self, config):
        uri = "gs://litellm-local/litellm-vertex-files/publishers/google/models/gemini-2.0-flash-001/abc-123"
        bucket, encoded = config._parse_gcs_uri(uri, litellm_params={"gcs_bucket_name": "litellm-local"})
        assert bucket == "litellm-local"
        expected_path = "litellm-vertex-files/publishers/google/models/gemini-2.0-flash-001/abc-123"
        assert encoded == urllib.parse.quote(expected_path, safe="")

    def test_should_handle_url_encoded_input(self, config):
        encoded_uri = urllib.parse.quote("gs://my-bucket/litellm-vertex-files/some/path", safe="")
        bucket, encoded = config._parse_gcs_uri(encoded_uri, litellm_params={"gcs_bucket_name": "my-bucket"})
        assert bucket == "my-bucket"
        assert encoded == urllib.parse.quote("litellm-vertex-files/some/path", safe="")

    def test_should_reject_bucket_only(self, config):
        with pytest.raises(ValueError, match="object name"):
            config._parse_gcs_uri("gs://my-bucket", litellm_params={"gcs_bucket_name": "my-bucket"})

    def test_should_reject_no_gs_prefix(self, config):
        with pytest.raises(ValueError, match="gs://"):
            config._parse_gcs_uri(
                "my-bucket/litellm-vertex-files/object.txt",
                litellm_params={"gcs_bucket_name": "my-bucket"},
            )

    def test_should_reject_unmanaged_object_path(self, config):
        with pytest.raises(ValueError, match="LiteLLM-managed"):
            config._parse_gcs_uri(
                "gs://my-bucket/private/object.txt",
                litellm_params={"gcs_bucket_name": "my-bucket"},
            )

    def test_should_allow_legacy_object_path_when_the_call_sets_the_flag(self, config):
        bucket, encoded = config._parse_gcs_uri(
            "gs://my-bucket/private/object.txt",
            litellm_params={
                "gcs_bucket_name": "my-bucket",
                "allow_legacy_cloud_file_ids": True,
            },
        )

        assert bucket == "my-bucket"
        assert encoded == urllib.parse.quote("private/object.txt", safe="")

    def test_should_keep_configured_prefix_for_legacy_object_path(self, config):
        bucket, encoded = config._parse_gcs_uri(
            "gs://my-bucket/team-a/private/object.txt",
            litellm_params={
                "gcs_bucket_name": "my-bucket/team-a",
                "allow_legacy_cloud_file_ids": True,
            },
        )

        assert bucket == "my-bucket"
        assert encoded == urllib.parse.quote("team-a/private/object.txt", safe="")

    def test_should_reject_legacy_object_outside_configured_prefix(self, config):
        with pytest.raises(ValueError, match="configured storage prefix"):
            config._parse_gcs_uri(
                "gs://my-bucket/team-b/private/object.txt",
                litellm_params={
                    "gcs_bucket_name": "my-bucket/team-a",
                    "allow_legacy_cloud_file_ids": True,
                },
            )

    def test_should_reject_unconfigured_bucket(self, config):
        with pytest.raises(ValueError, match="configured storage bucket"):
            config._parse_gcs_uri(
                "gs://other-bucket/litellm-vertex-files/object.txt",
                litellm_params={"gcs_bucket_name": "my-bucket"},
            )


class TestCreateFileUrl:
    def test_should_ignore_request_metadata_bucket_and_sanitize_filename(self, config):
        url = config.get_complete_file_url(
            api_base=None,
            api_key=None,
            model="",
            optional_params={},
            litellm_params={
                "gcs_bucket_name": "safe-bucket",
                "litellm_metadata": {"gcs_bucket_name": "attacker-bucket"},
            },
            data={
                "file": ("../../owned.jsonl?alt=media", b"{}", "application/jsonl"),
                "purpose": "assistants",
            },
        )

        parsed_url = urlparse(url)
        object_name = parse_qs(parsed_url.query)["name"][0]
        assert "/b/safe-bucket/" in parsed_url.path
        assert "attacker-bucket" not in url
        assert object_name.startswith("litellm-vertex-files/uploads/")
        assert object_name.endswith("-owned.jsonl_alt_media")
        assert ".." not in object_name
        assert "?" not in object_name


class TestBatchObjectNaming:
    def test_should_store_publisher_model_under_publishers_path(self, config):
        object_name = config._get_gcs_object_name_from_batch_jsonl([{"body": {"model": "gemini-2.5-flash"}}])
        assert object_name.startswith("litellm-vertex-files/publishers/google/models/gemini-2.5-flash/")

    @pytest.mark.parametrize(
        ("model", "stored_model"),
        [
            ("multimodalembedding@001", "publishers/google/models/multimodalembedding_001/"),
            ("claude-haiku-4-5@20251001", "publishers/anthropic/models/claude-haiku-4-5@20251001/"),
        ],
    )
    def test_only_claude_models_keep_the_at_version_in_their_object_name(self, config, model, stored_model):
        object_name: Final = config._get_gcs_object_name_from_batch_jsonl([{"body": {"model": model}}])
        assert object_name.startswith(f"litellm-vertex-files/{stored_model}")

    def test_should_store_fine_tuned_endpoint_under_endpoints_path(self, config):
        """A numeric endpoint id must not be filed under publishers/google/models/gemini/<id>,
        which the batch transformation later mangles into a nonexistent publisher model (LIT-6899)."""
        object_name = config._get_gcs_object_name_from_batch_jsonl([{"body": {"model": "gemini/7768560373388541952"}}])
        assert object_name.startswith("litellm-vertex-files/endpoints/7768560373388541952/")
        assert "publishers" not in object_name

    def test_should_store_bare_numeric_endpoint_under_endpoints_path(self, config):
        object_name = config._get_gcs_object_name_from_batch_jsonl([{"body": {"model": "7768560373388541952"}}])
        assert object_name.startswith("litellm-vertex-files/endpoints/7768560373388541952/")

    def test_deployment_model_overrides_jsonl_body_model(self, config):
        """The stored path decides which Vertex model the batch later runs against with the
        deployment's credentials, so a user-crafted JSONL body.model must not be able to redirect
        an authorized deployment to a different endpoint."""
        object_name = config._get_gcs_object_name_from_batch_jsonl(
            [{"body": {"model": "9999999999999999999"}}],
            deployment_model="vertex_ai/gemini/7768560373388541952",
        )
        assert object_name.startswith("litellm-vertex-files/endpoints/7768560373388541952/")
        assert "9999999999999999999" not in object_name

    def test_url_derives_object_path_from_configured_model(self, config):
        url = config.get_complete_file_url(
            api_base=None,
            api_key=None,
            model="",
            optional_params={},
            litellm_params={
                "gcs_bucket_name": "my-bucket",
                "model": "vertex_ai/gemini/7768560373388541952",
            },
            data={
                "file": ("batch.jsonl", b'{"body": {"model": "9999999999999999999"}}', "application/jsonl"),
                "purpose": "batch",
            },
        )
        object_name = parse_qs(urlparse(url).query)["name"][0]
        assert object_name.startswith("litellm-vertex-files/endpoints/7768560373388541952/")
        assert "9999999999999999999" not in object_name


class TestCustomEndpointBatchUpload:
    def test_should_reject_batch_upload_for_custom_endpoint_deployment(self, config):
        """custom_endpoint deployments have no Vertex batch surface; the upload must 400 instead
        of staging a file that can only produce a doomed batch job (LIT-6899)."""
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        with pytest.raises(VertexAIError) as exc_info:
            config.get_complete_file_url(
                api_base=None,
                api_key=None,
                model="",
                optional_params={},
                litellm_params={"gcs_bucket_name": "my-bucket", "custom_endpoint": True},
                data={
                    "file": ("batch.jsonl", b'{"body": {"model": "openai/gemma-2-2b-it"}}', "application/jsonl"),
                    "purpose": "batch",
                },
            )
        assert exc_info.value.status_code == 400
        assert "custom_endpoint" in str(exc_info.value)

    def test_should_allow_non_batch_upload_for_custom_endpoint_deployment(self, config):
        url = config.get_complete_file_url(
            api_base=None,
            api_key=None,
            model="",
            optional_params={},
            litellm_params={"gcs_bucket_name": "my-bucket", "custom_endpoint": True},
            data={
                "file": ("notes.txt", b"hello", "text/plain"),
                "purpose": "assistants",
            },
        )
        assert "/b/my-bucket/" in url


class TestTransformRetrieveFile:
    def test_should_build_correct_gcs_metadata_url(self, config):
        file_id = "gs://my-bucket/litellm-vertex-files/path/to/file.jsonl"
        url, params = config.transform_retrieve_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params={"gcs_bucket_name": "my-bucket"},
        )
        expected_encoded = urllib.parse.quote("litellm-vertex-files/path/to/file.jsonl", safe="")
        assert url == f"https://storage.googleapis.com/storage/v1/b/my-bucket/o/{expected_encoded}"
        assert params == {}

    def test_should_return_openai_file_object_from_gcs_response(self, config):
        gcs_json = {
            "id": "my-bucket/path/to/file.jsonl/123456",
            "name": "path/to/file.jsonl",
            "size": "4096",
            "timeCreated": "2025-02-15T10:00:00.000Z",
            "metadata": {"purpose": "batch"},
        }
        raw_response = MagicMock(spec=httpx.Response)
        raw_response.json.return_value = gcs_json

        result = config.transform_retrieve_file_response(
            raw_response=raw_response,
            logging_obj=MagicMock(),
            litellm_params={},
        )

        assert isinstance(result, OpenAIFileObject)
        assert result.id == "gs://my-bucket/path/to/file.jsonl"
        assert result.filename == "path/to/file.jsonl"
        assert result.bytes == 4096
        assert result.object == "file"
        assert result.status == "processed"
        assert result.purpose == "batch"

    def test_should_default_purpose_to_batch_when_metadata_missing(self, config):
        gcs_json = {
            "id": "bucket/obj/999",
            "name": "obj",
            "size": "0",
            "timeCreated": "2025-01-01T00:00:00.000Z",
        }
        raw_response = MagicMock(spec=httpx.Response)
        raw_response.json.return_value = gcs_json

        result = config.transform_retrieve_file_response(
            raw_response=raw_response,
            logging_obj=MagicMock(),
            litellm_params={},
        )
        assert result.purpose == "batch"


class TestTransformFileContent:
    def test_should_build_gcs_media_download_url(self, config):
        file_id = "gs://my-bucket/litellm-vertex-files/path/to/file.jsonl"
        url, params = config.transform_file_content_request(
            file_content_request={"file_id": file_id},
            optional_params={},
            litellm_params={"gcs_bucket_name": "my-bucket"},
        )
        encoded = urllib.parse.quote("litellm-vertex-files/path/to/file.jsonl", safe="")
        assert url == f"https://storage.googleapis.com/storage/v1/b/my-bucket/o/{encoded}?alt=media"
        assert params == {}

    def test_should_return_binary_response_content(self, config):
        raw_response = httpx.Response(
            status_code=200,
            content=b'{"line": 1}\n{"line": 2}\n',
            headers={"content-type": "application/octet-stream"},
            request=httpx.Request("GET", "https://example.com"),
        )

        result = config.transform_file_content_response(
            raw_response=raw_response,
            logging_obj=MagicMock(),
            litellm_params={},
        )

        assert isinstance(result, HttpxBinaryResponseContent)
        assert result.response.content == b'{"line": 1}\n{"line": 2}\n'

    def test_should_not_mutate_caller_logging_obj_for_batch_output_transform(self, config, monkeypatch):
        original_model = "vertex_ai/original-model"
        original_start_time = 123.456
        original_optional_params = {"temperature": 0.1}
        raw_response = httpx.Response(
            status_code=200,
            content=json.dumps(
                {
                    "status": "",
                    "processed_time": "2024-11-01T18:13:16.826+00:00",
                    "request": {"labels": {"litellm_custom_id": "request-1"}},
                    "response": {
                        "candidates": [{"content": {"parts": [{"text": "ok"}], "role": "model"}}],
                        "modelVersion": "gemini-2.0-flash-001@default",
                    },
                }
            ).encode("utf-8"),
            headers={"content-type": "application/octet-stream"},
            request=httpx.Request("GET", "https://example.com"),
        )
        logging_obj = MagicMock()
        logging_obj.model = original_model
        logging_obj.start_time = original_start_time
        logging_obj.optional_params = original_optional_params
        captured = {}

        def mock_transform_single(
            vertex_output,
            vertex_gemini_config,
            logging_obj,
            mock_httpx_response,
        ):
            captured["logging_obj"] = logging_obj
            logging_obj.model = "gemini-2.0-flash-001"
            logging_obj.start_time = 789.0
            return {"custom_id": vertex_output["request"]["labels"]["litellm_custom_id"]}

        monkeypatch.setattr(
            config,
            "_transform_single_vertex_batch_output_to_openai",
            mock_transform_single,
        )

        result = config.transform_file_content_response(
            raw_response=raw_response,
            logging_obj=logging_obj,
            litellm_params={},
        )

        assert captured["logging_obj"] is not logging_obj
        assert logging_obj.model == original_model
        assert logging_obj.start_time == original_start_time
        assert logging_obj.optional_params == original_optional_params
        assert result.response is not raw_response

    def test_should_skip_batch_output_transformation_when_opt_out_flag_set(self, config, monkeypatch):
        """When `litellm.disable_vertex_batch_output_transformation` is True the
        Vertex predictions.jsonl content must be returned untouched, so callers
        that parse raw `candidates`/`modelVersion` keep working."""
        import litellm

        raw_jsonl = json.dumps(
            {
                "status": "",
                "processed_time": "2024-11-01T18:13:16.826+00:00",
                "request": {"labels": {"litellm_custom_id": "request-1"}},
                "response": {
                    "candidates": [{"content": {"parts": [{"text": "ok"}], "role": "model"}}],
                    "modelVersion": "gemini-2.0-flash-001@default",
                },
            }
        ).encode("utf-8")
        raw_response = httpx.Response(
            status_code=200,
            content=raw_jsonl,
            headers={"content-type": "application/octet-stream"},
            request=httpx.Request("GET", "https://example.com"),
        )

        monkeypatch.setattr(litellm, "disable_vertex_batch_output_transformation", True, raising=False)

        result = config.transform_file_content_response(
            raw_response=raw_response,
            logging_obj=MagicMock(),
            litellm_params={},
        )

        assert isinstance(result, HttpxBinaryResponseContent)
        assert result.response.content == raw_jsonl


class TestTransformDeleteFile:
    def test_should_build_correct_gcs_delete_url(self, config):
        file_id = "gs://my-bucket/litellm-vertex-files/path/to/file.jsonl"
        url, params = config.transform_delete_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params={"gcs_bucket_name": "my-bucket"},
        )
        encoded = urllib.parse.quote("litellm-vertex-files/path/to/file.jsonl", safe="")
        assert url == f"https://storage.googleapis.com/storage/v1/b/my-bucket/o/{encoded}"
        assert params == {}

    def test_should_return_file_deleted_with_reconstructed_id(self, config):
        raw_response = MagicMock(spec=httpx.Response)
        mock_request = MagicMock()
        encoded_name = urllib.parse.quote(
            "litellm-vertex-files/publishers/google/models/gemini-2.0-flash-001/abc",
            safe="",
        )
        mock_request.url = f"https://storage.googleapis.com/storage/v1/b/my-bucket/o/{encoded_name}"
        raw_response.request = mock_request

        result = config.transform_delete_file_response(
            raw_response=raw_response,
            logging_obj=MagicMock(),
            litellm_params={},
        )

        assert isinstance(result, FileDeleted)
        assert result.deleted is True
        assert result.object == "file"
        assert result.id == "gs://my-bucket/litellm-vertex-files/publishers/google/models/gemini-2.0-flash-001/abc"

    def test_should_fallback_to_deleted_id_when_no_request(self, config):
        raw_response = MagicMock(spec=httpx.Response)
        raw_response.request = None

        result = config.transform_delete_file_response(
            raw_response=raw_response,
            logging_obj=MagicMock(),
            litellm_params={},
        )

        assert isinstance(result, FileDeleted)
        assert result.id == "deleted"
        assert result.deleted is True

    def test_should_include_bucket_name_in_reconstructed_delete_id(self, config):
        """
        Regression: the old code split on /o/ only, dropping the bucket from
        the reconstructed gs:// URI. e.g. gs://path/to/file instead of
        gs://my-bucket/path/to/file.
        """
        raw_response = MagicMock(spec=httpx.Response)
        mock_request = MagicMock()
        encoded_object = urllib.parse.quote("path/to/file.jsonl", safe="")
        mock_request.url = f"https://storage.googleapis.com/storage/v1/b/my-bucket/o/{encoded_object}"
        raw_response.request = mock_request

        result = config.transform_delete_file_response(
            raw_response=raw_response,
            logging_obj=MagicMock(),
            litellm_params={},
        )

        assert result.id == "gs://my-bucket/path/to/file.jsonl"

    def test_should_include_bucket_in_nested_object_path(self, config):
        """Verify bucket extraction works with deeply nested GCS object paths."""
        raw_response = MagicMock(spec=httpx.Response)
        mock_request = MagicMock()
        encoded_object = urllib.parse.quote(
            "litellm-vertex-files/publishers/google/models/gemini-2.0-flash-001/abc-123",
            safe="",
        )
        mock_request.url = f"https://storage.googleapis.com/storage/v1/b/prod-bucket/o/{encoded_object}"
        raw_response.request = mock_request

        result = config.transform_delete_file_response(
            raw_response=raw_response,
            logging_obj=MagicMock(),
            litellm_params={},
        )

        assert result.id == (
            "gs://prod-bucket/litellm-vertex-files/publishers/google/models/gemini-2.0-flash-001/abc-123"
        )


class TestVertexBatchOutputTransformation:
    """Test transformation of Vertex AI batch outputs to OpenAI format"""

    def test_transform_successful_vertex_batch_output(self, config):
        """Test transformation of a successful Vertex AI batch output"""
        # Sample Vertex AI batch output (based on actual format)
        vertex_output = {
            "status": "",
            "processed_time": "2024-11-01T18:13:16.826+00:00",
            "request": {
                "contents": [{"role": "user", "parts": [{"text": "Hello world!"}]}],
                "labels": {"litellm_custom_id": "request-1"},
            },
            "response": {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Hello! How can I help you today?"}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                    }
                ],
                "modelVersion": "gemini-2.0-flash-001@default",
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 20,
                    "totalTokenCount": 30,
                },
            },
        }

        content = json.dumps(vertex_output).encode("utf-8")
        transformed_content = config._try_transform_vertex_batch_output_to_openai(content)
        result = json.loads(transformed_content.decode("utf-8"))

        # Verify OpenAI format
        assert "id" in result
        assert "custom_id" in result
        assert "response" in result
        assert "error" in result

        # Verify custom_id was extracted from labels
        assert result["custom_id"] == "request-1"

        # Verify response structure
        assert result["response"]["status_code"] == 200
        assert "body" in result["response"]

        # Verify body has OpenAI format
        body = result["response"]["body"]
        assert "choices" in body
        assert "usage" in body
        assert "model" in body

        # Verify choices
        assert len(body["choices"]) > 0
        choice = body["choices"][0]
        assert "message" in choice
        assert "content" in choice["message"]
        assert "Hello! How can I help you today?" in choice["message"]["content"]

    @pytest.mark.parametrize(
        ("request_body", "keeps_wav"),
        [
            (
                {
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "responseFormat": {"audio": {"mimeType": "AUDIO_WAV"}},
                    }
                },
                True,
            ),
            ({"generationConfig": {"responseModalities": ["AUDIO"]}}, False),
            (
                {
                    "generationConfig": None,
                    "generation_config": {
                        "response_modalities": ["AUDIO"],
                        "response_format": {"audio": {"mime_type": "AUDIO_WAV"}},
                    },
                },
                True,
            ),
            (None, False),
        ],
        ids=["wav-asked", "no-mime-type", "wav-asked-under-snake-case-beside-null", "null-request"],
    )
    def test_tts_batch_output_audio_follows_the_mime_type_its_request_named(
        self, config: VertexAIFilesConfig, request_body: Mapping[str, object] | None, keeps_wav: bool
    ) -> None:
        frames: Final = bytes(range(256)) * 8
        wav: Final = io.BytesIO()
        with wave.open(wav, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(24000)
            writer.writeframes(frames)
        wav_base64: Final = base64.b64encode(wav.getvalue()).decode()
        vertex_output: Final = {
            "status": "",
            "processed_time": "2026-11-17T08:00:00.000000+00:00",
            "request": request_body,
            "response": {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"inlineData": {"mimeType": "audio/wav", "data": wav_base64}}],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "modelVersion": "gemini-3.8-flash-tts",
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 10, "totalTokenCount": 13},
            },
        }

        transformed: Final = config._try_transform_vertex_batch_output_to_openai(json.dumps(vertex_output).encode())
        result: Final = json.loads(transformed)

        audio_data: Final = result["response"]["body"]["choices"][0]["message"]["audio"]["data"]
        assert base64.b64decode(audio_data) == (wav.getvalue() if keeps_wav else frames)

    def test_transform_error_vertex_batch_output(self, config):
        """Test transformation of an error Vertex AI batch output"""
        vertex_output = {
            "status": "Error: Invalid request",
            "processed_time": "2024-11-01T18:13:16.826+00:00",
            "request": {
                "contents": [{"role": "user", "parts": [{"text": "Hello world!"}]}],
                "labels": {"litellm_custom_id": "request-error"},
            },
            "response": {},
        }

        content = json.dumps(vertex_output).encode("utf-8")
        transformed_content = config._try_transform_vertex_batch_output_to_openai(content)
        result = json.loads(transformed_content.decode("utf-8"))

        # Per OpenAI Batch output spec, error entries set response to null
        # and populate the top-level error object.
        assert result["response"] is None
        assert result["error"] is not None
        assert "Invalid request" in result["error"]["message"]
        assert result["error"]["code"] == "vertex_ai_error"
        assert result["custom_id"] == "request-error"

    def test_malformed_rows_without_output_become_billed_error_rows_and_other_rows_stay_responses(self, config):
        usage_metadata: Final = {"promptTokenCount": 9, "candidatesTokenCount": 4, "totalTokenCount": 13}

        def row(custom_id: str, candidate: Mapping[str, object]) -> Mapping[str, object]:
            return {
                "status": "",
                "processed_time": "2026-11-23T18:13:16.826+00:00",
                "request": {
                    "contents": [{"role": "user", "parts": [{"text": "weather in Paris?"}]}],
                    "labels": {"litellm_custom_id": custom_id},
                },
                "response": {
                    "candidates": [candidate],
                    "modelVersion": "gemini-3.8-flash",
                    "usageMetadata": usage_metadata,
                },
            }

        text_parts: Final = {"role": "model", "parts": [{"text": "Paris is 12C."}]}
        rows: Final = (
            row("call", {"content": {"role": "model", "parts": []}, "finishReason": "MALFORMED_FUNCTION_CALL"}),
            row("response", {"finishReason": "MALFORMED_RESPONSE"}),
            row("call-with-text", {"content": text_parts, "finishReason": "MALFORMED_FUNCTION_CALL"}),
            row("stop", {"content": text_parts, "finishReason": "STOP"}),
        )

        transformed: Final = config._try_transform_vertex_batch_output_to_openai(
            "\n".join(json.dumps(r) for r in rows).encode("utf-8")
        )
        results: Final = {r["custom_id"]: r for r in map(json.loads, transformed.decode("utf-8").splitlines())}

        for custom_id, native_reason in (("call", "MALFORMED_FUNCTION_CALL"), ("response", "MALFORMED_RESPONSE")):
            failed: Final = results[custom_id]
            assert failed["error"] is None
            assert failed["response"]["status_code"] == 500
            assert failed["response"]["body"]["error"]["code"] == "vertex_ai_error"
            assert native_reason in failed["response"]["body"]["error"]["message"]
            assert failed["response"]["body"]["usage"]["total_tokens"] == usage_metadata["totalTokenCount"]
            assert "choices" not in failed["response"]["body"]
        for custom_id in ("call-with-text", "stop"):
            assert results[custom_id]["error"] is None
            assert results[custom_id]["response"]["status_code"] == 200
            assert results[custom_id]["response"]["body"]["choices"][0]["message"]["content"] == "Paris is 12C."

    def test_transform_exception_path_sets_response_null(self, config):
        """
        The except-Exception branch in _transform_single_vertex_batch_output_to_openai
        must also emit response=null per the OpenAI Batch output spec. The outer
        _try_transform path swallows exceptions and falls back to original content,
        so this test invokes the single-line transformer directly with a vertex_gemini_config
        stub that raises during transformation.
        """
        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
            VertexGeminiConfig,
        )

        vertex_output = {
            "status": "",
            "processed_time": "2024-11-01T18:13:16.826+00:00",
            "request": {
                "contents": [{"role": "user", "parts": [{"text": "Hello world!"}]}],
                "labels": {"litellm_custom_id": "request-boom"},
            },
            "response": {"modelVersion": "gemini-2.0-flash-001@default"},
        }

        class _RaisingGeminiConfig(VertexGeminiConfig):
            def _transform_google_generate_content_to_openai_model_response(self, *args, **kwargs):
                raise ValueError("simulated transform failure")

        mock_response = httpx.Response(
            status_code=200,
            headers={"content-type": "application/json"},
            request=httpx.Request(method="POST", url="https://example.com"),
        )

        result = config._transform_single_vertex_batch_output_to_openai(
            vertex_output=vertex_output,
            vertex_gemini_config=_RaisingGeminiConfig(),
            logging_obj=MagicMock(),
            mock_httpx_response=mock_response,
        )

        assert result["response"] is None
        assert result["error"] is not None
        assert result["error"]["code"] == "transformation_error"
        assert "simulated transform failure" in result["error"]["message"]
        assert result["custom_id"] == "request-boom"

    def test_transform_vertex_batch_output_legacy_labels_only_sanitized(self, config):
        """Older LiteLLM batches only stored litellm_custom_id (sanitized); read path still works."""
        vertex_output = {
            "status": "",
            "processed_time": "2024-11-01T18:13:16.826+00:00",
            "request": {
                "contents": [{"role": "user", "parts": [{"text": "Hello world!"}]}],
                "labels": {"litellm_custom_id": "myrequest-1"},
            },
            "response": {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Hello!"}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                    }
                ],
                "modelVersion": "gemini-2.0-flash-001@default",
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 20,
                    "totalTokenCount": 30,
                },
            },
        }

        content = json.dumps(vertex_output).encode("utf-8")
        transformed_content = config._try_transform_vertex_batch_output_to_openai(content)
        result = json.loads(transformed_content.decode("utf-8"))

        assert result["custom_id"] == "myrequest-1"

    def test_transform_multiple_vertex_batch_outputs(self, config):
        """Test transformation of multiple Vertex AI batch outputs (JSONL)"""
        vertex_outputs = [
            {
                "status": "",
                "processed_time": "2024-11-01T18:13:16.826+00:00",
                "request": {
                    "contents": [{"role": "user", "parts": [{"text": "First request"}]}],
                    "labels": {"litellm_custom_id": "request-1"},
                },
                "response": {
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": "First response"}],
                                "role": "model",
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "modelVersion": "gemini-2.0-flash-001@default",
                    "usageMetadata": {
                        "promptTokenCount": 5,
                        "candidatesTokenCount": 10,
                        "totalTokenCount": 15,
                    },
                },
            },
            {
                "status": "",
                "processed_time": "2024-11-01T18:13:17.826+00:00",
                "request": {
                    "contents": [{"role": "user", "parts": [{"text": "Second request"}]}],
                    "labels": {"litellm_custom_id": "request-2"},
                },
                "response": {
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": "Second response"}],
                                "role": "model",
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "modelVersion": "gemini-2.0-flash-001@default",
                    "usageMetadata": {
                        "promptTokenCount": 6,
                        "candidatesTokenCount": 11,
                        "totalTokenCount": 17,
                    },
                },
            },
        ]

        content = "\n".join(json.dumps(output) for output in vertex_outputs).encode("utf-8")
        transformed_content = config._try_transform_vertex_batch_output_to_openai(content)
        lines = transformed_content.decode("utf-8").strip().split("\n")

        assert len(lines) == 2

        for i, line in enumerate(lines):
            result = json.loads(line)
            assert "id" in result
            assert "response" in result
            assert result["response"]["status_code"] == 200
            assert result["custom_id"] == f"request-{i + 1}"
            body = result["response"]["body"]
            assert "choices" in body
            assert len(body["choices"]) > 0

    def test_transform_vertex_batch_output_with_first_line_prompt_feedback(self, config, monkeypatch):
        """Test that promptFeedback-only first lines are detected as Vertex batch output."""
        vertex_outputs = [
            {
                "status": "",
                "processed_time": "2024-11-01T18:13:16.826+00:00",
                "request": {"labels": {"litellm_custom_id": "blocked-request"}},
                "response": {
                    "promptFeedback": {"blockReason": "SAFETY"},
                    "modelVersion": "gemini-2.0-flash-001@default",
                },
            },
            {
                "status": "",
                "processed_time": "2024-11-01T18:13:17.826+00:00",
                "request": {"labels": {"litellm_custom_id": "request-2"}},
                "response": {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
            },
        ]

        def mock_transform_single(
            vertex_output,
            vertex_gemini_config,
            logging_obj,
            mock_httpx_response,
        ):
            return {"custom_id": vertex_output["request"]["labels"]["litellm_custom_id"]}

        monkeypatch.setattr(
            config,
            "_transform_single_vertex_batch_output_to_openai",
            mock_transform_single,
        )

        content = "\n".join(json.dumps(output) for output in vertex_outputs).encode("utf-8")
        transformed_content = config._try_transform_vertex_batch_output_to_openai(content)
        results = [json.loads(line) for line in transformed_content.decode("utf-8").split("\n")]

        assert [result["custom_id"] for result in results] == [
            "blocked-request",
            "request-2",
        ]

    def test_batch_detection_requires_candidates_or_non_empty_status(self, config):
        """Test that JSONL with a blank status but no candidates is returned as-is."""
        non_batch_output = {
            "status": "",
            "processed_time": "2024-11-01T18:13:16.826+00:00",
            "request": {"metadata": "not a Vertex batch request"},
            "response": {"metadata": "not a Gemini response"},
        }

        content = json.dumps(non_batch_output).encode("utf-8")
        transformed_content = config._try_transform_vertex_batch_output_to_openai(content)

        assert transformed_content == content

    def test_reuses_batch_transform_helpers_per_jsonl_file(self, config, monkeypatch):
        """Test that heavy helper objects are reused while transforming a JSONL file."""
        vertex_outputs = [
            {
                "status": "",
                "processed_time": "2024-11-01T18:13:16.826+00:00",
                "request": {"labels": {"litellm_custom_id": f"request-{i}"}},
                "response": {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
            }
            for i in range(2)
        ]
        helper_ids = []

        def mock_transform_single(
            vertex_output,
            vertex_gemini_config,
            logging_obj,
            mock_httpx_response,
        ):
            helper_ids.append(
                (
                    id(vertex_gemini_config),
                    id(logging_obj),
                    id(mock_httpx_response),
                )
            )
            return {"custom_id": vertex_output["request"]["labels"]["litellm_custom_id"]}

        monkeypatch.setattr(
            config,
            "_transform_single_vertex_batch_output_to_openai",
            mock_transform_single,
        )

        content = "\n".join(json.dumps(output) for output in vertex_outputs).encode("utf-8")
        transformed_content = config._try_transform_vertex_batch_output_to_openai(content)

        assert len(transformed_content.decode("utf-8").strip().split("\n")) == 2
        assert len(set(helper_ids)) == 1

    def test_non_batch_output_passthrough(self, config):
        """Test that non-batch output is returned as-is"""
        regular_content = b"This is just a regular file content"
        transformed_content = config._try_transform_vertex_batch_output_to_openai(regular_content)
        assert transformed_content == regular_content

    def test_invalid_json_passthrough(self, config):
        """Test that invalid JSON is returned as-is"""
        invalid_content = b'{"invalid": json content}'
        transformed_content = config._try_transform_vertex_batch_output_to_openai(invalid_content)
        assert transformed_content == invalid_content

    def test_binary_content_passthrough(self, config):
        """A binary file (PDF/video) whose first bytes are not valid UTF-8 must be
        returned unchanged. The row-by-row transform only engages for a JSONL
        batch output and must never line-parse or corrupt binary content."""
        binary = b"%PDF-1.4\n%\xc4\xe5\xf2\xe5\xeb\xa7\n" + b"\x00\x01\x02\xff\xfe" * 64
        assert config._try_transform_vertex_batch_output_to_openai(binary) == binary


class TestTryTransformDoesNotMutateCallerLoggingObj:
    """Regression tests: _try_transform_vertex_batch_output_to_openai must not mutate
    the caller's logging_obj (model, start_time, optional_params)."""

    def _make_vertex_batch_line(self) -> bytes:
        return json.dumps(
            {
                "status": "",
                "processed_time": "2024-11-01T18:13:16.826+00:00",
                "request": {
                    "contents": [{"role": "user", "parts": [{"text": "Hello world!"}]}],
                    "labels": {"litellm_custom_id": "request-1"},
                },
                "response": {
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": "Hi!"}],
                                "role": "model",
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "modelVersion": "gemini-2.0-flash-001@default",
                    "usageMetadata": {
                        "promptTokenCount": 5,
                        "candidatesTokenCount": 3,
                        "totalTokenCount": 8,
                    },
                },
            }
        ).encode("utf-8")

    def test_should_not_overwrite_model_on_caller_logging_obj(self, config):
        sentinel_model = "original-caller-model"
        logging_obj = MagicMock()
        logging_obj.model = sentinel_model
        logging_obj.optional_params = {"temperature": 0.9}

        config._try_transform_vertex_batch_output_to_openai(
            content=self._make_vertex_batch_line(),
            logging_obj=logging_obj,
        )

        assert logging_obj.model == sentinel_model, (
            "logging_obj.model was mutated by _try_transform_vertex_batch_output_to_openai"
        )

    def test_should_not_overwrite_start_time_on_caller_logging_obj(self, config):
        sentinel_start = 1234567890.0
        logging_obj = MagicMock()
        logging_obj.start_time = sentinel_start
        logging_obj.optional_params = {}

        config._try_transform_vertex_batch_output_to_openai(
            content=self._make_vertex_batch_line(),
            logging_obj=logging_obj,
        )

        assert logging_obj.start_time == sentinel_start, (
            "logging_obj.start_time was mutated by _try_transform_vertex_batch_output_to_openai"
        )

    def test_should_not_overwrite_optional_params_on_caller_logging_obj(self, config):
        sentinel_params = {"temperature": 0.5, "top_p": 0.9}
        logging_obj = MagicMock()
        logging_obj.optional_params = sentinel_params

        config._try_transform_vertex_batch_output_to_openai(
            content=self._make_vertex_batch_line(),
            logging_obj=logging_obj,
        )

        assert logging_obj.optional_params is sentinel_params, (
            "logging_obj.optional_params was replaced by _try_transform_vertex_batch_output_to_openai"
        )
        assert logging_obj.optional_params == {
            "temperature": 0.5,
            "top_p": 0.9,
        }, "logging_obj.optional_params contents were mutated"

    def test_should_still_transform_content_correctly(self, config):
        logging_obj = MagicMock()
        logging_obj.model = "original-model"
        logging_obj.start_time = 9999.0
        logging_obj.optional_params = {"max_tokens": 100}

        result = config._try_transform_vertex_batch_output_to_openai(
            content=self._make_vertex_batch_line(),
            logging_obj=logging_obj,
        )

        # Transformation should still succeed
        transformed = json.loads(result.decode("utf-8"))
        assert transformed["custom_id"] == "request-1"
        assert transformed["response"]["status_code"] == 200


def _wrap_entries(openai_jsonl_content):
    """Vertex rows for a list of OpenAI batch entries, built via the live
    single-entry transform that the streaming upload path uses."""
    cfg = VertexAIFilesConfig()
    return [
        row
        for entry in openai_jsonl_content
        for row in _openai_batch_jsonl_entry_to_vertex_line(entry, cfg._map_openai_to_vertex_params).rows
    ]


def _reads_as_number_boolean_or_date(value: str) -> bool:
    with contextlib.suppress(ValueError):
        float(value)
        return True
    with contextlib.suppress(ValueError):
        date.fromisoformat(value)
        return True
    return value.lower() in ("true", "false")


def _chat_batch_entry(custom_id: str | None) -> dict[str, object]:
    entry: Final = {
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "Reply with ok"}]},
    }
    return entry if custom_id is None else {"custom_id": custom_id, **entry}


class TestVertexBatchCustomIdLabels:
    """Test custom_id handling in batch transformations"""

    def test_custom_id_added_to_labels_in_vertex_request(self):
        """Test that custom_id from OpenAI format is added as a label in Vertex AI format"""

        openai_jsonl_content = [
            {
                "custom_id": "request-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gemini-1.5-flash-001",
                    "messages": [{"role": "user", "content": "What is 2+2?"}],
                    "max_tokens": 10,
                },
            }
        ]

        vertex_jsonl_content = _wrap_entries(openai_jsonl_content)

        assert len(vertex_jsonl_content) == 1
        vertex_request = vertex_jsonl_content[0]

        # Verify labels were added
        assert "labels" in vertex_request["request"]
        assert "litellm_custom_id" in vertex_request["request"]["labels"]
        assert vertex_request["request"]["labels"]["litellm_custom_id"] == "id-request-1"
        raw_label = vertex_request["request"]["labels"]["litellm_custom_id_raw"]
        assert raw_label != "request-1"
        assert _sanitize_gcp_label_value(raw_label) == raw_label

    def test_long_custom_id_round_trips_across_raw_label_chunks(self):
        """Test that long custom_ids are not truncated in raw labels."""
        custom_id_a = "shared-prefix-that-is-longer-than-thirty-six-bytes-A"
        custom_id_b = "shared-prefix-that-is-longer-than-thirty-six-bytes-B"

        openai_jsonl_content = [
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gemini-1.5-flash-001",
                    "messages": [{"role": "user", "content": "Question"}],
                },
            }
            for custom_id in (custom_id_a, custom_id_b)
        ]

        vertex_jsonl_content = _wrap_entries(openai_jsonl_content)
        labels_a = vertex_jsonl_content[0]["request"]["labels"]
        labels_b = vertex_jsonl_content[1]["request"]["labels"]

        assert "litellm_custom_id_raw_1" in labels_a
        assert "litellm_custom_id_raw_1" in labels_b
        assert labels_a["litellm_custom_id_raw"] == labels_b["litellm_custom_id_raw"]
        assert labels_a["litellm_custom_id_raw_1"] != labels_b["litellm_custom_id_raw_1"]
        assert _get_litellm_batch_custom_id_from_labels(labels_a) == custom_id_a
        assert _get_litellm_batch_custom_id_from_labels(labels_b) == custom_id_b

    @pytest.mark.parametrize("custom_id", ["1", "-7", "1e5", "true", "2026-01-31", "MyRequest-1"])
    def test_no_label_value_reads_as_a_number_boolean_or_date(self, custom_id):
        labels: Final = _wrap_entries([_chat_batch_entry(custom_id)])[0]["request"]["labels"]

        assert not any(_reads_as_number_boolean_or_date(value) for value in labels.values())
        assert _get_litellm_batch_custom_id_from_labels(labels) == custom_id

    def test_raw_label_litellm_did_not_encode_comes_back_unchanged(self):
        labels: Final = {"litellm_custom_id_raw": "set-by-hand", "litellm_custom_id": "id-other"}

        assert _get_litellm_batch_custom_id_from_labels(labels) == "set-by-hand"

    def test_readable_label_vertex_typed_as_a_number_still_names_a_row_written_without_raw_labels(self):
        assert _get_litellm_batch_custom_id_from_labels({"litellm_custom_id": 7}) == "7"

    def test_custom_ids_survive_the_nulls_vertex_adds_for_label_keys_other_rows_set(self):
        long_custom_id: Final = "request-with-a-long-custom-id-that-needs-a-second-label-0001"
        vertex_rows: Final = _wrap_entries(
            [_chat_batch_entry(long_custom_id), _chat_batch_entry("req-b"), _chat_batch_entry(None)]
        )
        label_keys: Final = frozenset().union(*(row["request"].get("labels", {}) for row in vertex_rows))
        vertex_output: Final = b"\n".join(
            json.dumps(
                {
                    "status": "",
                    "processed_time": "2026-10-31T07:44:12.000+00:00",
                    "request": {
                        **row["request"],
                        "labels": {key: row["request"].get("labels", {}).get(key) for key in label_keys},
                    },
                    "response": {
                        "candidates": [
                            {"content": {"parts": [{"text": "ok"}], "role": "model"}, "finishReason": "STOP"}
                        ],
                        "modelVersion": "gemini-2.5-flash",
                        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6},
                    },
                }
            ).encode("utf-8")
            for row in vertex_rows
        )

        openai_output: Final = VertexAIFilesConfig()._try_transform_vertex_batch_output_to_openai(vertex_output)

        assert [json.loads(line)["custom_id"] for line in openai_output.splitlines()] == [
            long_custom_id,
            "req-b",
            "unknown",
        ]

    def test_multiple_requests_each_get_their_own_label(self):
        """Test that multiple requests each get their own custom_id label"""

        openai_jsonl_content = [
            {
                "custom_id": f"request-{i + 1}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gemini-1.5-flash-001",
                    "messages": [{"role": "user", "content": f"Question {i + 1}"}],
                },
            }
            for i in range(3)
        ]

        vertex_jsonl_content = _wrap_entries(openai_jsonl_content)

        assert len(vertex_jsonl_content) == 3

        for i, vertex_request in enumerate(vertex_jsonl_content):
            expected_custom_id = f"request-{i + 1}"
            assert vertex_request["request"]["labels"]["litellm_custom_id"] == f"id-{expected_custom_id}"
            raw_label = vertex_request["request"]["labels"]["litellm_custom_id_raw"]
            assert raw_label != expected_custom_id
            assert _sanitize_gcp_label_value(raw_label) == raw_label

    def test_request_without_custom_id_has_no_label(self):
        """Test that requests without custom_id don't get a label"""

        openai_jsonl_content = [
            {
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gemini-1.5-flash-001",
                    "messages": [{"role": "user", "content": "Question"}],
                },
            }
        ]

        vertex_jsonl_content = _wrap_entries(openai_jsonl_content)

        # Should not have labels if no custom_id was provided
        assert "labels" not in vertex_jsonl_content[0]["request"]

    def test_end_to_end_custom_id_round_trip(self):
        """
        Test the full round trip: OpenAI format -> Vertex AI format -> Vertex AI output -> OpenAI output
        Verify that custom_id is preserved through the entire flow.
        """
        config = VertexAIFilesConfig()

        # Step 1: Transform OpenAI input to Vertex AI format (mixed case exercises raw label)
        openai_input = [
            {
                "custom_id": "MyRequest-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gemini-1.5-flash-001",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            }
        ]

        vertex_input = _wrap_entries(openai_input)

        # Verify both labels are GCP-safe and encoded raw preserves round-trip.
        assert vertex_input[0]["request"]["labels"]["litellm_custom_id"] == "id-myrequest-1"
        raw_label = vertex_input[0]["request"]["labels"]["litellm_custom_id_raw"]
        assert raw_label != "MyRequest-1"
        assert _sanitize_gcp_label_value(raw_label) == raw_label

        # Step 2: Simulate Vertex AI batch output (with the label echoed back)
        vertex_output = {
            "status": "",
            "processed_time": "2024-11-01T18:13:16.826+00:00",
            "request": vertex_input[0]["request"],
            "response": {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Hi there!"}], "role": "model"},
                        "finishReason": "STOP",
                    }
                ],
                "modelVersion": "gemini-2.0-flash-001@default",
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 10,
                    "totalTokenCount": 15,
                },
            },
        }

        # Step 3: Transform Vertex AI output back to OpenAI format
        content = json.dumps(vertex_output).encode("utf-8")
        transformed_content = config._try_transform_vertex_batch_output_to_openai(content)
        openai_output = json.loads(transformed_content.decode("utf-8"))

        # Step 4: Verify custom_id was preserved (original casing, not sanitized label)
        assert openai_output["custom_id"] == "MyRequest-1"
        assert openai_output["response"]["status_code"] == 200

    def test_custom_id_label_sanitization(self):
        """Test that custom_id values are sanitized to meet GCP label constraints"""

        # Test sanitization function
        assert _sanitize_gcp_label_value("MyRequest-1") == "myrequest-1"
        assert _sanitize_gcp_label_value("Request.With.Dots") == "request_with_dots"
        assert _sanitize_gcp_label_value("Request With Spaces") == "request_with_spaces"
        assert _sanitize_gcp_label_value("Request@#$%Special") == "request____special"

        # Test max length (63 chars)
        long_id = "a" * 100
        assert len(_sanitize_gcp_label_value(long_id)) == 63

        # Test in actual transformation
        openai_input = [
            {
                "custom_id": "MyRequest-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gemini-1.5-flash-001",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            }
        ]

        vertex_input = _wrap_entries(openai_input)

        # Verify both labels are safe for GCP labels.
        assert vertex_input[0]["request"]["labels"]["litellm_custom_id"] == "id-myrequest-1"
        raw_label = vertex_input[0]["request"]["labels"]["litellm_custom_id_raw"]
        assert raw_label != "MyRequest-1"
        assert _sanitize_gcp_label_value(raw_label) == raw_label


class TestConfiguredBucketNameResolution:
    def test_should_resolve_new_gcs_bucket_name_key(self, config, monkeypatch):
        monkeypatch.delenv("GCS_BUCKET_NAME", raising=False)
        assert config._get_configured_bucket_name({"gcs_bucket_name": "my-new-bucket"}) == "my-new-bucket"

    def test_should_resolve_legacy_bucket_name_key(self, config, monkeypatch):
        monkeypatch.delenv("GCS_BUCKET_NAME", raising=False)
        assert config._get_configured_bucket_name({"bucket_name": "my-legacy-bucket"}) == "my-legacy-bucket"

    def test_should_prefer_new_key_over_legacy(self, config, monkeypatch):
        monkeypatch.delenv("GCS_BUCKET_NAME", raising=False)
        assert config._get_configured_bucket_name({"gcs_bucket_name": "new", "bucket_name": "legacy"}) == "new"

    def test_should_fall_back_to_env(self, config, monkeypatch):
        monkeypatch.delenv("GCS_BATCH_BUCKET_NAME", raising=False)
        monkeypatch.setenv("GCS_BUCKET_NAME", "env-bucket")
        assert config._get_configured_bucket_name({}) == "env-bucket"

    def test_should_prefer_batch_env_over_logging_env(self, config, monkeypatch):
        monkeypatch.setenv("GCS_BATCH_BUCKET_NAME", "batch-bucket")
        monkeypatch.setenv("GCS_BUCKET_NAME", "logging-bucket")
        assert config._get_configured_bucket_name({}) == "batch-bucket"

    def test_should_prefer_litellm_params_over_batch_env(self, config, monkeypatch):
        monkeypatch.setenv("GCS_BATCH_BUCKET_NAME", "batch-bucket")
        assert config._get_configured_bucket_name({"gcs_bucket_name": "per-model-bucket"}) == "per-model-bucket"

    def test_should_raise_when_no_bucket_anywhere(self, config, monkeypatch):
        monkeypatch.delenv("GCS_BATCH_BUCKET_NAME", raising=False)
        monkeypatch.delenv("GCS_BUCKET_NAME", raising=False)
        with pytest.raises(ValueError, match="GCS bucket_name is required"):
            config._get_configured_bucket_name({})

    def test_legacy_kwarg_survives_get_litellm_params(self):
        from litellm.litellm_core_utils.get_litellm_params import (
            OPTIONAL_KWARGS_KEYS,
            get_litellm_params,
        )

        assert "bucket_name" in OPTIONAL_KWARGS_KEYS
        params = get_litellm_params(bucket_name="my-legacy-bucket")
        assert params.get("bucket_name") == "my-legacy-bucket"


def _embeddings_entry(**overrides):
    entry = {
        "custom_id": "request-1",
        "method": "POST",
        "url": "/v1/embeddings",
        "body": {"model": "gemini-embedding-2", "input": "hello world"},
    }
    entry.update(overrides)
    return entry


def _clip_entry(custom_id: str, video_metadata: Mapping[str, object], **body: object) -> dict[str, object]:
    clip: Final = {
        "type": "file",
        "file": {"file_id": "gs://my-bucket/clip.mp4", "video_metadata": dict(video_metadata)},
    }
    return _embeddings_entry(custom_id=custom_id, body={"model": "gemini-embedding-2", "input": [clip], **body})


class TestVertexEmbeddingsBatchInputTranslation:
    """
    /v1/embeddings batch lines must be translated to Vertex's Gemini Embedding batch
    shape, not the generateContent shape.

    Ref: https://cloud.google.com/vertex-ai/generative-ai/docs/embeddings/batch-prediction-genai-embeddings
    """

    def test_should_emit_embed_content_request_shape(self):
        (row,) = _wrap_entries([_embeddings_entry()])

        assert row["request"] == {"content": {"parts": [{"text": "hello world"}]}}
        assert "contents" not in row["request"]
        assert "labels" not in row["request"]

    def test_should_round_trip_custom_id_through_top_level_key(self):
        (row,) = _wrap_entries([_embeddings_entry(custom_id="MyRequest-1")])

        assert row["key"] == "MyRequest-1#0/1"

    def test_should_omit_key_when_no_custom_id(self):
        entry = _embeddings_entry()
        del entry["custom_id"]

        (row,) = _wrap_entries([entry])

        assert "key" not in row

    def test_should_map_openai_params_into_the_embed_content_request(self):
        """
        The docs put these in an `embed_content_config` sibling of `request`, but Vertex
        rejects that key and fails the whole job, so they belong inside the request.
        """
        (row,) = _wrap_entries(
            [
                _embeddings_entry(
                    body={
                        "model": "gemini-embedding-001",
                        "input": "hello world",
                        "dimensions": 768,
                        "task_type": "RETRIEVAL_DOCUMENT",
                        "title": "some_title",
                    }
                )
            ]
        )

        assert row == {
            "key": "request-1#0/1",
            "request": {
                "content": {"parts": [{"text": "hello world"}]},
                "output_dimensionality": 768,
                "task_type": "RETRIEVAL_DOCUMENT",
                "title": "some_title",
            },
        }

    def test_should_nest_embed_content_config_params_inside_the_request(self) -> None:
        (row,) = _wrap_entries(
            [
                _embeddings_entry(
                    body={
                        "model": "gemini-embedding-2",
                        "input": "hello world",
                        "dimensions": 768,
                        "document_ocr": True,
                        "audio_track_extraction": True,
                        "auto_truncate": False,
                    }
                )
            ]
        )

        assert row == {
            "key": "request-1#0/1",
            "request": {
                "content": {"parts": [{"text": "hello world"}]},
                "output_dimensionality": 768,
                "embed_content_config": {
                    "document_ocr": True,
                    "audio_track_extraction": True,
                    "auto_truncate": False,
                },
            },
        }

    def test_should_omit_config_fields_when_no_params_given(self):
        (row,) = _wrap_entries([_embeddings_entry()])

        assert set(row["request"]) == {"content"}

    def test_should_translate_a_file_block_with_video_metadata(self) -> None:
        (row,) = _wrap_entries(
            [
                _embeddings_entry(
                    body={
                        "model": "gemini-embedding-2",
                        "input": [
                            {
                                "type": "file",
                                "file": {
                                    "file_id": "gs://my-bucket/clip.mp4",
                                    "video_metadata": {"start_offset": "3s", "end_offset": "6s"},
                                },
                            }
                        ],
                    }
                )
            ]
        )

        assert row["request"]["content"]["parts"] == [
            {
                "file_data": {"mime_type": "video/mp4", "file_uri": "gs://my-bucket/clip.mp4"},
                "video_metadata": {"startOffset": "3s", "endOffset": "6s"},
            }
        ]

    def test_should_refuse_the_upload_naming_the_line_whose_window_samples_no_frames(
        self, config: VertexAIFilesConfig
    ) -> None:
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        entries: Final = (
            _clip_entry("request-1", {"start_offset": "0s", "end_offset": "10s"}),
            _clip_entry("request-2", {"fps": 0.2, "start_offset": "0s", "end_offset": "1s"}),
        )
        with pytest.raises(VertexAIError, match=r"line 2 .*\(1s\) at 0\.2 fps rounds to 0 frames") as exc_info:
            _uploaded_rows(config, {"gcs_bucket_name": "my-bucket", "model": "vertex_ai/gemini-embedding-2"}, entries)
        assert exc_info.value.status_code == 400

    @pytest.mark.parametrize(
        "extraction",
        [
            {"audio_track_extraction": True},
            {"extra_body": {"embedContentConfig": {"audioTrackExtraction": True}}},
        ],
    )
    def test_should_keep_a_window_with_no_frames_when_the_row_carries_audio_track_extraction(
        self, extraction: Mapping[str, object]
    ) -> None:
        (row,) = _wrap_entries(
            [_clip_entry("request-1", {"fps": 0.2, "start_offset": "0s", "end_offset": "2s"}, **extraction)]
        )

        assert row["request"]["embed_content_config"] == {"audio_track_extraction": True}
        assert row["request"]["content"]["parts"][0]["video_metadata"] == {
            "fps": 0.2,
            "startOffset": "0s",
            "endOffset": "2s",
        }

    @pytest.mark.parametrize(
        "extra_body",
        [
            {"embed_content_config": {"audio_track_extraction": True}},
            {"embedContentConfig": {"audio_track_extraction": True}},
        ],
    )
    def test_should_refuse_a_window_with_no_frames_when_the_row_drops_audio_track_extraction(
        self, config: VertexAIFilesConfig, extra_body: Mapping[str, object]
    ) -> None:
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        entry: Final = _clip_entry(
            "request-1", {"fps": 0.2, "start_offset": "0s", "end_offset": "2s"}, extra_body=extra_body
        )
        with pytest.raises(VertexAIError, match=r"line 1 .*\(2s\) at 0\.2 fps rounds to 0 frames") as exc_info:
            _uploaded_rows(config, {"gcs_bucket_name": "my-bucket", "model": "vertex_ai/gemini-embedding-2"}, (entry,))
        assert exc_info.value.status_code == 400

    def test_should_translate_multimodal_gcs_input(self):
        (row,) = _wrap_entries(
            [
                _embeddings_entry(
                    body={
                        "model": "gemini-embedding-2",
                        "input": "gs://cloud-samples-data/generative-ai/image/benchmark.jpeg",
                    }
                )
            ]
        )

        assert row["request"]["content"]["parts"] == [
            {
                "file_data": {
                    "mime_type": "image/jpeg",
                    "file_uri": "gs://cloud-samples-data/generative-ai/image/benchmark.jpeg",
                }
            }
        ]

    @pytest.mark.parametrize("url", ["/v1/embeddings", "v1/embeddings", "/v1/embeddings/"])
    def test_should_detect_embeddings_route_variants(self, url):
        (row,) = _wrap_entries([_embeddings_entry(url=url)])

        assert "content" in row["request"]

    def test_should_raise_when_input_missing(self):
        with pytest.raises(ValueError, match="`input` is required"):
            _wrap_entries([_embeddings_entry(body={"model": "gemini-embedding-2"})])

    def test_should_raise_when_input_empty(self):
        with pytest.raises(ValueError, match="must not be empty"):
            _wrap_entries([_embeddings_entry(body={"model": "gemini-embedding-2", "input": []})])

    def test_should_fan_an_input_array_out_into_one_row_per_element(self):
        """
        An `EmbedContentRequest` returns exactly one vector, so an OpenAI entry asking
        for several embeddings needs several Vertex rows.
        """
        rows = _wrap_entries(
            [
                _embeddings_entry(
                    body={
                        "model": "gemini-embedding-001",
                        "input": ["first", "second"],
                        "dimensions": 768,
                    }
                )
            ]
        )

        assert rows == [
            {
                "key": "request-1#0/2",
                "request": {
                    "content": {"parts": [{"text": "first"}]},
                    "output_dimensionality": 768,
                },
            },
            {
                "key": "request-1#1/2",
                "request": {
                    "content": {"parts": [{"text": "second"}]},
                    "output_dimensionality": 768,
                },
            },
        ]

    def test_should_tag_a_single_element_array_like_a_plain_input(self):
        (row,) = _wrap_entries([_embeddings_entry(body={"model": "gemini-embedding-2", "input": ["only one"]})])

        assert row["key"] == "request-1#0/1"

    def test_should_encode_a_custom_id_that_looks_like_a_fan_out_tag(self):
        """A customer custom_id ending in `#<i>/<n>` must not read back as fan-out metadata."""
        (row,) = _wrap_entries(
            [
                _embeddings_entry(
                    custom_id="request-1#0/2",
                    body={"model": "gemini-embedding-2", "input": "hello world"},
                )
            ]
        )

        assert row["key"] == "request-1%230%2F2#0/1"

    def test_should_combine_a_nested_input_into_one_multipart_row(self):
        """Nested arrays are the combined-embedding shape, as on the online path."""
        (row,) = _wrap_entries(
            [
                _embeddings_entry(
                    body={
                        "model": "gemini-embedding-2",
                        "input": [
                            [
                                "a caption",
                                "gs://cloud-samples-data/generative-ai/image/benchmark.jpeg",
                            ]
                        ],
                    }
                )
            ]
        )

        assert row["key"] == "request-1#0/1"
        assert row["request"]["content"]["parts"] == [
            {"text": "a caption"},
            {
                "file_data": {
                    "mime_type": "image/jpeg",
                    "file_uri": "gs://cloud-samples-data/generative-ai/image/benchmark.jpeg",
                }
            },
        ]

    def test_should_keep_chat_completions_lines_on_generate_content_path(self):
        (row,) = _wrap_entries(
            [
                {
                    "custom_id": "request-1",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "gemini-2.0-flash-001",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                }
            ]
        )

        assert row["request"]["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]
        assert row["request"]["labels"]["litellm_custom_id"] == "id-request-1"
        assert "key" not in row

    def test_should_keep_lines_without_a_url_on_generate_content_path(self):
        """`url` is optional on a batch line, and chat is the shape LiteLLM has always assumed."""
        (row,) = _wrap_entries(
            [
                {
                    "custom_id": "request-1",
                    "body": {
                        "model": "gemini-2.0-flash-001",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                }
            ]
        )

        assert row["request"]["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]

    def test_should_translate_each_line_by_its_own_url(self):
        chat_row, embeddings_row = _wrap_entries(
            [
                {
                    "custom_id": "chat-1",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "gemini-2.0-flash-001",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                },
                _embeddings_entry(custom_id="embed-1"),
            ]
        )

        assert "contents" in chat_row["request"]
        assert "content" in embeddings_row["request"]


def _responses_entry(
    body: Mapping[str, object] | None = None,
    custom_id: str = "resp-1",
    url: str = "/v1/responses",
) -> dict[str, object]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": url,
        "body": body
        if body is not None
        else {"model": "gemini-2.5-flash", "input": "What was the top headline in world news yesterday?"},
    }


class TestVertexResponsesBatchInputTranslation:
    """
    /v1/responses batch lines carry `input`, not `messages`, so they go through the
    Responses-to-Chat bridge before the Gemini translation instead of uploading as an
    empty text part.
    """

    def test_string_input_becomes_the_user_prompt(self):
        (row,) = _wrap_entries([_responses_entry()])

        assert row["request"]["contents"] == [
            {"role": "user", "parts": [{"text": "What was the top headline in world news yesterday?"}]}
        ]
        assert row["request"]["labels"]["litellm_custom_id"] == "id-resp-1"

    def test_instructions_and_input_items_map_like_real_time(self):
        (row,) = _wrap_entries(
            [
                _responses_entry(
                    body={
                        "model": "gemini-2.5-flash",
                        "instructions": "be terse",
                        "input": [
                            {"role": "user", "content": "what is 2+2?"},
                            {"role": "assistant", "content": "4"},
                            {"role": "user", "content": "and 3+3?"},
                        ],
                        "max_output_tokens": 32,
                        "temperature": 0.2,
                    }
                )
            ]
        )

        request = row["request"]
        assert request["system_instruction"] == {"parts": [{"text": "be terse"}]}
        assert [content["role"] for content in request["contents"]] == ["user", "model", "user"]
        assert request["contents"][-1]["parts"] == [{"text": "and 3+3?"}]
        assert request["generationConfig"]["max_output_tokens"] == 32
        assert request["generationConfig"]["temperature"] == 0.2

    def test_web_search_tool_keeps_the_prompt(self):
        (row,) = _wrap_entries(
            [
                _responses_entry(
                    body={
                        "model": "gemini-2.5-flash",
                        "input": "What was the top headline in world news yesterday?",
                        "tools": [{"type": "web_search"}],
                    }
                )
            ]
        )

        assert row["request"]["contents"] == [
            {"role": "user", "parts": [{"text": "What was the top headline in world news yesterday?"}]}
        ]
        assert row["request"]["tools"]

    def test_sdk_optional_keys_are_not_required_like_real_time(self):
        (row,) = _wrap_entries(
            [
                _responses_entry(
                    body={
                        "model": "gemini-2.5-flash",
                        "input": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "input_text", "text": "Weather in the pictured city?"},
                                    {"type": "input_image", "image_url": "https://example.com/paris.png"},
                                ],
                            }
                        ],
                        "tools": [
                            {
                                "type": "function",
                                "name": "get_weather",
                                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                            }
                        ],
                    }
                )
            ]
        )

        request = row["request"]
        assert request["contents"][0]["parts"] == [
            {"text": "Weather in the pictured city?"},
            {"file_data": {"mime_type": "image/png", "file_uri": "https://example.com/paris.png"}},
        ]
        assert request["tools"][0]["function_declarations"][0]["name"] == "get_weather"

    @pytest.mark.parametrize(
        "url",
        ["/v1/responses", "/v1/responses/", "/v1/responses?beta=1", "responses", "https://api.openai.com/v1/responses"],
    )
    def test_route_spellings_are_all_responses(self, url):
        (row,) = _wrap_entries([_responses_entry(url=url)])

        assert row["request"]["contents"][0]["parts"] == [
            {"text": "What was the top headline in world news yesterday?"}
        ]

    def test_missing_input_fails_the_upload(self):
        with pytest.raises(ValueError, match="missing required `input` field"):
            _wrap_entries([_responses_entry(body={"model": "gemini-2.5-flash"})])

    @pytest.mark.parametrize(
        "entry",
        [
            _responses_entry(
                body={
                    "model": "gemini-2.5-flash",
                    "input": [{"role": "developer", "content": "be terse"}, {"role": "user", "content": "ping"}],
                }
            ),
            {
                "custom_id": "chat-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gemini-2.5-flash",
                    "messages": [{"role": "developer", "content": "be terse"}, {"role": "user", "content": "ping"}],
                },
            },
        ],
        ids=["responses", "chat"],
    )
    def test_developer_role_becomes_the_system_instruction_like_real_time(self, entry):
        (row,) = _wrap_entries([entry])

        request = row["request"]
        assert request["system_instruction"] == {"parts": [{"text": "be terse"}]}
        assert request["contents"] == [{"role": "user", "parts": [{"text": "ping"}]}]


_PRIORITY_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "level": {"type": "integer", "enum": [1, 2, 5]},
        "mode": {"type": "string", "enum": ["fast", "slow"]},
    },
}


class TestVertexBatchIntegerEnums:
    """
    Vertex batch reads each row's string enum values back as numbers and then fails the
    row, so batch rows drop integer enums on every model, as before Gemini 3 sent them.
    """

    @pytest.mark.parametrize("model", ["gemini-3.8-flash", "vertex-batch-alias"])
    def test_tool_rows_drop_integer_enums_and_keep_string_enums(self, model: str):
        (row,) = _wrap_entries(
            [
                {
                    "custom_id": "enum-1",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": model,
                        "messages": [{"role": "user", "content": "Set priority 3"}],
                        "tools": [
                            {"type": "function", "function": {"name": "set_priority", "parameters": _PRIORITY_SCHEMA}}
                        ],
                    },
                }
            ]
        )

        properties: Final = row["request"]["tools"][0]["function_declarations"][0]["parameters"]["properties"]
        assert "enum" not in properties["level"]
        assert properties["mode"]["enum"] == ["fast", "slow"]


_FLAT_TOOL_SCHEMA: Final = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


def _chat_entry_with_tool(custom_id: str, name: str, parameters: Mapping[str, object]) -> dict[str, object]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "gemini-2.5-flash",
            "messages": [{"role": "user", "content": "Look it up"}],
            "tools": [{"type": "function", "function": {"name": name, "parameters": parameters}}],
        },
    }


class TestVertexBatchToolParameters:
    @pytest.mark.parametrize(
        "root_schema",
        [
            {
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
            },
            {"type": ["object", "null"], "properties": {"a": {"type": "string"}}},
        ],
        ids=["anyof-root", "type-list-root"],
    )
    def test_rows_never_send_parameters_json_schema_since_vertex_batch_merges_keys_across_rows(
        self, root_schema: Mapping[str, object]
    ):
        rows: Final = _wrap_entries(
            [
                _chat_entry_with_tool("root-1", "lookup", root_schema),
                _chat_entry_with_tool("flat-1", "get_weather", _FLAT_TOOL_SCHEMA),
            ]
        )

        declarations: Final = [row["request"]["tools"][0]["function_declarations"][0] for row in rows]
        assert [
            (declaration["name"], "parameters" in declaration, "parametersJsonSchema" in declaration)
            for declaration in declarations
        ] == [("lookup", True, False), ("get_weather", True, False)]


class TestVertexEmbeddingsBatchOutputTranslation:
    """Vertex Gemini Embedding batch output rows must come back as OpenAI batch rows."""

    def _vertex_embeddings_output_row(self, **overrides):
        row = {
            "key": "request-1",
            "request": {"content": {"parts": [{"text": "hello world"}]}},
            "response": {
                "embedding": {"values": [-0.015, 0.024]},
                "usageMetadata": {"promptTokenCount": 2},
            },
        }
        row.update(overrides)
        return row

    def _transform(self, config, rows, url="https://example.com"):
        content = "\n".join(json.dumps(row) for row in rows).encode("utf-8")
        result = config.transform_file_content_response(
            raw_response=httpx.Response(
                status_code=200,
                content=content,
                headers={"content-type": "application/octet-stream"},
                request=httpx.Request("GET", url),
            ),
            logging_obj=MagicMock(),
            litellm_params={},
        )
        return [json.loads(line) for line in result.response.content.decode("utf-8").split("\n")]

    def test_should_transform_embeddings_output_to_openai_batch_row(self, config):
        (result,) = self._transform(config, [self._vertex_embeddings_output_row()])

        assert result["custom_id"] == "request-1"
        assert result["error"] is None
        assert result["response"]["status_code"] == 200
        body = result["response"]["body"]
        assert body["object"] == "list"
        assert body["data"] == [{"embedding": [-0.015, 0.024], "index": 0, "object": "embedding"}]
        assert body["usage"]["prompt_tokens"] == 2
        assert body["usage"]["total_tokens"] == 2

    def test_should_fall_back_to_documented_token_count_field(self, config):
        (result,) = self._transform(
            config,
            [
                self._vertex_embeddings_output_row(
                    response={
                        "embedding": {"values": [-0.015, 0.024]},
                        "tokenCount": "2",
                    }
                )
            ],
        )

        assert result["response"]["body"]["usage"]["prompt_tokens"] == 2

    def test_should_resolve_model_from_managed_gcs_object_path(self, config):
        object_path = urllib.parse.quote(
            "litellm-vertex-files/publishers/google/models/gemini-embedding-2/"
            "prediction-model-2026-07-29T05:55:52Z/predictions.jsonl",
            safe="",
        )
        url = f"https://storage.googleapis.com/storage/v1/b/my-bucket/o/{object_path}?alt=media"

        (result,) = self._transform(config, [self._vertex_embeddings_output_row()], url=url)

        assert result["response"]["body"]["model"] == "gemini-embedding-2"

    @pytest.mark.parametrize("custom_ids", [("1", "2"), ("007", "042"), ("1e5", "true")])
    def test_custom_ids_that_read_as_numbers_or_booleans_come_back_unchanged(self, config, custom_ids):
        rows: Final = _wrap_entries([_embeddings_entry(custom_id=custom_id) for custom_id in custom_ids])

        assert not any(_reads_as_number_boolean_or_date(row["key"]) for row in rows)
        results: Final = self._transform(
            config, [{**row, "status": "", "response": {"embedding": {"values": [0.1]}}} for row in rows]
        )
        assert [result["custom_id"] for result in results] == list(custom_ids)

    def test_should_surface_failed_embeddings_row_as_error(self, config):
        (result,) = self._transform(
            config,
            [self._vertex_embeddings_output_row(status="Failed to parse JSON into proto", response={})],
        )

        assert result["custom_id"] == "request-1"
        assert result["response"] is None
        assert result["error"]["code"] == "vertex_ai_error"
        assert "Failed to parse JSON into proto" in result["error"]["message"]

    def test_should_transform_every_row_of_a_multi_row_file(self, config):
        results = self._transform(
            config,
            [self._vertex_embeddings_output_row(key=f"request-{index}") for index in range(3)],
        )

        assert [result["custom_id"] for result in results] == [
            "request-0",
            "request-1",
            "request-2",
        ]

    def test_should_reassemble_a_fanned_out_input_array_into_one_row(self, config):
        """Vertex returns the rows of one entry in arbitrary order."""
        (result,) = self._transform(
            config,
            [
                self._vertex_embeddings_output_row(
                    key="request-1#1/2",
                    response={
                        "embedding": {"values": [0.3, 0.4]},
                        "usageMetadata": {"promptTokenCount": 5},
                    },
                ),
                self._vertex_embeddings_output_row(
                    key="request-1#0/2",
                    response={
                        "embedding": {"values": [0.1, 0.2]},
                        "usageMetadata": {"promptTokenCount": 3},
                    },
                ),
            ],
        )

        assert result["custom_id"] == "request-1"
        assert result["response"]["body"]["data"] == [
            {"embedding": [0.1, 0.2], "index": 0, "object": "embedding"},
            {"embedding": [0.3, 0.4], "index": 1, "object": "embedding"},
        ]
        assert result["response"]["body"]["usage"]["prompt_tokens"] == 8

    def test_should_keep_fanned_out_entries_apart_and_in_file_order(self, config):
        results = self._transform(
            config,
            [
                self._vertex_embeddings_output_row(key="request-2#0/2"),
                self._vertex_embeddings_output_row(key="request-1"),
                self._vertex_embeddings_output_row(key="request-2#1/2"),
            ],
        )

        assert [result["custom_id"] for result in results] == ["request-2", "request-1"]
        assert len(results[0]["response"]["body"]["data"]) == 2
        assert len(results[1]["response"]["body"]["data"]) == 1

    def test_should_not_merge_an_entry_whose_custom_id_looks_like_a_fan_out_tag(self, config):
        """`request-1#0/2` is a legal custom_id, and a distinct entry from `request-1`."""
        lookalike_row, plain_row = _wrap_entries(
            [
                _embeddings_entry(
                    custom_id="request-1#0/2",
                    body={"model": "gemini-embedding-2", "input": "lookalike"},
                ),
                _embeddings_entry(
                    custom_id="request-1",
                    body={"model": "gemini-embedding-2", "input": "plain"},
                ),
            ]
        )

        results = self._transform(
            config,
            [
                {**row, "status": "", "response": {"embedding": {"values": values}}}
                for row, values in ((lookalike_row, [0.1]), (plain_row, [0.2]))
            ],
        )

        assert [result["custom_id"] for result in results] == [
            "request-1#0/2",
            "request-1",
        ]
        assert [result["response"]["body"]["data"][0]["embedding"] for result in results] == [[0.1], [0.2]]

    def test_should_round_trip_a_fan_out_of_a_custom_id_holding_the_separator(self, config):
        rows = _wrap_entries(
            [
                _embeddings_entry(
                    custom_id="request#1/1",
                    body={
                        "model": "gemini-embedding-2",
                        "input": ["first", "second"],
                    },
                )
            ]
        )

        assert [row["key"] for row in rows] == [
            "request%231%2F1#0/2",
            "request%231%2F1#1/2",
        ]

        (result,) = self._transform(
            config,
            [
                {**row, "status": "", "response": {"embedding": {"values": values}}}
                for row, values in zip(reversed(rows), ([0.3], [0.1]))
            ],
        )

        assert result["custom_id"] == "request#1/1"
        assert [embedding["embedding"] for embedding in result["response"]["body"]["data"]] == [[0.1], [0.3]]

    def test_should_fail_the_whole_entry_when_one_of_its_rows_failed(self, config):
        """An OpenAI batch row is either a response or an error, never both."""
        (result,) = self._transform(
            config,
            [
                self._vertex_embeddings_output_row(key="request-1#0/2"),
                self._vertex_embeddings_output_row(key="request-1#1/2", status="Quota exceeded", response={}),
            ],
        )

        assert result["custom_id"] == "request-1"
        assert result["response"] is None
        assert result["error"]["message"] == "Quota exceeded"

    def test_should_fail_the_whole_entry_when_a_fanned_out_row_is_missing(self, config):
        """A partial `data` array would shift embeddings onto the wrong input positions."""
        (result,) = self._transform(
            config,
            [self._vertex_embeddings_output_row(key="request-1#1/2")],
        )

        assert result["custom_id"] == "request-1"
        assert result["response"] is None
        assert result["error"]["code"] == "vertex_ai_error"
        assert result["error"]["message"] == ("Vertex returned embeddings for input positions [1] of the 2 requested")

    def test_should_fail_the_whole_entry_when_a_fanned_out_row_is_duplicated(self, config):
        (result,) = self._transform(
            config,
            [
                self._vertex_embeddings_output_row(key="request-1#0/2"),
                self._vertex_embeddings_output_row(key="request-1#0/2"),
            ],
        )

        assert result["custom_id"] == "request-1"
        assert result["response"] is None
        assert result["error"]["code"] == "vertex_ai_error"
        assert result["error"]["message"] == (
            "Vertex returned embeddings for input positions [0, 0] of the 2 requested"
        )

    def test_should_end_to_end_round_trip_a_fanned_out_embeddings_batch(self, config):
        first_row, second_row = _wrap_entries(
            [
                _embeddings_entry(
                    custom_id="MyRequest-1",
                    body={
                        "model": "gemini-embedding-2",
                        "input": ["hello world", "goodbye world"],
                    },
                )
            ]
        )

        (result,) = self._transform(
            config,
            [
                {
                    **row,
                    "status": "",
                    "response": {"embedding": {"values": values}},
                }
                for row, values in ((second_row, [0.3]), (first_row, [0.1]))
            ],
        )

        assert result["custom_id"] == "MyRequest-1"
        assert [embedding["embedding"] for embedding in result["response"]["body"]["data"]] == [[0.1], [0.3]]

    def test_should_end_to_end_round_trip_openai_embeddings_batch(self, config):
        (vertex_row,) = _wrap_entries(
            [
                _embeddings_entry(
                    custom_id="MyRequest-1",
                    body={
                        "model": "gemini-embedding-2",
                        "input": "hello world",
                        "dimensions": 2,
                    },
                )
            ]
        )

        (result,) = self._transform(
            config,
            [
                {
                    **vertex_row,
                    "status": "",
                    "processed_time": "2026-07-29T05:55:52.379528Z",
                    "response": {
                        "embedding": {"values": [-0.015, 0.024]},
                        "usageMetadata": {"promptTokenCount": 2},
                    },
                }
            ],
        )

        assert result["custom_id"] == "MyRequest-1"
        assert result["response"]["body"]["data"][0]["embedding"] == [-0.015, 0.024]

    def test_should_leave_legacy_predict_embeddings_output_untouched(self, config):
        legacy_row = {
            "instance": {"content": "hello world"},
            "predictions": [
                {
                    "embeddings": {
                        "statistics": {"token_count": 2, "truncated": False},
                        "values": [0.2],
                    }
                }
            ],
            "status": "",
        }
        content = json.dumps(legacy_row).encode("utf-8")

        assert config._try_transform_vertex_batch_output_to_openai(content) == content


CLAUDE_DEPLOYMENT = {"gcs_bucket_name": "my-bucket", "model": "vertex_ai/claude-sonnet-4-6"}


def _claude_chat_entry(custom_id: str | None, content: str, **body: object) -> dict[str, object]:
    entry: Final[dict[str, object]] = {
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": content}], **body},
    }
    return entry if custom_id is None else {"custom_id": custom_id, **entry}


def _uploaded_rows(
    config: VertexAIFilesConfig, litellm_params: Mapping[str, object], entries: Sequence[Mapping[str, object]]
) -> list:
    upload: Final = config.transform_create_file_request(
        model="",
        create_file_data={
            "file": ("batch.jsonl", "\n".join(json.dumps(entry) for entry in entries).encode(), "application/jsonl"),
            "purpose": "batch",
        },
        optional_params={},
        litellm_params=dict(litellm_params),
    )
    match upload:
        case {"streaming_media_upload": {"body_stream": BaseFileUploadStream() as stream}}:
            return [json.loads(line) for line in b"".join(stream.iter_bytes()).splitlines()]
        case _:
            pytest.fail(f"expected a streamed upload, got {upload!r}")


def _claude_output_row(custom_id: str, text: str, content: object = None) -> dict[str, object]:
    return {
        "custom_id": custom_id,
        "status": "",
        "processed_time": "2026-10-28T20:37:47.634+00:00",
        "response": {
            "id": "msg_vrtx_01",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": text}] if content is None else content,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 5},
        },
    }


class TestVertexClaudeBatch:
    """Claude on Vertex batches only as `publishers/anthropic/models/<model>` with Anthropic Messages rows
    (https://github.com/BerriAI/litellm/issues/45671)"""

    @pytest.mark.parametrize("claude_model", ["claude-sonnet-4-6", "claude-haiku-4-5@20251001"])
    def test_claude_upload_creates_a_batch_job_for_the_anthropic_publisher_model(self, config, claude_model):
        from litellm.llms.vertex_ai.batches.transformation import VertexAIBatchTransformation

        url: Final = config.get_complete_file_url(
            api_base=None,
            api_key=None,
            model="",
            optional_params={},
            litellm_params={**CLAUDE_DEPLOYMENT, "model": f"vertex_ai/{claude_model}"},
            data={"file": ("batch.jsonl", json.dumps(_claude_chat_entry("r1", "hi")).encode()), "purpose": "batch"},
        )
        object_name: Final = parse_qs(urlparse(url).query)["name"][0]

        job: Final = VertexAIBatchTransformation.transform_openai_batch_request_to_vertex_ai_batch_request(
            {"input_file_id": f"gs://my-bucket/{object_name}"}, vertex_project="p", vertex_location="us-east5"
        )

        assert job["model"] == f"publishers/anthropic/models/{claude_model}", object_name

    def test_claude_body_model_without_deployment_is_filed_under_anthropic_publisher(self, config):
        object_name: Final = config._get_gcs_object_name_from_batch_jsonl([{"body": {"model": "claude-haiku-4-5"}}])
        assert object_name.startswith("litellm-vertex-files/publishers/anthropic/models/claude-haiku-4-5/")

    def test_publisher_path_model_is_not_nested_under_google(self, config):
        object_name: Final = config._get_gcs_object_name_from_batch_jsonl(
            [{"body": {}}], deployment_model="vertex_ai/publishers/anthropic/models/claude-sonnet-4-6"
        )
        assert object_name.startswith("litellm-vertex-files/publishers/anthropic/models/claude-sonnet-4-6/")

    def test_claude_rows_are_uploaded_in_anthropic_messages_shape(self, config):
        rows: Final = _uploaded_rows(
            config,
            CLAUDE_DEPLOYMENT,
            [_claude_chat_entry("request-1", "Hello!", max_tokens=50, temperature=0.2)],
        )

        assert rows == [
            {
                "custom_id": "request-1",
                "request": {
                    "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello!"}]}],
                    "max_tokens": 50,
                    "temperature": 0.2,
                    "anthropic_version": "vertex-2023-10-16",
                },
            }
        ]

    def test_claude_system_message_becomes_the_anthropic_system_field(self, config):
        entry: Final = _claude_chat_entry(
            "r1",
            "unused",
            max_tokens=10,
            messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "Hello!"}],
        )

        (row,) = _uploaded_rows(config, CLAUDE_DEPLOYMENT, [entry])

        assert row["request"]["system"] == [{"type": "text", "text": "be brief"}]
        assert [message["role"] for message in row["request"]["messages"]] == ["user"]

    def test_claude_row_drops_an_unsupported_param_under_deployment_drop_params(self, config, monkeypatch):
        monkeypatch.setitem(litellm.model_cost, "claude-zeta-9", {"supports_sampling_params": False})
        monkeypatch.setattr(litellm, "drop_params", False)
        entry: Final = _claude_chat_entry("r1", "hi", max_tokens=10, top_p=0.5)

        (row,) = _uploaded_rows(
            config, {**CLAUDE_DEPLOYMENT, "model": "vertex_ai/claude-zeta-9", "drop_params": True}, [entry]
        )

        assert row["request"]["max_tokens"] == 10
        assert "top_p" not in row["request"]

    def test_claude_row_drops_a_param_the_deployment_lists_in_additional_drop_params(self, config, monkeypatch):
        monkeypatch.setitem(litellm.model_cost, "claude-zeta-9", {"supports_sampling_params": False})
        monkeypatch.setattr(litellm, "drop_params", False)
        entry: Final = _claude_chat_entry("r1", "hi", max_tokens=10, top_p=0.5)

        (row,) = _uploaded_rows(
            config,
            {**CLAUDE_DEPLOYMENT, "model": "vertex_ai/claude-zeta-9", "additional_drop_params": ["top_p"]},
            [entry],
        )

        assert row["request"]["max_tokens"] == 10
        assert "top_p" not in row["request"]

    def test_claude_rows_take_deployment_params_as_defaults_the_row_overrides(self, config):
        rows: Final = _uploaded_rows(
            config,
            {**CLAUDE_DEPLOYMENT, "max_tokens": 64, "temperature": 0.3},
            [_claude_chat_entry("r1", "hi"), _claude_chat_entry("r2", "hi", max_tokens=10)],
        )

        assert [(row["request"]["max_tokens"], row["request"]["temperature"]) for row in rows] == [(64, 0.3), (10, 0.3)]

    def test_claude_row_with_an_unsupported_param_is_refused_without_drop_params(self, config, monkeypatch):
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        monkeypatch.setitem(litellm.model_cost, "claude-zeta-9", {"supports_sampling_params": False})
        monkeypatch.setattr(litellm, "drop_params", False)
        entry: Final = _claude_chat_entry("r1", "hi", max_tokens=10, top_p=0.5)

        with pytest.raises(VertexAIError, match=r"line 1 .*top_p.*drop_params") as exc_info:
            _uploaded_rows(config, {**CLAUDE_DEPLOYMENT, "model": "vertex_ai/claude-zeta-9"}, [entry])
        assert exc_info.value.status_code == 400

    def test_claude_responses_row_drops_service_tier_under_its_own_drop_params(self, config):
        entry: Final = _responses_entry(
            {
                "model": "claude-sonnet-4-6",
                "input": "Hello!",
                "max_output_tokens": 50,
                "service_tier": "priority",
                "drop_params": True,
            },
            custom_id="r1",
        )

        (row,) = _uploaded_rows(config, CLAUDE_DEPLOYMENT, [entry])

        assert row["request"]["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Hello!"}]}]
        assert "service_tier" not in row["request"]

    def test_claude_deployment_wins_over_a_gemini_body_model(self, config):
        entry: Final = _claude_chat_entry("r1", "hi", max_tokens=10, model="gemini-2.5-flash")

        (row,) = _uploaded_rows(config, CLAUDE_DEPLOYMENT, [entry])

        assert row["request"]["anthropic_version"] == "vertex-2023-10-16"
        assert "contents" not in row["request"]

    def test_gemini_deployment_still_uploads_generate_content_rows(self, config):
        (row,) = _uploaded_rows(
            config,
            {"gcs_bucket_name": "my-bucket", "model": "vertex_ai/gemini-2.5-flash"},
            [_claude_chat_entry("r1", "hi")],
        )
        assert row["request"]["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
        assert "custom_id" not in row

    def test_claude_embeddings_batch_line_is_rejected_with_400(self):
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        entry: Final = {
            "custom_id": "e1",
            "url": "/v1/embeddings",
            "body": {"model": "claude-sonnet-4-6", "input": "hi"},
        }
        with pytest.raises(VertexAIError) as exc_info:
            _openai_batch_jsonl_entry_to_vertex_line(entry, VertexAIFilesConfig()._map_openai_to_vertex_params)
        assert exc_info.value.status_code == 400

    def test_claude_output_rows_become_openai_batch_rows(self, config):
        content: Final = b"\n".join(
            json.dumps(row).encode() for row in (_claude_output_row("a", "first"), _claude_output_row("b", "second"))
        )

        rows: Final = [
            json.loads(line) for line in config._try_transform_vertex_batch_output_to_openai(content).splitlines()
        ]

        assert [row["custom_id"] for row in rows] == ["a", "b"]
        assert [row["error"] for row in rows] == [None, None]
        bodies: Final = [row["response"]["body"] for row in rows]
        assert [body["choices"][0]["message"]["content"] for body in bodies] == ["first", "second"]
        assert [body["choices"][0]["finish_reason"] for body in bodies] == ["stop", "stop"]
        assert [(body["usage"]["prompt_tokens"], body["usage"]["completion_tokens"]) for body in bodies] == [
            (12, 5),
            (12, 5),
        ]
        assert {body["model"] for body in bodies} == {"claude-sonnet-4-6"}

    @pytest.mark.parametrize("failed_first", [False, True])
    def test_failed_claude_output_row_is_an_openai_error_row(self, config, failed_first):
        failed_row: Final = {
            "custom_id": "bad",
            "status": 'Bad Request: {"type": "error", "error": {"type": "invalid_request_error", "message": "too long"}}',
            "processed_time": "2026-10-28T20:37:48.413+00:00",
            "response": {},
        }
        rows_in: Final = (failed_row, _claude_output_row("ok", "fine"))
        content: Final = b"\n".join(json.dumps(row).encode() for row in (rows_in if failed_first else rows_in[::-1]))

        rows_out: Final = {
            row["custom_id"]: row
            for row in (
                json.loads(line) for line in config._try_transform_vertex_batch_output_to_openai(content).splitlines()
            )
        }

        assert rows_out["ok"]["response"]["body"]["choices"][0]["message"]["content"] == "fine"
        assert rows_out["bad"]["response"] is None
        assert rows_out["bad"]["error"]["code"] == "vertex_ai_error"
        assert "too long" in rows_out["bad"]["error"]["message"]

    def test_claude_row_keeps_provider_only_params_and_leaves_out_litellm_ones(self, config):
        (row,) = _uploaded_rows(
            config,
            CLAUDE_DEPLOYMENT,
            [_claude_chat_entry("r1", "hi", max_tokens=10, top_k=5, drop_params=True, metadata={"team": "a"})],
        )

        assert row["request"]["top_k"] == 5
        assert not {"drop_params", "metadata", "extra_body"} & set(row["request"])

    def test_claude_row_top_k_follows_drop_params_on_a_model_without_sampling_params(self, config, monkeypatch):
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        monkeypatch.setitem(litellm.model_cost, "claude-zeta-9", {"supports_sampling_params": False})
        monkeypatch.setattr(litellm, "drop_params", False)
        deployment: Final = {**CLAUDE_DEPLOYMENT, "model": "vertex_ai/claude-zeta-9"}
        entry: Final = _claude_chat_entry("r1", "hi", max_tokens=10, top_k=5)

        with pytest.raises(VertexAIError, match=r"line 1 .*top_k") as exc_info:
            _uploaded_rows(config, deployment, [entry])
        (row,) = _uploaded_rows(config, {**deployment, "drop_params": True}, [entry])

        assert exc_info.value.status_code == 400
        assert "top_k" not in row["request"]

    @pytest.mark.parametrize("param", [{"n": 2}, {"seed": 7}, {"presence_penalty": 0.5}, {"logprobs": True}])
    def test_claude_row_param_claude_does_not_support_follows_drop_params(self, config, monkeypatch, param):
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        monkeypatch.setattr(litellm, "drop_params", False)
        (name,) = param
        entry: Final = _claude_chat_entry("r1", "hi", max_tokens=10, **param)

        with pytest.raises(VertexAIError, match=rf"line 1 .*{name}") as exc_info:
            _uploaded_rows(config, CLAUDE_DEPLOYMENT, [entry])
        (row,) = _uploaded_rows(config, {**CLAUDE_DEPLOYMENT, "drop_params": True}, [entry])

        assert exc_info.value.status_code == 400
        assert name not in row["request"]

    def test_claude_row_refuses_a_tool_name_claude_would_rename(self, config):
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        def tool(name: str) -> dict[str, object]:
            return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}

        renamed: Final = _claude_chat_entry("r1", "hi", max_tokens=10, tools=[tool("get.weather")])
        kept: Final = _claude_chat_entry("r2", "hi", max_tokens=10, tools=[tool("get_weather")])

        with pytest.raises(VertexAIError, match=r"line 1 .*get\.weather") as exc_info:
            _uploaded_rows(config, CLAUDE_DEPLOYMENT, [renamed])
        (row,) = _uploaded_rows(config, CLAUDE_DEPLOYMENT, [kept])

        assert exc_info.value.status_code == 400
        assert [t["name"] for t in row["request"]["tools"]] == ["get_weather"]

    def test_claude_row_refuses_a_user_tool_named_like_the_response_format_tool(self, config):
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        tool: Final = {"type": "function", "function": {"name": "json_tool_call", "parameters": {"type": "object"}}}
        entry: Final = _claude_chat_entry("r1", "hi", max_tokens=10, tools=[tool])

        with pytest.raises(VertexAIError, match=r"line 1 .*json_tool_call") as exc_info:
            _uploaded_rows(config, CLAUDE_DEPLOYMENT, [entry])

        assert exc_info.value.status_code == 400

    def test_claude_row_leaves_out_stream(self, config):
        entry: Final = _claude_chat_entry(
            "r1", "hi", max_tokens=10, stream=True, stream_options={"include_usage": True}
        )

        (row,) = _uploaded_rows(config, CLAUDE_DEPLOYMENT, [entry])

        assert "stream" not in row["request"]
        assert "stream_options" not in row["request"]

    def test_claude_row_extra_body_keys_litellm_builds_follow_drop_params(
        self, config: VertexAIFilesConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        monkeypatch.setattr(litellm, "drop_params", False)
        entry: Final = _claude_chat_entry(
            "r1", "hi", max_tokens=10, extra_body={"messages": [{"role": "user", "content": "unchecked"}], "top_k": 3}
        )

        with pytest.raises(VertexAIError, match=r"line 1 .*extra_body can't set messages") as exc_info:
            _uploaded_rows(config, CLAUDE_DEPLOYMENT, [entry])
        (row,) = _uploaded_rows(config, {**CLAUDE_DEPLOYMENT, "drop_params": True}, [entry])

        assert exc_info.value.status_code == 400
        assert row["request"]["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        assert row["request"]["top_k"] == 3

    @pytest.mark.parametrize(
        "body",
        [
            {"thinking": {"type": "enabled", "budget_tokens": 1024}, "temperature": 0.2, "top_k": 5},
            {"thinking": {"type": "enabled", "budget_tokens": 1024}, "extra_body": {"temperature": 0.2, "top_k": 5}},
            {"extra_body": {"thinking": {"type": "enabled", "budget_tokens": 1024}}, "temperature": 0.2, "top_k": 5},
        ],
        ids=["normal_fields", "rejected_in_extra_body", "thinking_in_extra_body"],
    )
    def test_claude_row_drops_the_params_claude_rejects_with_thinking_under_drop_params(
        self, config: VertexAIFilesConfig, body: Mapping[str, object]
    ) -> None:
        entry: Final = _claude_chat_entry("r1", "hi", max_tokens=2048, **body)

        (row,) = _uploaded_rows(
            config, {**CLAUDE_DEPLOYMENT, "model": "vertex_ai/claude-haiku-4-5", "drop_params": True}, [entry]
        )

        assert {key: row["request"].get(key) for key in ("thinking", "temperature", "top_k")} == {
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "temperature": None,
            "top_k": None,
        }

    def test_claude_row_merges_extra_body_into_the_request(self, config):
        (row,) = _uploaded_rows(
            config, CLAUDE_DEPLOYMENT, [_claude_chat_entry("r1", "hi", max_tokens=10, extra_body={"top_k": 3})]
        )

        assert row["request"]["top_k"] == 3
        assert "extra_body" not in row["request"]

    def test_claude_response_format_row_round_trips_as_json_content(self, config):
        schema: Final = {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}
        (row,) = _uploaded_rows(
            config,
            CLAUDE_DEPLOYMENT,
            [
                _claude_chat_entry(
                    "r1",
                    "sky color?",
                    max_tokens=50,
                    response_format={"type": "json_schema", "json_schema": {"name": "sky", "schema": schema}},
                )
            ],
        )
        assert "json_mode" not in row["request"]
        (json_tool,) = row["request"]["tools"]
        output_row: Final = _claude_output_row(
            "r1",
            "unused",
            content=[{"type": "tool_use", "id": "toolu_1", "name": json_tool["name"], "input": {"color": "blue"}}],
        )

        (out,) = (
            json.loads(line)
            for line in config._try_transform_vertex_batch_output_to_openai(
                json.dumps(output_row).encode()
            ).splitlines()
        )

        message: Final = out["response"]["body"]["choices"][0]["message"]
        assert json.loads(message["content"]) == {"color": "blue"}
        assert not message.get("tool_calls")

    def test_claude_output_keeps_a_user_tool_call_as_a_tool_call(self, config):
        output_row: Final = _claude_output_row(
            "r1",
            "unused",
            content=[{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}],
        )

        (out,) = (
            json.loads(line)
            for line in config._try_transform_vertex_batch_output_to_openai(
                json.dumps(output_row).encode()
            ).splitlines()
        )

        (tool_call,) = out["response"]["body"]["choices"][0]["message"]["tool_calls"]
        assert tool_call["function"]["name"] == "get_weather"
        assert json.loads(tool_call["function"]["arguments"]) == {"city": "Paris"}

    def test_claude_input_file_read_back_is_returned_unchanged(self, config):
        (row,) = _uploaded_rows(config, CLAUDE_DEPLOYMENT, [_claude_chat_entry("r1", "hi", max_tokens=10)])
        content: Final = json.dumps(row).encode()

        assert config._try_transform_vertex_batch_output_to_openai(content) == content

    def test_malformed_claude_message_fails_only_its_own_row(self, config):
        malformed: Final = _claude_output_row("bad", "unused", content=5)
        content: Final = json.dumps(_claude_output_row("ok", "fine")).encode() + b"\n" + json.dumps(malformed).encode()

        ok_row, bad_row = (
            json.loads(line) for line in config._try_transform_vertex_batch_output_to_openai(content).splitlines()
        )

        assert ok_row["response"]["body"]["choices"][0]["message"]["content"] == "fine"
        assert bad_row["custom_id"] == "bad"
        assert bad_row["response"] is None
        assert bad_row["error"]["code"] == "transformation_error"

    @pytest.mark.respx(assert_all_called=False)
    def test_claude_row_uploads_its_https_image_inline_from_the_download(self, config, respx_mock, monkeypatch):
        monkeypatch.setattr(litellm, "user_url_validation", False)
        respx_mock.get("https://claude-media.example/inline/cat.gif").mock(
            return_value=httpx.Response(200, content=b"GIF89a", headers={"content-type": "image/gif"})
        )
        image: Final = {"type": "image_url", "image_url": {"url": "https://claude-media.example/inline/cat.gif"}}

        (row,) = _uploaded_rows(
            config,
            CLAUDE_DEPLOYMENT,
            [_claude_chat_entry("r1", "", max_tokens=10, messages=[{"role": "user", "content": [image]}])],
        )

        source: Final = {"type": "base64", "media_type": "image/gif", "data": base64.b64encode(b"GIF89a").decode()}
        assert row["request"]["messages"] == [{"role": "user", "content": [{"type": "image", "source": source}]}]

    def test_claude_line_without_custom_id_is_a_400_at_upload(self, config):
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        with pytest.raises(VertexAIError, match=r"line 2 .*custom_id") as exc_info:
            _uploaded_rows(
                config,
                CLAUDE_DEPLOYMENT,
                [_claude_chat_entry("r1", "hi", max_tokens=10), _claude_chat_entry(None, "hi")],
            )

        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_streamed_claude_output_is_transformed(self, config):
        async def chunks():
            yield json.dumps(_claude_output_row("a", "first")).encode() + b"\n"

        result: Final = await config.transform_file_content_stream(
            stream_iterator=chunks(),
            headers={},
            request_url="https://storage.googleapis.com/storage/v1/b/my-bucket/o/x?alt=media",
            logging_obj=MagicMock(),
            litellm_params={},
        )
        body: Final = b"".join([chunk async for chunk in result.stream_iterator])

        (row,) = (json.loads(line) for line in body.splitlines())
        assert row["custom_id"] == "a"
        assert row["response"]["body"]["choices"][0]["message"]["content"] == "first"


def _image_edit_entry(**body: object) -> Mapping[str, object]:
    assistant_turn: Final = {
        "role": "assistant",
        "content": "Here is your cat.",
        "images": [
            {
                "image_url": {"url": "data:image/png;base64,Y2F0"},
                "index": 0,
                "type": "image_url",
                "provider_specific_fields": {"thought_signature": "sig-cat"},
            }
        ],
        "provider_specific_fields": {"thought_signatures": ["sig-text", {"bad": 1}, "sig-cat"]},
    }
    return {
        "custom_id": "request-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "gemini-3.1-flash-image",
            "messages": [
                {"role": "user", "content": "Draw a cat"},
                assistant_turn,
                {"role": "user", "content": "Make the chair blue"},
            ],
            **body,
        },
    }


@pytest.mark.parametrize(
    ("entry_body", "deployment_params"),
    [
        pytest.param({"drop_params": True}, {}, id="line-drop-params"),
        pytest.param({}, {"drop_params": True}, id="deployment-drop-params"),
    ],
)
def test_batch_line_drops_a_malformed_history_signature_under_drop_params(
    config: VertexAIFilesConfig,
    monkeypatch: pytest.MonkeyPatch,
    entry_body: Mapping[str, object],
    deployment_params: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    (row,) = _uploaded_rows(
        config,
        {"gcs_bucket_name": "my-bucket", "model": "vertex_ai/gemini-3.1-flash-image", **deployment_params},
        [_image_edit_entry(**entry_body)],
    )

    model_turn: Final = row["request"]["contents"][1]
    assert [part.get("thoughtSignature") for part in model_turn["parts"]] == ["sig-text", "sig-cat"]


def test_batch_line_with_a_malformed_history_signature_is_refused_without_drop_params(
    config: VertexAIFilesConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(VertexAIError, match="thought_signatures") as exc_info:
        _uploaded_rows(
            config,
            {"gcs_bucket_name": "my-bucket", "model": "vertex_ai/gemini-3.1-flash-image"},
            [_image_edit_entry()],
        )
    assert exc_info.value.status_code == 400


_SAMPLING_KNOBS: Final = MappingProxyType({"temperature": 0, "top_p": 0.5, "top_k": 3})


def _chat_entry(model: str, knobs: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "custom_id": "request-1",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, **knobs},
        }
    )


def _generation_config(row: Mapping[str, object]) -> object:
    request: Final = TypeAdapter(dict[str, object]).validate_python(row["request"])
    return request["generationConfig"]


def _flag_model_as_no_sampling(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    monkeypatch.setitem(litellm.model_cost, model, {"supports_sampling_params": False})


def test_batch_row_for_a_flagged_gemini_model_raises_a_400_naming_drop_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """A batch file row gets the same contract as a real-time call: the knobs Google ignores are refused
    with a 400 that names drop_params instead of silently vanishing from the uploaded row"""
    _flag_model_as_no_sampling(monkeypatch, "gemini-zeta-9")
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.UnsupportedParamsError, match=r"temperature, top_p, top_k.*drop_params"):
        _wrap_entries([_chat_entry("gemini-zeta-9", _SAMPLING_KNOBS)])


def test_batch_row_with_null_knobs_for_a_flagged_gemini_model_is_not_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A null knob means no override, the same as on a real-time call, so it must not fail the upload"""
    _flag_model_as_no_sampling(monkeypatch, "gemini-zeta-9")
    monkeypatch.setattr(litellm, "drop_params", False)
    (row,) = _wrap_entries([_chat_entry("gemini-zeta-9", {"temperature": None, "top_p": None, "top_k": None})])
    assert _generation_config(row) == {"max_output_tokens": 5}


def test_batch_row_for_a_flagged_gemini_model_drops_the_knobs_under_global_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _flag_model_as_no_sampling(monkeypatch, "gemini-zeta-9")
    monkeypatch.setattr(litellm, "drop_params", True)
    (row,) = _wrap_entries([_chat_entry("gemini-zeta-9", _SAMPLING_KNOBS)])
    assert _generation_config(row) == {"max_output_tokens": 5}


@pytest.mark.parametrize(
    ("deployment_params", "row_params"),
    [({"drop_params": True}, {}), ({}, {"drop_params": True})],
    ids=["deployment", "row"],
)
def test_batch_row_for_a_flagged_gemini_model_drops_the_knobs_under_deployment_or_row_drop_params(
    monkeypatch: pytest.MonkeyPatch, deployment_params: Mapping[str, object], row_params: Mapping[str, object]
) -> None:
    _flag_model_as_no_sampling(monkeypatch, "gemini-zeta-9")
    monkeypatch.setattr(litellm, "drop_params", False)
    deployment: Final = {"gcs_bucket_name": "my-bucket", "model": "vertex_ai/gemini-zeta-9", **deployment_params}
    entry: Final = dict(_chat_entry("gemini-zeta-9", {**_SAMPLING_KNOBS, **row_params}))
    (row,) = _uploaded_rows(VertexAIFilesConfig(), deployment, [entry])
    assert _generation_config(row) == {"max_output_tokens": 5}


def test_batch_row_for_an_unflagged_gemini_model_keeps_the_knobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    (row,) = _wrap_entries([_chat_entry("gemini-2.5-flash", _SAMPLING_KNOBS)])
    assert _generation_config(row) == {"max_output_tokens": 5, **_SAMPLING_KNOBS}


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "claude-sonnet-4-6"])
def test_batch_row_with_a_hosted_mcp_tool_is_refused_with_advice_a_batch_row_can_follow(
    config: VertexAIFilesConfig, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "drop_params", False)
    entry: Final = _claude_chat_entry(
        "r1",
        "hi",
        model=model,
        max_tokens=10,
        tools=[{"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"}],
    )

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, {"gcs_bucket_name": "my-bucket", "model": f"vertex_ai/{model}"}, [entry])

    assert exc_info.value.status_code == 400
    assert "`deepwiki`" in exc_info.value.message
    assert "A batch row cannot reach the LiteLLM MCP gateway" in exc_info.value.message
    assert "litellm_proxy/mcp" not in exc_info.value.message


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "claude-sonnet-4-6"])
def test_batch_responses_row_drops_a_hosted_mcp_tool_under_its_own_drop_params(
    config: VertexAIFilesConfig, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    entry: Final = {
        "custom_id": "r1",
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model,
            "input": "hi",
            "max_output_tokens": 10,
            "drop_params": True,
            "tools": [
                {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"},
                {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}},
            ],
        },
    }

    (row,) = _uploaded_rows(config, {"gcs_bucket_name": "my-bucket", "model": f"vertex_ai/{model}"}, [entry])

    assert "get_weather" in json.dumps(row)
    assert "deepwiki" not in json.dumps(row)
    assert "drop_params" not in json.dumps(row)


_DEEPWIKI_SERVER: Final = {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"}
_RESPONSES_WEATHER_TOOL: Final = {"type": "function", "name": "get_weather", "parameters": {"type": "object"}}


@pytest.mark.parametrize("model", ["gemini-3.8-flash", "claude-sonnet-4-6"])
@pytest.mark.parametrize(
    ("url", "body", "unsent_server"),
    [
        pytest.param(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10,
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
                "tool_choice": {"type": "mcp", "server_label": "deepwiki"},
            },
            "deepwiki",
            id="chat-no-mcp-tool",
        ),
        pytest.param(
            "/v1/responses",
            {
                "input": "hi",
                "max_output_tokens": 10,
                "tools": [_RESPONSES_WEATHER_TOOL],
                "tool_choice": {"type": "mcp", "server_label": "deepwiki"},
            },
            "deepwiki",
            id="responses-no-mcp-tool",
        ),
        pytest.param(
            "/v1/responses",
            {
                "input": "hi",
                "max_output_tokens": 10,
                "tools": [_DEEPWIKI_SERVER, _RESPONSES_WEATHER_TOOL],
                "tool_choice": {"type": "mcp", "server_label": "docs"},
            },
            "docs",
            id="responses-another-server",
        ),
    ],
)
def test_batch_row_is_refused_like_a_real_time_call_when_its_mcp_tool_choice_names_a_server_it_does_not_send(
    config: VertexAIFilesConfig,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    url: str,
    body: Mapping[str, object],
    unsent_server: str,
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "drop_params", False)
    entry: Final = {"custom_id": "r1", "method": "POST", "url": url, "body": {"model": model, **body}}

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(
            config, {"gcs_bucket_name": "my-bucket", "model": f"vertex_ai/{model}", "drop_params": True}, [entry]
        )

    assert exc_info.value.status_code == 400
    assert (
        "tool_choice type 'mcp' forces an OpenAI hosted tool and is only supported for azure, litellm_proxy, openai"
        in exc_info.value.message
    )
    assert exc_info.value.message.endswith(
        f"This request sends no hosted MCP tool with server_label `{unsent_server}`. "
        "Send that tool or remove the tool_choice."
    )


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "claude-sonnet-4-6"])
def test_batch_row_with_a_null_drop_params_takes_its_deployments_drop_params(
    config: VertexAIFilesConfig, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    entry: Final = _claude_chat_entry(
        "r1",
        "hi",
        model=model,
        max_tokens=10,
        drop_params=None,
        tools=[
            {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"},
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
            },
        ],
    )

    (row,) = _uploaded_rows(
        config, {"gcs_bucket_name": "my-bucket", "model": f"vertex_ai/{model}", "drop_params": True}, [entry]
    )

    assert "get_weather" in json.dumps(row)
    assert "deepwiki" not in json.dumps(row)


_ANSWER_SCHEMA: Final = MappingProxyType(
    {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
)
_JSON_SCHEMA_KNOBS: Final = MappingProxyType(
    {"response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": dict(_ANSWER_SCHEMA)}}}
)


def _request_of(row: Mapping[str, object]) -> dict[str, object]:
    return TypeAdapter(dict[str, object]).validate_python(row["request"])


def _config_columns(row: Mapping[str, object]) -> frozenset[str]:
    return frozenset(_request_of(row)) & {"generationConfig", "generation_config"}


@pytest.mark.parametrize(
    "plain_knobs",
    [{}, {"temperature": 0.2}, {"response_format": {"type": "json_object"}}, {"response_format": {"type": "text"}}],
    ids=["max_tokens", "temperature", "json_object", "text"],
)
def test_a_plain_row_shares_no_config_column_with_a_json_schema_row(plain_knobs: Mapping[str, object]) -> None:
    """Vertex loads a batch file as one table, so a shared column gives the plain row a null response_json_schema,
    which fails it with 'response_mime_type must be set when response_json_schema is set'"""
    (plain_row, schema_row) = _wrap_entries(
        [_chat_entry("gemini-2.5-flash", plain_knobs), _chat_entry("gemini-2.5-flash", _JSON_SCHEMA_KNOBS)]
    )
    assert _config_columns(plain_row).isdisjoint(_config_columns(schema_row))


def test_a_json_schema_row_keeps_its_whole_generation_config() -> None:
    (row,) = _wrap_entries([_chat_entry("gemini-2.5-flash", _JSON_SCHEMA_KNOBS)])
    assert _request_of(row)["generation_config"] == {
        "max_output_tokens": 5,
        "response_mime_type": "application/json",
        "response_json_schema": dict(_ANSWER_SCHEMA),
    }


def test_a_json_schema_row_gets_no_branch_copy_its_sibling_rows_would_inherit_as_nulls() -> None:
    item: Final = {
        "type": ["object", "null"],
        "anyOf": [{"properties": {"name": {"enum": ["People"]}}}, {"properties": {"name": {"enum": ["Email"]}}}],
        "required": ["name"],
    }
    schema: Final = {"type": "object", "properties": {"item": item}, "required": ["item"]}
    knobs: Final = {"response_format": {"type": "json_schema", "json_schema": {"name": "pick", "schema": schema}}}

    (row,) = _wrap_entries([_chat_entry("gemini-2.5-flash", knobs)])
    config: Final = TypeAdapter(dict[str, object]).validate_python(_request_of(row)["generation_config"])

    assert config["response_json_schema"] == schema


def test_a_responses_row_with_a_json_schema_uses_the_same_column_as_a_chat_row() -> None:
    (responses_row, chat_row) = _wrap_entries(
        [
            _responses_entry(
                {
                    "model": "gemini-2.5-flash",
                    "input": "hi",
                    "text": {"format": {"type": "json_schema", "name": "answer", "schema": dict(_ANSWER_SCHEMA)}},
                }
            ),
            _chat_entry("gemini-2.5-flash", _JSON_SCHEMA_KNOBS),
        ]
    )
    assert _config_columns(responses_row) == _config_columns(chat_row) == {"generation_config"}


def test_a_json_schema_row_keeps_every_other_key_of_the_plain_row() -> None:
    knobs: Final = {
        "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "tool_choice": "auto",
    }
    (plain_row, schema_row) = _wrap_entries(
        [_chat_entry("gemini-2.5-flash", knobs), _chat_entry("gemini-2.5-flash", {**knobs, **_JSON_SCHEMA_KNOBS})]
    )
    plain_request: Final = _request_of(plain_row)
    schema_request: Final = _request_of(schema_row)
    assert {"labels", "system_instruction", "tools", "toolConfig"} <= plain_request.keys()
    assert {k: v for k, v in schema_request.items() if k != "generation_config"} == {
        k: v for k, v in plain_request.items() if k != "generationConfig"
    }


def _keys_anywhere(node: object) -> frozenset[str]:
    if isinstance(node, Mapping):
        return frozenset(str(key) for key in node).union(*(_keys_anywhere(value) for value in node.values()))
    if isinstance(node, list):
        return frozenset().union(*(_keys_anywhere(item) for item in node))
    return frozenset()


def test_a_json_schema_row_with_defs_holds_no_key_bigquery_refuses() -> None:
    """Vertex loads a batch file into BigQuery, whose column names cannot hold `$`, so one `$defs` key failed the
    whole batch with 'Invalid field name "$defs"'"""
    city: Final = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    schema_with_defs: Final = {
        "type": "object",
        "properties": {"capital": {"$ref": "#/$defs/City"}, "largest": {"$ref": "#/$defs/City"}},
        "required": ["capital", "largest"],
        "$defs": {"City": city},
    }
    (row,) = _wrap_entries(
        [
            _chat_entry(
                "gemini-2.5-flash",
                {"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": schema_with_defs}}},
            )
        ]
    )
    assert not any("$" in key for key in _keys_anywhere(row))
    assert TypeAdapter(dict[str, object]).validate_python(_request_of(row)["generation_config"])[
        "response_json_schema"
    ] == {"type": "object", "properties": {"capital": city, "largest": city}, "required": ["capital", "largest"]}


def test_a_json_schema_row_builds_with_a_const_beside_a_union_whose_branch_is_a_ref() -> None:
    schema: Final = {
        "type": "object",
        "properties": {"source": {"anyOf": [{"$ref": "#/$defs/Ledger"}, {"type": "null"}], "const": "ledger-7"}},
        "$defs": {"Ledger": {"type": "string", "enum": ["ledger-7", "ledger-9"]}},
    }
    (row,) = _wrap_entries(
        [
            _chat_entry(
                "gemini-2.5-flash",
                {"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": schema}}},
            )
        ]
    )
    assert not any("$" in key for key in _keys_anywhere(row))


_GEMINI_DEPLOYMENT: Final = MappingProxyType({"gcs_bucket_name": "my-bucket", "model": "vertex_ai/gemini-2.5-flash"})
_ANNOTATED_ANSWER_SCHEMA: Final = MappingProxyType(
    {
        **_ANSWER_SCHEMA,
        "$schema": "http://json-schema.org/draft-07/schema#",
        "$id": "answer",
        "properties": {"answer": {"type": "string", "$comment": "a city name"}},
    }
)


def _schema_entry(schema: Mapping[str, object], **body: object) -> Mapping[str, object]:
    return dict(
        _chat_entry(
            "gemini-2.5-flash",
            {"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": dict(schema)}}, **body},
        )
    )


def _uploaded_json_schema(
    config: VertexAIFilesConfig, deployment: Mapping[str, object], schema: Mapping[str, object], **body: object
) -> object:
    (row,) = TypeAdapter(tuple[dict[str, object]]).validate_python(
        _uploaded_rows(config, deployment, [_schema_entry(schema, **body)])
    )
    return TypeAdapter(dict[str, object]).validate_python(_request_of(row)["generation_config"])["response_json_schema"]


def test_a_json_schema_annotation_bigquery_refuses_answers_400_without_drop_params(config, monkeypatch) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(VertexAIError, match=r"line 1 .*\$id.*\$schema.*drop_params") as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(_ANNOTATED_ANSWER_SCHEMA)])
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    ("deployment", "body"),
    [
        ({**_GEMINI_DEPLOYMENT, "drop_params": True}, {}),
        (_GEMINI_DEPLOYMENT, {"drop_params": True}),
        ({**_GEMINI_DEPLOYMENT, "drop_params": True}, {"drop_params": None}),
    ],
    ids=["deployment", "request", "null_request"],
)
def test_drop_params_drops_json_schema_annotations_bigquery_refuses(
    config: VertexAIFilesConfig,
    monkeypatch: pytest.MonkeyPatch,
    deployment: Mapping[str, object],
    body: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    assert _uploaded_json_schema(config, deployment, _ANNOTATED_ANSWER_SCHEMA, **body) == dict(_ANSWER_SCHEMA)


def test_a_responses_row_drop_params_drops_json_schema_annotations_bigquery_refuses(
    config: VertexAIFilesConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    entry: Final = _responses_entry(
        {
            "model": "gemini-2.5-flash",
            "input": "hi",
            "drop_params": True,
            "text": {"format": {"type": "json_schema", "name": "answer", "schema": dict(_ANNOTATED_ANSWER_SCHEMA)}},
        }
    )

    (row,) = TypeAdapter(tuple[dict[str, object]]).validate_python(_uploaded_rows(config, _GEMINI_DEPLOYMENT, [entry]))

    assert TypeAdapter(dict[str, object]).validate_python(_request_of(row)["generation_config"])[
        "response_json_schema"
    ] == dict(_ANSWER_SCHEMA)


@pytest.mark.parametrize(
    ("schema", "key"),
    [
        (
            {
                "$ref": "#/$defs/Node",
                "$defs": {
                    "Node": {
                        "type": "object",
                        "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}},
                    }
                },
            },
            r"\$ref",
        ),
        ({"type": "object", "properties": {"$id": {"type": "string"}}}, r"\$id"),
        (
            {"type": "object", "properties": {"a": {"$ref": "#/$defs/Town"}}, "$defs": {"City": {"type": "string"}}},
            r"\$ref.*no \$defs block defines",
        ),
    ],
    ids=["recursive_ref", "property_name", "missing_ref"],
)
def test_a_json_schema_key_bigquery_refuses_answers_400_even_with_drop_params(
    config, schema: Mapping[str, object], key: str
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    with pytest.raises(VertexAIError, match=rf"line 1 .*{key}") as exc_info:
        _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, [_schema_entry(schema)])
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    "ref",
    ["#/$defs/Outer/properties/inner", "https://example.com/schemas/City"],
    ids=["json_pointer", "external"],
)
def test_a_json_schema_ref_that_is_not_a_defs_name_answers_400_even_with_drop_params(config, ref: str) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    schema: Final = {
        "type": "object",
        "properties": {"capital": {"$ref": ref}},
        "$defs": {
            "Outer": {"type": "object", "properties": {"inner": {"type": "string"}}},
            "inner": {"type": "integer"},
            "City": {"type": "string"},
        },
    }
    with pytest.raises(VertexAIError, match=rf"line 1 .*{re.escape(ref)}") as exc_info:
        _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, [_schema_entry(schema)])
    assert exc_info.value.status_code == 400


_CONSTRAINED_CAPITAL_SCHEMA: Final = MappingProxyType(
    {
        "type": "object",
        "properties": {
            "capital": {"$ref": "#/$defs/City", "description": "The capital", "minLength": 2, "$comment": "a city"}
        },
        "$defs": {"City": {"type": "string"}},
    }
)


def test_a_json_schema_constraint_next_to_a_ref_answers_400_without_drop_params(
    config: VertexAIFilesConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(VertexAIError, match=r"line 1 .*\$comment.*minLength.*next to a \$ref.*drop_params") as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(_CONSTRAINED_CAPITAL_SCHEMA)])
    assert exc_info.value.status_code == 400


def test_drop_params_drops_json_schema_keys_next_to_a_ref_that_its_target_does_not_keep(
    config: VertexAIFilesConfig,
) -> None:
    assert _uploaded_json_schema(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, _CONSTRAINED_CAPITAL_SCHEMA) == {
        "type": "object",
        "properties": {"capital": {"type": "string", "description": "The capital"}},
    }


@pytest.mark.parametrize(
    "literal",
    [
        {"const": {"$id": "answer"}},
        {"enum": [{"$id": "answer"}]},
        {"default": {"name": {"$comment": "a city"}}},
        {"default": {"$ref": "#/$defs/City"}},
    ],
    ids=["const", "enum", "nested_default", "ref_in_default"],
)
def test_a_dollar_key_inside_a_json_schema_literal_answers_400_even_with_drop_params(
    config, literal: Mapping[str, object]
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    schema: Final = {
        "type": "object",
        "properties": {"answer": {"type": "object", **literal}},
        "$defs": {"City": {"type": "object", "properties": {"name": {"type": "string"}}}},
    }
    with pytest.raises(VertexAIError, match=r"line 1 .*keys \['\$") as exc_info:
        _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, [_schema_entry(schema)])
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    "name",
    [
        "@type",
        "user.name",
        "a~b",
        "price(usd)",
        "tags[0]",
        "a/b",
        "price€",
        "price😀",
        "_TABLE_x",
        "__root__id",
        "n" * 301,
        "",
        "a\tb",
        "a\nb",
        "a\u00a0b",
        "_change_type",
        "_CHANGE_TIMESTAMP_x",
        "_adjusted_change_timestamp",
        "_CHANGE_SEQUENCE_NUMBER",
    ],
)
def test_a_json_schema_property_name_bigquery_refuses_answers_400_even_with_drop_params(config, name: str) -> None:
    """Vertex loads a batch file into BigQuery, so a property name that is not a BigQuery column name failed the
    whole batch at import with errors=None instead of answering 400 at upload. Rules per
    https://cloud.google.com/bigquery/docs/schemas#column_names and Vertex's own job errors, checked 2026-11-30"""
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    schema: Final = {"type": "object", "properties": {name: {"type": "string"}}, "required": [name]}
    with pytest.raises(VertexAIError, match=rf"line 1 .*keys \[{re.escape(repr(name[:300]))}") as exc_info:
        _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, [_schema_entry(schema)])
    assert exc_info.value.status_code == 400


def test_one_400_names_every_json_schema_key_bigquery_refuses(config: VertexAIFilesConfig) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    schema: Final = {
        "type": "object",
        "properties": {
            "$price": {"type": "number"},
            "item": {"type": "object", "properties": {"$sku": {"type": "string"}, "@type": {"type": "string"}}},
            "note": {"type": "object", "default": {"user.name": "ada"}, "const": {"$id": "note"}},
        },
    }

    with pytest.raises(VertexAIError, match=re.escape("keys ['$id', '$price', '$sku', '@type', 'user.name']")):
        _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, [_schema_entry(schema)])


def test_json_schema_keys_differing_only_in_case_answer_400(config: VertexAIFilesConfig) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    schema: Final = {"type": "object", "properties": {"Name": {"type": "string"}, "name": {"type": "string"}}}
    with pytest.raises(VertexAIError, match=re.escape("keys ['Name', 'name']")) as exc_info:
        _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, [_schema_entry(schema)])
    assert "differ by more than case" in str(exc_info.value)
    assert exc_info.value.status_code == 400


def test_json_schema_property_names_bigquery_takes_reach_vertex_unchanged(config: VertexAIFilesConfig) -> None:
    names: Final = ("#tag", "first name", "first-name", "1st", "a&b%c=d+e:f'g<h>i|j", "café", "名前", "n" * 300)
    schema: Final = {"type": "object", "properties": {name: {"type": "string"} for name in names}}

    assert _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, schema) == schema


def _nested_object_schema(depth: int, leaf: Mapping[str, object]) -> Mapping[str, object]:
    return functools.reduce(lambda inner, _: {"type": "object", "properties": {"a": inner}}, range(depth), leaf)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="json's C encoder shares the recursion limit before 3.12")
def test_refs_chained_deeper_than_the_python_recursion_limit_answer_400_for_their_inlined_nesting(
    config: VertexAIFilesConfig,
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    depth: Final = sys.getrecursionlimit() // 6
    schema: Final = {
        **_nested_object_schema(depth, {"$ref": "#/$defs/first"}),
        "$defs": {
            "first": _nested_object_schema(depth, {"$ref": "#/$defs/second"}),
            "second": _nested_object_schema(depth, {"$ref": "#/$defs/third"}),
            "third": _nested_object_schema(depth, {"type": "string"}),
        },
    }

    with pytest.raises(VertexAIError, match=rf"line 1 .*keys nest {4 + 8 * depth} levels deep") as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(schema)])
    assert "a json_schema $ref counts as the $defs entry it points to" in str(exc_info.value)
    assert exc_info.value.status_code == 400


def _schema_whose_row_nests(levels: int) -> Mapping[str, object]:
    grid: Final = functools.reduce(
        lambda inner, _: {"type": "array", "items": inner}, range(levels - 6), {"type": "string"}
    )
    return {"type": "object", "properties": {"grid": grid}}


def test_a_json_schema_row_as_deep_as_bigquery_takes_reaches_vertex_unchanged(config: VertexAIFilesConfig) -> None:
    schema: Final = _schema_whose_row_nests(_BIGQUERY_MAX_NESTED_LEVELS)

    assert _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, schema) == schema


def test_a_json_schema_row_one_level_deeper_than_bigquery_takes_answers_400_naming_its_line(
    config: VertexAIFilesConfig,
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    entries: Final = (
        _schema_entry(_schema_whose_row_nests(_BIGQUERY_MAX_NESTED_LEVELS)),
        {**_schema_entry(_schema_whose_row_nests(_BIGQUERY_MAX_NESTED_LEVELS + 1)), "custom_id": "request-2"},
    )

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)
    assert re.search(
        rf"line 2 .*keys nest {_BIGQUERY_MAX_NESTED_LEVELS + 1} levels deep under "
        r"request\.generation_config\.response_json_schema\.properties\.grid\.items\.items",
        str(exc_info.value),
    )
    assert not re.search(r"^Batch input file line 1 ", exc_info.value.message, re.MULTILINE)
    assert exc_info.value.status_code == 400


def test_tool_parameters_nested_past_bigquery_levels_answer_400(config: VertexAIFilesConfig) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    entry: Final = _chat_entry_with_tool("request-1", "lookup", _schema_whose_row_nests(_BIGQUERY_MAX_NESTED_LEVELS))

    with pytest.raises(VertexAIError, match=r"line 1 .*keys nest \d+ levels deep under request\.tools") as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [entry])
    assert exc_info.value.status_code == 400


def test_a_nesting_400_shows_only_the_start_of_a_key_longer_than_bigquery_allows(config: VertexAIFilesConfig) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    key: Final = "k" * 1_000_000
    schema: Final = {
        "type": "object",
        "properties": {key: _schema_whose_row_nests(_BIGQUERY_MAX_NESTED_LEVELS + 1)},
    }

    with pytest.raises(VertexAIError, match="levels deep under") as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(schema)])
    assert len(exc_info.value.message) < 3_000
    assert f"{len(key)} characters" in exc_info.value.message


def test_the_drop_params_advice_names_only_the_keys_drop_params_would_drop(
    config: VertexAIFilesConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "drop_params", False)
    schema: Final = {"type": "object", "$id": "answer", "properties": {"$price": {"type": "number"}}}

    with pytest.raises(VertexAIError, match=re.escape("keys ['$id', '$price']")) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(schema)])
    assert "Remove ['$id'], or set drop_params to drop them" in str(exc_info.value)


def test_json_schema_keys_differing_only_in_case_across_anyof_branches_answer_400(config: VertexAIFilesConfig) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    branches: Final = [
        {"type": "object", "properties": {"Name": {"type": "string"}}},
        {"type": "object", "properties": {"name": {"type": "string"}}},
    ]
    schema: Final = {"type": "object", "properties": {"who": {"anyOf": branches}}}

    with pytest.raises(VertexAIError, match=re.escape("keys ['Name', 'name']")) as exc_info:
        _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, [_schema_entry(schema)])
    assert "differ by more than case" in str(exc_info.value)


def test_json_schema_keys_differing_only_in_case_under_different_properties_reach_vertex_unchanged(
    config: VertexAIFilesConfig,
) -> None:
    schema: Final = {
        "type": "object",
        "properties": {
            "home": {"type": "object", "properties": {"Name": {"type": "string"}}},
            "work": {"type": "object", "properties": {"name": {"type": "string"}}},
        },
    }

    assert _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, schema) == schema


def _string_properties_schema(*names: str) -> Mapping[str, object]:
    return {"type": "object", "properties": {name: {"type": "string"} for name in names}}


def _upload_status(config: VertexAIFilesConfig, entry: Mapping[str, object]) -> int:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    try:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [entry])
    except VertexAIError as e:
        return e.status_code
    return 200


def test_json_schema_keys_differing_only_in_case_across_rows_answer_400(config: VertexAIFilesConfig) -> None:
    """Vertex loads every row of a batch file into one BigQuery table, so `name` on one row and `Name` on another
    failed the whole batch at import with "Duplicate(Case Insensitive) field names: name and Name" and errors=None"""
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    entries: Final = [
        _schema_entry(_string_properties_schema("city")),
        _schema_entry(_string_properties_schema("name")),
        _schema_entry(_string_properties_schema("Name")),
    ]

    with pytest.raises(
        VertexAIError,
        match=r"(?m)^Batch input file line 3 .*keys \['Name'\].*line 2 spelled the same columns \['name'\]",
    ) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)
    assert exc_info.value.status_code == 400


def test_a_400_for_more_than_10_case_clashes_across_rows_lists_each_key_beside_its_first_spelling(
    config: VertexAIFilesConfig,
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    first_spellings: Final = (*(f"a{index}" for index in range(5)), *(f"B{index}" for index in range(6)))
    later_spellings: Final = tuple(name.swapcase() for name in first_spellings)
    entries: Final = [
        _schema_entry(_string_properties_schema(*first_spellings)),
        _schema_entry(_string_properties_schema(*later_spellings)),
    ]

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)
    listed: Final = re.search(
        r"keys (\[.*?\]) and 1 more cannot go .* spelled the same columns (\[.*?\]) and 1 more", exc_info.value.message
    )
    assert listed is not None
    later_listed, first_listed = (ast.literal_eval(group) for group in listed.groups())
    assert len(later_listed) == 10
    assert [name.casefold() for name in later_listed] == [name.casefold() for name in first_listed]


def test_rows_spelling_a_column_one_way_or_putting_a_case_variant_elsewhere_reach_vertex(
    config: VertexAIFilesConfig,
) -> None:
    schemas: Final = (
        _string_properties_schema("name"),
        _string_properties_schema("name"),
        {**_string_properties_schema("name"), "anyOf": [_string_properties_schema("Name")]},
    )

    rows: Final = _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(schema) for schema in schemas])

    assert [_request_of(row)["generation_config"]["response_json_schema"] for row in rows] == list(schemas)


def test_one_400_names_every_line_with_a_key_bigquery_refuses(config: VertexAIFilesConfig) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    names: Final = ("ok", "@type", "ok", "@type", "a.b")

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(_string_properties_schema(name)) for name in names])
    problems: Final = exc_info.value.message.splitlines()
    assert exc_info.value.status_code == 400
    assert [problem.split(":")[0] for problem in problems] == [
        "Batch input file lines 2, 4 could not be converted to a Vertex AI request",
        "Batch input file line 5 could not be converted to a Vertex AI request",
    ]
    assert "keys ['@type']" in problems[0]
    assert "keys ['a.b']" in problems[1]


@pytest.mark.parametrize(
    ("second_line", "refused_keys"),
    [(("Name",), ()), (("@type", "Name"), ("keys ['@type']",))],
    ids=["clean_line", "line_with_another_refused_key"],
)
def test_a_case_clash_with_a_line_refused_for_another_key_is_in_the_same_400(
    config: VertexAIFilesConfig, second_line: tuple[str, ...], refused_keys: tuple[str, ...]
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    entries: Final = [
        _schema_entry(_string_properties_schema("@type", "name")),
        _schema_entry(_string_properties_schema(*second_line)),
    ]

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)
    problems: Final = exc_info.value.message.splitlines()
    assert [problem.split(" could not be converted")[0] for problem in problems] == [
        "Batch input file line 1",
        "Batch input file line 2",
    ]
    assert "keys ['Name'] cannot go in a Vertex AI batch" in problems[1]
    assert "line 1 spelled the same columns ['name']" in problems[1]
    assert all(refused in problems[1] for refused in refused_keys)


def test_keys_bigquery_refuses_are_no_case_clash_on_later_lines(config: VertexAIFilesConfig) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    entries: Final = [_schema_entry(_string_properties_schema(name)) for name in ("@Type", "@type")]

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)
    assert "spelled the same columns" not in exc_info.value.message


def test_a_line_that_cannot_be_converted_ends_the_check_after_the_lines_refused_before_it(
    config: VertexAIFilesConfig,
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    entries: Final = [
        _schema_entry(_string_properties_schema("@type")),
        {"custom_id": "no-body", "method": "POST", "url": "/v1/chat/completions"},
        _schema_entry(_string_properties_schema("a.b")),
    ]

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)
    problems: Final = exc_info.value.message.splitlines()
    assert [problem.split(" could not be converted")[0] for problem in problems] == [
        "Batch input file line 1",
        "Batch input file line 2",
    ]
    assert "keys ['@type']" in problems[0]
    assert "`body` on batch requests must be a JSON object" in problems[1]


def _user_image_messages(url: str) -> list[dict[str, object]]:
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]


def _assistant_image_messages(url: str) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Draw a cat"},
        {"role": "assistant", "content": "Here it is", "images": [{"image_url": {"url": url}}]},
        {"role": "user", "content": "Make it bigger"},
    ]


@pytest.mark.parametrize("image_messages", [_user_image_messages, _assistant_image_messages])
@pytest.mark.respx(assert_all_called=False)
def test_lines_after_a_refused_line_are_checked_until_one_would_fetch_its_media(
    config: VertexAIFilesConfig,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    image_messages: Callable[[str], list[dict[str, object]]],
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "user_url_validation", False)
    gif: Final = httpx.Response(200, content=b"GIF89a", headers={"content-type": "image/gif"})
    host: Final = f"http://images.example/{image_messages.__name__}"
    respx_mock.get(f"{host}/before-the-refused-line").mock(return_value=gif)
    after_the_refused_line: Final = respx_mock.get(f"{host}/after-the-refused-line").mock(return_value=gif)

    def image_entry(url: str) -> dict[str, object]:
        return dict(_chat_entry("gemini-2.5-flash", {"messages": image_messages(url)}))

    entries: Final = [
        image_entry(f"{host}/before-the-refused-line"),
        _schema_entry(_string_properties_schema("@type")),
        _schema_entry(_string_properties_schema("a.b")),
        image_entry(f"{host}/after-the-refused-line"),
        _schema_entry(_string_properties_schema("c.d")),
    ]

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)
    problems: Final = exc_info.value.message.splitlines()
    assert not after_the_refused_line.called
    assert [problem.split(":")[0] for problem in problems] == [
        "Batch input file line 2 could not be converted to a Vertex AI request",
        "Batch input file line 3 could not be converted to a Vertex AI request",
        "Batch input file line 4 and the lines after it were not checked, "
        "because checking line 4 would fetch its media",
    ]
    assert "keys ['a.b']" in problems[1]


_CLAUDE_MEDIA_URL: Final = "https://claude-media.example/cat.png"


def _claude_tool_result_image_entry(url: str = _CLAUDE_MEDIA_URL) -> dict[str, object]:
    tool_call: Final = {"id": "call_1", "type": "function", "function": {"name": "get_image", "arguments": "{}"}}
    image: Final = {"type": "image_url", "image_url": {"url": url}}
    return _claude_chat_entry(
        "r2",
        "",
        max_tokens=5,
        messages=[
            {"role": "user", "content": "Fetch the image"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "call_1", "content": [image]},
        ],
    )


def _claude_function_result_image_entry(url: str) -> dict[str, object]:
    function_call: Final = {"name": "get_image", "arguments": "{}"}
    image: Final = {"type": "image_url", "image_url": {"url": url}}
    return _claude_chat_entry(
        "r2",
        "",
        max_tokens=5,
        messages=[
            {"role": "user", "content": "Fetch the image"},
            {"role": "assistant", "content": None, "function_call": function_call},
            {"role": "function", "name": "get_image", "content": [image]},
        ],
    )


def _claude_responses_image_entry() -> dict[str, object]:
    image: Final = {"type": "input_image", "image_url": _CLAUDE_MEDIA_URL}
    body: Final = {
        "model": "claude-sonnet-4-6",
        "max_output_tokens": 5,
        "input": [{"role": "user", "content": [image]}],
    }
    return _responses_entry(body, custom_id="r2")


def _claude_content_entry(part: Mapping[str, object]) -> dict[str, object]:
    return _claude_chat_entry("r2", "", max_tokens=5, messages=[{"role": "user", "content": [dict(part)]}])


def _refused_then(line_2: Mapping[str, object]) -> list[Mapping[str, object]]:
    return [_schema_entry(_string_properties_schema("@type")), line_2, _claude_chat_entry(None, "hi", max_tokens=5)]


@pytest.mark.parametrize(
    "line_2",
    [
        pytest.param(_claude_content_entry({"type": "image_url", "image_url": {"url": _CLAUDE_MEDIA_URL}}), id="image"),
        pytest.param(
            _claude_content_entry({"type": "file", "file": {"file_data": "https://claude-media.example/doc.pdf"}}),
            id="file_data",
        ),
        pytest.param(_claude_tool_result_image_entry(), id="tool_result_image"),
        pytest.param(_claude_responses_image_entry(), id="responses_image"),
        pytest.param(
            _claude_content_entry({"type": "image_url", "image_url": {"url": "httpS://claude-media.example/cat.png"}}),
            id="mixed_case_scheme_image",
        ),
        pytest.param(
            _claude_content_entry({"type": "file", "file": {"file_data": "httpS://claude-media.example/doc.pdf"}}),
            id="mixed_case_scheme_file_data",
        ),
        pytest.param(
            _claude_tool_result_image_entry("httpS://claude-media.example/cat.png"),
            id="mixed_case_scheme_tool_result_image",
        ),
        pytest.param(
            _claude_function_result_image_entry("httpS://claude-media.example/cat.png"),
            id="mixed_case_scheme_function_result_image",
        ),
        pytest.param(
            _claude_content_entry({"type": "image_url", "image_url": {"url": "gs://my-bucket/photo"}}),
            id="gcs_image_without_extension",
        ),
    ],
)
@pytest.mark.respx(assert_all_called=False)
def test_a_claude_line_after_a_refused_line_stops_the_check_without_fetching_its_media(
    config: VertexAIFilesConfig,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    line_2: Mapping[str, object],
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "user_url_validation", False)
    media: Final = respx_mock.route(host="claude-media.example").mock(
        return_value=httpx.Response(200, content=b"GIF89a", headers={"content-type": "image/gif"})
    )

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, {"gcs_bucket_name": "my-bucket"}, _refused_then(line_2))
    assert not media.called
    assert [problem.split(":")[0] for problem in exc_info.value.message.splitlines()] == [
        "Batch input file line 1 could not be converted to a Vertex AI request",
        "Batch input file line 2 and the lines after it were not checked, "
        "because checking line 2 would fetch its media",
    ]


def _claude_responses_file_url_entry() -> dict[str, object]:
    file: Final = {"type": "input_file", "file_url": "https://claude-media.example/doc.pdf"}
    body: Final = {"model": "claude-sonnet-4-6", "max_output_tokens": 5, "input": [{"role": "user", "content": [file]}]}
    return _responses_entry(body, custom_id="r2")


def _claude_image_in_role_entry(role: str) -> dict[str, object]:
    image: Final = {"type": "image_url", "image_url": {"url": _CLAUDE_MEDIA_URL}}
    return _claude_chat_entry(
        "r2",
        "",
        max_tokens=5,
        messages=[
            {"role": role, "content": [{"type": "text", "text": "context"}, image]},
            {"role": "user", "content": "hi"},
        ],
    )


@pytest.mark.parametrize(
    "line_2",
    [
        pytest.param(
            _claude_content_entry({"type": "file", "file": {"file_id": "https://claude-media.example/doc.pdf"}}),
            id="https_file_id",
        ),
        pytest.param(
            _claude_content_entry({"type": "image", "source": {"type": "url", "url": _CLAUDE_MEDIA_URL}}),
            id="native_image_url",
        ),
        pytest.param(_claude_responses_file_url_entry(), id="responses_file_url"),
        pytest.param(_claude_image_in_role_entry("assistant"), id="assistant_image"),
        pytest.param(_claude_image_in_role_entry("system"), id="system_image"),
        pytest.param(_claude_image_in_role_entry("developer"), id="developer_image"),
    ],
)
@pytest.mark.respx(assert_all_called=False)
def test_a_claude_line_after_a_refused_line_that_downloads_nothing_is_checked(
    config: VertexAIFilesConfig,
    respx_mock: respx.MockRouter,
    line_2: Mapping[str, object],
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    media: Final = respx_mock.route(host="claude-media.example").mock(return_value=httpx.Response(200))

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, {"gcs_bucket_name": "my-bucket"}, _refused_then(line_2))
    problems: Final = exc_info.value.message.splitlines()
    assert not media.called
    assert [problem.split(":")[0] for problem in problems] == [
        "Batch input file line 1 could not be converted to a Vertex AI request",
        "Batch input file line 3 could not be converted to a Vertex AI request",
    ]
    assert "custom_id is required on Claude lines" in problems[1]


@pytest.mark.respx(assert_all_called=False)
def test_a_claude_line_without_custom_id_after_a_refused_line_reports_that_before_any_download(
    config: VertexAIFilesConfig,
    respx_mock: respx.MockRouter,
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    media: Final = respx_mock.route(host="claude-media.example").mock(return_value=httpx.Response(200))
    image: Final = {"type": "image_url", "image_url": {"url": _CLAUDE_MEDIA_URL}}
    line_2: Final = _claude_chat_entry(None, "", max_tokens=5, messages=[{"role": "user", "content": [image]}])

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, {"gcs_bucket_name": "my-bucket"}, _refused_then(line_2))
    problems: Final = exc_info.value.message.splitlines()
    assert not media.called
    assert [problem.split(":")[0] for problem in problems] == [
        "Batch input file line 1 could not be converted to a Vertex AI request",
        "Batch input file line 2 could not be converted to a Vertex AI request",
    ]
    assert "custom_id is required on Claude lines" in problems[1]


def test_a_claude_line_with_a_non_string_role_after_a_refused_line_reports_the_role_type(
    config: VertexAIFilesConfig,
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    line_2: Final = _claude_chat_entry("r2", "", max_tokens=5, messages=[{"role": ["user"], "content": "hi"}])

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, {"gcs_bucket_name": "my-bucket"}, _refused_then(line_2))
    problems: Final = exc_info.value.message.splitlines()
    assert [problem.split(" could not be converted")[0] for problem in problems] == [
        "Batch input file line 1",
        "Batch input file line 2",
    ]
    assert "Invalid type for 'messages[0].role': expected a string, got list" in problems[1]


def test_a_400_lists_at_most_10_refused_keys_of_a_line_and_counts_the_rest(config: VertexAIFilesConfig) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    names: Final = tuple(f"@key{index:02}" for index in range(25))

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(_string_properties_schema(*names))])
    message: Final = exc_info.value.message
    assert [name for name in names if repr(name) in message] == list(names[:10])
    assert "and 15 more cannot go in a Vertex AI batch" in message


def test_a_400_shows_only_the_start_of_a_key_longer_than_bigquery_allows(config: VertexAIFilesConfig) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    key: Final = "k" * 1_000_000

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(_string_properties_schema(key))])
    assert len(exc_info.value.message) < 2_000
    assert f"{len(key)} characters" in exc_info.value.message


@pytest.mark.parametrize(
    ("names", "listed"),
    [
        (("@type",) * 25, ["Batch input file lines 1, 2, 3, 4, 5, 6, 7, 8, 9, 10"]),
        (tuple(f"@key{index}" for index in range(12)), [f"Batch input file line {line}" for line in range(1, 11)]),
    ],
    ids=["one_problem_on_many_lines", "many_problems"],
)
def test_a_400_for_many_bad_lines_stays_short_and_counts_the_lines_it_does_not_list(
    config: VertexAIFilesConfig, names: tuple[str, ...], listed: list[str]
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(_string_properties_schema(name)) for name in names])
    problems: Final = exc_info.value.message.splitlines()
    assert [problem.split(" could not be converted")[0] for problem in problems[:-1]] == listed
    assert problems[-1] == (
        f"Batch input file has {len(names) - 10} more lines that could not be converted to a Vertex AI request"
    )


def test_long_keys_bigquery_refuses_are_not_kept_in_memory_after_their_uploads_fail(
    config: VertexAIFilesConfig,
) -> None:
    import gc
    import tracemalloc

    def long_key_entry(index: int) -> Mapping[str, object]:
        return _schema_entry(_string_properties_schema(f"{index}" + "k" * 1_000_000))

    assert _upload_status(config, long_key_entry(0)) == 400
    tracemalloc.start(25)
    try:
        statuses: Final = tuple(_upload_status(config, long_key_entry(index)) for index in range(1, 6))
        gc.collect()
        upload_allocations: Final = tracemalloc.take_snapshot().filter_traces(
            (tracemalloc.Filter(True, __file__, all_frames=True),)
        )
        retained: Final = sum(trace.size for trace in upload_allocations.traces)
    finally:
        tracemalloc.stop()

    assert statuses == (400,) * 5
    assert retained < 1_000_000


def _tool_history_entry(arguments: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "custom_id": "request-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "gemini-2.5-flash",
            "messages": [
                {"role": "user", "content": "Who am I?"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": json.dumps(arguments)},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call-1", "content": "Ada"},
            ],
            "tools": [
                {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}
            ],
        },
    }


@pytest.mark.parametrize(
    "entry",
    [
        _chat_entry_with_tool("request-1", "lookup", {"type": "object", "properties": {"@type": {"type": "string"}}}),
        _tool_history_entry({"@type": "person"}),
    ],
    ids=["tool_parameters", "tool_call_arguments"],
)
def test_a_tool_key_bigquery_refuses_answers_400(config: VertexAIFilesConfig, entry: Mapping[str, object]) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    with pytest.raises(VertexAIError, match=r"line 1 .*keys \['@type'\]") as exc_info:
        _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, [entry])
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    ("drop_params", "capital", "ref_problem"),
    [
        (True, {"$ref": "#/properties/city"}, "json_schema refs ['#/properties/city']"),
        (False, {"$ref": "#/$defs/City", "minLength": 2}, "json_schema keys ['minLength'] next to a $ref"),
    ],
    ids=["ref_not_into_defs", "constraint_next_to_a_ref"],
)
def test_one_400_names_a_json_schema_ref_problem_and_every_key_bigquery_refuses(
    config: VertexAIFilesConfig,
    monkeypatch: pytest.MonkeyPatch,
    drop_params: bool,
    capital: Mapping[str, object],
    ref_problem: str,
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "drop_params", False)
    schema: Final = {
        "type": "object",
        "properties": {"capital": capital, "@type": {"type": "string"}},
        "$defs": {"City": {"type": "string"}},
    }

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, "drop_params": drop_params}, [_schema_entry(schema)])
    assert ref_problem in str(exc_info.value)
    assert "keys ['@type']" in str(exc_info.value)


def test_one_400_names_every_json_schema_ref_not_into_defs(config: VertexAIFilesConfig) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    schema: Final = {
        "type": "object",
        "properties": {"a": {"$ref": "#/properties/b"}, "b": {"$ref": "https://example.com/schemas/City"}},
    }

    with pytest.raises(
        VertexAIError, match=re.escape("json_schema refs ['#/properties/b', 'https://example.com/schemas/City']")
    ):
        _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, [_schema_entry(schema)])


@pytest.mark.parametrize(
    ("drop_params", "schema", "listed"),
    [
        (
            True,
            {
                "type": "object",
                "properties": {f"p{index:02}": {"$ref": f"#/properties/q{index:02}"} for index in range(25)},
            },
            tuple(f"#/properties/q{index:02}" for index in range(25)),
        ),
        (
            False,
            {
                "type": "object",
                "properties": {"city": {"$ref": "#/$defs/City", **{f"k{index:02}": 1 for index in range(25)}}},
                "$defs": {"City": {"type": "string"}},
            },
            tuple(f"k{index:02}" for index in range(25)),
        ),
    ],
    ids=["refs_not_into_defs", "keys_next_to_a_ref"],
)
def test_a_400_lists_at_most_10_json_schema_refs_or_keys_next_to_a_ref_and_counts_the_rest(
    config: VertexAIFilesConfig,
    monkeypatch: pytest.MonkeyPatch,
    drop_params: bool,
    schema: Mapping[str, object],
    listed: tuple[str, ...],
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, "drop_params": drop_params}, [_schema_entry(schema)])
    message: Final = exc_info.value.message
    assert [name for name in listed if repr(name) in message] == list(listed[:10])
    assert "and 15 more" in message


def test_rows_sharing_a_json_schema_each_follow_their_own_drop_params(
    config: VertexAIFilesConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "drop_params", False)
    entries: Final = [
        _schema_entry(_ANNOTATED_ANSWER_SCHEMA, drop_params=True),
        _schema_entry(_ANNOTATED_ANSWER_SCHEMA),
    ]

    with pytest.raises(VertexAIError, match=r"line 2 .*\$id.*\$schema.*drop_params"):
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)


def test_drop_params_drops_annotations_inside_properties_named_like_json_schema_keywords(
    config: VertexAIFilesConfig,
) -> None:
    properties: Final = {name: {"type": "string"} for name in ("const", "default", "enum", "example", "examples")}
    annotated: Final = {name: {**schema, "$comment": "a field"} for name, schema in properties.items()}

    assert _uploaded_json_schema(
        config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, {"type": "object", "properties": annotated}
    ) == {"type": "object", "properties": properties}


def test_json_schema_defs_named_like_json_schema_keywords_are_inlined(config: VertexAIFilesConfig) -> None:
    schema: Final = {
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/default"}},
        "$defs": {
            "default": {"type": "object", "properties": {"b": {"$ref": "#/$defs/enum"}}},
            "enum": {"type": "string"},
        },
    }

    assert _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, schema) == {
        "type": "object",
        "properties": {"a": {"type": "object", "properties": {"b": {"type": "string"}}}},
    }


_GOOGLE_MAPS_TOOLS: Final = ({"googleMaps": {"enableWidget": False}},)


def test_a_json_schema_sent_with_the_google_maps_tool_reaches_vertex_inlined(config: VertexAIFilesConfig) -> None:
    schema: Final = {
        "type": "object",
        "properties": {"home": {"$ref": "#/$defs/Address"}},
        "$defs": {"Address": {"type": "object", "properties": {"city": {"type": "string"}}}},
    }

    (row,) = _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(schema, tools=list(_GOOGLE_MAPS_TOOLS))])

    assert _request_of(row)["generationConfig"]["responseFormat"]["text"]["schema"] == {
        "type": "object",
        "properties": {"home": {"type": "object", "properties": {"city": {"type": "string"}}}},
    }


def test_a_case_variant_in_a_google_maps_row_schema_is_no_clash_with_a_plain_row_schema(
    config: VertexAIFilesConfig,
) -> None:
    entries: Final = [
        _schema_entry(_string_properties_schema("name")),
        _schema_entry(_string_properties_schema("Name"), tools=list(_GOOGLE_MAPS_TOOLS)),
    ]

    rows: Final = _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)

    assert _request_of(rows[1])["generationConfig"]["responseFormat"]["text"]["schema"] == (
        _string_properties_schema("Name")
    )


def test_drop_params_keeps_json_schema_literals_whole_while_dropping_annotations(config: VertexAIFilesConfig) -> None:
    answer: Final = {
        "type": "object",
        "const": {"name": "Paris"},
        "enum": [{"name": "Paris"}],
        "default": {"name": "Paris"},
    }
    schema: Final = {"type": "object", "properties": {"answer": {**answer, "$comment": "a city"}}}

    assert _uploaded_json_schema(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, schema) == {
        "type": "object",
        "properties": {"answer": answer},
    }


_CITY_SCHEMA: Final = MappingProxyType(
    {
        "type": "object",
        "properties": {"city": {"type": "string"}, "population": {"type": "integer"}},
        "required": ["city", "population"],
    }
)


_OPTIONAL_TAGS: Final = MappingProxyType(
    {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}], "title": "Tags"}
)
_OPTIONAL_TAGS_ALIGNED: Final = MappingProxyType(
    {
        "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null", "items": {"type": "string"}}],
        "title": "Tags",
    }
)


def _object_schema(properties: Mapping[str, object], **keywords: object) -> Mapping[str, object]:
    return {"type": "object", "properties": dict(properties), **keywords}


def _tags_schema(item_property: str) -> Mapping[str, object]:
    return _object_schema(
        {"tags": {"type": "array", "items": _object_schema({item_property: {"type": "string"}})}}
    )


def _x_any_of_schema(*first_option_keywords: tuple[str, object]) -> Mapping[str, object]:
    return _object_schema({"x": {"anyOf": [{"type": "string", **dict(first_option_keywords)}, {"type": "integer"}]}})


def _batch_entry(schema: Mapping[str, object] | None) -> Mapping[str, object]:
    return dict(_chat_entry("gemini-2.5-flash", {})) if schema is None else _schema_entry(schema)


@pytest.mark.parametrize(
    ("schemas", "clash"),
    [
        ((_ANSWER_SCHEMA, _CITY_SCHEMA), (2, 1, "properties.city", 1)),
        (
            (_object_schema({"answer": {"type": "string"}, "country": {"type": "string"}}), _ANSWER_SCHEMA),
            (2, 1, "properties.country", 2),
        ),
        (
            (_ANSWER_SCHEMA, _object_schema({"answer": {"type": "string", "description": "a city"}})),
            (2, 1, "properties.answer.description", 1),
        ),
        ((_object_schema({"answer": {"type": "string"}}, description="d"), _ANSWER_SCHEMA), (2, 1, "description", 2)),
        (
            (_object_schema({"n": {"type": "integer"}}), _object_schema({"n": {"type": "integer", "minimum": 0}})),
            (2, 1, "properties.n.minimum", 1),
        ),
        ((_tags_schema("a"), _tags_schema("b")), (2, 1, "properties.tags.items.properties.b", 1)),
        ((_x_any_of_schema(), _x_any_of_schema(("maxLength", 5))), (2, 1, "properties.x.anyOf[].maxLength", 1)),
        ((_ANSWER_SCHEMA, None, _ANSWER_SCHEMA, _CITY_SCHEMA), (4, 1, "properties.city", 1)),
        ((_ANSWER_SCHEMA, {**_ANSWER_SCHEMA, "additionalProperties": False}), (2, 1, "additionalProperties", 1)),
        (
            (_ANSWER_SCHEMA, _object_schema({"answer": {"type": "string", "readOnly": True}})),
            (2, 1, "properties.answer.readOnly", 1),
        ),
        (
            (_object_schema({"answer": {"type": "string", "nullable": True}}), _ANSWER_SCHEMA),
            (2, 1, "properties.answer.nullable", 2),
        ),
        (
            (
                _object_schema({"tags": {"type": "array", "items": {"type": "string"}}}),
                _object_schema({"tags": {"type": "array", "items": {"type": "string"}, "minContains": 1}}),
            ),
            (2, 1, "properties.tags.minContains", 1),
        ),
    ],
    ids=[
        "different_properties",
        "later_row_lacks_a_property",
        "property_description_on_one_row",
        "top_level_description_on_one_row",
        "minimum_on_one_row",
        "different_array_item_properties",
        "any_of_option_keyword_on_one_row",
        "clash_after_plain_and_repeated_rows",
        "additional_properties_on_one_row",
        "read_only_on_one_row",
        "nullable_on_the_first_row_only",
        "min_contains_on_one_row",
    ],
)
def test_json_schemas_the_batch_merge_breaks_answer_400_naming_both_lines(
    config: VertexAIFilesConfig,
    schemas: Sequence[Mapping[str, object] | None],
    clash: tuple[int, int, str, int],
) -> None:
    """Vertex loads a batch file into one BigQuery table, so each row's schema gains a null for every key another
    row's schema sets, and Vertex then fails every row with 'Invalid response_json_schema'"""
    line, earlier_line, path, nulled_line = clash
    nulled: Final = "this line's json_schema" if nulled_line == line else "that json_schema"

    with pytest.raises(
        VertexAIError,
        match=rf"^Batch input file line {line} could not be converted to a Vertex AI request: .* json_schema on line "
        rf"{earlier_line}, .* set {re.escape(path)} to null in {nulled},",
    ) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_batch_entry(schema) for schema in schemas])
    assert exc_info.value.status_code == 400


def test_a_responses_row_json_schema_the_batch_merge_breaks_answers_400(config: VertexAIFilesConfig) -> None:
    responses_entry: Final = _responses_entry(
        {
            "model": "gemini-2.5-flash",
            "input": "hi",
            "text": {"format": {"type": "json_schema", "name": "city", "schema": dict(_CITY_SCHEMA)}},
        }
    )

    with pytest.raises(VertexAIError, match=r"line 2 .* line 1, .* set properties\.city to null") as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(_ANSWER_SCHEMA), responses_entry])
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    ("schemas", "path", "kinds"),
    [
        (
            (_object_schema({"notes": {"type": "string"}}), _object_schema({"notes": {"type": ["string", "null"]}})),
            "properties.notes.type",
            ("a single value", "a list"),
        ),
        (
            (
                {**_ANSWER_SCHEMA, "additionalProperties": False},
                {**_ANSWER_SCHEMA, "additionalProperties": {"type": "string"}},
            ),
            "additionalProperties",
            ("a single value", "an object"),
        ),
        (
            (
                _object_schema({"tags": {"type": "array", "items": {"type": "string"}}}),
                _object_schema({"tags": {"type": "array", "items": True}}),
            ),
            "properties.tags.items",
            ("an object", "a single value"),
        ),
        (
            (
                _object_schema({"answer": {"type": "object", "default": {"city": "Paris"}}}),
                _object_schema({"answer": {"type": "object", "default": {"city": {"name": "Paris"}}}}),
            ),
            "properties.answer.default.city",
            ("a single value", "an object"),
        ),
        (
            (
                _object_schema({"answer": {"type": "string", "examples": ["Paris"]}}),
                _object_schema({"answer": {"type": "string", "examples": [{"name": "Paris"}]}}),
            ),
            "properties.answer.examples[]",
            ("a single value", "an object"),
        ),
        (
            (
                _object_schema({"answer": {"type": "string", "not": {"enum": ["x"]}}}),
                _object_schema({"answer": {"type": "string", "not": {"enum": [{"name": "x"}]}}}),
            ),
            "properties.answer.not.enum[]",
            ("a single value", "an object"),
        ),
    ],
    ids=[
        "type_list_beside_type_name",
        "schema_beside_boolean_additional_properties",
        "boolean_beside_schema_items",
        "object_beside_text_inside_a_default",
        "object_beside_text_in_an_examples_list",
        "object_beside_text_under_not",
    ],
)
def test_json_schemas_giving_one_key_different_kinds_of_value_answer_400(
    config: VertexAIFilesConfig, schemas: Sequence[Mapping[str, object]], path: str, kinds: tuple[str, str]
) -> None:
    """BigQuery cannot load one column as a list or object on one row and a single value on another, so Vertex
    failed the whole batch at import with 'Repeated field must be imported as a JSON array' or 'Flat value specified
    for record field'"""
    earlier_kind, kind = kinds

    with pytest.raises(
        VertexAIError,
        match=rf"^Batch input file line 2 .* json_schema on line 1, .* where {re.escape(path)} is {earlier_kind} on "
        rf"that line and {kind} on this one, and BigQuery then fails the whole batch",
    ) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(schema) for schema in schemas])
    assert exc_info.value.status_code == 400


def test_a_null_value_never_hides_a_later_kind_clash_at_the_same_key(config: VertexAIFilesConfig) -> None:
    defaults: Final = (None, {"city": "Paris"}, "Paris")
    entries: Final = [
        _schema_entry(_object_schema({"answer": {"type": "string", "default": default}})) for default in defaults
    ]

    with pytest.raises(
        VertexAIError,
        match=r"^Batch input file line 3 .* json_schema on line 2, .* where properties\.answer\.default is an object "
        r"on that line and a single value on this one",
    ):
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)


def test_a_line_refused_for_another_reason_still_has_its_json_schema_clash_listed(config: VertexAIFilesConfig) -> None:
    entries: Final = [_schema_entry(_string_properties_schema("a.b")), _schema_entry(_ANSWER_SCHEMA)]

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)

    first, second = exc_info.value.message.splitlines()[:2]
    assert first.startswith("Batch input file line 1 could not be converted to a Vertex AI request: keys ['a.b']")
    assert second.startswith(
        "Batch input file line 2 could not be converted to a Vertex AI request: its json_schema cannot share a "
        "Vertex AI batch with the json_schema on line 1,"
    )


def test_every_line_whose_json_schema_the_batch_merge_breaks_is_listed_in_one_400(
    config: VertexAIFilesConfig,
) -> None:
    entries: Final = [_schema_entry(schema) for schema in (_ANSWER_SCHEMA, _CITY_SCHEMA, _ANSWER_SCHEMA, _CITY_SCHEMA)]

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)

    assert exc_info.value.status_code == 400
    assert exc_info.value.message.startswith(
        "Batch input file lines 2, 4 could not be converted to a Vertex AI request: its json_schema cannot share a "
        "Vertex AI batch with the json_schema on line 1,"
    )
    assert "\n" not in exc_info.value.message


def test_google_maps_rows_whose_json_schemas_the_batch_merge_breaks_answer_400(config: VertexAIFilesConfig) -> None:
    entries: Final = [_schema_entry(schema, tools=list(_GOOGLE_MAPS_TOOLS)) for schema in (_ANSWER_SCHEMA, _CITY_SCHEMA)]

    with pytest.raises(VertexAIError, match=r"line 2 .* line 1, .* set properties\.city to null") as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)
    assert exc_info.value.status_code == 400


def _google_maps_json_object_entry() -> Mapping[str, object]:
    return dict(
        _chat_entry(
            "gemini-2.5-flash", {"response_format": {"type": "json_object"}, "tools": list(_GOOGLE_MAPS_TOOLS)}
        )
    )


@pytest.mark.parametrize(
    ("schema_first", "message_start"),
    [
        (True, "Batch input file line 2 could not be converted to a Vertex AI request: it asks for JSON with no"),
        (False, "Batch input file line 2 could not be converted to a Vertex AI request: its json_schema cannot share"),
    ],
    ids=["schema_row_first", "json_object_row_first"],
)
def test_a_google_maps_json_object_row_beside_a_google_maps_json_schema_row_answers_400(
    config: VertexAIFilesConfig, schema_first: bool, message_start: str
) -> None:
    """A Maps row asking for JSON with no schema shares the responseFormat column with a Maps schema row, so its
    schema loads as null and Vertex failed it with 'schema at top-level must be a boolean or an object'"""
    schema_entry: Final = _schema_entry(_ANSWER_SCHEMA, tools=list(_GOOGLE_MAPS_TOOLS))
    json_object_entry: Final = _google_maps_json_object_entry()
    entries: Final = [schema_entry, json_object_entry] if schema_first else [json_object_entry, schema_entry]

    with pytest.raises(VertexAIError) as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)

    assert exc_info.value.status_code == 400
    assert exc_info.value.message.startswith(message_start)
    assert "line 1" in exc_info.value.message


def test_google_maps_json_object_rows_without_any_json_schema_row_upload(config: VertexAIFilesConfig) -> None:
    rows: Final = _uploaded_rows(
        config, _GEMINI_DEPLOYMENT, [_google_maps_json_object_entry(), _google_maps_json_object_entry()]
    )

    assert len(rows) == 2


def test_a_google_maps_row_json_schema_never_merges_with_a_plain_row_json_schema(config: VertexAIFilesConfig) -> None:
    entries: Final = [_schema_entry(_ANSWER_SCHEMA), _schema_entry(_CITY_SCHEMA, tools=list(_GOOGLE_MAPS_TOOLS))]

    rows: Final = _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)

    assert _request_of(rows[0])["generation_config"]["response_json_schema"] == dict(_ANSWER_SCHEMA)
    assert _request_of(rows[1])["generationConfig"]["responseFormat"]["text"]["schema"] == dict(_CITY_SCHEMA)


@pytest.mark.parametrize(
    "schemas",
    [
        (_ANSWER_SCHEMA, _ANSWER_SCHEMA, None, _ANSWER_SCHEMA),
        (
            _object_schema({"x": {"type": "string", "enum": ["a", "b"]}}),
            _object_schema({"x": {"type": "string", "enum": ["c"]}}),
        ),
        (_object_schema({"x": {"type": "string", "enum": ["a"]}}), _object_schema({"x": {"type": "string"}})),
        (_ANSWER_SCHEMA, _object_schema({"answer": {"type": "string"}})),
        (
            _object_schema({"answer": {"type": "string", "description": "a city"}}),
            _object_schema({"answer": {"type": "string", "description": "a country"}}),
        ),
        (
            _object_schema({"x": {"type": "string"}}),
            _object_schema({"x": {"type": "string", "anyOf": [{"type": "string"}]}}),
        ),
        (
            _object_schema({"x": {"type": ["string", "null"]}}),
            _object_schema({"x": {"anyOf": [{"type": "string"}, {"type": "null"}]}}),
        ),
    ],
    ids=[
        "identical_schemas_and_a_plain_row",
        "different_enum_values",
        "enum_on_one_row",
        "required_on_one_row",
        "different_descriptions",
        "any_of_on_one_row",
        "type_list_beside_any_of",
    ],
)
def test_json_schemas_the_batch_merge_keeps_valid_upload_unchanged(
    config: VertexAIFilesConfig, schemas: Sequence[Mapping[str, object] | None]
) -> None:
    rows: Final = TypeAdapter(list[dict[str, object]]).validate_python(
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_batch_entry(schema) for schema in schemas])
    )
    schema_configs: Final = [
        TypeAdapter(dict[str, object]).validate_python(_request_of(row).get("generation_config", {})) for row in rows
    ]

    assert [schema_config.get("response_json_schema") for schema_config in schema_configs] == [
        None if schema is None else dict(schema) for schema in schemas
    ]


@pytest.mark.parametrize(
    ("field", "uploaded_field"),
    [
        (_OPTIONAL_TAGS, _OPTIONAL_TAGS_ALIGNED),
        (
            {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
            {
                "anyOf": [
                    {"type": "string", "items": {"type": "string"}},
                    {"type": "array", "items": {"type": "string"}},
                ]
            },
        ),
        (
            {"anyOf": [{"type": "string", "format": "date-time"}, {"type": "null"}]},
            {"anyOf": [{"type": "string", "format": "date-time"}, {"type": "null", "format": "date-time"}]},
        ),
        (
            {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string", "maxLength": 3}]},
            {
                "oneOf": [
                    {"type": "integer", "minimum": 0, "maxLength": 3},
                    {"type": "string", "maxLength": 3, "minimum": 0},
                ]
            },
        ),
        (
            {"type": "array", "prefixItems": [{"type": "string", "format": "date"}, {"type": "integer", "minimum": 1}]},
            {
                "type": "array",
                "prefixItems": [
                    {"type": "string", "format": "date", "minimum": 1},
                    {"type": "integer", "minimum": 1, "format": "date"},
                ],
            },
        ),
        (
            {
                "anyOf": [
                    {
                        "type": "array",
                        "items": {
                            "anyOf": [{"type": "array", "items": {"type": "integer", "minimum": 1}}, {"type": "null"}]
                        },
                    },
                    {"type": "null"},
                ]
            },
            {
                "anyOf": [
                    {
                        "type": "array",
                        "items": {
                            "anyOf": [
                                {"type": "array", "items": {"type": "integer", "minimum": 1}},
                                {"type": "null", "items": {"type": "integer", "minimum": 1}},
                            ]
                        },
                    },
                    {"type": "null", "items": {}},
                ]
            },
        ),
        (
            {"anyOf": [{"type": "string", "description": "a name"}, {"type": "integer", "description": "an id"}]},
            {"anyOf": [{"type": "string", "description": "a name"}, {"type": "integer", "description": "an id"}]},
        ),
        (
            {"anyOf": [{"type": "string", "default": None}, {"type": "object", "default": {"city": "Paris"}}]},
            {"anyOf": [{"type": "string", "default": None}, {"type": "object", "default": {"city": "Paris"}}]},
        ),
        (
            {"anyOf": [{"type": "array", "prefixItems": None}, {"type": "array", "prefixItems": [{"type": "string"}]}]},
            {"anyOf": [{"type": "array", "prefixItems": None}, {"type": "array", "prefixItems": [{"type": "string"}]}]},
        ),
        (
            {
                "anyOf": [
                    {"type": "string", "format": "date", "title": "Due", "description": "A date"},
                    {"type": "integer"},
                ]
            },
            {
                "anyOf": [
                    {"type": "string", "format": "date", "title": "Due", "description": "A date"},
                    {"type": "integer", "format": "date", "title": "", "description": ""},
                ]
            },
        ),
        (
            {"anyOf": [{"type": "string", "readOnly": True, "nullable": True}, {"type": "integer"}]},
            {
                "anyOf": [
                    {"type": "string", "readOnly": True, "nullable": True},
                    {"type": "integer", "readOnly": False, "nullable": False},
                ]
            },
        ),
        (
            {
                "anyOf": [
                    {"type": "array", "contains": {"type": "string"}, "minContains": 1, "maxContains": 3},
                    {"type": "null"},
                ]
            },
            {
                "anyOf": [
                    {"type": "array", "contains": {"type": "string"}, "minContains": 1, "maxContains": 3},
                    {"type": "null", "minContains": 1, "maxContains": 3},
                ]
            },
        ),
    ],
    ids=[
        "optional_list",
        "string_or_list",
        "optional_datetime",
        "integer_or_string",
        "tuple_items",
        "nested_optional_lists",
        "already_aligned",
        "null_beside_object",
        "null_beside_schema_list",
        "annotations_beside_another_type",
        "read_only_and_nullable",
        "contains_bounds",
    ],
)
def test_a_json_schema_union_gives_each_branch_the_keys_its_siblings_set_that_do_not_apply_to_it(
    config: VertexAIFilesConfig, field: Mapping[str, object], uploaded_field: Mapping[str, object]
) -> None:
    """Vertex loads a batch file into BigQuery, which merges the keys of every anyOf branch, so one Optional[list[str]]
    field failed its row with 'schema at properties.tags.anyOf.1.items must be a boolean or an object'"""
    assert _uploaded_json_schema(
        config, _GEMINI_DEPLOYMENT, {"type": "object", "properties": {"tags": dict(field)}}
    ) == {"type": "object", "properties": {"tags": uploaded_field}}


@pytest.mark.parametrize(
    ("branches", "uploaded_branches"),
    [
        (
            [{"type": "string", "format": "date-time"}, {"type": "string"}],
            [{"type": "string", "format": "date-time"}, {"type": "string", "format": ""}],
        ),
        (
            [{"type": "string", "format": "uri", "minLength": 1}, {"type": "string"}],
            [{"type": "string", "format": "uri", "minLength": 1}, {"type": "string", "format": "", "minLength": 0}],
        ),
        (
            [{"type": "string", "pattern": "^[A-Z]+$"}, {"type": "string"}],
            [{"type": "string", "pattern": "^[A-Z]+$"}, {"type": "string", "pattern": ""}],
        ),
        (
            [
                {"type": "array", "items": {"type": "string"}, "uniqueItems": True, "minItems": 1},
                {"type": "array", "items": {"type": "string"}},
            ],
            [
                {"type": "array", "items": {"type": "string"}, "uniqueItems": True, "minItems": 1},
                {"type": "array", "items": {"type": "string"}, "uniqueItems": False, "minItems": 0},
            ],
        ),
        (
            [{"type": "string", "format": "date-time"}, {"type": "string"}, {"type": "null"}],
            [
                {"type": "string", "format": "date-time"},
                {"type": "string", "format": ""},
                {"type": "null", "format": ""},
            ],
        ),
    ],
    ids=["datetime_or_string", "url_or_string", "pattern_or_string", "set_or_list", "optional_datetime_or_string"],
)
def test_a_json_schema_union_gives_a_branch_of_the_same_type_the_value_that_changes_nothing(
    config: VertexAIFilesConfig, branches: list[dict[str, object]], uploaded_branches: list[dict[str, object]]
) -> None:
    """A `datetime | str` field still failed its row with 'value at properties.when.anyOf.1 must be a string', since a
    copied `format` would stop the plain string branch from taking any string"""
    assert _uploaded_json_schema(
        config, _GEMINI_DEPLOYMENT, {"type": "object", "properties": {"when": {"anyOf": branches}}}
    ) == {"type": "object", "properties": {"when": {"anyOf": uploaded_branches}}}


def test_a_json_schema_optional_object_gives_its_null_branch_the_objects_keys_but_not_its_required_list(
    config: VertexAIFilesConfig,
) -> None:
    address_keys: Final = {
        "title": "Address",
        "description": "A mailing address",
        "properties": {
            "city": {"type": "string", "title": "City"},
            "zip": {"type": "string", "pattern": "^[0-9]{5}$", "examples": ["94133"]},
        },
        "additionalProperties": False,
    }
    address: Final = {"type": "object", **address_keys, "required": ["city"]}
    schema: Final = {"type": "object", "properties": {"address": {"anyOf": [address, {"type": "null"}]}}}

    assert _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, schema) == {
        "type": "object",
        "properties": {
            "address": {
                "anyOf": [
                    address,
                    {
                        "type": "null",
                        "title": "",
                        "description": "",
                        "properties": {
                            "city": {"type": "string", "title": ""},
                            "zip": {"type": "string", "pattern": "^[0-9]{5}$"},
                        },
                        "additionalProperties": False,
                    },
                ]
            }
        },
    }


def test_a_responses_row_json_schema_union_gives_each_branch_the_keys_its_siblings_set(
    config: VertexAIFilesConfig,
) -> None:
    entry: Final = _responses_entry(
        {
            "model": "gemini-2.5-flash",
            "input": "hi",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "post",
                    "schema": {"type": "object", "properties": {"tags": dict(_OPTIONAL_TAGS)}},
                }
            },
        }
    )

    (row,) = TypeAdapter(tuple[dict[str, object]]).validate_python(_uploaded_rows(config, _GEMINI_DEPLOYMENT, [entry]))

    assert TypeAdapter(dict[str, object]).validate_python(_request_of(row)["generation_config"])[
        "response_json_schema"
    ] == {"type": "object", "properties": {"tags": _OPTIONAL_TAGS_ALIGNED}}


_UNMERGEABLE_PET: Final = MappingProxyType(
    {
        "anyOf": [
            {"type": "object", "properties": {"bark": {"type": "boolean"}}},
            {"type": "object", "properties": {"meow": {"type": "boolean"}}},
        ]
    }
)


@pytest.mark.parametrize(
    "field",
    [
        dict(_UNMERGEABLE_PET),
        {"anyOf": [{}, {"type": "null"}]},
        {"anyOf": [{"type": ["string", "null"]}, {"type": "integer"}]},
        {"anyOf": [{"type": "array", "items": True}, {"type": "array", "items": {"type": "string"}}]},
        {"anyOf": [True, {"type": "string"}]},
        {"anyOf": [{"type": "string", "maxLength": 3}, {"type": "string"}]},
        {
            "anyOf": [
                {"type": "object", "properties": {"format": {"type": "string"}}},
                {"type": "object", "properties": {}},
            ]
        },
    ],
    ids=[
        "objects_with_different_properties",
        "untyped_branch",
        "type_list_beside_type_name",
        "boolean_items_beside_schema_items",
        "boolean_branch_beside_schema_branch",
        "bound_with_no_value_that_changes_nothing",
        "objects_with_a_property_named_like_a_keyword",
    ],
)
def test_a_json_schema_union_bigquery_cannot_merge_goes_as_is_even_with_drop_params(
    config: VertexAIFilesConfig, field: Mapping[str, object]
) -> None:
    schema: Final = {"type": "object", "properties": {"pet": field}}

    assert _uploaded_json_schema(config, {**_GEMINI_DEPLOYMENT, "drop_params": True}, schema) == schema


def test_a_file_with_a_json_schema_union_bigquery_cannot_merge_still_uploads_every_row(
    config: VertexAIFilesConfig,
) -> None:
    unmergeable: Final = {"type": "object", "properties": {"pet": dict(_UNMERGEABLE_PET)}}
    plain_entry: Final = dict(_chat_entry("gemini-2.5-flash", {}))
    entries: Final = (plain_entry, _schema_entry(unmergeable), plain_entry)

    rows: Final = TypeAdapter(tuple[dict[str, object], ...]).validate_python(
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, entries)
    )

    assert [
        TypeAdapter(dict[str, object])
        .validate_python(_request_of(row).get("generation_config", {}))
        .get("response_json_schema")
        for row in rows
    ] == [None, unmergeable, None]


def test_a_json_schema_union_that_grows_past_the_inlining_budget_once_aligned_goes_as_is(
    config: VertexAIFilesConfig,
) -> None:
    lines: Final = {f"line_{index}": {"type": "string", "description": "x" * 100} for index in range(1000)}
    address: Final = {"type": "object", "properties": lines}
    schema: Final = {"type": "object", "properties": {"address": {"anyOf": [address, *[{"type": "null"}] * 300]}}}

    assert _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, schema) == schema


def test_a_json_schema_union_counts_escaped_json_bytes_against_the_growth_budget(
    config: VertexAIFilesConfig,
) -> None:
    from litellm.litellm_core_utils.prompt_templates.common_utils import DEFS_MAX_INLINED_BYTES

    fields: Final = {f"{'я' * 100}{index}": {"type": "string"} for index in range(1000)}
    null_branches: Final = DEFS_MAX_INLINED_BYTES // len(json.dumps({"properties": fields})) + 1
    branches: Final = [{"type": "object", "properties": fields}, *[{"type": "null"}] * null_branches]
    schema: Final = {"type": "object", "properties": {"value": {"anyOf": branches}}}

    assert _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, schema) == schema


def test_a_small_json_schema_union_that_would_grow_past_the_budget_goes_as_is_without_building_it(
    config: VertexAIFilesConfig,
) -> None:
    import tracemalloc

    fields: Final = {f"field_{index}": {"type": "string"} for index in range(1500)}
    branches: Final = [{"type": "object", "properties": fields}, *[{"type": "null", "properties": {}}] * 1500]
    schema: Final = {"type": "object", "properties": {"value": {"anyOf": branches}}}

    tracemalloc.start()
    try:
        uploaded: Final = _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, schema)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert uploaded == schema
    assert peak_bytes < 32 * 1024 * 1024


def test_a_json_schema_nested_past_the_recursion_cap_answers_400_for_its_nesting(config: VertexAIFilesConfig) -> None:
    from functools import reduce

    from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    nested: Final = reduce(
        lambda inner, _: {"type": "array", "items": inner}, range(DEFAULT_MAX_RECURSE_DEPTH), dict(_OPTIONAL_TAGS)
    )
    schema: Final = {"type": "object", "properties": {"grid": nested}}

    with pytest.raises(VertexAIError, match=r"line 1 .*keys nest \d+ levels deep") as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [_schema_entry(schema)])
    assert exc_info.value.status_code == 400


def _object_or_null_union(fields: Mapping[str, object], null_branches: int) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {
            "value": {"anyOf": [{"type": "object", "properties": dict(fields)}, *[{"type": "null"}] * null_branches]}
        },
    }


def _union_of_long_fields(field_count: int, seed: int) -> dict[str, object]:
    fields: Final = {
        f"field_{seed}_{index}": {"type": "string", "description": "x" * 4000} for index in range(field_count)
    }
    return _object_or_null_union(fields, null_branches=1)


def _union_that_grows_past_the_cached_size_once_aligned(seed: int) -> dict[str, object]:
    fields: Final = {
        f"field_{seed}_{index}".ljust(150, "_"): {"type": "string", "description": "x" * 6290} for index in range(10)
    }
    return _object_or_null_union(fields, null_branches=5)


@pytest.mark.parametrize(
    "union",
    [
        functools.partial(_union_of_long_fields, 17),
        functools.partial(_union_of_long_fields, 36),
        _union_that_grows_past_the_cached_size_once_aligned,
    ],
    ids=[
        "schema_just_over_the_cached_size",
        "schema_over_twice_the_cached_size",
        "schema_that_grows_past_the_cached_size_once_aligned",
    ],
)
def test_aligned_json_schemas_a_worker_keeps_between_uploads_stay_small(
    config: VertexAIFilesConfig, union: Callable[[int], dict[str, object]]
) -> None:
    import gc
    import tracemalloc

    _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, union(-1))
    gc.collect()
    tracemalloc.start(16)
    try:
        for seed in range(8):
            _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, union(seed))
        gc.collect()
        snapshot: Final = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()

    vertex_files_code: Final = tracemalloc.Filter(True, "*/litellm/llms/vertex_ai/files/*", all_frames=True)
    assert sum(trace.size for trace in snapshot.filter_traces((vertex_files_code,)).traces) < 1024 * 1024


def _object_defaulting_to_new_keys(seed: int) -> dict[str, object]:
    return {"type": "object", "default": {f"key_{seed}_{index}": 0 for index in range(1100)}}


def _union_of_new_keys(seed: int) -> dict[str, object]:
    return _object_or_null_union({f"key_{seed}_{index}": {"type": "integer"} for index in range(300)}, null_branches=1)


def test_uploads_with_new_keys_stop_adding_to_what_a_worker_keeps(config: VertexAIFilesConfig) -> None:
    import gc
    import tracemalloc

    tracemalloc.start(16)
    try:
        for seed in range(8):
            _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, _object_defaulting_to_new_keys(seed))
        _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, _union_of_new_keys(8))
        gc.collect()
        before: Final = tracemalloc.take_snapshot()
        _uploaded_json_schema(config, _GEMINI_DEPLOYMENT, _union_of_new_keys(9))
        gc.collect()
        after: Final = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()

    vertex_files_code: Final = (tracemalloc.Filter(True, "*/litellm/llms/vertex_ai/files/*", all_frames=True),)
    growth: Final = after.filter_traces(vertex_files_code).compare_to(
        before.filter_traces(vertex_files_code), "filename"
    )
    assert sum(stat.count_diff for stat in growth) < 100


@pytest.mark.parametrize("allowed", [("logprobs",), ("top_logprobs",), ("logprobs", "top_logprobs")])
def test_batch_row_keeps_flagged_logprobs_only_when_the_row_allows_them(
    allowed: Sequence[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(litellm.model_cost, "vertex_ai/gemini-zeta-9", {"supports_logprobs": False})
    knobs: Final = {"logprobs": True, "top_logprobs": 3, "drop_params": True}

    (allowed_row, dropped_row) = _wrap_entries(
        [
            _chat_entry("gemini-zeta-9", {**knobs, "allowed_openai_params": list(allowed)}),
            _chat_entry("gemini-zeta-9", knobs),
        ]
    )

    assert _generation_config(allowed_row) == {"max_output_tokens": 5, "responseLogprobs": True, "logprobs": 3}
    assert _generation_config(dropped_row) == {"max_output_tokens": 5}


def _generation_config_of(row: Mapping[str, object]) -> dict[str, object]:
    return TypeAdapter(dict[str, object]).validate_python(_request_of(row)["generationConfig"])


def test_batch_row_asking_for_n_image_candidates_uploads_with_n_beside_a_plain_row(
    config: VertexAIFilesConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    (image_row, plain_row) = _uploaded_rows(
        config,
        _GEMINI_DEPLOYMENT,
        [
            dict(_chat_entry("gemini-2.5-flash", {"modalities": ["image", "text"], "n": 2})),
            dict(_chat_entry("gemini-2.5-flash", {})),
        ],
    )

    assert _generation_config_of(image_row)["candidate_count"] == 2
    assert _generation_config_of(plain_row) == {"max_output_tokens": 5}


@pytest.mark.parametrize(
    ("globally", "deployment_params", "row_params"),
    [(True, {}, {}), (False, {"drop_params": True}, {}), (False, {}, {"drop_params": True})],
    ids=["global", "deployment", "row"],
)
def test_drop_params_drops_n_from_a_batch_row_asking_for_image_candidates(
    config: VertexAIFilesConfig,
    monkeypatch: pytest.MonkeyPatch,
    globally: bool,
    deployment_params: Mapping[str, object],
    row_params: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", globally)
    entry: Final = dict(_chat_entry("gemini-2.5-flash", {"modalities": ["image", "text"], "n": 2, **row_params}))

    (row,) = _uploaded_rows(config, {**_GEMINI_DEPLOYMENT, **deployment_params}, [entry])

    assert "candidate_count" not in _generation_config_of(row)


_SYSTEM_VIDEO_MESSAGES: Final = (
    {
        "role": "system",
        "content": [
            {"type": "text", "text": "be terse"},
            {"type": "video_url", "video_url": {"url": "gs://my-bucket/clip.mp4"}},
        ],
    },
    {"role": "user", "content": "hi"},
)


def test_a_gemini_batch_row_with_a_system_video_answers_400_without_drop_params(config, monkeypatch) -> None:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    monkeypatch.setattr(litellm, "drop_params", False)
    entry: Final = dict(_chat_entry("gemini-2.5-flash", {"messages": list(_SYSTEM_VIDEO_MESSAGES)}))

    with pytest.raises(VertexAIError, match=r"line 1 .*system instructions take text only") as exc_info:
        _uploaded_rows(config, _GEMINI_DEPLOYMENT, [entry])
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    ("deployment", "body"),
    [({**_GEMINI_DEPLOYMENT, "drop_params": True}, {}), (_GEMINI_DEPLOYMENT, {"drop_params": True})],
    ids=["deployment", "request"],
)
def test_drop_params_drops_a_system_video_from_a_gemini_batch_row(
    config: VertexAIFilesConfig,
    monkeypatch: pytest.MonkeyPatch,
    deployment: Mapping[str, object],
    body: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    entry: Final = dict(_chat_entry("gemini-2.5-flash", {"messages": list(_SYSTEM_VIDEO_MESSAGES), **body}))

    (row,) = TypeAdapter(tuple[dict[str, object]]).validate_python(_uploaded_rows(config, deployment, [entry]))

    assert _request_of(row)["system_instruction"] == {"parts": [{"text": "be terse"}]}
