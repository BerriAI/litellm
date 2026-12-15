"""
Unit tests for OCI Generative AI embedding transformation.

These tests exercise the transformation layer only — no real OCI calls are made.
"""

import json
import traceback
from datetime import datetime, timezone
from typing import Any, Final
from unittest.mock import MagicMock

import httpx
import pytest


from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.oci.common_utils import OCIError
from litellm.llms.oci.embed.transformation import OCI_EMBED_BATCH_LIMIT, OCIEmbedConfig
from litellm.types.utils import EmbeddingResponse, Usage

# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

COMPARTMENT_ID = "ocid1.compartment.oc1..test"
BASE_PARAMS = {
    "oci_region": "us-ashburn-1",
    "oci_user": "ocid1.user.oc1..test",
    "oci_fingerprint": "aa:bb:cc:dd",
    "oci_tenancy": "ocid1.tenancy.oc1..test",
    "oci_compartment_id": COMPARTMENT_ID,
    "oci_key": "-----BEGIN RSA PRIVATE KEY-----\nfakekey\n-----END RSA PRIVATE KEY-----",
}


class TestOCIEmbedConfig:
    def _config(self) -> OCIEmbedConfig:
        return OCIEmbedConfig()

    # ------------------------------------------------------------------
    # validate_environment
    # ------------------------------------------------------------------

    def test_validate_environment_sets_headers(self):
        cfg = self._config()
        headers = cfg.validate_environment(
            headers={},
            model="oci/cohere.embed-v3.0",
            messages=[],
            optional_params=BASE_PARAMS,
            litellm_params={},
        )
        assert headers["content-type"] == "application/json"
        assert "litellm/" in headers["user-agent"]

    # ------------------------------------------------------------------
    # get_complete_url
    # ------------------------------------------------------------------

    def test_get_complete_url_default_region(self):
        cfg = self._config()
        url = cfg.get_complete_url(
            api_base=None,
            api_key=None,
            model="cohere.embed-v3.0",
            optional_params={"oci_region": "us-chicago-1"},
            litellm_params={},
        )
        assert (
            url
            == "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com/20231130/actions/embedText"
        )

    def test_get_complete_url_respects_api_base(self):
        """api_base is treated as a base URL — the action path is appended."""
        cfg = self._config()
        url = cfg.get_complete_url(
            api_base="https://custom.endpoint.example.com",
            api_key=None,
            model="cohere.embed-v3.0",
            optional_params={},
            litellm_params={},
        )
        assert url == "https://custom.endpoint.example.com/20231130/actions/embedText"

    def test_get_complete_url_strips_trailing_slash(self):
        """Trailing slash is stripped from api_base before appending the action path."""
        cfg = self._config()
        url = cfg.get_complete_url(
            api_base="https://custom.endpoint.example.com/",
            api_key=None,
            model="cohere.embed-v3.0",
            optional_params={},
            litellm_params={},
        )
        assert url == "https://custom.endpoint.example.com/20231130/actions/embedText"

    def test_get_complete_url_full_url_is_not_doubled(self):
        """A fully-formed embedText URL must not have the action path appended twice."""
        cfg = self._config()
        full_url = (
            "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com"
            "/20231130/actions/embedText"
        )
        url = cfg.get_complete_url(
            api_base=full_url,
            api_key=None,
            model="cohere.embed-v3.0",
            optional_params={},
            litellm_params={},
        )
        assert url == full_url

    # ------------------------------------------------------------------
    # transform_embedding_request
    # ------------------------------------------------------------------

    def test_transform_request_single_string(self):
        cfg = self._config()
        result = cfg.transform_embedding_request(
            model="cohere.embed-v3.0",
            input="hello world",
            optional_params={"oci_compartment_id": COMPARTMENT_ID},
            headers={},
        )
        assert result["compartmentId"] == COMPARTMENT_ID
        assert result["servingMode"]["servingType"] == "ON_DEMAND"
        assert result["servingMode"]["modelId"] == "cohere.embed-v3.0"
        assert result["inputs"] == ["hello world"]

    def test_transform_request_list_of_texts(self):
        cfg = self._config()
        texts = ["hello", "world"]
        result = cfg.transform_embedding_request(
            model="cohere.embed-v3.0",
            input=texts,
            optional_params={"oci_compartment_id": COMPARTMENT_ID},
            headers={},
        )
        assert result["inputs"] == texts

    def test_transform_request_with_input_type(self):
        cfg = self._config()
        result = cfg.transform_embedding_request(
            model="cohere.embed-v3.0",
            input=["query"],
            optional_params={
                "oci_compartment_id": COMPARTMENT_ID,
                "input_type": "SEARCH_QUERY",
            },
            headers={},
        )
        assert result["inputType"] == "SEARCH_QUERY"

    def test_transform_request_with_output_dimensions(self):
        cfg = self._config()
        result = cfg.transform_embedding_request(
            model="cohere.embed-v4.0",
            input=["text"],
            optional_params={
                "oci_compartment_id": COMPARTMENT_ID,
                "outputDimensions": 512,
            },
            headers={},
        )
        assert result["outputDimensions"] == 512

    def test_transform_request_dedicated_serving_mode(self):
        cfg = self._config()
        result = cfg.transform_embedding_request(
            model="cohere.embed-v3.0",
            input=["text"],
            optional_params={
                "oci_compartment_id": COMPARTMENT_ID,
                "oci_serving_mode": "DEDICATED",
                "oci_endpoint_id": "ocid1.genaiendpoint.oc1..test",
            },
            headers={},
        )
        assert result["servingMode"]["servingType"] == "DEDICATED"
        assert result["servingMode"]["endpointId"] == "ocid1.genaiendpoint.oc1..test"
        assert "modelId" not in result["servingMode"]

    def test_transform_request_missing_compartment_id_raises(self):
        cfg = self._config()
        with pytest.raises(OCIError) as exc_info:
            cfg.transform_embedding_request(
                model="cohere.embed-v3.0",
                input=["text"],
                optional_params={},
                headers={},
            )
        assert exc_info.value.status_code == 400
        assert "oci_compartment_id" in str(exc_info.value)

    def test_transform_request_batch_limit_exceeded_raises(self):
        cfg = self._config()
        texts = ["text"] * (OCI_EMBED_BATCH_LIMIT + 1)
        with pytest.raises(OCIError) as exc_info:
            cfg.transform_embedding_request(
                model="cohere.embed-v3.0",
                input=texts,
                optional_params={"oci_compartment_id": COMPARTMENT_ID},
                headers={},
            )
        assert exc_info.value.status_code == 400
        assert str(OCI_EMBED_BATCH_LIMIT) in str(exc_info.value)

    def test_transform_request_invalid_serving_mode_raises(self):
        cfg = self._config()
        with pytest.raises(OCIError) as exc_info:
            cfg.transform_embedding_request(
                model="cohere.embed-v3.0",
                input=["text"],
                optional_params={
                    "oci_compartment_id": COMPARTMENT_ID,
                    "oci_serving_mode": "INVALID",
                },
                headers={},
            )
        assert exc_info.value.status_code == 400

    def test_transform_request_none_input_becomes_string(self):
        """Non-list, non-string inputs are coerced to str."""
        cfg = self._config()
        result = cfg.transform_embedding_request(
            model="cohere.embed-v3.0",
            input=42,  # type: ignore
            optional_params={"oci_compartment_id": COMPARTMENT_ID},
            headers={},
        )
        assert result["inputs"] == ["42"]

    # ------------------------------------------------------------------
    # transform_embedding_response
    # ------------------------------------------------------------------

    def _mock_response(self, status_code: int, body: dict) -> httpx.Response:
        return httpx.Response(
            status_code=status_code,
            content=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )

    def test_transform_response_success(self):
        cfg = self._config()
        model_response = EmbeddingResponse()
        raw = self._mock_response(
            200,
            {
                "embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
                "modelId": "cohere.embed-v3.0",
                "modelVersion": "3.0.0",
                # Actual OCI API returns per-input token counts
                "inputTextTokenCounts": [5, 5],
            },
        )
        result = cfg.transform_embedding_response(
            model="cohere.embed-v3.0",
            raw_response=raw,
            model_response=model_response,
            logging_obj=MagicMock(),
            api_key=None,
            request_data={},
            optional_params={},
            litellm_params={},
        )
        assert len(result.data) == 2
        assert result.data[0]["embedding"] == [0.1, 0.2, 0.3]
        assert result.data[1]["index"] == 1
        assert result.model == "cohere.embed-v3.0"
        assert result.usage.prompt_tokens == 10


    def test_transform_response_http_error_raises(self):
        cfg = self._config()
        raw = self._mock_response(401, {"error": "Unauthorized"})
        with pytest.raises(OCIError) as exc_info:
            cfg.transform_embedding_response(
                model="cohere.embed-v3.0",
                raw_response=raw,
                model_response=EmbeddingResponse(),
                logging_obj=MagicMock(),
                api_key=None,
                request_data={},
                optional_params={},
                litellm_params={},
            )
        assert exc_info.value.status_code == 401

    def test_transform_response_invalid_json_raises(self):
        cfg = self._config()
        raw = httpx.Response(
            status_code=200,
            content=b"not-json",
            headers={"content-type": "text/plain"},
        )
        with pytest.raises(OCIError):
            cfg.transform_embedding_response(
                model="cohere.embed-v3.0",
                raw_response=raw,
                model_response=EmbeddingResponse(),
                logging_obj=MagicMock(),
                api_key=None,
                request_data={},
                optional_params={},
                litellm_params={},
            )

    # ------------------------------------------------------------------
    # map_openai_params
    # ------------------------------------------------------------------

    def test_map_openai_params_dimensions(self):
        cfg = self._config()
        result = cfg.map_openai_params(
            non_default_params={"dimensions": 512},
            optional_params={},
            model="cohere.embed-v4.0",
        )
        assert result["outputDimensions"] == 512

    def test_map_openai_params_encoding_format_not_supported(self):
        """encoding_format is not a supported OCI param — it is silently ignored by map_openai_params.

        The litellm framework handles unsupported-param rejection above this layer,
        based on get_supported_openai_params() not including 'encoding_format'.
        """
        cfg = self._config()
        result = cfg.map_openai_params(
            non_default_params={"encoding_format": "float"},
            optional_params={},
            model="cohere.embed-v3.0",
        )
        assert "encoding_format" not in result

    def test_map_openai_params_encoding_format_dropped_silently(self):
        cfg = self._config()
        result = cfg.map_openai_params(
            non_default_params={"encoding_format": "float"},
            optional_params={},
            model="cohere.embed-v3.0",
            drop_params=True,
        )
        assert "encoding_format" not in result

    # ------------------------------------------------------------------
    # env var credential resolution
    # ------------------------------------------------------------------

    def test_env_var_compartment_id(self, monkeypatch):
        monkeypatch.setenv("OCI_COMPARTMENT_ID", "ocid1.compartment.from.env")
        cfg = self._config()
        result = cfg.transform_embedding_request(
            model="cohere.embed-v3.0",
            input=["hello"],
            optional_params={},  # no compartment_id in params
            headers={},
        )
        assert result["compartmentId"] == "ocid1.compartment.from.env"

    def test_explicit_param_overrides_env_var(self, monkeypatch):
        monkeypatch.setenv("OCI_COMPARTMENT_ID", "ocid1.compartment.from.env")
        cfg = self._config()
        result = cfg.transform_embedding_request(
            model="cohere.embed-v3.0",
            input=["hello"],
            optional_params={"oci_compartment_id": "ocid1.compartment.explicit"},
            headers={},
        )
        assert result["compartmentId"] == "ocid1.compartment.explicit"

    def test_env_var_region_used_in_url(self, monkeypatch):
        monkeypatch.setenv("OCI_REGION", "eu-frankfurt-1")
        cfg = self._config()
        url = cfg.get_complete_url(
            api_base=None,
            api_key=None,
            model="cohere.embed-v3.0",
            optional_params={},  # no explicit region
            litellm_params={},
        )
        assert "eu-frankfurt-1" in url


def _transform(raw_response: httpx.Response) -> EmbeddingResponse:
    return OCIEmbedConfig().transform_embedding_response(
        model="cohere.embed-v3.0",
        raw_response=raw_response,
        model_response=EmbeddingResponse(),
        logging_obj=Logging(
            model="cohere.embed-v3.0",
            messages=[],
            stream=False,
            call_type="embedding",
            start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            litellm_call_id="oci-embed-transform",
            function_id="oci-embed-transform",
        ),
        api_key=None,
        request_data={},
        optional_params={},
        litellm_params={},
    )


@pytest.mark.parametrize(
    ("token_fields", "expected_prompt_tokens", "expected_total_tokens"),
    [
        ({"inputTextTokenCounts": [5, 6]}, 11, 11),
        ({"usage": {"promptTokens": 3, "totalTokens": 4}}, 3, 4),
        ({"inputTextTokenCounts": [5, 6], "usage": {"promptTokens": 3, "totalTokens": 4}}, 11, 11),
        ({}, 0, 0),
    ],
)
def test_transform_embedding_response_reads_usage_from_whichever_token_field_is_present(
    token_fields: dict[str, object], expected_prompt_tokens: int, expected_total_tokens: int
):
    response = _transform(
        httpx.Response(
            200,
            json={
                "embeddings": [[0.1, 1], [0.5]],
                "modelId": "cohere.embed-v3.0",
                "modelVersion": "3.0",
                "unknown": "ignored",
                **token_fields,
            },
        )
    )

    assert response.model_dump() == {
        "model": "cohere.embed-v3.0",
        "data": [
            {"object": "embedding", "index": 0, "embedding": [0.1, 1.0]},
            {"object": "embedding", "index": 1, "embedding": [0.5]},
        ],
        "object": "list",
        "usage": {
            "completion_tokens": 0,
            "prompt_tokens": expected_prompt_tokens,
            "total_tokens": expected_total_tokens,
            "completion_tokens_details": None,
            "prompt_tokens_details": None,
        },
    }


@pytest.mark.parametrize("body", [b"null", b"7", b'["leaked payload text"]', b'"leaked payload text"'])
def test_transform_embedding_response_body_that_is_not_an_object_is_a_schema_error(body: bytes):
    with pytest.raises(OCIError) as exc_info:
        _transform(httpx.Response(200, content=body))

    assert exc_info.value.status_code == 500
    assert exc_info.value.message.startswith("OCI embed response does not match expected schema: ")
    assert "leaked payload text" not in exc_info.value.message


def test_transform_embedding_response_object_missing_required_fields_is_a_schema_error():
    with pytest.raises(OCIError) as exc_info:
        _transform(httpx.Response(200, json={"embeddings": [[0.1]]}))

    assert exc_info.value.status_code == 500
    assert exc_info.value.message.startswith("OCI embed response does not match expected schema: ValidationError")


def test_transform_embedding_response_that_fails_validation_keeps_the_reply_out_of_the_error():
    reply_text: Final = "CANARY-REPLY-TEXT"
    with pytest.raises(OCIError) as exc_info:
        _transform(
            httpx.Response(
                200,
                json={"embeddings": [[reply_text]], "modelId": "cohere.embed-v3.0", "modelVersion": "3.0"},
                request=httpx.Request("POST", "https://example.invalid"),
            )
        )

    assert exc_info.value.status_code == 500
    assert exc_info.value.message.startswith("OCI embed response does not match expected schema: ValidationError")
    assert reply_text not in str(exc_info.value)
    assert reply_text not in "".join(traceback.format_exception(exc_info.value))
