"""
Test cases for SageMaker Voyage embedding model integration

This module tests the factory pattern implementation for Voyage embedding models
deployed on AWS SageMaker endpoints, including parameter handling, request/response
transformation, and model type detection.
"""

import json
from typing import Final
from unittest.mock import MagicMock, patch

import httpx2 as httpx
import pytest


import litellm
from litellm import embedding
from litellm.llms.sagemaker.embedding.cohere_transformation import (
    SagemakerCohereEmbeddingConfig,
)
from litellm.llms.sagemaker.embedding.transformation import SagemakerEmbeddingConfig
from litellm.llms.voyage.embedding.transformation import VoyageEmbeddingConfig
from litellm.types.utils import EmbeddingResponse, Usage


class TestSagemakerEmbeddingFactory:
    """Test the factory pattern for SageMaker embedding configurations"""

    def test_get_model_config_voyage_model(self):
        """Test that Voyage models return VoyageEmbeddingConfig"""
        config = SagemakerEmbeddingConfig.get_model_config("voyage-3-5-embedding")

        assert isinstance(config, VoyageEmbeddingConfig)
        assert config.get_supported_openai_params("voyage-3-5-embedding") == [
            "encoding_format",
            "dimensions",
        ]

    def test_get_model_config_hf_model(self):
        """Test that non-Voyage models return base SagemakerEmbeddingConfig"""
        config = SagemakerEmbeddingConfig.get_model_config("sentence-transformers-model")

        assert isinstance(config, SagemakerEmbeddingConfig)
        assert config.get_supported_openai_params("sentence-transformers-model") == []

    def test_get_model_config_case_insensitive(self):
        """Test that model detection is case insensitive"""
        config1 = SagemakerEmbeddingConfig.get_model_config("VOYAGE-3-5-embedding")
        config2 = SagemakerEmbeddingConfig.get_model_config("Voyage-3-5-Embedding")
        config3 = SagemakerEmbeddingConfig.get_model_config("voyage-3-5-embedding")

        assert isinstance(config1, VoyageEmbeddingConfig)
        assert isinstance(config2, VoyageEmbeddingConfig)
        assert isinstance(config3, VoyageEmbeddingConfig)

    def test_get_model_config_cohere_model(self):
        """Cohere SageMaker endpoints route to SagemakerCohereEmbeddingConfig"""
        for endpoint_name in (
            "cohere.embed-multilingual-v3",
            "cohere-embed-english-v3-prod",
            "my-cohere-marketplace-endpoint",
            "COHERE-EMBED-V4",
        ):
            config = SagemakerEmbeddingConfig.get_model_config(endpoint_name)
            assert isinstance(config, SagemakerCohereEmbeddingConfig), endpoint_name


class TestSagemakerCohereEmbeddingConfig:
    """Cohere-specific SageMaker embedding request/response transforms"""

    def setup_method(self):
        self.config = SagemakerCohereEmbeddingConfig()

    MODEL = "cohere.embed-multilingual-v3"

    def test_transform_request_uses_cohere_payload(self):
        """Bug repro: request must use `texts` + `input_type`, not HF `inputs`"""
        result = self.config.transform_embedding_request(
            model=self.MODEL,
            input=["hello"],
            optional_params={"input_type": "search_query"},
            headers={},
        )
        assert "inputs" not in result
        assert result["texts"] == ["hello"]
        assert result["input_type"] == "search_query"

    def test_transform_request_default_input_type(self):
        result = self.config.transform_embedding_request(
            model=self.MODEL,
            input=["hello"],
            optional_params={},
            headers={},
        )
        assert result["texts"] == ["hello"]
        assert result["input_type"] == "search_document"

    def test_transform_request_normalizes_string_input(self):
        result = self.config.transform_embedding_request(
            model=self.MODEL,
            input="hello",
            optional_params={},
            headers={},
        )
        assert result["texts"] == ["hello"]

    def test_transform_request_keeps_max_tokens_and_priority(self):
        result: Final = self.config.transform_embedding_request(
            model="cohere-embed-v4",
            input=["hello"],
            optional_params={"max_tokens": 16, "priority": 5, "truncate": "END"},
            headers={},
        )
        assert result == {
            "texts": ["hello"],
            "input_type": "search_document",
            "max_tokens": 16,
            "priority": 5,
            "truncate": "END",
        }

    def test_map_openai_params_dimensions_to_output_dimension(self):
        params = self.config.map_openai_params(
            non_default_params={"dimensions": 512, "encoding_format": "float"},
            optional_params={},
            model=self.MODEL,
            drop_params=False,
        )
        assert params["output_dimension"] == 512
        assert params["embedding_types"] == ["float"]

    def test_map_openai_params_input_type_from_non_default_params(self):
        params = self.config.map_openai_params(
            non_default_params={"input_type": "search_query"},
            optional_params={},
            model=self.MODEL,
            drop_params=False,
        )
        assert params["input_type"] == "search_query"

    def test_get_optional_params_embeddings_preserves_input_type(self):
        """Exercises get_optional_params_embeddings, not transform in isolation."""
        from litellm.utils import get_optional_params_embeddings

        optional_params = get_optional_params_embeddings(
            model=self.MODEL,
            custom_llm_provider="sagemaker",
            input_type="search_query",
        )
        assert optional_params.get("input_type") == "search_query"

        body = self.config.transform_embedding_request(
            model=self.MODEL,
            input=["hello"],
            optional_params=optional_params,
            headers={},
        )
        assert body["texts"] == ["hello"]
        assert body["input_type"] == "search_query"

    def test_get_optional_params_embeddings_maps_dimensions_without_duplicate(self):
        """dimensions must map to output_dimension only, not also stay as dimensions."""
        from litellm.utils import get_optional_params_embeddings

        optional_params = get_optional_params_embeddings(
            model=self.MODEL,
            custom_llm_provider="sagemaker",
            dimensions=512,
            input_type="search_query",
        )
        assert optional_params.get("output_dimension") == 512
        assert "dimensions" not in optional_params
        assert optional_params.get("input_type") == "search_query"

    def test_transform_response_parses_cohere_payload(self):
        cohere_response = {
            "embeddings": [[0.1, 0.2, 0.3]],
            "meta": {"billed_units": {"input_tokens": 2}},
        }
        mock_response = httpx.Response(
            status_code=200,
            content=json.dumps(cohere_response).encode("utf-8"),
            headers={"content-type": "application/json"},
        )
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"input": ["hello"]}

        result = self.config.transform_embedding_response(
            model=self.MODEL,
            raw_response=mock_response,
            model_response=EmbeddingResponse(),
            logging_obj=logging_obj,
            api_key=None,
            request_data={"texts": ["hello"], "input_type": "search_query"},
            optional_params={},
            litellm_params={},
        )

        assert result.object == "list"
        assert len(result.data) == 1
        assert result.data[0]["embedding"] == [0.1, 0.2, 0.3]
        assert result.usage.prompt_tokens == 2

    def test_transform_response_does_not_double_call_post_call(self):
        """
        Greptile review fix: SageMaker handler already calls
        `logging_obj.post_call` once before invoking
        `transform_embedding_response`. The transform must NOT call it again,
        otherwise callbacks, cost calculators, and log handlers double-fire
        for every Cohere SageMaker embedding call.
        """
        cohere_response = {
            "embeddings": [[0.1, 0.2, 0.3]],
            "meta": {"billed_units": {"input_tokens": 2}},
        }
        mock_response = httpx.Response(
            status_code=200,
            content=json.dumps(cohere_response).encode("utf-8"),
            headers={"content-type": "application/json"},
        )
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"input": ["hello"]}

        self.config.transform_embedding_response(
            model=self.MODEL,
            raw_response=mock_response,
            model_response=EmbeddingResponse(),
            logging_obj=logging_obj,
            api_key=None,
            request_data={"texts": ["hello"], "input_type": "search_query"},
            optional_params={},
            litellm_params={},
        )

        logging_obj.post_call.assert_not_called()


class TestVoyageEmbeddingConfig:
    """Test Voyage-specific embedding configuration"""

    def setup_method(self):
        self.config = VoyageEmbeddingConfig()

    def test_get_supported_openai_params(self):
        """Test supported parameters for Voyage models"""
        params = self.config.get_supported_openai_params("voyage-3-5-embedding")
        assert params == ["encoding_format", "dimensions"]

    def test_map_openai_params_encoding_format(self):
        """Voyage only accepts base64, so OpenAI's "float" is left out and base64 is forwarded"""
        mapped: Final = {
            encoding_format: self.config.map_openai_params(
                non_default_params={"encoding_format": encoding_format},
                optional_params={},
                model="voyage-3-5-embedding",
                drop_params=False,
            )
            for encoding_format in ("float", "base64")
        }
        assert mapped == {"float": {}, "base64": {"encoding_format": "base64"}}

    def test_map_openai_params_dimensions(self):
        """Test mapping of dimensions parameter to output_dimension"""
        result = self.config.map_openai_params(
            non_default_params={"dimensions": 1024},
            optional_params={},
            model="voyage-3-5-embedding",
            drop_params=False,
        )
        assert result == {"output_dimension": 1024}

    def test_map_openai_params_unsupported_encoding(self):
        """Test handling of unsupported encoding_format values - VoyageEmbeddingConfig passes through without validation"""
        result = self.config.map_openai_params(
            non_default_params={"encoding_format": "invalid"},
            optional_params={},
            model="voyage-3-5-embedding",
            drop_params=False,
        )
        assert result == {"encoding_format": "invalid"}

    def test_map_openai_params_drop_unsupported(self):
        """Test that VoyageEmbeddingConfig doesn't drop parameters based on drop_params flag"""
        result = self.config.map_openai_params(
            non_default_params={"encoding_format": "invalid", "dimensions": 512},
            optional_params={},
            model="voyage-3-5-embedding",
            drop_params=True,
        )
        assert result == {"encoding_format": "invalid", "output_dimension": 512}

    def test_transform_embedding_request(self):
        """Test Voyage request transformation"""
        result = self.config.transform_embedding_request(
            model="voyage-3-5-embedding",
            input=["Hello", "World"],
            optional_params={"encoding_format": "float"},
            headers={},
        )
        expected = {
            "input": ["Hello", "World"],
            "model": "voyage-3-5-embedding",
            "encoding_format": "float",
        }
        assert result == expected

    def test_transform_embedding_response(self):
        """Test Voyage response transformation to OpenAI format"""
        # Mock Voyage response
        voyage_response = {
            "data": [
                {"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 0},
                {"object": "embedding", "embedding": [0.4, 0.5, 0.6], "index": 1},
            ],
            "object": "list",
            "model": "voyage-3-5-embedding",
            "usage": {"total_tokens": 10},
        }

        # Create mock httpx Response
        mock_response = httpx.Response(
            status_code=200,
            content=json.dumps(voyage_response).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

        model_response = EmbeddingResponse()
        result = self.config.transform_embedding_response(
            model="voyage-3-5-embedding",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=None,
            request_data={"input": ["Hello", "World"]},
        )

        # Verify response structure
        assert result.object == "list"
        assert result.model == "voyage-3-5-embedding"
        assert len(result.data) == 2
        assert result.data[0]["object"] == "embedding"
        assert result.data[0]["index"] == 0
        assert result.data[0]["embedding"] == [0.1, 0.2, 0.3]
        assert result.data[1]["object"] == "embedding"
        assert result.data[1]["index"] == 1
        assert result.data[1]["embedding"] == [0.4, 0.5, 0.6]
        assert isinstance(result.usage, Usage)
        assert result.usage.total_tokens == 10


class TestHFSagemakerEmbeddingConfig:
    """Test Hugging Face embedding configuration"""

    def setup_method(self):
        self.config = SagemakerEmbeddingConfig()

    def test_get_supported_openai_params_hf(self):
        """Test that HF models don't support embedding parameters"""
        params = self.config.get_supported_openai_params("sentence-transformers-model")
        assert params == []

    def test_transform_embedding_request_hf(self):
        """Test HF request transformation"""
        result = self.config.transform_embedding_request(
            model="sentence-transformers-model",
            input=["Hello", "World"],
            optional_params={},
            headers={},
        )
        expected = {"inputs": ["Hello", "World"]}
        assert result == expected

    def test_transform_embedding_response_hf(self):
        """Test HF response transformation to OpenAI format"""
        # Mock HF response
        hf_response = {"embedding": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]}

        # Create mock httpx Response
        mock_response = httpx.Response(
            status_code=200,
            content=json.dumps(hf_response).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

        model_response = EmbeddingResponse()
        result = self.config.transform_embedding_response(
            model="sentence-transformers-model",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=None,
            request_data={"inputs": ["Hello", "World"]},
        )

        # Verify response structure
        assert result.object == "list"
        assert result.model == "sentence-transformers-model"
        assert len(result.data) == 2
        assert result.data[0]["object"] == "embedding"
        assert result.data[0]["index"] == 0
        assert result.data[0]["embedding"] == [0.1, 0.2, 0.3]
        assert result.data[1]["object"] == "embedding"
        assert result.data[1]["index"] == 1
        assert result.data[1]["embedding"] == [0.4, 0.5, 0.6]
        assert isinstance(result.usage, Usage)


class TestSagemakerEmbeddingIntegration:
    """Integration tests for SageMaker embedding with factory pattern"""

    def test_voyage_embedding_request_format(self):
        """Test that Voyage models use correct request format"""
        with patch("litellm.llms.sagemaker.completion.handler.SagemakerLLM.embedding") as mock_embedding:
            # Mock the actual SageMaker call to avoid AWS credentials
            mock_embedding.return_value = EmbeddingResponse(
                object="list",
                data=[
                    {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                    {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
                ],
                model="voyage-3-5-embedding",
                usage=Usage(prompt_tokens=10, completion_tokens=0, total_tokens=10),
            )

            # Test Voyage model
            response = embedding(
                model="sagemaker/voyage-3-5-embedding-endpoint",
                input=["Hello", "World"],
                encoding_format="float",
                dimensions=1024,
            )

            # Verify the request was made with correct format
            mock_embedding.assert_called_once()
            call_args = mock_embedding.call_args
            assert call_args[1]["model"] == "voyage-3-5-embedding-endpoint"
            assert call_args[1]["input"] == ["Hello", "World"]
            # Check that the parameters are in the optional_params
            optional_params = call_args[1].get("optional_params", {})
            assert optional_params == {"encoding_format": "float", "output_dimension": 1024}, optional_params

    def test_hf_embedding_request_format(self):
        """Test that HF models use correct request format"""
        with patch("litellm.llms.sagemaker.completion.handler.SagemakerLLM.embedding") as mock_embedding:
            # Mock the actual SageMaker call to avoid AWS credentials
            mock_embedding.return_value = EmbeddingResponse(
                object="list",
                data=[
                    {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                    {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
                ],
                model="sentence-transformers-model",
                usage=Usage(prompt_tokens=10, completion_tokens=0, total_tokens=10),
            )

            # Test HF model with drop_params=True to ignore unsupported parameters
            response = embedding(
                model="sagemaker/sentence-transformers-endpoint",
                input=["Hello", "World"],
                encoding_format="float",  # Should be ignored
                dimensions=1024,  # Should be ignored
                drop_params=True,
            )

            # Verify the request was made
            mock_embedding.assert_called_once()
            call_args = mock_embedding.call_args
            assert call_args[1]["model"] == "sentence-transformers-endpoint"
            assert call_args[1]["input"] == ["Hello", "World"]
            # HF models should ignore these parameters in optional_params
            optional_params = call_args[1].get("optional_params", {})
            assert "encoding_format" not in optional_params or optional_params["encoding_format"] is None
            assert "dimensions" not in optional_params or optional_params["dimensions"] is None

    def test_parameter_validation_voyage(self):
        """Test parameter validation for Voyage models"""
        # Test valid parameters
        config = VoyageEmbeddingConfig()
        result = config.map_openai_params(
            non_default_params={"encoding_format": "float", "dimensions": 512},
            optional_params={},
            model="voyage-3-5-embedding",
            drop_params=False,
        )
        assert result == {"output_dimension": 512}

    def test_parameter_validation_hf(self):
        """Test parameter validation for HF models"""
        # Test that HF models ignore embedding parameters
        config = SagemakerEmbeddingConfig()
        result = config.map_openai_params(
            non_default_params={"encoding_format": "float", "dimensions": 512},
            optional_params={},
            model="sentence-transformers-model",
            drop_params=False,
        )
        assert result == {}  # HF models should ignore these parameters


class TestErrorHandling:
    """Test error handling in the embedding integration"""

    def test_voyage_response_missing_data(self):
        """Test handling of Voyage response missing data field"""
        config = VoyageEmbeddingConfig()

        # Mock response without data field
        mock_response = httpx.Response(
            status_code=200,
            content=json.dumps({"object": "list"}).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

        model_response = EmbeddingResponse()

        # VoyageEmbeddingConfig doesn't validate for missing data field, it just sets it to None
        result = config.transform_embedding_response(
            model="voyage-3-5-embedding",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=None,
            request_data={"input": ["Hello"]},
        )
        assert result.data is None

    def test_hf_response_missing_embedding(self):
        """Test handling of HF response missing embedding field"""
        config = SagemakerEmbeddingConfig()

        # Mock response without embedding field
        mock_response = httpx.Response(
            status_code=200,
            content=json.dumps({"object": "list"}).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

        model_response = EmbeddingResponse()

        with pytest.raises(Exception, match="Unexpected response format"):
            config.transform_embedding_response(
                model="sentence-transformers-model",
                raw_response=mock_response,
                model_response=model_response,
                logging_obj=None,
                request_data={"inputs": ["Hello"]},
            )


class TestTEIEmbeddingResponse:
    """Test HuggingFace Text Embeddings Inference (TEI) response format support"""

    def setup_method(self):
        self.config = SagemakerEmbeddingConfig()

    def test_transform_embedding_response_tei_raw_array(self):
        """Test TEI response transformation - raw array format [[...]]"""
        # TEI returns raw embedding arrays without wrapper
        tei_response = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

        mock_response = httpx.Response(
            status_code=200,
            content=json.dumps(tei_response).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

        model_response = EmbeddingResponse()
        result = self.config.transform_embedding_response(
            model="tei-qwen-embedding",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=None,
            request_data={"inputs": ["Hello", "World"]},
        )

        # Verify response structure
        assert result.object == "list"
        assert result.model == "tei-qwen-embedding"
        assert len(result.data) == 2
        assert result.data[0]["object"] == "embedding"
        assert result.data[0]["index"] == 0
        assert result.data[0]["embedding"] == [0.1, 0.2, 0.3]
        assert result.data[1]["object"] == "embedding"
        assert result.data[1]["index"] == 1
        assert result.data[1]["embedding"] == [0.4, 0.5, 0.6]
        assert isinstance(result.usage, Usage)

    def test_transform_embedding_response_tei_single_input(self):
        """Test TEI response with single input"""
        tei_response = [[0.1, 0.2, 0.3, 0.4, 0.5]]

        mock_response = httpx.Response(
            status_code=200,
            content=json.dumps(tei_response).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

        model_response = EmbeddingResponse()
        result = self.config.transform_embedding_response(
            model="tei-model",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=None,
            request_data={"inputs": ["Hello"]},
        )

        assert len(result.data) == 1
        assert result.data[0]["embedding"] == [0.1, 0.2, 0.3, 0.4, 0.5]

    def test_transform_embedding_response_wrapped_format_still_works(self):
        """Test that wrapped format {"embedding": [...]} still works"""
        hf_response = {"embedding": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]}

        mock_response = httpx.Response(
            status_code=200,
            content=json.dumps(hf_response).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

        model_response = EmbeddingResponse()
        result = self.config.transform_embedding_response(
            model="hf-model",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=None,
            request_data={"inputs": ["Hello", "World"]},
        )

        assert len(result.data) == 2
        assert result.data[0]["embedding"] == [0.1, 0.2, 0.3]
        assert result.data[1]["embedding"] == [0.4, 0.5, 0.6]


if __name__ == "__main__":
    pytest.main([__file__])


def test_voyage_endpoint_sends_extra_body_fields_in_the_invoke_body():
    client = MagicMock()
    client.invoke_endpoint.return_value = {
        "Body": MagicMock(
            read=MagicMock(
                return_value=json.dumps(
                    {
                        "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
                        "usage": {"total_tokens": 3},
                    }
                ).encode()
            )
        )
    }
    session = MagicMock()
    session.client.return_value = client

    with patch("boto3.Session", return_value=session):
        response = embedding(
            model="sagemaker/voyage-3-5-endpoint",
            input=["hello"],
            aws_region_name="us-east-1",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
            extra_body={"input_type": "query", "truncation": False, "output_dimension": 512},
        )

    assert json.loads(client.invoke_endpoint.call_args.kwargs["Body"]) == {
        "input": ["hello"],
        "model": "voyage-3-5-endpoint",
        "input_type": "query",
        "truncation": False,
        "output_dimension": 512,
    }
    assert response.data[0]["embedding"] == [0.1, 0.2]


@pytest.mark.parametrize(
    ("arguments", "input_type"),
    [({}, "search_query"), ({"input_type": "classification"}, "classification")],
    ids=["extra_body_over_the_default", "explicit_argument_over_extra_body"],
)
def test_cohere_endpoint_sends_the_extra_body_input_type_instead_of_the_default(
    arguments: dict[str, str], input_type: str
) -> None:
    client = MagicMock()
    client.invoke_endpoint.return_value = {
        "Body": MagicMock(
            read=MagicMock(
                return_value=json.dumps(
                    {"embeddings": [[0.1, 0.2]], "texts": ["hello"], "meta": {"billed_units": {"input_tokens": 1}}}
                ).encode()
            )
        )
    }
    session = MagicMock()
    session.client.return_value = client

    with patch("boto3.Session", return_value=session):
        response = embedding(
            model="sagemaker/cohere-embed-v4-endpoint",
            input=["hello"],
            aws_region_name="us-east-1",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
            extra_body={"input_type": "search_query", "truncate": "END"},
            **arguments,
        )

    assert json.loads(client.invoke_endpoint.call_args.kwargs["Body"]) == {
        "texts": ["hello"],
        "input_type": input_type,
        "truncate": "END",
    }
    assert response.data[0]["embedding"] == [0.1, 0.2]


IMAGE: Final = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


@pytest.mark.parametrize("image_input", [IMAGE, [IMAGE]], ids=["single_string", "list"])
def test_cohere_endpoint_keeps_the_image_input_type_over_an_extra_body_text_input_type(
    image_input: str | list[str],
) -> None:
    client = MagicMock()
    client.invoke_endpoint.return_value = {
        "Body": MagicMock(
            read=MagicMock(
                return_value=json.dumps(
                    {"embeddings": [[0.1, 0.2]], "meta": {"billed_units": {"input_tokens": 1}}}
                ).encode()
            )
        )
    }
    session = MagicMock()
    session.client.return_value = client

    with patch("boto3.Session", return_value=session):
        response = embedding(
            model="sagemaker/cohere-embed-v4-endpoint",
            input=image_input,
            aws_region_name="us-east-1",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
            extra_body={"input_type": "search_query"},
        )

    assert json.loads(client.invoke_endpoint.call_args.kwargs["Body"])["input_type"] == "image"
    assert response.data[0]["embedding"] == [0.1, 0.2]


def test_cohere_endpoint_sends_the_extra_body_input_type_for_a_mixed_image_and_text_list() -> None:
    client = MagicMock()
    client.invoke_endpoint.return_value = {
        "Body": MagicMock(
            read=MagicMock(
                return_value=json.dumps(
                    {"embeddings": [[0.1, 0.2], [0.3, 0.4]], "meta": {"billed_units": {"input_tokens": 1}}}
                ).encode()
            )
        )
    }
    session = MagicMock()
    session.client.return_value = client

    with patch("boto3.Session", return_value=session):
        response = embedding(
            model="sagemaker/cohere-embed-v4-endpoint",
            input=[IMAGE, "a caption"],
            aws_region_name="us-east-1",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
            extra_body={"input_type": "search_query"},
        )

    assert json.loads(client.invoke_endpoint.call_args.kwargs["Body"]) == {
        "inputs": [
            {"content": [{"type": "image_url", "image_url": {"url": IMAGE}}]},
            {"content": [{"type": "text", "text": "a caption"}]},
        ],
        "input_type": "search_query",
    }
    assert [row["embedding"] for row in response.data] == [[0.1, 0.2], [0.3, 0.4]]


@pytest.mark.parametrize("endpoint", ["cohere-embed-v4-endpoint-v2", "cohere-embed-v4-endpoint-v3"])
def test_cohere_endpoint_named_with_a_version_suffix_embeds_a_mixed_image_and_text_list(endpoint: str) -> None:
    client = MagicMock()
    client.invoke_endpoint.return_value = {
        "Body": MagicMock(
            read=MagicMock(
                return_value=json.dumps(
                    {"embeddings": [[0.1, 0.2], [0.3, 0.4]], "meta": {"billed_units": {"input_tokens": 1}}}
                ).encode()
            )
        )
    }
    session = MagicMock()
    session.client.return_value = client

    with patch("boto3.Session", return_value=session):
        response = embedding(
            model=f"sagemaker/{endpoint}",
            input=[IMAGE, "a caption"],
            aws_region_name="us-east-1",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
        )

    assert json.loads(client.invoke_endpoint.call_args.kwargs["Body"])["inputs"] == [
        {"content": [{"type": "image_url", "image_url": {"url": IMAGE}}]},
        {"content": [{"type": "text", "text": "a caption"}]},
    ]
    assert [row["embedding"] for row in response.data] == [[0.1, 0.2], [0.3, 0.4]]


@pytest.mark.parametrize(
    ("endpoint", "model_info"),
    [
        ("cohere-embed-endpoint", {"supports_embedding_mixed_input": False}),
        ("cohere-embed-endpoint-v3", {}),
    ],
)
def test_cohere_endpoint_without_mixed_input_sends_a_mixed_list_as_texts_like_before(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, model_info: dict[str, object]
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        f"sagemaker/{endpoint}",
        {"litellm_provider": "sagemaker", "mode": "embedding", **model_info},
    )
    client = MagicMock()
    client.invoke_endpoint.return_value = {
        "Body": MagicMock(
            read=MagicMock(
                return_value=json.dumps(
                    {"embeddings": [[0.1, 0.2], [0.3, 0.4]], "meta": {"billed_units": {"input_tokens": 1}}}
                ).encode()
            )
        )
    }
    session = MagicMock()
    session.client.return_value = client

    with patch("boto3.Session", return_value=session):
        response = embedding(
            model=f"sagemaker/{endpoint}",
            input=[IMAGE, "a caption"],
            aws_region_name="us-east-1",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
        )

    assert json.loads(client.invoke_endpoint.call_args.kwargs["Body"]) == {
        "texts": [IMAGE, "a caption"],
        "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
    }
    assert [row["embedding"] for row in response.data] == [[0.1, 0.2], [0.3, 0.4]]


def test_cohere_endpoint_the_cost_map_marks_with_mixed_input_embeds_it_despite_a_v3_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "sagemaker/cohere-embed-english-v3-prod",
        {"litellm_provider": "sagemaker", "mode": "embedding", "supports_embedding_mixed_input": True},
    )
    client = MagicMock()
    client.invoke_endpoint.return_value = {
        "Body": MagicMock(
            read=MagicMock(
                return_value=json.dumps(
                    {"embeddings": [[0.1, 0.2], [0.3, 0.4]], "meta": {"billed_units": {"input_tokens": 1}}}
                ).encode()
            )
        )
    }
    session = MagicMock()
    session.client.return_value = client

    with patch("boto3.Session", return_value=session):
        response = embedding(
            model="sagemaker/cohere-embed-english-v3-prod",
            input=[IMAGE, "a caption"],
            aws_region_name="us-east-1",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
        )

    assert json.loads(client.invoke_endpoint.call_args.kwargs["Body"])["inputs"] == [
        {"content": [{"type": "image_url", "image_url": {"url": IMAGE}}]},
        {"content": [{"type": "text", "text": "a caption"}]},
    ]
    assert [row["embedding"] for row in response.data] == [[0.1, 0.2], [0.3, 0.4]]


@pytest.mark.parametrize("embed_input", [["a caption"], [IMAGE, "a caption"]], ids=["text", "mixed"])
def test_cohere_endpoint_drops_a_callers_own_inputs_field_like_before(embed_input: list[str]) -> None:
    client = MagicMock()
    client.invoke_endpoint.return_value = {
        "Body": MagicMock(
            read=MagicMock(
                return_value=json.dumps(
                    {"embeddings": [[0.1, 0.2], [0.3, 0.4]], "meta": {"billed_units": {"input_tokens": 1}}}
                ).encode()
            )
        )
    }
    session = MagicMock()
    session.client.return_value = client

    with patch("boto3.Session", return_value=session):
        response = embedding(
            model="sagemaker/cohere-embed-v4-endpoint",
            input=embed_input,
            inputs=[{"content": [{"type": "text", "text": "from the caller"}]}],
            aws_region_name="us-east-1",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
        )

    assert json.loads(client.invoke_endpoint.call_args.kwargs["Body"]) == {
        "texts": embed_input,
        "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
    }
    assert [row["embedding"] for row in response.data] == [[0.1, 0.2], [0.3, 0.4]]


@pytest.mark.parametrize(
    "extra_body",
    [{"texts": ["from the caller"]}, {"inputs": [{"content": [{"type": "text", "text": "from the caller"}]}]}],
    ids=["texts", "inputs"],
)
def test_cohere_endpoint_sends_a_mixed_list_with_a_callers_extra_body_input_field_like_before(
    extra_body: dict[str, object],
) -> None:
    client = MagicMock()
    client.invoke_endpoint.return_value = {
        "Body": MagicMock(
            read=MagicMock(
                return_value=json.dumps(
                    {"embeddings": [[0.1, 0.2], [0.3, 0.4]], "meta": {"billed_units": {"input_tokens": 1}}}
                ).encode()
            )
        )
    }
    session = MagicMock()
    session.client.return_value = client

    with patch("boto3.Session", return_value=session):
        response = embedding(
            model="sagemaker/cohere-embed-v4-endpoint",
            input=[IMAGE, "a caption"],
            extra_body=extra_body,
            aws_region_name="us-east-1",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
        )

    assert json.loads(client.invoke_endpoint.call_args.kwargs["Body"]) == {
        **extra_body,
        "texts": [IMAGE, "a caption"],
        "input_type": litellm.COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
    }
    assert [row["embedding"] for row in response.data] == [[0.1, 0.2], [0.3, 0.4]]
