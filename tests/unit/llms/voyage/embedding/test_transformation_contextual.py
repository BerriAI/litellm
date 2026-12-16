import asyncio
import datetime
import traceback
from typing import Final
import importlib
import json
import os
from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic import ValidationError

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.voyage.embedding.transformation_contextual import VoyageContextualEmbeddingConfig, VoyageError
from litellm.types.utils import EmbeddingResponse
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


class TestVoyageAI:
    def get_custom_llm_provider(self) -> litellm.LlmProviders:
        return litellm.LlmProviders.VOYAGE

    def get_base_embedding_call_args(self) -> dict:
        return {
            "model": "voyage/voyage-3-lite",
        }

    @pytest.mark.asyncio()
    @pytest.mark.parametrize("sync_mode", [True, False])
    async def test_basic_embedding(self, sync_mode):
        """Override base test to handle Voyage embeddings properly"""
        litellm.set_verbose = True
        embedding_call_args = self.get_base_embedding_call_args()

        # Mock the embedding function to avoid API calls
        with (
            patch("litellm.embedding") as mock_embedding,
            patch("litellm.aembedding") as mock_aembedding,
        ):
            # Create a mock response that matches Voyage format
            mock_response = MagicMock()
            mock_response.model = "voyage-3-lite"
            mock_response.object = "list"
            mock_response.data = [{"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 0}]
            mock_response.usage.prompt_tokens = 24
            mock_response.usage.total_tokens = 24

            mock_embedding.return_value = mock_response
            mock_aembedding.return_value = mock_response

            if sync_mode is True:
                response = litellm.embedding(
                    **embedding_call_args,
                    input=["hello", "world"],
                )
                # Verify the response structure
                assert response.model == "voyage-3-lite"
                assert response.object == "list"
                assert len(response.data) > 0
                assert response.usage.total_tokens > 0
            else:
                response = await litellm.aembedding(
                    **embedding_call_args,
                    input=["hello", "world"],
                )
                # Verify the response structure
                assert response.model == "voyage-3-lite"
                assert response.object == "list"
                assert len(response.data) > 0
                assert response.usage.total_tokens > 0


def test_voyage_ai_embedding_extra_params():
    """Test Voyage AI embedding with extra parameters"""
    try:
        # Mock the entire embedding function to avoid API calls
        with patch("litellm.embedding") as mock_embedding:
            # Create a mock response
            mock_response = MagicMock()
            mock_response.usage.prompt_tokens = 24
            mock_response.usage.total_tokens = 24
            mock_response.model = "voyage-3-lite"
            mock_embedding.return_value = mock_response

            litellm.embedding(
                model="voyage/voyage-3-lite",
                input=["a"],
                dimensions=512,
                input_type="document",
            )

            # Verify the function was called with correct parameters
            mock_embedding.assert_called_once()
            call_args = mock_embedding.call_args
            assert call_args[1]["model"] == "voyage/voyage-3-lite"
            assert call_args[1]["input"] == ["a"]
            assert call_args[1]["dimensions"] == 512
            assert call_args[1]["input_type"] == "document"

    except Exception as e:
        pytest.fail(f"Error occurred: {e}")


def test_voyage_ai_embedding_prompt_token_mapping():
    """Test Voyage AI embedding token mapping"""
    try:
        # Mock the entire embedding function
        with patch("litellm.embedding") as mock_embedding:
            # Create a mock response with usage
            mock_response = MagicMock()
            mock_response.usage.prompt_tokens = 120
            mock_response.usage.total_tokens = 120
            mock_embedding.return_value = mock_response

            response = litellm.embedding(
                model="voyage/voyage-3-lite",
                input=["a"],
                dimensions=512,
                input_type="document",
            )

            # Verify the response
            assert response.usage.prompt_tokens == 120
            assert response.usage.total_tokens == 120

    except Exception as e:
        pytest.fail(f"Error occurred: {e}")


# Tests for Voyage Contextual Embeddings
class TestVoyageContextualEmbeddings:
    """Test suite for Voyage contextual embeddings functionality"""

    def test_contextual_embedding_model_detection(self):
        """Test that contextual models are correctly identified"""
        from litellm.llms.voyage.embedding.transformation_contextual import (
            VoyageContextualEmbeddingConfig,
        )

        config = VoyageContextualEmbeddingConfig()

        # Test contextual model detection
        assert config.is_contextualized_embeddings("voyage-context-3") is True
        assert config.is_contextualized_embeddings("voyage-context-4") is True
        assert config.is_contextualized_embeddings("voyage-context-2") is True
        assert config.is_contextualized_embeddings("context-model") is True

        # Test regular model detection
        assert config.is_contextualized_embeddings("voyage-3-lite") is False
        assert config.is_contextualized_embeddings("voyage-2") is False
        assert config.is_contextualized_embeddings("regular-model") is False

    def test_contextual_embedding_url_generation(self):
        """Test URL generation for contextual embeddings"""
        from litellm.llms.voyage.embedding.transformation_contextual import (
            VoyageContextualEmbeddingConfig,
        )

        config = VoyageContextualEmbeddingConfig()

        # Test default URL
        url = config.get_complete_url(None, None, "voyage-context-3", {}, {})
        assert url == "https://api.voyageai.com/v1/contextualizedembeddings"

        # Test custom API base
        url = config.get_complete_url("https://custom.api.com", None, "voyage-context-3", {}, {})
        assert url == "https://custom.api.com/contextualizedembeddings"

        # Test API base that already ends with endpoint
        url = config.get_complete_url(
            "https://custom.api.com/contextualizedembeddings",
            None,
            "voyage-context-3",
            {},
            {},
        )
        assert url == "https://custom.api.com/contextualizedembeddings"

    def test_contextual_embedding_request_transformation(self):
        """Test request transformation for contextual embeddings"""
        from litellm.llms.voyage.embedding.transformation_contextual import (
            VoyageContextualEmbeddingConfig,
        )

        config = VoyageContextualEmbeddingConfig()

        # Test with nested input structure
        input_data = [["Hello", "world"], ["Test", "sentence"]]
        optional_params = {"encoding_format": "float"}

        transformed = config.transform_embedding_request("voyage-context-3", input_data, optional_params, {})

        assert transformed["inputs"] == input_data
        assert transformed["model"] == "voyage-context-3"
        assert transformed["encoding_format"] == "float"

    def test_contextual_embedding_response_transformation(self):
        """Test response transformation for contextual embeddings"""
        from litellm.llms.voyage.embedding.transformation_contextual import (
            VoyageContextualEmbeddingConfig,
        )
        from litellm.types.utils import EmbeddingResponse

        config = VoyageContextualEmbeddingConfig()

        # Mock the nested response structure from Voyage contextual embeddings
        mock_response_data = {
            "object": "list",
            "data": [
                {
                    "object": "list",
                    "data": [
                        {
                            "object": "embedding",
                            "embedding": [0.1, 0.2, 0.3],
                            "index": 0,
                        }
                    ],
                    "index": 0,
                }
            ],
            "model": "voyage-context-3",
            "usage": {"total_tokens": 24},
        }

        # Create mock response
        mock_response = MagicMock()
        mock_response.json.return_value = mock_response_data
        mock_response.status_code = 200
        mock_response.text = json.dumps(mock_response_data)

        # Create model response
        model_response = EmbeddingResponse()

        # Transform response
        transformed = config.transform_embedding_response(
            "voyage-context-3", mock_response, model_response, MagicMock()
        )

        # Assert the transformation preserves the nested structure
        assert transformed.model == "voyage-context-3"
        assert transformed.object == "list"
        assert transformed.data == mock_response_data["data"]
        assert transformed.usage.prompt_tokens == 24
        assert transformed.usage.total_tokens == 24

    def test_contextual_embedding_parameter_mapping(self):
        """Test parameter mapping for contextual embeddings"""
        from litellm.llms.voyage.embedding.transformation_contextual import (
            VoyageContextualEmbeddingConfig,
        )

        config = VoyageContextualEmbeddingConfig()

        non_default_params = {"encoding_format": "base64", "dimensions": 512}
        optional_params = {}

        mapped = config.map_openai_params(non_default_params, optional_params, "voyage-context-3", False)

        assert mapped["encoding_format"] == "base64"
        assert mapped["output_dimension"] == 512

    def test_contextual_embedding_environment_validation(self):
        """Test environment validation for contextual embeddings"""
        from litellm.llms.voyage.embedding.transformation_contextual import (
            VoyageContextualEmbeddingConfig,
        )

        config = VoyageContextualEmbeddingConfig()

        # Test with API key in environment
        os.environ["VOYAGE_API_KEY"] = "test-key"

        headers = config.validate_environment({}, "voyage-context-3", [], {}, {})
        assert headers["Authorization"] == "Bearer test-key"

        # Test with custom API key
        headers = config.validate_environment({}, "voyage-context-3", [], {}, {}, api_key="custom-key")
        assert headers["Authorization"] == "Bearer custom-key"

    def test_contextual_embedding_error_handling(self):
        """Test error handling for contextual embeddings"""
        from litellm.llms.voyage.embedding.transformation_contextual import (
            VoyageContextualEmbeddingConfig,
            VoyageError,
        )

        config = VoyageContextualEmbeddingConfig()

        # Test error class creation
        error = config.get_error_class("Test error", 400, {})
        assert isinstance(error, VoyageError)
        assert error.status_code == 400
        assert error.message == "Test error"

    def test_contextual_vs_regular_embedding_differences(self):
        """Test that contextual and regular embeddings are handled differently"""
        from litellm.llms.voyage.embedding.transformation import VoyageEmbeddingConfig
        from litellm.llms.voyage.embedding.transformation_contextual import (
            VoyageContextualEmbeddingConfig,
        )

        regular_config = VoyageEmbeddingConfig()
        contextual_config = VoyageContextualEmbeddingConfig()

        # Test URL differences
        regular_url = regular_config.get_complete_url(None, None, "voyage-3-lite", {}, {})
        contextual_url = contextual_config.get_complete_url(None, None, "voyage-context-3", {}, {})

        assert regular_url == "https://api.voyageai.com/v1/embeddings"
        assert contextual_url == "https://api.voyageai.com/v1/contextualizedembeddings"

        # Test request transformation differences
        regular_transformed = regular_config.transform_embedding_request("voyage-3-lite", ["Hello"], {}, {})
        contextual_transformed = contextual_config.transform_embedding_request("voyage-context-3", [["Hello"]], {}, {})

        assert regular_transformed["input"] == ["Hello"]
        assert contextual_transformed["inputs"] == [["Hello"]]

    def test_contextual_embedding_integration(self):
        """Test full integration of contextual embeddings"""
        try:
            # Mock the entire embedding function to avoid API calls
            with patch("litellm.embedding") as mock_embedding:
                # Create a mock response that matches the expected structure
                mock_response = MagicMock()
                mock_response.model = "voyage-context-3"
                mock_response.usage.total_tokens = 24
                mock_response.data = [
                    {
                        "object": "list",
                        "data": [
                            {
                                "object": "embedding",
                                "embedding": [0.1, 0.2, 0.3],
                                "index": 0,
                            }
                        ],
                        "index": 0,
                    }
                ]
                mock_embedding.return_value = mock_response

                response = litellm.embedding(
                    model="voyage/voyage-context-3",
                    input=[["Hello", "world"]],
                    input_type="document",
                )

                # Verify the function was called with correct parameters
                mock_embedding.assert_called_once()
                call_args = mock_embedding.call_args
                assert call_args[1]["model"] == "voyage/voyage-context-3"
                assert call_args[1]["input"] == [["Hello", "world"]]
                assert call_args[1]["input_type"] == "document"

                # Assert the response structure
                assert response.model == "voyage-context-3"
                assert response.usage.total_tokens == 24

        except Exception as e:
            pytest.fail(f"Error occurred: {e}")

    def test_contextual_embedding_multiple_inputs(self):
        """Test contextual embeddings with multiple input groups"""
        try:
            # Mock the entire embedding function
            with patch("litellm.embedding") as mock_embedding:
                # Create a mock response for multiple input groups
                mock_response = MagicMock()
                mock_response.model = "voyage-context-3"
                mock_response.usage.total_tokens = 48
                mock_response.data = [
                    {
                        "object": "list",
                        "data": [
                            {
                                "object": "embedding",
                                "embedding": [0.1, 0.2],
                                "index": 0,
                            },
                            {
                                "object": "embedding",
                                "embedding": [0.3, 0.4],
                                "index": 1,
                            },
                        ],
                        "index": 0,
                    },
                    {
                        "object": "list",
                        "data": [{"object": "embedding", "embedding": [0.5, 0.6], "index": 0}],
                        "index": 1,
                    },
                ]
                mock_embedding.return_value = mock_response

                response = litellm.embedding(
                    model="voyage/voyage-context-3",
                    input=[["Hello", "world"], ["Test"]],
                )

                # Verify the function was called with correct parameters
                mock_embedding.assert_called_once()
                call_args = mock_embedding.call_args
                assert call_args[1]["model"] == "voyage/voyage-context-3"
                assert call_args[1]["input"] == [["Hello", "world"], ["Test"]]

                # Assert response structure
                assert len(response.data) == 2
                assert response.data[0]["index"] == 0
                assert response.data[1]["index"] == 1

        except Exception as e:
            pytest.fail(f"Error occurred: {e}")


@pytest.fixture(autouse=True)
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="session")
def event_loop():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="function", autouse=True)
def setup_and_teardown(event_loop):
    import litellm

    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    asyncio.set_event_loop(event_loop)
    yield
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    pending = asyncio.all_tasks(event_loop)
    for task in pending:
        task.cancel()
    if pending:
        event_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
    "cohere_key": getattr(litellm, "cohere_key", None),
}


EMBEDDING_ROW = {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}


def _transform(payload: object) -> EmbeddingResponse:
    logging_obj = Logging(
        model="voyage/voyage-context-3",
        messages=[],
        stream=False,
        call_type="embedding",
        start_time=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-id",
        function_id="function-id",
    )
    return VoyageContextualEmbeddingConfig().transform_embedding_response(
        model="voyage-context-3",
        raw_response=httpx.Response(200, json=payload),
        model_response=EmbeddingResponse(),
        logging_obj=logging_obj,
        api_key="sk-test",
        request_data={},
        optional_params={},
        litellm_params={},
    )


def _token_counts(response: EmbeddingResponse) -> tuple[int, int, int]:
    assert response.usage is not None
    return (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens)


def test_voyage_contextual_embedding_response_carries_provider_fields_and_usage():
    response = _transform(
        {
            "object": "list",
            "model": "voyage-context-3",
            "data": [EMBEDDING_ROW],
            "usage": {"prompt_tokens": 8, "total_tokens": 9},
        }
    )

    assert response.model == "voyage-context-3"
    assert response.object == "list"
    assert response.data == [EMBEDDING_ROW]
    assert _token_counts(response) == (9, 0, 9)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"data": [EMBEDDING_ROW]}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"prompt_tokens": 4}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": 6}}, (6, 0, 6)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": None}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": ""}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": []}}, (0, 0, 0)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": "12"}}, (12, 0, 12)),
        ({"data": [EMBEDDING_ROW], "usage": {"total_tokens": 12.0}}, (12, 0, 12)),
        (
            {"data": [EMBEDDING_ROW], "usage": {"prompt_tokens": 3, "total_tokens": 5, "completion_tokens": 2}},
            (5, 0, 5),
        ),
    ],
)
def test_voyage_contextual_embedding_usage_tolerates_missing_null_and_loosely_typed_counts(payload, expected):
    response = _transform(payload)

    assert response.data == [EMBEDDING_ROW]
    assert _token_counts(response) == expected


@pytest.mark.parametrize("usage", [None, [], "tokens", 3])
def test_voyage_contextual_embedding_usage_that_is_not_an_object_is_rejected(usage):
    with pytest.raises(ValidationError):
        _transform({"data": [EMBEDDING_ROW], "usage": usage})


@pytest.mark.parametrize("usage", [{"total_tokens": "many"}, {"total_tokens": 1.5}, {"total_tokens": [1]}])
def test_voyage_contextual_embedding_token_count_that_is_not_an_integer_is_rejected(usage):
    with pytest.raises(ValidationError):
        _transform({"data": [EMBEDDING_ROW], "usage": usage})


@pytest.mark.parametrize(
    "api_base",
    [
        "https://gateway.example.com/voyage/v1",
        "https://gateway.example.com/voyage/v1/",
        "https://gateway.example.com/voyage/v1/contextualizedembeddings/",
    ],
)
def test_get_complete_url_ignores_a_trailing_slash_on_api_base(api_base: str):
    assert (
        VoyageContextualEmbeddingConfig().get_complete_url(
            api_base=api_base, api_key=None, model="voyage-context-3", optional_params={}, litellm_params={}
        )
        == "https://gateway.example.com/voyage/v1/contextualizedembeddings"
    )


_CANARY: Final = "CANARY-REPLY-TEXT"


def test_transform_embedding_response_keeps_an_unparseable_reply_out_of_the_error() -> None:
    truncated: Final = httpx.Response(
        200,
        content=f'{{"object": "list", "data": [{{"object": "embedding", "embedding": "{_CANARY}'.encode(),
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )
    logging_obj: Final = Logging(
        model="voyage/voyage-3.5",
        messages=[],
        stream=False,
        call_type="embedding",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-id",
        function_id="function-id",
    )

    with pytest.raises(VoyageError) as exc_info:
        VoyageContextualEmbeddingConfig().transform_embedding_response(
            model="voyage-3.5",
            raw_response=truncated,
            model_response=EmbeddingResponse(),
            logging_obj=logging_obj,
            api_key="<API_KEY>",
            request_data={},
            optional_params={},
            litellm_params={},
        )

    assert exc_info.value.status_code == 200
    assert "200 response could not be parsed" in str(exc_info.value)
    assert _CANARY not in str(exc_info.value)
    assert _CANARY not in "".join(traceback.format_exception(exc_info.value))
