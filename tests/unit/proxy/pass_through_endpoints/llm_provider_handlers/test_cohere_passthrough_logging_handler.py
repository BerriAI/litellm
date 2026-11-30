import json
from datetime import datetime
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.cohere_passthrough_logging_handler import (
    CoherePassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    PassthroughStandardLoggingPayload,
)
from litellm.types.utils import CallTypes


class TestCoherePassthroughLoggingHandler:
    """Test the Cohere passthrough logging handler for embed cost tracking."""

    def setup_method(self):
        """Set up test fixtures"""
        self.start_time = datetime.now()
        self.end_time = datetime.now()
        self.handler = CoherePassthroughLoggingHandler()

        # Mock Cohere embed response
        self.mock_cohere_embed_response = {
            "embeddings": [
                [0.1, 0.2, 0.3, 0.4, 0.5],
                [0.6, 0.7, 0.8, 0.9, 1.0],
            ],
            "meta": {
                "billed_units": {
                    "input_tokens": 3,
                }
            },
        }

    def _create_mock_logging_obj(self) -> LiteLLMLoggingObj:
        """Create a mock logging object"""
        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {}
        return mock_logging_obj

    def _create_mock_httpx_response(self, response_data: dict = None) -> httpx.Response:
        """Create a mock httpx response"""
        if response_data is None:
            response_data = self.mock_cohere_embed_response

        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = json.dumps(response_data)
        mock_response.json.return_value = response_data
        mock_response.headers = {"content-type": "application/json"}
        return mock_response

    def _create_passthrough_logging_payload(self) -> PassthroughStandardLoggingPayload:
        """Create a mock passthrough logging payload"""
        return PassthroughStandardLoggingPayload(
            url="https://api.cohere.com/v1/embed",
            request_body={"model": "embed-english-v3.0", "texts": ["test passthrough"]},
            request_method="POST",
        )

    @patch("litellm.completion_cost")
    @patch("litellm.litellm_core_utils.litellm_logging.get_standard_logging_object_payload")
    @patch("litellm.llms.cohere.embed.v1_transformation.CohereEmbeddingConfig._transform_response")
    def test_cohere_embed_passthrough_cost_tracking(
        self, mock_transform_response, mock_get_standard_logging, mock_completion_cost
    ):
        """Test successful cost tracking for Cohere embed passthrough"""
        # Arrange
        from litellm.types.utils import EmbeddingResponse

        # Create a mock embedding response
        mock_embedding_response = EmbeddingResponse()
        mock_embedding_response.data = [
            {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
            {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
        ]
        mock_embedding_response.model = "embed-english-v3.0"
        mock_embedding_response.object = "list"
        from litellm.types.utils import Usage

        mock_embedding_response.usage = Usage(prompt_tokens=3, completion_tokens=0, total_tokens=3)

        mock_transform_response.return_value = mock_embedding_response
        mock_completion_cost.return_value = 3.6e-07  # Expected cost for embed-v4.0
        mock_get_standard_logging.return_value = {"test": "logging_payload"}

        mock_httpx_response = self._create_mock_httpx_response()
        mock_logging_obj = self._create_mock_logging_obj()
        passthrough_payload = self._create_passthrough_logging_payload()

        kwargs = {
            "passthrough_logging_payload": passthrough_payload,
        }

        request_body = {
            "model": "embed-english-v3.0",
            "texts": ["test passthrough"],
        }

        # Act
        result = self.handler.cohere_passthrough_handler(
            httpx_response=mock_httpx_response,
            response_body=self.mock_cohere_embed_response,
            logging_obj=mock_logging_obj,
            url_route="https://api.cohere.com/v1/embed",
            result="",
            start_time=self.start_time,
            end_time=self.end_time,
            cache_hit=False,
            request_body=request_body,
            **kwargs,
        )

        # Assert
        assert result is not None
        assert "result" in result
        assert "kwargs" in result
        assert result["kwargs"]["model"] == "embed-english-v3.0"
        assert result["kwargs"]["custom_llm_provider"] == "cohere"
        assert result["result"].hidden_params["response_cost"] == 3.6e-07

        # Verify cost calculation was called with correct parameters
        mock_completion_cost.assert_called_once()
        call_args = mock_completion_cost.call_args
        assert call_args.kwargs["model"] == "embed-english-v3.0"
        assert call_args.kwargs["custom_llm_provider"] == "cohere"
        assert call_args.kwargs["call_type"] == "aembedding"

        # Verify logging object was updated
        assert mock_logging_obj.model_call_details["response_cost"] == 3.6e-07
        assert mock_logging_obj.model_call_details["model"] == "embed-english-v3.0"
        assert mock_logging_obj.model_call_details["custom_llm_provider"] == "cohere"

        # Verify result is an EmbeddingResponse
        assert hasattr(result["result"], "data")
        assert hasattr(result["result"], "model")
        assert result["result"].model == "embed-english-v3.0"

    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.base_passthrough_logging_handler.BasePassthroughLoggingHandler.passthrough_chat_handler"
    )
    @patch("litellm.completion_cost")
    def test_openai_embeddings_route_does_not_use_cohere_embed_path(self, mock_completion_cost, mock_chat_handler):
        mock_chat_handler.return_value = {"result": None, "kwargs": {}}
        response_body = {
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
            "usage": {"prompt_tokens": 6, "total_tokens": 6},
        }
        result = self.handler.cohere_passthrough_handler(
            httpx_response=self._create_mock_httpx_response(response_body),
            response_body=response_body,
            logging_obj=self._create_mock_logging_obj(),
            url_route="https://api.openai.com/v1/embeddings",
            result="",
            start_time=self.start_time,
            end_time=self.end_time,
            cache_hit=False,
            request_body={"model": "text-embedding-3-small", "input": "PROOF_SENTINEL_TEXT"},
            passthrough_logging_payload=PassthroughStandardLoggingPayload(
                url="https://api.openai.com/v1/embeddings",
                request_body={"model": "text-embedding-3-small", "input": "PROOF_SENTINEL_TEXT"},
                request_method="POST",
            ),
        )
        mock_completion_cost.assert_not_called()
        mock_chat_handler.assert_called_once()
        assert result == {"result": None, "kwargs": {}}


_CALL_START: Final = datetime(2026, 10, 1, 12, 0, 0)
_CALL_END: Final = datetime(2026, 10, 1, 12, 0, 1)


def _passthrough_logging_obj() -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model="unknown",
        messages=[{"role": "user", "content": "no-message-pass-through-endpoint"}],
        stream=False,
        call_type=CallTypes.pass_through.value,
        start_time=_CALL_START,
        litellm_call_id="cohere-embed-passthrough-call",
        function_id="cohere-embed-passthrough-function",
    )


def test_cohere_v2_chat_passthrough_is_costed_from_billed_units() -> None:
    url_route: Final = "https://api.cohere.com/v2/chat"
    body: Final = {
        "id": "0b6c2f4e-1a3d-4c5e-8f7a-9b0c1d2e3f4a",
        "finish_reason": "COMPLETE",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "Hi!"}]},
        "usage": {
            "billed_units": {"input_tokens": 15, "output_tokens": 3},
            "tokens": {"input_tokens": 510, "output_tokens": 7},
        },
    }
    model_info: Final = litellm.get_model_info("command-a-03-2025", custom_llm_provider="cohere_chat")

    logged: Final = PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=httpx.Response(200, json=body, request=httpx.Request("POST", url_route)),
        response_body=dict(body),
        request_body={"model": "command-a-03-2025", "messages": [{"role": "user", "content": "Say hi."}]},
        logging_obj=_passthrough_logging_obj(),
        url_route=url_route,
        result="",
        start_time=_CALL_START,
        end_time=_CALL_END,
        cache_hit=False,
    )

    usage: Final = logged["standard_logging_response_object"].usage
    assert (usage.prompt_tokens, usage.completion_tokens) == (15, 3)
    assert logged["kwargs"]["response_cost"] == pytest.approx(
        15 * model_info["input_cost_per_token"] + 3 * model_info["output_cost_per_token"]
    )


if __name__ == "__main__":
    pytest.main([__file__])
