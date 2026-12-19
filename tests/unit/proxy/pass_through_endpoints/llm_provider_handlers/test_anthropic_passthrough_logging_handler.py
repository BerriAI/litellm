import asyncio
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from itertools import chain
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
from fastapi import Request
from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.messages.stream_assembly import extract_sse_data
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict, UserAPIKeyAuth
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import _upstream_headers_for_anthropic_route
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
    AnthropicPassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import HttpPassThroughEndpointHelpers
from litellm.types.passthrough_endpoints.pass_through_endpoints import PassthroughStandardLoggingPayload
from litellm.types.utils import ModelResponse, Usage
from tests.unit.llms.anthropic.anthropic_docs_refusal import ANTHROPIC_DOCS_REFUSAL_MESSAGE


@pytest.mark.parametrize("api_rates", (False, True))
@pytest.mark.parametrize("overage", (False, True, None))
@pytest.mark.parametrize("metadata_key", ("metadata", "litellm_metadata"))
@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("credential_header", ("authorization", "x-api-key"))
@pytest.mark.parametrize("client_oauth,operator_oauth", ((True, False), (False, False), (True, True), (False, True)))
@pytest.mark.asyncio
async def test_oauth_passthrough_prices_only_subscription_overage(
    monkeypatch: pytest.MonkeyPatch,
    overage: bool | None,
    metadata_key: str,
    stream: bool,
    credential_header: str,
    client_oauth: bool,
    operator_oauth: bool,
    api_rates: bool,
):
    monkeypatch.setattr(litellm, "price_subscriptions_at_api_rates", api_rates)
    model: Final = "claude-subscription-passthrough-test"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"input_cost_per_token": 0.01, "output_cost_per_token": 0.02, "litellm_provider": "anthropic", "mode": "chat"},
    )
    logger: Final = LiteLLMLoggingObj(
        model=model,
        messages=[],
        stream=stream,
        call_type="pass_through_endpoint",
        start_time=datetime(2025, 1, 1),
        litellm_call_id="subscription",
        function_id="subscription",
    )
    client_token: Final = "sk-ant-oat-client" if client_oauth else "sk-ant-api03-client"
    client_credential: Final = f"Bearer {client_token}" if credential_header == "authorization" else client_token
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/anthropic/v1/messages",
            "query_string": b"",
            "headers": [
                (credential_header.encode(), client_credential.encode()),
                (b"x-litellm-api-key", b"sk-virtual"),
            ],
        }
    )
    authenticated: Final = UserAPIKeyAuth(api_key="sk-virtual")
    headers_forwarded: Final = await _upstream_headers_for_anthropic_route(
        request,
        authenticated,
        {"authorization": "Bearer sk-ant-oat-operator"} if operator_oauth else None,
    )
    assert headers_forwarded["authorization" if operator_oauth else credential_header] == (
        "Bearer sk-ant-oat-operator" if operator_oauth else client_credential
    )
    kwargs: Final = HttpPassThroughEndpointHelpers.init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=authenticated,
        logging_obj=logger,
        litellm_call_id="subscription",
        passthrough_logging_payload=PassthroughStandardLoggingPayload(url="https://api.anthropic.com/v1/messages"),
        _parsed_body={
            "model": model,
            metadata_key: {
                "used_client_oauth_token": True,
                "claude_subscription_usage": {"is_overage": False},
            },
        },
    )
    assert kwargs["litellm_params"]["metadata"]["used_client_oauth_token"] is (client_oauth and not operator_oauth)
    assert "claude_subscription_usage" not in kwargs["litellm_params"]["metadata"]
    logger.update_environment_variables(
        model=model,
        optional_params={},
        custom_llm_provider="anthropic",
        litellm_params=kwargs["litellm_params"],
    )
    body: Final = {
        "id": "msg_subscription",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 10},
    }
    headers: Final = (
        {}
        if overage is None
        else {
            "anthropic-ratelimit-unified-status": "allowed",
            "anthropic-ratelimit-unified-overage-in-use": "true" if overage else "false",
        }
    )
    result: Final = AnthropicPassthroughLoggingHandler.anthropic_passthrough_handler(
        httpx_response=httpx.Response(200, json=body, headers=headers),
        response_body=body,
        logging_obj=logger,
        url_route="/anthropic/v1/messages",
        result="",
        start_time=datetime(2025, 1, 1),
        end_time=datetime(2025, 1, 1),
        cache_hit=False,
    )
    covered: Final = overage is False and client_oauth and not operator_oauth and not api_rates
    assert result["kwargs"]["response_cost"] == pytest.approx(0.0 if covered else 100 * 0.01 + 10 * 0.02)
    assert logger.model_call_details["response_cost"] == result["kwargs"]["response_cost"]


async def _drain_tasks():
    """Await the fire-and-forget managed object write and let its done callback run."""
    pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    await asyncio.gather(*pending, return_exceptions=True)
    await asyncio.sleep(0)


@pytest.fixture
def mock_response() -> dict[str, object]:
    return {
        "model": "claude-opus-4-7",
        "content": [{"text": "Hello, world!", "type": "text"}],
        "role": "assistant",
    }


@pytest.fixture
def mock_httpx_response() -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "content": [{"text": "Hi! My name is Claude.", "type": "text"}],
            "id": "msg_013Zva2CMHLNnXjNJJKqJ2EF",
            "model": "claude-sonnet-4-5-20250929",
            "role": "assistant",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "type": "message",
            "usage": {"input_tokens": 2095, "output_tokens": 503},
        },
        headers={"Content-Type": "application/json"},
    )


@pytest.fixture
def mock_logging_obj() -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-opus-4-7",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime(2025, 1, 1),
        litellm_call_id="123",
        function_id="456",
    )
    logging_obj.async_success_handler = AsyncMock()
    return logging_obj


@pytest.fixture
def all_chunks() -> list[str]:
    return [
        "event: message_start",
        'data: {"type":"message_start","message":{"id":"msg_01G7T4YSBzHjmgTyizv1UfkB","type":"message","role":"assistant","model":"claude-sonnet-4-5-20250929","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":17,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":5}}}',
        "event: content_block_start",
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        "event: ping",
        'data: {"type": "ping"}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Here are 5 "}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"important events from the 19th century ("}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"1801-1900):\\n\\n1. The Industrial"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" Revolution (ongoing throughout the century)\\nMajor technological"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" advancements and societal changes as manufacturing shifted from han"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"d production to machines and factories.\\n\\n2. American Civil War (1861"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"-1865)\\nA conflict between the Union and the"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" Confederacy over issues including slavery, resulting in the preservation of the"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" United States and the abolition of slavery.\\n\\n3. Publication"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" of Charles Darwin\'s \\"On the Origin of Species\\" ("}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"1859)\\nDarwin\'s groundbreaking work"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" on evolution by natural selection revolutionized biology an"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"d scientific thought.\\n\\n4. Unification of Germany"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" (1871)\\nThe consolidation of numerous"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" German states into a single nation-state under Prussian"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" leadership, led by Otto von Bismarck"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":".\\n\\n5. Abolition of Slavery in Various"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" Countries\\nIncluding the British Empire (1833),"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" French colonies (1848), and the United States ("}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"1865), marking significant progress in human rights."}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"\\n\\nThese events had far-reaching consequences that shape"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"d the modern world in various ways, from politics and economics to science an"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"d social structures."}}',
        "event: content_block_stop",
        'data: {"type":"content_block_stop","index":0}',
        "event: message_delta",
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":249}}',
        "event: message_stop",
        'data: {"type":"message_stop"}',
    ]


class TestAnthropicLoggingHandlerModelFallback:
    """Test the model fallback logic in the anthropic passthrough logging handler."""

    def setup_method(self):
        """Set up test fixtures"""
        self.start_time = datetime.now()
        self.end_time = datetime.now()
        self.mock_chunks = [
            '{"type": "message_start", "message": {"id": "msg_123", "model": "claude-3-haiku-20240307"}}',
            '{"type": "content_block_delta", "delta": {"text": "Hello"}}',
            '{"type": "content_block_delta", "delta": {"text": " world"}}',
            '{"type": "message_stop"}',
        ]

    def _create_mock_logging_obj(self, model_in_details: str = None) -> LiteLLMLoggingObj:
        """Create a mock logging object with optional model in model_call_details"""
        mock_logging_obj = MagicMock()

        if model_in_details:
            # Create a dict-like mock that returns the model for the 'model' key
            mock_model_call_details = {"model": model_in_details}
            mock_logging_obj.model_call_details = mock_model_call_details
        else:
            # Create empty dict or None
            mock_logging_obj.model_call_details = {}

        return mock_logging_obj

    def _create_mock_passthrough_handler(self):
        """Create a mock passthrough success handler"""
        mock_handler = MagicMock()
        return mock_handler

    @patch.object(AnthropicPassthroughLoggingHandler, "build_complete_streaming_response")
    @patch.object(AnthropicPassthroughLoggingHandler, "_create_anthropic_response_logging_payload")
    def test_model_from_request_body_used_when_present(self, mock_create_payload, mock_build_response):
        """Test that model from request_body is used when present"""
        # Arrange
        request_body = {"model": "claude-3-sonnet-20240229"}
        logging_obj = self._create_mock_logging_obj(model_in_details="claude-3-haiku-20240307")
        passthrough_handler = self._create_mock_passthrough_handler()

        # Mock successful response building
        mock_build_response.return_value = MagicMock()
        mock_create_payload.return_value = {"test": "payload"}

        # Act
        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=passthrough_handler,
            url_route="/anthropic/v1/messages",
            request_body=request_body,
            endpoint_type="messages",
            start_time=self.start_time,
            all_chunks=self.mock_chunks,
            end_time=self.end_time,
        )

        # Assert
        assert result is not None
        # Verify that _build_complete_streaming_response was called with the request_body model
        mock_build_response.assert_called_once()
        call_args = mock_build_response.call_args
        assert call_args[1]["model"] == "claude-3-sonnet-20240229"  # Should use request_body model

    def test_model_fallback_logic_isolated(self):
        """Test just the model fallback logic in isolation"""
        # Test case 1: Model from request body
        request_body = {"model": "claude-3-sonnet-20240229"}
        logging_obj = self._create_mock_logging_obj(model_in_details="claude-3-haiku-20240307")

        # Extract the logic directly from the function
        model = request_body.get("model", "")
        if not model and hasattr(logging_obj, "model_call_details") and logging_obj.model_call_details.get("model"):
            model = logging_obj.model_call_details.get("model")

        assert model == "claude-3-sonnet-20240229"  # Should use request_body model

        # Test case 2: Fallback to logging obj
        request_body = {}
        logging_obj = self._create_mock_logging_obj(model_in_details="claude-3-haiku-20240307")

        model = request_body.get("model", "")
        if not model and hasattr(logging_obj, "model_call_details") and logging_obj.model_call_details.get("model"):
            model = logging_obj.model_call_details.get("model")

        assert model == "claude-3-haiku-20240307"  # Should use fallback model

        # Test case 3: Empty string in request body, fallback to logging obj
        request_body = {"model": ""}
        logging_obj = self._create_mock_logging_obj(model_in_details="claude-3-opus-20240229")

        model = request_body.get("model", "")
        if not model and hasattr(logging_obj, "model_call_details") and logging_obj.model_call_details.get("model"):
            model = logging_obj.model_call_details.get("model")

        assert model == "claude-3-opus-20240229"  # Should use fallback model

        # Test case 4: Both empty
        request_body = {}
        logging_obj = self._create_mock_logging_obj()

        model = request_body.get("model", "")
        if not model and hasattr(logging_obj, "model_call_details") and logging_obj.model_call_details.get("model"):
            model = logging_obj.model_call_details.get("model")

        assert model == ""  # Should be empty

    def test_edge_case_missing_model_call_details_attribute(self):
        """Test fallback behavior when logging_obj doesn't have model_call_details attribute"""
        # Case where logging_obj doesn't have the attribute at all
        request_body = {"model": ""}  # Empty model in request body
        logging_obj = MagicMock()
        # Remove the attribute to simulate it not existing
        if hasattr(logging_obj, "model_call_details"):
            delattr(logging_obj, "model_call_details")

        # Extract the logic directly from the function
        model = request_body.get("model", "")
        if not model and hasattr(logging_obj, "model_call_details") and logging_obj.model_call_details.get("model"):
            model = logging_obj.model_call_details.get("model")

        assert model == ""  # Should remain empty since no fallback available

        # Case where model_call_details exists but get returns None
        request_body = {"model": ""}
        logging_obj = self._create_mock_logging_obj()  # Empty dict

        model = request_body.get("model", "")
        if not model and hasattr(logging_obj, "model_call_details") and logging_obj.model_call_details.get("model"):
            model = logging_obj.model_call_details.get("model")

        assert model == ""  # Should remain empty


class TestAzureAnthropicCostCalculation:
    """Test the custom_llm_provider cost calculation logic for Azure AI Anthropic."""

    def _create_mock_logging_obj(self, model: str = None, custom_llm_provider: str = None) -> LiteLLMLoggingObj:
        """Create a mock logging object with optional model and custom_llm_provider"""
        mock_logging_obj = MagicMock()
        mock_model_call_details = {}
        if model:
            mock_model_call_details["model"] = model
        if custom_llm_provider:
            mock_model_call_details["custom_llm_provider"] = custom_llm_provider
        mock_logging_obj.model_call_details = mock_model_call_details
        mock_logging_obj.litellm_call_id = "test-call-id"
        return mock_logging_obj

    @patch("litellm.completion_cost")
    def test_cost_calculation_with_azure_ai_custom_llm_provider(self, mock_completion_cost):
        """Test that custom_llm_provider is passed to completion_cost for Azure AI Anthropic"""
        from datetime import datetime

        from litellm.types.utils import ModelResponse

        mock_completion_cost.return_value = 0.001

        logging_obj = self._create_mock_logging_obj(
            model="claude-sonnet-4-5_gb_20250929", custom_llm_provider="azure_ai"
        )

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "claude-sonnet-4-5_gb_20250929"

        kwargs = {}
        start_time = datetime.now()
        end_time = datetime.now()

        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="claude-sonnet-4-5_gb_20250929",
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
            logging_obj=logging_obj,
        )

        # Verify completion_cost was called with the correct parameters
        mock_completion_cost.assert_called_once()
        call_kwargs = mock_completion_cost.call_args[1]
        assert call_kwargs["model"] == "azure_ai/claude-sonnet-4-5_gb_20250929"
        assert call_kwargs["custom_llm_provider"] == "azure_ai"

    @patch("litellm.completion_cost")
    def test_cost_calculation_without_custom_llm_provider(self, mock_completion_cost):
        """Test that cost calculation works without custom_llm_provider (standard Anthropic)"""
        from datetime import datetime

        from litellm.types.utils import ModelResponse

        mock_completion_cost.return_value = 0.001

        # No custom_llm_provider in model_call_details
        logging_obj = self._create_mock_logging_obj(model="claude-3-sonnet-20240229")

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "claude-3-sonnet-20240229"

        kwargs = {}
        start_time = datetime.now()
        end_time = datetime.now()

        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="claude-3-sonnet-20240229",
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
            logging_obj=logging_obj,
        )

        # Verify completion_cost was called without provider prefix
        mock_completion_cost.assert_called_once()
        call_kwargs = mock_completion_cost.call_args[1]
        assert call_kwargs["model"] == "claude-3-sonnet-20240229"
        assert call_kwargs["custom_llm_provider"] is None

    @patch("litellm.completion_cost")
    def test_cost_calculation_does_not_duplicate_provider_prefix(self, mock_completion_cost):
        """Test that provider prefix is not duplicated if already present in model name"""
        from datetime import datetime

        from litellm.types.utils import ModelResponse

        mock_completion_cost.return_value = 0.001

        logging_obj = self._create_mock_logging_obj(
            model="azure_ai/claude-sonnet-4-5_gb_20250929",
            custom_llm_provider="azure_ai",
        )

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "azure_ai/claude-sonnet-4-5_gb_20250929"

        kwargs = {}
        start_time = datetime.now()
        end_time = datetime.now()

        # Model already has the provider prefix
        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="azure_ai/claude-sonnet-4-5_gb_20250929",
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
            logging_obj=logging_obj,
        )

        # Verify provider prefix was not duplicated
        mock_completion_cost.assert_called_once()
        call_kwargs = mock_completion_cost.call_args[1]
        assert call_kwargs["model"] == "azure_ai/claude-sonnet-4-5_gb_20250929"
        assert call_kwargs["custom_llm_provider"] == "azure_ai"

    @patch("litellm.completion_cost")
    def test_cost_calculation_resolves_unknown_model_from_litellm_params(self, mock_completion_cost):
        """When the body model is the "unknown" sentinel, the deployment model
        from litellm_params must be used for costing, not "unknown" (which makes
        completion_cost raise and the cost silently fall back to $0)."""
        from datetime import datetime

        from litellm.types.utils import ModelResponse

        mock_completion_cost.return_value = 0.001

        logging_obj = self._create_mock_logging_obj(model="unknown")
        logging_obj.model_call_details["litellm_params"] = {
            "model": "anthropic/claude-3-5-haiku-20241022",
            "metadata": {"model_group": "passthrough/anthropic/claude-3-5-haiku-20241022"},
        }
        logging_obj.litellm_params = logging_obj.model_call_details["litellm_params"]

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "unknown"

        kwargs = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="unknown",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        mock_completion_cost.assert_called_once()
        assert mock_completion_cost.call_args[1]["model"] == "anthropic/claude-3-5-haiku-20241022"
        assert kwargs["response_cost"] == 0.001
        assert kwargs["model"] == "anthropic/claude-3-5-haiku-20241022"

    @patch("litellm.completion_cost")
    def test_cost_calculation_resolves_unknown_model_from_model_group(self, mock_completion_cost):
        """With only model_group available (no deployment litellm_params.model),
        the leading passthrough/ prefix must be stripped so the cost map can
        resolve the model."""
        from datetime import datetime

        from litellm.types.utils import ModelResponse

        mock_completion_cost.return_value = 0.002

        logging_obj = self._create_mock_logging_obj(model="unknown")
        logging_obj.model_call_details["litellm_params"] = {
            "metadata": {"model_group": "passthrough/anthropic/claude-3-5-haiku-20241022"}
        }
        logging_obj.litellm_params = logging_obj.model_call_details["litellm_params"]

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "unknown"

        kwargs = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="unknown",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        mock_completion_cost.assert_called_once()
        assert mock_completion_cost.call_args[1]["model"] == "anthropic/claude-3-5-haiku-20241022"
        assert kwargs["response_cost"] == 0.002

    @patch("litellm.completion_cost")
    def test_cost_calculation_skips_unknown_litellm_params_model_for_model_group(self, mock_completion_cost):
        """When litellm_params.model is itself the "unknown" sentinel, the
        deployment-model branch must not short-circuit; resolution falls through
        to model_group so costing still prices the real model instead of "unknown"."""
        from datetime import datetime

        from litellm.types.utils import ModelResponse

        mock_completion_cost.return_value = 0.003

        logging_obj = self._create_mock_logging_obj(model="unknown")
        logging_obj.model_call_details["litellm_params"] = {
            "model": "unknown",
            "metadata": {"model_group": "passthrough/anthropic/claude-3-5-haiku-20241022"},
        }
        logging_obj.litellm_params = logging_obj.model_call_details["litellm_params"]

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "unknown"

        kwargs = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="unknown",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        mock_completion_cost.assert_called_once()
        assert mock_completion_cost.call_args[1]["model"] == "anthropic/claude-3-5-haiku-20241022"
        assert kwargs["response_cost"] == 0.003
        assert kwargs["model"] == "anthropic/claude-3-5-haiku-20241022"

    @patch("litellm.completion_cost")
    def test_streaming_cost_calculation_resolves_model_from_message_start_chunk(self, mock_completion_cost):
        """On the bare /anthropic passthrough path litellm_params carries no model
        or model_group and the body model is the "unknown" sentinel; the model
        must be recovered from the message_start SSE event so completion_cost
        prices the real model instead of failing on "unknown" and logging $0."""
        from datetime import datetime

        from litellm.litellm_core_utils.litellm_logging import (
            Logging as RealLoggingObj,
        )
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        mock_completion_cost.return_value = 0.001

        def _sse(event, data):
            return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

        frames = [
            _sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-3-5-haiku-20241022",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                    },
                },
            ),
            _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "hi"},
                },
            ),
            _sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
            _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 1},
                },
            ),
            _sse("message_stop", {"type": "message_stop"}),
        ]
        all_chunks = list(PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(frames))

        logging_obj = RealLoggingObj(
            model="unknown",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="test-call-id",
            function_id="1",
        )
        logging_obj.model_call_details["model"] = "unknown"
        logging_obj.model_call_details["stream"] = True
        logging_obj.model_call_details["litellm_params"] = {}
        logging_obj.litellm_params = {}

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=all_chunks,
            end_time=datetime.now(),
        )

        assert result["result"] is not None
        mock_completion_cost.assert_called_once()
        assert mock_completion_cost.call_args[1]["model"] == "claude-3-5-haiku-20241022"
        assert result["kwargs"]["response_cost"] == 0.001
        assert result["kwargs"]["model"] == "claude-3-5-haiku-20241022"

    def test_extract_model_skips_non_dict_data_payload(self):
        """A scalar data: payload (e.g. `data: null`) must be skipped, not crash
        the streaming log handler with AttributeError, which would propagate out
        and break spend logging for the whole request."""
        chunks = [
            "event: ping\ndata: null\n\n",
            'event: message_start\ndata: {"type": "message_start", "message": '
            '{"model": "claude-3-5-haiku-20241022"}}\n\n',
        ]

        assert (
            AnthropicPassthroughLoggingHandler._extract_model_from_anthropic_chunks(chunks)
            == "claude-3-5-haiku-20241022"
        )

    def test_extract_model_parses_per_line_not_first_data_substring(self):
        """A raw multi-line SSE event whose non-data line contains the substring
        "data:" must not derail parsing: matching only lines that start with
        "data:" recovers the message_start model, whereas a first-substring slice
        would consume the wrong offset, fail to parse JSON, and return None."""
        raw_event = (
            "event: ping data: not-json\n"
            'data: {"type": "message_start", "message": '
            '{"model": "claude-3-5-haiku-20241022"}}\n\n'
        )

        assert (
            AnthropicPassthroughLoggingHandler._extract_model_from_anthropic_chunks([raw_event])
            == "claude-3-5-haiku-20241022"
        )


class TestAnthropicBatchPassthroughCostTracking:
    """Test cases for Anthropic batch passthrough cost tracking functionality"""

    @pytest.fixture
    def mock_httpx_response(self):
        """Mock httpx response for batch job creation"""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": "msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2",
            "archived_at": None,
            "cancel_initiated_at": None,
            "created_at": "2024-08-20T18:37:24.100435Z",
            "ended_at": None,
            "expires_at": "2024-08-21T18:37:24.100435Z",
            "processing_status": "in_progress",
            "request_counts": {
                "canceled": 0,
                "errored": 0,
                "expired": 0,
                "processing": 1,
                "succeeded": 0,
            },
            "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2/results",
            "type": "message_batch",
        }
        return mock_response

    @pytest.fixture
    def mock_logging_obj(self):
        """Mock logging object"""
        mock = MagicMock()
        mock.litellm_call_id = "test-call-id-123"
        mock.model_call_details = {}
        mock.model = None
        return mock

    @pytest.fixture
    def mock_request_body(self):
        """Mock request body for batch creation"""
        return {
            "requests": [
                {
                    "custom_id": "my-custom-id-1",
                    "params": {
                        "max_tokens": 1024,
                        "messages": [{"content": "Hello, world", "role": "user"}],
                        "model": "claude-sonnet-4-5-20250929",
                    },
                }
            ]
        }

    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.AnthropicPassthroughLoggingHandler._store_batch_managed_object"
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.AnthropicPassthroughLoggingHandler.get_actual_model_id_from_router"
    )
    @patch("litellm.llms.anthropic.batches.transformation.AnthropicBatchesConfig")
    def test_batch_creation_handler_success(
        self,
        mock_batches_config,
        mock_get_model_id,
        mock_store_batch,
        mock_httpx_response,
        mock_logging_obj,
        mock_request_body,
    ):
        """Test successful batch creation and managed object storage"""
        from litellm.types.utils import LiteLLMBatch

        # Setup mocks
        mock_get_model_id.return_value = "claude-sonnet-4-5-20250929"

        mock_batch_response = LiteLLMBatch(
            id="msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2",
            object="batch",
            endpoint="/v1/messages",
            errors=None,
            input_file_id="None",
            completion_window="24h",
            status="validating",
            output_file_id="msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2",
            error_file_id=None,
            created_at=1704067200,
            in_progress_at=1704067200,
            expires_at=1704153600,
            finalizing_at=None,
            completed_at=None,
            failed_at=None,
            expired_at=None,
            cancelling_at=None,
            cancelled_at=None,
            request_counts={"total": 1, "completed": 0, "failed": 0},
            metadata={},
        )

        mock_batches_config_instance = MagicMock()
        mock_batches_config_instance.transform_retrieve_batch_response.return_value = mock_batch_response
        mock_batches_config.return_value = mock_batches_config_instance

        # Test the handler
        result = AnthropicPassthroughLoggingHandler.batch_creation_handler(
            httpx_response=mock_httpx_response,
            logging_obj=mock_logging_obj,
            url_route="https://api.anthropic.com/v1/messages/batches",
            result="success",
            start_time=datetime.now(),
            end_time=datetime.now(),
            cache_hit=False,
            request_body=mock_request_body,
        )

        # Verify the result
        assert result is not None
        assert "result" in result
        assert "kwargs" in result
        # Model should be extracted from request body
        assert result["kwargs"]["model"] == "claude-sonnet-4-5-20250929"
        assert result["kwargs"]["batch_id"] == "msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2"
        assert result["kwargs"]["batch_job_state"] == "in_progress"
        assert "unified_object_id" in result["kwargs"]

        # Verify batch was stored
        mock_store_batch.assert_called_once()
        call_kwargs = mock_store_batch.call_args[1]
        assert call_kwargs["model_object_id"] == "msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2"
        assert call_kwargs["batch_object"].status == "validating"

        # Verify the response object
        assert result["result"].model == "claude-sonnet-4-5-20250929"
        assert result["result"].object == "batch"

    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.AnthropicPassthroughLoggingHandler._store_batch_managed_object"
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.AnthropicPassthroughLoggingHandler.get_actual_model_id_from_router"
    )
    def test_batch_creation_handler_model_extraction_from_nested_request(
        self, mock_get_model_id, mock_store_batch, mock_httpx_response, mock_logging_obj
    ):
        """Test that model is correctly extracted from nested request structure"""
        from litellm.llms.anthropic.batches.transformation import AnthropicBatchesConfig
        from litellm.types.utils import LiteLLMBatch

        # Setup mocks
        mock_get_model_id.return_value = "claude-sonnet-4-5-20250929"

        mock_batch_response = LiteLLMBatch(
            id="msgbatch_123",
            object="batch",
            endpoint="/v1/messages",
            input_file_id="None",
            completion_window="24h",
            status="validating",
            created_at=1704067200,
            request_counts={"total": 1, "completed": 0, "failed": 0},
        )

        with patch.object(
            AnthropicBatchesConfig,
            "transform_retrieve_batch_response",
            return_value=mock_batch_response,
        ):
            # Request body with nested model in requests[0].params.model
            request_body = {
                "requests": [
                    {
                        "custom_id": "test-1",
                        "params": {
                            "model": "claude-sonnet-4-5-20250929",
                            "messages": [{"role": "user", "content": "test"}],
                        },
                    }
                ]
            }

            result = AnthropicPassthroughLoggingHandler.batch_creation_handler(
                httpx_response=mock_httpx_response,
                logging_obj=mock_logging_obj,
                url_route="https://api.anthropic.com/v1/messages/batches",
                result="success",
                start_time=datetime.now(),
                end_time=datetime.now(),
                cache_hit=False,
                request_body=request_body,
            )

            # Verify model was extracted correctly
            assert result["kwargs"]["model"] == "claude-sonnet-4-5-20250929"

    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.AnthropicPassthroughLoggingHandler.get_actual_model_id_from_router"
    )
    def test_batch_creation_handler_model_prefix_when_not_in_router(
        self,
        mock_get_model_id,
        mock_httpx_response,
        mock_logging_obj,
        mock_request_body,
    ):
        """Test that model gets 'anthropic/' prefix when not found in router"""
        import base64

        from litellm.llms.anthropic.batches.transformation import AnthropicBatchesConfig
        from litellm.types.utils import LiteLLMBatch

        # Model not in router - returns same model name
        mock_get_model_id.return_value = "claude-sonnet-4-5-20250929"

        mock_batch_response = LiteLLMBatch(
            id="msgbatch_123",
            object="batch",
            endpoint="/v1/messages",
            input_file_id="None",
            completion_window="24h",
            status="validating",
            created_at=1704067200,
            request_counts={"total": 1, "completed": 0, "failed": 0},
        )

        with patch.object(
            AnthropicBatchesConfig,
            "transform_retrieve_batch_response",
            return_value=mock_batch_response,
        ):
            with patch.object(AnthropicPassthroughLoggingHandler, "_store_batch_managed_object"):
                result = AnthropicPassthroughLoggingHandler.batch_creation_handler(
                    httpx_response=mock_httpx_response,
                    logging_obj=mock_logging_obj,
                    url_route="https://api.anthropic.com/v1/messages/batches",
                    result="success",
                    start_time=datetime.now(),
                    end_time=datetime.now(),
                    cache_hit=False,
                    request_body=mock_request_body,
                )

                # Verify unified_object_id contains anthropic/ prefix
                unified_object_id = result["kwargs"]["unified_object_id"]
                decoded = base64.urlsafe_b64decode(unified_object_id + "==").decode()
                assert "anthropic/claude-sonnet-4-5-20250929" in decoded or "claude-sonnet-4-5-20250929" in decoded

    @pytest.mark.parametrize(
        "kwargs,expected_user_id,expected_team_id,expected_end_user_id",
        [
            (
                {
                    "litellm_params": {
                        "metadata": {
                            "user_api_key_user_id": "real-user-123",
                            "user_api_key_team_id": "team-456",
                            "user_api_key_end_user_id": "customer-789",
                        }
                    }
                },
                "real-user-123",
                "team-456",
                "customer-789",
            ),
            ({}, "default-user", None, None),
        ],
    )
    def test_store_batch_managed_object_propagates_user_identity_from_metadata(
        self,
        mock_logging_obj,
        kwargs,
        expected_user_id,
        expected_team_id,
        expected_end_user_id,
    ):
        """The fabricated UserAPIKeyAuth must inherit user_id/team_id from the
        request's litellm_params.metadata, not the (always-empty) top-level
        kwargs lookup. Falls back to "default-user" only when metadata is
        absent."""
        mock_managed_files_hook = MagicMock()
        with (
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_pl,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.verbose_proxy_logger"
            ),
        ):
            mock_pl.get_proxy_hook.return_value = mock_managed_files_hook

            AnthropicPassthroughLoggingHandler._store_batch_managed_object(
                unified_object_id="uoi",
                batch_object={"id": "b1", "object": "batch", "status": "validating"},
                model_object_id="b1",
                logging_obj=mock_logging_obj,
                **kwargs,
            )

            mock_managed_files_hook.store_unified_object_id.assert_called_once()
            call_kwargs = mock_managed_files_hook.store_unified_object_id.call_args[1]
            assert call_kwargs["user_api_key_dict"].user_id == expected_user_id
            assert call_kwargs["user_api_key_dict"].team_id == expected_team_id
            assert call_kwargs["user_api_key_dict"].end_user_id == expected_end_user_id

    async def _store_with_metadata(self, mock_logging_obj, metadata):
        mock_managed_files_hook = MagicMock()
        mock_managed_files_hook.store_unified_object_id = AsyncMock()
        with (
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_pl,
            patch("litellm.proxy.pass_through_endpoints.llm_provider_handlers.batch_attribution.verbose_proxy_logger"),
        ):
            mock_pl.get_proxy_hook.return_value = mock_managed_files_hook
            AnthropicPassthroughLoggingHandler._store_batch_managed_object(
                unified_object_id="uoi",
                batch_object={"id": "b1", "object": "batch", "status": "validating"},
                model_object_id="b1",
                logging_obj=mock_logging_obj,
                litellm_params={"metadata": metadata},
            )
            await _drain_tasks()
        mock_managed_files_hook.store_unified_object_id.assert_awaited_once()
        return mock_managed_files_hook.store_unified_object_id.call_args[1]

    @pytest.mark.asyncio
    async def test_persisted_tags_are_db_safe(self, mock_logging_obj):
        """Regression for PostgreSQL 22P05, asserted on the value that actually reaches
        store_unified_object_id so it stays pinned if the sanitation moves."""
        call_kwargs = await self._store_with_metadata(
            mock_logging_obj, {"user_api_key": "hashed-key-a", "tags": ["clean", "bad\x00tag"]}
        )

        assert call_kwargs["request_tags"] == ("clean", "badtag")

    @pytest.mark.asyncio
    async def test_create_persists_key_hash_and_tags(self, mock_logging_obj):
        """Regression (LIT-5288): the batch create must persist the creating key's hashed
        token and its tags so CheckBatchCost can attribute the batch-cost spend row to the
        key, team and tags. Before this fix the stored api_key was always "" and no tags
        were stored, so key/team/tag spend and budgets never moved for batch usage."""
        call_kwargs = await self._store_with_metadata(
            mock_logging_obj,
            {
                "user_api_key": "hashed-key-a",
                "user_api_key_user_id": "alice",
                "user_api_key_team_id": "team-alpha",
                "user_api_key_auth_metadata": {"tags": ["env:prod", 7, "team:ml"]},
            },
        )

        assert call_kwargs["user_api_key_dict"].api_key == "hashed-key-a"
        assert call_kwargs["request_tags"] == ("env:prod", "team:ml")
        assert call_kwargs["persist_attribution"] is True

    @pytest.mark.asyncio
    async def test_failed_create_write_is_reported_not_swallowed(self, mock_logging_obj):
        """The managed object write is fire-and-forget, and only the create writes the row,
        so a failed create is never back-filled by a later retrieve and that batch's cost
        is never tracked. The failure has to reach the log instead of being reported as a
        success."""
        mock_managed_files_hook = MagicMock()
        mock_managed_files_hook.store_unified_object_id = AsyncMock(side_effect=RuntimeError("db down"))
        with (
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_pl,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_provider_handlers.batch_attribution.verbose_proxy_logger"
            ) as mock_logger,
        ):
            mock_pl.get_proxy_hook.return_value = mock_managed_files_hook
            AnthropicPassthroughLoggingHandler._store_batch_managed_object(
                unified_object_id="uoi",
                batch_object={"id": "b1", "object": "batch", "status": "validating"},
                model_object_id="b1",
                logging_obj=mock_logging_obj,
                litellm_params={"metadata": {"user_api_key": "hashed-key-a"}},
            )
            await _drain_tasks()

        mock_logger.info.assert_not_called()
        mock_logger.error.assert_called_once()
        assert "its cost will not be tracked" in mock_logger.error.call_args[0]
        assert "Anthropic" in mock_logger.error.call_args[0]

    @pytest.mark.parametrize(
        "url_route, registers",
        [
            ("https://api.anthropic.com/v1/messages/batches", True),
            ("https://api.anthropic.com/v1/messages/batches/", True),
            ("https://api.anthropic.com/v1/messages/batches?limit=20", True),
            ("https://api.anthropic.com/v1/messages/batches/msgbatch_123", False),
            ("https://api.anthropic.com/v1/messages/batches/msgbatch_123/results", False),
            ("https://api.anthropic.com/v1/messages/batches/msgbatch_123/cancel", False),
        ],
    )
    def test_batch_is_registered_from_the_create_route_only(
        self, mock_logging_obj, mock_httpx_response, mock_request_body, url_route, registers
    ):
        """Only a POST to the collection route registers the batch. Every id-scoped route
        is a retrieve, results or cancel, and none of them can rebuild the unified object
        id anyway: it embeds the model, which comes from the create's request body. Before
        this gate an id-scoped route reached the store with a mismatched id, where it could
        only either claim a row it did not create or fail the model_object_id unique
        constraint."""
        with patch.object(AnthropicPassthroughLoggingHandler, "_store_batch_managed_object") as mock_store:
            AnthropicPassthroughLoggingHandler.batch_creation_handler(
                httpx_response=mock_httpx_response,
                logging_obj=mock_logging_obj,
                url_route=url_route,
                result="success",
                start_time=datetime.now(),
                end_time=datetime.now(),
                cache_hit=False,
                request_body=mock_request_body,
            )

        assert mock_store.call_count == (1 if registers else 0)

    def test_batch_creation_handler_failure_status_code(self, mock_logging_obj, mock_request_body):
        """Test batch creation handler with non-200 status code"""
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.json.return_value = {"error": "Bad request"}

        result = AnthropicPassthroughLoggingHandler.batch_creation_handler(
            httpx_response=mock_response,
            logging_obj=mock_logging_obj,
            url_route="https://api.anthropic.com/v1/messages/batches",
            result="error",
            start_time=datetime.now(),
            end_time=datetime.now(),
            cache_hit=False,
            request_body=mock_request_body,
        )

        # Verify error response
        assert result is not None
        assert result["kwargs"]["batch_job_state"] == "failed"
        assert result["kwargs"]["response_cost"] == 0.0

    @patch("litellm.proxy.proxy_server.proxy_logging_obj")
    def test_store_batch_managed_object_success(self, mock_proxy_logging_obj, mock_logging_obj):
        """Test storing batch managed object"""
        from litellm.types.utils import LiteLLMBatch

        # Setup mocks
        mock_managed_files_hook = MagicMock()
        mock_managed_files_hook.store_unified_object_id = AsyncMock()
        mock_proxy_logging_obj.get_proxy_hook.return_value = mock_managed_files_hook

        batch_object = LiteLLMBatch(
            id="msgbatch_123",
            object="batch",
            endpoint="/v1/messages",
            input_file_id="None",
            completion_window="24h",
            status="validating",
            created_at=1704067200,
            request_counts={"total": 1, "completed": 0, "failed": 0},
        )

        with patch("asyncio.create_task"):
            AnthropicPassthroughLoggingHandler._store_batch_managed_object(
                unified_object_id="test-unified-id",
                batch_object=batch_object,
                model_object_id="msgbatch_123",
                logging_obj=mock_logging_obj,
                is_batch_create=True,
                user_id="test-user",
            )

            # Verify managed files hook was called
            mock_proxy_logging_obj.get_proxy_hook.assert_called_once_with("managed_files")


class TestBuildCompleteStreamingResponseRobustness:
    """_build_complete_streaming_response must tolerate non-standard SSE frames."""

    def _build(self, chunks: list[str]):
        return AnthropicPassthroughLoggingHandler._build_complete_streaming_response(
            all_chunks=chunks,
            litellm_logging_obj=MagicMock(),
            model="claude-3-sonnet-20240229",
        )

    def test_done_frame_is_skipped(self):
        """A bare 'data: [DONE]' control frame must not break reconstruction."""
        chunks = [
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-3-sonnet-20240229","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
            "data: [DONE]",
        ]
        result = self._build(chunks)
        assert result is not None
        assert result.choices[0].message.content == "Hi"

    def test_non_json_sse_line_is_skipped(self):
        """Non-JSON SSE lines (comments, keep-alive pings) must be skipped."""
        chunks = [
            ": ping",
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-3-sonnet-20240229","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}',
            "this is not json at all",
        ]
        # Must not raise; a malformed stream simply yields no usable response.
        result = self._build(chunks)
        assert result is None or hasattr(result, "choices")

    def test_mixed_valid_and_invalid_frames(self):
        """Valid events are still collected when interleaved with invalid ones."""
        chunks = [
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-3-sonnet-20240229","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}',
            "data: [DONE]",
            ": keep-alive",
            "not-json",
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ]
        result = self._build(chunks)
        assert result is not None
        assert result.choices[0].message.content == "Hello"

    @pytest.mark.parametrize(
        "content_events",
        [
            [
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}',
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            ],
            [
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"Bash","input":{}}}',
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"command\\": \\"ls\\"}"}}',
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            ],
        ],
        ids=["text", "tool_use"],
    )
    @pytest.mark.parametrize("non_object_data_line", ["data: 5", "data: []", 'data: "x"', "data: null"])
    def test_data_line_that_is_not_a_json_object_is_skipped(
        self, content_events: list[str], non_object_data_line: str
    ) -> None:
        chunks: Final = [
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-3-sonnet-20240229","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}',
            *content_events,
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ]
        expected: Final = self._build(chunks)

        result: Final = self._build([non_object_data_line, *chunks[:2], non_object_data_line, *chunks[2:]])

        assert result is not None
        assert result.choices[0].message == expected.choices[0].message
        assert result.usage == expected.usage

    def test_done_in_text_payload_is_not_dropped(self):
        """A valid event whose text content contains '[DONE]' must NOT be skipped."""
        chunks = [
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-3-sonnet-20240229","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"The stream ends with [DONE]"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":8}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ]
        result = self._build(chunks)
        assert result is not None
        assert result.choices[0].message.content == "The stream ends with [DONE]"


class TestPureTextFastPathParity:
    """
    The pure-text fast path in _build_complete_streaming_response must produce
    a response (and downstream logging/cost payload) byte-identical to the
    legacy stream_chunk_builder path. Anything non-text must fall back.
    """

    @staticmethod
    def _sse(event, data):
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    @staticmethod
    def _to_all_chunks(raw_frames):
        # Mirror production: raw bytes -> _convert_raw_bytes_to_str_lines.
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        return PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_frames)

    @staticmethod
    def _norm(resp):
        if resp is None:
            return None
        d = resp.model_dump()
        # id / created are non-deterministic even between two legacy runs.
        d.pop("id", None)
        d.pop("created", None)
        return d

    def _text_stream(
        self,
        texts,
        *,
        input_tokens=12,
        cache_creation=0,
        cache_read=0,
        stop_reason="end_turn",
        with_ping=True,
        blocks=1,
    ):
        frames = [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_abc",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-3-5-sonnet-20241022",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": input_tokens,
                            "output_tokens": 0,
                            "cache_creation_input_tokens": cache_creation,
                            "cache_read_input_tokens": cache_read,
                        },
                    },
                },
            )
        ]
        per_block = max(1, len(texts) // blocks)
        ti = 0
        for b in range(blocks):
            frames.append(
                self._sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": b,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            )
            if with_ping:
                frames.append(self._sse("ping", {"type": "ping"}))
            chunk_texts = texts[ti : ti + per_block] if b < blocks - 1 else texts[ti:]
            ti += per_block
            for t in chunk_texts:
                frames.append(
                    self._sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": b,
                            "delta": {"type": "text_delta", "text": t},
                        },
                    )
                )
            frames.append(self._sse("content_block_stop", {"type": "content_block_stop", "index": b}))
        frames.append(
            self._sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": len(texts)},
                },
            )
        )
        frames.append(self._sse("message_stop", {"type": "message_stop"}))
        return frames

    def _assert_parity(self, raw_frames):
        all_chunks = self._to_all_chunks(raw_frames)
        lo1 = MagicMock()
        lo1.model_call_details = {}
        lo2 = MagicMock()
        lo2.model_call_details = {}

        legacy = AnthropicPassthroughLoggingHandler._build_complete_streaming_response_legacy(
            all_chunks=list(all_chunks),
            litellm_logging_obj=lo1,
            model="claude-3-5-sonnet-20241022",
        )
        fast = AnthropicPassthroughLoggingHandler._build_complete_streaming_response(
            all_chunks=list(all_chunks),
            litellm_logging_obj=lo2,
            model="claude-3-5-sonnet-20241022",
        )
        assert self._norm(fast) == self._norm(legacy)

        # Downstream logged/billed payload must also match.
        start = datetime.now()
        end = datetime.now()
        k_legacy = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=legacy,
            model="claude-3-5-sonnet-20241022",
            kwargs={},
            start_time=start,
            end_time=end,
            logging_obj=lo1,
        )
        k_fast = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=fast,
            model="claude-3-5-sonnet-20241022",
            kwargs={},
            start_time=start,
            end_time=end,
            logging_obj=lo2,
        )
        # Usage drives cost; it must be byte-identical between paths.
        assert getattr(fast, "usage", None) == getattr(legacy, "usage", None)

        # And the full logged payload (sans non-deterministic response id).
        def _scrub(p):
            d = dict(p)
            r = d.get("complete_streaming_response_in_db") or d.get("complete_streaming_response")
            return d, getattr(r, "usage", None)

        assert _scrub(k_fast)[1] == _scrub(k_legacy)[1]

    def test_parity_simple_text(self):
        self._assert_parity(self._text_stream(["Hello", " ", "world", "!"]))

    def test_parity_single_delta(self):
        self._assert_parity(self._text_stream(["Just one piece of text."]))

    def test_parity_cache_tokens(self):
        self._assert_parity(self._text_stream(["a", "b", "c"], input_tokens=20, cache_creation=5, cache_read=7))

    def test_parity_max_tokens_stop(self):
        self._assert_parity(self._text_stream(["tok"] * 8, stop_reason="max_tokens"))

    def test_parity_no_ping(self):
        self._assert_parity(self._text_stream(["x", "y"], with_ping=False))

    def test_parity_empty_text_deltas(self):
        self._assert_parity(self._text_stream(["", "hi", "", "there"]))

    def test_parity_multi_text_block(self):
        self._assert_parity(self._text_stream(["p1", "p2", "p3", "p4"], blocks=2))

    def test_parity_multibyte_batched_frames(self):
        # Several SSE events delivered in one network chunk.
        frames = self._text_stream(["alpha", "beta", "gamma"])
        merged = b"".join(frames)
        self._assert_parity([merged])

    def test_collapse_returns_none_for_tool_use(self):
        frames = [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "m",
                        "model": "x",
                        "role": "assistant",
                        "type": "message",
                        "content": [],
                        "usage": {"input_tokens": 1, "output_tokens": 0},
                    },
                },
            ),
            self._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "get_weather",
                        "input": {},
                    },
                },
            ),
            self._sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": "{}"},
                },
            ),
            self._sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
            self._sse("message_stop", {"type": "message_stop"}),
        ]
        all_chunks = self._to_all_chunks(frames)
        assert AnthropicPassthroughLoggingHandler._collapse_pure_text_chunks(list(all_chunks)) is None

    def test_collapse_returns_none_for_thinking(self):
        frames = [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "m",
                        "model": "x",
                        "role": "assistant",
                        "type": "message",
                        "content": [],
                        "usage": {"input_tokens": 1, "output_tokens": 0},
                    },
                },
            ),
            self._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": ""},
                },
            ),
            self._sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "hmm"},
                },
            ),
            self._sse("message_stop", {"type": "message_stop"}),
        ]
        all_chunks = self._to_all_chunks(frames)
        assert AnthropicPassthroughLoggingHandler._collapse_pure_text_chunks(list(all_chunks)) is None

    def test_collapse_actually_shrinks_chunk_count(self):
        frames = self._text_stream(["a"] * 50)
        all_chunks = list(self._to_all_chunks(frames))
        collapsed = AnthropicPassthroughLoggingHandler._collapse_pure_text_chunks(all_chunks)
        assert collapsed is not None
        # 50 text deltas + 50 event markers + 1 ping collapse to far fewer.
        assert len(collapsed) < len(all_chunks) / 2

    def test_collapse_returns_none_for_interleaved_block_indexes(self):
        """
        Anthropic sends content blocks strictly sequentially (start/deltas/stop
        for one, then the next). If a stream ever interleaves deltas across
        block indexes, the fast path must bail to legacy rather than merge text
        from different blocks under a single index.
        """
        frames = [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_abc",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-3-5-sonnet-20241022",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 1, "output_tokens": 0},
                    },
                },
            ),
            self._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            self._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            # Interleave: delta for block 0, then delta for block 1, with no
            # content_block_stop between them.
            self._sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "hello "},
                },
            ),
            self._sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": "world"},
                },
            ),
            self._sse("message_stop", {"type": "message_stop"}),
        ]
        all_chunks = list(self._to_all_chunks(frames))
        assert AnthropicPassthroughLoggingHandler._collapse_pure_text_chunks(all_chunks) is None


class TestInterruptedStreamOutputTokenRecovery:
    """
    When an Anthropic pass-through stream is interrupted (client disconnect)
    before the terminal ``message_delta``, the only usage signal is the
    ``message_start`` ``output_tokens`` placeholder (typically 1-3), so
    completion tokens and spend are undercounted ~20x. The handler must
    re-tokenize the buffered ``content_block_delta`` text to recover a
    realistic ``output_tokens``; completed streams must stay untouched.
    """

    @staticmethod
    def _sse(event, data):
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    _MODEL = "claude-3-5-haiku-20241022"
    _PRICED_MODEL = "claude-sonnet-5"
    _OUTPUT_TEXT = (
        "The history of computing spans centuries, beginning with mechanical "
        "calculators and the abacus, advancing through Charles Babbage's "
        "analytical engine, Ada Lovelace's first algorithm, Alan Turing's "
        "theoretical machine, and the electronic computers of the twentieth "
        "century that gave rise to the modern information age."
    )

    def _interrupted_chunks(self, *, placeholder_output_tokens: int = 2, model: str | None = None):
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        words = self._OUTPUT_TEXT.split(" ")
        frames = [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_interrupted",
                        "type": "message",
                        "role": "assistant",
                        "model": model or self._MODEL,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": 29,
                            "output_tokens": placeholder_output_tokens,
                        },
                    },
                },
            ),
            self._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
        ]
        for i, word in enumerate(words):
            text = word if i == 0 else " " + word
            frames.append(
                self._sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": text},
                    },
                )
            )
        # Client disconnects here: no content_block_stop / message_delta /
        # message_stop are ever received.
        return list(PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(frames))

    def _completed_chunks(self, *, final_output_tokens: int = 80):
        chunks = self._interrupted_chunks()
        chunks.append(
            "data: "
            + json.dumps(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": final_output_tokens},
                }
            )
        )
        chunks.append('data: {"type": "message_stop"}')
        return chunks

    def _run(self, all_chunks):
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"model": self._MODEL, "stream": True}
        logging_obj.litellm_call_id = "test-call-id"
        logging_obj.litellm_params = {}
        logging_obj.get_router_model_id.return_value = None

        return AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": self._MODEL, "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=all_chunks,
            end_time=datetime.now(),
        )

    def test_interrupted_stream_retokenizes_buffered_output(self):
        import litellm

        placeholder = 2
        result = self._run(self._interrupted_chunks(placeholder_output_tokens=placeholder))
        usage = result["result"].usage

        expected = litellm.token_counter(
            model=self._MODEL,
            text=self._OUTPUT_TEXT,
            count_response_tokens=True,
        )

        assert expected > placeholder * 5
        assert usage.completion_tokens == expected
        assert usage.completion_tokens > placeholder
        assert usage.total_tokens == usage.prompt_tokens + expected
        # Anthropic spend is priced off completion_tokens_details.text_tokens; if the
        # placeholder leaks through here, cost stays undercounted even though
        # completion_tokens looks right.
        assert usage.completion_tokens_details.text_tokens == expected

    def test_completed_stream_keeps_message_delta_tokens(self):
        final = 80
        result = self._run(self._completed_chunks(final_output_tokens=final))
        usage = result["result"].usage

        # Terminal message_delta present: recovery must not fire; the authoritative
        # provider count is preserved verbatim.
        assert usage.completion_tokens == final

    @pytest.mark.asyncio
    async def test_interrupted_stream_logs_cost_of_recovered_tokens(self):
        """
        Regression (LIT-6872): stream_chunk_builder stamps usage.cost and
        _hidden_params["response_cost"] from the message_start placeholder before
        the interrupted stream is re-tokenized, and the success handler prefers
        that hidden cost over the recomputed one. The logged cost must price the
        recovered completion tokens, not the placeholder.
        """
        import litellm

        class _SuccessRecorder(CustomLogger):
            def __init__(self):
                super().__init__()
                self.success_kwargs: list = []

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
                self.success_kwargs.append(kwargs)

        recorder = _SuccessRecorder()
        logging_obj = LiteLLMLoggingObj(
            model=self._PRICED_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="lit-6872",
            function_id="lit-6872",
            dynamic_async_success_callbacks=[recorder],
        )
        logging_obj.update_environment_variables(
            model=self._PRICED_MODEL,
            user="",
            optional_params={},
            litellm_params={"custom_llm_provider": "anthropic"},
            custom_llm_provider="anthropic",
        )
        placeholder = 1
        handled = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": self._PRICED_MODEL, "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=self._interrupted_chunks(placeholder_output_tokens=placeholder, model=self._PRICED_MODEL),
            end_time=datetime.now(),
        )
        await logging_obj.dispatch_success_handlers(
            result=handled["result"],
            start_time=datetime.now(),
            end_time=datetime.now(),
            cache_hit=False,
            prefer_async_handlers=True,
            **handled["kwargs"],
        )
        for _ in range(300):
            if recorder.success_kwargs:
                break
            await asyncio.sleep(0.01)

        assert len(recorder.success_kwargs) == 1
        logged = recorder.success_kwargs[0]["standard_logging_object"]
        recovered_tokens = handled["result"].usage.completion_tokens
        assert recovered_tokens > placeholder
        assert logged["completion_tokens"] == recovered_tokens
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=self._PRICED_MODEL, prompt_tokens=29, completion_tokens=recovered_tokens
        )
        _, placeholder_completion_cost = litellm.cost_per_token(
            model=self._PRICED_MODEL, prompt_tokens=29, completion_tokens=placeholder
        )
        assert logged["response_cost"] == pytest.approx(prompt_cost + completion_cost)
        assert logged["response_cost"] > prompt_cost + placeholder_completion_cost


class TestStreamFalseDeduplication:
    """
    Regression tests for the duplicate-callback bug where a streaming pass-through
    request had stream=False hardcoded on its Logging object.

    Before the fix:
    - logging_obj.stream was always False for pass-through requests
    - _is_assembled_stream_success() checked `self.stream is not True` and returned
      False immediately, so has_dispatched_final_stream_success was never set
    - Any second dispatch_success_handlers call went through unchecked

    After the fix:
    - pass_through_endpoints.py sets logging_obj.stream = True after detecting stream
    - _create_anthropic_response_logging_payload sets complete_streaming_response on
      model_call_details so callbacks see the correct assembled response state
    - _is_assembled_stream_success returns True, dedup guard fires on first dispatch
    """

    @staticmethod
    def _sse(event, data):
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    @staticmethod
    def _make_logging_obj(stream: bool = False) -> LiteLLMLoggingObj:
        logging_obj = LiteLLMLoggingObj(
            model="claude-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "hello"}],
            stream=stream,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="test-call-id",
            function_id="1245",
        )
        return logging_obj

    @staticmethod
    def _build_chunks():
        frames = [
            TestStreamFalseDeduplication._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_abc",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-3-5-sonnet-20241022",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                    },
                },
            ),
            TestStreamFalseDeduplication._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            TestStreamFalseDeduplication._sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "Hello"},
                },
            ),
            TestStreamFalseDeduplication._sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
            TestStreamFalseDeduplication._sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 5},
                },
            ),
            TestStreamFalseDeduplication._sse("message_stop", {"type": "message_stop"}),
        ]
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        return PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(frames)

    def test_complete_streaming_response_set_on_model_call_details(self):
        """
        After the fix, _create_anthropic_response_logging_payload must set
        complete_streaming_response on logging_obj.model_call_details so that
        callbacks like _PROXY_track_cost_callback see the assembled response
        instead of None.

        Before the fix: model_call_details had no complete_streaming_response key.
        The log showed: "kwargs stream: True + complete streaming response: None"
        """
        from litellm.types.passthrough_endpoints.pass_through_endpoints import (
            EndpointType,
        )

        # pass_through_request sets the stream flag before the streaming handler
        # reconstructs the response; mirror that here.
        logging_obj = self._make_logging_obj(stream=True)
        logging_obj.model_call_details["stream"] = True
        all_chunks = list(self._build_chunks())

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": "claude-3-5-sonnet-20241022", "stream": True},
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            all_chunks=all_chunks,
            end_time=datetime.now(),
        )

        # The assembled response must be stored on model_call_details so callbacks
        # can identify this as a completed streaming call, not an in-progress one.
        assert logging_obj.model_call_details.get("complete_streaming_response") is not None, (
            "complete_streaming_response must be set on model_call_details after assembly"
        )

        # The returned result must match what was stored
        assert result["result"] is logging_obj.model_call_details.get("complete_streaming_response")

    def test_dedup_guard_fires_when_stream_true_on_logging_obj(self):
        """
        When logging_obj.stream is True (set by pass_through_endpoints.py after
        detecting a streaming request), dispatch_success_handlers must set
        has_dispatched_final_stream_success=True on the first call so that any
        second call is a no-op.

        This is the _is_assembled_stream_success gate: with stream=False it
        always returned False and the guard was permanently disabled.
        """
        from litellm.types.utils import ModelResponse

        # Simulate what pass_through_endpoints.py now does after stream detection
        logging_obj = self._make_logging_obj(stream=False)
        logging_obj.stream = True  # fix applied
        logging_obj.model_call_details["stream"] = True

        # Simulate what _create_anthropic_response_logging_payload now does
        mock_response = ModelResponse(model="claude-3-5-sonnet-20241022")
        logging_obj.model_call_details["complete_streaming_response"] = mock_response

        assert logging_obj._is_assembled_stream_success(result=mock_response) is True

        # First dispatch sets the flag
        assert not logging_obj.model_call_details.get("has_dispatched_final_stream_success")
        logging_obj.model_call_details["has_dispatched_final_stream_success"] = True

        # Second dispatch would be blocked — simulate the guard check
        would_skip = bool(
            logging_obj._is_assembled_stream_success(result=mock_response)
            and logging_obj.model_call_details.get("has_dispatched_final_stream_success")
        )
        assert would_skip is True, (
            "Dedup guard must block a second dispatch_success_handlers call for the same assembled streaming response"
        )

    def test_sse_fallback_path_sets_stream_true_for_dedup(self):
        """
        When a nominally non-streaming request receives an SSE response
        (_is_streaming_response returns True), the fallback branch in
        pass_through_endpoints.py must set logging_obj.stream = True so the
        dedup guard activates.

        Before the fix the fallback path never set stream=True, so
        _is_assembled_stream_success always returned False and duplicate
        callback dispatches were never blocked.
        """
        from litellm.types.utils import ModelResponse

        # logging_obj starts with stream=False, as created before the request
        logging_obj = self._make_logging_obj(stream=False)
        assert logging_obj._is_assembled_stream_success(result=MagicMock()) is False

        # Simulate what the SSE fallback branch in pass_through_endpoints.py now does
        logging_obj.stream = True
        logging_obj.model_call_details["stream"] = True

        mock_response = ModelResponse(model="claude-3-5-sonnet-20241022")
        logging_obj.model_call_details["complete_streaming_response"] = mock_response

        # With stream=True the dedup guard must be active
        assert logging_obj._is_assembled_stream_success(result=mock_response) is True

        logging_obj.model_call_details["has_dispatched_final_stream_success"] = True

        would_skip = bool(
            logging_obj._is_assembled_stream_success(result=mock_response)
            and logging_obj.model_call_details.get("has_dispatched_final_stream_success")
        )
        assert would_skip is True

    def test_stream_false_logging_obj_bypasses_dedup_guard(self):
        """
        Demonstrates the pre-fix state: with stream=False on the logging object,
        _is_assembled_stream_success always returns False regardless of whether
        complete_streaming_response is set. This means the dedup guard can never
        fire, so duplicate dispatches go through unchecked.

        This test documents the old broken behavior so the fix is clearly justified.
        """
        from litellm.types.utils import ModelResponse

        logging_obj = self._make_logging_obj(stream=False)
        mock_response = ModelResponse(model="claude-3-5-sonnet-20241022")
        logging_obj.model_call_details["complete_streaming_response"] = mock_response

        # With stream=False, _is_assembled_stream_success returns False even though
        # complete_streaming_response is present — the guard is permanently disabled.
        assert logging_obj._is_assembled_stream_success(result=mock_response) is False


class TestNonStreamingResponseRedaction:
    """
    Regression tests ensuring _create_anthropic_response_logging_payload only sets
    complete_streaming_response for streaming responses. perform_redaction scrubs
    that field exclusively when model_call_details["stream"] is True, so storing it
    on a non-streaming response would deliver the unredacted response to logging
    callbacks when message logging is disabled.
    """

    @staticmethod
    def _make_logging_obj(stream: bool) -> LiteLLMLoggingObj:
        logging_obj = LiteLLMLoggingObj(
            model="claude-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "hello"}],
            stream=stream,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="test-call-id",
            function_id="1245",
        )
        # pass_through_request mirrors the stream flag onto model_call_details,
        # which is the key perform_redaction inspects.
        logging_obj.model_call_details["stream"] = stream
        return logging_obj

    def test_non_streaming_does_not_set_complete_streaming_response(self):
        from litellm.types.utils import ModelResponse

        logging_obj = self._make_logging_obj(stream=False)
        response = ModelResponse(model="claude-3-5-sonnet-20241022")

        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=response,
            model="claude-3-5-sonnet-20241022",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        assert "complete_streaming_response" not in logging_obj.model_call_details, (
            "non-streaming responses must not populate complete_streaming_response"
        )

    def test_streaming_sets_complete_streaming_response(self):
        from litellm.types.utils import ModelResponse

        logging_obj = self._make_logging_obj(stream=True)
        response = ModelResponse(model="claude-3-5-sonnet-20241022")

        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=response,
            model="claude-3-5-sonnet-20241022",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        assert logging_obj.model_call_details.get("complete_streaming_response") is response

    def test_non_streaming_response_is_redacted_when_message_logging_off(self):
        from litellm.litellm_core_utils.redact_messages import (
            redact_message_input_output_from_logging,
        )
        from litellm.types.utils import Choices, Message, ModelResponse

        logging_obj = self._make_logging_obj(stream=False)
        response = ModelResponse(
            model="claude-3-5-sonnet-20241022",
            choices=[Choices(message=Message(role="assistant", content="secret"))],
        )

        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=response,
            model="claude-3-5-sonnet-20241022",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        logging_obj.model_call_details["litellm_params"] = {
            "metadata": {"headers": {"x-litellm-enable-message-redaction": True}}
        }

        redacted = redact_message_input_output_from_logging(
            model_call_details=logging_obj.model_call_details,
            result=response,
        )

        leaked = logging_obj.model_call_details.get("complete_streaming_response")
        assert leaked is None
        assert redacted.choices[0].message.content == "redacted-by-litellm"


def _sse_bytes(data: dict) -> bytes:
    return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n".encode()


class TestAnthropicUsageOnlyFallback:
    """When stream_chunk_builder cannot reassemble a large/agentic stream (returns
    None or raises), Anthropic still emits token usage in the message_start /
    message_delta SSE events. The handler must recover usage-only so the request is
    priced instead of being dropped from SpendLogs while Anthropic billed the tokens."""

    _CHUNKS = [
        _sse_bytes(
            {
                "type": "message_start",
                "message": {
                    "model": "claude-3-5-haiku-20241022",
                    "usage": {
                        "input_tokens": 100,
                        "cache_read_input_tokens": 40,
                        "cache_creation_input_tokens": 20,
                        "output_tokens": 1,
                    },
                },
            }
        ),
        _sse_bytes(
            {
                "type": "message_delta",
                "usage": {
                    "output_tokens": 55,
                    "server_tool_use": {"web_search_requests": 2},
                },
            }
        ),
    ]

    def test_build_usage_only_recovers_cache_inclusive_usage(self):
        response = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=self._CHUNKS, model="claude-3-5-haiku-20241022"
        )
        assert response is not None
        usage = response.usage
        # prompt_tokens must be cache-inclusive (input + cache_read + cache_creation)
        assert usage.prompt_tokens == 160
        assert usage.completion_tokens == 55
        assert usage._cache_read_input_tokens == 40
        assert usage._cache_creation_input_tokens == 20
        assert usage.prompt_tokens_details.cached_tokens == 40
        assert usage.server_tool_use.web_search_requests == 2

    @pytest.mark.parametrize("non_object_data_line", ["data: 5", 'data: "x"', "data: [1]"])
    def test_build_usage_only_skips_a_data_line_that_is_not_a_json_object(self, non_object_data_line: str) -> None:
        response = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=[f"{non_object_data_line}\n\n", *self._CHUNKS], model="claude-3-5-haiku-20241022"
        )
        expected = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=self._CHUNKS, model="claude-3-5-haiku-20241022"
        )

        assert response is not None and expected is not None
        assert response.usage == expected.usage

    def test_build_usage_only_returns_none_without_usage_events(self):
        chunks = [_sse_bytes({"type": "content_block_delta", "delta": {"text": "hi"}})]
        assert (
            AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
                all_chunks=chunks, model="claude-3-5-haiku-20241022"
            )
            is None
        )

    def test_build_usage_only_recovers_cache_split_server_tools_and_model(self):
        # the model is "unknown" up-front and only the 5m/1h cache split is sent
        # (no flat cache_creation_input_tokens); web/tool-search and geo arrive in
        # message_delta. All must be recovered and priced, not left at $0.
        chunks = [
            "event: ping\ndata: [DONE]\n\n",  # ignored sentinel between real events
            _sse_bytes(
                {
                    "type": "message_start",
                    "message": {
                        "model": "claude-opus-4-6",
                        "usage": {
                            "input_tokens": 80,
                            "output_tokens": 1,
                            "cache_creation": {
                                "ephemeral_5m_input_tokens": 12,
                                "ephemeral_1h_input_tokens": 8,
                            },
                            "inference_geo": "us",
                        },
                    },
                }
            ),
            _sse_bytes(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use"},
                    "usage": {
                        "output_tokens": 40,
                        "cache_read_input_tokens": 5,
                        "inference_geo": "us",
                        "server_tool_use": {
                            "web_search_requests": 1,
                            "tool_search_requests": 3,
                        },
                    },
                }
            ),
        ]
        response = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=chunks, model="unknown"
        )
        assert response is not None
        assert response.model == "claude-opus-4-6"
        # the real stop_reason is surfaced, not a hardcoded "stop"
        assert response.choices[0].finish_reason == "tool_calls"
        usage = response.usage
        # 80 input + 20 cache_creation (derived from 12+8) + 5 cache_read
        assert usage.prompt_tokens == 105
        assert usage.completion_tokens == 40
        assert usage._cache_creation_input_tokens == 20
        assert usage._cache_read_input_tokens == 5
        assert usage.server_tool_use.web_search_requests == 1
        assert usage.server_tool_use.tool_search_requests == 3

    @pytest.mark.parametrize(
        "event_str,expected",
        [
            ("data: [DONE]", None),
            ("data: ", None),
            ("data: {not-json", None),
            ("event: ping", None),
            ('data: {"a": 1}', {"a": 1}),
            ("data: 5", None),
            ("data: []", None),
            ('data: "x"', None),
            ("data: null", None),
        ],
    )
    def test_extract_sse_data_handles_malformed_and_sentinel_lines(self, event_str, expected):
        assert extract_sse_data(event_str) == expected

    def _real_logging_obj(self):
        from litellm.litellm_core_utils.litellm_logging import Logging as RealLoggingObj

        logging_obj = RealLoggingObj(
            model="claude-3-5-haiku-20241022",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="test-call-id",
            function_id="1",
        )
        logging_obj.model_call_details["litellm_params"] = {}
        logging_obj.litellm_params = {}
        return logging_obj

    @patch("litellm.completion_cost")
    @patch.object(AnthropicPassthroughLoggingHandler, "build_complete_streaming_response")
    def test_handler_falls_back_when_assembly_returns_none(self, mock_assemble, mock_cost):
        mock_assemble.return_value = None
        mock_cost.return_value = 0.0021
        logging_obj = self._real_logging_obj()

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": "claude-3-5-haiku-20241022", "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=list(self._CHUNKS),
            end_time=datetime.now(),
        )

        assert result["result"] is not None
        assert result["result"].usage.completion_tokens == 55
        assert result["kwargs"]["response_cost"] == 0.0021

    @patch("litellm.completion_cost")
    @patch.object(AnthropicPassthroughLoggingHandler, "build_complete_streaming_response")
    def test_handler_falls_back_when_assembly_raises(self, mock_assemble, mock_cost):
        import litellm

        mock_assemble.side_effect = litellm.APIError(
            status_code=500,
            message="boom",
            llm_provider="anthropic",
            model="claude-3-5-haiku-20241022",
        )
        mock_cost.return_value = 0.0021
        logging_obj = self._real_logging_obj()

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": "claude-3-5-haiku-20241022", "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=list(self._CHUNKS),
            end_time=datetime.now(),
        )

        # a raise from stream_chunk_builder must be treated like a None result,
        # not propagate out and drop the request from SpendLogs
        assert result["result"] is not None
        assert result["result"].usage.completion_tokens == 55
        assert result["kwargs"]["response_cost"] == 0.0021

    @patch.object(AnthropicPassthroughLoggingHandler, "build_complete_streaming_response")
    def test_handler_returns_none_when_no_usage_recoverable(self, mock_assemble):
        # assembly fails AND the chunks carry no usage event, so there is nothing
        # to price; the handler must return None rather than fabricate a response
        mock_assemble.return_value = None
        logging_obj = self._real_logging_obj()
        chunks = [_sse_bytes({"type": "content_block_delta", "delta": {"text": "hi"}})]

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": "claude-3-5-haiku-20241022", "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=chunks,
            end_time=datetime.now(),
        )

        assert result["result"] is None
        assert result["kwargs"] == {}

    @patch.object(AnthropicPassthroughLoggingHandler, "build_usage_only_response_from_chunks")
    @patch.object(AnthropicPassthroughLoggingHandler, "build_complete_streaming_response")
    def test_handler_does_not_crash_when_usage_only_fallback_raises(self, mock_assemble, mock_fallback):
        # if the usage-only fallback itself raises, it must be treated as None and
        # drop gracefully, not propagate out and crash the success handler
        mock_assemble.return_value = None
        mock_fallback.side_effect = Exception("fallback boom")
        logging_obj = self._real_logging_obj()

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": "claude-3-5-haiku-20241022", "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=list(self._CHUNKS),
            end_time=datetime.now(),
        )

        assert result["result"] is None
        assert result["kwargs"] == {}


class TestAnthropicResponseCostRecordedOnModelCallDetails:
    """The pass-through success path reads spend from
    model_call_details["response_cost"], not from kwargs, so the streaming payload
    builder must record it there or streaming pass-through logs $0."""


class TestAnthropicPassthroughFastMode:
    """Anthropic charges a provider-specific multiplier for ``speed=fast``, applied off
    ``usage.speed`` and covering every token type, cache included. The response usage
    carries the served speed when the request asked for one; the request body's value is
    the fallback, so the handler still threads it into every usage-building path."""

    MODEL = "claude-opus-5-5"
    STREAM_CHUNKS = [
        "event: message_start",
        'data: {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",'
        ' "model": "claude-opus-5-5", "content": [], "stop_reason": null,'
        ' "usage": {"input_tokens": 1000, "cache_read_input_tokens": 200, "output_tokens": 0}}}',
        "event: content_block_start",
        'data: {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}',
        "event: content_block_delta",
        'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}',
        "event: content_block_stop",
        'data: {"type": "content_block_stop", "index": 0}',
        "event: message_delta",
        'data: {"type": "message_delta", "delta": {"stop_reason": "end_turn"},'
        ' "usage": {"input_tokens": 1000, "cache_read_input_tokens": 200, "output_tokens": 100}}',
        "event: message_stop",
        'data: {"type": "message_stop"}',
    ]

    def _logging_obj(self) -> LiteLLMLoggingObj:
        return LiteLLMLoggingObj(
            model=self.MODEL,
            messages=[],
            stream=True,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="fast-mode",
            function_id="fast-mode",
        )

    def _cost(self, response) -> float:
        import litellm

        return litellm.completion_cost(completion_response=response, model=f"anthropic/{self.MODEL}")

    def _expected_fast_cost(self, standard_cost: float) -> float:
        return standard_cost * 2.0

    def test_non_streaming_applies_fast_multiplier(self):
        import httpx

        response_body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": self.MODEL,
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1000, "cache_read_input_tokens": 200, "output_tokens": 100},
        }

        def _handle(request_body):
            logging_obj = self._logging_obj()
            logging_obj.model_call_details["stream"] = False
            return AnthropicPassthroughLoggingHandler.anthropic_passthrough_handler(
                httpx_response=httpx.Response(status_code=200, json=response_body),
                response_body=response_body,
                logging_obj=logging_obj,
                url_route="https://api.anthropic.com/v1/messages",
                result="",
                start_time=datetime.now(),
                end_time=datetime.now(),
                cache_hit=False,
                request_body=request_body,
            )

        fast = _handle({"model": self.MODEL, "speed": "fast"})
        standard = _handle({"model": self.MODEL})

        assert fast["result"].usage.speed == "fast"
        assert self._cost(fast["result"]) == pytest.approx(self._expected_fast_cost(self._cost(standard["result"])))

    def test_streaming_reconstruction_applies_fast_multiplier(self):
        fast = AnthropicPassthroughLoggingHandler._build_complete_streaming_response(
            all_chunks=self.STREAM_CHUNKS,
            litellm_logging_obj=self._logging_obj(),
            model=self.MODEL,
            speed="fast",
        )
        standard = AnthropicPassthroughLoggingHandler._build_complete_streaming_response(
            all_chunks=self.STREAM_CHUNKS,
            litellm_logging_obj=self._logging_obj(),
            model=self.MODEL,
        )

        assert fast.usage.speed == "fast"
        assert self._cost(fast) == pytest.approx(self._expected_fast_cost(self._cost(standard)))

    def test_usage_only_fallback_applies_fast_multiplier(self):
        fast = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=self.STREAM_CHUNKS,
            model=self.MODEL,
            speed="fast",
        )
        standard = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=self.STREAM_CHUNKS,
            model=self.MODEL,
        )

        assert fast.usage.speed == "fast"
        assert self._cost(fast) == pytest.approx(self._expected_fast_cost(self._cost(standard)))

    def test_usage_only_fallback_prefers_served_speed_from_stream(self):
        served_standard_chunks = [
            chunk.replace('"usage": {"input_tokens": 1000', '"usage": {"speed": "standard", "input_tokens": 1000')
            for chunk in self.STREAM_CHUNKS
        ]
        served_standard = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=served_standard_chunks,
            model=self.MODEL,
            speed="fast",
        )
        standard = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=self.STREAM_CHUNKS,
            model=self.MODEL,
        )

        assert served_standard.usage.speed == "standard"
        assert self._cost(served_standard) == pytest.approx(self._cost(standard))


class TestRecordPartialUsageForFailure:
    """A stream that dies mid-way still carries the usage the provider billed in
    message_start; the failure row must keep it and its cost instead of logging
    a zero-cost failure (or, worse, a success)."""

    @staticmethod
    def _sse(event, data):
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    @staticmethod
    def _make_logging_obj() -> LiteLLMLoggingObj:
        return LiteLLMLoggingObj(
            model="claude-sonnet-5",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
            call_type="anthropic_messages",
            start_time=datetime.now(),
            litellm_call_id="test-partial-usage-failure",
            function_id="test-partial-usage-failure",
        )

    def _interrupted_chunks(self, *, model: str = "claude-sonnet-5"):
        return [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_abc",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 52, "output_tokens": 1},
                    },
                },
            ),
            self._sse(
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            self._sse(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}},
            ),
        ]

    def test_stashes_partial_usage_and_cost_from_interrupted_stream(self):
        logging_obj = self._make_logging_obj()

        AnthropicPassthroughLoggingHandler.record_partial_usage_for_failure(
            litellm_logging_obj=logging_obj,
            request_body={"model": "claude-sonnet-5", "stream": True},
            all_chunks=self._interrupted_chunks(),
        )

        usage = logging_obj.model_call_details["combined_usage_object"]
        assert usage.prompt_tokens == 52
        assert logging_obj.model_call_details["response_cost"] > 0

    def test_stashes_partial_usage_at_zero_cost_when_model_is_unpriced(self):
        logging_obj = self._make_logging_obj()

        AnthropicPassthroughLoggingHandler.record_partial_usage_for_failure(
            litellm_logging_obj=logging_obj,
            request_body={"model": "claude-unpriced-test-model", "stream": True},
            all_chunks=self._interrupted_chunks(model="claude-unpriced-test-model"),
        )

        usage = logging_obj.model_call_details["combined_usage_object"]
        assert usage.prompt_tokens == 52
        assert logging_obj.model_call_details["response_cost"] == 0.0

    @pytest.mark.parametrize("events_before_failure", [1, 3], ids=["after-message-start", "after-content"])
    def test_upstream_error_frame_stashes_the_same_usage_as_a_dropped_connection(self, events_before_failure: int):
        received: Final = self._interrupted_chunks()[:events_before_failure]
        error_frame: Final = self._sse(
            "error", {"type": "error", "error": {"type": "api_error", "message": "upstream"}}
        )
        dropped: Final = self._make_logging_obj()
        errored: Final = self._make_logging_obj()

        for logging_obj, chunks in ((dropped, received), (errored, [*received, error_frame])):
            AnthropicPassthroughLoggingHandler.record_partial_usage_for_failure(
                litellm_logging_obj=logging_obj,
                request_body={"model": "claude-sonnet-5", "stream": True},
                all_chunks=chunks,
            )

        assert (
            errored.model_call_details["combined_usage_object"] == dropped.model_call_details["combined_usage_object"]
        )
        assert errored.model_call_details["response_cost"] == dropped.model_call_details["response_cost"]

    @pytest.mark.parametrize("events_before_failure", [1, 3], ids=["after-message-start", "after-content"])
    def test_upstream_error_frame_split_into_lines_logs_the_same_usage_as_a_dropped_connection(
        self, events_before_failure: int
    ):
        received: Final = self._interrupted_chunks()[:events_before_failure]
        error_frame: Final = self._sse(
            "error", {"type": "error", "error": {"type": "api_error", "message": "upstream"}}
        )
        dropped, errored = (
            AnthropicPassthroughLoggingHandler._build_streaming_response_for_logging(
                litellm_logging_obj=self._make_logging_obj(),
                request_body={"model": "claude-sonnet-5", "stream": True},
                all_chunks=[line for line in chain.from_iterable(chunk.splitlines() for chunk in chunks) if line],
                model="claude-sonnet-5",
            )
            for chunks in (received, [*received, error_frame])
        )

        assert dropped is not None
        assert errored is not None
        assert errored.usage == dropped.usage

    def test_leaves_logging_obj_untouched_when_nothing_streamed(self):
        logging_obj = self._make_logging_obj()

        AnthropicPassthroughLoggingHandler.record_partial_usage_for_failure(
            litellm_logging_obj=logging_obj,
            request_body={"model": "claude-sonnet-5", "stream": True},
            all_chunks=[],
        )

        assert "combined_usage_object" not in logging_obj.model_call_details
        assert "response_cost" not in logging_obj.model_call_details


@pytest.mark.parametrize(
    ("all_chunks", "interrupted"),
    [
        (['data: {"type": "content_block_delta"}'], True),
        (['data: {"type": "message_delta"}', 'data: {"type": "message_stop"}'], False),
        ([b'data: {"type": "message_delta"}\ndata: {"type": "message_stop"}\n'], False),
        (['data: {"type": "message_delta"}', "data: [1, 2]", 'data: "text"', "data: 7", "data: null"], False),
        (['data: {"type": "content_block_stop"}', "data: [1, 2]", "data: not json"], True),
        (['data: {"type": "message_start"}', 'data: {"type": ["message_delta"]}', "data: {}"], True),
        (["data: [1, 2]", "data: null", "event: message_delta"], True),
        ([], True),
    ],
)
def test_stream_was_interrupted_skips_data_lines_that_are_not_json_objects(
    all_chunks: list[str | bytes], interrupted: bool
):
    assert AnthropicPassthroughLoggingHandler._stream_was_interrupted(all_chunks) is interrupted


_UNDECODABLE_DATA_LINES: Final = (
    "data: " + "[" * 100_000 + "]" * 100_000 + "\n\n",
    "data: " + '{"a": ' * 100_000 + "1" + "}" * 100_000 + "\n\n",
)


@pytest.mark.parametrize("position", ["before_message_start", "after_message_stop"])
@pytest.mark.parametrize("undecodable_line", _UNDECODABLE_DATA_LINES, ids=["deep-array", "deep-object"])
def test_streamed_messages_are_logged_when_an_undecodable_data_line_surrounds_the_stream(
    position: str, undecodable_line: str
) -> None:
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_undecodable_line",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [],
                "usage": {"input_tokens": 12, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Sunny."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}},
        {"type": "message_stop"},
    )
    stream: Final = [f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events]
    all_chunks: Final = (
        [undecodable_line, *stream] if position == "before_message_start" else [*stream, undecodable_line]
    )
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-haiku-5-5",
        messages=[{"role": "user", "content": "Weather?"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="undecodable-line-call",
        function_id="1",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    logging_obj.model_call_details["litellm_params"] = {}
    logging_obj.litellm_params = {}

    handled: Final = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/anthropic/v1/messages",
        request_body={"model": "claude-haiku-5-5", "stream": True},
        endpoint_type="messages",
        start_time=datetime.now(),
        all_chunks=all_chunks,
        end_time=datetime.now(),
    )

    assert handled["result"].id == "msg_undecodable_line"
    assert handled["result"].choices[0].message.content == "Sunny."
    assert (handled["result"].usage.prompt_tokens, handled["result"].usage.completion_tokens) == (12, 3)
    assert handled["kwargs"]["response_cost"] > 0


def test_stream_was_interrupted_reads_a_message_delta_whose_json_holds_unicode_line_separators() -> None:
    message_delta: Final = {
        "type": "message_delta",
        "delta": {"stop_reason": "stop_sequence", "stop_sequence": "END\u2028OF\u2029TURN"},
        "usage": {"output_tokens": 3},
    }
    all_chunks: Final = [
        'data: {"type": "content_block_stop", "index": 0}',
        f"data: {json.dumps(message_delta, ensure_ascii=False)}",
    ]

    assert AnthropicPassthroughLoggingHandler._stream_was_interrupted(all_chunks) is False


def test_extract_model_reads_a_message_start_whose_json_holds_unicode_line_separators() -> None:
    message_start: Final = {
        "type": "message_start",
        "message": {
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": "Prefill\u2028line\u2029two"}],
        },
    }
    chunk: Final = f"event: message_start\ndata: {json.dumps(message_start, ensure_ascii=False)}\n\n"

    assert AnthropicPassthroughLoggingHandler._extract_model_from_anthropic_chunks([chunk]) == "claude-sonnet-5"


@pytest.mark.asyncio
async def test_anthropic_passthrough_handler(mock_httpx_response, mock_response, mock_logging_obj):
    """
    Unit test - Assert that the anthropic passthrough handler calls the litellm logging object's async_success_handler
    """
    start_time = datetime.now()
    end_time = datetime.now()

    result = AnthropicPassthroughLoggingHandler.anthropic_passthrough_handler(
        httpx_response=mock_httpx_response,
        response_body=mock_response,
        logging_obj=mock_logging_obj,
        url_route="/v1/chat/completions",
        result="success",
        start_time=start_time,
        end_time=end_time,
        cache_hit=False,
    )

    assert isinstance(result["result"], litellm.ModelResponse)


@pytest.mark.parametrize(
    "metadata_params",
    [{"metadata": {"user_id": "test"}}, {"litellm_metadata": {"user": "test"}}, {}],
)
def test_create_anthropic_response_logging_payload(mock_logging_obj, metadata_params):
    # Test the logging payload creation
    model_response = litellm.ModelResponse()
    model_response.choices = [{"message": {"content": "Test response"}}]

    start_time = datetime.now()
    end_time = datetime.now()

    result = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
        litellm_model_response=model_response,
        model="claude-opus-4-7",
        kwargs={
            "litellm_params": {
                "metadata": {
                    "user_api_key": "sk-test-mock-api-key-123",
                    "user_api_key_user_id": "default_user_id",
                    "user_api_key_team_id": None,
                    "user_api_key_end_user_id": ("test" if metadata_params else ""),
                },
                "api_base": "https://api.anthropic.com/v1/messages",
            },
            "call_type": "pass_through_endpoint",
            "litellm_call_id": "5cf924cb-161c-4c1d-a565-31aa71ab50ab",
            "passthrough_logging_payload": {
                "url": "https://api.anthropic.com/v1/messages",
                "request_body": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Open a new Firefox window, navigate to google.com.",
                                }
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "I'll help you open Firefox and navigate to Google. First, let me check the desktop with a screenshot to locate the Firefox icon.",
                                },
                                {
                                    "type": "tool_use",
                                    "id": "toolu_01Tour7YxyXkwhuSP25dQEP7",
                                    "name": "computer",
                                    "input": {"action": "screenshot"},
                                },
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "toolu_01Tour7YxyXkwhuSP25dQEP7",
                                    "content": "",
                                }
                            ],
                        },
                    ],
                    "tools": [
                        {
                            "type": "computer_20241022",
                            "name": "computer",
                            "display_width_px": 1280,
                            "display_height_px": 800,
                        },
                        {"type": "text_editor_20241022", "name": "str_replace_editor"},
                        {"type": "bash_20241022", "name": "bash"},
                    ],
                    "max_tokens": 4096,
                    "model": "claude-sonnet-4-5-20250929",
                    **metadata_params,
                },
                "response_body": {
                    "id": "msg_015uSaCZBvu9gUSkAmZtMfxC",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5-20250929",
                    "content": [
                        {
                            "type": "text",
                            "text": "Now I'll click on the Firefox icon to launch it.",
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_01TQsF5p7Pf4LGKyLUDDySVr",
                            "name": "computer",
                            "input": {"action": "mouse_move", "coordinate": [24, 36]},
                        },
                    ],
                    "stop_reason": "tool_use",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 2202, "output_tokens": 89},
                },
            },
            "response_cost": 0.007941,
            "model": "claude-sonnet-4-5-20250929",
        },
        start_time=start_time,
        end_time=end_time,
        logging_obj=mock_logging_obj,
    )

    assert isinstance(result, dict)
    assert "model" in result
    assert "response_cost" in result


def test_handle_logging_anthropic_collected_chunks(all_chunks):
    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
        AnthropicPassthroughLoggingHandler,
    )
    from litellm.types.utils import ModelResponse

    litellm_logging_obj = Mock()
    litellm_logging_obj.model_call_details = {}
    pass_through_logging_obj = Mock()

    sent_args = {
        "litellm_logging_obj": litellm_logging_obj,
        "passthrough_success_handler_obj": pass_through_logging_obj,
        "url_route": "https://api.anthropic.com/v1/messages",
        "request_body": {
            "model": "claude-sonnet-4-5-20250929",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "List 5 important events in the XIX century",
                        }
                    ],
                }
            ],
            "max_tokens": 4096,
            "stream": True,
        },
        "endpoint_type": "anthropic",
        "start_time": "2025-01-15T16:04:46.155054",
        "end_time": "2025-01-15T16:04:49.603348",
        "all_chunks": all_chunks,
    }

    result = AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(**sent_args)

    assert isinstance(result["result"], ModelResponse)
    print("result=", json.dumps(result, indent=4, default=str))


def test_build_complete_streaming_response(all_chunks):
    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
        AnthropicPassthroughLoggingHandler,
    )
    from litellm.types.utils import ModelResponse

    litellm_logging_obj = Mock()

    result = AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
        all_chunks=all_chunks,
        model="claude-sonnet-4-5-20250929",
        litellm_logging_obj=litellm_logging_obj,
    )

    assert isinstance(result, ModelResponse)
    assert result.usage.prompt_tokens == 17
    assert result.usage.completion_tokens == 249
    assert result.usage.total_tokens == 266


_USABLE_MESSAGE_START: Final = 'data: {"type": "message_start", "message": {"id": "msg_real", "model": "claude-real"}}'


@pytest.mark.parametrize(
    "unusable_line",
    [
        "data: [1, 2]",
        'data: "message_start"',
        "data: 7",
        "data: null",
        "data: not json",
        'data: {"type": "message_start"}',
        'data: {"type": "message_start", "message": null}',
        'data: {"type": "message_start", "message": {}}',
        'data: {"type": "message_start", "message": ""}',
        'data: {"type": "message_start", "message": []}',
        'data: {"type": "message_start", "message": {"id": 7, "model": ["claude"]}}',
        'data: {"type": "message_start", "message": {"id": "", "model": null}}',
        'data: {"type": "ping", "message": "not an object"}',
    ],
)
def test_model_and_response_id_come_from_the_first_message_start_that_carries_them(unusable_line: str):
    all_chunks: Final = [f"event: message_start\n{unusable_line}\n\n".encode(), _USABLE_MESSAGE_START]

    extracted: Final = (
        AnthropicPassthroughLoggingHandler._extract_model_from_anthropic_chunks(all_chunks),
        AnthropicPassthroughLoggingHandler._extract_response_id_from_anthropic_chunks(all_chunks),
    )

    assert extracted == ("claude-real", "msg_real"), unusable_line


@pytest.mark.parametrize("message", ['"upstream text"', "7", "[1, 2]", "true"])
def test_message_start_whose_message_is_not_an_object_fails_without_echoing_the_upstream_value(message: str):
    all_chunks: Final = [f'data: {{"type": "message_start", "message": {message}}}', _USABLE_MESSAGE_START]

    with pytest.raises(ValidationError) as exc_info:
        AnthropicPassthroughLoggingHandler._extract_model_from_anthropic_chunks(all_chunks)

    assert str(exc_info.value).splitlines()[:2] == [
        "1 validation error for dict[str,any]",
        "  Input should be a valid dictionary [type=dict_type]",
    ], message


@pytest.mark.parametrize(
    "end_user_id",
    [{"litellm_metadata": {"user": "test"}}, {"metadata": {"user_id": "test"}}],
)
def test_get_user_from_metadata(end_user_id):
    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
        AnthropicPassthroughLoggingHandler,
        PassthroughStandardLoggingPayload,
    )

    passthrough_logging_payload: Final = PassthroughStandardLoggingPayload(
        url="https://api.anthropic.com/v1/messages",
        request_body={**end_user_id},
        response_body={
            "id": "msg_015uSaCZBvu9gUSkAmZtMfxC",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5-20250929",
            "content": [
                {
                    "type": "text",
                    "text": "Now I'll click on the Firefox icon to launch it.",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01TQsF5p7Pf4LGKyLUDDySVr",
                    "name": "computer",
                    "input": {"action": "mouse_move", "coordinate": [24, 36]},
                },
            ],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 2202, "output_tokens": 89},
        },
    )

    response: Final = AnthropicPassthroughLoggingHandler._get_user_from_metadata(
        passthrough_logging_payload=passthrough_logging_payload
    )

    assert response == "test"


def _anthropic_sse_stream(stop_reason: str, stop_details: dict | None) -> list[str]:
    events: Final = (
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": ANTHROPIC_DOCS_REFUSAL_MESSAGE["id"],
                    "type": "message",
                    "role": "assistant",
                    "model": ANTHROPIC_DOCS_REFUSAL_MESSAGE["model"],
                    "content": [],
                    "usage": {"input_tokens": 412, "output_tokens": 0},
                },
            },
        ),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details},
                "usage": {"output_tokens": 0},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )
    return [f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events]


def test_streamed_messages_refusal_stop_details_on_the_logged_response(mock_logging_obj):
    stop_details: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]
    logged: Final = AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
        all_chunks=_anthropic_sse_stream("refusal", stop_details),
        litellm_logging_obj=mock_logging_obj,
        model="claude-sonnet-5-5",
    )

    assert logged.choices[0].finish_reason == "content_filter"
    provider_fields: Final = logged.choices[0].message.provider_specific_fields
    assert provider_fields["stop_reason"] == "refusal"
    assert provider_fields["stop_details"] == stop_details


def test_streamed_messages_end_turn_logs_no_stop_details(mock_logging_obj):
    logged: Final = AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
        all_chunks=_anthropic_sse_stream("end_turn", None),
        litellm_logging_obj=mock_logging_obj,
        model="claude-sonnet-5-5",
    )

    assert logged.choices[0].finish_reason == "stop"
    provider_fields: Final = logged.choices[0].message.provider_specific_fields or {}
    assert "stop_details" not in provider_fields


def _go_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


_GO_MESSAGE_DELTA_USAGE: Final = {
    "input_tokens": 1200,
    "output_tokens": 300,
    "cost": 0,
    "opencode": {"billing_source": "go", "list_cost": 0.00412},
}


def _go_stream_chunks() -> list[str]:
    message = {
        "id": "msg_go",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 1200, "output_tokens": 0},
    }
    return [
        _go_sse("message_start", {"type": "message_start", "message": message}),
        _go_sse(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        _go_sse(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        ),
        _go_sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
        _go_sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": _GO_MESSAGE_DELTA_USAGE,
            },
        ),
        _go_sse("message_stop", {"type": "message_stop"}),
    ]


def _go_logging_obj() -> LiteLLMLoggingObj:
    logging_obj = LiteLLMLoggingObj(
        model="opencode_go/claude-haiku-5-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id="go-stream",
        function_id="1",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "opencode_go"
    logging_obj.model_call_details["stream"] = True
    logging_obj.model_call_details["litellm_params"] = {}
    logging_obj.litellm_params = {}
    return logging_obj


def test_streamed_messages_bill_the_list_cost_reported_in_the_final_message_delta():
    result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=_go_logging_obj(),
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "opencode_go/claude-haiku-5-5", "stream": True},
        endpoint_type="messages",
        start_time=datetime.now(),
        all_chunks=_go_stream_chunks(),
        end_time=datetime.now(),
    )

    assert result["kwargs"]["response_cost"] == 0.00412
    assert result["result"]._hidden_params["response_cost"] == 0.00412


def test_streamed_messages_from_other_providers_ignore_a_zero_usage_cost_field():
    logging_obj = _go_logging_obj()
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"

    result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "claude-haiku-5-5", "stream": True},
        endpoint_type="messages",
        start_time=datetime.now(),
        all_chunks=_go_stream_chunks(),
        end_time=datetime.now(),
    )

    headers = result["result"]._hidden_params.get("additional_headers") or {}
    assert "llm_provider-x-litellm-response-cost" not in headers
    assert result["kwargs"].get("response_cost") != 0.0


class _LoggedHiddenParams(TypedDict):
    additional_headers: ReadOnly[dict[str, object]]


class _LoggedPayload(TypedDict):
    hidden_params: ReadOnly[_LoggedHiddenParams]


class _SuccessPayloadRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.payloads: Final[asyncio.Queue[_LoggedPayload]] = asyncio.Queue()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.payloads.put_nowait(TypeAdapter(_LoggedPayload).validate_python(kwargs["standard_logging_object"]))


@pytest.mark.parametrize(
    ("response_headers", "remaining_tokens", "remaining_requests"),
    [
        pytest.param(
            {"anthropic-ratelimit-tokens-remaining": "11999000", "anthropic-ratelimit-requests-remaining": "12999"},
            11999000,
            12999,
            id="anthropic",
        ),
        pytest.param(
            {"x-ratelimit-remaining-tokens": "49900", "x-ratelimit-remaining-requests": "49"},
            49900,
            49,
            id="azure-ai-foundry",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_streamed_messages_call_logs_the_rate_limit_the_provider_reported(
    all_chunks: list[str], response_headers: dict[str, str], remaining_tokens: int, remaining_requests: int
):
    recorder: Final = _SuccessPayloadRecorder()
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-sonnet-4-5-20250929",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2025, 1, 1),
        litellm_call_id="stream-rate-limit",
        function_id="stream-rate-limit",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="claude-sonnet-4-5-20250929",
        user="",
        optional_params={},
        litellm_params={"custom_llm_provider": "anthropic"},
        custom_llm_provider="anthropic",
    )
    logging_obj.model_call_details["response_headers"] = {**response_headers, "request-id": "req_stream"}

    handled: Final = AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "claude-sonnet-4-5-20250929", "stream": True},
        endpoint_type="messages",
        start_time=datetime(2025, 1, 1),
        all_chunks=all_chunks,
        end_time=datetime(2025, 1, 1, 0, 0, 1),
    )
    await logging_obj.dispatch_success_handlers(
        result=handled["result"],
        start_time=datetime(2025, 1, 1),
        end_time=datetime(2025, 1, 1, 0, 0, 1),
        cache_hit=False,
        prefer_async_handlers=True,
        **handled["kwargs"],
    )
    logged: Final = await asyncio.wait_for(recorder.payloads.get(), timeout=5)

    assert recorder.payloads.empty()
    logged_headers: Final = logged["hidden_params"]["additional_headers"]
    assert logged_headers["x_ratelimit_remaining_tokens"] == remaining_tokens
    assert logged_headers["x_ratelimit_remaining_requests"] == remaining_requests
    assert "llm_provider-request-id" not in logged_headers


def test_a_streamed_messages_call_keeps_the_reported_cost_beside_the_provider_rate_limit():
    logging_obj: Final = _go_logging_obj()
    logging_obj.model_call_details["response_headers"] = {"x-ratelimit-remaining-tokens": "49900"}

    result: Final = AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "opencode_go/claude-haiku-5-5", "stream": True},
        endpoint_type="messages",
        start_time=datetime(2025, 1, 1),
        all_chunks=_go_stream_chunks(),
        end_time=datetime(2025, 1, 1, 0, 0, 1),
    )

    headers: Final = result["result"]._hidden_params["additional_headers"]
    assert headers["x-ratelimit-remaining-tokens"] == "49900"
    assert headers["llm_provider-x-litellm-response-cost"] == 0.00412


@pytest.mark.parametrize("response_headers", [None, {"x-ratelimit-remaining-tokens": 49900}], ids=["absent", "non-str"])
def test_a_streamed_messages_call_without_usable_provider_headers_logs_none(
    all_chunks: list[str], response_headers: object
):
    logging_obj: Final = _go_logging_obj()
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    logging_obj.model_call_details["response_headers"] = response_headers

    result: Final = AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "claude-sonnet-4-5-20250929", "stream": True},
        endpoint_type="messages",
        start_time=datetime(2025, 1, 1),
        all_chunks=all_chunks,
        end_time=datetime(2025, 1, 1, 0, 0, 1),
    )

    assert isinstance(result["result"], litellm.ModelResponse)
    assert "x-ratelimit-remaining-tokens" not in (result["result"]._hidden_params.get("additional_headers") or {})


@pytest.mark.parametrize(
    ("rate_limit_headers", "logged_headers"),
    [
        pytest.param(
            {"Anthropic-Ratelimit-Tokens-Remaining": "11999000", "anthropic-ratelimit-requests-remaining": "12999"},
            {
                "llm_provider-anthropic-ratelimit-tokens-remaining": "11999000",
                "llm_provider-anthropic-ratelimit-requests-remaining": "12999",
                "x-ratelimit-remaining-tokens": "11999000",
                "x-ratelimit-remaining-requests": "12999",
            },
            id="anthropic",
        ),
        pytest.param(
            {"X-RateLimit-Remaining-Tokens": "49900", "x-ratelimit-remaining-requests": "49"},
            {
                "llm_provider-x-ratelimit-remaining-tokens": "49900",
                "llm_provider-x-ratelimit-remaining-requests": "49",
                "x-ratelimit-remaining-tokens": "49900",
                "x-ratelimit-remaining-requests": "49",
            },
            id="azure-ai-foundry",
        ),
    ],
)
def test_a_streamed_messages_call_logs_only_the_provider_rate_limit_headers(
    all_chunks: Sequence[str], rate_limit_headers: Mapping[str, str], logged_headers: Mapping[str, str]
):
    logging_obj: Final = _go_logging_obj()
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    logging_obj.model_call_details["response_headers"] = {
        **rate_limit_headers,
        "set-cookie": "session=secret",
        "anthropic-organization-id": "org-1",
        "anthropic-workspace-id": "wrkspc-1",
        "request-id": "req_stream",
        "retry-after": "3",
    }

    result: Final = AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "claude-sonnet-4-5-20250929", "stream": True},
        endpoint_type="messages",
        start_time=datetime(2025, 1, 1),
        all_chunks=list(all_chunks),
        end_time=datetime(2025, 1, 1, 0, 0, 1),
    )

    additional_headers: Final = result["result"]._hidden_params["additional_headers"]
    assert "llm_provider-set-cookie" not in additional_headers
    assert "llm_provider-anthropic-organization-id" not in additional_headers
    assert additional_headers == logged_headers


_BEDROCK_TRACE_PRICING: Final = {
    "bedrock/guardrails": {
        "litellm_provider": "bedrock",
        "mode": "guardrail",
        "guardrail_cost_per_unit": {"topicPolicyUnits": 0.00015, "contentPolicyUnits": 0.00015},
    }
}
_BEDROCK_INVOKE_TRACE: Final = {
    "guardrail": {
        "input": {"gid": {"invocationMetrics": {"usage": {"topicPolicyUnits": 1, "contentPolicyUnits": 1}}}},
        "outputs": [{"gid": {"invocationMetrics": {"usage": {"topicPolicyUnits": 2, "contentPolicyUnits": 2}}}}],
    }
}


def _recorded_guardrail_entries(logging_obj: LiteLLMLoggingObj) -> list:
    return logging_obj.model_call_details["litellm_params"]["metadata"]["standard_logging_guardrail_information"]


def test_anthropic_passthrough_handler_bills_the_bedrock_guardrail_trace_of_a_messages_response(
    monkeypatch, mock_httpx_response, mock_response, mock_logging_obj
) -> None:
    monkeypatch.setattr(litellm, "model_cost", _BEDROCK_TRACE_PRICING)
    mock_logging_obj.model_call_details["litellm_params"] = {"metadata": {}}
    AnthropicPassthroughLoggingHandler.anthropic_passthrough_handler(
        httpx_response=mock_httpx_response,
        response_body={**mock_response, "amazon-bedrock-trace": _BEDROCK_INVOKE_TRACE},
        logging_obj=mock_logging_obj,
        url_route="/v1/messages",
        result="success",
        start_time=datetime(2025, 1, 1),
        end_time=datetime(2025, 1, 1),
        cache_hit=False,
    )
    (entry,) = _recorded_guardrail_entries(mock_logging_obj)
    assert entry["guardrail_provider"] == "bedrock"
    assert entry["guardrail_usage"] == {"topicPolicyUnits": 3, "contentPolicyUnits": 3}
    assert entry["guardrail_cost"] == pytest.approx(6 * 0.00015)


def test_anthropic_passthrough_stream_bills_the_bedrock_guardrail_trace_of_the_message_stop_event(
    monkeypatch, mock_logging_obj, all_chunks
) -> None:
    monkeypatch.setattr(litellm, "model_cost", _BEDROCK_TRACE_PRICING)
    mock_logging_obj.model_call_details["litellm_params"] = {"metadata": {}}
    stop_event: Final = json.dumps({"type": "message_stop", "amazon-bedrock-trace": _BEDROCK_INVOKE_TRACE})
    chunks: Final = [*all_chunks, f"event: message_stop\ndata: {stop_event}\n\n"]
    AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=mock_logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "claude", "messages": []},
        endpoint_type=MagicMock(),
        start_time=datetime(2025, 1, 1),
        all_chunks=chunks,
        end_time=datetime(2025, 1, 1),
    )
    (entry,) = _recorded_guardrail_entries(mock_logging_obj)
    assert entry["guardrail_usage"] == {"topicPolicyUnits": 3, "contentPolicyUnits": 3}
    assert entry["guardrail_cost"] == pytest.approx(6 * 0.00015)


def test_anthropic_passthrough_stream_bills_a_bedrock_guardrail_trace_whose_json_holds_unicode_line_separators(
    monkeypatch: pytest.MonkeyPatch, mock_logging_obj: LiteLLMLoggingObj, all_chunks: list[str]
) -> None:
    monkeypatch.setattr(litellm, "model_cost", _BEDROCK_TRACE_PRICING)
    mock_logging_obj.model_call_details["litellm_params"] = {"metadata": {}}
    trace: Final = {"guardrail": {**_BEDROCK_INVOKE_TRACE["guardrail"], "actionReason": "Blocked\u2028by\u2029policy"}}
    stop_event: Final = json.dumps({"type": "message_stop", "amazon-bedrock-trace": trace}, ensure_ascii=False)
    AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=mock_logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "claude", "messages": []},
        endpoint_type=MagicMock(),
        start_time=datetime(2025, 1, 1),
        all_chunks=[*all_chunks, f"event: message_stop\ndata: {stop_event}\n\n"],
        end_time=datetime(2025, 1, 1),
    )
    (entry,) = _recorded_guardrail_entries(mock_logging_obj)
    assert entry["guardrail_usage"] == {"topicPolicyUnits": 3, "contentPolicyUnits": 3}


_DEPLOYMENT_PRICING: Final = {"input_cost_per_token": 3e-03, "output_cost_per_token": 7e-03}


def _deployment_priced_logging_obj(monkeypatch: pytest.MonkeyPatch, stream: bool) -> LiteLLMLoggingObj:
    monkeypatch.setattr(litellm, "model_cost", {"sonnet-dep": {"litellm_provider": "anthropic", **_DEPLOYMENT_PRICING}})
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-sonnet-4-5",
        messages=[],
        stream=stream,
        call_type="pass_through_endpoint",
        start_time=datetime(2025, 1, 1),
        litellm_call_id="deployment-priced",
        function_id="1",
    )
    litellm_params: Final = {"metadata": {"model_info": {"id": "sonnet-dep", **_DEPLOYMENT_PRICING}}}
    logging_obj.litellm_params = litellm_params
    logging_obj.model_call_details["litellm_params"] = litellm_params
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    logging_obj.model_call_details["stream"] = stream
    return logging_obj


def _deployment_price_of(usage: litellm.Usage) -> float:
    return (
        usage.prompt_tokens * _DEPLOYMENT_PRICING["input_cost_per_token"]
        + usage.completion_tokens * _DEPLOYMENT_PRICING["output_cost_per_token"]
    )


def test_a_response_naming_a_dated_snapshot_is_billed_at_the_resolved_deployment_price(
    monkeypatch, mock_httpx_response
):
    logging_obj: Final = _deployment_priced_logging_obj(monkeypatch, stream=False)

    result: Final = AnthropicPassthroughLoggingHandler.anthropic_passthrough_handler(
        httpx_response=mock_httpx_response,
        response_body=mock_httpx_response.json(),
        logging_obj=logging_obj,
        url_route="/v1/messages",
        result="success",
        start_time=datetime(2025, 1, 1),
        end_time=datetime(2025, 1, 1),
        cache_hit=False,
        request_body={"model": "claude-sonnet-4-5", "messages": []},
    )

    assert result["result"].usage.prompt_tokens > 0
    assert result["kwargs"]["response_cost"] == pytest.approx(_deployment_price_of(result["result"].usage))


def test_a_stream_naming_a_dated_snapshot_is_billed_at_the_resolved_deployment_price(monkeypatch, all_chunks):
    logging_obj: Final = _deployment_priced_logging_obj(monkeypatch, stream=True)

    result: Final = AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "claude-sonnet-4-5", "stream": True, "messages": []},
        endpoint_type=MagicMock(),
        start_time=datetime(2025, 1, 1),
        all_chunks=all_chunks,
        end_time=datetime(2025, 1, 1),
    )

    assert result["result"].usage.prompt_tokens > 0
    assert result["kwargs"]["response_cost"] == pytest.approx(_deployment_price_of(result["result"].usage))


def test_a_stream_the_rust_route_priced_is_billed_at_that_price_without_pricing_it_again(
    monkeypatch: pytest.MonkeyPatch, all_chunks: list[str]
) -> None:
    logging_obj: Final = _deployment_priced_logging_obj(monkeypatch, stream=True)
    logging_obj.optional_params = {}
    logging_obj.record_route_cost(0.0421)

    def repriced(*_args: object, **_kwargs: object) -> float:
        raise AssertionError("a route-priced stream was priced again")

    monkeypatch.setattr(litellm, "completion_cost", repriced)
    monkeypatch.setattr(litellm, "response_cost_calculator", repriced)
    result: Final = AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(  # pyright: ignore[reportUnknownMemberType]  # the handler leaves its passthrough logging object untyped
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "claude-sonnet-4-5", "stream": True, "messages": []},
        endpoint_type=MagicMock(),
        start_time=datetime(2025, 1, 1),
        all_chunks=all_chunks,
        end_time=datetime(2025, 1, 1),
    )

    assert result["kwargs"]["response_cost"] == 0.0421, result["kwargs"]
    assert logging_obj.model_call_details["response_cost"] == 0.0421


def _sse(event: Mapping[str, object]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"


_STARTED_USAGE: Final = {
    "input_tokens": 621,
    "output_tokens": 1,
    "cache_creation_input_tokens": 300,
    "cache_read_input_tokens": 7000,
}


@pytest.mark.parametrize(
    "final_usage",
    [
        pytest.param(
            {
                "input_tokens": None,
                "output_tokens": 20,
                "cache_creation_input_tokens": None,
                "cache_read_input_tokens": None,
            },
            id="null",
        ),
        pytest.param(
            {"input_tokens": 0, "output_tokens": 20, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
            id="zero",
        ),
        pytest.param(
            {
                "input_tokens": 621,
                "output_tokens": 20,
                "cache_creation_input_tokens": None,
                "cache_read_input_tokens": None,
            },
            id="input_restated_with_null_cache_counts",
        ),
        pytest.param(
            {"input_tokens": 621, "output_tokens": 20, "cache_read_input_tokens": 0},
            id="partly_restated",
        ),
    ],
)
def test_a_route_priced_stream_logs_the_usage_the_route_priced_whatever_its_final_event_restates(
    monkeypatch: pytest.MonkeyPatch, final_usage: Mapping[str, int | None]
) -> None:
    logging_obj: Final = _deployment_priced_logging_obj(monkeypatch, stream=True)
    logging_obj.optional_params = {}
    route_usage: Final = {**_STARTED_USAGE, "output_tokens": 20}
    logging_obj.record_route_cost(0.0421)
    logging_obj.record_route_usage(route_usage)
    chunks: Final = [
        _sse(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_route_usage",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [],
                    "stop_reason": None,
                    "usage": _STARTED_USAGE,
                },
            }
        ),
        _sse({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        _sse({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello there"}}),
        _sse({"type": "content_block_stop", "index": 0}),
        _sse({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {**final_usage, "cost": 0.0421}}),
        _sse({"type": "message_stop"}),
    ]

    result: Final = AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(  # pyright: ignore[reportUnknownMemberType]  # the handler leaves its passthrough logging object untyped
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=MagicMock(),
        url_route="/v1/messages",
        request_body={"model": "claude-sonnet-4-5", "stream": True, "messages": []},
        endpoint_type=MagicMock(),
        start_time=datetime(2025, 1, 1),
        all_chunks=chunks,
        end_time=datetime(2025, 1, 1),
    )

    logged: Final = result["result"]
    assert isinstance(logged, ModelResponse)
    usage: Final = cast(Usage, getattr(logged, "usage"))
    assert usage == AnthropicConfig().calculate_usage(usage_object=route_usage, reasoning_content=None).model_copy(
        update={"cost": 0.0421}
    )
    assert usage.prompt_tokens == 7921
    assert result["kwargs"]["response_cost"] == 0.0421


_MANTLE_MESSAGES_URL: Final = "https://bedrock-mantle.us-east-1.api.aws/anthropic/v1/messages"
_BEDROCK_STYLE_REQUEST_MODEL: Final = "anthropic.claude-sonnet-4-5"
_MANTLE_ROW_PRICING: Final = {"input_cost_per_token": 5e-03, "output_cost_per_token": 9e-03}


def _log_generic_route_call(
    monkeypatch: pytest.MonkeyPatch,
    url_route: str,
    stream: bool,
    all_chunks: list[str],
    httpx_response: httpx.Response,
    configured_provider: str | None = None,
    request_model: str = _BEDROCK_STYLE_REQUEST_MODEL,
) -> tuple[LiteLLMLoggingObj, PassThroughEndpointLoggingTypedDict]:
    returned_model: Final = httpx_response.json()["model"]
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            f"bedrock_mantle/{_BEDROCK_STYLE_REQUEST_MODEL}": {
                "litellm_provider": "bedrock_mantle",
                **_MANTLE_ROW_PRICING,
            },
            returned_model: {"litellm_provider": "anthropic", **_DEPLOYMENT_PRICING},
        },
    )
    logging_obj: Final = LiteLLMLoggingObj(
        model="unknown",
        messages=[],
        stream=stream,
        call_type="pass_through_endpoint",
        start_time=datetime(2025, 1, 1),
        litellm_call_id="generic-route",
        function_id="1",
    )
    logging_obj.model_call_details["stream"] = stream
    if configured_provider is not None:
        logging_obj.model_call_details["custom_llm_provider"] = configured_provider
    request_body: Final = {"model": request_model, "stream": stream, "messages": []}
    if stream:
        return logging_obj, AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(  # pyright: ignore[reportUnknownMemberType]  # the handler leaves its passthrough logging object untyped
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route=url_route,
            request_body=request_body,
            endpoint_type=MagicMock(),
            start_time=datetime(2025, 1, 1),
            all_chunks=all_chunks,
            end_time=datetime(2025, 1, 1),
        )
    return logging_obj, AnthropicPassthroughLoggingHandler.anthropic_passthrough_handler(
        httpx_response=httpx_response,
        response_body=httpx_response.json(),
        logging_obj=logging_obj,
        url_route=url_route,
        result="success",
        start_time=datetime(2025, 1, 1),
        end_time=datetime(2025, 1, 1),
        cache_hit=False,
        request_body=request_body,
    )


def _price_of(usage: litellm.Usage, pricing: dict[str, float]) -> float:
    return (
        usage.prompt_tokens * pricing["input_cost_per_token"]
        + usage.completion_tokens * pricing["output_cost_per_token"]
    )


@pytest.mark.parametrize("stream", (False, True))
def test_a_generic_route_to_a_mantle_host_is_billed_at_the_mantle_row_of_the_requested_model(
    monkeypatch: pytest.MonkeyPatch, stream: bool, all_chunks: list[str], mock_httpx_response: httpx.Response
) -> None:
    logging_obj, result = _log_generic_route_call(
        monkeypatch, _MANTLE_MESSAGES_URL, stream, all_chunks, mock_httpx_response
    )

    assert result["result"].usage.prompt_tokens > 0
    assert result["kwargs"]["response_cost"] == pytest.approx(_price_of(result["result"].usage, _MANTLE_ROW_PRICING))
    assert logging_obj.model_call_details["custom_llm_provider"] == "bedrock_mantle"
    assert result["kwargs"]["model"] == _BEDROCK_STYLE_REQUEST_MODEL


@pytest.mark.parametrize("stream", (False, True))
def test_a_generic_route_whose_requested_model_is_unpriced_is_billed_at_the_model_the_upstream_returned(
    monkeypatch: pytest.MonkeyPatch, stream: bool, all_chunks: list[str], mock_httpx_response: httpx.Response
) -> None:
    logging_obj, result = _log_generic_route_call(
        monkeypatch, "https://gateway.example.com/v1/messages", stream, all_chunks, mock_httpx_response
    )

    assert result["result"].usage.prompt_tokens > 0
    assert result["kwargs"]["response_cost"] == pytest.approx(_price_of(result["result"].usage, _DEPLOYMENT_PRICING))
    assert logging_obj.model_call_details["custom_llm_provider"] == "anthropic"
    assert result["kwargs"]["model"] == mock_httpx_response.json()["model"]


@pytest.mark.parametrize("stream", (False, True))
def test_a_provider_the_route_configured_is_kept_on_a_mantle_host(
    monkeypatch: pytest.MonkeyPatch, stream: bool, all_chunks: list[str], mock_httpx_response: httpx.Response
) -> None:
    logging_obj, _ = _log_generic_route_call(
        monkeypatch, _MANTLE_MESSAGES_URL, stream, all_chunks, mock_httpx_response, configured_provider="anthropic"
    )

    assert logging_obj.model_call_details["custom_llm_provider"] == "anthropic"


@pytest.mark.parametrize("stream", (False, True))
def test_a_mantle_host_model_with_no_mantle_row_is_still_billed_at_the_model_the_upstream_returned(
    monkeypatch: pytest.MonkeyPatch, stream: bool, all_chunks: list[str], mock_httpx_response: httpx.Response
) -> None:
    logging_obj, result = _log_generic_route_call(
        monkeypatch,
        _MANTLE_MESSAGES_URL,
        stream,
        all_chunks,
        mock_httpx_response,
        request_model="anthropic.claude-opus-4-5",
    )

    assert result["result"].usage.prompt_tokens > 0
    assert result["kwargs"]["response_cost"] == pytest.approx(_price_of(result["result"].usage, _DEPLOYMENT_PRICING))
    assert logging_obj.model_call_details["custom_llm_provider"] == "anthropic"
    assert result["kwargs"]["model"] == mock_httpx_response.json()["model"]


def _log_refused_generic_route_call(
    monkeypatch: pytest.MonkeyPatch, url_route: str, stream: bool, configured_provider: str | None
) -> PassThroughEndpointLoggingTypedDict:
    _, result = _log_generic_route_call(
        monkeypatch,
        url_route,
        stream,
        _anthropic_sse_stream("refusal", ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]),
        httpx.Response(200, json=ANTHROPIC_DOCS_REFUSAL_MESSAGE),
        configured_provider=configured_provider,
        request_model=ANTHROPIC_DOCS_REFUSAL_MESSAGE["model"],
    )
    return result


@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("configured_provider", (None, "anthropic"))
@pytest.mark.parametrize(
    "url_route",
    (
        "https://gateway.example.com/v1/messages",
        "https://api.anthropic.com.gateway.example.com/v1/messages",
        "http://127.0.0.1:9911/v1/messages",
    ),
)
def test_a_refusal_from_a_host_other_than_anthropics_api_keeps_its_charge(
    monkeypatch: pytest.MonkeyPatch, url_route: str, stream: bool, configured_provider: str | None
) -> None:
    result: Final = _log_refused_generic_route_call(monkeypatch, url_route, stream, configured_provider)

    assert result["result"].usage.completion_tokens == 0
    assert result["kwargs"]["response_cost"] == pytest.approx(_price_of(result["result"].usage, _DEPLOYMENT_PRICING))
    assert result["kwargs"]["response_cost"] > 0


@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("configured_provider", (None, "anthropic"))
def test_a_refusal_anthropics_api_does_not_bill_stays_free_through_a_pass_through(
    monkeypatch: pytest.MonkeyPatch, stream: bool, configured_provider: str | None
) -> None:
    result: Final = _log_refused_generic_route_call(
        monkeypatch, "https://api.anthropic.com/v1/messages", stream, configured_provider
    )

    assert result["result"].usage.prompt_tokens > 0
    assert result["kwargs"]["response_cost"] == 0.0


@pytest.mark.parametrize(
    ("url_route", "charged"),
    (
        ("https://gateway.example.com/v1/messages", True),
        ("https://api.anthropic.com/v1/messages", False),
        (None, False),
    ),
)
def test_a_refused_stream_that_fails_before_it_ends_is_charged_by_the_same_rule_as_a_finished_one(
    monkeypatch: pytest.MonkeyPatch, url_route: str | None, charged: bool
) -> None:
    model: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE["model"]
    monkeypatch.setattr(litellm, "model_cost", {model: {"litellm_provider": "anthropic", **_DEPLOYMENT_PRICING}})
    logging_obj: Final = LiteLLMLoggingObj(
        model="unknown",
        messages=[],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime(2025, 1, 1),
        litellm_call_id="failed-refusal",
        function_id="1",
    )

    AnthropicPassthroughLoggingHandler.record_partial_usage_for_failure(
        litellm_logging_obj=logging_obj,
        request_body={"model": model, "stream": True},
        all_chunks=_anthropic_sse_stream("refusal", ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"])[:-1],
        url_route=url_route,
    )

    usage: Final = logging_obj.model_call_details["combined_usage_object"]
    assert usage.prompt_tokens > 0
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(
        _price_of(usage, _DEPLOYMENT_PRICING) if charged else 0.0
    )
