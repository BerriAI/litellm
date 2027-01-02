import asyncio
import base64
import contextlib
import hashlib
import itertools
import json
import logging
import os
import re
import traceback
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Final, Literal
from unittest import mock
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from urllib.parse import parse_qs

import httpx
import pytest
import respx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.datastructures import FormData, Headers

from litellm.redis.stores.auth_cache import AuthObject
import litellm
from litellm._logging import LevelRoutingStreamHandler
from litellm.caching.caching import DualCache
from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException, ModifyResponseException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.eu_jev.common_utils import eu_jev_scoped_model, eu_jev_upstream_body
from litellm.passthrough.main import raise_for_provider_status
from litellm.proxy._types import (
    AwsErrorTypeProxyException,
    LiteLLM_JWTAuth,
    LitellmUserRoles,
    ProxyException,
    SpecialHeaders,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import OPENAI_LATE_SSE_FRAMING, ProxyBaseLLMRequestProcessing
from litellm.proxy.middleware.billable_request_metrics_middleware import (
    BillableCategory,
    BillableRequestMetricsMiddleware,
)
from litellm.proxy.proxy_server import UserApiKeyCache
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
    BaseOpenAIPassThroughHandler,
    _fal_target,
    _join_url_paths,
    _proxy_general_settings,
    anthropic_proxy_route,
    azure_proxy_route,
    azure_speech_proxy_route,
    bedrock_llm_proxy_route,
    bedrock_passthrough_error_response,
    bedrock_proxy_route,
    cursor_proxy_route,
    fal_ai_proxy_route,
    get_azure_ai_search_index_from_endpoint,
    get_vertex_base_url,
    gigachat_proxy_route,
    handle_bedrock_passthrough_router_model,
    is_azure_ai_search_service_level_index_create,
    llm_passthrough_factory_proxy_route,
    milvus_proxy_route,
    mistral_proxy_route,
    openai_passthrough_poll_headers,
    openai_proxy_route,
    openrouter_proxy_route,
    relay_nvidia_nim_request,
    vertex_discovery_proxy_route,
    vertex_proxy_route,
    vllm_proxy_route,
)
from litellm.proxy.common_utils.token_count_log import deployment_model_id
from litellm.proxy.pass_through_endpoints.background_response_creator import (
    BackgroundResponseCreateContext,
    PrismaBackgroundResponseCreatorStore,
)
from litellm.proxy.pass_through_endpoints.background_response_polling import (
    BackgroundResponsePoller,
    BackgroundResponsePollRequest,
    Fetched,
    FetchOutcome,
)
from litellm.proxy.pass_through_endpoints.background_response_settlement import (
    PrismaBackgroundResponseSettlementStore,
)
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging
from litellm.proxy.spend_tracking.spend_tracking_utils import get_spend_logs_id
from litellm.proxy.utils import ProxyLogging, hash_token
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.litellm_params import RoutingStrategyName
from litellm.types.passthrough_endpoints.vertex_ai import VertexPassThroughCredentials
from litellm.types.utils import CallTypes, CallTypesLiteral
from tests._master_key import MASTER_KEY as SHARED_MASTER_KEY
from tests.unit.proxy._prisma import prisma_with_empty_config
from tests.unit.llms.bedrock.event_loop_probe import EventLoopProbe, host_in_loop_probing_vault
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs


def _assert_bedrock_processing_data_classification(data: dict[str, object], is_streaming: bool) -> None:
    streaming_guardrail: Final = CustomGuardrail(
        guardrail_name="streaming-only",
        default_on=True,
        event_hook=GuardrailEventHooks.pre_call,
        stream_scope="streaming",
    )
    non_streaming_guardrail: Final = CustomGuardrail(
        guardrail_name="non-streaming-only",
        default_on=True,
        event_hook=GuardrailEventHooks.pre_call,
        stream_scope="non_streaming",
    )
    provider_body: Final = data["data"]

    assert streaming_guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_call) is is_streaming
    assert non_streaming_guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_call) is not is_streaming
    assert isinstance(provider_body, dict)
    assert "is_streaming_request" not in provider_body
    assert "litellm_server_streaming_classification" not in provider_body


class TestVertexPassthroughGetVertexBaseUrl:
    """Module-local get_vertex_base_url (trailing slash); rules match common_utils."""

    @pytest.mark.parametrize(
        "vertex_location, expected",
        [
            ("global", "https://aiplatform.googleapis.com/"),
            ("us-central1", "https://us-central1-aiplatform.googleapis.com/"),
            ("us", "https://aiplatform.us.rep.googleapis.com/"),
            ("eu", "https://aiplatform.eu.rep.googleapis.com/"),
        ],
    )
    def test_returns_base_with_trailing_slash(self, vertex_location, expected):
        assert get_vertex_base_url(vertex_location) == expected

    @pytest.mark.parametrize(
        "vertex_location, expected_host",
        [
            ("global", "aiplatform.googleapis.com"),
            ("us-central1", "us-central1-aiplatform.googleapis.com"),
            ("us", "aiplatform.us.rep.googleapis.com"),
            ("eu", "aiplatform.eu.rep.googleapis.com"),
        ],
    )
    def test_websocket_host_strips_scheme(self, vertex_location, expected_host):
        host = get_vertex_base_url(vertex_location).removeprefix("https://").rstrip("/")
        assert host == expected_host


class TestBaseOpenAIPassThroughHandler:
    def test_join_url_paths(self):
        print("\nTesting _join_url_paths method...")

        # Test joining base URL with no path and a path
        base_url = httpx.URL("https://api.example.com")
        path = "/v1/chat/completions"
        result = _join_url_paths(base_url, path, litellm.LlmProviders.OPENAI.value)
        print(f"Base URL with no path: '{base_url}' + '{path}' → '{result}'")
        assert str(result) == "https://api.example.com/v1/chat/completions"

        # Test joining base URL with path and another path
        base_url = httpx.URL("https://api.example.com/v1")
        path = "/chat/completions"
        result = _join_url_paths(base_url, path, litellm.LlmProviders.OPENAI.value)
        print(f"Base URL with path: '{base_url}' + '{path}' → '{result}'")
        assert str(result) == "https://api.example.com/v1/chat/completions"

        # Test with path not starting with slash
        base_url = httpx.URL("https://api.example.com/v1")
        path = "chat/completions"
        result = _join_url_paths(base_url, path, litellm.LlmProviders.OPENAI.value)
        print(f"Path without leading slash: '{base_url}' + '{path}' → '{result}'")
        assert str(result) == "https://api.example.com/v1/chat/completions"

        # Test with base URL having trailing slash
        base_url = httpx.URL("https://api.example.com/v1/")
        path = "/chat/completions"
        result = _join_url_paths(base_url, path, litellm.LlmProviders.OPENAI.value)
        print(f"Base URL with trailing slash: '{base_url}' + '{path}' → '{result}'")
        assert str(result) == "https://api.example.com/v1/chat/completions"

    def test_assemble_headers_keeps_the_operators_openai_beta_over_the_clients(self):
        client_request: Final = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/azure/v1/agents/sessions",
                "headers": [(b"openai-beta", b"agents=v1")],
                "query_string": b"",
            }
        )

        assembled: Final = BaseOpenAIPassThroughHandler._assemble_headers(
            api_key="sk-upstream",
            endpoint="v1/agents/sessions",
            request=client_request,
            custom_llm_provider=litellm.LlmProviders.AZURE_AI,
            extra_headers={"OpenAI-Beta": "agents=v2"},
        )

        assert assembled == {
            "authorization": "Bearer sk-upstream",
            "api-key": "sk-upstream",
            "OpenAI-Beta": "agents=v2",
        }

    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
    )
    async def test_base_openai_pass_through_handler(self, mock_create_pass_through):
        print("\nTesting _base_openai_pass_through_handler method...")

        # Mock dependencies
        mock_request = MagicMock(spec=Request)
        mock_request.query_params = {"model": "gpt-4"}
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        # Mock the endpoint function returned by create_pass_through_route
        mock_endpoint_func = AsyncMock(return_value={"result": "success"})
        mock_create_pass_through.return_value = mock_endpoint_func

        print("Testing standard endpoint pass-through...")
        # Test with standard endpoint
        result = await BaseOpenAIPassThroughHandler._base_openai_pass_through_handler(
            endpoint="/chat/completions",
            request=mock_request,
            fastapi_response=mock_response,
            user_api_key_dict=mock_user_api_key_dict,
            base_target_url="https://api.openai.com",
            api_key="test_api_key",
            custom_llm_provider=litellm.LlmProviders.OPENAI.value,
        )

        # Verify the result
        print(f"Result from handler: {result}")
        assert result == {"result": "success"}

        # Verify create_pass_through_route was called with correct parameters
        call_args = mock_create_pass_through.call_args[1]
        print(f"create_pass_through_route called with endpoint: {call_args['endpoint']}")
        print(f"create_pass_through_route called with target: {call_args['target']}")
        assert call_args["endpoint"] == "/chat/completions"
        assert call_args["target"] == "https://api.openai.com/v1/chat/completions"

        # Verify endpoint_func was called with correct parameters
        print("Verifying endpoint_func call parameters...")
        mock_endpoint_func.assert_awaited_once()
        assert mock_endpoint_func.await_args is not None
        # The endpoint_func is called with request, fastapi_response, user_api_key_dict
        # No longer checking for stream and query_params as they're handled differently


class TestVertexAIPassThroughHandler:
    """
    Case 1: User set passthrough credentials - confirm credentials used.

    Case 2: User set default credentials, no exact passthrough credentials - confirm default credentials used.

    Case 3: No default credentials, no mapped credentials - request passed through directly.
    """

    @pytest.mark.asyncio
    async def test_vertex_passthrough_with_credentials(self, monkeypatch):
        """
        Test that when passthrough credentials are set, they are correctly used in the request
        """
        from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import (
            PassthroughEndpointRouter,
        )

        vertex_project = "test-project"
        vertex_location = "us-central1"
        vertex_credentials = "test-creds"

        pass_through_router = PassthroughEndpointRouter()

        pass_through_router.add_vertex_credentials(
            project_id=vertex_project,
            location=vertex_location,
            vertex_credentials=vertex_credentials,
        )

        monkeypatch.setattr(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router",
            pass_through_router,
        )

        endpoint = f"/v1/projects/{vertex_project}/locations/{vertex_location}/publishers/google/models/gemini-1.5-flash:generateContent"

        # Mock request
        mock_request = Mock()
        mock_request.state = None  # Prevent Mock from returning a truthy _cached_headers
        mock_request.method = "POST"
        mock_request.headers = {
            "Authorization": "Bearer test-creds",
            "Content-Type": "application/json",
        }
        mock_request.url = Mock()
        mock_request.url.path = endpoint

        # Mock response
        mock_response = Response()

        # Mock vertex credentials
        test_project = vertex_project
        test_location = vertex_location
        test_token = vertex_credentials

        with (
            mock.patch("litellm.llms.vertex_ai.vertex_llm_base.VertexBase.load_auth") as mock_load_auth,
            mock.patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
            mock.patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_vertex_pass_through_handler"
            ) as mock_get_handler,
        ):
            # Mock credentials object with necessary attributes
            mock_credentials = Mock()
            mock_credentials.token = test_token

            # Setup mocks
            mock_load_auth.return_value = (mock_credentials, test_project)

            # Mock the vertex handler
            mock_handler = Mock()
            mock_handler.get_default_base_target_url.return_value = (
                f"https://{test_location}-aiplatform.googleapis.com/"
            )
            mock_get_handler.return_value = mock_handler

            # Mock create_pass_through_route to return a function that returns a mock response
            mock_endpoint_func = AsyncMock(return_value={"status": "success"})
            mock_create_route.return_value = mock_endpoint_func

            # Call the route
            try:
                result = await vertex_proxy_route(
                    endpoint=endpoint,
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict={"api_key": "test-key"},
                )
            except Exception as e:
                print(f"Error: {e}")

            # Verify create_pass_through_route was called with correct arguments
            mock_create_route.assert_called_once_with(
                endpoint=endpoint,
                target=f"https://{test_location}-aiplatform.googleapis.com/v1/projects/{test_project}/locations/{test_location}/publishers/google/models/gemini-1.5-flash:generateContent",
                custom_headers={"Authorization": f"Bearer {test_token}"},
                is_streaming_request=False,
                upstream_headers_filter=mock.ANY,
                upstream_request_filter=mock.ANY,
                late_sse_framing=OPENAI_LATE_SSE_FRAMING,
            )

    @pytest.mark.asyncio
    async def test_vertex_passthrough_with_global_location(self, monkeypatch):
        """
        Test that when global location is used, it is correctly handled in the request
        """
        from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import (
            PassthroughEndpointRouter,
        )

        vertex_project = "test-project"
        vertex_location = "global"
        vertex_credentials = "test-creds"

        pass_through_router = PassthroughEndpointRouter()

        pass_through_router.add_vertex_credentials(
            project_id=vertex_project,
            location=vertex_location,
            vertex_credentials=vertex_credentials,
        )

        monkeypatch.setattr(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router",
            pass_through_router,
        )

        endpoint = f"/v1/projects/{vertex_project}/locations/{vertex_location}/publishers/google/models/gemini-1.5-flash:generateContent"

        # Mock request
        mock_request = Mock()
        mock_request.state = None  # Prevent Mock from returning a truthy _cached_headers
        mock_request.method = "POST"
        mock_request.headers = {
            "Authorization": "Bearer test-creds",
            "Content-Type": "application/json",
        }
        mock_request.url = Mock()
        mock_request.url.path = endpoint

        # Mock response
        mock_response = Response()

        # Mock vertex credentials
        test_project = vertex_project
        test_location = vertex_location
        test_token = vertex_credentials

        with (
            mock.patch("litellm.llms.vertex_ai.vertex_llm_base.VertexBase.load_auth") as mock_load_auth,
            mock.patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
            mock.patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_vertex_pass_through_handler"
            ) as mock_get_handler,
        ):
            # Mock credentials object with necessary attributes
            mock_credentials = Mock()
            mock_credentials.token = test_token

            # Setup mocks
            mock_load_auth.return_value = (mock_credentials, test_project)

            # Mock the vertex handler for global location
            mock_handler = Mock()
            mock_handler.get_default_base_target_url.return_value = "https://aiplatform.googleapis.com/"
            mock_get_handler.return_value = mock_handler

            # Mock create_pass_through_route to return a function that returns a mock response
            mock_endpoint_func = AsyncMock(return_value={"status": "success"})
            mock_create_route.return_value = mock_endpoint_func

            # Call the route
            try:
                result = await vertex_proxy_route(
                    endpoint=endpoint,
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict={"api_key": "test-key"},
                )
            except Exception as e:
                print(f"Error: {e}")

            # Verify create_pass_through_route was called with correct arguments
            mock_create_route.assert_called_once_with(
                endpoint=endpoint,
                target=f"https://aiplatform.googleapis.com/v1/projects/{test_project}/locations/{test_location}/publishers/google/models/gemini-1.5-flash:generateContent",
                custom_headers={"Authorization": f"Bearer {test_token}"},
                is_streaming_request=False,
                upstream_headers_filter=mock.ANY,
                upstream_request_filter=mock.ANY,
                late_sse_framing=OPENAI_LATE_SSE_FRAMING,
            )

    @pytest.mark.parametrize(
        "initial_endpoint",
        [
            "publishers/google/models/gemini-1.5-flash:generateContent",
            "v1/projects/bad-project/locations/bad-location/publishers/google/models/gemini-1.5-flash:generateContent",
        ],
    )
    @pytest.mark.asyncio
    async def test_vertex_passthrough_with_default_credentials(self, monkeypatch, initial_endpoint):
        """
        Test that when no passthrough credentials are set, default credentials are used in the request
        """
        from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import (
            PassthroughEndpointRouter,
        )

        # Setup default credentials
        default_project = "default-project"
        default_location = "us-central1"
        default_credentials = "default-creds"

        pass_through_router = PassthroughEndpointRouter()
        pass_through_router.default_vertex_config = VertexPassThroughCredentials(
            vertex_project=default_project,
            vertex_location=default_location,
            vertex_credentials=default_credentials,
        )

        monkeypatch.setattr(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router",
            pass_through_router,
        )

        # Use different project/location in request than the default
        endpoint = initial_endpoint

        mock_request = Request(
            scope={
                "type": "http",
                "method": "POST",
                "path": f"/vertex_ai/{endpoint}",
                "headers": {},
            }
        )
        mock_response = Response()

        with (
            mock.patch("litellm.llms.vertex_ai.vertex_llm_base.VertexBase.load_auth") as mock_load_auth,
            mock.patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
            mock.patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_vertex_pass_through_handler"
            ) as mock_get_handler,
        ):
            # Mock credentials object with necessary attributes
            mock_credentials = Mock()
            mock_credentials.token = default_credentials

            mock_load_auth.return_value = (mock_credentials, default_project)

            # Mock the vertex handler
            mock_handler = Mock()
            mock_handler.get_default_base_target_url.return_value = (
                f"https://{default_location}-aiplatform.googleapis.com/"
            )
            mock_get_handler.return_value = mock_handler

            # Mock create_pass_through_route to return a function that returns a mock response
            mock_endpoint_func = AsyncMock(return_value={"status": "success"})
            mock_create_route.return_value = mock_endpoint_func

            try:
                await vertex_proxy_route(
                    endpoint=endpoint,
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
                )
            except Exception as e:
                traceback.print_exc()
                print(f"Error: {e}")

            # Verify default credentials were used
            mock_create_route.assert_called_once_with(
                endpoint=endpoint,
                target=f"https://{default_location}-aiplatform.googleapis.com/v1/projects/{default_project}/locations/{default_location}/publishers/google/models/gemini-1.5-flash:generateContent",
                custom_headers={"Authorization": f"Bearer {default_credentials}"},
                is_streaming_request=False,
                upstream_headers_filter=mock.ANY,
                upstream_request_filter=mock.ANY,
                late_sse_framing=OPENAI_LATE_SSE_FRAMING,
            )

    @pytest.mark.asyncio
    async def test_vertex_passthrough_with_no_default_credentials(self, monkeypatch):
        """
        With no Vertex credential matching the request, the only Authorization present
        is the caller's own virtual key. It must not be forwarded to Google; the
        request fails with a clean 401 instead (LIT-5997).
        """
        from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import (
            PassthroughEndpointRouter,
        )

        vertex_project = "my-project"
        vertex_location = "us-central1"
        vertex_credentials = "test-creds"

        test_project = "test-project"
        test_location = "test-location"
        test_token = "test-creds"

        pass_through_router = PassthroughEndpointRouter()

        pass_through_router.add_vertex_credentials(
            project_id=vertex_project,
            location=vertex_location,
            vertex_credentials=vertex_credentials,
        )

        monkeypatch.setattr(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router",
            pass_through_router,
        )
        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", SHARED_MASTER_KEY)

        endpoint = f"/v1/projects/{test_project}/locations/{test_location}/publishers/google/models/gemini-1.5-flash:generateContent"

        # Mock request
        mock_request = Request(
            scope={
                "type": "http",
                "method": "POST",
                "path": endpoint,
                "headers": [
                    (b"authorization", b"Bearer sk-test-creds"),
                ],
            }
        )

        # Mock response
        mock_response = Response()

        with (
            mock.patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.vertex_llm_base.ensure_access_token_async"
            ) as mock_ensure_token,
            mock.patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.vertex_llm_base._get_token_and_url"
            ) as mock_get_token,
            mock.patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
        ):
            mock_ensure_token.return_value = ("test-auth-header", test_project)
            mock_get_token.return_value = (test_token, "")

            with pytest.raises(HTTPException) as exc_info:
                await vertex_proxy_route(
                    endpoint=endpoint,
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-test-creds"),
                )

            assert exc_info.value.status_code == 401
            mock_create_route.assert_not_called()

    @pytest.mark.asyncio
    async def test_async_vertex_proxy_route_api_key_auth(self):
        """
        Critical

        This is how Vertex AI JS SDK will Auth to Litellm Proxy: the virtual key
        arrives in x-litellm-api-key and authenticates the caller (covered through the
        real auth dependency in TestVertexPassthroughAuthenticatesOncePerRequest). With no
        Vertex credential configured, that virtual key must not be forwarded to Google, so
        the request fails with a clean 401 (LIT-5997).
        """
        # Mock dependencies
        mock_request = Mock()
        mock_request.headers = {"x-litellm-api-key": "test-key-123"}
        mock_request.method = "POST"
        mock_response = Mock()

        with patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
        ) as mock_pass_through:
            mock_pass_through.return_value = AsyncMock(return_value={"status": "success"})

            with pytest.raises(HTTPException) as exc_info:
                await vertex_proxy_route(
                    endpoint="v1/projects/test-project/locations/us-central1/publishers/google/models/gemini-1.5-pro:generateContent",
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=UserAPIKeyAuth(api_key="test-key-123"),
                )

            assert exc_info.value.status_code == 401
            mock_pass_through.assert_not_called()

    def test_vertex_passthrough_handler_multimodal_embedding_response(self):
        """
        Test that vertex_passthrough_handler correctly identifies and processes multimodal embedding responses
        """
        import datetime
        from unittest.mock import Mock

        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )
        from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
            VertexPassthroughLoggingHandler,
        )

        # Create mock multimodal embedding response data
        multimodal_response_data = {
            "predictions": [
                {
                    "textEmbedding": [0.1, 0.2, 0.3, 0.4, 0.5],
                    "imageEmbedding": [0.6, 0.7, 0.8, 0.9, 1.0],
                },
                {
                    "videoEmbeddings": [
                        {
                            "embedding": [0.11, 0.22, 0.33, 0.44, 0.55],
                            "startOffsetSec": 0,
                            "endOffsetSec": 5,
                        }
                    ]
                },
            ]
        }

        # Create mock httpx.Response
        mock_httpx_response = Mock()
        mock_httpx_response.json.return_value = multimodal_response_data
        mock_httpx_response.status_code = 200

        # Create mock logging object
        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.optional_params = {}
        mock_logging_obj.litellm_call_id = "test-call-id-123"
        mock_logging_obj.model_call_details = {}

        # Test URL with multimodal embedding model
        url_route = (
            "/v1/projects/test-project/locations/us-central1/publishers/google/models/multimodalembedding@001:predict"
        )

        start_time = datetime.datetime.now()
        end_time = datetime.datetime.now()

        with patch(
            "litellm.llms.vertex_ai.multimodal_embeddings.transformation.VertexAIMultimodalEmbeddingConfig"
        ) as mock_multimodal_config:
            # Mock the multimodal config instance and its methods
            mock_config_instance = Mock()
            mock_multimodal_config.return_value = mock_config_instance

            # Create a mock embedding response that would be returned by the transformation
            from litellm.types.utils import Embedding, EmbeddingResponse, Usage

            mock_embedding_response = EmbeddingResponse(
                object="list",
                data=[
                    Embedding(embedding=[0.1, 0.2, 0.3, 0.4, 0.5], index=0, object="embedding"),
                    Embedding(embedding=[0.6, 0.7, 0.8, 0.9, 1.0], index=1, object="embedding"),
                ],
                model="multimodalembedding@001",
                usage=Usage(prompt_tokens=0, total_tokens=0, completion_tokens=0),
            )
            mock_config_instance.transform_embedding_response.return_value = mock_embedding_response

            # Call the handler
            result = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
                httpx_response=mock_httpx_response,
                logging_obj=mock_logging_obj,
                url_route=url_route,
                result="test-result",
                start_time=start_time,
                end_time=end_time,
                cache_hit=False,
            )

            # Verify multimodal embedding detection and processing
            assert result is not None
            assert "result" in result
            assert "kwargs" in result

            # Verify that the multimodal config was instantiated and used
            mock_multimodal_config.assert_called_once()
            mock_config_instance.transform_embedding_response.assert_called_once()

            # Verify the response is an EmbeddingResponse
            assert isinstance(result["result"], EmbeddingResponse)
            assert result["result"].model == "multimodalembedding@001"
            assert len(result["result"].data) == 2

    def test_vertex_passthrough_handler_multimodal_detection_method(self):
        """
        Test the _is_multimodal_embedding_response detection method specifically
        """
        from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
            VertexPassthroughLoggingHandler,
        )

        # Test case 1: Response with textEmbedding should be detected as multimodal
        response_with_text_embedding = {"predictions": [{"textEmbedding": [0.1, 0.2, 0.3]}]}
        assert VertexPassthroughLoggingHandler._is_multimodal_embedding_response(response_with_text_embedding) is True

        # Test case 2: Response with imageEmbedding should be detected as multimodal
        response_with_image_embedding = {"predictions": [{"imageEmbedding": [0.4, 0.5, 0.6]}]}
        assert VertexPassthroughLoggingHandler._is_multimodal_embedding_response(response_with_image_embedding) is True

        # Test case 3: Response with videoEmbeddings should be detected as multimodal
        response_with_video_embeddings = {
            "predictions": [
                {
                    "videoEmbeddings": [
                        {
                            "embedding": [0.7, 0.8, 0.9],
                            "startOffsetSec": 0,
                            "endOffsetSec": 5,
                        }
                    ]
                }
            ]
        }
        assert VertexPassthroughLoggingHandler._is_multimodal_embedding_response(response_with_video_embeddings) is True

        # Test case 4: Regular text embedding response should NOT be detected as multimodal
        regular_embedding_response = {"predictions": [{"embeddings": {"values": [0.1, 0.2, 0.3]}}]}
        assert VertexPassthroughLoggingHandler._is_multimodal_embedding_response(regular_embedding_response) is False

        # Test case 5: Non-embedding response should NOT be detected as multimodal
        non_embedding_response = {"candidates": [{"content": {"parts": [{"text": "Hello world"}]}}]}
        assert VertexPassthroughLoggingHandler._is_multimodal_embedding_response(non_embedding_response) is False

        # Test case 6: Empty response should NOT be detected as multimodal
        empty_response = {}
        assert VertexPassthroughLoggingHandler._is_multimodal_embedding_response(empty_response) is False

    def test_vertex_passthrough_handler_predict_cost_tracking(self):
        """
        Test that vertex_passthrough_handler correctly tracks costs for /predict endpoint
        """
        import datetime
        from unittest.mock import Mock, patch

        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )
        from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
            VertexPassthroughLoggingHandler,
        )

        # Create mock embedding response data
        embedding_response_data = {
            "predictions": [
                {
                    "embeddings": {
                        "values": [0.1, 0.2, 0.3, 0.4, 0.5],
                        "statistics": {"token_count": 10},
                    }
                }
            ]
        }

        # Create mock httpx.Response
        mock_httpx_response = Mock()
        mock_httpx_response.json.return_value = embedding_response_data
        mock_httpx_response.status_code = 200

        # Create mock logging object
        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.optional_params = {}
        mock_logging_obj.litellm_call_id = "test-call-id-123"
        mock_logging_obj.model_call_details = {}

        # Test URL with /predict endpoint
        url_route = (
            "/v1/projects/test-project/locations/us-central1/publishers/google/models/textembedding-gecko@001:predict"
        )

        start_time = datetime.datetime.now()
        end_time = datetime.datetime.now()

        with patch("litellm.completion_cost") as mock_completion_cost:
            # Mock the completion cost calculation
            mock_completion_cost.return_value = 0.0001

            # Call the handler
            result = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
                httpx_response=mock_httpx_response,
                logging_obj=mock_logging_obj,
                url_route=url_route,
                result="test-result",
                start_time=start_time,
                end_time=end_time,
                cache_hit=False,
            )

            # Verify cost tracking was implemented
            assert result is not None
            assert "result" in result
            assert "kwargs" in result

            # Verify cost calculation was called
            mock_completion_cost.assert_called_once()

            # Verify cost is set in kwargs
            assert "response_cost" in result["kwargs"]
            assert result["kwargs"]["response_cost"] == 0.0001

            # Verify cost is set in logging object
            assert "response_cost" in mock_logging_obj.model_call_details
            assert mock_logging_obj.model_call_details["response_cost"] == 0.0001

            # Verify model is set in kwargs
            assert "model" in result["kwargs"]
            assert result["kwargs"]["model"] == "textembedding-gecko@001"

    def test_vertex_passthrough_handler_embed_content_response(self):
        """
        Test that vertex_passthrough_handler correctly handles :embedContent responses
        and invokes cost/logging callbacks (regression for silent drop bug).
        """
        import datetime
        from unittest.mock import Mock, patch

        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )
        from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
            VertexPassthroughLoggingHandler,
        )

        embed_content_response_data = {
            "embedding": {
                "values": [0.1, 0.2, 0.3, 0.4, 0.5],
            }
        }

        mock_httpx_response = Mock()
        mock_httpx_response.json.return_value = embed_content_response_data
        mock_httpx_response.status_code = 200

        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.optional_params = {}
        mock_logging_obj.litellm_call_id = "test-call-id-embed"
        mock_logging_obj.model_call_details = {}

        url_route = (
            "/v1/projects/test-project/locations/us-central1/publishers/google/models/gemini-embedding-001:embedContent"
        )

        start_time = datetime.datetime.now()
        end_time = datetime.datetime.now()

        with patch("litellm.completion_cost") as mock_completion_cost:
            mock_completion_cost.return_value = 0.0002

            result = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
                httpx_response=mock_httpx_response,
                logging_obj=mock_logging_obj,
                url_route=url_route,
                result="test-result",
                start_time=start_time,
                end_time=end_time,
                cache_hit=False,
            )

        assert result is not None
        assert result["result"] is not None, "result must not be None — logging callbacks need a non-null response"
        assert "kwargs" in result
        assert result["kwargs"].get("response_cost") == 0.0002
        assert result["kwargs"].get("model") == "gemini-embedding-001"
        assert result["kwargs"].get("custom_llm_provider") == "vertex_ai"
        assert mock_logging_obj.model_call_details.get("response_cost") == 0.0002
        mock_completion_cost.assert_called_once()

    def test_vertex_passthrough_handler_batch_embed_contents_response(self):
        """
        Test that vertex_passthrough_handler correctly handles :batchEmbedContents responses.
        """
        import datetime
        from unittest.mock import Mock, patch

        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )
        from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
            VertexPassthroughLoggingHandler,
        )

        batch_embed_response_data = {
            "embeddings": [
                {"values": [0.1, 0.2, 0.3]},
                {"values": [0.4, 0.5, 0.6]},
            ]
        }

        mock_httpx_response = Mock()
        mock_httpx_response.json.return_value = batch_embed_response_data
        mock_httpx_response.status_code = 200

        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.optional_params = {}
        mock_logging_obj.litellm_call_id = "test-call-id-batch"
        mock_logging_obj.model_call_details = {}

        url_route = "/v1/projects/test-project/locations/us-central1/publishers/google/models/gemini-embedding-001:batchEmbedContents"

        start_time = datetime.datetime.now()
        end_time = datetime.datetime.now()

        with patch("litellm.completion_cost") as mock_completion_cost:
            mock_completion_cost.return_value = 0.0003

            result = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
                httpx_response=mock_httpx_response,
                logging_obj=mock_logging_obj,
                url_route=url_route,
                result="test-result",
                start_time=start_time,
                end_time=end_time,
                cache_hit=False,
            )

        assert result is not None
        assert result["result"] is not None, "result must not be None for batchEmbedContents"
        assert result["kwargs"].get("response_cost") == 0.0003
        assert result["kwargs"].get("model") == "gemini-embedding-001"
        assert result["kwargs"].get("custom_llm_provider") == "vertex_ai"
        mock_completion_cost.assert_called_once()

    def test_vertex_passthrough_handler_embed_content_google_ai_studio_url(self):
        """
        Test that _handle_embed_content_response sets custom_llm_provider=gemini
        when the URL is a generativelanguage.googleapis.com (Google AI Studio) endpoint.
        """
        import datetime
        from unittest.mock import Mock, patch

        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )
        from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
            VertexPassthroughLoggingHandler,
        )

        embed_content_response_data = {
            "embedding": {
                "values": [0.1, 0.2, 0.3, 0.4, 0.5],
            }
        }

        mock_httpx_response = Mock()
        mock_httpx_response.json.return_value = embed_content_response_data
        mock_httpx_response.status_code = 200

        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.optional_params = {}
        mock_logging_obj.litellm_call_id = "test-call-id-gemini-studio"
        mock_logging_obj.model_call_details = {}

        # Google AI Studio URL (not Vertex AI)
        url_route = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2-preview:embedContent"

        start_time = datetime.datetime.now()
        end_time = datetime.datetime.now()

        with patch("litellm.completion_cost") as mock_completion_cost:
            mock_completion_cost.return_value = 0.0001

            result = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
                httpx_response=mock_httpx_response,
                logging_obj=mock_logging_obj,
                url_route=url_route,
                result="test-result",
                start_time=start_time,
                end_time=end_time,
                cache_hit=False,
            )

        assert result is not None
        assert result["result"] is not None
        assert result["kwargs"].get("custom_llm_provider") == "gemini", (
            "Google AI Studio embedContent URLs must set custom_llm_provider=gemini, not vertex_ai"
        )
        assert result["kwargs"].get("model") == "gemini-embedding-2-preview"
        mock_completion_cost.assert_called_once()

    @pytest.mark.parametrize("streaming", [False, True])
    def test_vertex_passthrough_handler_prices_regional_endpoint_with_uplift(self, monkeypatch, streaming):
        """
        Both cost computations for a passthrough call must price on the URL's serving location:
        the handler-computed cost, and the async success recompute, which re-resolves the
        location from the logging object and previously fell through empty optional_params to
        the us-central1 default, billing the regional uplift on global traffic too (#34393).
        """
        import datetime

        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
            VertexPassthroughLoggingHandler,
        )

        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        monkeypatch.setattr(
            litellm,
            "model_cost",
            {
                **litellm.get_model_cost_map(url=""),
                "vertex_ai/gemini-fake-regional": {
                    "litellm_provider": "vertex_ai",
                    "mode": "chat",
                    "input_cost_per_token": 1e-06,
                    "output_cost_per_token": 2e-06,
                    "regional_endpoint_uplift_multiplier": 1.1,
                },
            },
        )

        response_body: Final = {
            "candidates": [
                {
                    "content": {"parts": [{"text": "hello"}], "role": "model"},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 20,
                "totalTokenCount": 30,
            },
        }

        def costs_for(location: str) -> tuple[float, float]:
            url_route: Final = (
                f"https://{location}-aiplatform.googleapis.com/v1/projects/p/locations/{location}"
                "/publishers/google/models/gemini-fake-regional:"
                f"{'streamGenerateContent' if streaming else 'generateContent'}"
            )
            start_time: Final = datetime.datetime.now()
            end_time: Final = datetime.datetime.now()
            logging_obj: Final = Logging(
                model="gemini-fake-regional",
                messages=[{"role": "user", "content": "hi"}],
                stream=streaming,
                call_type="pass_through_endpoint",
                start_time=start_time,
                litellm_call_id="call-id",
                function_id="fn-id",
            )
            logging_obj.update_environment_variables(
                model="gemini-fake-regional",
                user="unknown",
                optional_params={},
                litellm_params={},
                call_type="pass_through_endpoint",
            )
            if streaming:
                result = VertexPassthroughLoggingHandler._handle_logging_vertex_collected_chunks(
                    litellm_logging_obj=logging_obj,
                    passthrough_success_handler_obj=Mock(),
                    url_route=url_route,
                    request_body={},
                    endpoint_type="vertex_ai",
                    start_time=start_time,
                    all_chunks=[json.dumps(response_body)],
                    model=None,
                    end_time=end_time,
                )
            else:
                mock_httpx_response: Final = Mock()
                mock_httpx_response.json.return_value = response_body
                mock_httpx_response.headers = {}
                mock_httpx_response.status_code = 200
                result = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
                    httpx_response=mock_httpx_response,
                    logging_obj=logging_obj,
                    url_route=url_route,
                    result="test-result",
                    start_time=start_time,
                    end_time=end_time,
                    cache_hit=False,
                )
            recomputed: Final = logging_obj.response_cost_calculator(result=result["result"])
            return result["kwargs"]["response_cost"], recomputed

        global_handler_cost, global_recomputed_cost = costs_for("global")
        regional_handler_cost, regional_recomputed_cost = costs_for("us-east5")

        plain_cost: Final = 10 * 1e-06 + 20 * 2e-06
        assert global_handler_cost == pytest.approx(plain_cost, rel=1e-9)
        assert regional_handler_cost == pytest.approx(plain_cost * 1.10, rel=1e-9), (
            "regional Vertex passthrough traffic must bill at 1.1x the global rate"
        )
        assert global_recomputed_cost == pytest.approx(plain_cost, rel=1e-9), (
            "the logging recompute must not price global passthrough traffic as regional"
        )
        assert regional_recomputed_cost == pytest.approx(plain_cost * 1.10, rel=1e-9)


class TestVertexAIDiscoveryPassThroughHandler:
    """
    Test cases for Vertex AI Discovery passthrough endpoint
    """

    @pytest.mark.asyncio
    async def test_vertex_discovery_passthrough_with_credentials(self, monkeypatch):
        """
        Test that when passthrough credentials are set, they are correctly used in the request
        """
        from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import (
            PassthroughEndpointRouter,
        )

        vertex_project = "test-project"
        vertex_location = "us-central1"
        vertex_credentials = "test-creds"

        pass_through_router = PassthroughEndpointRouter()

        pass_through_router.add_vertex_credentials(
            project_id=vertex_project,
            location=vertex_location,
            vertex_credentials=vertex_credentials,
        )

        monkeypatch.setattr(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router",
            pass_through_router,
        )

        endpoint = (
            f"v1/projects/{vertex_project}/locations/{vertex_location}/dataStores/default/servingConfigs/default:search"
        )

        # Mock request
        mock_request = Mock()
        mock_request.state = None  # Prevent Mock from returning a truthy _cached_headers
        mock_request.method = "POST"
        mock_request.headers = {
            "Authorization": "Bearer test-key",
            "Content-Type": "application/json",
        }
        mock_request.url = Mock()
        mock_request.url.path = endpoint

        # Mock response
        mock_response = Response()

        # Mock vertex credentials
        test_project = vertex_project
        test_location = vertex_location
        test_token = "test-auth-token"

        with (
            mock.patch("litellm.llms.vertex_ai.vertex_llm_base.VertexBase.load_auth") as mock_load_auth,
            mock.patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
            mock.patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_vertex_pass_through_handler"
            ) as mock_get_handler,
        ):
            # Mock credentials object with necessary attributes
            mock_credentials = Mock()
            mock_credentials.token = test_token

            # Setup mocks
            mock_load_auth.return_value = (mock_credentials, test_project)

            # Mock the discovery handler
            mock_handler = Mock()
            mock_handler.get_default_base_target_url.return_value = "https://discoveryengine.googleapis.com"
            mock_get_handler.return_value = mock_handler

            # Mock create_pass_through_route to return a function that returns a mock response
            mock_endpoint_func = AsyncMock(return_value={"status": "success"})
            mock_create_route.return_value = mock_endpoint_func

            # Call the route
            result = await vertex_discovery_proxy_route(
                endpoint=endpoint,
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            )

            # Verify create_pass_through_route was called with correct arguments
            mock_create_route.assert_called_once()
            call_args = mock_create_route.call_args
            assert call_args[1]["endpoint"] == endpoint
            assert test_project in call_args[1]["target"]
            assert test_location in call_args[1]["target"]
            assert "Authorization" in call_args[1]["custom_headers"]
            assert call_args[1]["custom_headers"]["Authorization"] == f"Bearer {test_token}"

    @pytest.mark.asyncio
    async def test_vertex_discovery_proxy_route_api_key_auth(self):
        """
        With no Vertex credential configured, the caller's virtual key must not be forwarded to
        Google, so the request fails with a clean 401 (LIT-5997).
        """
        mock_request = Mock()
        mock_request.headers = {"x-litellm-api-key": "test-key-123"}
        mock_request.method = "POST"
        mock_response = Mock()

        with patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
        ) as mock_pass_through:
            mock_pass_through.return_value = AsyncMock(return_value={"status": "success"})

            with pytest.raises(HTTPException) as exc_info:
                await vertex_discovery_proxy_route(
                    endpoint="v1/projects/test-project/locations/us-central1/dataStores/default/servingConfigs/default:search",
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=UserAPIKeyAuth(api_key="test-key-123"),
                )

            assert exc_info.value.status_code == 401
            mock_pass_through.assert_not_called()


@pytest.mark.asyncio
async def test_is_streaming_request_fn():
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        is_streaming_request_fn,
    )

    mock_request = Mock()
    mock_request.method = "POST"
    mock_request.headers = {"content-type": "multipart/form-data"}
    mock_request.form = AsyncMock(return_value=FormData({"stream": "true"}))
    assert await is_streaming_request_fn(mock_request) is True


@pytest.mark.asyncio
async def test_mistral_passthrough_accepts_multipart_without_json_parsing():
    boundary = "----litellm-test-boundary"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="purpose"\r\n\r\n'
        "ocr\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="document.pdf"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
        "%PDF-1.4 test\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")

    async def receive():
        return {
            "type": "http.request",
            "body": body,
            "more_body": False,
        }

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/mistral/v1/files",
            "headers": [
                (
                    b"content-type",
                    f"multipart/form-data; boundary={boundary}".encode("utf-8"),
                )
            ],
            "query_string": b"",
        },
        receive=receive,
    )

    captured_kwargs = {}

    async def fake_endpoint(request, fastapi_response, user_api_key_dict):
        return {"ok": True}

    def fake_create_pass_through_route(**kwargs):
        captured_kwargs.update(kwargs)
        return fake_endpoint

    user_api_key_dict = UserAPIKeyAuth(token="test-key")

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
            return_value="mistral-test-key",
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            side_effect=fake_create_pass_through_route,
        ),
    ):
        response = await mistral_proxy_route(
            endpoint="v1/files",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=user_api_key_dict,
        )

    assert response == {"ok": True}
    assert captured_kwargs["is_streaming_request"] is False
    assert captured_kwargs["custom_headers"] == {"Authorization": "Bearer mistral-test-key"}


BEDROCK_PROXY_MODEL: Final = "anthropic.claude-sonnet-5-5"
BEDROCK_PROXY_CALLER_BEARER: Final = "sk-caller-virtual-key"
BEDROCK_PROXY_ROUTES: Final = pytest.mark.parametrize(
    ("path_model", "uses_router"),
    [
        pytest.param("bedrock-sonnet", True, id="router_model"),
        pytest.param(BEDROCK_PROXY_MODEL, False, id="direct_model"),
    ],
)


class TestBedrockLLMProxyRoute:
    @pytest.mark.asyncio
    async def test_bedrock_llm_proxy_route_application_inference_profile(self):
        mock_request = Mock()
        mock_request.method = "POST"
        mock_request.headers = {}
        mock_response = Mock()
        mock_user_api_key_dict = Mock()
        mock_request_body = {"messages": [{"role": "user", "content": "test"}]}
        mock_processor = Mock()
        mock_processor.base_passthrough_process_llm_request = AsyncMock(return_value="success")

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.read_request_body",
                return_value=mock_request_body,
            ),
            patch(
                "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing",
                return_value=mock_processor,
            ),
        ):
            # Test application-inference-profile endpoint
            endpoint = (
                "model/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/r742sbn2zckd/converse"
            )

            result = await bedrock_llm_proxy_route(
                endpoint=endpoint,
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            mock_processor.base_passthrough_process_llm_request.assert_called_once()
            call_kwargs = mock_processor.base_passthrough_process_llm_request.call_args.kwargs

            # For application-inference-profile, model should be "arn:aws:bedrock:us-east-1:026090525607:application-inference-profile/r742sbn2zckd"
            assert (
                call_kwargs["model"]
                == "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/r742sbn2zckd"
            )
            assert result == "success"

    @pytest.mark.asyncio
    async def test_bedrock_llm_proxy_route_regular_model(self):
        mock_request = Mock()
        mock_request.method = "POST"
        mock_request.headers = {}
        mock_response = Mock()
        mock_user_api_key_dict = Mock()
        mock_request_body = {"messages": [{"role": "user", "content": "test"}]}
        mock_processor = Mock()
        mock_processor.base_passthrough_process_llm_request = AsyncMock(return_value="success")

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.read_request_body",
                return_value=mock_request_body,
            ),
            patch(
                "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing",
                return_value=mock_processor,
            ),
        ):
            # Test regular model endpoint
            endpoint = "model/anthropic.claude-3-sonnet-20240229-v1:0/converse"

            result = await bedrock_llm_proxy_route(
                endpoint=endpoint,
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )
            mock_processor.base_passthrough_process_llm_request.assert_called_once()
            call_kwargs = mock_processor.base_passthrough_process_llm_request.call_args.kwargs

            # For regular models, model should be just the model ID
            assert call_kwargs["model"] == "anthropic.claude-3-sonnet-20240229-v1:0"
            assert result == "success"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, is_streaming",
        [
            ("converse-stream", True),
            ("invoke-with-response-stream", True),
            ("converse", False),
            ("invoke", False),
        ],
    )
    async def test_bedrock_direct_actions_classify_guardrail_stream_scope(
        self, action: str, is_streaming: bool
    ) -> None:
        mock_request: Final = Mock()
        mock_request.method = "POST"
        mock_request.headers = {}
        mock_processor: Final = Mock()
        mock_processor.base_passthrough_process_llm_request = AsyncMock(return_value="success")
        request_body: Final = {"messages": [{"role": "user", "content": "test"}]}

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._read_request_body",
                return_value=request_body,
            ),
            patch(
                "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing",
                return_value=mock_processor,
            ) as processor_constructor,
        ):
            result: Final = await bedrock_llm_proxy_route(
                endpoint=f"model/test-model/{action}",
                request=mock_request,
                fastapi_response=Mock(),
                user_api_key_dict=Mock(),
            )

        assert result == "success"
        processing_data: Final = processor_constructor.call_args.kwargs["data"]
        _assert_bedrock_processing_data_classification(processing_data, is_streaming)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, is_streaming",
        [
            ("converse-stream", True),
            ("invoke-with-response-stream", True),
            ("converse", False),
            ("invoke", False),
        ],
    )
    async def test_bedrock_router_actions_classify_guardrail_stream_scope(
        self, action: str, is_streaming: bool
    ) -> None:
        mock_request: Final = Mock()
        mock_request.method = "POST"
        mock_request.headers = {}
        mock_processor: Final = Mock()
        mock_processor.base_passthrough_process_llm_request = AsyncMock(return_value="success")
        request_body: Final = {"messages": [{"role": "user", "content": "test"}]}

        with patch(
            "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing",
            return_value=mock_processor,
        ) as processor_constructor:
            result: Final = await handle_bedrock_passthrough_router_model(
                model="test-model",
                endpoint=f"model/test-model/{action}",
                request=mock_request,
                request_body=request_body,
                llm_router=Mock(),
                user_api_key_dict=Mock(),
                proxy_logging_obj=Mock(),
                general_settings={},
                proxy_config=None,
                select_data_generator=None,
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                version=None,
            )

        assert result == "success"
        processing_data: Final = processor_constructor.call_args.kwargs["data"]
        _assert_bedrock_processing_data_classification(processing_data, is_streaming)

    @BEDROCK_PROXY_ROUTES
    def test_invoke_signs_the_caller_x_pass_header_and_sends_no_caller_credential(
        self, monkeypatch: pytest.MonkeyPatch, httpx_transport: None, path_model: str, uses_router: bool
    ) -> None:
        caller_cookie: Final = "proxy_session=caller-secret"

        sent, _ = _bedrock_invoke_through_proxy(
            monkeypatch,
            path_model,
            uses_router,
            {
                "x-pass-X-Amzn-Bedrock-Service-Tier": "priority",
                "Authorization": f"Bearer {BEDROCK_PROXY_CALLER_BEARER}",
                "Cookie": caller_cookie,
            },
        )

        signed_headers: Final = sent.headers["authorization"].split("SignedHeaders=")[1].split(",")[0].split(";")
        assert sent.headers["x-amzn-bedrock-service-tier"] == "priority"
        assert "x-amzn-bedrock-service-tier" in signed_headers
        assert [name for name in sent.headers if name.startswith("x-pass-") or name == "cookie"] == []
        assert [
            value for value in sent.headers.values() if BEDROCK_PROXY_CALLER_BEARER in value or caller_cookie in value
        ] == []

    @BEDROCK_PROXY_ROUTES
    def test_invoke_sends_a_utf8_x_pass_header_upstream_byte_for_byte(
        self, monkeypatch: pytest.MonkeyPatch, httpx_transport: None, path_model: str, uses_router: bool
    ) -> None:
        sent, _ = _bedrock_invoke_through_proxy(
            monkeypatch, path_model, uses_router, {"x-pass-X-Label": "café ☕".encode()}
        )

        assert (b"x-label", "café ☕".encode()) in {(name.lower(), value) for name, value in sent.headers.raw}

    @BEDROCK_PROXY_ROUTES
    @pytest.mark.parametrize("caller_trace", [None, "DISABLED", "enabled"])
    def test_invoke_sends_the_caller_guardrail_trace_exactly_as_sent(
        self,
        monkeypatch: pytest.MonkeyPatch,
        httpx_transport: None,
        path_model: str,
        uses_router: bool,
        caller_trace: str | None,
    ) -> None:
        trace_header: Final = {} if caller_trace is None else {"x-pass-X-Amzn-Bedrock-Trace": caller_trace}

        sent, _ = _bedrock_invoke_through_proxy(
            monkeypatch,
            path_model,
            uses_router,
            {
                "x-pass-X-Amzn-Bedrock-GuardrailIdentifier": "caller-guardrail",
                "x-pass-X-Amzn-Bedrock-GuardrailVersion": "9",
                **trace_header,
            },
        )

        assert (
            sent.headers["x-amzn-bedrock-guardrailidentifier"],
            sent.headers["x-amzn-bedrock-guardrailversion"],
            sent.headers.get("x-amzn-bedrock-trace"),
        ) == ("caller-guardrail", "9", caller_trace)

    @BEDROCK_PROXY_ROUTES
    def test_invoke_keeps_protected_x_pass_values_from_bedrock_guardrails_and_the_logged_body(
        self, monkeypatch: pytest.MonkeyPatch, httpx_transport: None, path_model: str, uses_router: bool
    ) -> None:
        protected_values: Final = (
            "Bearer upstream-secret",
            "upstream-api-key",
            "forged-session-token",
            "session=upstream-cookie",
            "Basic upstream-proxy-secret",
        )

        sent, guardrail_data = _bedrock_invoke_through_proxy(
            monkeypatch,
            path_model,
            uses_router,
            {
                "x-pass-authorization": protected_values[0],
                "x-pass-x-api-key": protected_values[1],
                "x-pass-X-Amz-Security-Token": protected_values[2],
                "x-pass-cookie": protected_values[3],
                "x-pass-proxy-authorization": protected_values[4],
                "x-pass-X-Amzn-Bedrock-GuardrailIdentifier": "caller-guardrail",
            },
        )

        logged_body: Final = json.dumps(guardrail_data["proxy_server_request"]["body"], default=str)
        assert sent.headers["x-amzn-bedrock-guardrailidentifier"] == "caller-guardrail"
        assert guardrail_data["request_headers"] == {"x-pass-x-amzn-bedrock-guardrailidentifier": "caller-guardrail"}
        assert [value for value in protected_values if value in str(sent.headers.raw) or value in logged_body] == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_id", "action"),
        [
            ("my-converse-stream-model", "converse"),
            ("my-invoke-with-response-stream-model", "invoke"),
        ],
    )
    async def test_bedrock_direct_model_id_does_not_imply_streaming(self, model_id: str, action: str) -> None:
        mock_request: Final = Mock()
        mock_request.method = "POST"
        mock_request.headers = {}
        mock_processor: Final = Mock()
        mock_processor.base_passthrough_process_llm_request = AsyncMock(return_value="success")
        request_body: Final = {"messages": [{"role": "user", "content": "test"}]}

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._read_request_body",
                return_value=request_body,
            ),
            patch(
                "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing",
                return_value=mock_processor,
            ) as processor_constructor,
        ):
            result: Final = await bedrock_llm_proxy_route(
                endpoint=f"/model/{model_id}/{action}",
                request=mock_request,
                fastapi_response=Mock(),
                user_api_key_dict=Mock(),
            )

        assert result == "success"
        processing_data: Final = processor_constructor.call_args.kwargs["data"]
        _assert_bedrock_processing_data_classification(processing_data, is_streaming=False)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_id", "action"),
        [
            ("my-converse-stream-model", "converse"),
            ("my-invoke-with-response-stream-model", "invoke"),
        ],
    )
    async def test_bedrock_router_model_id_does_not_imply_streaming(self, model_id: str, action: str) -> None:
        mock_request: Final = Mock()
        mock_request.method = "POST"
        mock_request.headers = {}
        mock_processor: Final = Mock()
        mock_processor.base_passthrough_process_llm_request = AsyncMock(return_value="success")
        request_body: Final = {"messages": [{"role": "user", "content": "test"}]}

        with patch(
            "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing",
            return_value=mock_processor,
        ) as processor_constructor:
            result: Final = await handle_bedrock_passthrough_router_model(
                model=model_id,
                endpoint=f"/model/{model_id}/{action}",
                request=mock_request,
                request_body=request_body,
                llm_router=Mock(),
                user_api_key_dict=Mock(),
                proxy_logging_obj=Mock(),
                general_settings={},
                proxy_config=None,
                select_data_generator=None,
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                version=None,
            )

        assert result == "success"
        processing_data: Final = processor_constructor.call_args.kwargs["data"]
        _assert_bedrock_processing_data_classification(processing_data, is_streaming=False)

    @pytest.mark.asyncio
    async def test_bedrock_error_handling_returns_actual_error(self):
        """
        Test that when Bedrock API returns an error, it is properly propagated to the user
        instead of being returned as a generic "Internal Server Error".
        """
        from fastapi import HTTPException

        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            handle_bedrock_passthrough_router_model,
        )

        bedrock_error_message = '{"message":"ContentBlock object at messages.0.content.0 must set one of the following keys: text, image, toolUse, toolResult, document, video."}'

        mock_http_error = _bedrock_status_error(400, bedrock_error_message.encode("utf-8"))

        # Create mocks for all required parameters
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.headers = {"content-type": "application/json"}
        mock_request.query_params = {}
        mock_request.url = MagicMock()
        mock_request.url.path = "/bedrock/model/test-model/converse"

        mock_request_body = {"messages": [{"role": "user", "content": [{"textaaa": "Hello"}]}]}

        mock_llm_router = Mock()

        # Mock ProxyBaseLLMRequestProcessing to raise the httpx error
        with patch(
            "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing.base_passthrough_process_llm_request",
            new_callable=AsyncMock,
            side_effect=mock_http_error,
        ):
            mock_user_api_key_dict = Mock()
            mock_user_api_key_dict.api_key = "test-key"
            mock_user_api_key_dict.allowed_model_region = None

            mock_proxy_logging_obj = Mock()
            mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

            endpoint = "model/test-model/converse"
            model = "test-model"

            with pytest.raises(HTTPException) as exc_info:
                await handle_bedrock_passthrough_router_model(
                    model=model,
                    endpoint=endpoint,
                    request=mock_request,
                    request_body=mock_request_body,
                    llm_router=mock_llm_router,
                    user_api_key_dict=mock_user_api_key_dict,
                    proxy_logging_obj=mock_proxy_logging_obj,
                    general_settings={},
                    proxy_config=None,
                    select_data_generator=None,
                    user_model=None,
                    user_temperature=None,
                    user_request_timeout=None,
                    user_max_tokens=None,
                    user_api_base=None,
                    version=None,
                )

            assert exc_info.value.status_code == 400
            assert "ContentBlock object at messages.0.content.0 must set one of the following keys" in str(
                exc_info.value.detail
            )

    @pytest.mark.asyncio
    async def test_bedrock_passthrough_uses_model_specific_credentials(self):
        """
        Test that Bedrock passthrough endpoints use credentials from model configuration
        instead of environment variables when a router model is used.

        This test verifies the fix for the bug where passthrough endpoints were using
        environment variables instead of model-specific credentials from config.yaml.
        """
        from litellm import Router
        from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            handle_bedrock_passthrough_router_model,
        )

        # Model-specific credentials (different from env vars)
        model_access_key = "MODEL_SPECIFIC_ACCESS_KEY"
        model_secret_key = "MODEL_SPECIFIC_SECRET_KEY"
        model_region = "us-west-2"
        model_session_token = "MODEL_SESSION_TOKEN"

        # Environment variables (should NOT be used)
        env_access_key = "ENV_ACCESS_KEY"
        env_secret_key = "ENV_SECRET_KEY"
        env_region = "us-east-1"

        # Set environment variables to different values
        with patch.dict(
            os.environ,
            {
                "AWS_ACCESS_KEY_ID": env_access_key,
                "AWS_SECRET_ACCESS_KEY": env_secret_key,
                "AWS_REGION_NAME": env_region,
            },
        ):
            # Test 1: Verify get_litellm_params extracts AWS credentials from kwargs
            kwargs_with_creds = {
                "aws_access_key_id": model_access_key,
                "aws_secret_access_key": model_secret_key,
                "aws_region_name": model_region,
                "aws_session_token": model_session_token,
                "model": "bedrock/test-model",
            }
            litellm_params = get_litellm_params(**kwargs_with_creds)

            # Verify credentials are extracted
            assert litellm_params.get("aws_access_key_id") == model_access_key
            assert litellm_params.get("aws_secret_access_key") == model_secret_key
            assert litellm_params.get("aws_region_name") == model_region
            assert litellm_params.get("aws_session_token") == model_session_token

            # Test 2: Verify router passes model credentials to passthrough
            router = Router(
                model_list=[
                    {
                        "model_name": "claude-opus-4-1",
                        "litellm_params": {
                            "model": "bedrock/us.anthropic.claude-opus-4-20250514-v1:0",
                            "aws_access_key_id": model_access_key,
                            "aws_secret_access_key": model_secret_key,
                            "aws_region_name": model_region,
                            "aws_session_token": model_session_token,
                            "custom_llm_provider": "bedrock",
                        },
                    }
                ]
            )

            # Verify router has model-specific credentials
            deployments = router.get_model_list(model_name="claude-opus-4-1")
            assert len(deployments) > 0
            deployment = deployments[0]
            deployment_litellm_params = deployment.get("litellm_params", {})

            # Verify model-specific credentials are in the deployment
            assert deployment_litellm_params.get("aws_access_key_id") == model_access_key
            assert deployment_litellm_params.get("aws_secret_access_key") == model_secret_key
            assert deployment_litellm_params.get("aws_region_name") == model_region
            assert deployment_litellm_params.get("aws_session_token") == model_session_token

            # Verify environment variables are NOT in the deployment
            assert deployment_litellm_params.get("aws_access_key_id") != env_access_key
            assert deployment_litellm_params.get("aws_secret_access_key") != env_secret_key
            assert deployment_litellm_params.get("aws_region_name") != env_region

            # Test 3: Verify credentials are passed through the passthrough route
            # Mock the passthrough route to capture what credentials are used
            captured_kwargs = {}

            async def mock_llm_passthrough_route(**kwargs):
                captured_kwargs.update(kwargs)
                mock_response = MagicMock()
                mock_response.status_code = 200
                mock_response.aread = AsyncMock(return_value=b'{"content": [{"text": "Hello"}]}')
                return mock_response

            mock_request = MagicMock(spec=Request)
            mock_request.method = "POST"
            mock_request.headers = {"content-type": "application/json"}
            mock_request.query_params = {}
            mock_request.url = MagicMock()
            mock_request.url.path = "/bedrock/model/claude-opus-4-1/converse"

            mock_request_body = {"messages": [{"role": "user", "content": [{"text": "Hello"}]}]}

            mock_user_api_key_dict = Mock()
            mock_user_api_key_dict.api_key = "test-key"
            mock_proxy_logging_obj = Mock()
            mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

            with (
                patch(
                    "litellm.passthrough.main.llm_passthrough_route",
                    new_callable=AsyncMock,
                    side_effect=mock_llm_passthrough_route,
                ),
                patch(
                    "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing.base_passthrough_process_llm_request",
                    new_callable=AsyncMock,
                ) as mock_process,
            ):
                # Setup mock response
                mock_response = MagicMock()
                mock_response.status_code = 200
                mock_response.aread = AsyncMock(return_value=b'{"content": [{"text": "Hello"}]}')
                mock_process.return_value = mock_response

                # Call the handler
                await handle_bedrock_passthrough_router_model(
                    model="claude-opus-4-1",
                    endpoint="model/claude-opus-4-1/converse",
                    request=mock_request,
                    request_body=mock_request_body,
                    llm_router=router,
                    user_api_key_dict=mock_user_api_key_dict,
                    proxy_logging_obj=mock_proxy_logging_obj,
                    general_settings={},
                    proxy_config=None,
                    select_data_generator=None,
                    user_model=None,
                    user_temperature=None,
                    user_request_timeout=None,
                    user_max_tokens=None,
                    user_api_base=None,
                    version=None,
                )

                # Verify that the router was called (which means credentials flow through)
                # The key verification is that get_litellm_params extracts the credentials
                # and they're available in the router's deployment
                assert mock_process.called

    @pytest.mark.asyncio
    async def test_key_guardrail_blocks_bedrock_converse_passthrough(self):
        """
        Regression: key/team guardrails must fire for /bedrock/model/.../converse requests.
        Before the fix, CallTypes.allm_passthrough_route was not in the guardrail
        translation registry, so UnifiedLLMGuardrails silently skipped all guardrails.
        """
        from fastapi import HTTPException

        from litellm.integrations.custom_guardrail import CustomGuardrail
        from litellm.llms.pass_through.guardrail_translation import (
            guardrail_translation_mappings,
        )
        from litellm.types.utils import CallTypes, GenericGuardrailAPIInputs

        assert CallTypes.allm_passthrough_route in guardrail_translation_mappings, (
            "allm_passthrough_route missing from guardrail_translation_mappings; "
            "this is the regression that lets guardrails bypass bedrock passthrough"
        )

        class _BlockingGuardrail(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict,
                input_type: str,
                logging_obj=None,
            ) -> GenericGuardrailAPIInputs:
                raise HTTPException(status_code=400, detail="Blocked by guardrail")

        handler_cls = guardrail_translation_mappings[CallTypes.allm_passthrough_route]
        handler = handler_cls()

        guardrail = _BlockingGuardrail(guardrail_name="block-all")

        data = {
            "custom_llm_provider": "bedrock",
            "endpoint": "model/anthropic.claude-3-sonnet-20240229-v1:0/converse",
            "model": "anthropic.claude-3-sonnet-20240229-v1:0",
            "data": {
                "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
            },
        }

        with pytest.raises(HTTPException) as exc_info:
            await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert exc_info.value.status_code == 400
        assert "Blocked by guardrail" in str(exc_info.value.detail)


class _RequestDataCaptureGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="request-data-capture", default_on=True, event_hook="pre_call")
        self.data: dict[str, object] = {}

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> dict[str, object]:
        self.data = data
        return data


def _bedrock_invoke_through_proxy(
    monkeypatch: pytest.MonkeyPatch, path_model: str, uses_router: bool, headers: Mapping[str, str | bytes]
) -> tuple[httpx.Request, dict[str, object]]:
    from litellm.proxy import proxy_server

    for ambient in (*TestBedrockAgentRuntimePassthroughVirtualKeyLeak.AMBIENT_AWS_ENV, "AWS_BEDROCK_RUNTIME_ENDPOINT"):
        monkeypatch.delenv(ambient, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATESTACCESSKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    router: Final = (
        litellm.Router(
            model_list=[
                {
                    "model_name": "bedrock-sonnet",
                    "litellm_params": {"model": f"bedrock/{BEDROCK_PROXY_MODEL}", "aws_region_name": "us-east-1"},
                }
            ]
        )
        if uses_router
        else None
    )
    guardrail: Final = _RequestDataCaptureGuardrail()
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setitem(
        proxy_server.app.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key=BEDROCK_PROXY_CALLER_BEARER),
    )

    with respx.mock(assert_all_called=True) as upstream:
        invoke: Final = upstream.post(
            f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{BEDROCK_PROXY_MODEL}/invoke"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "msg_bedrock",
                    "type": "message",
                    "role": "assistant",
                    "model": BEDROCK_PROXY_MODEL,
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 5, "output_tokens": 1},
                },
            )
        )
        response: Final = TestClient(proxy_server.app).post(
            f"/bedrock/model/{path_model}/invoke",
            json={
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers=dict(headers),
        )

    assert response.status_code == 200, response.text
    return invoke.calls.last.request, guardrail.data


_THROTTLE_TYPE: Final = "ThrottlingException:http://internal.amazon.com/coral/com.amazon.bedrock/"
_THROTTLE_BODY: Final = b'{"message":"Too many requests, please wait before trying again."}'


def _status_error(
    status_code: int,
    content: bytes,
    headers: Mapping[str, str],
    url: str,
    raise_for_status: Callable[[httpx.Response], None],
) -> httpx.HTTPStatusError:
    request: Final = httpx.Request("POST", url)
    response: Final = httpx.Response(status_code, headers=dict(headers), content=content, request=request)
    with pytest.raises(httpx.HTTPStatusError) as raised:
        raise_for_status(response)
    return raised.value


def _bedrock_status_error(
    status_code: int,
    content: bytes,
    headers: Mapping[str, str] = MappingProxyType({}),
    url: str = "https://bedrock-runtime.us-east-1.amazonaws.com/model/m/converse",
) -> httpx.HTTPStatusError:
    """An error Bedrock answered the passthrough request with."""
    return _status_error(status_code, content, headers, url, raise_for_provider_status)


def _guardrail_service_status_error(
    status_code: int, content: bytes, headers: Mapping[str, str]
) -> httpx.HTTPStatusError:
    """An error a guardrail service's own HTTP call raised, from a URL shaped like a Bedrock model call."""
    return _status_error(
        status_code,
        content,
        headers,
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/m/converse",
        httpx.Response.raise_for_status,
    )


def _guardrail_detail(message: str) -> dict[str, str]:
    return {"error": message, "guardrail_name": "block-demo"}


class _ReplacesFailures(CustomLogger):
    def __init__(self, replacement: HTTPException) -> None:
        super().__init__()
        self.replacement: Final = replacement

    async def async_post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException | None:
        return self.replacement


class TestBedrockPassthroughAwsErrors:
    """A guardrail block or an error Bedrock returned reaches an AWS SDK caller with its code and message."""

    @staticmethod
    async def _answer(error: Exception) -> Response:
        return await bedrock_passthrough_error_response(
            ProxyBaseLLMRequestProcessing(data={}),
            error,
            UserAPIKeyAuth(api_key="test-key"),
            ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        )

    @pytest.mark.asyncio
    async def test_bedrock_error_reaches_the_caller_with_bedrocks_status_header_and_body(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "callbacks", [])
        error: Final = _bedrock_status_error(
            429,
            _THROTTLE_BODY,
            {
                "x-amzn-errortype": _THROTTLE_TYPE,
                "x-amzn-requestid": "req-1",
                "content-type": "application/x-amz-json-1.1",
            },
        )

        response: Final = await self._answer(error)

        assert response.status_code == 429
        assert response.body == _THROTTLE_BODY
        assert response.headers["x-amzn-errortype"] == _THROTTLE_TYPE
        assert response.headers["content-type"] == "application/x-amz-json-1.1"
        assert response.headers["llm_provider-x-amzn-requestid"] == "req-1"

    @pytest.mark.asyncio
    async def test_bedrock_signature_error_reaches_the_caller_without_the_proxys_signing_details(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "callbacks", [])
        session_token: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
        canonical_string: Final = (
            "POST\n/model/m/converse\n\nhost:bedrock-runtime.us-east-1.amazonaws.com\n"
            f"x-amz-security-token:{session_token}\n\nhost;x-amz-security-token\n{hashlib.sha256(b'{}').hexdigest()}"
        )
        string_to_sign: Final = (
            "AWS4-HMAC-SHA256\n20261222T072030Z\n20261222/us-east-1/bedrock/aws4_request\n"
            f"{hashlib.sha256(canonical_string.encode()).hexdigest()}"
        )
        error: Final = _bedrock_status_error(
            403,
            json.dumps(
                {
                    "message": "The request signature we calculated does not match the signature you provided."
                    f"\n\nThe Canonical String for this request should have been\n'{canonical_string}'"
                    f"\n\nThe String-to-Sign should have been\n'{string_to_sign}'\n"
                }
            ).encode(),
            {
                "x-amzn-errortype": "InvalidSignatureException:"
                "http://internal.amazon.com/coral/com.amazon.coral.service/"
            },
        )

        response: Final = await self._answer(error)

        assert response.status_code == 403
        assert response.headers["x-amzn-errortype"].startswith("InvalidSignatureException")
        message: Final = json.loads(response.body)["message"]
        assert message.startswith("The request signature we calculated does not match")
        assert "should have been\nREDACTED" in message
        assert not [detail for detail in (session_token, canonical_string, string_to_sign) if detail in message]

    @pytest.mark.asyncio
    async def test_arn_model_error_reaches_the_caller_as_bedrock_sent_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "callbacks", [])
        error: Final = _bedrock_status_error(
            429,
            _THROTTLE_BODY,
            {"x-amzn-errortype": _THROTTLE_TYPE},
            url="https://bedrock-runtime.us-east-1.amazonaws.com/model/"
            "arn%3Aaws%3Abedrock%3Aus-east-1%3A123%3Aapplication-inference-profile%2Fabc123/converse-stream?trace=a/b",
        )

        response: Final = await self._answer(error)

        assert (response.status_code, response.body) == (429, _THROTTLE_BODY)
        assert response.headers["x-amzn-errortype"] == _THROTTLE_TYPE

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("error", "status_code", "body"),
        (
            pytest.param(
                _bedrock_status_error(502, b"<html>bad gateway</html>"),
                502,
                "<html>bad gateway</html>",
                id="bedrock-without-error-type",
            ),
            pytest.param(
                _guardrail_service_status_error(429, _THROTTLE_BODY, {"x-amzn-errortype": _THROTTLE_TYPE}),
                429,
                _THROTTLE_BODY.decode(),
                id="guardrail-service-with-error-type",
            ),
        ),
    )
    async def test_http_error_bedrock_did_not_answer_with_an_aws_error_type_keeps_the_litellm_error(
        self, monkeypatch: pytest.MonkeyPatch, error: httpx.HTTPStatusError, status_code: int, body: str
    ) -> None:
        monkeypatch.setattr(litellm, "callbacks", [])

        with pytest.raises(HTTPException) as exc_info:
            await self._answer(error)

        assert exc_info.value.status_code == status_code
        assert exc_info.value.detail == {"error": body}
        assert "x-amzn-errortype" not in (exc_info.value.headers or {})

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("error", "replacement", "code"),
        (
            pytest.param(
                _bedrock_status_error(429, _THROTTLE_BODY, {"x-amzn-errortype": _THROTTLE_TYPE}),
                HTTPException(status_code=503, detail={"error": "rewritten by a callback"}),
                "503",
                id="bedrock-error",
            ),
            pytest.param(
                HTTPException(status_code=400, detail=_guardrail_detail("Violated guardrail policy")),
                HTTPException(status_code=429, detail={"error": "rewritten by a callback"}),
                "429",
                id="guardrail-block",
            ),
        ),
    )
    async def test_error_replaced_by_a_failure_hook_keeps_the_replacement(
        self, monkeypatch: pytest.MonkeyPatch, error: Exception, replacement: HTTPException, code: str
    ) -> None:
        monkeypatch.setattr(litellm, "callbacks", [_ReplacesFailures(replacement)])

        with pytest.raises(ProxyException) as exc_info:
            await self._answer(error)

        assert (exc_info.value.message, exc_info.value.code) == ("rewritten by a callback", code)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("error", "message", "status_code"),
        (
            pytest.param(
                GuardrailRaisedException(
                    guardrail_name="block-demo",
                    message="synthetic policy says no",
                    should_wrap_with_default_message=False,
                    blocked_content=True,
                ),
                "synthetic policy says no",
                "400",
                id="guardrail-raised",
            ),
            pytest.param(
                HTTPException(status_code=400, detail=_guardrail_detail("Violated guardrail policy")),
                "Violated guardrail policy",
                "400",
                id="guardrail-http-400",
            ),
            pytest.param(
                HTTPException(status_code=403, detail=_guardrail_detail("blocked by policy")),
                "blocked by policy",
                "403",
                id="guardrail-http-403",
            ),
            pytest.param(
                BlockedPiiEntityError(entity_type="EMAIL_ADDRESS", guardrail_name="pii"),
                "Blocked entity detected: EMAIL_ADDRESS by Guardrail: pii. This entity is not allowed to be used in this request.",
                "400",
                id="blocked-pii",
            ),
        ),
    )
    async def test_guardrail_block_is_raised_with_its_aws_error_type(
        self, monkeypatch: pytest.MonkeyPatch, error: Exception, message: str, status_code: str
    ) -> None:
        monkeypatch.setattr(litellm, "callbacks", [])

        with pytest.raises(AwsErrorTypeProxyException) as exc_info:
            await self._answer(error)

        assert exc_info.value.aws_error_type == "ValidationException"
        assert (exc_info.value.error.message, exc_info.value.error.code) == (message, status_code)

    @pytest.mark.asyncio
    async def test_bedrock_request_check_is_raised_with_the_aws_error_type_it_carries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "callbacks", [])
        error: Final = BedrockError(
            status_code=400,
            message="requestMetadata can contain a maximum of 16 items",
            headers={"x-amzn-errortype": "ValidationException"},
        )

        with pytest.raises(AwsErrorTypeProxyException) as exc_info:
            await self._answer(error)

        assert exc_info.value.aws_error_type == "ValidationException"
        assert "requestMetadata can contain a maximum of 16 items" in exc_info.value.error.message
        assert exc_info.value.error.code == "400"

    @pytest.mark.asyncio
    async def test_bedrock_error_without_an_aws_error_type_keeps_the_proxy_shape(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "callbacks", [])

        with pytest.raises(ProxyException) as exc_info:
            await self._answer(BedrockError(status_code=400, message="bad request"))

        assert exc_info.value.code == "400"

    @pytest.mark.asyncio
    async def test_error_with_a_non_ascii_header_value_keeps_the_proxy_shape(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "callbacks", [])
        error: Final = HTTPException(status_code=403, detail="model not allowed", headers={"x-model-group": "modèle"})

        with pytest.raises(ProxyException) as exc_info:
            await self._answer(error)

        assert (exc_info.value.code, exc_info.value.headers.get("x-model-group")) == ("403", "modèle")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("error", "message", "code"),
        (
            pytest.param(
                HTTPException(status_code=400, detail={"error": "model not found"}),
                "model not found",
                "400",
                id="request-check-400",
            ),
            pytest.param(
                HTTPException(status_code=403, detail="cache control not allowed"),
                "cache control not allowed",
                "403",
                id="request-check-403",
            ),
            pytest.param(
                HTTPException(status_code=429, detail=_guardrail_detail("vendor rate limited")),
                "vendor rate limited",
                "429",
                id="429",
            ),
            pytest.param(
                GuardrailRaisedException(
                    guardrail_name="fail-closed",
                    message="guardrail vendor unreachable",
                    should_wrap_with_default_message=False,
                ),
                "guardrail vendor unreachable",
                "400",
                id="guardrail-vendor-unreachable-400",
            ),
            pytest.param(
                GuardrailRaisedException(
                    guardrail_name="fail-closed",
                    message="guardrail vendor unreachable",
                    should_wrap_with_default_message=False,
                    status_code=503,
                ),
                "guardrail vendor unreachable",
                "503",
                id="guardrail-vendor-unreachable-503",
            ),
            pytest.param(
                ModifyResponseException(message="replaced", model="bedrock-model", request_data={}),
                "replaced",
                "500",
                id="modify-response",
            ),
        ),
    )
    async def test_errors_that_are_not_guardrail_blocks_keep_the_litellm_error(
        self, monkeypatch: pytest.MonkeyPatch, error: Exception, message: str, code: str
    ) -> None:
        monkeypatch.setattr(litellm, "callbacks", [])

        with pytest.raises(ProxyException) as exc_info:
            await self._answer(error)

        assert type(exc_info.value) is ProxyException
        assert (exc_info.value.message, exc_info.value.code) == (message, code)


class TestBedrockAgentRuntimePassthroughToggle:
    AGENT_RUNTIME_ENDPOINT: Final = "knowledgebases/KB1234567/retrieve"
    MODEL_ENDPOINT: Final = "model/us.anthropic.claude-sonnet-4-5-20250929-v1:0/converse"
    DISABLED: Final = MappingProxyType({"disable_bedrock_agent_runtime_passthrough": True})

    @staticmethod
    def _mock_request() -> Mock:
        request: Final = Mock()
        request.method = "POST"
        request.state = SimpleNamespace()
        request.json = AsyncMock(return_value={"retrievalQuery": {"text": "hi"}})
        return request

    @contextlib.contextmanager
    def _patched_dispatch(self, general_settings: Mapping[str, object], credentials: object | None = None):
        from botocore.credentials import Credentials

        bedrock_llm: Final = Mock()
        bedrock_llm.get_credentials = Mock(return_value=credentials or Credentials("ak", "sk"))
        forwarder: Final = AsyncMock(return_value="forwarded")

        with (
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_secret_str",
                return_value="us-east-1",
            ),
            patch("litellm.llms.bedrock.passthrough.transformation.BedrockAgentRuntimeAWS", return_value=bedrock_llm),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_request_copy",
                Mock(),
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
                return_value=forwarder,
            ) as create_route,
        ):
            yield create_route, forwarder

    @pytest.mark.asyncio
    async def test_agent_runtime_dispatch_allowed_by_default(self):
        with self._patched_dispatch(MappingProxyType({})) as (create_route, forwarder):
            result: Final = await bedrock_proxy_route(
                endpoint=self.AGENT_RUNTIME_ENDPOINT,
                request=self._mock_request(),
                fastapi_response=Mock(),
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert result == "forwarded"
        forwarder.assert_awaited_once()
        assert "bedrock-agent-runtime.us-east-1.amazonaws.com" in create_route.call_args.kwargs["target"]

    @pytest.mark.asyncio
    async def test_agent_runtime_dispatch_signs_off_the_event_loop(self, monkeypatch):
        """Regression for issue #40165: the agent-runtime pass-through signed on the loop, so botocore's
        blocking credential refresh inside SigV4 stalled every other request on the worker."""
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        probe: Final = EventLoopProbe()
        release: Final = asyncio.create_task(probe.release_refresh_from_the_loop())

        with self._patched_dispatch(MappingProxyType({}), credentials=probe.credentials()) as (create_route, forwarder):
            result: Final = await bedrock_proxy_route(
                endpoint=self.AGENT_RUNTIME_ENDPOINT,
                request=self._mock_request(),
                fastapi_response=Mock(),
                user_api_key_dict=UserAPIKeyAuth(),
            )
        await release

        assert result == "forwarded"
        assert create_route.call_args.kwargs["custom_headers"]["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert probe.served_during_refresh is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", (True, "true", "True"))
    async def test_agent_runtime_dispatch_rejected_when_disabled(self, value: bool | str):
        settings: Final = MappingProxyType({"disable_bedrock_agent_runtime_passthrough": value})

        with self._patched_dispatch(settings) as (create_route, forwarder):
            with pytest.raises(HTTPException) as exc_info:
                await bedrock_proxy_route(
                    endpoint=self.AGENT_RUNTIME_ENDPOINT,
                    request=self._mock_request(),
                    fastapi_response=Mock(),
                    user_api_key_dict=UserAPIKeyAuth(),
                )

        assert exc_info.value.status_code == 403
        assert "bedrock-agent-runtime pass-through is disabled" in str(exc_info.value.detail)
        create_route.assert_not_called()
        forwarder.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_model_invoke_still_routed_when_agent_runtime_disabled(self):
        with (
            patch("litellm.proxy.proxy_server.general_settings", self.DISABLED),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_secret_str",
                return_value="us-east-1",
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_request_copy",
                Mock(),
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.bedrock_llm_proxy_route",
                new=AsyncMock(return_value="llm-route"),
            ) as llm_route,
        ):
            result: Final = await bedrock_proxy_route(
                endpoint=self.MODEL_ENDPOINT,
                request=self._mock_request(),
                fastapi_response=Mock(),
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert result == "llm-route"
        llm_route.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", (False, "false", None, "", "yes"))
    async def test_agent_runtime_dispatch_allowed_for_non_true_values(self, value: object):
        settings: Final = MappingProxyType({"disable_bedrock_agent_runtime_passthrough": value})

        with self._patched_dispatch(settings) as (create_route, forwarder):
            result: Final = await bedrock_proxy_route(
                endpoint=self.AGENT_RUNTIME_ENDPOINT,
                request=self._mock_request(),
                fastapi_response=Mock(),
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert result == "forwarded"
        create_route.assert_called_once()


class TestBedrockAgentRuntimePassthroughVirtualKeyLeak:
    VKEY: Final = "sk-litellm-victim-key"
    MASTER_KEY: Final = SHARED_MASTER_KEY
    ENDPOINT: Final = "knowledgebases/KB1234567/retrieve"
    AMBIENT_AWS_ENV: Final = (
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_SESSION_TOKEN",
        "AWS_SESSION_NAME",
        "AWS_PROFILE_NAME",
        "AWS_ROLE_NAME",
        "AWS_WEB_IDENTITY_TOKEN",
        "AWS_STS_ENDPOINT",
        "AWS_EXTERNAL_ID",
    )

    async def _upstream_headers(self, monkeypatch, headers: list[tuple[bytes, bytes]]) -> dict:
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import HttpPassThroughEndpointHelpers

        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", self.MASTER_KEY)
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
        for ambient in self.AMBIENT_AWS_ENV:
            monkeypatch.delenv(ambient, raising=False)
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ak")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "sk")
        monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
        caller: Final = UserAPIKeyAuth(api_key=self.VKEY)

        async def receive():
            return {"type": "http.request", "body": b'{"retrievalQuery": {"text": "hi"}}', "more_body": False}

        request: Final = Request(
            {
                "type": "http",
                "method": "POST",
                "path": f"/bedrock/{self.ENDPOINT}",
                "headers": headers,
                "query_string": b"",
            },
            receive=receive,
        )
        captured: dict = {}

        def fake_create_pass_through_route(**kwargs):
            captured.update(kwargs)
            return AsyncMock(return_value={"status": "success"})

        module: Final = "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints"
        with (
            patch(f"{module}.create_request_copy", Mock()),
            patch(f"{module}.create_pass_through_route", side_effect=fake_create_pass_through_route),
        ):
            await bedrock_proxy_route(
                endpoint=self.ENDPOINT,
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=caller,
            )
        return HttpPassThroughEndpointHelpers.forward_headers_from_request(
            request_headers=dict(request.headers),
            headers=dict(captured["custom_headers"] or {}),
            forward_headers=captured.get("_forward_headers", False),
        )

    @staticmethod
    def _blob(upstream: dict) -> str:
        return " ".join(f"{name}:{value}" for name, value in upstream.items())

    @staticmethod
    def _names_matching(upstream: dict, lowercase_name: str) -> list[str]:
        return [name for name in upstream if name.lower() == lowercase_name]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "header_name", ["x-api-key", "x-litellm-api-key", "api-key", "x-goog-api-key", "ocp-apim-subscription-key"]
    )
    async def test_virtual_key_in_a_credential_header_never_reaches_aws(self, monkeypatch, header_name: str):
        upstream: Final = await self._upstream_headers(
            monkeypatch,
            [
                (header_name.encode(), self.VKEY.encode()),
                (b"content-type", b"application/json"),
                (b"x-request-id", b"trace-1"),
            ],
        )

        assert self.VKEY not in self._blob(upstream)
        assert self._names_matching(upstream, header_name) == []
        assert upstream["x-request-id"] == "trace-1", "a benign caller header still reaches AWS"
        assert upstream["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert self._names_matching(upstream, "content-type") == ["Content-Type"], "the signed header is the only one"

    @pytest.mark.asyncio
    async def test_credential_headers_are_dropped_by_name_even_when_they_carry_someone_elses_key(self, monkeypatch):
        other_key: Final = "sk-other-tenant-key"
        upstream: Final = await self._upstream_headers(
            monkeypatch,
            [
                (b"x-api-key", other_key.encode()),
                (b"x-litellm-api-key", other_key.encode()),
                (b"x-request-id", b"trace-3"),
            ],
        )

        assert other_key not in self._blob(upstream)
        assert self._names_matching(upstream, "x-api-key") == []
        assert self._names_matching(upstream, "x-litellm-api-key") == []
        assert upstream["x-request-id"] == "trace-3"

    @pytest.mark.asyncio
    async def test_virtual_key_in_authorization_bearer_is_replaced_by_the_sigv4_signature(self, monkeypatch):
        upstream: Final = await self._upstream_headers(
            monkeypatch,
            [(b"authorization", f"Bearer {self.VKEY}".encode()), (b"content-type", b"application/json")],
        )

        assert self.VKEY not in self._blob(upstream)
        assert self._names_matching(upstream, "authorization") == ["Authorization"]
        assert upstream["Authorization"].startswith("AWS4-HMAC-SHA256")

    @pytest.mark.asyncio
    async def test_authenticated_secrets_in_any_other_header_never_reach_aws(self, monkeypatch):
        upstream: Final = await self._upstream_headers(
            monkeypatch,
            [
                (b"x-api-key", self.VKEY.encode()),
                (b"x-forwarded-key", self.VKEY.encode()),
                (b"x-operator-token", self.MASTER_KEY.encode()),
                (b"x-request-id", b"trace-2"),
            ],
        )

        assert self.VKEY not in self._blob(upstream) and self.MASTER_KEY not in self._blob(upstream)
        assert self._names_matching(upstream, "x-forwarded-key") == []
        assert self._names_matching(upstream, "x-operator-token") == []
        assert upstream["x-request-id"] == "trace-2"


@pytest.mark.asyncio
async def test_bedrock_agent_runtime_region_lookup_leaves_the_event_loop_free(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", SHARED_MASTER_KEY)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    for ambient in TestBedrockAgentRuntimePassthroughVirtualKeyLeak.AMBIENT_AWS_ENV:
        monkeypatch.delenv(ambient, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "sk")
    monkeypatch.setenv("AWS_REGION_NAME", "us-west-2")
    vault: Final = host_in_loop_probing_vault(monkeypatch, "AWS_REGION_NAME")

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b'{"retrievalQuery": {"text": "hi"}}', "more_body": False}

    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/bedrock/knowledgebases/KB1234567/retrieve",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
        },
        receive=receive,
    )
    with respx.mock(assert_all_called=True) as upstream:
        retrieve: Final = upstream.post(
            "https://bedrock-agent-runtime.us-west-2.amazonaws.com/knowledgebases/KB1234567/retrieve"
        ).mock(return_value=httpx.Response(200, json={"retrievalResults": []}))
        _ = await bedrock_proxy_route(
            endpoint="knowledgebases/KB1234567/retrieve",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-litellm-caller"),
        )

    assert vault.read.is_set()
    assert not vault.read_on_loop.is_set()
    assert retrieve.calls.last.request.headers["authorization"].startswith("AWS4-HMAC-SHA256")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "action"),
    [
        ("retrieveAndGenerate/", "bedrock:RetrieveAndGenerate"),
        ("flows/FLOW123456/aliases/ALIAS12345", "bedrock:InvokeFlow"),
        ("generateQuery/", "bedrock:GenerateQuery"),
        ("optimize-prompt/", "bedrock:OptimizePrompt"),
        ("agents/session-1", "bedrock:InvokeInlineAgent"),
    ],
)
async def test_bedrock_agent_runtime_web_identity_session_grants_the_routes_action(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, action: str
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    for ambient in (
        *TestBedrockAgentRuntimePassthroughVirtualKeyLeak.AMBIENT_AWS_ENV,
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
    ):
        monkeypatch.delenv(ambient, raising=False)
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.setenv("AWS_WEB_IDENTITY_TOKEN", "oidc/google/litellm")
    monkeypatch.setenv("AWS_ROLE_NAME", "arn:aws:iam::123456789012:role/litellm-role")
    monkeypatch.setenv("AWS_SESSION_NAME", f"agent-runtime-{endpoint}")
    sts: Final = MagicMock()
    sts.assume_role_with_web_identity.return_value = {
        "Credentials": {
            "AccessKeyId": "k",
            "SecretAccessKey": "s",
            "SessionToken": "t",
            "Expiration": datetime(2099, 1, 1, tzinfo=timezone.utc),
        },
        "PackedPolicySize": 0,
    }
    request: Final = Mock()
    request.method = "POST"
    request.state = SimpleNamespace()
    request.json = AsyncMock(return_value={"input": {"text": "hi"}})
    module: Final = "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints"

    with (
        patch("boto3.client", return_value=sts),
        patch("litellm.llms.bedrock.base_aws_llm.get_secret", return_value="oidc-jwt-token"),
        patch(f"{module}.create_request_copy", Mock()),
        patch(f"{module}.create_pass_through_route", return_value=AsyncMock(return_value="forwarded")),
    ):
        _ = await bedrock_proxy_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-litellm-caller"),
        )

    session_policy: Final = json.loads(sts.assume_role_with_web_identity.call_args.kwargs["Policy"])
    granted: Final = frozenset(
        itertools.chain.from_iterable(statement["Action"] for statement in session_policy["Statement"])
    )
    assert action in granted, f"/bedrock/{endpoint} authorizes against {action}, which its session does not grant"


class TestLLMPassthroughFactoryProxyRoute:
    @pytest.mark.asyncio
    async def test_llm_passthrough_factory_proxy_route_success(self):
        from litellm.types.utils import LlmProviders

        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.json = AsyncMock(return_value={"stream": False})
        mock_fastapi_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with (
            patch("litellm.utils.ProviderConfigManager.get_provider_model_info") as mock_get_provider,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials"
            ) as mock_get_creds,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
        ):
            mock_provider_config = MagicMock()
            mock_provider_config.get_api_base.return_value = "https://example.com/v1"
            mock_provider_config.validate_environment.return_value = {"x-api-key": "dummy"}
            mock_get_provider.return_value = mock_provider_config
            mock_get_creds.return_value = "dummy"

            mock_endpoint_func = AsyncMock(return_value="success")
            mock_create_route.return_value = mock_endpoint_func

            result = await llm_passthrough_factory_proxy_route(
                custom_llm_provider=LlmProviders.VLLM,
                endpoint="/chat/completions",
                request=mock_request,
                fastapi_response=mock_fastapi_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            assert result == "success"
            mock_get_provider.assert_called_once_with(provider=litellm.LlmProviders(LlmProviders.VLLM), model=None)
            mock_get_creds.assert_called_once_with(custom_llm_provider=LlmProviders.VLLM, region_name=None)
            mock_create_route.assert_called_once_with(
                endpoint="/chat/completions",
                target="https://example.com/v1/chat/completions",
                custom_headers={"x-api-key": "dummy"},
                is_streaming_request=False,
            )
            mock_endpoint_func.assert_awaited_once()


class TestVLLMProxyRoute:
    @pytest.mark.asyncio
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
        return_value={"model": "router-model", "stream": False},
    )
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_passthrough_request_using_router_model",
        return_value=True,
    )
    @patch(
        "litellm.proxy.proxy_server.llm_router"
    )  # test-quality-ok: patching litellm internal for unit test isolation
    async def test_vllm_proxy_route_with_router_model(self, mock_llm_router, mock_is_router, mock_get_body):
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.headers = {"content-type": "application/json"}
        mock_request.query_params = {}
        mock_fastapi_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()
        mock_llm_router.allm_passthrough_route = AsyncMock(
            return_value=httpx.Response(200, json={"response": "success"})
        )

        await vllm_proxy_route(
            endpoint="/chat/completions",
            request=mock_request,
            fastapi_response=mock_fastapi_response,
            user_api_key_dict=mock_user_api_key_dict,
        )

        mock_is_router.assert_called_once()
        mock_llm_router.allm_passthrough_route.assert_awaited_once()

    @pytest.mark.asyncio
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
        return_value={"model": "router-model", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
    )
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_passthrough_request_using_router_model",
        return_value=True,
    )
    @patch(
        "litellm.proxy.proxy_server.general_settings", {}
    )  # test-quality-ok: the proxy config surface for always_include_stream_usage
    @patch(
        "litellm.proxy.proxy_server.llm_router"
    )  # test-quality-ok: patching litellm internal for unit test isolation
    async def test_vllm_proxy_route_asks_the_router_model_for_stream_usage_and_hides_it_from_the_client(
        self, mock_llm_router, mock_is_router, mock_get_body
    ):
        chunk = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
        }
        frames = [
            {**chunk, "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}]},
            {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {
                **chunk,
                "choices": [],
                "usage": {"prompt_tokens": 34, "completion_tokens": 4},
                "system_fingerprint": "fp-1",
            },
        ]
        upstream_body = (
            b"".join(b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames) + b"data: [DONE]\n\n"
        )
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.headers = {"content-type": "application/json"}
        mock_request.query_params = {}
        mock_llm_router.resolved_litellm_models = MagicMock(return_value=("hosted_vllm/Qwen/Qwen2.5-0.5B-Instruct",))
        mock_llm_router.allm_passthrough_route = AsyncMock(
            return_value=httpx.Response(200, content=upstream_body, headers={"content-type": "text/event-stream"})
        )

        result = await vllm_proxy_route(
            endpoint="/chat/completions",
            request=mock_request,
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        relayed_body = mock_llm_router.allm_passthrough_route.await_args.kwargs["json"]
        assert relayed_body["stream_options"] == {"include_usage": True}
        assert isinstance(result, StreamingResponse)
        body = b"".join([piece async for piece in result.body_iterator])
        payloads = [
            json.loads(line[len("data: ") :]) for line in body.decode().split("\n\n") if line.startswith("data: {")
        ]
        assert [payload["choices"] for payload in payloads] == [frames[0]["choices"], frames[1]["choices"]]
        assert "usage" not in body.decode()
        assert payloads[1]["system_fingerprint"] == "fp-1"
        assert body.endswith(b"data: [DONE]\n\n")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream_options", [None, {"include_usage": True}])
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_passthrough_request_using_router_model",
        return_value=True,
    )
    @patch(
        "litellm.proxy.proxy_server.general_settings", {}
    )  # test-quality-ok: the proxy config surface for always_include_stream_usage
    @patch(
        "litellm.proxy.proxy_server.llm_router"
    )  # test-quality-ok: patching litellm internal for unit test isolation
    async def test_vllm_proxy_route_closes_the_upstream_stream_when_the_client_disconnects(
        self, mock_llm_router, mock_is_router, stream_options
    ):
        closed = []

        class UpstreamStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"id":"chatcmpl-1","choices":[]}\n\n'
                yield b"data: [DONE]\n\n"

            async def aclose(self) -> None:
                closed.append(True)

        body = {"model": "router-model", "messages": [{"role": "user", "content": "Hi"}], "stream": True}
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.headers = {"content-type": "application/json"}
        mock_request.query_params = {}
        mock_llm_router.resolved_litellm_models = MagicMock(return_value=("hosted_vllm/Qwen/Qwen2.5-0.5B-Instruct",))
        mock_llm_router.allm_passthrough_route = AsyncMock(
            return_value=httpx.Response(200, stream=UpstreamStream(), headers={"content-type": "text/event-stream"})
        )

        with patch(  # test-quality-ok: patching litellm internal for unit test isolation
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
            return_value={**body, **({"stream_options": stream_options} if stream_options else {})},
        ):
            result = await vllm_proxy_route(
                endpoint="/chat/completions",
                request=mock_request,
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
            )
        await anext(result.body_iterator)
        await result.body_iterator.aclose()

        assert closed == [True]

    @pytest.mark.asyncio
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
        return_value={"model": "other-model"},
    )
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_passthrough_request_using_router_model",
        return_value=False,
    )
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.llm_passthrough_factory_proxy_route"
    )
    async def test_vllm_proxy_route_fallback_to_factory(self, mock_factory_route, mock_is_router, mock_get_body):
        mock_request = MagicMock(spec=Request)
        mock_fastapi_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()
        mock_factory_route.return_value = "factory_success"

        result = await vllm_proxy_route(
            endpoint="/chat/completions",
            request=mock_request,
            fastapi_response=mock_fastapi_response,
            user_api_key_dict=mock_user_api_key_dict,
        )

        assert result == "factory_success"
        mock_factory_route.assert_awaited_once()


def _serve_proxy_with_a_vllm_router_model(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "router-model",
                    "litellm_params": {
                        "model": "hosted_vllm/Qwen/Qwen3-0.6B",
                        "api_base": "http://vllm-upstream.test:8090/v1",
                        "api_key": "synthetic",
                    },
                }
            ],
            num_retries=0,
        ),
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setitem(
        proxy_server.app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual")
    )
    return TestClient(proxy_server.app)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status_code", [429, 503])
def test_vllm_router_model_route_relays_the_error_status_the_deployment_answered_with(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, status_code: int, stream: bool
) -> None:
    upstream_body: Final = b'{"error":{"message":"unavailable","type":"service_unavailable"}}'
    client: Final = _serve_proxy_with_a_vllm_router_model(monkeypatch)

    with respx.mock(assert_all_called=True) as upstream:
        upstream.post("http://vllm-upstream.test:8090/v1/chat/completions").mock(
            return_value=httpx.Response(
                status_code, content=upstream_body, headers={"content-type": "application/json", "retry-after": "7"}
            )
        )
        response: Final = client.post(
            "/vllm/chat/completions",
            json={"model": "router-model", "messages": [{"role": "user", "content": "hi"}], "stream": stream},
        )

    assert (response.status_code, response.content) == (status_code, upstream_body)
    assert response.headers["retry-after"] == "7"
    assert response.headers["content-type"] == "application/json"
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == "LiteLLM Proxy" and record.levelname == "WARNING"
    ] == [f"vLLM pass-through relayed status {status_code} from the deployment for chat/completions"]


class _DeploymentHookThatRaises(CustomLogger):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error: Final = error

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        raise self.error


def test_vllm_router_model_route_does_not_relay_an_error_status_the_deployment_did_not_answer_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error: Final = _status_error(
        401,
        b'{"detail":"guardrail service rejected its own credential"}',
        {"content-type": "application/json"},
        "https://guardrail-service.test/v1/scan",
        httpx.Response.raise_for_status,
    )
    client: Final = _serve_proxy_with_a_vllm_router_model(monkeypatch)
    monkeypatch.setattr(litellm, "callbacks", [_DeploymentHookThatRaises(error)])

    with pytest.raises(httpx.HTTPStatusError) as raised:
        client.post(
            "/vllm/chat/completions", json={"model": "router-model", "messages": [{"role": "user", "content": "hi"}]}
        )

    assert raised.value is error


@pytest.mark.parametrize(
    ("vllm_api_base", "request_path"),
    [
        ("http://vllm-upstream.test:8090", "/vllm/v1/chat/completions"),
        ("http://vllm-upstream.test:8090/v1", "/vllm/v1/chat/completions"),
        ("http://vllm-upstream.test:8090/v1", "/vllm/chat/completions"),
    ],
)
def test_vllm_provider_route_reaches_v1_paths_with_its_key_as_a_bearer(
    monkeypatch: pytest.MonkeyPatch, vllm_api_base: str, request_path: str
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("VLLM_API_BASE", vllm_api_base)
    monkeypatch.setenv("VLLM_API_KEY", "sk-vllm-upstream")
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setitem(
        proxy_server.app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual")
    )

    with respx.mock(assert_all_called=True) as upstream:
        route: Final = upstream.post("http://vllm-upstream.test:8090/v1/chat/completions").mock(
            return_value=httpx.Response(200, json={"id": "chatcmpl-1"})
        )
        response: Final = TestClient(proxy_server.app).post(
            request_path,
            json={"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert (response.status_code, response.json()) == (200, {"id": "chatcmpl-1"})
    assert route.calls.last.request.headers["authorization"] == "Bearer sk-vllm-upstream"
    assert route.calls.last.request.headers["x-api-key"] == "sk-vllm-upstream"


def test_vllm_provider_route_with_an_empty_key_sends_no_credential_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("VLLM_API_BASE", "http://vllm-upstream.test:8090")
    monkeypatch.setenv("VLLM_API_KEY", "")
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setitem(
        proxy_server.app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual")
    )

    with respx.mock(assert_all_called=True) as upstream:
        route: Final = upstream.post("http://vllm-upstream.test:8090/v1/chat/completions").mock(
            return_value=httpx.Response(200, json={"id": "chatcmpl-1"})
        )
        response: Final = TestClient(proxy_server.app).post(
            "/vllm/v1/chat/completions",
            json={"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert (response.status_code, response.json()) == (200, {"id": "chatcmpl-1"})
    assert "authorization" not in route.calls.last.request.headers
    assert "x-api-key" not in route.calls.last.request.headers


class TestGigachatProxyRoute:
    @pytest.mark.asyncio
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
        return_value={"model": "router-model", "stream": False},
    )
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_passthrough_request_using_router_model",
        return_value=True,
    )
    @patch(
        "litellm.proxy.proxy_server.llm_router"
    )  # test-quality-ok: patching litellm internal for unit test isolation
    async def test_gigachat_proxy_route_with_router_model(self, mock_llm_router, mock_is_router, mock_get_body):
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.headers = {"content-type": "application/json"}
        mock_request.query_params = {}
        mock_fastapi_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()
        mock_llm_router.allm_passthrough_route = AsyncMock(
            return_value=httpx.Response(200, json={"response": "success"})
        )

        result = await gigachat_proxy_route(
            endpoint="/chat/completions",
            request=mock_request,
            fastapi_response=mock_fastapi_response,
            user_api_key_dict=mock_user_api_key_dict,
        )

        mock_is_router.assert_called_once()
        mock_llm_router.allm_passthrough_route.assert_awaited_once()
        assert isinstance(result, Response)

    @pytest.mark.asyncio
    async def test_gigachat_router_handler_keeps_cached_body_and_payload_metadata_pristine(self):
        """Regression: auth-metadata injection must not leak into the cached parsed body or the upstream payload."""
        from litellm.proxy.common_utils.http_parsing_utils import get_request_body
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            handle_gigachat_passthrough_router_model,
        )

        body = json.dumps(
            {
                "model": "gigachat-router",
                "messages": [{"role": "user", "content": "hi"}],
                "metadata": {"client_tag": "user-supplied"},
            }
        ).encode()
        scope = {
            "type": "http",
            "method": "POST",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "path": "/gigachat/chat/completions",
        }

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        request = Request(scope, receive)
        request_body = await get_request_body(request)

        captured: dict = {}

        class _CapturingProcessor:
            def __init__(self, data: dict):
                captured["data"] = data

            async def base_passthrough_process_llm_request(self, **kwargs):
                return Response(content=b"{}", status_code=200)

        with patch(  # test-quality-ok: patching litellm internal for unit test isolation
            "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing",
            _CapturingProcessor,
        ):
            await handle_gigachat_passthrough_router_model(
                model="gigachat-router",
                endpoint="/chat/completions",
                request=request,
                request_body=request_body,
                fastapi_response=Response(),
                llm_router=MagicMock(),
                user_api_key_dict=UserAPIKeyAuth(user_id="user-1", team_id="team-1"),
                proxy_logging_obj=MagicMock(),
                general_settings={},
                proxy_config=MagicMock(),
                select_data_generator=MagicMock(),
                user_model=None,
                user_temperature=None,
                user_request_timeout=None,
                user_max_tokens=None,
                user_api_base=None,
                version=None,
            )

        data = captured["data"]
        assert data["json"] is request_body
        assert request_body["metadata"] == {"client_tag": "user-supplied"}
        assert data["metadata"]["client_tag"] == "user-supplied"
        assert data["metadata"]["user_api_key_user_id"] == "user-1"
        assert data["metadata"]["user_api_key_team_id"] == "team-1"
        cached_reread = await get_request_body(request)
        assert cached_reread["metadata"] == {"client_tag": "user-supplied"}

    @pytest.mark.asyncio
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
        return_value={"model": "other-model"},
    )
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_passthrough_request_using_router_model",
        return_value=False,
    )
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_streaming_request_fn",
        new_callable=AsyncMock,
        return_value=False,
    )
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.llms.gigachat.authenticator.get_access_token",
        return_value="gigachat-test-token",
    )
    async def test_gigachat_proxy_route_fallback_forwards_to_gigachat_api(
        self,
        mock_get_token,
        mock_is_streaming,
        mock_is_router,
        mock_get_body,
        monkeypatch,
    ):
        monkeypatch.delenv("GIGACHAT_API_BASE", raising=False)
        mock_request = MagicMock(spec=Request)
        mock_fastapi_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        captured_kwargs = {}

        async def fake_endpoint(request, fastapi_response, user_api_key_dict):
            return Response(content=b'{"response": "success"}', status_code=200)

        def fake_create_pass_through_route(**kwargs):
            captured_kwargs.update(kwargs)
            return fake_endpoint

        with patch(  # test-quality-ok: patching litellm internal for unit test isolation
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            side_effect=fake_create_pass_through_route,
        ):
            result = await gigachat_proxy_route(
                endpoint="/chat/completions",
                request=mock_request,
                fastapi_response=mock_fastapi_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

        assert isinstance(result, Response)
        assert result.status_code == 200
        assert captured_kwargs["target"] == "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
        assert captured_kwargs["custom_headers"] == {"Authorization": "Bearer gigachat-test-token"}

    @pytest.mark.asyncio
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
        return_value={},
    )
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_streaming_request_fn",
        new_callable=AsyncMock,
        return_value=False,
    )
    @patch(  # test-quality-ok: patching litellm internal for unit test isolation
        "litellm.llms.gigachat.authenticator.get_access_token",
        return_value="gigachat-test-token",
    )
    async def test_gigachat_proxy_route_models_endpoint_without_model(
        self,
        mock_get_token,
        mock_is_streaming,
        mock_get_body,
        monkeypatch,
    ):
        monkeypatch.delenv("GIGACHAT_API_BASE", raising=False)
        mock_request = MagicMock(spec=Request)
        mock_fastapi_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        captured_kwargs = {}

        async def fake_endpoint(request, fastapi_response, user_api_key_dict):
            return Response(content=b'{"data": []}', status_code=200)

        def fake_create_pass_through_route(**kwargs):
            captured_kwargs.update(kwargs)
            return fake_endpoint

        with patch(  # test-quality-ok: patching litellm internal for unit test isolation
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            side_effect=fake_create_pass_through_route,
        ):
            result = await gigachat_proxy_route(
                endpoint="models",
                request=mock_request,
                fastapi_response=mock_fastapi_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

        assert isinstance(result, Response)
        assert result.status_code == 200
        assert captured_kwargs["target"] == "https://gigachat.devices.sberbank.ru/api/v1/models"
        assert captured_kwargs["custom_headers"] == {"Authorization": "Bearer gigachat-test-token"}

    @pytest.mark.asyncio
    async def test_allm_passthrough_streaming_preserves_upstream_headers(self):
        async def _stream() -> bytes:
            yield b'data: {"id":"1"}\n\n'

        class MockPassthroughStreamingResponse:
            def __init__(self):
                self.status_code = 201
                self.headers = {
                    "content-type": "text/event-stream; charset=utf-8",
                    "x-request-id": "req-123",
                    "x-ratelimit-remaining-requests": "77",
                    "transfer-encoding": "chunked",
                    "content-encoding": "gzip",
                }
                self._iterator = _stream()

            def __aiter__(self):
                return self

            async def __anext__(self):
                return await self._iterator.__anext__()

        processor = ProxyBaseLLMRequestProcessing(
            data={
                "model": "some-provider/model",
                "stream": True,
                "litellm_call_id": "call-123",
                "litellm_logging_obj": MagicMock(litellm_call_id="call-123"),
            }
        )

        mock_request = MagicMock(spec=Request)
        mock_request.headers = {"content-type": "application/json"}
        mock_fastapi_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()
        mock_user_api_key_dict.allowed_model_region = ""
        mock_user_api_key_dict.spend = 0.0
        mock_proxy_logging_obj = MagicMock()
        mock_proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        mock_proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        mock_proxy_logging_obj.post_call_response_headers_hook = AsyncMock(
            return_value={"x-test-callback-header": "callback-value"}
        )

        streaming_response = MockPassthroughStreamingResponse()

        async def _fake_route_request(*args, **kwargs):
            async def _inner():
                return streaming_response

            return _inner()

        with (
            patch.object(
                processor,
                "common_processing_pre_call_logic",
                new=AsyncMock(
                    return_value=(
                        processor.data,
                        processor.data["litellm_logging_obj"],
                    )
                ),
            ),
            patch(  # test-quality-ok: patching litellm internal for unit test isolation
                "litellm.proxy.common_request_processing.route_request",
                new=_fake_route_request,
            ),
            patch(  # test-quality-ok: patching litellm internal for unit test isolation
                "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing.get_custom_headers",
                return_value={"x-litellm-call-id": "call-123"},
            ),
        ):
            result = await processor.base_passthrough_process_llm_request(
                request=mock_request,
                fastapi_response=mock_fastapi_response,
                user_api_key_dict=mock_user_api_key_dict,
                proxy_logging_obj=mock_proxy_logging_obj,
                general_settings={},
                proxy_config=MagicMock(),
                select_data_generator=MagicMock(),
                llm_router=None,
                model="some-provider/model",
                version="test-version",
            )

        assert isinstance(result, StreamingResponse)
        assert result.status_code == 201
        assert result.headers["content-type"] == "text/event-stream; charset=utf-8"
        assert result.headers["x-request-id"] == "req-123"
        assert result.headers["x-ratelimit-remaining-requests"] == "77"
        assert result.headers["x-litellm-call-id"] == "call-123"
        assert result.headers["x-test-callback-header"] == "callback-value"
        assert "transfer-encoding" not in result.headers
        assert "content-encoding" not in result.headers


class TestForwardHeaders:
    """
    Test cases for _forward_headers parameter in passthrough endpoints
    """

    @pytest.mark.asyncio
    async def test_pass_through_request_with_forward_headers_true(self):
        """
        Test that when forward_headers=True, user headers from the main request
        are forwarded to the target endpoint (except content-length and host)
        """
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
            pass_through_request,
        )

        # Create a mock request with custom headers
        mock_request = MagicMock(spec=Request)
        mock_request.state = None  # Prevent MagicMock from returning a truthy _cached_headers
        mock_request.method = "POST"
        mock_request.url = MagicMock()
        mock_request.url.path = "/test/endpoint"

        # User headers that should be forwarded
        user_headers = {
            "x-custom-header": "custom-value",
            "x-api-key": "user-api-key",
            "authorization": "Bearer user-token",
            "user-agent": "test-client/1.0",
            "content-type": "application/json",
            # These should NOT be forwarded
            "content-length": "123",
            "host": "original-host.com",
        }
        mock_request.headers = user_headers
        mock_request.query_params = {}

        # Mock the request body
        mock_request_body = {"test": "data"}

        mock_user_api_key_dict = UserAPIKeyAuth()

        # Custom headers that should be merged with user headers
        custom_headers = {
            "x-litellm-header": "litellm-value",
        }

        target_url = "https://api.example.com/v1/test"

        # Mock the httpx client and response
        mock_httpx_response = MagicMock()
        mock_httpx_response.status_code = 200
        mock_httpx_response.headers = {"content-type": "application/json"}
        mock_httpx_response.aiter_bytes = AsyncMock(return_value=[b'{"result": "success"}'])
        mock_httpx_response.aread = AsyncMock(return_value=b'{"result": "success"}')

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.read_request_body",
                return_value=mock_request_body,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging_obj,
        ):
            # Setup mock httpx client
            mock_client = MagicMock()
            mock_client.build_request = MagicMock(return_value=MagicMock())
            mock_client.send = AsyncMock(return_value=mock_httpx_response)
            mock_client_obj = MagicMock()
            mock_client_obj.client = mock_client
            mock_get_client.return_value = mock_client_obj

            # Setup mock logging object
            mock_logging_obj.pre_call_hook = AsyncMock(return_value=mock_request_body)
            mock_logging_obj.post_call_success_hook = AsyncMock()
            mock_logging_obj.post_call_failure_hook = AsyncMock()
            mock_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

            # Call pass_through_request with forward_headers=True
            result = await pass_through_request(
                request=mock_request,
                target=target_url,
                custom_headers=custom_headers,
                user_api_key_dict=mock_user_api_key_dict,
                forward_headers=True,  # Enable header forwarding
                stream=False,
            )

            # Verify the httpx client was called
            assert mock_client.send.called

            # Get the headers that were sent to the target
            call_args = mock_client.build_request.call_args
            sent_headers = call_args[1]["headers"]

            # Verify user headers were forwarded (except content-length and host)
            assert sent_headers["x-custom-header"] == "custom-value"
            assert sent_headers["x-api-key"] == "user-api-key"
            assert sent_headers["authorization"] == "Bearer user-token"
            assert sent_headers["user-agent"] == "test-client/1.0"
            assert sent_headers["content-type"] == "application/json"

            # Verify custom headers were included
            assert sent_headers["x-litellm-header"] == "litellm-value"

            # Verify content-length and host were NOT forwarded
            assert "content-length" not in sent_headers
            assert "host" not in sent_headers

    @pytest.mark.asyncio
    async def test_pass_through_request_with_forward_headers_false(self):
        """
        Test that when forward_headers=False (default), user headers are NOT forwarded,
        only custom_headers are sent
        """
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
            pass_through_request,
        )

        # Create a mock request with custom headers
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.url = MagicMock()
        mock_request.url.path = "/test/endpoint"

        # User headers that should NOT be forwarded
        user_headers = {
            "x-custom-header": "custom-value",
            "x-api-key": "user-api-key",
            "authorization": "Bearer user-token",
        }
        mock_request.headers = user_headers
        mock_request.query_params = {}

        mock_request_body = {"test": "data"}
        mock_user_api_key_dict = UserAPIKeyAuth()

        # Only these custom headers should be sent
        custom_headers = {
            "x-litellm-header": "litellm-value",
            "authorization": "Bearer litellm-token",
        }

        target_url = "https://api.example.com/v1/test"

        # Mock the httpx client and response
        mock_httpx_response = MagicMock()
        mock_httpx_response.status_code = 200
        mock_httpx_response.headers = {"content-type": "application/json"}
        mock_httpx_response.aiter_bytes = AsyncMock(return_value=[b'{"result": "success"}'])
        mock_httpx_response.aread = AsyncMock(return_value=b'{"result": "success"}')

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.read_request_body",
                return_value=mock_request_body,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging_obj,
        ):
            # Setup mock httpx client
            mock_client = MagicMock()
            mock_client.build_request = MagicMock(return_value=MagicMock())
            mock_client.send = AsyncMock(return_value=mock_httpx_response)
            mock_client_obj = MagicMock()
            mock_client_obj.client = mock_client
            mock_get_client.return_value = mock_client_obj

            # Setup mock logging object
            mock_logging_obj.pre_call_hook = AsyncMock(return_value=mock_request_body)
            mock_logging_obj.post_call_success_hook = AsyncMock()
            mock_logging_obj.post_call_failure_hook = AsyncMock()
            mock_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

            # Call pass_through_request with forward_headers=False (default)
            result = await pass_through_request(
                request=mock_request,
                target=target_url,
                custom_headers=custom_headers,
                user_api_key_dict=mock_user_api_key_dict,
                forward_headers=False,  # Explicitly set to False
                stream=False,
            )

            # Verify the httpx client was called
            assert mock_client.send.called

            # Get the headers that were sent to the target
            call_args = mock_client.build_request.call_args
            sent_headers = call_args[1]["headers"]

            # Verify only custom headers were sent
            assert sent_headers["x-litellm-header"] == "litellm-value"
            assert sent_headers["authorization"] == "Bearer litellm-token"

            # Verify user headers were NOT forwarded
            assert "x-custom-header" not in sent_headers
            assert "x-api-key" not in sent_headers
            # Authorization is present but should be from custom_headers, not user headers
            assert sent_headers["authorization"] == "Bearer litellm-token"

    @pytest.mark.asyncio
    async def test_llm_passthrough_factory_with_forward_headers(self):
        """
        Test that _forward_headers works correctly in llm_passthrough_factory_proxy_route
        which is used in the code snippet provided by the user
        """
        from litellm.types.utils import LlmProviders

        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.url = MagicMock()
        mock_request.url.path = "/openai/chat/completions"

        # User headers to be forwarded
        user_headers = {
            "x-custom-tracking-id": "tracking-123",
            "x-request-id": "req-456",
            "user-agent": "my-app/2.0",
        }
        mock_request.headers = user_headers
        mock_request.json = AsyncMock(return_value={"stream": False})

        mock_fastapi_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        # Mock the httpx response
        mock_httpx_response = MagicMock()
        mock_httpx_response.status_code = 200
        mock_httpx_response.headers = {"content-type": "application/json"}
        mock_httpx_response.aiter_bytes = AsyncMock(return_value=[b'{"result": "success"}'])
        mock_httpx_response.aread = AsyncMock(return_value=b'{"result": "success"}')

        with (
            patch("litellm.utils.ProviderConfigManager.get_provider_model_info") as mock_get_provider,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials"
            ) as mock_get_creds,
            patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.read_request_body",
                return_value={"messages": [{"role": "user", "content": "test"}]},
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client"
            ) as mock_get_client,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging_obj,
        ):
            # Setup provider config
            mock_provider_config = MagicMock()
            mock_provider_config.get_api_base.return_value = "https://api.openai.com/v1"
            mock_provider_config.validate_environment.return_value = {"authorization": "Bearer sk-test"}
            mock_get_provider.return_value = mock_provider_config
            mock_get_creds.return_value = "sk-test"

            # Setup mock httpx client
            mock_client = MagicMock()
            mock_client.request = AsyncMock(return_value=mock_httpx_response)
            mock_client_obj = MagicMock()
            mock_client_obj.client = mock_client
            mock_get_client.return_value = mock_client_obj

            # Setup mock logging object
            mock_logging_obj.pre_call_hook = AsyncMock(return_value={"messages": [{"role": "user", "content": "test"}]})
            mock_logging_obj.post_call_success_hook = AsyncMock()

            # This is the key part - when create_pass_through_route is called with _forward_headers=True
            # it should forward the user headers
            with patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route:
                mock_endpoint_func = AsyncMock(return_value="success")
                mock_create_route.return_value = mock_endpoint_func

                result = await llm_passthrough_factory_proxy_route(
                    custom_llm_provider=LlmProviders.OPENAI,
                    endpoint="/chat/completions",
                    request=mock_request,
                    fastapi_response=mock_fastapi_response,
                    user_api_key_dict=mock_user_api_key_dict,
                )

                # Verify create_pass_through_route was called
                mock_create_route.assert_called_once()

                # Get the call arguments to verify _forward_headers parameter
                call_kwargs = mock_create_route.call_args[1]

                # Note: The current implementation doesn't explicitly pass _forward_headers
                # This test documents the current behavior. If _forward_headers should be
                # configurable in llm_passthrough_factory_proxy_route, it would need to be added


class TestMilvusProxyRoute:
    """
    Test cases for Milvus passthrough endpoint
    """

    @pytest.mark.asyncio
    async def test_milvus_proxy_route_success(self):
        """
        Test successful Milvus proxy route with valid managed vector store index
        """

        collection_name = "dall-e-6"
        vector_store_name = "milvus-store-1"
        vector_store_index = "collection_123"
        api_base = "http://localhost:19530"

        # Mock request
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.headers = {"content-type": "application/json"}
        mock_request.url = MagicMock()
        mock_request.url.path = "/milvus/vectors/search"

        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        # Mock vector store index object
        mock_index_object = MagicMock()
        mock_index_object.litellm_params.vector_store_name = vector_store_name
        mock_index_object.litellm_params.vector_store_index = vector_store_index

        # Mock vector store
        mock_vector_store = {
            "litellm_params": {
                "api_base": api_base,
                "api_key": "test-milvus-key",
            }
        }

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
                return_value={"collectionName": collection_name, "data": [[0.1, 0.2]]},
            ) as mock_get_body,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_vector_stores_config"
            ) as mock_get_config,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_allowed_to_call_vector_store_endpoint"
            ) as mock_is_allowed,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.safe_set_request_parsed_body"
            ) as mock_safe_set,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
            patch.object(litellm, "vector_store_index_registry") as mock_index_registry,
            patch.object(litellm, "vector_store_registry") as mock_vector_registry,
        ):
            # Setup mocks
            mock_provider_config = MagicMock()
            mock_provider_config.get_auth_credentials.return_value = {"headers": {"Authorization": "Bearer test-token"}}
            mock_provider_config.get_complete_url.return_value = api_base
            mock_get_config.return_value = mock_provider_config

            mock_index_registry.is_vector_store_index.return_value = True
            mock_index_registry.get_vector_store_index_by_name.return_value = mock_index_object

            mock_vector_registry.get_litellm_managed_vector_store_from_registry_by_name.return_value = mock_vector_store

            mock_endpoint_func = AsyncMock(return_value={"results": [{"id": 1, "distance": 0.5}]})
            mock_create_route.return_value = mock_endpoint_func

            # Call the route
            result = await milvus_proxy_route(
                endpoint="vectors/search",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify calls
            mock_get_body.assert_called_once()
            mock_index_registry.is_vector_store_index.assert_called_once_with(vector_store_index_name=collection_name)
            mock_is_allowed.assert_called_once()
            mock_safe_set.assert_called_once()

            # Verify collection name was updated to the actual index
            set_body_call_args = mock_safe_set.call_args[0]
            assert set_body_call_args[1]["collectionName"] == vector_store_index

            # Verify create_pass_through_route was called with correct URL
            mock_create_route.assert_called_once()
            create_route_args = mock_create_route.call_args[1]
            assert "vectors/search" in create_route_args["target"]
            assert create_route_args["custom_headers"] == {"Authorization": "Bearer test-token"}

            # Verify endpoint function was called
            mock_endpoint_func.assert_awaited_once()
            assert result == {"results": [{"id": 1, "distance": 0.5}]}

    @pytest.mark.asyncio
    async def test_milvus_proxy_route_missing_collection_name(self):
        """
        Test that missing collection name raises HTTPException
        """
        from fastapi import HTTPException

        mock_request = MagicMock(spec=Request)
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
                return_value={"data": [[0.1, 0.2]]},  # No collectionName
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_vector_stores_config"
            ) as mock_get_config,
        ):
            mock_get_config.return_value = MagicMock()

            with pytest.raises(HTTPException) as exc_info:
                await milvus_proxy_route(
                    endpoint="vectors/search",
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=mock_user_api_key_dict,
                )

            assert exc_info.value.status_code == 400
            assert "Collection name is required" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_milvus_proxy_route_no_provider_config(self):
        """
        Test that missing provider config raises HTTPException
        """
        from fastapi import HTTPException

        mock_request = MagicMock(spec=Request)
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=None,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await milvus_proxy_route(
                    endpoint="vectors/search",
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=mock_user_api_key_dict,
                )

            assert exc_info.value.status_code == 500
            assert "Unable to find Milvus vector store config" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_milvus_proxy_route_no_index_registry(self):
        """
        With no index registry and no DB row, the collection is not a managed index
        """
        from fastapi import HTTPException

        collection_name = "test-collection"

        mock_request = MagicMock(spec=Request)
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
                return_value={"collectionName": collection_name},
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_vector_stores_config"
            ) as mock_get_config,
            patch.object(litellm, "vector_store_index_registry", None),
        ):
            mock_get_config.return_value = MagicMock()

            with pytest.raises(HTTPException) as exc_info:
                await milvus_proxy_route(
                    endpoint="vectors/search",
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=mock_user_api_key_dict,
                )

            assert exc_info.value.status_code == 400
            assert "Collection test-collection is not a litellm managed vector store index" in str(
                exc_info.value.detail
            )

    @pytest.mark.asyncio
    async def test_milvus_proxy_route_not_managed_index(self):
        """
        Test that non-managed vector store index raises HTTPException
        """
        from fastapi import HTTPException

        collection_name = "unmanaged-collection"

        mock_request = MagicMock(spec=Request)
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
                return_value={"collectionName": collection_name},
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_vector_stores_config"
            ) as mock_get_config,
            patch.object(litellm, "vector_store_index_registry") as mock_index_registry,
            patch.object(litellm, "vector_store_registry", MagicMock()),
        ):
            mock_get_config.return_value = MagicMock()
            mock_index_registry.is_vector_store_index.return_value = False

            with pytest.raises(HTTPException) as exc_info:
                await milvus_proxy_route(
                    endpoint="vectors/search",
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=mock_user_api_key_dict,
                )

            assert exc_info.value.status_code == 400
            assert f"Collection {collection_name} is not a litellm managed vector store index" in str(
                exc_info.value.detail
            )

    @pytest.mark.asyncio
    async def test_milvus_proxy_route_vector_store_not_found(self):
        """
        Test that missing vector store raises Exception
        """

        collection_name = "test-collection"
        vector_store_name = "missing-store"
        vector_store_index = "collection_123"

        mock_request = MagicMock(spec=Request)
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        mock_index_object = MagicMock()
        mock_index_object.litellm_params.vector_store_name = vector_store_name
        mock_index_object.litellm_params.vector_store_index = vector_store_index

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
                return_value={"collectionName": collection_name},
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_vector_stores_config"
            ) as mock_get_config,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_allowed_to_call_vector_store_endpoint"
            ),
            patch("litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.safe_set_request_parsed_body"),
            patch.object(litellm, "vector_store_index_registry") as mock_index_registry,
            patch.object(litellm, "vector_store_registry") as mock_vector_registry,
        ):
            mock_get_config.return_value = MagicMock()
            mock_index_registry.is_vector_store_index.return_value = True
            mock_index_registry.get_vector_store_index_by_name.return_value = mock_index_object
            mock_vector_registry.get_litellm_managed_vector_store_from_registry_by_name.return_value = None

            with pytest.raises(Exception, match="Vector store not found for missing-store") as exc_info:
                await milvus_proxy_route(
                    endpoint="vectors/search",
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=mock_user_api_key_dict,
                )

            assert f"Vector store not found for {vector_store_name}" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_milvus_proxy_route_no_api_base(self):
        """
        Test that missing api_base raises Exception
        """

        collection_name = "test-collection"
        vector_store_name = "milvus-store-1"
        vector_store_index = "collection_123"

        mock_request = MagicMock(spec=Request)
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        mock_index_object = MagicMock()
        mock_index_object.litellm_params.vector_store_name = vector_store_name
        mock_index_object.litellm_params.vector_store_index = vector_store_index

        mock_vector_store = {"litellm_params": {}}  # No api_base

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
                return_value={"collectionName": collection_name},
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_vector_stores_config"
            ) as mock_get_config,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_allowed_to_call_vector_store_endpoint"
            ),
            patch("litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.safe_set_request_parsed_body"),
            patch.object(litellm, "vector_store_index_registry") as mock_index_registry,
            patch.object(litellm, "vector_store_registry") as mock_vector_registry,
        ):
            mock_provider_config = MagicMock()
            mock_provider_config.get_auth_credentials.return_value = {"headers": {}}
            mock_provider_config.get_complete_url.return_value = None
            mock_get_config.return_value = mock_provider_config

            mock_index_registry.is_vector_store_index.return_value = True
            mock_index_registry.get_vector_store_index_by_name.return_value = mock_index_object
            mock_vector_registry.get_litellm_managed_vector_store_from_registry_by_name.return_value = mock_vector_store

            with pytest.raises(Exception, match="api_base not found in vector store configuration for") as exc_info:
                await milvus_proxy_route(
                    endpoint="vectors/search",
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=mock_user_api_key_dict,
                )

            assert f"api_base not found in vector store configuration for {vector_store_name}" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_milvus_proxy_route_endpoint_without_leading_slash(self):
        """
        Test that endpoint without leading slash is handled correctly
        """

        collection_name = "test-collection"
        vector_store_name = "milvus-store-1"
        vector_store_index = "collection_123"
        api_base = "http://localhost:19530"

        mock_request = MagicMock(spec=Request)
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        mock_index_object = MagicMock()
        mock_index_object.litellm_params.vector_store_name = vector_store_name
        mock_index_object.litellm_params.vector_store_index = vector_store_index

        mock_vector_store = {"litellm_params": {"api_base": api_base}}

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
                return_value={"collectionName": collection_name},
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_vector_stores_config"
            ) as mock_get_config,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_allowed_to_call_vector_store_endpoint"
            ),
            patch("litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.safe_set_request_parsed_body"),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
            patch.object(litellm, "vector_store_index_registry") as mock_index_registry,
            patch.object(litellm, "vector_store_registry") as mock_vector_registry,
        ):
            mock_provider_config = MagicMock()
            mock_provider_config.get_auth_credentials.return_value = {"headers": {}}
            mock_provider_config.get_complete_url.return_value = api_base
            mock_get_config.return_value = mock_provider_config

            mock_index_registry.is_vector_store_index.return_value = True
            mock_index_registry.get_vector_store_index_by_name.return_value = mock_index_object
            mock_vector_registry.get_litellm_managed_vector_store_from_registry_by_name.return_value = mock_vector_store

            mock_endpoint_func = AsyncMock(return_value={"status": "success"})
            mock_create_route.return_value = mock_endpoint_func

            # Call with endpoint without leading slash
            await milvus_proxy_route(
                endpoint="vectors/search",  # No leading slash
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify that the target URL has correct path
            create_route_args = mock_create_route.call_args[1]
            assert "/vectors/search" in create_route_args["target"]


class TestOpenAIPassthroughRoute:
    """
    Test cases for OpenAI passthrough endpoint (/openai_passthrough)
    """

    @pytest.mark.asyncio
    async def test_openai_passthrough_responses_api(self):
        """
        Test that /openai_passthrough endpoint correctly handles Responses API calls
        This verifies the fix for issue #18865 where /openai/v1/responses was being
        routed to LiteLLM's native implementation instead of passthrough
        """

        # Mock request for Responses API
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.headers = {"content-type": "application/json"}
        mock_request.query_params = {}
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
                return_value="sk-test-key",
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
        ):
            mock_endpoint_func = AsyncMock(return_value={"id": "resp_123", "status": "completed"})
            mock_create_route.return_value = mock_endpoint_func

            # Call the route with /v1/responses endpoint
            result = await openai_proxy_route(
                endpoint="v1/responses",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify create_pass_through_route was called with correct target
            mock_create_route.assert_called_once()
            call_args = mock_create_route.call_args[1]

            # Should route to OpenAI's responses API
            assert call_args["target"] == "https://api.openai.com/v1/responses"
            assert call_args["endpoint"] == "v1/responses"

            # Verify headers contain API key
            assert "authorization" in call_args["custom_headers"]
            assert "Bearer sk-test-key" in call_args["custom_headers"]["authorization"]

            # Verify result
            assert result == {"id": "resp_123", "status": "completed"}

    @pytest.mark.asyncio
    async def test_openai_passthrough_chat_completions(self):
        """
        Test that /openai_passthrough works for chat completions
        """

        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.headers = {"content-type": "application/json"}
        mock_request.query_params = {}
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
                return_value="sk-test-key",
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
        ):
            mock_endpoint_func = AsyncMock(return_value={"id": "chatcmpl-123", "choices": []})
            mock_create_route.return_value = mock_endpoint_func

            result = await openai_proxy_route(
                endpoint="v1/chat/completions",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify routing
            mock_create_route.assert_called_once()
            call_args = mock_create_route.call_args[1]
            assert call_args["target"] == "https://api.openai.com/v1/chat/completions"

            # Verify result
            assert result == {"id": "chatcmpl-123", "choices": []}

    @pytest.mark.asyncio
    async def test_openai_passthrough_missing_api_key(self):
        """
        Test that missing OPENAI_API_KEY raises an exception
        """

        mock_request = MagicMock(spec=Request)
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
            return_value=None,
        ):
            with pytest.raises(Exception, match="Required 'OPENAI_API_KEY' in environment to make") as exc_info:
                await openai_proxy_route(
                    endpoint="v1/chat/completions",
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=mock_user_api_key_dict,
                )

            assert "Required 'OPENAI_API_KEY'" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_openai_passthrough_assistants_api(self):
        """
        Test that /openai_passthrough works for Assistants API endpoints
        """

        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.headers = {"content-type": "application/json"}
        mock_request.query_params = {}
        mock_request.url = MagicMock()
        mock_request.url.path = "/v1/assistants"
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
                return_value="sk-test-key",
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
        ):
            mock_endpoint_func = AsyncMock(return_value={"id": "asst_123", "object": "assistant"})
            mock_create_route.return_value = mock_endpoint_func

            result = await openai_proxy_route(
                endpoint="v1/assistants",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify routing
            mock_create_route.assert_called_once()
            call_args = mock_create_route.call_args[1]
            assert call_args["target"] == "https://api.openai.com/v1/assistants"

            # Verify headers contain API key and OpenAI-Beta header
            assert "authorization" in call_args["custom_headers"]

            # Verify result
            assert result == {"id": "asst_123", "object": "assistant"}


def _resolve_route_name(method: str, path: str) -> str | None:
    from starlette.routing import Match

    from litellm.proxy._lazy_features import LAZY_FEATURES, _force_load
    from litellm.proxy.proxy_server import app

    asyncio.run(_force_load(app, next(f for f in LAZY_FEATURES if f.name == "llm_passthrough")))

    scope: Final = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [],
        "query_string": b"",
        "root_path": "",
    }
    for route in app.router.routes:
        if isinstance(route, APIRoute) and route.matches(scope)[0] == Match.FULL:
            return route.name
    return None


@pytest.mark.parametrize(
    "method, path",
    [
        ("POST", "/openai_passthrough/v1/files"),
        ("GET", "/openai_passthrough/v1/files"),
        ("GET", "/openai_passthrough/v1/files/file-abc123"),
        ("DELETE", "/openai_passthrough/v1/files/file-abc123"),
        ("GET", "/openai_passthrough/v1/files/file-abc123/content"),
        ("POST", "/openai_passthrough/v1/batches"),
        ("GET", "/openai_passthrough/v1/batches"),
        ("GET", "/openai_passthrough/v1/batches/batch_abc123"),
        ("POST", "/openai_passthrough/v1/batches/batch_abc123/cancel"),
        ("POST", "/openai_passthrough/v1/responses"),
    ],
)
def test_openai_passthrough_prefix_wins_over_native_provider_routes(method, path):
    """
    /openai_passthrough exists to guarantee passthrough, so the native
    /{provider}/v1/files and /{provider}/v1/batches routes must never capture it
    with provider="openai_passthrough" (which 500s on the LlmProviders lookup).
    """
    assert _resolve_route_name(method, path) == "openai_passthrough_route"


@pytest.mark.parametrize(
    "method, path, expected_name",
    [
        ("POST", "/openai/v1/files", "create_file"),
        ("GET", "/azure/v1/files", "list_files"),
        ("POST", "/v1/files", "create_file"),
        ("POST", "/v1/batches", "create_batch"),
        ("POST", "/openai/v1/chat/completions", "openai_proxy_route"),
    ],
)
def test_native_provider_routes_are_unchanged(method, path, expected_name):
    assert _resolve_route_name(method, path) == expected_name


@pytest.fixture
def openai_passthrough_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from litellm.proxy.proxy_server import app

    monkeypatch.setenv("OPENAI_API_KEY", "sk-upstream")
    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual"))
    yield TestClient(app)


@pytest.mark.parametrize(
    "method, path, body",
    [
        ("POST", "/v1/responses", {"model": "gpt-5.1", "input": "hi"}),
        ("GET", "/v1/files", None),
        ("POST", "/v1/batches", {"input_file_id": "file-abc123", "endpoint": "/v1/responses"}),
    ],
)
def test_openai_passthrough_forwards_verbatim_to_openai(
    openai_passthrough_client: TestClient, method: str, path: str, body: dict[str, str] | None
) -> None:
    """Every /openai_passthrough request, including the /v1/files and /v1/batches
    paths that native provider routes also claim, must reach OpenAI unchanged."""
    with respx.mock(assert_all_called=True) as upstream:
        route = upstream.request(method, f"https://api.openai.com{path}").mock(
            return_value=httpx.Response(200, json={"id": "upstream_123"})
        )
        response = openai_passthrough_client.request(method, f"/openai_passthrough{path}", json=body)

        assert (response.status_code, response.json()) == (200, {"id": "upstream_123"})
        assert route.calls.last.request.headers["authorization"] == "Bearer sk-upstream"


@pytest.mark.parametrize(
    ("method", "client_base_path", "path", "client_headers", "upstream_openai_beta"),
    [
        pytest.param(
            "POST", "/openai/v1", "/agents/sessions", {"OpenAI-Beta": "agents=v1"}, ["agents=v1"], id="sdk_agents"
        ),
        pytest.param(
            "GET",
            "/openai_passthrough/v1",
            "/agents/sessions/sess_123/events",
            {"OpenAI-Beta": "agents=v1"},
            ["agents=v1"],
            id="sdk_agents_events",
        ),
        pytest.param("POST", "/openai/v1", "/agents/sessions", {}, ["agents=v1"], id="agents_default"),
        pytest.param(
            "POST",
            "/openai/v1",
            "/agents/sessions",
            {"OpenAI-Beta": "agents=v2"},
            ["agents=v2"],
            id="client_value_beats_route_default",
        ),
        pytest.param("POST", "/openai", "/agents/sessions", {}, ["agents=v1"], id="agents_default_without_v1"),
        pytest.param("GET", "/openai_passthrough/v1", "/vaults", {}, ["agents=v1"], id="vaults_default"),
        pytest.param(
            "POST",
            "/openai/v1",
            "/chatkit/sessions",
            {"OpenAI-Beta": "chatkit_beta=v1"},
            ["chatkit_beta=v1"],
            id="sdk_chatkit",
        ),
        pytest.param(
            "POST",
            "/openai/v1",
            "/agents/sessions",
            {"OpenAI-Beta": "agents=v1", "x-pass-openai-beta": "agents=v2"},
            ["agents=v2"],
            id="x_pass_wins",
        ),
        pytest.param("POST", "/openai/v1", "/chatkit/threads", {}, [], id="chatkit_threads_no_default"),
        pytest.param("POST", "/openai/v1", "/assistants", {}, ["assistants=v2"], id="assistants_default"),
        pytest.param("POST", "/openai/v1", "/threads/thread_123/messages", {}, ["assistants=v2"], id="threads_default"),
        pytest.param("POST", "/openai/v1", "/chat/completions", {}, [], id="no_beta"),
        pytest.param(
            "POST",
            "/openai_passthrough/v1",
            "/responses",
            {"OpenAI-Beta": "12345"},
            [],
            id="client_beta_dropped_off_beta_paths",
        ),
        pytest.param(
            "POST",
            "/openai/v1",
            "/chat/completions",
            {"OpenAI-Beta": "assistants=v2"},
            [],
            id="client_beta_dropped_on_chat_completions",
        ),
        pytest.param(
            "POST",
            "/openai/v1",
            "/threads/thread_123/messages",
            {"OpenAI-Beta": "assistants=v1"},
            ["assistants=v2"],
            id="assistants_client_beta_replaced",
        ),
    ],
)
def test_openai_passthrough_sends_the_openai_beta_header_upstream(
    openai_passthrough_client: TestClient,
    method: str,
    client_base_path: str,
    path: str,
    client_headers: dict[str, str],
    upstream_openai_beta: list[str],
) -> None:
    with respx.mock(assert_all_called=True) as upstream:
        route: Final = upstream.request(method, f"https://api.openai.com/v1{path}").mock(
            return_value=httpx.Response(200, json={"id": "upstream_123"})
        )
        response: Final = openai_passthrough_client.request(method, f"{client_base_path}{path}", headers=client_headers)

        assert response.status_code == 200
        assert route.calls.last.request.headers.get_list("openai-beta") == upstream_openai_beta


@pytest.mark.parametrize(
    ("method", "path", "client_headers", "upstream_openai_beta"),
    [
        pytest.param("GET", "/openai/v1/vector_stores", {"OpenAI-Beta": "assistants=v2"}, [], id="client_beta_dropped"),
        pytest.param("POST", "/v1/agents/sessions", {}, [], id="no_agents_default"),
        pytest.param(
            "POST",
            "/openai/v1/threads/thread_123/messages",
            {"OpenAI-Beta": "assistants=v1"},
            ["assistants=v2"],
            id="assistants_default_kept",
        ),
    ],
)
def test_azure_passthrough_keeps_its_own_openai_beta_rule(
    openai_passthrough_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    client_headers: dict[str, str],
    upstream_openai_beta: list[str],
) -> None:
    monkeypatch.setenv("AZURE_API_BASE", "https://operator.openai.azure.com")
    monkeypatch.setenv("AZURE_API_KEY", "operator-key")
    with respx.mock(assert_all_called=True) as upstream:
        route: Final = upstream.request(method, f"https://operator.openai.azure.com{path}").mock(
            return_value=httpx.Response(200, json={"id": "upstream_123"})
        )
        response: Final = openai_passthrough_client.request(method, f"/azure{path}", headers=client_headers)

        assert response.status_code == 200
        assert route.calls.last.request.headers.get_list("openai-beta") == upstream_openai_beta


@pytest.fixture
def openai_wif_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from litellm.llms.openai.workload_identity import _workload_identity_auth

    token_file: Final = tmp_path / "subject_token.jwt"
    token_file.write_text("subject-token-from-file")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setenv("OPENAI_IDENTITY_PROVIDER_ID", "idp_test123")
    monkeypatch.setenv("OPENAI_SERVICE_ACCOUNT_ID", "user-test456")
    monkeypatch.setenv("OPENAI_IDENTITY_TOKEN_FILE", str(token_file))
    _workload_identity_auth.cache_clear()


@pytest.mark.parametrize("static_key", [None, "", "   "])
def test_openai_passthrough_uses_workload_identity_token_without_static_key(
    openai_passthrough_client: TestClient,
    openai_wif_env: None,
    monkeypatch: pytest.MonkeyPatch,
    static_key: str | None,
) -> None:
    if static_key is None:
        monkeypatch.delenv("OPENAI_API_KEY")
    else:
        monkeypatch.setenv("OPENAI_API_KEY", static_key)
    with respx.mock(assert_all_called=True) as upstream:
        token_exchange = upstream.post("https://auth.openai.com/oauth/token").mock(
            return_value=httpx.Response(200, json={"access_token": "wif-bearer", "expires_in": 3600})
        )
        route = upstream.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json={"id": "upstream_123"})
        )
        response = openai_passthrough_client.post(
            "/openai_passthrough/v1/responses", json={"model": "gpt-5.1", "input": "hi"}
        )

        assert (response.status_code, response.json()) == (200, {"id": "upstream_123"})
        assert route.calls.last.request.headers["authorization"] == "Bearer wif-bearer"
        assert json.loads(token_exchange.calls.last.request.content)["subject_token"] == "subject-token-from-file"


@pytest.mark.asyncio
async def test_openai_passthrough_never_sends_workload_identity_token_to_foreign_api_base(
    openai_wif_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", "https://my-vllm.internal/")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    with (
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
            return_value=None,
        ),
        respx.mock(assert_all_mocked=True) as upstream,
        pytest.raises(Exception, match="Required 'OPENAI_API_KEY'"),
    ):
        await openai_proxy_route(
            endpoint="v1/responses",
            request=MagicMock(spec=Request),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
        )
    assert upstream.calls.call_count == 0


@pytest.mark.asyncio
async def test_a_resumed_background_response_poll_reads_with_the_configured_openai_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-configured-upstream")

    headers: Final = await openai_passthrough_poll_headers("https://api.openai.com/")

    assert headers == {"authorization": "Bearer sk-configured-upstream", "api-key": "sk-configured-upstream"}


@pytest.mark.asyncio
async def test_a_resumed_background_response_poll_reads_with_the_workload_identity_token_without_a_key(
    openai_wif_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with respx.mock(assert_all_called=True) as upstream:
        upstream.post("https://auth.openai.com/oauth/token").mock(
            return_value=httpx.Response(200, json={"access_token": "wif-bearer", "expires_in": 3600})
        )

        headers: Final = await openai_passthrough_poll_headers("https://api.openai.com/")

    assert headers is not None
    assert headers["authorization"] == "Bearer wif-bearer"


@pytest.mark.asyncio
async def test_a_resumed_background_response_poll_has_no_headers_without_an_openai_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_IDENTITY_PROVIDER_ID", raising=False)
    monkeypatch.delenv("OPENAI_SERVICE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("OPENAI_IDENTITY_TOKEN_FILE", raising=False)

    assert await openai_passthrough_poll_headers("https://api.openai.com/") is None


DELETED_RESPONSE_ID: Final = "resp_080b10ff5d740c69006ad3de732e5087"
DELETED_RESPONSE_CREATOR_CALL_ID: Final = "0d4b7e19-6a2c-4f83-9e51-2c8a7f3b6d40"
FINISHED_BACKGROUND_RESPONSE: Final = {
    "id": DELETED_RESPONSE_ID,
    "object": "response",
    "created_at": 1792269939,
    "status": "completed",
    "background": True,
    "model": "gpt-5.4-mini-2026-03-17",
    "output": [],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {
        "input_tokens": 11,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 5,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 16,
    },
}


@dataclass(frozen=True, slots=True)
class _TrackedCreatorRow:
    response_id: str
    upstream_url: str
    create_context: object


class _TrackedCreators:
    def __init__(self) -> None:
        context: Final = BackgroundResponseCreateContext(
            model="gpt-5.4-mini",
            custom_llm_provider="openai",
            litellm_call_id=DELETED_RESPONSE_CREATOR_CALL_ID,
            litellm_trace_id="5f1d2c3b-8e7a-4b69-9c0d-1a2b3c4d5e6f",
            start_time=datetime(2026, 10, 17, 13, 47, 3, tzinfo=timezone.utc),
            metadata={"user_api_key_team_id": "team-creator"},
        )
        self.rows: Final = {
            DELETED_RESPONSE_ID: _TrackedCreatorRow(
                DELETED_RESPONSE_ID, "https://api.openai.com/v1/responses", context.model_dump(mode="json")
            )
        }

    async def find_unique(self, *, where: Mapping[str, str]) -> _TrackedCreatorRow | None:
        return self.rows.get(where["response_id"])

    async def delete_many(self, *, where: Mapping[str, str]) -> int:
        return int(self.rows.pop(where["response_id"], None) is not None)


class _SettlementClaims:
    def __init__(self) -> None:
        self.claimed: Final[set[str]] = set()

    async def create_many(self, data: list[Mapping[str, str]], *, skip_duplicates: bool) -> int:
        new_ids: Final = {row["response_id"] for row in data} - self.claimed
        self.claimed.update(new_ids)
        return len(new_ids)

    async def delete_many(self, *, where: Mapping[str, str]) -> int:
        self.claimed.discard(where["response_id"])
        return 1


class _ReadBeforeDelete:
    def __init__(self, answer: FetchOutcome | Exception) -> None:
        self.answer: Final = answer
        self.requests: Final[list[BackgroundResponsePollRequest]] = []

    async def __call__(self, request: BackgroundResponsePollRequest) -> FetchOutcome:
        self.requests.append(request)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _delete_tracked_response(
    client: TestClient,
    creators: _TrackedCreators,
    fetch: _ReadBeforeDelete,
    events: list[str],
    endpoint: str = f"v1/responses/{DELETED_RESPONSE_ID}",
) -> object:
    from litellm.proxy import proxy_server

    async def record_creator_bill(*, logging_obj: LiteLLMLoggingObj, **kwargs: object) -> None:
        if logging_obj.litellm_call_id == DELETED_RESPONSE_CREATOR_CALL_ID:
            events.append(f"billed {logging_obj.litellm_call_id}")

    def forward(upstream_request: httpx.Request) -> httpx.Response:
        events.append("forwarded")
        return httpx.Response(200, json={"id": DELETED_RESPONSE_ID, "object": "response", "deleted": True})

    admit: Final = proxy_server.proxy_logging_obj.pre_call_hook

    async def admitted(*args: object, **kwargs: object) -> object:
        admitted_body: Final = await admit(*args, **kwargs)
        events.append("admitted")
        return admitted_body

    claims: Final = _SettlementClaims()
    passthrough_logging: Final = PassThroughEndpointLogging(
        log_dispatch=record_creator_bill,
        background_response_settlement=PrismaBackgroundResponseSettlementStore(table=lambda: claims, timeout_seconds=5),
        background_response_creators=PrismaBackgroundResponseCreatorStore(table=lambda: creators, timeout_seconds=5),
        background_response_poller=BackgroundResponsePoller(fetch=fetch, database_configured=lambda: True),
    )
    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging",
            passthrough_logging,
        ),
        patch.object(proxy_server.proxy_logging_obj, "pre_call_hook", admitted),
        respx.mock(assert_all_called=True) as upstream,
    ):
        upstream.delete(f"https://api.openai.com/{endpoint}").mock(side_effect=forward)
        deleted: Final = client.delete(f"/openai_passthrough/{endpoint}")
    return deleted.json()


def test_deleting_a_finished_background_response_bills_its_creator_once_after_admission_and_before_forwarding(
    openai_passthrough_client: TestClient, local_model_cost_map
) -> None:
    creators: Final = _TrackedCreators()
    fetch: Final = _ReadBeforeDelete(Fetched(body=FINISHED_BACKGROUND_RESPONSE))
    events: Final[list[str]] = []

    deleted: Final = _delete_tracked_response(openai_passthrough_client, creators, fetch, events)

    assert deleted == {"id": DELETED_RESPONSE_ID, "object": "response", "deleted": True}
    assert events == ["admitted", f"billed {DELETED_RESPONSE_CREATOR_CALL_ID}", "forwarded"]
    (read,) = fetch.requests
    assert read.url == httpx.URL(f"https://api.openai.com/v1/responses/{DELETED_RESPONSE_ID}")
    assert ("authorization", "Bearer sk-upstream") in read.headers
    assert creators.rows == {}


def test_deleting_a_tracked_background_response_still_forwards_when_settling_it_fails(
    openai_passthrough_client: TestClient, local_model_cost_map
) -> None:
    creators: Final = _TrackedCreators()
    events: Final[list[str]] = []

    deleted: Final = _delete_tracked_response(
        openai_passthrough_client, creators, _ReadBeforeDelete(RuntimeError("provider unreachable")), events
    )

    assert deleted == {"id": DELETED_RESPONSE_ID, "object": "response", "deleted": True}
    assert events == ["admitted", "forwarded"]
    assert set(creators.rows) == {DELETED_RESPONSE_ID}


@pytest.mark.parametrize(
    ("endpoint", "answer", "reads"),
    [
        pytest.param(
            f"v1/responses/{DELETED_RESPONSE_ID}",
            {**FINISHED_BACKGROUND_RESPONSE, "status": "in_progress", "usage": None},
            1,
            id="still_running",
        ),
        pytest.param("v1/responses/resp_untracked", FINISHED_BACKGROUND_RESPONSE, 0, id="untracked"),
        pytest.param(
            f"v1/responses/{DELETED_RESPONSE_ID}/input_items", FINISHED_BACKGROUND_RESPONSE, 0, id="sub_route"
        ),
    ],
)
def test_a_delete_with_nothing_finished_to_settle_bills_nobody_and_forwards(
    openai_passthrough_client: TestClient,
    endpoint: str,
    answer: Mapping[str, object],
    reads: int,
    local_model_cost_map,
) -> None:
    creators: Final = _TrackedCreators()
    fetch: Final = _ReadBeforeDelete(Fetched(body=answer))
    events: Final[list[str]] = []

    deleted: Final = _delete_tracked_response(openai_passthrough_client, creators, fetch, events, endpoint)

    assert deleted == {"id": DELETED_RESPONSE_ID, "object": "response", "deleted": True}
    assert events == ["admitted", "forwarded"]
    assert len(fetch.requests) == reads
    assert set(creators.rows) == {DELETED_RESPONSE_ID}


def test_deleting_a_finished_gemini_interaction_reads_it_with_the_key_the_route_sends(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map
) -> None:
    from litellm.proxy import proxy_server

    interaction_id: Final = "v1_ChdZ0hPM2ZhYWJwOG8x"
    interactions_url: Final = "https://generativelanguage.googleapis.com/v1beta/interactions"
    billed: Final[list[str]] = []

    async def record_creator_bill(*, logging_obj: LiteLLMLoggingObj, **kwargs: object) -> None:
        billed.append(logging_obj.litellm_call_id)

    creators: Final = _TrackedCreators()
    creators.rows.clear()
    creators.rows[interaction_id] = _TrackedCreatorRow(
        interaction_id,
        interactions_url,
        BackgroundResponseCreateContext(
            model="gemini-3.5-flash",
            custom_llm_provider="gemini",
            litellm_call_id=DELETED_RESPONSE_CREATOR_CALL_ID,
            litellm_trace_id="5f1d2c3b-8e7a-4b69-9c0d-1a2b3c4d5e6f",
            start_time=datetime(2026, 10, 17, 13, 47, 3, tzinfo=timezone.utc),
            metadata={"user_api_key_team_id": "team-creator"},
        ).model_dump(mode="json"),
    )
    fetch: Final = _ReadBeforeDelete(
        Fetched(
            body={
                "id": interaction_id,
                "status": "completed",
                "model": "gemini-3.5-flash",
                "usage": {"total_tokens": 21, "total_input_tokens": 12, "total_output_tokens": 9},
            }
        )
    )
    claims: Final = _SettlementClaims()
    passthrough_logging: Final = PassThroughEndpointLogging(
        log_dispatch=record_creator_bill,
        background_response_settlement=PrismaBackgroundResponseSettlementStore(table=lambda: claims, timeout_seconds=5),
        background_response_creators=PrismaBackgroundResponseCreatorStore(table=lambda: creators, timeout_seconds=5),
        background_response_poller=BackgroundResponsePoller(fetch=fetch, database_configured=lambda: True),
    )
    monkeypatch.setenv("GEMINI_API_KEY", "upstream-gemini-key")
    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_endpoint_logging",
            passthrough_logging,
        ),
        respx.mock(assert_all_called=True) as upstream,
    ):
        upstream.delete(f"{interactions_url}/{interaction_id}").mock(return_value=httpx.Response(200, json={}))
        deleted: Final = TestClient(proxy_server.app).delete(
            f"/gemini/v1beta/interactions/{interaction_id}", headers={"x-goog-api-key": "sk-virtual"}
        )

    assert deleted.status_code == 200
    (read,) = fetch.requests
    assert read.url == httpx.URL(f"{interactions_url}/{interaction_id}", params={"key": "upstream-gemini-key"})
    assert billed.count(DELETED_RESPONSE_CREATOR_CALL_ID) == 1
    assert creators.rows == {}


@pytest.mark.asyncio
async def test_a_delete_through_a_configured_openai_route_bills_the_creator_with_that_route_credential(
    local_model_cost_map,
) -> None:
    billed: Final[list[str]] = []

    async def record_creator_bill(*, logging_obj: LiteLLMLoggingObj, **kwargs: object) -> None:
        billed.append(logging_obj.litellm_call_id)

    creators: Final = _TrackedCreators()
    fetch: Final = _ReadBeforeDelete(Fetched(body=FINISHED_BACKGROUND_RESPONSE))
    claims: Final = _SettlementClaims()
    passthrough_logging: Final = PassThroughEndpointLogging(
        log_dispatch=record_creator_bill,
        background_response_settlement=PrismaBackgroundResponseSettlementStore(table=lambda: claims, timeout_seconds=5),
        background_response_creators=PrismaBackgroundResponseCreatorStore(table=lambda: creators, timeout_seconds=5),
        background_response_poller=BackgroundResponsePoller(fetch=fetch, database_configured=lambda: True),
    )

    await passthrough_logging.settle_background_response_before_delete(
        "DELETE",
        f"https://api.openai.com/v1/responses/{DELETED_RESPONSE_ID}",
        {"authorization": "Bearer sk-configured-route"},
    )

    (read,) = fetch.requests
    assert ("authorization", "Bearer sk-configured-route") in read.headers
    assert billed == [DELETED_RESPONSE_CREATOR_CALL_ID]
    assert creators.rows == {}


class TestCursorProxyRoute:
    """Tests for the Cursor Cloud Agents pass-through route."""

    @pytest.mark.asyncio
    async def test_cursor_proxy_route_creates_pass_through_with_basic_auth(self):
        """should create a pass-through route with Basic Auth header for Cursor API"""
        import base64

        mock_request = MagicMock(spec=Request)
        mock_request.method = "GET"
        mock_request.query_params = {}
        mock_request.headers = {}
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        test_api_key = "test-cursor-api-key-123"

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
                return_value=test_api_key,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
        ):
            mock_endpoint_func = AsyncMock(return_value={"agents": [], "nextCursor": None})
            mock_create_route.return_value = mock_endpoint_func

            result = await cursor_proxy_route(
                endpoint="v0/agents",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            mock_create_route.assert_called_once()
            call_args = mock_create_route.call_args[1]
            assert call_args["target"] == "https://api.cursor.com/v0/agents"

            expected_auth = base64.b64encode(f"{test_api_key}:".encode("utf-8")).decode("ascii")
            assert call_args["custom_headers"]["Authorization"] == f"Basic {expected_auth}"

            assert result == {"agents": [], "nextCursor": None}

    @pytest.mark.asyncio
    async def test_cursor_proxy_route_raises_on_missing_api_key(self):
        """should raise 401 when no Cursor API key is available"""
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.query_params = {}
        mock_request.headers = {}
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
                return_value=None,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.litellm.credential_list",
                [],
            ),
        ):
            with pytest.raises(Exception, match="Cursor API key not found\\. Add Cursor credentials via") as exc_info:
                await cursor_proxy_route(
                    endpoint="v0/agents",
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=mock_user_api_key_dict,
                )
            assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_cursor_proxy_route_uses_ui_credential(self):
        """should use credentials added via UI (litellm.credential_list) when env var is not set"""
        from litellm.types.utils import CredentialItem

        mock_request = MagicMock(spec=Request)
        mock_request.method = "GET"
        mock_request.query_params = {}
        mock_request.headers = {}
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        ui_credential = CredentialItem(
            credential_name="my-cursor-key",
            credential_values={
                "api_key": "crsr_ui_test_key",
                "api_base": "https://api.cursor.com",
            },
            credential_info={"custom_llm_provider": "cursor"},
        )

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
                return_value=None,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.litellm.credential_list",
                [ui_credential],
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
        ):
            mock_endpoint_func = AsyncMock(return_value={"models": []})
            mock_create_route.return_value = mock_endpoint_func

            result = await cursor_proxy_route(
                endpoint="v0/models",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            call_args = mock_create_route.call_args[1]
            assert call_args["target"] == "https://api.cursor.com/v0/models"

            import base64

            expected_auth = base64.b64encode(b"crsr_ui_test_key:").decode("ascii")
            assert call_args["custom_headers"]["Authorization"] == f"Basic {expected_auth}"

    def test_cursor_proxy_route_sends_the_secret_behind_a_ui_credential_oidc_reference(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.proxy.proxy_server import app
        from litellm.types.utils import CredentialItem

        monkeypatch.delenv("CURSOR_API_KEY", raising=False)
        monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
        monkeypatch.setenv("CURSOR_UI_TOKEN", "crsr_resolved_key")
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="my-cursor-oidc",
                    credential_values={"api_key": "oidc/env/CURSOR_UI_TOKEN", "api_base": "https://api.cursor.com"},
                    credential_info={"custom_llm_provider": "cursor"},
                )
            ],
        )
        litellm.in_memory_llm_clients_cache.flush_cache()
        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual"))

        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.get("https://api.cursor.com/v0/models").mock(
                return_value=httpx.Response(200, json={"models": []})
            )
            response: Final = TestClient(app).get("/cursor/v0/models")

        expected_auth: Final = base64.b64encode(b"crsr_resolved_key:").decode("ascii")
        assert (response.status_code, response.json()) == (200, {"models": []})
        assert route.calls.last.request.headers["authorization"] == f"Basic {expected_auth}"

    @pytest.mark.asyncio
    async def test_cursor_proxy_route_refuses_a_ui_credential_google_reference(self):
        from litellm.types.utils import CredentialItem

        ui_credential = CredentialItem(
            credential_name="my-cursor-google",
            credential_values={"api_key": "oidc/google/https://api.cursor.com"},
            credential_info={"custom_llm_provider": "cursor"},
        )

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
                return_value=None,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.litellm.credential_list",
                [ui_credential],
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
            pytest.raises(HTTPException) as caught,
        ):
            await cursor_proxy_route(
                endpoint="v0/models",
                request=MagicMock(spec=Request),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=MagicMock(),
            )

        assert caught.value.status_code == 401
        assert "pass-through routes do not fetch Google ID tokens" in caught.value.detail
        mock_create_route.assert_not_called()

    @pytest.mark.asyncio
    async def test_cursor_proxy_route_custom_api_base(self):
        """should use CURSOR_API_BASE env var when set"""
        mock_request = MagicMock(spec=Request)
        mock_request.method = "GET"
        mock_request.query_params = {}
        mock_request.headers = {}
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with (
            patch.dict(os.environ, {"CURSOR_API_BASE": "https://custom-cursor.example.com"}),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
                return_value="test-key",
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
        ):
            mock_endpoint_func = AsyncMock(return_value={})
            mock_create_route.return_value = mock_endpoint_func

            await cursor_proxy_route(
                endpoint="v0/me",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            call_args = mock_create_route.call_args[1]
            assert call_args["target"] == "https://custom-cursor.example.com/v0/me"

    @pytest.mark.asyncio
    async def test_cursor_proxy_route_launch_agent(self):
        """should handle POST to launch an agent through the pass-through"""
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.query_params = {}
        mock_request.headers = {"content-type": "application/json"}
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = MagicMock()

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
                return_value="test-key",
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
            ) as mock_create_route,
        ):
            mock_endpoint_func = AsyncMock(
                return_value={
                    "id": "bc_abc123",
                    "name": "Test Agent",
                    "status": "CREATING",
                }
            )
            mock_create_route.return_value = mock_endpoint_func

            result = await cursor_proxy_route(
                endpoint="v0/agents",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            call_args = mock_create_route.call_args[1]
            assert call_args["target"] == "https://api.cursor.com/v0/agents"
            assert result["id"] == "bc_abc123"
            assert result["status"] == "CREATING"


class TestVertexRawPredictStreamingClassification:
    """
    Regression coverage for LIT-4761.

    `_base_vertex_proxy_route` classified any target URL containing "stream" as a
    streaming request. `:streamRawPredict` carries that substring, so a unary
    Anthropic-on-Vertex call (no `stream` field in the body) was sent with
    `?alt=sse` and logged through the streaming chunk collector, which parses
    Anthropic SSE deltas and finds no usage in a complete `"type": "message"`
    body; the spend log recorded 0 tokens and $0 cost.

    Streaming for the rawPredict family is decided by the request body, per the
    Anthropic Messages contract. The Gemini generateContent family stays
    URL-signalled because the Gemini REST body has no `stream` field.
    """

    RAW_PREDICT_ENDPOINT = (
        "v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-6:streamRawPredict"
    )
    GENERATE_CONTENT_ENDPOINT = (
        "v1/projects/test-project/locations/us-east5/publishers/google/models/gemini-2.5-flash:streamGenerateContent"
    )

    async def _capture_passthrough_kwargs(self, endpoint: str, body: object) -> dict:
        raw_body = json.dumps(body).encode("utf-8")

        async def receive():
            return {"type": "http.request", "body": raw_body, "more_body": False}

        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": f"/vertex_ai/{endpoint}",
                "path_params": {"endpoint": endpoint},
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"x-litellm-api-key", b"test-key"),
                    (b"authorization", b"Bearer ya29.byo-google-oauth"),
                ],
                "query_string": b"",
            },
            receive=receive,
        )

        captured: dict = {}

        def fake_create_pass_through_route(**kwargs):
            captured.update(kwargs)
            return AsyncMock(return_value={"status": "success"})

        mock_credentials = Mock()
        mock_credentials.token = "test-token"

        base_url = "https://us-east5-aiplatform.googleapis.com/"
        mock_handler = Mock()
        mock_handler.get_default_base_target_url.return_value = base_url

        module = "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints"
        with (
            mock.patch(
                "litellm.llms.vertex_ai.vertex_llm_base.VertexBase.load_auth",
                return_value=(mock_credentials, "test-project"),
            ),
            mock.patch(f"{module}.create_pass_through_route", side_effect=fake_create_pass_through_route),
            mock.patch(f"{module}.get_vertex_pass_through_handler", return_value=mock_handler),
        ):
            await vertex_proxy_route(
                endpoint=endpoint,
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            )

        assert captured, "create_pass_through_route was never called"
        return captured

    @pytest.mark.asyncio
    async def test_raw_predict_without_stream_field_is_not_streaming(self):
        captured = await self._capture_passthrough_kwargs(
            endpoint=self.RAW_PREDICT_ENDPOINT,
            body={
                "anthropic_version": "vertex-2023-10-16",
                "messages": [{"role": "user", "content": "Explain MLOps"}],
                "max_tokens": 5000,
            },
        )

        assert captured["is_streaming_request"] is False
        assert "alt=sse" not in captured["target"]

    @pytest.mark.asyncio
    async def test_raw_predict_with_stream_false_is_not_streaming(self):
        captured = await self._capture_passthrough_kwargs(
            endpoint=self.RAW_PREDICT_ENDPOINT,
            body={
                "anthropic_version": "vertex-2023-10-16",
                "stream": False,
                "messages": [{"role": "user", "content": "Explain MLOps"}],
                "max_tokens": 5000,
            },
        )

        assert captured["is_streaming_request"] is False
        assert "alt=sse" not in captured["target"]

    @pytest.mark.asyncio
    async def test_raw_predict_with_stream_true_still_streams(self):
        captured = await self._capture_passthrough_kwargs(
            endpoint=self.RAW_PREDICT_ENDPOINT,
            body={
                "anthropic_version": "vertex-2023-10-16",
                "stream": True,
                "messages": [{"role": "user", "content": "Explain MLOps"}],
                "max_tokens": 5000,
            },
        )

        assert captured["is_streaming_request"] is True
        assert captured["target"].endswith("?alt=sse")

    @pytest.mark.asyncio
    async def test_gemini_stream_generate_content_stays_url_signalled(self):
        captured = await self._capture_passthrough_kwargs(
            endpoint=self.GENERATE_CONTENT_ENDPOINT,
            body={"contents": [{"role": "user", "parts": [{"text": "Explain MLOps"}]}]},
        )

        assert captured["is_streaming_request"] is True
        assert captured["target"].endswith("?alt=sse")

    @pytest.mark.asyncio
    async def test_raw_predict_with_non_object_body_is_not_streaming(self):
        captured = await self._capture_passthrough_kwargs(
            endpoint=self.RAW_PREDICT_ENDPOINT,
            body=[{"role": "user", "content": "Explain MLOps"}],
        )

        assert captured["is_streaming_request"] is False
        assert "alt=sse" not in captured["target"]


@pytest.mark.parametrize(
    "request_body, expected",
    [
        ({"stream": True}, True),
        ({"stream": "true"}, True),
        ({"stream": False}, False),
        ({}, False),
        ([{"role": "user"}], False),
        ([], False),
        ("stream", False),
        (7, False),
        (None, False),
    ],
)
def test_is_passthrough_request_streaming_tolerates_non_object_bodies(request_body, expected):
    """
    A JSON request body is not required to be an object. Every passthrough
    streaming decision funnels through this predicate, so a list or scalar body
    must answer False instead of raising AttributeError.
    """
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        is_passthrough_request_streaming,
    )

    assert is_passthrough_request_streaming(request_body) is expected


def _unsigned_jwt(claims: Mapping[str, str]) -> str:
    def segment(payload: Mapping[str, str]) -> str:
        return base64.urlsafe_b64encode(json.dumps(dict(payload)).encode()).rstrip(b"=").decode()

    return ".".join((segment({"alg": "RS256", "typ": "JWT"}), segment(claims), "c2lnbmF0dXJl"))


class TestVertexCredentiallessPassthroughVirtualKeyLeak:
    """Regression coverage for LIT-5997.

    With no Vertex credential configured, the passthrough took the
    bring-your-own-credentials branch and forwarded the whole incoming header set
    to Google, including whichever header carried the caller's LiteLLM virtual key.
    LiteLLM accepts that key from several headers (``Authorization``,
    ``x-litellm-api-key``, ``x-goog-api-key``, ``api-key``, ``x-api-key``), and
    ``x-goog-api-key`` doubles as a genuine Google credential, so any of them could
    leak the proxy's own secret to an upstream provider.

    A credential-less request that carries no upstream Google credential must now
    fail with a clean 401 and never reach ``create_pass_through_route``. The
    proxy-only auth headers Google never consumes (``x-litellm-api-key``,
    ``api-key``, ``x-api-key``) are dropped by name, and the virtual key is dropped
    by value from ``Authorization`` / ``x-goog-api-key``, which may instead carry a
    genuine bring-your-own Google credential that must still pass through. The
    by-value strip also covers a virtual key sent in the operator-configured
    ``general_settings.litellm_key_header_name``, whatever that header is named.

    The by-value strip keys off what actually authenticated the caller (the
    master key, or the LiteLLM key whose hash ``user_api_key_auth`` resolved as
    ``api_key``), never off header precedence: a custom auth or JWT that
    authenticated the caller without consuming ``Authorization`` leaves the
    caller's own Google token there, and it must keep flowing.
    """

    VKEY = "sk-litellm-victim-key"
    MASTER_KEY: Final = SHARED_MASTER_KEY
    ENDPOINT = "v1/projects/my-proj/locations/us-central1/publishers/google/models/gemini-2.5-flash:generateContent"

    async def _run(
        self,
        monkeypatch,
        headers: list[tuple[bytes, bytes]],
        authenticated: UserAPIKeyAuth | None = None,
        master_key: str | None = SHARED_MASTER_KEY,
    ) -> tuple[HTTPException | None, dict | None]:
        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", master_key)
        caller: Final = authenticated if authenticated is not None else UserAPIKeyAuth(api_key=self.VKEY)
        from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import (
            PassthroughEndpointRouter,
        )

        async def receive():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": f"/vertex_ai/{self.ENDPOINT}",
                "headers": headers,
                "query_string": b"",
            },
            receive=receive,
        )

        captured: dict = {}

        def fake_create_pass_through_route(**kwargs):
            captured.update(kwargs)
            return AsyncMock(return_value={"status": "success"})

        mock_handler = Mock()
        mock_handler.get_default_base_target_url.return_value = "https://us-central1-aiplatform.googleapis.com/"

        module = "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints"
        monkeypatch.setattr(f"{module}.passthrough_endpoint_router", PassthroughEndpointRouter())
        raised: HTTPException | None = None
        with (
            mock.patch(f"{module}.create_pass_through_route", side_effect=fake_create_pass_through_route),
            mock.patch(f"{module}.user_api_key_auth", new=AsyncMock(return_value=caller)),
            mock.patch(f"{module}.get_vertex_pass_through_handler", return_value=mock_handler),
        ):
            try:
                await vertex_proxy_route(
                    endpoint=self.ENDPOINT,
                    request=request,
                    fastapi_response=Response(),
                    user_api_key_dict=caller,
                )
            except HTTPException as exc:
                raised = exc

        return raised, (captured.get("custom_headers") if captured else None)

    @pytest.mark.asyncio
    async def test_authorization_bearer_virtual_key_is_rejected_not_forwarded(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [(b"authorization", f"Bearer {self.VKEY}".encode()), (b"content-type", b"application/json")],
        )
        assert forwarded is None, "credential-less request must never reach the upstream forwarder"
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    async def test_x_litellm_api_key_virtual_key_is_rejected_not_forwarded(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [(b"x-litellm-api-key", self.VKEY.encode()), (b"content-type", b"application/json")],
        )
        assert forwarded is None, "credential-less request must never reach the upstream forwarder"
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    async def test_x_goog_api_key_carrying_virtual_key_is_rejected_not_forwarded(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"x-litellm-api-key", self.VKEY.encode()),
                (b"x-goog-api-key", self.VKEY.encode()),
                (b"content-type", b"application/json"),
            ],
        )
        assert forwarded is None, "the virtual key in x-goog-api-key must not satisfy the gate nor be forwarded"
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    async def test_virtual_key_authenticated_solely_via_x_goog_api_key_is_rejected(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"x-goog-api-key", self.VKEY.encode()),
                (b"content-type", b"application/json"),
            ],
        )
        assert forwarded is None, "a virtual key that authenticated via x-goog-api-key must be stripped, not forwarded"
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    async def test_byo_google_oauth_token_still_forwards_without_virtual_key(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"x-litellm-api-key", self.VKEY.encode()),
                (b"authorization", b"Bearer ya29.google-oauth-token"),
                (b"content-type", b"application/json"),
            ],
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("authorization") == "Bearer ya29.google-oauth-token"
        assert "x-litellm-api-key" not in forwarded
        assert self.VKEY not in " ".join(f"{name}:{value}" for name, value in forwarded.items())

    @pytest.mark.asyncio
    @pytest.mark.parametrize("scheme", ["Bearer", "bearer", "Basic"])
    async def test_virtual_key_echoed_in_authorization_with_any_scheme_is_stripped(self, monkeypatch, scheme):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"x-litellm-api-key", self.VKEY.encode()),
                (b"authorization", f"{scheme} {self.VKEY}".encode()),
                (b"content-type", b"application/json"),
            ],
        )
        assert forwarded is None, (
            f"a virtual key echoed as '{scheme} <key>' in Authorization must be stripped, not forwarded"
        )
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    async def test_byo_x_goog_api_key_still_forwards_without_virtual_key(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"x-litellm-api-key", self.VKEY.encode()),
                (b"x-goog-api-key", b"AIza-google-api-key"),
                (b"content-type", b"application/json"),
            ],
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-goog-api-key") == "AIza-google-api-key"
        assert "x-litellm-api-key" not in forwarded
        assert self.VKEY not in " ".join(f"{name}:{value}" for name, value in forwarded.items())

    @pytest.mark.asyncio
    async def test_alternate_proxy_auth_headers_are_never_forwarded_to_google(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"x-litellm-api-key", self.VKEY.encode()),
                (b"authorization", b"Bearer ya29.google-oauth-token"),
                (b"api-key", b"azure-style-caller-secret"),
                (b"x-api-key", b"anthropic-style-caller-secret"),
                (b"content-type", b"application/json"),
            ],
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("authorization") == "Bearer ya29.google-oauth-token"
        assert "api-key" not in forwarded
        assert "x-api-key" not in forwarded
        assert "x-litellm-api-key" not in forwarded
        forwarded_blob = " ".join(f"{name}:{value}" for name, value in forwarded.items())
        assert self.VKEY not in forwarded_blob
        assert "azure-style-caller-secret" not in forwarded_blob
        assert "anthropic-style-caller-secret" not in forwarded_blob

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "credential_header",
        sorted(
            SpecialHeaders.litellm_credential_header_names() - {"authorization", "x-goog-api-key", "x-litellm-api-key"}
        ),
    )
    async def test_every_non_google_credential_header_is_dropped_by_name(self, monkeypatch, credential_header):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"x-litellm-api-key", self.VKEY.encode()),
                (b"x-goog-api-key", b"AIza-real-google-api-key"),
                (credential_header.encode(), b"some-distinct-caller-secret-value"),
                (b"content-type", b"application/json"),
            ],
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-goog-api-key") == "AIza-real-google-api-key"
        assert credential_header not in forwarded
        assert "x-litellm-api-key" not in forwarded
        forwarded_blob = " ".join(f"{name}:{value}" for name, value in forwarded.items())
        assert self.VKEY not in forwarded_blob
        assert "some-distinct-caller-secret-value" not in forwarded_blob

    @pytest.mark.asyncio
    async def test_virtual_key_in_operator_configured_header_is_stripped(self, monkeypatch):
        with mock.patch.dict(  # test-quality-ok: general_settings is the real proxy config surface for litellm_key_header_name; no injection seam exists on this route
            "litellm.proxy.proxy_server.general_settings",
            {"litellm_key_header_name": "x-company-key"},
        ):
            raised, forwarded = await self._run(
                monkeypatch,
                [
                    (b"x-company-key", f"Bearer {self.VKEY}".encode()),
                    (b"x-goog-api-key", b"AIza-real-google-api-key"),
                    (b"content-type", b"application/json"),
                ],
            )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-goog-api-key") == "AIza-real-google-api-key"
        assert "x-company-key" not in forwarded
        assert self.VKEY not in " ".join(f"{name}:{value}" for name, value in forwarded.items())

    @pytest.mark.asyncio
    async def test_virtual_key_in_operator_configured_header_alone_is_rejected(self, monkeypatch):
        with mock.patch.dict(  # test-quality-ok: general_settings is the real proxy config surface for litellm_key_header_name; no injection seam exists on this route
            "litellm.proxy.proxy_server.general_settings",
            {"litellm_key_header_name": "x-company-key"},
        ):
            raised, forwarded = await self._run(
                monkeypatch,
                [
                    (b"x-company-key", f"Bearer {self.VKEY}".encode()),
                    (b"content-type", b"application/json"),
                ],
            )
        assert forwarded is None, "a virtual key in the custom auth header must not satisfy the gate nor be forwarded"
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    async def test_virtual_key_in_pass_through_configured_header_is_dropped_and_rejected(self, monkeypatch):
        with mock.patch.dict(  # test-quality-ok: general_settings is the real proxy config surface for pass_through_endpoints; no injection seam exists on this route
            "litellm.proxy.proxy_server.general_settings",
            {"pass_through_endpoints": [{"headers": {"litellm_user_api_key": "x-company-key"}}]},
        ):
            raised, forwarded = await self._run(
                monkeypatch,
                [
                    (b"x-company-key", f"Bearer {self.VKEY}".encode()),
                    (b"content-type", b"application/json"),
                ],
            )
        assert forwarded is None, "a virtual key in the pass-through key header must be dropped, not forwarded"
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    async def test_authenticated_authorization_is_stripped_over_a_lower_precedence_pass_through_header(
        self, monkeypatch
    ):
        with mock.patch.dict(  # test-quality-ok: general_settings is the real proxy config surface for pass_through_endpoints; no injection seam exists on this route
            "litellm.proxy.proxy_server.general_settings",
            {"pass_through_endpoints": [{"headers": {"litellm_user_api_key": "x-company-key"}}]},
        ):
            raised, forwarded = await self._run(
                monkeypatch,
                [
                    (b"authorization", f"Bearer {self.VKEY}".encode()),
                    (b"x-company-key", b"sk-decoy-lower-precedence-value"),
                    (b"x-goog-api-key", b"AIza-real-google-api-key"),
                    (b"content-type", b"application/json"),
                ],
            )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-goog-api-key") == "AIza-real-google-api-key"
        assert "authorization" not in forwarded, (
            "Authorization authenticated (higher precedence) so its key must be stripped"
        )
        assert "x-company-key" not in forwarded
        assert self.VKEY not in " ".join(f"{name}:{value}" for name, value in forwarded.items())

    @pytest.mark.asyncio
    async def test_virtual_key_in_mapped_route_litellm_user_api_key_header_is_stripped(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"litellm_user_api_key", self.VKEY.encode()),
                (b"authorization", b"Bearer ya29.byo-google-oauth"),
                (b"x-goog-api-key", b"AIza-real-google-api-key"),
                (b"content-type", b"application/json"),
            ],
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-goog-api-key") == "AIza-real-google-api-key"
        assert forwarded.get("authorization") == "Bearer ya29.byo-google-oauth"
        assert "litellm_user_api_key" not in forwarded
        assert self.VKEY not in " ".join(f"{name}:{value}" for name, value in forwarded.items())

    @pytest.mark.asyncio
    async def test_virtual_key_in_mapped_route_litellm_user_api_key_header_alone_is_rejected(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"litellm_user_api_key", self.VKEY.encode()),
                (b"content-type", b"application/json"),
            ],
        )
        assert forwarded is None, (
            "a virtual key in the mapped-route litellm_user_api_key header must be dropped, not forwarded"
        )
        assert raised is not None and raised.status_code == 401

    GOOGLE_OAUTH_TOKEN = "ya29.byo-google-oauth-token"

    LITELLM_JWT_CLAIMS = MappingProxyType({"sub": "jwt-subject", "iss": "https://idp.example.com"})
    LITELLM_JWT = _unsigned_jwt(LITELLM_JWT_CLAIMS)
    GOOGLE_SERVICE_ACCOUNT_JWT = _unsigned_jwt(
        {
            "sub": "vertex-caller@my-proj.iam.gserviceaccount.com",
            "iss": "vertex-caller@my-proj.iam.gserviceaccount.com",
            "aud": "https://aiplatform.googleapis.com/",
        }
    )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("master_key", "authenticated"),
        [
            pytest.param(
                SHARED_MASTER_KEY,
                UserAPIKeyAuth(api_key="best-api-key-ever", user_role=LitellmUserRoles.PROXY_ADMIN),
                id="custom-auth-returning-its-own-identifier",
            ),
            pytest.param(
                SHARED_MASTER_KEY,
                UserAPIKeyAuth(api_key=None, user_id="jwt-subject", jwt_claims=dict(LITELLM_JWT_CLAIMS)),
                id="jwt-auth",
            ),
            pytest.param(None, UserAPIKeyAuth(api_key=GOOGLE_OAUTH_TOKEN), id="no-master-key-echoes-raw-header"),
        ],
    )
    async def test_google_token_in_authorization_is_forwarded_when_auth_did_not_consume_it(
        self, monkeypatch, master_key: str | None, authenticated: UserAPIKeyAuth
    ):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"authorization", f"Bearer {self.GOOGLE_OAUTH_TOKEN}".encode()),
                (b"content-type", b"application/json"),
            ],
            authenticated=authenticated,
            master_key=master_key,
        )
        assert raised is None, f"the caller's own Google token must not be mistaken for a LiteLLM key: {raised}"
        assert forwarded is not None
        assert forwarded.get("authorization") == f"Bearer {self.GOOGLE_OAUTH_TOKEN}"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("credential", "authenticated"),
        [
            pytest.param(
                "modified_key", UserAPIKeyAuth(api_key="modified_key"), id="custom-auth-echoing-opaque-credential"
            ),
            pytest.param(
                LITELLM_JWT,
                UserAPIKeyAuth(api_key=LITELLM_JWT, user_id="jwt-subject"),
                id="custom-auth-echoing-jwt",
            ),
            pytest.param(
                LITELLM_JWT,
                UserAPIKeyAuth(api_key=None, user_id="jwt-subject", jwt_claims=dict(LITELLM_JWT_CLAIMS)),
                id="jwt-auth",
            ),
            pytest.param(
                LITELLM_JWT,
                UserAPIKeyAuth(
                    api_key=None,
                    user_id="jwt-subject",
                    jwt_claims={
                        **LITELLM_JWT_CLAIMS,
                        "_litellm_jwt_issuer": "https://idp.example.com",
                        "_litellm_user_id": "jwt-subject",
                    },
                ),
                id="multi-issuer-jwt-auth-normalized-claims",
            ),
        ],
    )
    async def test_non_sk_litellm_credential_that_authenticated_is_rejected_not_forwarded(
        self, monkeypatch, credential: str, authenticated: UserAPIKeyAuth
    ):
        raised, forwarded = await self._run(
            monkeypatch,
            [(b"authorization", f"Bearer {credential}".encode()), (b"content-type", b"application/json")],
            authenticated=authenticated,
        )
        assert forwarded is None, "the credential that authenticated the caller must never reach the upstream forwarder"
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    async def test_jwt_authenticated_caller_keeps_a_different_byo_google_jwt(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"x-litellm-api-key", self.LITELLM_JWT.encode()),
                (b"authorization", f"Bearer {self.GOOGLE_SERVICE_ACCOUNT_JWT}".encode()),
                (b"content-type", b"application/json"),
            ],
            authenticated=UserAPIKeyAuth(api_key=None, user_id="jwt-subject", jwt_claims=dict(self.LITELLM_JWT_CLAIMS)),
        )
        assert raised is None, f"a Google JWT that is not the one that authenticated must keep flowing: {raised}"
        assert forwarded is not None
        assert forwarded.get("authorization") == f"Bearer {self.GOOGLE_SERVICE_ACCOUNT_JWT}"
        assert "x-litellm-api-key" not in forwarded

    @pytest.mark.asyncio
    async def test_master_key_in_authorization_alone_is_rejected(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"authorization", f"Bearer {self.MASTER_KEY}".encode()),
                (b"content-type", b"application/json"),
            ],
            authenticated=UserAPIKeyAuth(
                api_key=LITELLM_PROXY_MASTER_KEY_ALIAS, user_role=LitellmUserRoles.PROXY_ADMIN
            ),
        )
        assert forwarded is None, "the master key must never reach the upstream forwarder"
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    async def test_master_key_is_stripped_and_byo_x_goog_api_key_forwards(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"authorization", f"Bearer {self.MASTER_KEY}".encode()),
                (b"x-goog-api-key", b"AIza-real-google-api-key"),
                (b"content-type", b"application/json"),
            ],
            authenticated=UserAPIKeyAuth(
                api_key=LITELLM_PROXY_MASTER_KEY_ALIAS, user_role=LitellmUserRoles.PROXY_ADMIN
            ),
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-goog-api-key") == "AIza-real-google-api-key"
        assert "authorization" not in forwarded
        assert self.MASTER_KEY not in " ".join(f"{name}:{value}" for name, value in forwarded.items())


class TestAnthropicPassthroughVirtualKeyLeak:
    VKEY = "sk-litellm-victim-key"
    PROXY_KEY = "sk-ant-api03-proxy-configured-key"
    ENDPOINT = "v1/messages"

    async def _run(
        self,
        monkeypatch,
        headers: list[tuple[bytes, bytes]],
        authenticated: UserAPIKeyAuth | None = None,
        master_key: str | None = SHARED_MASTER_KEY,
        proxy_api_key: str | None = None,
    ) -> tuple[HTTPException | None, dict | None]:
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import HttpPassThroughEndpointHelpers
        from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import (
            PassthroughEndpointRouter,
        )

        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", master_key)
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
        if proxy_api_key is None:
            monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        else:
            monkeypatch.setenv("ANTHROPIC_API_KEY", proxy_api_key)
        caller: Final = authenticated if authenticated is not None else UserAPIKeyAuth(api_key=self.VKEY)

        async def receive():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": f"/anthropic/{self.ENDPOINT}",
                "headers": headers,
                "query_string": b"",
            },
            receive=receive,
        )

        captured: dict = {}

        def fake_create_pass_through_route(**kwargs):
            captured.update(kwargs)
            return AsyncMock(return_value={"status": "success"})

        module = "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints"
        monkeypatch.setattr(f"{module}.passthrough_endpoint_router", PassthroughEndpointRouter(lambda: None))
        raised: HTTPException | None = None
        with (
            mock.patch(f"{module}.create_pass_through_route", side_effect=fake_create_pass_through_route),
            mock.patch(f"{module}.user_api_key_auth", new=AsyncMock(return_value=caller)),
        ):
            try:
                await anthropic_proxy_route(
                    endpoint=self.ENDPOINT,
                    request=request,
                    fastapi_response=Response(),
                    user_api_key_dict=caller,
                )
            except HTTPException as exc:
                raised = exc

        if not captured:
            return raised, None
        upstream: Final = HttpPassThroughEndpointHelpers.forward_headers_from_request(
            request_headers=dict(request.headers),
            headers=dict(captured["custom_headers"] or {}),
            forward_headers=captured.get("_forward_headers", False),
        )
        return raised, upstream

    @staticmethod
    def _blob(forwarded: dict) -> str:
        return " ".join(f"{name}:{value}" for name, value in forwarded.items())

    @pytest.mark.asyncio
    async def test_authorization_bearer_virtual_key_is_rejected_not_forwarded(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [(b"authorization", f"Bearer {self.VKEY}".encode()), (b"content-type", b"application/json")],
        )
        assert forwarded is None, "credential-less request must never reach the upstream forwarder"
        assert raised is not None and raised.status_code == 401
        assert "ANTHROPIC_API_KEY" in str(raised.detail) and "use_in_pass_through" in str(raised.detail)

    @pytest.mark.asyncio
    async def test_x_api_key_virtual_key_is_rejected_not_forwarded(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [(b"x-api-key", self.VKEY.encode()), (b"content-type", b"application/json")],
        )
        assert forwarded is None, "a virtual key that authenticated via x-api-key must be stripped, not forwarded"
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    async def test_x_litellm_api_key_virtual_key_is_rejected_not_forwarded(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [(b"x-litellm-api-key", self.VKEY.encode()), (b"content-type", b"application/json")],
        )
        assert forwarded is None, "credential-less request must never reach the upstream forwarder"
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    async def test_master_key_in_authorization_is_rejected_not_forwarded(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"authorization", f"Bearer {SHARED_MASTER_KEY}".encode()),
                (b"content-type", b"application/json"),
            ],
            authenticated=UserAPIKeyAuth(api_key=SHARED_MASTER_KEY, user_role=LitellmUserRoles.PROXY_ADMIN),
        )
        assert forwarded is None, "the master key must never reach Anthropic"
        assert raised is not None and raised.status_code == 401

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("header", "value"),
        [
            pytest.param(b"x-api-key", b"sk-ant-api03-callers-own-key", id="x-api-key"),
            pytest.param(b"authorization", b"Bearer sk-ant-api03-callers-own-key", id="authorization"),
        ],
    )
    async def test_without_a_master_key_the_callers_own_anthropic_key_still_forwards(
        self, monkeypatch, header: bytes, value: bytes
    ):
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
        monkeypatch.setattr("litellm.proxy.proxy_server.user_custom_auth", None)
        raised, forwarded = await self._run(
            monkeypatch,
            [(header, value), (b"anthropic-version", b"2023-06-01"), (b"content-type", b"application/json")],
            authenticated=UserAPIKeyAuth(
                api_key="sk-ant-api03-callers-own-key", user_role=LitellmUserRoles.INTERNAL_USER
            ),
            master_key=None,
        )
        assert raised is None, (
            "with no master key the proxy authenticated nothing, so nothing of the caller's is a LiteLLM secret"
        )
        assert forwarded is not None
        assert forwarded.get(header.decode()) == value.decode()

    @pytest.mark.asyncio
    async def test_without_a_master_key_a_custom_auth_credential_is_still_stripped(self, monkeypatch):
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
        monkeypatch.setattr("litellm.proxy.proxy_server.user_custom_auth", AsyncMock())
        raised, forwarded = await self._run(
            monkeypatch,
            [(b"authorization", b"Bearer sk-custom-auth-token"), (b"anthropic-version", b"2023-06-01")],
            authenticated=UserAPIKeyAuth(api_key="sk-custom-auth-token", user_role=LitellmUserRoles.INTERNAL_USER),
            master_key=None,
        )
        assert raised is not None and raised.status_code == 401
        assert forwarded is None

    @pytest.mark.asyncio
    async def test_without_a_master_key_an_oauth2_token_is_still_stripped(self, monkeypatch):
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"enable_oauth2_auth": True})
        monkeypatch.setattr("litellm.proxy.proxy_server.user_custom_auth", None)
        raised, forwarded = await self._run(
            monkeypatch,
            [(b"authorization", b"Bearer oauth2-access-token"), (b"anthropic-version", b"2023-06-01")],
            authenticated=UserAPIKeyAuth(api_key="oauth2-access-token", user_role=LitellmUserRoles.INTERNAL_USER),
            master_key=None,
        )
        assert raised is not None and raised.status_code == 401
        assert forwarded is None

    @pytest.mark.asyncio
    async def test_byo_anthropic_oauth_token_still_forwards_without_virtual_key(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"x-litellm-api-key", self.VKEY.encode()),
                (b"authorization", b"Bearer sk-ant-oat01-caller-oauth-token"),
                (b"anthropic-version", b"2023-06-01"),
                (b"content-type", b"application/json"),
            ],
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("authorization") == "Bearer sk-ant-oat01-caller-oauth-token"
        assert forwarded.get("anthropic-version") == "2023-06-01"
        assert "x-litellm-api-key" not in forwarded
        assert self.VKEY not in self._blob(forwarded)

    @pytest.mark.asyncio
    async def test_byo_x_api_key_still_forwards_without_virtual_key(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"authorization", f"Bearer {self.VKEY}".encode()),
                (b"x-api-key", b"sk-ant-api03-caller-own-key"),
                (b"content-type", b"application/json"),
            ],
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-api-key") == "sk-ant-api03-caller-own-key"
        assert "authorization" not in forwarded
        assert self.VKEY not in self._blob(forwarded)

    @pytest.mark.asyncio
    async def test_custom_auth_caller_keeps_own_authorization_token(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [(b"authorization", b"Bearer sk-ant-oat01-caller-oauth-token"), (b"content-type", b"application/json")],
            authenticated=UserAPIKeyAuth(api_key=None),
            master_key=None,
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("authorization") == "Bearer sk-ant-oat01-caller-oauth-token"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "credential_header",
        sorted(SpecialHeaders.litellm_credential_header_names() - {"authorization", "x-api-key", "x-litellm-api-key"}),
    )
    async def test_every_non_anthropic_credential_header_is_dropped_by_name(self, monkeypatch, credential_header):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"x-litellm-api-key", self.VKEY.encode()),
                (b"x-api-key", b"sk-ant-api03-caller-own-key"),
                (credential_header.encode(), b"some-distinct-caller-secret-value"),
                (b"content-type", b"application/json"),
            ],
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-api-key") == "sk-ant-api03-caller-own-key"
        assert credential_header not in forwarded
        assert "x-litellm-api-key" not in forwarded
        assert self.VKEY not in self._blob(forwarded)
        assert "some-distinct-caller-secret-value" not in self._blob(forwarded)

    @pytest.mark.asyncio
    async def test_virtual_key_in_operator_configured_header_is_stripped(self, monkeypatch):
        with mock.patch.dict(  # test-quality-ok: general_settings is the real proxy config surface for litellm_key_header_name; no injection seam exists on this route
            "litellm.proxy.proxy_server.general_settings",
            {"litellm_key_header_name": "x-company-key"},
        ):
            raised, forwarded = await self._run(
                monkeypatch,
                [
                    (b"x-company-key", f"Bearer {self.VKEY}".encode()),
                    (b"x-api-key", b"sk-ant-api03-caller-own-key"),
                    (b"content-type", b"application/json"),
                ],
            )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-api-key") == "sk-ant-api03-caller-own-key"
        assert "x-company-key" not in forwarded
        assert self.VKEY not in self._blob(forwarded)

    @pytest.mark.asyncio
    async def test_proxy_credential_replaces_virtual_key_sent_as_bearer(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"authorization", f"Bearer {self.VKEY}".encode()),
                (b"anthropic-version", b"2023-06-01"),
                (b"content-type", b"application/json"),
            ],
            proxy_api_key=self.PROXY_KEY,
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-api-key") == self.PROXY_KEY
        assert "authorization" not in forwarded
        assert forwarded.get("anthropic-version") == "2023-06-01"
        assert self.VKEY not in self._blob(forwarded)

    @pytest.mark.asyncio
    async def test_proxy_credential_replaces_virtual_key_sent_as_x_api_key(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [(b"x-api-key", self.VKEY.encode()), (b"content-type", b"application/json")],
            proxy_api_key=self.PROXY_KEY,
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-api-key") == self.PROXY_KEY
        assert self.VKEY not in self._blob(forwarded)

    @pytest.mark.asyncio
    async def test_proxy_credential_wins_over_callers_own_x_api_key(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"x-litellm-api-key", self.VKEY.encode()),
                (b"x-api-key", b"sk-ant-api03-caller-own-key"),
                (b"content-type", b"application/json"),
            ],
            proxy_api_key=self.PROXY_KEY,
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("x-api-key") == self.PROXY_KEY
        assert "sk-ant-api03-caller-own-key" not in self._blob(forwarded)

    @pytest.mark.asyncio
    async def test_x_pass_and_hop_by_hop_handling_is_unchanged(self, monkeypatch):
        raised, forwarded = await self._run(
            monkeypatch,
            [
                (b"authorization", f"Bearer {self.VKEY}".encode()),
                (b"x-pass-anthropic-beta", b"interleaved-thinking-2025-05-14"),
                (b"x-pass-authorization", b"Bearer smuggled"),
                (b"content-length", b"2"),
                (b"host", b"proxy.internal"),
                (b"accept-encoding", b"br"),
                (b"user-agent", b"curl/8.7.1"),
            ],
            proxy_api_key=self.PROXY_KEY,
        )
        assert raised is None
        assert forwarded is not None
        assert forwarded.get("anthropic-beta") == "interleaved-thinking-2025-05-14"
        assert forwarded.get("user-agent") == "curl/8.7.1"
        assert "authorization" not in forwarded
        assert "content-length" not in forwarded
        assert "host" not in forwarded
        assert "accept-encoding" not in forwarded


class TestVertexPassthroughDefaultLocationOnShortRoutes:
    PROJECT = "test-project"
    SHORT_ROUTE = "publishers/google/models/gemini-2.5-flash:generateContent"

    @staticmethod
    def _forwarder() -> Mock:
        return Mock(return_value=AsyncMock(return_value={"status": "success"}))

    async def _forward(
        self,
        monkeypatch,
        endpoint: str,
        default_config: dict | None,
        headers: list[tuple[bytes, bytes]],
        forwarder: Mock,
    ) -> None:
        from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import (
            PassthroughEndpointRouter,
        )

        async def receive():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        request: Final = Request(
            {
                "type": "http",
                "method": "POST",
                "path": f"/vertex_ai/{endpoint}",
                "headers": headers,
                "query_string": b"",
            },
            receive=receive,
        )
        router: Final = PassthroughEndpointRouter()
        if default_config is not None:
            router.set_default_vertex_config(dict(default_config))
        module: Final = "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints"
        monkeypatch.setattr(f"{module}.passthrough_endpoint_router", router)
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
        mock_credentials: Final = Mock()
        mock_credentials.token = "test-token"
        caller: Final = UserAPIKeyAuth(api_key="test-key")
        with (
            mock.patch(  # test-quality-ok: the route mints its Google token through its own VertexBase, nothing injects the credential loader
                "litellm.llms.vertex_ai.vertex_llm_base.VertexBase.load_auth",
                return_value=(mock_credentials, self.PROJECT),
            ),
            mock.patch(f"{module}.create_pass_through_route", new=forwarder),
            mock.patch(f"{module}.user_api_key_auth", new=AsyncMock(return_value=caller)),
        ):
            await vertex_proxy_route(
                endpoint=endpoint,
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=caller,
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("endpoint", "location", "expected_target"),
        [
            (
                SHORT_ROUTE,
                "global",
                "https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/" + SHORT_ROUTE,
            ),
            (
                f"v1/{SHORT_ROUTE}",
                "global",
                "https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/" + SHORT_ROUTE,
            ),
            (
                f"v1beta1/{SHORT_ROUTE}",
                "global",
                "https://aiplatform.googleapis.com/v1beta1/projects/test-project/locations/global/" + SHORT_ROUTE,
            ),
            (
                SHORT_ROUTE,
                "us-central1",
                "https://us-central1-aiplatform.googleapis.com/v1/projects/test-project/locations/us-central1/"
                + SHORT_ROUTE,
            ),
        ],
    )
    async def test_default_vertex_config_location_fills_routes_without_project_and_location(
        self, monkeypatch, endpoint, location, expected_target
    ):
        forwarder: Final = self._forwarder()
        await self._forward(
            monkeypatch,
            endpoint,
            {"vertex_project": self.PROJECT, "vertex_location": location, "vertex_credentials": "test-creds"},
            [(b"content-type", b"application/json"), (b"authorization", b"Bearer test-key")],
            forwarder,
        )
        forwarded: Final = forwarder.call_args.kwargs
        assert str(forwarded["target"]) == expected_target
        assert forwarded["custom_headers"]["Authorization"] == "Bearer test-token"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("default_config", "headers"),
        [
            (None, [(b"content-type", b"application/json"), (b"authorization", b"Bearer ya29.byo-google-oauth")]),
            (
                {"vertex_project": PROJECT, "vertex_credentials": "test-creds"},
                [(b"content-type", b"application/json"), (b"authorization", b"Bearer test-key")],
            ),
        ],
    )
    async def test_no_location_anywhere_is_a_400_not_a_500(self, monkeypatch, default_config, headers):
        forwarder: Final = self._forwarder()
        with pytest.raises(HTTPException) as raised:
            await self._forward(monkeypatch, self.SHORT_ROUTE, default_config, headers, forwarder)
        forwarder.assert_not_called()
        assert raised.value.status_code == 400
        assert "/projects/<project>/locations/<location>/" in str(raised.value.detail)
        assert "default_vertex_config" in str(raised.value.detail)


class TestGetAzureAISearchIndexFromEndpoint:
    """The operable index is only the segment right after ``indexes``.

    A doc-write path ends in ``.../docs/index``; the trailing ``index`` must not
    be mistaken for the target, otherwise a caller could be authorized on one
    index while Azure applies the write to another.
    """

    @pytest.mark.parametrize(
        "endpoint, expected",
        [
            ("indexes/my-index/docs/index", "my-index"),
            ("indexes/my-index/docs/search", "my-index"),
            ("indexes/my-index", "my-index"),
            ("indexes/my-index?api-version=2024-07-01", "my-index"),
            ("/indexes/my-index/docs/index", "my-index"),
            ("indexes/victim/docs/index", "victim"),
            ("openai/deployments/gpt-4o/chat/completions", None),
            ("indexes", None),
            ("indexes/", None),
        ],
    )
    def test_extracts_positional_index_only(self, endpoint, expected):
        assert get_azure_ai_search_index_from_endpoint(endpoint) == expected


class TestAzureProxyRouteCrossIndexAuthorization:
    """Regression tests: the passthrough must authorize the index that the request
    actually targets (the ``/indexes/{name}`` segment), never a different segment
    that merely happens to match a managed index the caller can access.
    """

    def _request(self, method: str, path: str) -> MagicMock:
        request = MagicMock(spec=Request)
        request.method = method
        request.headers = {"content-type": "application/json"}
        request.url = MagicMock()
        request.url.path = path
        return request

    @pytest.mark.asyncio
    async def test_authorizes_the_targeted_index(self):
        index_object = MagicMock()
        index_object.litellm_params.vector_store_name = "my-store"
        index_object.litellm_params.vector_store_index = "my-real-index"
        vector_store = {"litellm_params": {"api_base": "https://svc.search.windows.net"}}

        with (
            patch("litellm.proxy.proxy_server.llm_router", MagicMock()),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_passthrough_request_using_router_model",
                return_value=False,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_vector_stores_config"
            ) as mock_get_config,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_allowed_to_call_vector_store_endpoint"
            ) as mock_is_allowed,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.assert_user_can_access_vector_store",
                new=AsyncMock(),
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.BaseOpenAIPassThroughHandler.base_openai_pass_through_handler",
                new=AsyncMock(return_value=Response()),
            ),
            patch.object(litellm, "vector_store_index_registry") as mock_index_registry,
            patch.object(litellm, "vector_store_registry") as mock_vector_registry,
        ):
            mock_get_config.return_value.get_auth_credentials.return_value = {"headers": {"api-key": "k"}}
            mock_index_registry.is_vector_store_index.side_effect = lambda vector_store_index_name: (
                vector_store_index_name == "my-index"
            )
            mock_index_registry.get_vector_store_index_by_name.return_value = index_object
            mock_vector_registry.get_litellm_managed_vector_store_from_registry_by_name.return_value = vector_store

            await azure_proxy_route(
                endpoint="indexes/my-index/docs/index",
                request=self._request("POST", "/azure_ai/indexes/my-index/docs/index"),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            )

            mock_is_allowed.assert_called_once()
            assert mock_is_allowed.call_args.kwargs["index_name"] == "my-index"
            mock_index_registry.get_vector_store_index_by_name.assert_called_once_with(
                vector_store_index_name="my-index"
            )

    @pytest.mark.asyncio
    async def test_trailing_index_segment_does_not_authorize_a_different_index(self):
        with (
            patch("litellm.proxy.proxy_server.llm_router", MagicMock()),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_passthrough_request_using_router_model",
                return_value=False,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_allowed_to_call_vector_store_endpoint"
            ) as mock_is_allowed,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_secret_str",
                return_value="https://azure-openai.example.com",
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
                return_value="azure-key",
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.BaseOpenAIPassThroughHandler.base_openai_pass_through_handler",
                new=AsyncMock(return_value=Response()),
            ) as mock_handler,
            patch.object(litellm, "vector_store_index_registry") as mock_index_registry,
        ):
            mock_index_registry.is_vector_store_index.side_effect = lambda vector_store_index_name: (
                vector_store_index_name == "index"
            )

            await azure_proxy_route(
                endpoint="indexes/victim/docs/index",
                request=self._request("POST", "/azure_ai/indexes/victim/docs/index"),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=MagicMock(spec=UserAPIKeyAuth),
            )

            mock_is_allowed.assert_not_called()
            mock_handler.assert_awaited_once()
            assert mock_handler.await_args.kwargs["custom_llm_provider"] == litellm.LlmProviders.AZURE


@pytest.fixture
def azure_ai_search_virtual_index_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[[UserAPIKeyAuth], TestClient]]:
    from litellm.proxy import proxy_server
    from litellm.types.vector_stores import IndexCreateLiteLLMParams, LiteLLM_ManagedVectorStoreIndex
    from litellm.vector_stores.vector_store_registry import VectorStoreIndexRegistry, VectorStoreRegistry

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=[]))
    monkeypatch.setattr(
        litellm,
        "vector_store_index_registry",
        VectorStoreIndexRegistry(
            vector_store_indexes=[
                LiteLLM_ManagedVectorStoreIndex(
                    id="idx-1",
                    index_name="virtual-idx",
                    litellm_params=IndexCreateLiteLLMParams(vector_store_index="real-idx", vector_store_name="search"),
                )
            ]
        ),
    )
    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        VectorStoreRegistry(
            vector_stores=[
                {
                    "vector_store_id": "can-be-anything",
                    "vector_store_name": "search",
                    "custom_llm_provider": "azure_ai",
                    "litellm_params": {
                        "vector_store_name": "search",
                        "api_base": "https://svc.search.windows.net",
                        "api_key": "search-admin-key",
                    },
                }
            ]
        ),
    )

    def client_as(caller: UserAPIKeyAuth) -> TestClient:
        monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: caller)
        return TestClient(proxy_server.app)

    yield client_as


DEVELOPER_KEY_ON_VIRTUAL_INDEX: Final = UserAPIKeyAuth(
    api_key="sk-developer",
    metadata={"allowed_vector_store_indexes": [{"index_name": "virtual-idx", "index_permissions": ["read", "write"]}]},
)


@pytest.mark.parametrize(
    "method, path, body, upstream_path",
    [
        ("POST", "indexes/virtual-idx/docs/search", {"search": "refund"}, "/indexes/real-idx/docs/search"),
        (
            "POST",
            "indexes/virtual-idx/docs/index",
            {"value": [{"@search.action": "upload", "id": "1", "content": "refund policy"}]},
            "/indexes/real-idx/docs/index",
        ),
        ("GET", "indexes/virtual-idx/docs/$count", None, "/indexes/real-idx/docs/$count"),
        ("GET", "indexes/virtual-idx", None, "/indexes/real-idx"),
        ("GET", "indexes/virtual-idx/docs/virtual-idx", None, "/indexes/real-idx/docs/virtual-idx"),
        (
            "POST",
            "indexes/virtual-idx/docs/search",
            {"search": "*", "name": "virtual-idx"},
            "/indexes/real-idx/docs/search",
        ),
    ],
)
def test_azure_ai_search_virtual_index_reaches_azure_as_the_mapped_index(
    azure_ai_search_virtual_index_client: Callable[[UserAPIKeyAuth], TestClient],
    method: str,
    path: str,
    body: dict[str, object] | None,
    upstream_path: str,
) -> None:
    client: Final = azure_ai_search_virtual_index_client(DEVELOPER_KEY_ON_VIRTUAL_INDEX)
    with respx.mock(assert_all_called=True) as upstream:
        azure: Final = upstream.route(host="svc.search.windows.net").mock(
            return_value=httpx.Response(200, json={"value": []})
        )
        response: Final = client.request(method, f"/azure_ai/{path}?api-version=2024-07-01", json=body)

        assert response.status_code == 200
        sent: Final = azure.calls.last.request
        assert (sent.method, sent.url.path, sent.url.params["api-version"]) == (method, upstream_path, "2024-07-01")
        assert sent.headers["api-key"] == "search-admin-key"
        assert json.loads(sent.content or b"null") == body


@pytest.mark.parametrize(
    "sent_name, upstream_name",
    [("virtual-idx", "real-idx"), ("some-other-idx", "some-other-idx")],
)
def test_azure_ai_search_index_definition_put_names_the_mapped_index(
    azure_ai_search_virtual_index_client: Callable[[UserAPIKeyAuth], TestClient], sent_name: str, upstream_name: str
) -> None:
    client: Final = azure_ai_search_virtual_index_client(
        UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    )
    fields: Final = [{"name": "id", "type": "Edm.String", "key": True}]
    with respx.mock(assert_all_called=True) as upstream:
        azure: Final = upstream.route(host="svc.search.windows.net").mock(
            return_value=httpx.Response(201, json={"name": upstream_name})
        )
        response: Final = client.put(
            "/azure_ai/indexes/virtual-idx?api-version=2024-07-01", json={"name": sent_name, "fields": fields}
        )

        assert response.status_code == 201
        sent: Final = azure.calls.last.request
        assert (sent.method, sent.url.path) == ("PUT", "/indexes/real-idx")
        assert json.loads(sent.content) == {"name": upstream_name, "fields": fields}


@pytest.mark.parametrize(
    "sent_name, upstream_name",
    [("virtual-idx", "real-idx"), ("some-other-idx", "some-other-idx")],
)
def test_azure_ai_search_index_definition_put_in_a_custom_body_names_the_mapped_index(
    azure_ai_search_virtual_index_client: Callable[[UserAPIKeyAuth], TestClient], sent_name: str, upstream_name: str
) -> None:
    client: Final = azure_ai_search_virtual_index_client(
        UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    )
    fields: Final = [{"name": "id", "type": "Edm.String", "key": True}]
    with respx.mock(assert_all_called=True) as upstream:
        azure: Final = upstream.route(host="svc.search.windows.net").mock(
            return_value=httpx.Response(201, json={"name": upstream_name})
        )
        response: Final = client.put(
            "/azure_ai/indexes/virtual-idx?api-version=2024-07-01",
            json={"custom_body": {"name": sent_name, "fields": fields}},
        )

        assert response.status_code == 201, response.text
        sent: Final = azure.calls.last.request
        assert (sent.method, sent.url.path) == ("PUT", "/indexes/real-idx")
        assert json.loads(sent.content) == {"name": upstream_name, "fields": fields}


def test_azure_ai_search_index_delete_on_the_virtual_index_deletes_the_mapped_index(
    azure_ai_search_virtual_index_client: Callable[[UserAPIKeyAuth], TestClient],
) -> None:
    client: Final = azure_ai_search_virtual_index_client(
        UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    )
    with respx.mock(assert_all_called=True) as upstream:
        azure: Final = upstream.route(host="svc.search.windows.net").mock(return_value=httpx.Response(204))
        response: Final = client.delete("/azure_ai/indexes/virtual-idx?api-version=2024-07-01")

        assert response.status_code == 204
        sent: Final = azure.calls.last.request
        assert (sent.method, sent.url.path, sent.headers["api-key"]) == (
            "DELETE",
            "/indexes/real-idx",
            "search-admin-key",
        )


def _serve_proxy_with_vector_store_tables(
    monkeypatch: pytest.MonkeyPatch, index_rows: AsyncMock, store_rows: AsyncMock
) -> TestClient:
    from litellm.proxy import proxy_server

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedvectorstoreindextable.find_many = index_rows
    prisma_client.db.litellm_managedvectorstorestable.find_many = store_rows
    monkeypatch.delenv("AZURE_API_BASE", raising=False)
    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(model_list=[{"model_name": "chat-model", "litellm_params": {"model": "openai/gpt-5.4-mini"}}]),
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setitem(
        proxy_server.app.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="sk-virtual", user_role=LitellmUserRoles.PROXY_ADMIN),
    )
    return TestClient(proxy_server.app)


@pytest.mark.usefixtures("fresh_vector_store_read_throughs")
class TestManagedIndexCreatedOnAnotherReplica:
    """A store from POST /vector_store/new and an index from POST /v1/indexes are only in
    the DB until the periodic registry sync, so every replica has to find both there on
    the first request, including one that booted with no vector stores at all."""

    def test_azure_ai_search_reaches_the_store_on_the_first_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.unit.proxy.conftest import FakeVectorStoreIndexRow, FakeVectorStoreRow

        index_rows: Final = AsyncMock(return_value=[FakeVectorStoreIndexRow("kb-new", "store-made-on-a")])
        store_rows: Final = AsyncMock(
            return_value=[
                FakeVectorStoreRow(
                    "store-made-on-a",
                    "azure_ai",
                    {"api_base": "https://svc.search.windows.net", "api_key": "search-service-key"},
                )
            ]
        )
        client: Final = _serve_proxy_with_vector_store_tables(monkeypatch, index_rows, store_rows)

        with respx.mock(assert_all_called=True) as upstream:
            search: Final = upstream.post("https://svc.search.windows.net/indexes/physical-index/docs/search").mock(
                return_value=httpx.Response(200, json={"value": [{"id": "doc-1"}]})
            )
            response: Final = client.post(
                "/azure_ai/indexes/kb-new/docs/search?api-version=2024-07-01", json={"search": "refund policy"}
            )

        assert (response.status_code, response.json()) == (200, {"value": [{"id": "doc-1"}]})
        index_rows.assert_awaited_once_with()
        assert search.calls.last.request.headers["api-key"] == "search-service-key"
        assert json.loads(search.calls.last.request.content) == {"search": "refund policy"}

    def test_azure_ai_search_on_an_unregistered_index_without_azure_api_base_answers_404_naming_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client: Final = _serve_proxy_with_vector_store_tables(
            monkeypatch, AsyncMock(return_value=[]), AsyncMock(return_value=[])
        )

        with respx.mock(assert_all_mocked=True) as upstream:
            response: Final = client.post(
                "/azure_ai/indexes/kb-never-created/docs/search?api-version=2024-07-01",
                json={"search": "refund policy"},
            )

        assert response.status_code == 404
        assert response.json()["detail"]["error"] == (
            "Azure AI Search index 'kb-never-created' is not registered on this proxy"
        )
        assert upstream.calls.call_count == 0

    def test_azure_ai_search_without_azure_api_base_answers_503_when_the_index_table_read_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client: Final = _serve_proxy_with_vector_store_tables(
            monkeypatch, AsyncMock(side_effect=RuntimeError("db down")), AsyncMock(return_value=[])
        )

        with respx.mock(assert_all_mocked=True) as upstream:
            response: Final = client.post(
                "/azure_ai/indexes/kb-new/docs/search?api-version=2024-07-01", json={"search": "refund policy"}
            )

        assert response.status_code == 503
        assert response.json()["detail"]["error"] == (
            "Could not read vector store index 'kb-new' from the database in time. Retry the request"
        )
        assert upstream.calls.call_count == 0

    def test_azure_ai_search_on_a_relay_proxy_relays_the_index_when_the_index_table_read_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client: Final = _serve_proxy_with_vector_store_tables(
            monkeypatch, AsyncMock(side_effect=RuntimeError("db down")), AsyncMock(return_value=[])
        )
        monkeypatch.setenv("AZURE_API_BASE", "https://relay.search.windows.net")
        monkeypatch.setenv("AZURE_API_KEY", "relay-key")

        with respx.mock(assert_all_called=True) as upstream:
            relayed: Final = upstream.post(url__startswith="https://relay.search.windows.net/").mock(
                return_value=httpx.Response(200, json={"value": [{"id": "doc-relay"}]})
            )
            response: Final = client.post(
                "/azure_ai/indexes/kb-new/docs/search?api-version=2024-07-01", json={"search": "refund policy"}
            )

        assert (response.status_code, response.json()) == (200, {"value": [{"id": "doc-relay"}]})
        assert relayed.calls.last.request.url.path.endswith("/indexes/kb-new/docs/search")

    def test_azure_ai_search_on_a_relay_proxy_relays_an_index_the_table_read_did_not_find(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client: Final = _serve_proxy_with_vector_store_tables(
            monkeypatch, AsyncMock(return_value=[]), AsyncMock(return_value=[])
        )
        monkeypatch.setenv("AZURE_API_BASE", "https://relay.search.windows.net")
        monkeypatch.setenv("AZURE_API_KEY", "relay-key")

        with respx.mock(assert_all_called=True) as upstream:
            relayed: Final = upstream.post(url__startswith="https://relay.search.windows.net/").mock(
                return_value=httpx.Response(200, json={"value": [{"id": "doc-relay"}]})
            )
            response: Final = client.post(
                "/azure_ai/indexes/kb-unmanaged/docs/search?api-version=2024-07-01", json={"search": "refund policy"}
            )

        assert (response.status_code, response.json()) == (200, {"value": [{"id": "doc-relay"}]})
        assert relayed.calls.last.request.url.path.endswith("/indexes/kb-unmanaged/docs/search")

    def test_milvus_search_reaches_the_store_on_the_first_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.unit.proxy.conftest import FakeVectorStoreIndexRow, FakeVectorStoreRow

        client: Final = _serve_proxy_with_vector_store_tables(
            monkeypatch,
            AsyncMock(return_value=[FakeVectorStoreIndexRow("collection-made-on-a", "milvus-store-made-on-a")]),
            AsyncMock(
                return_value=[
                    FakeVectorStoreRow(
                        "milvus-store-made-on-a",
                        "milvus",
                        {"api_base": "https://milvus.example.test", "api_key": "milvus-key"},
                    )
                ]
            ),
        )

        with respx.mock(assert_all_called=True) as upstream:
            search: Final = upstream.post("https://milvus.example.test/vectors/search").mock(
                return_value=httpx.Response(200, json={"code": 0, "data": []})
            )
            response: Final = client.post(
                "/milvus/vectors/search", json={"collectionName": "collection-made-on-a", "data": [[0.1, 0.2]]}
            )

        assert (response.status_code, response.json()) == (200, {"code": 0, "data": []})
        assert search.calls.last.request.headers["authorization"] == "Bearer milvus-key"
        assert json.loads(search.calls.last.request.content)["collectionName"] == "physical-index"

    def test_opensearch_search_reaches_the_store_on_the_first_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.unit.proxy.conftest import FakeVectorStoreIndexRow, FakeVectorStoreRow

        client: Final = _serve_proxy_with_vector_store_tables(
            monkeypatch,
            AsyncMock(return_value=[FakeVectorStoreIndexRow("docs-made-on-a", "opensearch-store-made-on-a")]),
            AsyncMock(
                return_value=[
                    FakeVectorStoreRow(
                        "opensearch-store-made-on-a",
                        "opensearch",
                        {
                            "api_base": f"https://{OPENSEARCH_HOST}",
                            "aws_access_key_id": OPENSEARCH_ACCESS_KEY,
                            "aws_secret_access_key": OPENSEARCH_SECRET_KEY,
                        },
                    )
                ]
            ),
        )

        with respx.mock(assert_all_called=True) as upstream:
            search: Final = upstream.post(f"https://{OPENSEARCH_HOST}/physical-index/_search").mock(
                return_value=httpx.Response(200, json={"hits": {"hits": []}})
            )
            response: Final = client.post(
                "/opensearch/docs-made-on-a/_search",
                content=b'{"query":{"match_all":{}}}',
                headers={"Content-Type": JSON_TYPE},
            )

        assert (response.status_code, response.json()) == (200, {"hits": {"hits": []}})
        assert _verified_sigv4_scope(search.calls.last.request) == ("aoss", "us-east-1")

    def test_milvus_search_answers_503_when_the_index_table_read_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client: Final = _serve_proxy_with_vector_store_tables(
            monkeypatch, AsyncMock(side_effect=RuntimeError("db down")), AsyncMock(return_value=[])
        )

        response: Final = client.post(
            "/milvus/vectors/search", json={"collectionName": "collection-made-on-a", "data": [[0.1, 0.2]]}
        )

        assert response.status_code == 503
        assert response.json()["detail"]["error"] == (
            "Could not read vector store index 'collection-made-on-a' from the database in time. Retry the request"
        )

    def test_opensearch_search_answers_503_when_the_index_table_read_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client: Final = _serve_proxy_with_vector_store_tables(
            monkeypatch, AsyncMock(side_effect=RuntimeError("db down")), AsyncMock(return_value=[])
        )

        response: Final = client.post(
            "/opensearch/docs-made-on-a/_search",
            content=b'{"query":{"match_all":{}}}',
            headers={"Content-Type": JSON_TYPE},
        )

        assert response.status_code == 503
        assert response.json()["detail"]["error"] == (
            "Could not read vector store index 'docs-made-on-a' from the database in time. Retry the request"
        )


class TestAzureProxyRouteServiceLevelIndexCreate:
    """``POST /indexes`` carries no index name, so the managed-index branch cannot
    claim it and it would otherwise reach the generic Azure passthrough on the
    proxy's own credential. The admin-only index management guard has to be
    enforced on the route itself, not just on the permission gate the route skips.
    """

    def _request(self, method: str, path: str) -> MagicMock:
        request = MagicMock(spec=Request)
        request.method = method
        request.headers = {"content-type": "application/json"}
        request.url = MagicMock()
        request.url.path = path
        return request

    @pytest.mark.parametrize(
        "method, endpoint, expected",
        [
            ("POST", "indexes", True),
            ("POST", "indexes?api-version=2024-07-01", True),
            ("POST", "/indexes/", True),
            ("POST", "indexes/my-index", False),
            ("POST", "indexes/my-index/docs/index", False),
            ("GET", "indexes", False),
            ("POST", "openai/deployments/gpt-4o/chat/completions", False),
        ],
    )
    def test_recognizes_service_level_create(self, method, endpoint, expected):
        assert is_azure_ai_search_service_level_index_create(method=method, endpoint=endpoint) is expected

    @pytest.mark.asyncio
    async def test_non_admin_cannot_create_an_index(self):
        with (
            patch("litellm.proxy.proxy_server.llm_router", MagicMock()),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_secret_str",
                return_value="https://svc.search.windows.net",
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.BaseOpenAIPassThroughHandler.base_openai_pass_through_handler",
                new=AsyncMock(return_value=Response()),
            ) as mock_handler,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await azure_proxy_route(
                    endpoint="indexes?api-version=2024-07-01",
                    request=self._request("POST", "/azure_ai/indexes"),
                    fastapi_response=MagicMock(spec=Response),
                    user_api_key_dict=UserAPIKeyAuth(
                        token="sk-team-token",
                        user_role=LitellmUserRoles.INTERNAL_USER,
                    ),
                )

            assert exc_info.value.status_code == 403
            assert "Only proxy admins can create" in exc_info.value.detail
            mock_handler.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_admin_can_still_create_an_index(self):
        with (
            patch("litellm.proxy.proxy_server.llm_router", MagicMock()),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_secret_str",
                return_value="https://svc.search.windows.net",
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router.get_credentials",
                return_value="azure-key",
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.BaseOpenAIPassThroughHandler.base_openai_pass_through_handler",
                new=AsyncMock(return_value=Response()),
            ) as mock_handler,
        ):
            await azure_proxy_route(
                endpoint="indexes?api-version=2024-07-01",
                request=self._request("POST", "/azure_ai/indexes"),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(
                    token="sk-admin-token",
                    user_role=LitellmUserRoles.PROXY_ADMIN,
                ),
            )

            mock_handler.assert_awaited_once()


class TestComprehendMedicalProxyRoute:
    def _mock_request(self, body: object) -> Mock:
        mock_request = Mock()
        mock_request.method = "POST"
        mock_request.json = AsyncMock(return_value=body)
        return mock_request

    @pytest.mark.asyncio
    async def test_signs_and_forwards_detect_entities_v2(self):
        from botocore.credentials import Credentials

        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            comprehend_medical_proxy_route,
        )
        from litellm.types.passthrough_endpoints.pass_through_endpoints import (
            LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY,
            LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY,
        )

        request_body = {"Text": "Patient was prescribed 40mg atorvastatin daily."}
        mock_request = self._mock_request(request_body)
        mock_endpoint_func = AsyncMock(return_value={"Entities": []})

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_secret_str",
                side_effect=lambda secret_name: "us-east-1" if secret_name == "AWS_REGION_NAME" else None,
            ),
            patch(
                "litellm.llms.bedrock.base_aws_llm.BaseAWSLLM.get_credentials",
                return_value=Credentials("test-access-key", "test-secret-key"),
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
                return_value=mock_endpoint_func,
            ) as mock_create_route,
        ):
            result = await comprehend_medical_proxy_route(
                operation="DetectEntitiesV2",
                request=mock_request,
                fastapi_response=Mock(),
                user_api_key_dict=Mock(),
            )

        assert result == {"Entities": []}
        call_kwargs = mock_create_route.call_args.kwargs
        assert call_kwargs["target"] == "https://comprehendmedical.us-east-1.amazonaws.com/"
        assert call_kwargs["custom_llm_provider"] == "comprehendmedical"
        assert "_forward_headers" not in call_kwargs
        signed_headers = dict(call_kwargs["custom_headers"])
        assert signed_headers["X-Amz-Target"] == "ComprehendMedical_20181030.DetectEntitiesV2"
        assert signed_headers["Content-Type"] == "application/x-amz-json-1.1"
        assert signed_headers["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert "/comprehendmedical/aws4_request" in signed_headers["Authorization"]
        assert getattr(mock_request.state, LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY) == request_body
        assert json.loads(getattr(mock_request.state, LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY)) == request_body
        mock_endpoint_func.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "operation",
        [
            "Detect-Entities",
            "Detect/../secrets",
            "",
            "a" * 200,
            "DetectEntities",
            "StartEntitiesDetectionV2Job",
        ],
    )
    async def test_rejects_unsupported_operations(self, operation):
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            comprehend_medical_proxy_route,
        )

        with pytest.raises(HTTPException) as exc_info:
            await comprehend_medical_proxy_route(
                operation=operation,
                request=self._mock_request({"Text": "hi"}),
                fastapi_response=Mock(),
                user_api_key_dict=Mock(),
            )
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [{"Text": "hi", "stream": True}, {"Text": "hi", "stream": False}, ["Text"]])
    async def test_rejects_stream_key_and_non_object_bodies(self, body):
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            comprehend_medical_proxy_route,
        )

        with patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_secret_str",
            return_value="us-east-1",
        ):
            with pytest.raises(HTTPException) as exc_info:
                await comprehend_medical_proxy_route(
                    operation="DetectEntitiesV2",
                    request=self._mock_request(body),
                    fastapi_response=Mock(),
                    user_api_key_dict=Mock(),
                )
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_missing_region_returns_400(self):
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            comprehend_medical_proxy_route,
        )

        with patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_secret_str",
            return_value=None,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await comprehend_medical_proxy_route(
                    operation="DetectPHI",
                    request=self._mock_request({"Text": "hi"}),
                    fastapi_response=Mock(),
                    user_api_key_dict=Mock(),
                )
        assert exc_info.value.status_code == 400

    def test_comprehendmedical_is_a_mapped_pass_through_route(self):
        from litellm.proxy._types import LiteLLMRoutes

        assert "/comprehendmedical" in LiteLLMRoutes.mapped_pass_through_routes.value

    @pytest.mark.asyncio
    async def test_sdk_route_reads_operation_from_x_amz_target(self):
        from botocore.credentials import Credentials

        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            comprehend_medical_sdk_proxy_route,
        )

        mock_request = self._mock_request({"Text": "hi"})
        mock_request.headers = {"x-amz-target": "ComprehendMedical_20181030.DetectPHI"}
        mock_endpoint_func = AsyncMock(return_value={"Entities": []})

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_secret_str",
                side_effect=lambda secret_name: "us-east-1" if secret_name == "AWS_REGION_NAME" else None,
            ),
            patch(
                "litellm.llms.bedrock.base_aws_llm.BaseAWSLLM.get_credentials",
                return_value=Credentials("test-access-key", "test-secret-key"),
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
                return_value=mock_endpoint_func,
            ) as mock_create_route,
        ):
            result = await comprehend_medical_sdk_proxy_route(
                request=mock_request,
                fastapi_response=Mock(),
                user_api_key_dict=Mock(),
            )

        assert result == {"Entities": []}
        signed_headers = dict(mock_create_route.call_args.kwargs["custom_headers"])
        assert signed_headers["X-Amz-Target"] == "ComprehendMedical_20181030.DetectPHI"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "target_header",
        ["", "ComprehendMedical_20181030", "WrongService.DetectPHI", "ComprehendMedical_20181030."],
    )
    async def test_sdk_route_rejects_bad_x_amz_target(self, target_header):
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            comprehend_medical_sdk_proxy_route,
        )

        mock_request = self._mock_request({"Text": "hi"})
        mock_request.headers = {"x-amz-target": target_header}

        with pytest.raises(HTTPException) as exc_info:
            await comprehend_medical_sdk_proxy_route(
                request=mock_request,
                fastapi_response=Mock(),
                user_api_key_dict=Mock(),
            )
        assert exc_info.value.status_code == 400


TRANSCRIBE_UPSTREAM = "https://transcribe.us-west-2.amazonaws.com/"


@pytest.fixture
def transcribe_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from litellm.proxy.proxy_server import app

    monkeypatch.setenv("AWS_REGION_NAME", "us-west-2")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setitem(
        app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual", user_id="user-a")
    )
    monkeypatch.setitem(
        app.dependency_overrides, _proxy_general_settings, lambda: {"transcribe_media_buckets": ["bucket"]}
    )
    yield TestClient(app)


def _owned_job(owner: str | None, status: str = "COMPLETED") -> dict[str, object]:
    tags = {"Tags": [{"Key": "litellm-owner", "Value": owner}]} if owner is not None else {}
    return {"TranscriptionJob": {"TranscriptionJobName": "litellm-job-1", "TranscriptionJobStatus": status, **tags}}


class TestTranscribeProxyRoute:
    START_JOB_BODY: Final = MappingProxyType(
        {
            "TranscriptionJobName": "litellm-job-1",
            "LanguageCode": "en-US",
            "Media": {"MediaFileUri": "s3://bucket/audio.wav"},
        }
    )
    OWNER_TAG: Final = MappingProxyType({"Key": "litellm-owner", "Value": "user-a"})

    def test_signs_and_forwards_start_transcription_job(self, transcribe_client: TestClient) -> None:
        upstream_body = {
            "TranscriptionJob": {"TranscriptionJobName": "litellm-job-1", "TranscriptionJobStatus": "IN_PROGRESS"}
        }
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM).mock(return_value=httpx.Response(200, json=upstream_body))
            response = transcribe_client.post(
                "/transcribe/StartTranscriptionJob",
                json=dict(self.START_JOB_BODY),
                headers={"Authorization": "Bearer sk-virtual"},
            )

        assert (response.status_code, response.json()) == (200, upstream_body)
        targets = [call.request.headers["x-amz-target"] for call in route.calls]
        assert targets[0] == "Transcribe.StartTranscriptionJob"
        assert set(targets[1:]) <= {"Transcribe.GetTranscriptionJob"}
        sent = route.calls[0].request
        assert json.loads(sent.content) == {**dict(self.START_JOB_BODY), "Tags": [dict(self.OWNER_TAG)]}
        assert sent.headers["content-type"] == "application/x-amz-json-1.1"
        assert sent.headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=test-access-key/")
        assert "/us-west-2/transcribe/aws4_request" in sent.headers["authorization"]
        assert "x-amz-date" in sent.headers

    @pytest.mark.parametrize(
        "body, member",
        [
            ({"Media": {"MediaFileUri": "s3://other-tenant/audio.wav"}}, "Media.MediaFileUri"),
            ({"OutputBucketName": "other-tenant"}, "OutputBucketName"),
            ({"DataAccessRoleArn": "arn:aws:iam::123456789012:role/reader"}, "DataAccessRoleArn"),
        ],
    )
    def test_storage_outside_the_listed_buckets_is_refused_before_signing(
        self, transcribe_client: TestClient, body: dict[str, object], member: str
    ) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM)
            response = transcribe_client.post(
                "/transcribe/StartTranscriptionJob", json={**dict(self.START_JOB_BODY), **body}
            )

        assert response.status_code == 403
        assert member in response.json()["detail"]
        assert not route.called

    def test_start_needs_a_bucket_list_unless_the_caller_is_a_proxy_admin(
        self, transcribe_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.proxy.proxy_server import app

        monkeypatch.setitem(app.dependency_overrides, _proxy_general_settings, lambda: {})
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM).mock(return_value=httpx.Response(200, json=_owned_job("admin")))
            refused = transcribe_client.post("/transcribe/StartTranscriptionJob", json=dict(self.START_JOB_BODY))
            monkeypatch.setitem(
                app.dependency_overrides,
                user_api_key_auth,
                lambda: UserAPIKeyAuth(api_key="sk-admin", user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
            )
            allowed = transcribe_client.post("/transcribe/StartTranscriptionJob", json=dict(self.START_JOB_BODY))

        assert refused.status_code == 403
        assert "transcribe_media_buckets" in refused.json()["detail"]
        assert allowed.status_code == 200
        assert route.calls[0].request.headers["x-amz-target"] == "Transcribe.StartTranscriptionJob"

    def test_the_caller_cannot_forge_the_owner_tag(self, transcribe_client: TestClient) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM)
            response = transcribe_client.post(
                "/transcribe/StartTranscriptionJob",
                json={**dict(self.START_JOB_BODY), "Tags": [{"Key": "litellm-owner", "Value": "user-b"}]},
            )

        assert response.status_code == 400
        assert "litellm-owner" in response.json()["detail"]
        assert not route.called

    def test_sdk_route_reads_operation_from_x_amz_target_and_resigns(self, transcribe_client: TestClient) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM).mock(return_value=httpx.Response(200, json=_owned_job("user-a")))
            response = transcribe_client.post(
                "/transcribe",
                json={"TranscriptionJobName": "litellm-job-1"},
                headers={
                    "Authorization": "AWS4-HMAC-SHA256 Credential=sk-virtual/20260101/us-west-2/transcribe/aws4_request",
                    "X-Amz-Target": "Transcribe.GetTranscriptionJob",
                    "Content-Type": "application/x-amz-json-1.1",
                },
            )

        assert (response.status_code, response.json()) == (200, _owned_job("user-a"))
        assert [call.request.headers["x-amz-target"] for call in route.calls] == ["Transcribe.GetTranscriptionJob"] * 2
        sent = route.calls.last.request
        assert "Credential=test-access-key/" in sent.headers["authorization"]
        assert "sk-virtual" not in sent.headers["authorization"]

    @pytest.mark.parametrize("operation", ["GetTranscriptionJob", "DeleteTranscriptionJob"])
    @pytest.mark.parametrize("owner", ["user-b", None])
    def test_jobs_started_by_others_are_not_reachable(
        self, transcribe_client: TestClient, operation: str, owner: str | None
    ) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM).mock(return_value=httpx.Response(200, json=_owned_job(owner)))
            response = transcribe_client.post(
                f"/transcribe/{operation}", json={"TranscriptionJobName": "litellm-job-1"}
            )

        assert response.status_code == 404
        assert [call.request.headers["x-amz-target"] for call in route.calls] == ["Transcribe.GetTranscriptionJob"]

    def test_the_owner_may_delete_the_job(self, transcribe_client: TestClient) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM)
            route.side_effect = [httpx.Response(200, json=_owned_job("user-a")), httpx.Response(200, json={})]
            response = transcribe_client.post(
                "/transcribe/DeleteTranscriptionJob", json={"TranscriptionJobName": "litellm-job-1"}
            )

        assert (response.status_code, response.json()) == (200, {})
        assert [call.request.headers["x-amz-target"] for call in route.calls] == [
            "Transcribe.GetTranscriptionJob",
            "Transcribe.DeleteTranscriptionJob",
        ]

    @pytest.mark.parametrize("operation", ["ListTranscriptionJobs", "ListVocabularies", "DeleteVocabulary"])
    def test_account_wide_operations_need_a_proxy_admin(self, transcribe_client: TestClient, operation: str) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM)
            response = transcribe_client.post(f"/transcribe/{operation}", json={})

        assert response.status_code == 403
        assert operation in response.json()["detail"]
        assert not route.called

    def test_a_proxy_admin_reaches_account_wide_operations(
        self, transcribe_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.proxy._types import LitellmUserRoles
        from litellm.proxy.proxy_server import app

        monkeypatch.setitem(
            app.dependency_overrides,
            user_api_key_auth,
            lambda: UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post(TRANSCRIBE_UPSTREAM).mock(
                return_value=httpx.Response(200, json={"TranscriptionJobSummaries": []})
            )
            response = transcribe_client.post("/transcribe/ListTranscriptionJobs", json={})

        assert (response.status_code, response.json()) == (200, {"TranscriptionJobSummaries": []})

    def test_upstream_error_status_and_body_are_returned(self, transcribe_client: TestClient) -> None:
        aws_error = {"__type": "BadRequestException", "Message": "The requested job couldn't be found."}
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post(TRANSCRIBE_UPSTREAM).mock(return_value=httpx.Response(400, json=aws_error))
            response = transcribe_client.post(
                "/transcribe/StartTranscriptionJob",
                json={**dict(self.START_JOB_BODY), "TranscriptionJobName": "missing"},
            )

        assert (response.status_code, response.json()) == (400, aws_error)

    @pytest.mark.parametrize(
        "operation",
        [
            "Start-Transcription-Job",
            "Transcribe.StartTranscriptionJob",
            "a" * 200,
            "starttranscriptionjob",
            "DetectEntitiesV2",
        ],
    )
    def test_rejects_unsupported_operations_without_calling_aws(
        self, transcribe_client: TestClient, operation: str
    ) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM)
            response = transcribe_client.post(f"/transcribe/{operation}", json={})

        assert response.status_code == 400
        assert "Unsupported Amazon Transcribe operation" in response.json()["detail"]
        assert not route.called

    @pytest.mark.parametrize(
        "raw_body",
        ['{"MaxResults": 5, "stream": true}', '{"MaxResults": 5, "stream": false}', '["x"]', "not json"],
    )
    def test_rejects_bad_bodies_without_calling_aws(self, transcribe_client: TestClient, raw_body: str) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM)
            response = transcribe_client.post(
                "/transcribe/GetTranscriptionJob", content=raw_body, headers={"Content-Type": "application/json"}
            )

        assert response.status_code == 400
        assert not route.called

    def test_missing_region_returns_400_without_calling_aws(
        self, transcribe_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("AWS_REGION_NAME", "AWS_REGION", "AWS_DEFAULT_REGION"):
            monkeypatch.delenv(name, raising=False)
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM)
            response = transcribe_client.post("/transcribe/GetTranscriptionJob", json={})

        assert response.status_code == 400
        assert "AWS region" in response.json()["detail"]
        assert not route.called

    @pytest.mark.parametrize(
        ("operation", "body", "detail_fragment"),
        [
            ("StartMedicalTranscriptionJob", {"MedicalTranscriptionJobName": "j"}, "StartMedicalTranscriptionJob"),
            ("StartCallAnalyticsJob", {"CallAnalyticsJobName": "j"}, "StartCallAnalyticsJob"),
            ("StartMedicalScribeJob", {"MedicalScribeJobName": "j"}, "StartMedicalScribeJob"),
            ("StartTranscriptionJob", {"ContentRedaction": {"RedactionType": "PII"}}, "ContentRedaction"),
            ("StartTranscriptionJob", {"ToxicityDetection": [{"ToxicityCategories": ["ALL"]}]}, "ToxicityDetection"),
            ("StartTranscriptionJob", {"ModelSettings": {"LanguageModelName": "clm"}}, "LanguageModelName"),
        ],
    )
    def test_rejects_unpriced_billable_jobs_without_calling_aws(
        self, transcribe_client: TestClient, operation: str, body: dict[str, object], detail_fragment: str
    ) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM)
            response = transcribe_client.post(f"/transcribe/{operation}", json={**dict(self.START_JOB_BODY), **body})

        assert response.status_code == 400
        assert detail_fragment in response.json()["detail"]
        assert not route.called

    def test_rejects_start_transcription_job_when_the_cost_map_has_no_rate(
        self, transcribe_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delitem(litellm.model_cost, "transcribe/StartTranscriptionJob")
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM)
            response = transcribe_client.post("/transcribe/StartTranscriptionJob", json=dict(self.START_JOB_BODY))

        assert response.status_code == 400
        assert "model cost map" in response.json()["detail"]
        assert not route.called

    @pytest.mark.parametrize("target_header", ["", "Transcribe", "ComprehendMedical_20181030.DetectPHI", "Transcribe."])
    def test_sdk_route_rejects_bad_x_amz_target(self, transcribe_client: TestClient, target_header: str) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(TRANSCRIBE_UPSTREAM)
            response = transcribe_client.post("/transcribe", json={}, headers={"X-Amz-Target": target_header})

        assert response.status_code == 400
        assert "X-Amz-Target" in response.json()["detail"]
        assert not route.called

    def test_transcribe_is_a_mapped_pass_through_route(self) -> None:
        from litellm.proxy._types import LiteLLMRoutes

        assert "/transcribe" in LiteLLMRoutes.mapped_pass_through_routes.value


_AWS_SESSION_TOKEN: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
_BEDROCK_AGENT_RUNTIME_UPSTREAM: Final = "https://bedrock-agent-runtime.us-west-2.amazonaws.com/"


def _canonical_request_of(request: httpx.Request) -> str:
    return (
        f"{request.method}\n{request.url.path}\n\nhost:{request.url.host}\n"
        f"x-amz-security-token:{request.headers['x-amz-security-token']}\n\nhost;x-amz-security-token\n"
        f"{hashlib.sha256(request.content).hexdigest()}"
    )


def _rejecting_the_signature(request: httpx.Request) -> httpx.Response:
    canonical_request: Final = _canonical_request_of(request)
    string_to_sign: Final = (
        "AWS4-HMAC-SHA256\n20261222T072030Z\n20261222/us-west-2/service/aws4_request\n"
        f"{hashlib.sha256(canonical_request.encode()).hexdigest()}"
    )
    return httpx.Response(
        403,
        json={
            "__type": "InvalidSignatureException",
            "message": "The request signature we calculated does not match the signature you provided."
            f"\n\nThe Canonical String for this request should have been\n'{canonical_request}'"
            f"\n\nThe String-to-Sign should have been\n'{string_to_sign}'\n",
        },
        headers={
            "x-amzn-errortype": "InvalidSignatureException:http://internal.amazon.com/coral/com.amazon.coral.service/"
        },
    )


@pytest.mark.parametrize(
    ("route", "body", "upstream_url"),
    (
        pytest.param(
            "/transcribe/StartTranscriptionJob",
            dict(TestTranscribeProxyRoute.START_JOB_BODY),
            TRANSCRIBE_UPSTREAM,
            id="transcribe",
        ),
        pytest.param(
            "/comprehendmedical/DetectEntitiesV2",
            {"Text": "Patient was prescribed 40mg atorvastatin daily."},
            "https://comprehendmedical.us-west-2.amazonaws.com/",
            id="comprehend-medical",
        ),
        pytest.param(
            "/bedrock/knowledgebases/KB1234567/retrieve",
            {"retrievalQuery": {"text": "hi"}},
            f"{_BEDROCK_AGENT_RUNTIME_UPSTREAM}knowledgebases/KB1234567/retrieve",
            id="bedrock-agent-runtime",
        ),
        pytest.param(
            "/bedrock/agents/AGENT1/agentAliases/ALIAS1/sessions/stream-chat-42/text",
            {"inputText": "hi"},
            f"{_BEDROCK_AGENT_RUNTIME_UPSTREAM}agents/AGENT1/agentAliases/ALIAS1/sessions/stream-chat-42/text",
            id="bedrock-agent-runtime-streamed",
        ),
    ),
)
def test_an_aws_signature_rejection_on_an_aws_pass_through_route_keeps_the_signing_details_out_of_the_reply(
    transcribe_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    body: dict[str, object],
    upstream_url: str,
) -> None:
    monkeypatch.setenv("AWS_SESSION_TOKEN", _AWS_SESSION_TOKEN)
    with respx.mock(assert_all_called=True) as upstream:
        aws_route: Final = upstream.post(upstream_url).mock(side_effect=_rejecting_the_signature)
        response: Final = transcribe_client.post(route, json=body)

    sent: Final = aws_route.calls[0].request
    assert sent.headers["x-amz-security-token"] == _AWS_SESSION_TOKEN
    assert response.status_code == 403
    assert response.headers["x-amzn-errortype"].startswith("InvalidSignatureException")
    reply: Final = response.json()
    assert reply["__type"] == "InvalidSignatureException"
    assert reply["message"].startswith("The request signature we calculated does not match")
    assert "should have been\nREDACTED" in reply["message"]
    assert not [
        detail
        for detail in (_AWS_SESSION_TOKEN, hashlib.sha256(sent.content).hexdigest(), "host;x-amz-security-token")
        if detail in response.text
    ]


LIVE_RESOURCE_PATH = "projects/proj-db/locations/global/publishers/google/models/gemini-live-2.5-flash"


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_header", [None, "Content-Type"])
async def test_vertex_http_uses_first_repeated_header_value_and_drops_proxy_header(monkeypatch, configured_header):
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import get_vertex_ai_allowed_incoming_headers

    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"litellm_key_header_name": configured_header})
    request = Request(
        {
            "type": "http",
            "headers": [
                (b"anthropic-beta", b"first"),
                (b"content-type", b"application/json"),
                (b"anthropic-beta", b"second"),
                (b"content-type", b"text/plain"),
            ],
        }
    )

    expected = {"anthropic-beta": "first"}
    if configured_header is None:
        expected["content-type"] = "application/json"
    assert await get_vertex_ai_allowed_incoming_headers(request) == expected


class TestVertexAILiveWebsocketPassthrough:
    def _websocket(self):
        from starlette.websockets import WebSocketState

        websocket = MagicMock()
        websocket.accept = AsyncMock()
        websocket.close = AsyncMock()
        websocket.headers = {}
        websocket.client_state = WebSocketState.CONNECTED
        return websocket

    def _clear_vertex_env(self, monkeypatch):
        monkeypatch.delenv("DEFAULT_VERTEXAI_PROJECT", raising=False)
        monkeypatch.delenv("DEFAULT_VERTEXAI_LOCATION", raising=False)
        monkeypatch.delenv("DEFAULT_GOOGLE_APPLICATION_CREDENTIALS", raising=False)

    @pytest.mark.asyncio
    async def test_uses_db_deployment_credentials_without_query_params(self, monkeypatch):
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as passthrough_module,
        )

        llm_router = litellm.Router(
            model_list=[
                {
                    "model_name": "gemini-live",
                    "litellm_params": {
                        "model": "vertex_ai/gemini-live-2.5-flash",
                        "use_in_pass_through": True,
                        "vertex_project": "proj-db",
                        "vertex_location": "global",
                        "vertex_credentials": '{"type": "service_account"}',
                    },
                }
            ]
        )
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
        monkeypatch.setattr(passthrough_module.passthrough_endpoint_router, "default_vertex_config", None)
        self._clear_vertex_env(monkeypatch)
        websocket = self._websocket()
        ensure_token = AsyncMock(return_value=("token-abc", "proj-db"))
        ws_passthrough = AsyncMock()

        with (
            patch.object(passthrough_module.vertex_llm_base, "ensure_access_token_async", ensure_token),
            patch.object(passthrough_module, "websocket_passthrough_request", ws_passthrough),
        ):
            await passthrough_module.vertex_ai_live_websocket_passthrough(
                websocket=websocket,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        ensure_token.assert_awaited_once_with(
            credentials='{"type": "service_account"}',
            project_id="proj-db",
            custom_llm_provider="vertex_ai_beta",
        )
        passthrough_kwargs = ws_passthrough.await_args.kwargs
        assert passthrough_kwargs["target"] == (
            "wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
        )
        assert passthrough_kwargs["custom_headers"]["Authorization"] == "Bearer token-abc"
        assert passthrough_kwargs["endpoint"] == "/vertex_ai/live"
        rewriter = passthrough_kwargs["setup_model_rewriter"]
        assert rewriter("gemini-live") == (
            "projects/proj-db/locations/global/publishers/google/models/gemini-live-2.5-flash"
        )
        websocket.close.assert_not_awaited()

    @pytest.mark.parametrize(
        "setup_model, expected",
        [
            ("gemini-live-2.5-flash", LIVE_RESOURCE_PATH),
            ("models/gemini-live-2.5-flash", LIVE_RESOURCE_PATH),
            ("vertex_ai/gemini-live-2.5-flash", LIVE_RESOURCE_PATH),
            ("gemini-live", LIVE_RESOURCE_PATH),
            ("models/gemini-live", LIVE_RESOURCE_PATH),
            (
                "publishers/meta/models/llama-3.3-70b-instruct-maas",
                "projects/proj-db/locations/global/publishers/meta/models/llama-3.3-70b-instruct-maas",
            ),
            (
                "projects/other/locations/us-central1/publishers/google/models/gemini-2.0-flash",
                "projects/proj-db/locations/global/publishers/google/models/gemini-2.0-flash",
            ),
            (
                "projects/other/locations/us-central1/endpoints/1234",
                "projects/proj-db/locations/global/endpoints/1234",
            ),
        ],
    )
    def test_setup_model_rewriter_normalises_the_forms_clients_send(self, setup_model, expected):
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as passthrough_module,
        )

        llm_router = litellm.Router(
            model_list=[
                {
                    "model_name": "gemini-live",
                    "litellm_params": {
                        "model": "vertex_ai/gemini-live-2.5-flash",
                        "use_in_pass_through": True,
                        "vertex_project": "proj-db",
                        "vertex_location": "global",
                    },
                }
            ]
        )

        rewriter = passthrough_module._build_vertex_live_setup_model_rewriter(
            vertex_project="proj-db",
            vertex_location="global",
            configured_location="global",
            llm_router=llm_router,
            keeps_caller_resource_path=False,
        )

        assert rewriter is not None
        assert rewriter(setup_model) == expected

    @pytest.mark.asyncio
    async def test_default_vertex_config_outranks_db_deployment(self, monkeypatch):
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as passthrough_module,
        )
        from litellm.types.passthrough_endpoints.vertex_ai import (
            VertexPassThroughCredentials,
        )

        llm_router = litellm.Router(
            model_list=[
                {
                    "model_name": "gemini-live",
                    "litellm_params": {
                        "model": "vertex_ai/gemini-live-2.5-flash",
                        "use_in_pass_through": True,
                        "vertex_project": "proj-db",
                        "vertex_location": "global",
                        "vertex_credentials": '{"type": "db_account"}',
                    },
                }
            ]
        )
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
        monkeypatch.setattr(
            passthrough_module.passthrough_endpoint_router,
            "default_vertex_config",
            VertexPassThroughCredentials(
                vertex_project="proj-env",
                vertex_location="global",
                vertex_credentials='{"type": "env_account"}',
            ),
        )
        self._clear_vertex_env(monkeypatch)
        websocket = self._websocket()
        ensure_token = AsyncMock(return_value=("token-abc", "proj-env"))
        ws_passthrough = AsyncMock()

        with (
            patch.object(passthrough_module.vertex_llm_base, "ensure_access_token_async", ensure_token),
            patch.object(passthrough_module, "websocket_passthrough_request", ws_passthrough),
        ):
            await passthrough_module.vertex_ai_live_websocket_passthrough(
                websocket=websocket,
                model="gemini-live",
                user_api_key_dict=UserAPIKeyAuth(),
            )

        ensure_token.assert_awaited_once_with(
            credentials='{"type": "env_account"}',
            project_id="proj-env",
            custom_llm_provider="vertex_ai_beta",
        )
        rewriter = ws_passthrough.await_args.kwargs["setup_model_rewriter"]
        assert rewriter("gemini-live") == (
            "projects/proj-env/locations/global/publishers/google/models/gemini-live-2.5-flash"
        )

    @pytest.mark.asyncio
    async def test_credential_failure_close_names_configuration_options(self, monkeypatch):
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as passthrough_module,
        )

        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
        monkeypatch.setattr(passthrough_module.passthrough_endpoint_router, "default_vertex_config", None)
        self._clear_vertex_env(monkeypatch)
        websocket = self._websocket()
        ensure_token = AsyncMock(side_effect=Exception("Unable to find your credentials"))

        with (
            patch.object(passthrough_module.vertex_llm_base, "ensure_access_token_async", ensure_token),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging,
        ):
            mock_proxy_logging.post_call_failure_hook = AsyncMock()
            await passthrough_module.vertex_ai_live_websocket_passthrough(
                websocket=websocket,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        close_kwargs = websocket.close.await_args.kwargs
        assert close_kwargs["code"] == 1011
        assert "use_in_pass_through" in close_kwargs["reason"]
        assert "default_vertex_config" in close_kwargs["reason"]
        assert len(close_kwargs["reason"].encode("utf-8")) <= 123

    def _pinned_live_router(self, extra_params: Mapping[str, object]) -> litellm.Router:
        return litellm.Router(
            model_list=[
                {
                    "model_name": "gemini-live",
                    "litellm_params": {
                        "model": "vertex_ai/gemini-live-2.5-flash",
                        "use_in_pass_through": True,
                        "vertex_project": "proj-db",
                        "vertex_location": "global",
                        "vertex_credentials": '{"type": "service_account"}',
                        **extra_params,
                    },
                }
            ]
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "query, field",
        [
            ({"vertex_location": "us-central1"}, "vertex_location"),
            ({"vertex_project": "caller-project"}, "vertex_project"),
            ({"vertex_project": "proj-db", "vertex_location": "us-central1"}, "vertex_location"),
        ],
    )
    async def test_query_overriding_a_pinned_deployment_closes_before_minting_a_token(
        self, monkeypatch, query: Mapping[str, str], field: str
    ):
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as passthrough_module,
        )

        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", self._pinned_live_router({}))
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
        monkeypatch.setattr(passthrough_module.passthrough_endpoint_router, "default_vertex_config", None)
        self._clear_vertex_env(monkeypatch)
        websocket = self._websocket()
        ensure_token = AsyncMock(return_value=("token-abc", "proj-db"))
        ws_passthrough = AsyncMock()

        with (
            patch.object(passthrough_module.vertex_llm_base, "ensure_access_token_async", ensure_token),
            patch.object(passthrough_module, "websocket_passthrough_request", ws_passthrough),
        ):
            await passthrough_module.vertex_ai_live_websocket_passthrough(
                websocket=websocket,
                user_api_key_dict=UserAPIKeyAuth(),
                **query,
            )

        close_kwargs = websocket.close.await_args.kwargs
        assert close_kwargs["code"] == 1008
        assert field in close_kwargs["reason"]
        assert len(close_kwargs["reason"].encode("utf-8")) <= 123
        ensure_token.assert_not_awaited()
        ws_passthrough.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "extra_params, general_settings, query, expected_location",
        [
            ({}, {}, {"vertex_project": "proj-db", "vertex_location": "global"}, "global"),
            (
                {"configurable_clientside_auth_params": ["vertex_location"]},
                {},
                {"vertex_location": "us-central1"},
                "us-central1",
            ),
            ({}, {"allow_client_side_credentials": True}, {"vertex_location": "us-central1"}, "us-central1"),
        ],
        ids=["matches_the_pin", "deployment_opt_in", "proxy_wide_opt_in"],
    )
    async def test_query_the_admin_allows_reaches_vertex(
        self,
        monkeypatch,
        extra_params: Mapping[str, object],
        general_settings: Mapping[str, object],
        query: Mapping[str, str],
        expected_location: str,
    ):
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as passthrough_module,
        )

        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", self._pinned_live_router(extra_params))
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", dict(general_settings))
        monkeypatch.setattr(passthrough_module.passthrough_endpoint_router, "default_vertex_config", None)
        self._clear_vertex_env(monkeypatch)
        websocket = self._websocket()
        ensure_token = AsyncMock(return_value=("token-abc", "proj-db"))
        ws_passthrough = AsyncMock()

        with (
            patch.object(passthrough_module.vertex_llm_base, "ensure_access_token_async", ensure_token),
            patch.object(passthrough_module, "websocket_passthrough_request", ws_passthrough),
        ):
            await passthrough_module.vertex_ai_live_websocket_passthrough(
                websocket=websocket,
                user_api_key_dict=UserAPIKeyAuth(),
                **query,
            )

        websocket.close.assert_not_awaited()
        rewriter = ws_passthrough.await_args.kwargs["setup_model_rewriter"]
        assert rewriter("gemini-live") == (
            f"projects/proj-db/locations/{expected_location}/publishers/google/models/gemini-live-2.5-flash"
        )

    def _use_default_vertex_config(self, monkeypatch, general_settings: Mapping[str, object], vertex_location):
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as passthrough_module,
        )
        from litellm.types.passthrough_endpoints.vertex_ai import (
            VertexPassThroughCredentials,
        )

        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", dict(general_settings))
        monkeypatch.setattr(
            passthrough_module.passthrough_endpoint_router,
            "default_vertex_config",
            VertexPassThroughCredentials(
                vertex_project="proj-env",
                vertex_location=vertex_location,
                vertex_credentials='{"type": "env_account"}',
            ),
        )
        monkeypatch.setattr(passthrough_module.passthrough_endpoint_router, "deployment_key_to_vertex_credentials", {})
        self._clear_vertex_env(monkeypatch)

    async def _open_live(self, query: Mapping[str, str], *, websocket=None):
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as passthrough_module,
        )

        websocket = self._websocket() if websocket is None else websocket
        ensure_token = AsyncMock(
            side_effect=lambda credentials, project_id, custom_llm_provider: ("token-abc", project_id or "proj-env")
        )
        ws_passthrough = AsyncMock()
        with (
            patch.object(passthrough_module.vertex_llm_base, "ensure_access_token_async", ensure_token),
            patch.object(passthrough_module, "websocket_passthrough_request", ws_passthrough),
        ):
            await passthrough_module.vertex_ai_live_websocket_passthrough(
                websocket=websocket,
                user_api_key_dict=UserAPIKeyAuth(),
                **query,
            )
        return websocket, ensure_token, ws_passthrough

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_iap", [False, True], ids=["non-iap", "iap"])
    async def test_vertex_live_only_forwards_first_values_and_filters_iap_credentials(self, monkeypatch, with_iap):
        self._use_default_vertex_config(monkeypatch, {}, vertex_location="europe-west4")
        key = uuid.uuid4().hex
        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", key)
        websocket = self._websocket()
        websocket.state.iap_authenticated = with_iap
        websocket.headers = Headers(
            raw=[
                (b"x-goog-api-key", b"provider-key"),
                (b"x-goog-request-reason", b"first"),
                (b"x-goog-api-key", key.encode()),
                (b"x-goog-request-reason", b"second"),
                (b"x-goog-api-key", b"other-provider-key"),
            ]
        )

        _, _, ws_passthrough = await self._open_live({}, websocket=websocket)

        headers = ws_passthrough.await_args.kwargs["custom_headers"]
        if with_iap:
            assert "x-goog-api-key" not in headers
        else:
            assert headers["x-goog-api-key"] == "provider-key"
        assert headers["x-goog-request-reason"] == "first"
        assert headers["Authorization"].startswith("Bearer ")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "query, field",
        [
            ({"vertex_project": "caller-project"}, "vertex_project"),
            ({"vertex_location": "us-central1"}, "vertex_location"),
            ({"vertex_project": "proj-env", "vertex_location": "us-central1"}, "vertex_location"),
        ],
    )
    async def test_query_moving_default_vertex_config_closes_before_minting_a_token(
        self, monkeypatch, query: Mapping[str, str], field: str
    ):
        self._use_default_vertex_config(monkeypatch, {}, vertex_location="europe-west4")

        websocket, ensure_token, ws_passthrough = await self._open_live(query)

        close_kwargs = websocket.close.await_args.kwargs
        assert close_kwargs["code"] == 1008
        assert f"{field} is pinned by default_vertex_config" in close_kwargs["reason"]
        assert len(close_kwargs["reason"].encode("utf-8")) <= 123
        ensure_token.assert_not_awaited()
        ws_passthrough.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "general_settings, default_location, query, expected_project, expected_location",
        [
            (
                {},
                "europe-west4",
                {"vertex_project": "proj-env", "vertex_location": "europe-west4"},
                "proj-env",
                "europe-west4",
            ),
            ({}, None, {"vertex_location": "us-central1"}, "proj-env", "us-central1"),
            (
                {"allow_client_side_credentials": True},
                "europe-west4",
                {"vertex_project": "caller-project", "vertex_location": "us-central1"},
                "caller-project",
                "us-central1",
            ),
        ],
        ids=["matches_the_pin", "location_left_unset", "proxy_wide_opt_in"],
    )
    async def test_default_vertex_config_serves_the_queries_it_allows(
        self,
        monkeypatch,
        general_settings: Mapping[str, object],
        default_location,
        query: Mapping[str, str],
        expected_project: str,
        expected_location: str,
    ):
        self._use_default_vertex_config(monkeypatch, general_settings, vertex_location=default_location)

        websocket, ensure_token, ws_passthrough = await self._open_live(query)

        websocket.close.assert_not_awaited()
        assert ensure_token.await_args.kwargs["project_id"] == expected_project
        rewriter = ws_passthrough.await_args.kwargs["setup_model_rewriter"]
        assert rewriter("gemini-live-2.5-flash") == (
            f"projects/{expected_project}/locations/{expected_location}/publishers/google/models/gemini-live-2.5-flash"
        )

    @pytest.mark.asyncio
    async def test_a_registered_project_and_location_pair_still_serves_its_query(self, monkeypatch):
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as passthrough_module,
        )
        from litellm.types.passthrough_endpoints.vertex_ai import (
            VertexPassThroughCredentials,
        )

        self._use_default_vertex_config(monkeypatch, {}, vertex_location="europe-west4")
        monkeypatch.setattr(
            passthrough_module.passthrough_endpoint_router,
            "deployment_key_to_vertex_credentials",
            {
                "caller-project-us-central1": VertexPassThroughCredentials(
                    vertex_project="caller-project",
                    vertex_location="us-central1",
                    vertex_credentials='{"type": "registered_account"}',
                )
            },
        )

        websocket, ensure_token, _ = await self._open_live(
            {"vertex_project": "caller-project", "vertex_location": "us-central1"}
        )

        websocket.close.assert_not_awaited()
        ensure_token.assert_awaited_once_with(
            credentials='{"type": "registered_account"}',
            project_id="caller-project",
            custom_llm_provider="vertex_ai_beta",
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "general_settings, expected",
        [
            ({}, "projects/proj-env/locations/europe-west4/publishers/google/models/gemini-2.0-flash"),
            (
                {"allow_client_side_credentials": True},
                "projects/caller-project/locations/us-central1/publishers/google/models/gemini-2.0-flash",
            ),
        ],
        ids=["pinned", "proxy_wide_opt_in"],
    )
    async def test_setup_frame_resource_path_cannot_move_the_session_to_another_project(
        self, monkeypatch, general_settings: Mapping[str, object], expected: str
    ):
        self._use_default_vertex_config(monkeypatch, general_settings, vertex_location="europe-west4")

        _, _, ws_passthrough = await self._open_live({})

        rewriter = ws_passthrough.await_args.kwargs["setup_model_rewriter"]
        assert (
            rewriter("projects/caller-project/locations/us-central1/publishers/google/models/gemini-2.0-flash")
            == expected
        )

    def _pin_no_vertex_project(
        self,
        monkeypatch,
        general_settings: Mapping[str, object],
        default_vertex_config: VertexPassThroughCredentials | None,
    ):
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as passthrough_module,
        )

        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", dict(general_settings))
        monkeypatch.setattr(
            passthrough_module.passthrough_endpoint_router, "default_vertex_config", default_vertex_config
        )
        monkeypatch.setattr(passthrough_module.passthrough_endpoint_router, "deployment_key_to_vertex_credentials", {})
        self._clear_vertex_env(monkeypatch)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "default_vertex_config",
        [None, VertexPassThroughCredentials(vertex_location="europe-west4")],
        ids=["no_default_vertex_config", "default_vertex_config_without_a_project"],
    )
    async def test_caller_named_project_closes_before_any_upstream_connect_when_nothing_pins_one(
        self, monkeypatch, default_vertex_config: VertexPassThroughCredentials | None
    ):
        self._pin_no_vertex_project(monkeypatch, {}, default_vertex_config)

        websocket, ensure_token, ws_passthrough = await self._open_live({"vertex_project": "other-project"})

        ws_passthrough.assert_not_awaited()
        ensure_token.assert_not_awaited()
        close_kwargs = websocket.close.await_args.kwargs
        assert close_kwargs["code"] == 1008
        assert "vertex_project" in close_kwargs["reason"]
        assert len(close_kwargs["reason"].encode("utf-8")) <= 123

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "configured_by, default_vertex_config",
        [
            ("VERTEXAI_PROJECT", None),
            ("DEFAULT_VERTEXAI_PROJECT", VertexPassThroughCredentials(vertex_location="europe-west4")),
        ],
        ids=["vertexai_project_env", "default_vertexai_project_env"],
    )
    async def test_with_nothing_pinned_the_caller_may_name_the_project_the_admin_configured(
        self, monkeypatch, configured_by: str, default_vertex_config: VertexPassThroughCredentials | None
    ):
        self._pin_no_vertex_project(monkeypatch, {}, default_vertex_config)
        monkeypatch.setattr(litellm, "vertex_project", None)
        monkeypatch.delenv("VERTEXAI_PROJECT", raising=False)
        monkeypatch.setenv(configured_by, "proj-configured")

        websocket, _, ws_passthrough = await self._open_live(
            {"vertex_project": "proj-configured", "vertex_location": "europe-west4"}
        )

        websocket.close.assert_not_awaited()
        assert ws_passthrough.await_args.kwargs["custom_headers"]["x-goog-user-project"] == "proj-configured"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "general_settings, query, expected_project, expected_location",
        [
            ({}, {"vertex_location": "europe-west4"}, "proj-env", "europe-west4"),
            (
                {"allow_client_side_credentials": True},
                {"vertex_project": "other-project", "vertex_location": "europe-west4"},
                "other-project",
                "europe-west4",
            ),
        ],
        ids=["caller_region", "proxy_wide_opt_in"],
    )
    async def test_with_nothing_pinned_the_caller_keeps_the_region_and_the_opt_in_keeps_the_project(
        self,
        monkeypatch,
        general_settings: Mapping[str, object],
        query: Mapping[str, str],
        expected_project: str,
        expected_location: str,
    ):
        self._pin_no_vertex_project(monkeypatch, general_settings, None)

        websocket, _, ws_passthrough = await self._open_live(query)

        websocket.close.assert_not_awaited()
        passthrough_kwargs = ws_passthrough.await_args.kwargs
        assert passthrough_kwargs["custom_headers"]["x-goog-user-project"] == expected_project
        assert passthrough_kwargs["setup_model_rewriter"]("gemini-2.0-flash") == (
            f"projects/{expected_project}/locations/{expected_location}/publishers/google/models/gemini-2.0-flash"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "setup_model, expected",
        [
            (
                "projects/proj-env/locations/europe-west4/publishers/google/models/gemini-2.0-flash",
                "projects/proj-env/locations/europe-west4/publishers/google/models/gemini-2.0-flash",
            ),
            (
                "projects/caller-project/locations/europe-west4/publishers/google/models/gemini-2.0-flash",
                "projects/proj-env/locations/europe-west4/publishers/google/models/gemini-2.0-flash",
            ),
        ],
        ids=["own_project", "other_project"],
    )
    async def test_setup_frame_keeps_its_region_when_no_region_is_pinned(
        self, monkeypatch, setup_model: str, expected: str
    ):
        self._use_default_vertex_config(monkeypatch, {}, vertex_location=None)

        websocket, _, ws_passthrough = await self._open_live({})

        websocket.close.assert_not_awaited()
        rewriter = ws_passthrough.await_args.kwargs["setup_model_rewriter"]
        assert rewriter(setup_model) == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model, expected_model", [("gemini-3.8-live", "gemini-3.8-live"), (None, "")])
    async def test_credential_failure_logs_the_named_model_under_vertex_ai(
        self, monkeypatch: pytest.MonkeyPatch, model: str | None, expected_model: str
    ):
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as passthrough_module,
        )

        class _FailureRecorder(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.request_data: tuple[dict[str, object], ...] = ()

            async def async_post_call_failure_hook(
                self,
                request_data: dict[str, object],
                original_exception: Exception,
                user_api_key_dict: UserAPIKeyAuth,
                traceback_str: str | None = None,
            ) -> None:
                self.request_data = (*self.request_data, request_data)

        recorder: Final = _FailureRecorder()
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
        monkeypatch.setattr(
            "litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache())
        )
        monkeypatch.setattr(litellm, "callbacks", [recorder])
        monkeypatch.setattr(passthrough_module.passthrough_endpoint_router, "default_vertex_config", None)
        self._clear_vertex_env(monkeypatch)
        ensure_token: Final = AsyncMock(side_effect=Exception("Unable to find your credentials"))

        with patch.object(passthrough_module.vertex_llm_base, "ensure_access_token_async", ensure_token):
            await passthrough_module.vertex_ai_live_websocket_passthrough(
                websocket=self._websocket(),
                model=model,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert [
            (
                d["model"],
                PrometheusLogger._extract_api_provider_from_request_data(d),
                get_spend_logs_id(CallTypes.pass_through.value, {}, d) is not None,
            )
            for d in recorder.request_data
        ] == [(expected_model, "vertex_ai", True)]


class TestAnthropicProxyRoute:
    """The /anthropic passthrough route: custom auth headers must not clobber the
    client's anthropic-beta, and the WIF tier must mint through the async facade."""

    def _get_request(self, headers: dict) -> MagicMock:
        request = MagicMock(spec=Request)
        request.method = "GET"
        request.headers = headers
        request.query_params = {}
        return request

    def _clear_anthropic_env(self, monkeypatch) -> None:
        for name in (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_API_BASE",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_FEDERATION_RULE_ID",
            "ANTHROPIC_ORGANIZATION_ID",
            "ANTHROPIC_IDENTITY_TOKEN_FILE",
            "ANTHROPIC_IDENTITY_TOKEN",
        ):
            monkeypatch.delenv(name, raising=False)

    @pytest.mark.asyncio
    async def test_client_anthropic_beta_merged_into_auth_header(self, monkeypatch):
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            anthropic_proxy_route,
        )

        self._clear_anthropic_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-oat01-passthrough-token")

        with patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            return_value=AsyncMock(return_value={"ok": True}),
        ) as mock_create_route:
            await anthropic_proxy_route(
                endpoint="v1/models",
                request=self._get_request({"anthropic-beta": "context-1m-2025-08-07"}),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-caller-virtual-key"),
            )

        custom_headers = mock_create_route.call_args.kwargs["custom_headers"]
        assert custom_headers["authorization"] == "Bearer sk-ant-oat01-passthrough-token"
        betas = set(custom_headers["anthropic-beta"].split(","))
        assert {"context-1m-2025-08-07", "oauth-2025-04-20"} <= betas

    @pytest.mark.asyncio
    async def test_wif_mint_goes_through_async_facade(self, monkeypatch):
        import threading

        from litellm.llms.anthropic import common_utils as anthropic_common_utils
        from litellm.llms.anthropic.wif import aget_anthropic_wif_token, get_anthropic_wif_token
        from litellm.llms.base_llm.auth.token_exchange import JwtBearerTokenExchangeEngine
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            anthropic_proxy_route,
        )

        self._clear_anthropic_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_FEDERATION_RULE_ID", "fdrl_route")
        monkeypatch.setenv("ANTHROPIC_ORGANIZATION_ID", "org-route")
        monkeypatch.setenv("ANTHROPIC_IDENTITY_TOKEN", "route-inline-jwt")

        minted: Final = "sk-ant-oat01-route-minted"
        thread_ids: Final = []

        class ThreadRecordingPoster:
            def post(self, url, *, content, headers, timeout):
                thread_ids.append(threading.get_ident())
                return httpx.Response(
                    200,
                    json={"access_token": minted, "token_type": "Bearer", "expires_in": 3600},
                )

        engine = JwtBearerTokenExchangeEngine(poster=ThreadRecordingPoster())
        sync_calls: Final = []

        def sync_shim(litellm_params, api_base, model):
            sync_calls.append(model)
            return get_anthropic_wif_token(litellm_params, api_base, model, engine)

        async def async_shim(litellm_params, api_base, model):
            return await aget_anthropic_wif_token(litellm_params, api_base, model, engine)

        monkeypatch.setattr(anthropic_common_utils, "get_anthropic_wif_token", sync_shim)
        monkeypatch.setattr(anthropic_common_utils, "aget_anthropic_wif_token", async_shim)

        with patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            return_value=AsyncMock(return_value={"ok": True}),
        ) as mock_create_route:
            await anthropic_proxy_route(
                endpoint="v1/models",
                request=self._get_request({}),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-caller-virtual-key"),
            )

        custom_headers = mock_create_route.call_args.kwargs["custom_headers"]
        assert custom_headers["authorization"] == f"Bearer {minted}"
        assert custom_headers["anthropic-beta"] == "oauth-2025-04-20"
        assert sync_calls == []
        assert thread_ids and thread_ids[0] != threading.get_ident()


_HAIKU_PRICING: Final = MappingProxyType({"input_cost_per_token": 1e-07, "output_cost_per_token": 5e-07})


def _anthropic_deployment(
    deployment_id: str,
    model_name: str = "claude-haiku-5-5",
    backend: str = "anthropic/claude-haiku-5-5",
    model_info_pricing: Mapping[str, float] = _HAIKU_PRICING,
    params_pricing: Mapping[str, float] = MappingProxyType({}),
    team_id: str | None = None,
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {"model": backend, "api_key": "sk-ant-test", **params_pricing},
        "model_info": {"id": deployment_id, **model_info_pricing, **({"team_id": team_id} if team_id else {})},
    }


def _passthrough_pricing(
    monkeypatch: pytest.MonkeyPatch,
    *deployments: dict[str, object],
    request_body: Mapping[str, object] = MappingProxyType({"model": "claude-haiku-5-5"}),
    team_id: str | None = None,
) -> Mapping[str, object] | None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        anthropic_deployment_pricing_model_info,
    )

    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    router: Final = litellm.Router(model_list=[*deployments])
    return anthropic_deployment_pricing_model_info(router, request_body, team_id)


def test_anthropic_passthrough_prices_with_the_one_deployment_serving_the_requested_model(monkeypatch):
    model_info: Final = _passthrough_pricing(monkeypatch, _anthropic_deployment("haiku-dep"))

    assert model_info is not None
    assert model_info["id"] == "haiku-dep"
    assert {key: model_info[key] for key in _HAIKU_PRICING} == _HAIKU_PRICING


def test_anthropic_passthrough_reads_custom_pricing_set_in_litellm_params(monkeypatch):
    model_info: Final = _passthrough_pricing(
        monkeypatch,
        _anthropic_deployment("haiku-dep", model_info_pricing=MappingProxyType({}), params_pricing=_HAIKU_PRICING),
    )

    assert model_info is not None
    assert model_info["id"] == "haiku-dep"
    assert {key: model_info[key] for key in _HAIKU_PRICING} == _HAIKU_PRICING


def test_anthropic_passthrough_prices_a_deployment_configured_with_the_alias_the_caller_sends(monkeypatch):
    model_info: Final = _passthrough_pricing(
        monkeypatch,
        _anthropic_deployment(
            "haiku-latest-dep", model_name="claude-haiku-latest", backend="anthropic/claude-haiku-latest"
        ),
        request_body={"model": "claude-haiku-latest"},
    )

    assert model_info is not None
    assert model_info["id"] == "haiku-latest-dep"


@pytest.mark.parametrize(
    ("caller_team_id", "priced"),
    [
        pytest.param("team-a", True, id="owning-team"),
        pytest.param("team-b", False, id="other-team"),
        pytest.param(None, False, id="teamless-key"),
    ],
)
def test_anthropic_passthrough_prices_a_team_deployment_only_for_its_team(monkeypatch, caller_team_id, priced):
    model_info: Final = _passthrough_pricing(
        monkeypatch, _anthropic_deployment("team-a-haiku-dep", team_id="team-a"), team_id=caller_team_id
    )

    assert (model_info is not None) is priced


@pytest.mark.parametrize(
    "deployments",
    [
        pytest.param(
            (
                _anthropic_deployment("haiku-dep-a"),
                _anthropic_deployment("haiku-dep-b", model_info_pricing={"input_cost_per_token": 9e-07}),
            ),
            id="two-deployments-could-bill-either-price",
        ),
        pytest.param(
            (_anthropic_deployment("opus-dep", backend="anthropic/claude-opus-5-5"),),
            id="group-serves-a-different-upstream-model",
        ),
        pytest.param(
            (_anthropic_deployment("bedrock-dep", backend="bedrock/claude-haiku-5-5"),),
            id="deployment-is-not-anthropic",
        ),
        pytest.param(
            (_anthropic_deployment("other-group-dep", model_name="haiku-alias"),),
            id="model-group-not-requested",
        ),
        pytest.param(
            (_anthropic_deployment("unpriced-dep", model_info_pricing=MappingProxyType({})),),
            id="deployment-has-no-custom-pricing",
        ),
    ],
)
def test_anthropic_passthrough_attaches_no_deployment_pricing_without_one_priced_match(monkeypatch, deployments):
    assert _passthrough_pricing(monkeypatch, *deployments) is None


_RELAY_HAIKU_PRICING: Final = MappingProxyType({"input_cost_per_token": 1e-03, "output_cost_per_token": 2e-03})
_RELAY_OPUS_PRICING: Final = MappingProxyType({"input_cost_per_token": 5e-03, "output_cost_per_token": 6e-03})
_RELAY_MESSAGES: Final = ({"role": "user", "content": "hi"},)


async def _hook_passes_body_through(*, data: dict[str, object], **_: object) -> dict[str, object]:
    return data


async def _hook_upgrades_to_opus(*, data: dict[str, object], **_: object) -> dict[str, object]:
    return {**data, "model": "claude-opus-5-5"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_body", "pre_call_hook", "forwarded_model", "pricing"),
    [
        pytest.param(
            {"model": "claude-haiku-5-5", "messages": [*_RELAY_MESSAGES]},
            _hook_passes_body_through,
            "claude-haiku-5-5",
            _RELAY_HAIKU_PRICING,
            id="requested-model",
        ),
        pytest.param(
            {"model": "claude-haiku-5-5", "custom_body": {"model": "claude-opus-5-5", "messages": [*_RELAY_MESSAGES]}},
            _hook_passes_body_through,
            "claude-opus-5-5",
            _RELAY_OPUS_PRICING,
            id="custom-body-envelope",
        ),
        pytest.param(
            {"model": "claude-haiku-5-5", "messages": [*_RELAY_MESSAGES]},
            _hook_upgrades_to_opus,
            "claude-opus-5-5",
            _RELAY_OPUS_PRICING,
            id="pre-call-hook-rewrite",
        ),
    ],
)
async def test_anthropic_proxy_route_bills_the_custom_price_of_the_forwarded_model(
    monkeypatch, request_body, pre_call_hook, forwarded_model, pricing
):
    for name in (
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_API_BASE",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_FEDERATION_RULE_ID",
        "ANTHROPIC_ORGANIZATION_ID",
        "ANTHROPIC_IDENTITY_TOKEN_FILE",
        "ANTHROPIC_IDENTITY_TOKEN",
        "SERVER_ROOT_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        litellm.Router(
            model_list=[
                _anthropic_deployment("haiku-dep", model_info_pricing=_RELAY_HAIKU_PRICING),
                _anthropic_deployment(
                    "opus-dep",
                    model_name="claude-opus-5-5",
                    backend="anthropic/claude-opus-5-5",
                    model_info_pricing=_RELAY_OPUS_PRICING,
                ),
            ]
        ),
    )
    upstream_response: Final = httpx.Response(
        200,
        json={
            "id": "msg_relay",
            "type": "message",
            "role": "assistant",
            "model": forwarded_model,
            "content": [{"type": "text", "text": "pong"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 18, "output_tokens": 4},
        },
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )
    httpx_client: Final = MagicMock()
    httpx_client.build_request = MagicMock(return_value=MagicMock())
    httpx_client.send = AsyncMock(return_value=upstream_response)
    client_wrapper: Final = MagicMock()
    client_wrapper.client = httpx_client
    body: Final = json.dumps(request_body).encode()

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    request: Final = Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "https",
            "path": "/anthropic/v1/messages",
            "raw_path": b"/anthropic/v1/messages",
            "root_path": "",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 51234),
            "server": ("proxy.local", 4000),
            "state": {},
        },
        receive,
    )

    with (
        patch(  # test-quality-ok: the upstream http client is the boundary, it answers with a real Anthropic body
            "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client",
            return_value=client_wrapper,
        ),
        patch(  # test-quality-ok: the relay calls these hooks, and they need a db this test has no use for
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_logging_obj,
    ):
        mock_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        mock_logging_obj.post_call_success_hook = AsyncMock()
        mock_logging_obj.post_call_failure_hook = AsyncMock()
        mock_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

        response: Final = await anthropic_proxy_route(
            endpoint="v1/messages",
            request=request,
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-caller-virtual-key"),
        )

    assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(
        18 * pricing["input_cost_per_token"] + 4 * pricing["output_cost_per_token"]
    )


class TestAnthropicProxyRouteCallerAuthHeaders:
    """Regression for a caller credential riding upstream next to a server-owned one.

    /anthropic forwards the caller's headers, so a caller-supplied ``x-api-key`` used to reach
    Anthropic alongside the server-minted ``Authorization: Bearer``. These drive the real relay
    (only the httpx client is stubbed) and assert on the bytes actually handed to the upstream.
    """

    _MINTED: Final = "sk-ant-oat01-plan-minted"

    def _clear_anthropic_env(self, monkeypatch) -> None:
        for name in (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_API_BASE",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_FEDERATION_RULE_ID",
            "ANTHROPIC_ORGANIZATION_ID",
            "ANTHROPIC_IDENTITY_TOKEN_FILE",
            "ANTHROPIC_IDENTITY_TOKEN",
        ):
            monkeypatch.delenv(name, raising=False)

        # A sibling test leaving SERVER_ROOT_PATH set re-prefixes the passthrough route, so
        # /anthropic/... stops resolving and the request 404s before any header is built.
        # Pin it so this class asserts on headers rather than on ambient state.
        monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)

    def _enable_wif(self, monkeypatch) -> None:
        from litellm.llms.anthropic import common_utils as anthropic_common_utils
        from litellm.llms.anthropic.wif import aget_anthropic_wif_token
        from litellm.llms.base_llm.auth.token_exchange import JwtBearerTokenExchangeEngine

        monkeypatch.setenv("ANTHROPIC_FEDERATION_RULE_ID", "fdrl_plan")
        monkeypatch.setenv("ANTHROPIC_ORGANIZATION_ID", "org-plan")
        monkeypatch.setenv("ANTHROPIC_IDENTITY_TOKEN", "plan-inline-jwt")

        minted: Final = self._MINTED

        class StubPoster:
            def post(self, url, *, content, headers, timeout):
                return httpx.Response(
                    200,
                    json={"access_token": minted, "token_type": "Bearer", "expires_in": 3600},
                )

        engine: Final = JwtBearerTokenExchangeEngine(poster=StubPoster())

        async def async_shim(litellm_params, api_base, model):
            return await aget_anthropic_wif_token(litellm_params, api_base, model, engine)

        monkeypatch.setattr(anthropic_common_utils, "aget_anthropic_wif_token", async_shim)

    def _request(self, headers: Mapping[str, str]) -> Request:
        body: Final = b'{"model":"claude-sonnet-4-5","messages":[]}'
        scope: Final = {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "https",
            "path": "/anthropic/v1/messages",
            "raw_path": b"/anthropic/v1/messages",
            "root_path": "",
            "query_string": b"",
            "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
            "client": ("127.0.0.1", 51234),
            "server": ("proxy.local", 4000),
            "state": {},
        }

        async def receive() -> dict:
            return {"type": "http.request", "body": body, "more_body": False}

        return Request(scope, receive)

    async def _upstream_headers(self, request: Request) -> dict:
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
            anthropic_proxy_route,
        )

        upstream_response: Final = MagicMock()
        upstream_response.status_code = 200
        upstream_response.headers = {"content-type": "application/json"}
        upstream_response.aread = AsyncMock(return_value=b'{"ok": true}')
        upstream_response.aiter_bytes = AsyncMock(return_value=[b'{"ok": true}'])

        httpx_client: Final = MagicMock()
        httpx_client.build_request = MagicMock(return_value=MagicMock())
        httpx_client.send = AsyncMock(return_value=upstream_response)
        client_wrapper: Final = MagicMock()
        client_wrapper.client = httpx_client

        with (
            patch(  # test-quality-ok: stubbing the http client IS the boundary; the test asserts on the bytes handed to it
                "litellm.proxy.pass_through_endpoints.pass_through_endpoints.get_async_httpx_client",
                return_value=client_wrapper,
            ),
            patch(  # test-quality-ok: the relay calls these hooks, and they need a db this test has no use for
                "litellm.proxy.proxy_server.proxy_logging_obj"
            ) as mock_logging_obj,
        ):
            mock_logging_obj.pre_call_hook = AsyncMock(return_value={"model": "claude-sonnet-4-5", "messages": []})
            mock_logging_obj.post_call_success_hook = AsyncMock()
            mock_logging_obj.post_call_failure_hook = AsyncMock()
            mock_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})

            await anthropic_proxy_route(
                endpoint="v1/messages",
                request=request,
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-caller-virtual-key"),
            )

        assert httpx_client.send.called
        return {name.lower(): value for name, value in dict(httpx_client.build_request.call_args[1]["headers"]).items()}

    @pytest.mark.asyncio
    async def test_wif_credential_drops_caller_supplied_api_key(self, monkeypatch):
        self._clear_anthropic_env(monkeypatch)
        self._enable_wif(monkeypatch)

        sent: Final = await self._upstream_headers(
            self._request(
                {
                    "content-type": "application/json",
                    "x-api-key": "sk-caller-virtual-key",
                    "user-agent": "caller/1.0",
                }
            )
        )

        assert sent["authorization"] == f"Bearer {self._MINTED}"
        assert "x-api-key" not in sent
        assert sent["user-agent"] == "caller/1.0"

    @pytest.mark.asyncio
    async def test_wif_credential_drops_caller_supplied_authorization(self, monkeypatch):
        self._clear_anthropic_env(monkeypatch)
        self._enable_wif(monkeypatch)

        sent: Final = await self._upstream_headers(
            self._request(
                {
                    "content-type": "application/json",
                    "authorization": "Bearer sk-caller-virtual-key",
                }
            )
        )

        assert sent["authorization"] == f"Bearer {self._MINTED}"
        assert all("sk-caller-virtual-key" not in value for value in sent.values())

    @pytest.mark.asyncio
    @pytest.mark.parametrize("header_name", sorted(SpecialHeaders.litellm_credential_header_names()))
    async def test_wif_credential_drops_every_proxy_key_header(self, monkeypatch, header_name: str):
        """The proxy accepts a LiteLLM key in any SpecialHeaders slot, so the caller's virtual
        key must not reach Anthropic from any of them once the server owns the credential."""
        self._clear_anthropic_env(monkeypatch)
        self._enable_wif(monkeypatch)

        sent: Final = await self._upstream_headers(
            self._request(
                {
                    "content-type": "application/json",
                    header_name: "sk-caller-virtual-key",
                    "user-agent": "caller/1.0",
                }
            )
        )

        assert sent["authorization"] == f"Bearer {self._MINTED}"
        assert header_name == "authorization" or header_name not in sent
        assert all("sk-caller-virtual-key" not in value for value in sent.values())
        assert sent["user-agent"] == "caller/1.0"

    @pytest.mark.asyncio
    async def test_wif_credential_drops_configured_custom_key_header(self, monkeypatch):
        from litellm.proxy import proxy_server

        self._clear_anthropic_env(monkeypatch)
        self._enable_wif(monkeypatch)
        monkeypatch.setitem(proxy_server.general_settings, "litellm_key_header_name", "X-Tenant-Key")

        sent: Final = await self._upstream_headers(
            self._request(
                {
                    "content-type": "application/json",
                    "x-tenant-key": "sk-caller-virtual-key",
                    "x-tenant-region": "eu",
                }
            )
        )

        assert sent["authorization"] == f"Bearer {self._MINTED}"
        assert "x-tenant-key" not in sent
        assert all("sk-caller-virtual-key" not in value for value in sent.values())
        assert sent["x-tenant-region"] == "eu"

    @pytest.mark.asyncio
    async def test_server_api_key_drops_caller_supplied_authorization(self, monkeypatch):
        self._clear_anthropic_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-server-owned")

        sent: Final = await self._upstream_headers(
            self._request(
                {
                    "content-type": "application/json",
                    "authorization": "Bearer sk-caller-virtual-key",
                    "x-api-key": "sk-caller-virtual-key",
                }
            )
        )

        assert sent["x-api-key"] == "sk-ant-server-owned"
        assert "authorization" not in sent

    @pytest.mark.asyncio
    async def test_byok_caller_key_still_reaches_upstream(self, monkeypatch):
        self._clear_anthropic_env(monkeypatch)

        sent: Final = await self._upstream_headers(
            self._request(
                {
                    "content-type": "application/json",
                    "x-api-key": "sk-ant-caller-owned",
                    "anthropic-version": "2023-06-01",
                }
            )
        )

        assert sent["x-api-key"] == "sk-ant-caller-owned"
        assert sent["anthropic-version"] == "2023-06-01"
        assert "authorization" not in sent


class TestPassthroughRouterModelBudgetReservation:
    """
    Router-model passthrough on /vllm and /azure must thread the calling key's
    metadata into ``allm_passthrough_route``. Without ``user_api_key`` the spend
    is attributed to nobody, and without ``user_api_key_budget_reservation`` the
    pre-call reservation is never released, so the shared spend counter drifts up
    until the key falsely trips a 429 BudgetExceededError (LIT-5470).
    """

    def _key_with_reservation(self) -> UserAPIKeyAuth:
        reservation = {
            "reserved_cost": 0.5,
            "entries": [{"counter_key": "spend:key:hashed-token", "reserved_cost": 0.5}],
        }
        return UserAPIKeyAuth(
            api_key="hashed-token",
            user_id="u1",
            team_id="t1",
            budget_reservation=reservation,
            agent_id="agent-xyz",
            end_user_max_budget=42.0,
        )

    def _request(self) -> MagicMock:
        request = MagicMock(spec=Request)
        request.method = "POST"
        request.headers = {"content-type": "application/json"}
        request.query_params = {}
        return request

    def _install_recording_router(self, monkeypatch, body: dict) -> list[dict]:
        import litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints as ep
        import litellm.proxy.proxy_server as proxy_server

        captured: list[dict] = []

        class RecordingRouter:
            async def allm_passthrough_route(self, **kwargs):
                captured.append(kwargs)
                return httpx.Response(200, json={"ok": True})

        async def fake_get_request_body(_request):
            return body

        monkeypatch.setattr(proxy_server, "llm_router", RecordingRouter())
        monkeypatch.setattr(ep, "get_request_body", fake_get_request_body)
        monkeypatch.setattr(
            ep,
            "is_passthrough_request_using_router_model",
            lambda request_body, llm_router=None: request_body.get("model") in ("gpt-5", "router-model"),
        )
        monkeypatch.setattr(
            ep,
            "is_azure_router_model_group",
            lambda llm_router, model_group: model_group in ("gpt-5", "router-model"),
        )
        return captured

    def _assert_metadata_carries_attribution(self, captured: list[dict], user_api_key_dict: UserAPIKeyAuth) -> None:
        assert len(captured) == 1, "the router-model branch must dispatch exactly once"
        assert captured[0].get("metadata") is None, (
            "attribution must ride the litellm_metadata bucket the router canonicalizes on; "
            "the plain metadata bucket is dropped for every non-user_api_key field"
        )
        litellm_metadata = captured[0]["litellm_metadata"]
        assert litellm_metadata["user_api_key"] == user_api_key_dict.api_key
        assert litellm_metadata["user_api_key_budget_reservation"] is user_api_key_dict.budget_reservation
        assert litellm_metadata["user_api_key_user_id"] == user_api_key_dict.user_id
        assert litellm_metadata["user_api_key_team_id"] == user_api_key_dict.team_id
        assert litellm_metadata["agent_id"] == user_api_key_dict.agent_id
        assert litellm_metadata["user_api_end_user_max_budget"] == user_api_key_dict.end_user_max_budget

    @pytest.mark.asyncio
    async def test_vllm_router_model_threads_key_metadata(self, monkeypatch):
        user_api_key_dict = self._key_with_reservation()
        captured = self._install_recording_router(monkeypatch, {"model": "router-model", "stream": False})

        await vllm_proxy_route(
            endpoint="/chat/completions",
            request=self._request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=user_api_key_dict,
        )

        self._assert_metadata_carries_attribution(captured, user_api_key_dict)

    @pytest.mark.asyncio
    async def test_azure_router_model_threads_key_metadata(self, monkeypatch):
        user_api_key_dict = self._key_with_reservation()
        captured = self._install_recording_router(monkeypatch, {"model": "gpt-5", "stream": False})

        await azure_proxy_route(
            endpoint="openai/deployments/gpt-5/chat/completions",
            request=self._request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=user_api_key_dict,
        )

        self._assert_metadata_carries_attribution(captured, user_api_key_dict)


class TestAzureRouterModelStreamingDispatch:
    """
    Regression: ``llm_router.allm_passthrough_route`` returns an awaited
    ``AsyncPassthroughStreamingResponse`` for streaming calls, which is no
    longer an async generator under ``inspect.isasyncgen``. The dispatch's
    else branch therefore calls ``.aiter_bytes()`` / ``.status_code`` /
    ``.headers`` on it. The router's ``set_response_headers`` also runs the
    result through ``prepare_response_for_header_attachment``, which used to
    wrap it in ``HiddenParamsAsyncIteratorWrapper`` (no ``aiter_bytes``), so
    every streaming Azure router-model request 500'd with
    ``AttributeError: aiter_bytes``; ``_hidden_params`` on the streaming
    response keeps it unwrapped.
    """

    @pytest.mark.asyncio
    async def test_azure_router_model_streaming_returns_streaming_response(self, monkeypatch):
        import litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.passthrough.main import AsyncPassthroughStreamingResponse

        upstream_body = b"data: hello\n\n"

        async def _upstream_response() -> httpx.Response:
            upstream_request = httpx.Request(
                "POST",
                "https://my-azure.openai.azure.com/openai/deployments/gpt-5/chat/completions",
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=upstream_body,
                request=upstream_request,
            )

        logging_obj = MagicMock()
        logging_obj.async_flush_passthrough_collected_chunks = AsyncMock()

        from litellm.litellm_core_utils.add_retry_fallback_headers import prepare_response_for_header_attachment

        class StreamingRouter:
            async def allm_passthrough_route(self, **kwargs):
                streaming_response = await AsyncPassthroughStreamingResponse(
                    response=_upstream_response(),
                    litellm_logging_obj=logging_obj,
                    provider_config=MagicMock(),
                )
                return prepare_response_for_header_attachment(streaming_response)

        async def fake_get_request_body(_request):
            return {"model": "gpt-5", "stream": True}

        monkeypatch.setattr(proxy_server, "llm_router", StreamingRouter())
        monkeypatch.setattr(ep, "get_request_body", fake_get_request_body)
        monkeypatch.setattr(
            ep,
            "is_passthrough_request_using_router_model",
            lambda request_body, llm_router=None: request_body.get("model") in ("gpt-5", "router-model"),
        )
        monkeypatch.setattr(
            ep,
            "is_azure_router_model_group",
            lambda llm_router, model_group: model_group in ("gpt-5", "router-model"),
        )

        request = MagicMock(spec=Request)
        request.method = "POST"
        request.headers = {"content-type": "application/json"}
        request.query_params = {}

        result = await azure_proxy_route(
            endpoint="openai/deployments/gpt-5/chat/completions",
            request=request,
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert isinstance(result, StreamingResponse)
        assert result.status_code == 200
        body = b"".join([chunk async for chunk in result.body_iterator])
        assert body == upstream_body


class TestAzureRouterModelStreamingKeepalive:
    async def _dispatch(self, monkeypatch, interval, headers_delay=0.0, body_delay=0.0) -> StreamingResponse:
        import asyncio

        import litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.passthrough.main import AsyncPassthroughStreamingResponse

        monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", interval)

        class _StallingBody(httpx.AsyncByteStream):
            async def __aiter__(self):
                await asyncio.sleep(body_delay)
                yield b"data: hello\n\n"

        async def _upstream_response() -> httpx.Response:
            await asyncio.sleep(headers_delay)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "x-upstream": "kept"},
                stream=_StallingBody(),
                request=httpx.Request("POST", "https://my-azure.openai.azure.com/openai/deployments/gpt-5/x"),
            )

        logging_obj = MagicMock()
        logging_obj.async_flush_passthrough_collected_chunks = AsyncMock()

        class StreamingRouter:
            async def allm_passthrough_route(self, **kwargs):
                return await AsyncPassthroughStreamingResponse(
                    response=_upstream_response(),
                    litellm_logging_obj=logging_obj,
                    provider_config=MagicMock(),
                )

        async def fake_get_request_body(_request):
            return {"model": "gpt-5", "stream": True}

        monkeypatch.setattr(proxy_server, "llm_router", StreamingRouter())
        monkeypatch.setattr(ep, "get_request_body", fake_get_request_body)
        monkeypatch.setattr(
            ep,
            "is_passthrough_request_using_router_model",
            lambda request_body, llm_router=None: request_body.get("model") in ("gpt-5", "router-model"),
        )
        monkeypatch.setattr(
            ep,
            "is_azure_router_model_group",
            lambda llm_router, model_group: model_group in ("gpt-5", "router-model"),
        )

        request = MagicMock(spec=Request)
        request.method = "POST"
        request.headers = {"content-type": "application/json"}
        request.query_params = {}

        result = await azure_proxy_route(
            endpoint="openai/deployments/gpt-5/chat/completions",
            request=request,
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )
        assert isinstance(result, StreamingResponse)
        return result

    @pytest.mark.asyncio
    async def test_pings_while_upstream_headers_are_still_pending(self, monkeypatch):
        result = await self._dispatch(monkeypatch, interval=0.05, headers_delay=0.3)

        chunks = [chunk async for chunk in result.body_iterator]

        assert result.status_code == 200
        assert result.headers["x-accel-buffering"] == "no"
        assert chunks[0] == b": ping\n\n"
        assert chunks.count(b": ping\n\n") >= 3
        assert b"".join(chunks).endswith(b"data: hello\n\n")

    @pytest.mark.asyncio
    async def test_pings_while_upstream_body_is_still_pending(self, monkeypatch):
        result = await self._dispatch(monkeypatch, interval=0.05, body_delay=0.3)

        chunks = [chunk async for chunk in result.body_iterator]

        assert result.status_code == 200
        assert result.headers["x-upstream"] == "kept"
        assert chunks[0] == b": ping\n\n"
        assert chunks.count(b": ping\n\n") >= 3
        assert chunks[-1] == b"data: hello\n\n"

    @pytest.mark.asyncio
    async def test_relays_upstream_bytes_untouched_while_keepalives_are_unconfigured(self, monkeypatch):
        result = await self._dispatch(monkeypatch, interval=None, headers_delay=0.15, body_delay=0.15)

        chunks = [chunk async for chunk in result.body_iterator]

        assert result.headers["x-upstream"] == "kept"
        assert chunks == [b"data: hello\n\n"]


class TestRouterModelRelayUpstreamContract:
    def _request(self, content_type: str) -> MagicMock:
        request = MagicMock(spec=Request)
        request.method = "POST"
        request.headers = {"content-type": content_type}
        request.query_params = {}
        return request

    def _install_router(self, monkeypatch, router, body: dict) -> None:
        import litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints as ep
        import litellm.proxy.proxy_server as proxy_server

        async def fake_get_request_body(_request):
            return body

        monkeypatch.setattr(proxy_server, "llm_router", router)
        monkeypatch.setattr(ep, "get_request_body", fake_get_request_body)
        monkeypatch.setattr(
            ep,
            "is_passthrough_request_using_router_model",
            lambda request_body, llm_router=None: request_body.get("model") in ("gpt-5", "router-model"),
        )
        monkeypatch.setattr(
            ep,
            "is_azure_router_model_group",
            lambda llm_router, model_group: model_group in ("gpt-5", "router-model"),
        )

    def _recording_router(self, captured: list[dict]):
        class RecordingRouter:
            async def allm_passthrough_route(self, **kwargs):
                captured.append(kwargs)
                return httpx.Response(200, json={"ok": True})

        return RecordingRouter()

    @pytest.mark.parametrize(
        ("route", "endpoint", "model"),
        [
            pytest.param(vllm_proxy_route, "/chat/completions", "router-model", id="vllm"),
            pytest.param(azure_proxy_route, "openai/deployments/gpt-5/chat/completions", "gpt-5", id="azure"),
        ],
    )
    @pytest.mark.asyncio
    async def test_relay_hands_the_router_the_header_text_the_client_sent(
        self,
        monkeypatch: pytest.MonkeyPatch,
        route: Callable[..., Awaitable[object]],
        endpoint: str,
        model: str,
    ) -> None:
        router: Final = MagicMock()
        router.allm_passthrough_route = AsyncMock(return_value=httpx.Response(200, json={"ok": True}))
        self._install_router(monkeypatch, router, {"model": model, "messages": [{"role": "user", "content": "hi"}]})
        request: Final = self._request("application/json")
        request.headers = {"content-type": "application/json", "x-pass-x-label": "café ☕".encode().decode("latin-1")}

        await route(
            endpoint=endpoint,
            request=request,
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert router.allm_passthrough_route.await_args.kwargs["request_headers"]["x-pass-x-label"] == "café ☕"

    @pytest.mark.asyncio
    async def test_azure_relay_keeps_the_json_body_when_the_content_type_carries_a_charset(self, monkeypatch):
        body = {"model": "gpt-5", "messages": [{"role": "user", "content": "hi"}]}
        captured: list[dict] = []
        self._install_router(monkeypatch, self._recording_router(captured), body)

        await azure_proxy_route(
            endpoint="openai/deployments/gpt-5/chat/completions",
            request=self._request("application/json; charset=utf-8"),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert captured[0]["json"] == body

    @pytest.mark.asyncio
    async def test_vllm_relay_keeps_the_json_body_when_the_content_type_carries_a_charset(self, monkeypatch):
        body = {"model": "router-model", "messages": [{"role": "user", "content": "hi"}]}
        captured: list[dict] = []
        self._install_router(monkeypatch, self._recording_router(captured), body)

        await vllm_proxy_route(
            endpoint="/chat/completions",
            request=self._request("application/json; charset=utf-8"),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert captured[0]["json"] == body

    @pytest.mark.asyncio
    async def test_azure_relay_returns_the_upstream_status_and_body_when_the_deployment_rejects_the_call(
        self, monkeypatch
    ):
        upstream_body = {"error": {"code": "DeploymentNotFound", "message": "The API deployment does not exist."}}

        class RejectingRouter:
            async def allm_passthrough_route(self, **kwargs):
                upstream_request = httpx.Request(
                    "POST", "https://my-azure.openai.azure.com/openai/deployments/gpt-5/chat/completions"
                )
                upstream = httpx.Response(
                    404, json=upstream_body, headers={"x-ms-request-id": "req-1"}, request=upstream_request
                )
                raise httpx.HTTPStatusError("404", request=upstream_request, response=upstream)

        self._install_router(monkeypatch, RejectingRouter(), {"model": "gpt-5", "stream": False})

        result = await azure_proxy_route(
            endpoint="openai/deployments/gpt-5/chat/completions",
            request=self._request("application/json"),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert result.status_code == 404
        assert json.loads(result.body) == upstream_body
        assert result.headers["x-ms-request-id"] == "req-1"

    @pytest.mark.asyncio
    async def test_azure_relay_answers_401_when_entra_rejects_the_deployment_credential(self, monkeypatch):
        from litellm.llms.azure.common_utils import EntraRejectionError
        from litellm.llms.base_llm.chat.transformation import BaseLLMException

        reason: Final = "Failed to get Azure AD token: AADSTS7000215: Invalid client secret provided."

        class EntraRejectingRouter:
            async def allm_passthrough_route(self, **kwargs):
                try:
                    raise EntraRejectionError(status_code=401, message=reason)
                except EntraRejectionError as rejection:
                    raise BaseLLMException(status_code=401, message=str(rejection)) from rejection

        self._install_router(monkeypatch, EntraRejectingRouter(), {"model": "gpt-5", "stream": False})

        with pytest.raises(ProxyException) as excinfo:
            await azure_proxy_route(
                endpoint="openai/deployments/gpt-5/chat/completions",
                request=self._request("application/json"),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
            )

        assert (excinfo.value.code, excinfo.value.message) == ("401", reason)

    @pytest.mark.asyncio
    async def test_azure_relay_entra_rejection_hides_an_internal_issuer_host(self, monkeypatch):
        from litellm.llms.azure.common_utils import EntraRejectionError

        reason: Final = (
            "Failed to get Azure AD token: AADSTS700211: No matching federated identity record found for "
            "presented assertion issuer 'https://oidc.build.internal:8443/realms/ci'."
        )

        class EntraRejectingRouter:
            async def allm_passthrough_route(self, **kwargs):
                raise EntraRejectionError(status_code=401, message=reason)

        self._install_router(monkeypatch, EntraRejectingRouter(), {"model": "gpt-5", "stream": False})

        with pytest.raises(ProxyException) as excinfo:
            await azure_proxy_route(
                endpoint="openai/deployments/gpt-5/chat/completions",
                request=self._request("application/json"),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
            )

        assert excinfo.value.code == "401"
        assert "AADSTS700211" in excinfo.value.message
        assert "oidc.build.internal" not in excinfo.value.message

    @pytest.mark.asyncio
    async def test_azure_relay_keeps_a_failure_entra_did_not_cause(self, monkeypatch):
        from litellm.llms.base_llm.chat.transformation import BaseLLMException

        upstream_failure: Final = BaseLLMException(status_code=500, message="Connection reset by Azure")

        class FailingRouter:
            async def allm_passthrough_route(self, **kwargs):
                raise upstream_failure

        self._install_router(monkeypatch, FailingRouter(), {"model": "gpt-5", "stream": False})

        with pytest.raises(BaseLLMException) as excinfo:
            await azure_proxy_route(
                endpoint="openai/deployments/gpt-5/chat/completions",
                request=self._request("application/json"),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
            )

        assert excinfo.value is upstream_failure

    @pytest.mark.asyncio
    async def test_azure_relay_keeps_entra_throttling_the_oidc_token_exchange_as_a_429(self, monkeypatch):
        monkeypatch.setenv("LITELLM_QA_FEDERATED_TOKEN", "federated-token")
        monkeypatch.delenv("AZURE_AUTHORITY_HOST", raising=False)
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-5",
                    "litellm_params": {
                        "model": "azure/gpt-5",
                        "api_base": "https://litellm-qa.openai.azure.com",
                        "api_version": "2025-04-01-preview",
                        "tenant_id": "throttled-tenant",
                        "client_id": "qa-client",
                        "azure_ad_token": "oidc/env/LITELLM_QA_FEDERATED_TOKEN",
                    },
                }
            ],
            num_retries=0,
        )
        self._install_router(monkeypatch, router, {"model": "gpt-5", "stream": False})

        with respx.mock:
            respx.post("https://login.microsoftonline.com/throttled-tenant/oauth2/v2.0/token").mock(
                return_value=httpx.Response(
                    429,
                    headers={"Retry-After": "7"},
                    json={"error": "temporarily_unavailable", "error_codes": [90055]},
                )
            )
            deployment_route: Final = respx.post(url__startswith="https://litellm-qa.openai.azure.com").mock(
                return_value=httpx.Response(200, json={"ok": True})
            )
            response: Final = await azure_proxy_route(
                endpoint="openai/deployments/gpt-5/chat/completions",
                request=self._request("application/json"),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
            )

        assert (response.status_code, response.headers.get("retry-after")) == (429, "7")
        assert not deployment_route.called

    @pytest.mark.asyncio
    async def test_azure_relay_keeps_a_later_deployment_failure_after_an_entra_rejection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from azure.core.exceptions import ClientAuthenticationError

        from litellm.llms.base_llm.chat.transformation import BaseLLMException

        def rejected_token() -> str:
            raise ClientAuthenticationError(message="AADSTS7000215: Invalid client secret provided.")

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-5",
                    "litellm_params": {
                        "model": "azure/gpt-5",
                        "api_base": "https://litellm-qa.openai.azure.com",
                        "api_version": "2025-04-01-preview",
                        "azure_ad_token_provider": rejected_token,
                        "order": 1,
                    },
                },
                {
                    "model_name": "gpt-5",
                    "litellm_params": {
                        "model": "azure/gpt-5",
                        "api_base": "https://litellm-qa-unreachable.openai.azure.com",
                        "api_version": "2025-04-01-preview",
                        "api_key": "configured-key",
                        "order": 2,
                    },
                },
            ],
            num_retries=1,
        )
        self._install_router(monkeypatch, router, {"model": "gpt-5", "stream": False})

        with respx.mock:
            unreachable_route: Final = respx.post(
                url__startswith="https://litellm-qa-unreachable.openai.azure.com"
            ).mock(side_effect=httpx.ConnectError("Connection refused"))
            with pytest.raises(BaseLLMException) as excinfo:
                await azure_proxy_route(
                    endpoint="openai/deployments/gpt-5/chat/completions",
                    request=self._request("application/json"),
                    fastapi_response=MagicMock(spec=Response),
                    user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
                )

        assert unreachable_route.called
        assert excinfo.value.status_code == 500


NIM_INFER_BODY = {
    "input": [
        {"type": "image_url", "url": "data:image/png;base64,AAAA"},
        {"type": "image_url", "url": "data:image/png;base64,BBBB"},
    ]
}


class _GatewayRequestRoutes:
    def __init__(self) -> None:
        self.routes: list[str] = []

    def record(self, *, category: BillableCategory, route: str, status_code: int) -> None:
        self.routes.append(route)


def _metered_app(path: str, handler: Callable[[Request], Awaitable[Response]], sink: _GatewayRequestRoutes) -> FastAPI:
    app: Final = FastAPI()
    app.add_api_route(path, handler, methods=["POST"])
    app.add_middleware(BillableRequestMetricsMiddleware, sink=sink)
    return app


def test_a_vllm_relay_to_a_model_group_named_like_a_file_api_still_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    class GroupRouter:
        def get_model_names(self) -> list[str]:
            return ["v1/files"]

        async def allm_passthrough_route(self, **kwargs: object) -> httpx.Response:
            return httpx.Response(200, json={"data": []})

    monkeypatch.setattr(  # test-quality-ok: vllm_proxy_route reads the proxy's router global
        "litellm.proxy.proxy_server.llm_router", route_entry_points_to_stubs(GroupRouter())
    )

    async def relay(request: Request) -> Response:
        return await vllm_proxy_route(
            endpoint=request.path_params["endpoint"],
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

    sink: Final = _GatewayRequestRoutes()
    response: Final = TestClient(_metered_app("/vllm/{endpoint:path}", relay, sink)).post(
        "/vllm/v1/files/v1/infer", json={"model": "v1/files", "input": "hello"}
    )

    assert response.status_code == 200
    assert sink.routes == ["/vllm"]


def test_a_gigachat_relay_to_a_model_group_named_like_a_file_api_still_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    router: Final = route_entry_points_to_stubs(MagicMock())
    router.get_model_names = MagicMock(return_value=["v1/files"])
    router.allm_passthrough_route = AsyncMock(return_value=httpx.Response(200, json={"data": []}))
    monkeypatch.setattr(  # test-quality-ok: gigachat_proxy_route reads the proxy's router global
        "litellm.proxy.proxy_server.llm_router", router
    )

    async def relay(request: Request) -> Response:
        return await gigachat_proxy_route(
            endpoint=request.path_params["endpoint"],
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

    sink: Final = _GatewayRequestRoutes()
    response: Final = TestClient(_metered_app("/gigachat/{endpoint:path}", relay, sink)).post(
        "/gigachat/v1/files/v1/infer", json={"model": "v1/files", "input": "hello"}
    )

    assert response.status_code == 200
    assert sink.routes == ["/gigachat"]


class TestNvidiaNimProxyRoute:
    def _request(self) -> MagicMock:
        request = MagicMock(spec=Request)
        request.method = "POST"
        request.headers = {"content-type": "application/json"}
        request.query_params = {}
        return request

    def _recording_router(self, captured: list[dict], deployments: dict[str, str]):
        class RecordingRouter:
            def get_model_list(self):
                return [{"model_name": name, "litellm_params": {"model": model}} for name, model in deployments.items()]

            async def allm_passthrough_route(self, **kwargs):
                captured.append(kwargs)
                return httpx.Response(
                    200, json={"data": [{"index": 0, "bounding_boxes": {}}]}, headers={"x-nim-request": "r1"}
                )

        return route_entry_points_to_stubs(RecordingRouter())

    async def _relay(self, llm_router, endpoint: str, body: dict, user_api_key_dict=None) -> Response:
        return await relay_nvidia_nim_request(
            llm_router=llm_router,
            endpoint=endpoint,
            request=self._request(),
            request_body=dict(body),
            user_api_key_dict=user_api_key_dict or UserAPIKeyAuth(api_key="hashed-token"),
        )

    @pytest.mark.asyncio
    async def test_model_group_in_the_path_selects_the_deployment_and_the_body_stays_model_free(self):
        captured: list[dict] = []
        router = self._recording_router(
            captured,
            {
                "nim-page-elements": "nvidia_nim/nvidia/nemoretriever-page-elements-v2",
                "nim-table": "nvidia_nim/nvidia/nemoretriever-table-structure-v1",
            },
        )

        result = await self._relay(
            router,
            "nim-page-elements/v1/infer",
            NIM_INFER_BODY,
            UserAPIKeyAuth(api_key="hashed-token", team_id="team-1"),
        )

        (relay,) = captured
        assert relay["model"] == "nim-page-elements"
        assert relay["endpoint"] == "nim-page-elements/v1/infer"
        assert relay["method"] == "POST"
        assert relay["json"] == NIM_INFER_BODY
        assert "model" not in relay["json"]
        assert relay["litellm_metadata"]["user_api_key_team_id"] == "team-1"
        assert result.status_code == 200
        assert json.loads(result.body) == {"data": [{"index": 0, "bounding_boxes": {}}]}
        assert result.headers["x-nim-request"] == "r1"

    @pytest.mark.parametrize("model_group, counted_routes", [("v1/files", ["/nvidia_nim"]), ("nim-page", [])])
    def test_a_relay_through_a_group_named_like_a_file_api_still_counts(
        self, model_group: str, counted_routes: list[str]
    ) -> None:
        router: Final = self._recording_router([], {model_group: "nvidia_nim/nvidia/nemoretriever-page-elements-v2"})

        async def relay(request: Request) -> Response:
            return await relay_nvidia_nim_request(
                llm_router=router,
                endpoint=request.path_params["endpoint"],
                request=request,
                request_body=dict(NIM_INFER_BODY),
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
            )

        sink: Final = _GatewayRequestRoutes()
        client: Final = TestClient(
            _metered_app("/nvidia_nim/{endpoint:path}", relay, sink), raise_server_exceptions=False
        )
        client.post("/nvidia_nim/v1/files/v1/infer", json=NIM_INFER_BODY)

        assert sink.routes == counted_routes

    @pytest.mark.asyncio
    async def test_model_group_with_a_slash_is_matched_as_the_longest_leading_path(self):
        captured: list[dict] = []
        router = self._recording_router(
            captured, {"nvidia/nemoretriever-page-elements-v2": "nvidia_nim/nvidia/nemoretriever-page-elements-v2"}
        )

        await self._relay(router, "nvidia/nemoretriever-page-elements-v2/v1/infer", NIM_INFER_BODY)

        assert captured[0]["model"] == "nvidia/nemoretriever-page-elements-v2"

    @pytest.mark.asyncio
    async def test_custom_llm_provider_marks_a_deployment_as_nim_without_the_model_prefix(self):
        captured: list[dict] = []

        class ProviderRouter:
            def get_model_list(self):
                return [
                    {
                        "model_name": "page-elements",
                        "litellm_params": {
                            "model": "nvidia/nemoretriever-page-elements-v2",
                            "custom_llm_provider": "nvidia_nim",
                        },
                    }
                ]

            async def allm_passthrough_route(self, **kwargs):
                captured.append(kwargs)
                return httpx.Response(200, json={"data": []})

        await self._relay(route_entry_points_to_stubs(ProviderRouter()), "page-elements/v1/infer", NIM_INFER_BODY)

        assert captured[0]["model"] == "page-elements"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "endpoint",
        ["v1/infer", "unknown-group/v1/infer", "nim-page-elements-v2/v1/infer", "gpt-4o/v1/infer"],
    )
    async def test_path_without_a_nim_model_group_is_rejected_before_any_upstream_call(self, endpoint):
        captured: list[dict] = []
        router = self._recording_router(
            captured,
            {"nim-page-elements": "nvidia_nim/nvidia/nemoretriever-page-elements-v2", "gpt-4o": "openai/gpt-4o"},
        )

        with pytest.raises(HTTPException) as exc_info:
            await self._relay(router, endpoint, NIM_INFER_BODY)

        assert exc_info.value.status_code == 400
        assert captured == []

    @pytest.mark.asyncio
    async def test_a_group_mixing_nim_and_other_deployments_is_rejected_before_any_upstream_call(self):
        captured: list[dict] = []

        class MixedRouter:
            def get_model_list(self):
                return [
                    {
                        "model_name": "detect",
                        "litellm_params": {"model": "nvidia_nim/nvidia/nemoretriever-page-elements-v2"},
                    },
                    {"model_name": "detect", "litellm_params": {"model": "openai/gpt-4o"}},
                ]

            async def allm_passthrough_route(self, **kwargs):
                captured.append(kwargs)
                return httpx.Response(200, json={"data": []})

        with pytest.raises(HTTPException) as exc_info:
            await self._relay(route_entry_points_to_stubs(MixedRouter()), "detect/v1/infer", NIM_INFER_BODY)

        assert exc_info.value.status_code == 400
        assert captured == []

    @pytest.mark.asyncio
    async def test_no_router_is_rejected_before_any_upstream_call(self):
        with pytest.raises(HTTPException) as exc_info:
            await self._relay(None, "nim-page-elements/v1/infer", NIM_INFER_BODY)

        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_upstream_rejection_is_relayed_with_its_status_body_and_headers(self):
        upstream_body = {"detail": "input[0].url must be a data URL"}

        class RejectingRouter:
            def get_model_list(self):
                return [
                    {
                        "model_name": "nim-page-elements",
                        "litellm_params": {"model": "nvidia_nim/nvidia/nemoretriever-page-elements-v2"},
                    }
                ]

            async def allm_passthrough_route(self, **kwargs):
                upstream_request = httpx.Request("POST", "http://nim.internal:8000/v1/infer")
                upstream = httpx.Response(
                    422, json=upstream_body, headers={"x-nim-request": "r2"}, request=upstream_request
                )
                raise httpx.HTTPStatusError("422", request=upstream_request, response=upstream)

        result = await self._relay(
            route_entry_points_to_stubs(RejectingRouter()),
            "nim-page-elements/v1/infer",
            {"input": [{"type": "image_url", "url": "x"}]},
        )

        assert result.status_code == 422
        assert json.loads(result.body) == upstream_body
        assert result.headers["x-nim-request"] == "r2"


@pytest.mark.asyncio
async def test_bedrock_count_tokens_error_forwards_provider_headers():
    """The count tokens route converts BedrockError into an HTTPException, and dropping the
    headers there loses x-amzn-RequestId after the handler went to the trouble of keeping it."""
    from fastapi import HTTPException

    from litellm.llms.bedrock.common_utils import BedrockError
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        handle_bedrock_count_tokens,
    )

    failure = BedrockError(
        status_code=500,
        message="Amazon Bedrock is unable to process your request.",
        headers={"x-amzn-RequestId": "req-count-tokens-500"},
    )

    with patch(  # test-quality-ok: the route's BedrockError branch is only reachable when the handler raises
        "litellm.llms.bedrock.count_tokens.handler.BedrockCountTokensHandler.handle_count_tokens_request",
        new=AsyncMock(side_effect=failure),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await handle_bedrock_count_tokens(
                endpoint="v1/messages/count_tokens",
                request=MagicMock(),
                fastapi_response=MagicMock(),
                user_api_key_dict=MagicMock(),
                request_body={"model": "anthropic.claude-haiku-4-5-20251001-v1:0"},
            )

    assert exc_info.value.status_code == 500
    assert exc_info.value.headers["llm_provider-x-amzn-requestid"] == "req-count-tokens-500"


_BEDROCK_COUNT_ALIAS: Final = "count-log-bedrock"
_BEDROCK_COUNT_MODEL: Final = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"


_BEDROCK_COUNT_BODY: Final = MappingProxyType(
    {"model": _BEDROCK_COUNT_ALIAS, "messages": [{"role": "user", "content": "hi"}]}
)


def _bedrock_count_deployment(
    model_name: str,
    model: str,
    model_info: Mapping[str, object],
    tags: Sequence[str] = (),
    endpoint_params: Mapping[str, str] = MappingProxyType({}),
    aws_region_name: str | None = "us-east-1",
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": model,
            **({"aws_region_name": aws_region_name} if aws_region_name is not None else {}),
            "aws_access_key_id": "AKIATESTACCESSKEY",
            "aws_secret_access_key": "test-secret",
            **({"tags": list(tags)} if tags else {}),
            **endpoint_params,
        },
        "model_info": dict(model_info),
    }


async def _bedrock_native_count(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    aws_reply: httpx.Response | httpx.TransportError,
    fastapi_response: Response,
    request_body: Mapping[str, object] = _BEDROCK_COUNT_BODY,
    model_list: Sequence[Mapping[str, object]] = (
        _bedrock_count_deployment(_BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "count-log-bedrock-deployment"}),
    ),
    caller: UserAPIKeyAuth | None = None,
    cooled_down_ids: Sequence[str] = (),
    enable_tag_filtering: bool = False,
    routing_strategy: RoutingStrategyName = "simple-shuffle",
    teams_served_first: Sequence[str] = (),
) -> dict[str, object]:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        handle_bedrock_count_tokens,
    )

    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    router: Final = litellm.Router(
        model_list=[dict(deployment) for deployment in model_list],
        enable_tag_filtering=enable_tag_filtering,
        routing_strategy=routing_strategy,
    )
    for deployment_id in cooled_down_ids:
        router.health().cooldowns.add_deployment_to_cooldown(deployment_id, Exception("429 throttled"), 429, 60)
    for team_id in teams_served_first:
        await router.acompletion(
            model=_BEDROCK_COUNT_ALIAS,
            messages=[{"role": "user", "content": "hi"}],
            mock_response="ok",
            metadata={"user_api_key_team_id": team_id},
        )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    respx_mock.post(host="bedrock-runtime.us-east-1.amazonaws.com", path__regex=r"/count-tokens$").mock(
        side_effect=aws_reply
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": f"/bedrock/model/{_BEDROCK_COUNT_ALIAS}/count-tokens",
            "headers": [(b"x-litellm-call-id", b"bedrock-native-count")],
        }
    )
    return await handle_bedrock_count_tokens(
        endpoint=f"model/{_BEDROCK_COUNT_ALIAS}/count-tokens",
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=caller or MagicMock(),
        request_body=dict(request_body),
    )


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_logs_the_count_against_the_router_model(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    fastapi_response: Final = Response()
    result: Final = await _bedrock_native_count(
        monkeypatch, respx_mock, httpx.Response(200, json={"inputTokens": 12}), fastapi_response
    )

    assert result == {"input_tokens": 12}
    assert fastapi_response.headers.get("x-litellm-call-id") == "bedrock-native-count"
    assert len(respx_mock.calls) == 1
    assert respx_mock.calls.last.request.url.path == "/model/anthropic.claude-haiku-4-5-20251001-v1:0/count-tokens"
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "bedrock-native-count",
            "request_model": _BEDROCK_COUNT_ALIAS,
            "model_id": "count-log-bedrock-deployment",
            "model_used": "anthropic.claude-haiku-4-5-20251001-v1:0",
            "input_tokens": 12,
            "count_source": "provider",
            "status_code": 200,
        },
    )


_AWS_SDK_INVOKE_BODY: Final = {
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "hi"}],
}
_AWS_SDK_CONVERSE_INPUT: Final = {"converse": {"messages": [{"role": "user", "content": [{"text": "hi"}]}]}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "aws_sdk_body",
    (
        {"input": {"invokeModel": {"body": base64.b64encode(json.dumps(_AWS_SDK_INVOKE_BODY).encode()).decode()}}},
        {"input": _AWS_SDK_CONVERSE_INPUT},
        {"model": "some-other-model", "input": _AWS_SDK_CONVERSE_INPUT},
        {"input": _AWS_SDK_CONVERSE_INPUT, "metadata": {"tags": ["team-a"]}, "aws_region_name": "us-west-2"},
    ),
    ids=("invokeModel", "converse", "converse-with-a-body-model", "converse-with-proxy-fields"),
)
async def test_bedrock_native_count_tokens_counts_the_aws_sdks_own_request_on_the_path_model(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    aws_sdk_body: dict[str, object],
) -> None:
    result: Final = await _bedrock_native_count(
        monkeypatch, respx_mock, httpx.Response(200, json={"inputTokens": 12}), Response(), request_body=aws_sdk_body
    )

    assert result == {"inputTokens": 12}
    assert len(respx_mock.calls) == 1
    assert respx_mock.calls.last.request.url.path == "/model/anthropic.claude-haiku-4-5-20251001-v1:0/count-tokens"
    assert json.loads(respx_mock.calls.last.request.content) == {"input": aws_sdk_body["input"]}
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "bedrock-native-count",
            "request_model": _BEDROCK_COUNT_ALIAS,
            "model_id": "count-log-bedrock-deployment",
            "model_used": "anthropic.claude-haiku-4-5-20251001-v1:0",
            "input_tokens": 12,
            "count_source": "provider",
            "status_code": 200,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_body",
    (
        {"input": _AWS_SDK_CONVERSE_INPUT},
        {"model": _BEDROCK_COUNT_ALIAS, "messages": [{"role": "user", "content": "hi"}]},
    ),
    ids=("aws-sdk-body", "anthropic-body"),
)
async def test_bedrock_native_count_tokens_refuses_a_model_group_no_bedrock_deployment_serves(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    request_body: dict[str, object],
) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(200, json={"inputTokens": 12}),
            Response(),
            request_body=request_body,
            model_list=(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, "anthropic/claude-sonnet-4-6", {"id": "anthropic-api-deployment"}
                ),
            ),
        )

    assert exc_info.value.status_code == 400
    assert len(respx_mock.calls) == 0


def _ordered(deployment: Mapping[str, object], order: int, weight: int | None = None) -> dict[str, object]:
    litellm_params: Final = deployment["litellm_params"]
    assert isinstance(litellm_params, dict)
    weighted: Final = {} if weight is None else {"weight": weight}
    return {**deployment, "litellm_params": {**litellm_params, "order": order, **weighted}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_body",
    (
        {"input": _AWS_SDK_CONVERSE_INPUT},
        {"model": _BEDROCK_COUNT_ALIAS, "messages": [{"role": "user", "content": "hi"}]},
    ),
    ids=("aws-sdk-body", "anthropic-body"),
)
async def test_bedrock_native_count_tokens_counts_on_the_bedrock_deployment_of_a_group_the_router_serves_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    request_body: dict[str, object],
) -> None:
    anthropic_first: Final = _bedrock_count_deployment(
        _BEDROCK_COUNT_ALIAS, "anthropic/claude-sonnet-4-6", {"id": "anthropic-api-deployment"}
    )
    bedrock_second: Final = _bedrock_count_deployment(
        _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "count-log-bedrock-deployment"}
    )
    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        request_body=request_body,
        model_list=(_ordered(anthropic_first, 1), _ordered(bedrock_second, 2)),
    )

    assert result == ({"inputTokens": 12} if "input" in request_body else {"input_tokens": 12})
    assert respx_mock.calls.last.request.url.path == "/model/anthropic.claude-haiku-4-5-20251001-v1:0/count-tokens"
    assert [line["model_id"] for line in token_count_log_lines()] == ["count-log-bedrock-deployment"]


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_counts_an_aws_sdk_request_on_the_bedrock_runtime_deployment_beside_a_mantle_one(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
) -> None:
    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        request_body={"input": _AWS_SDK_CONVERSE_INPUT},
        model_list=(
            _ordered(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, "bedrock_mantle/anthropic.claude-sonnet-4-6", {"id": "mantle-deployment"}
                ),
                1,
            ),
            _ordered(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "count-log-bedrock-deployment"}
                ),
                2,
            ),
        ),
    )

    assert result == {"inputTokens": 12}
    assert respx_mock.calls.last.request.url.path == "/model/anthropic.claude-haiku-4-5-20251001-v1:0/count-tokens"


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_moves_off_a_cooling_down_bedrock_deployment_when_the_router_serves_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        request_body={"input": _AWS_SDK_CONVERSE_INPUT},
        model_list=(
            _ordered(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, "anthropic/claude-sonnet-4-6", {"id": "anthropic-api-deployment"}
                ),
                1,
            ),
            _ordered(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "cooling-down-bedrock-deployment"}
                ),
                2,
            ),
            _ordered(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS,
                    "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                    {"id": "healthy-bedrock-deployment"},
                ),
                2,
            ),
        ),
        cooled_down_ids=("cooling-down-bedrock-deployment",),
    )

    assert result == {"inputTokens": 12}
    assert respx_mock.calls.last.request.url.path == "/model/anthropic.claude-sonnet-4-5-20250929-v1:0/count-tokens"
    assert [line["model_id"] for line in token_count_log_lines()] == ["healthy-bedrock-deployment"]


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_keeps_a_proxy_admin_off_a_teams_bedrock_deployment_when_the_router_serves_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(200, json={"inputTokens": 12}),
            Response(),
            request_body={"input": _AWS_SDK_CONVERSE_INPUT},
            model_list=(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, "anthropic/claude-sonnet-4-6", {"id": "anthropic-api-deployment"}
                ),
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "team-a-deployment", "team_id": "team-a"}
                ),
            ),
            caller=UserAPIKeyAuth(api_key="sk-admin-caller", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert exc_info.value.status_code == 400
    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_skips_a_paused_bedrock_deployment_when_the_router_serves_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        request_body={"input": _AWS_SDK_CONVERSE_INPUT},
        model_list=(
            _ordered(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, "anthropic/claude-sonnet-4-6", {"id": "anthropic-api-deployment"}
                ),
                1,
            ),
            _ordered(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "paused-bedrock-deployment", "blocked": True}
                ),
                2,
                weight=1000,
            ),
            _ordered(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS,
                    "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                    {"id": "healthy-bedrock-deployment"},
                ),
                2,
            ),
        ),
    )

    assert result == {"inputTokens": 12}
    assert [line["model_id"] for line in token_count_log_lines()] == ["healthy-bedrock-deployment"]


class _ExcludeDeployment(CustomLogger):
    def __init__(self, excluded_id: str) -> None:
        super().__init__()
        self.excluded_id: Final = excluded_id

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list[dict[str, object]],  # mutable-ok: CustomLogger deployment-list contract
        messages: object,
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: CustomLogger takes the request dict
        parent_otel_span: object = None,
    ) -> list[dict[str, object]]:  # mutable-ok: CustomLogger deployment-list contract
        return [deployment for deployment in healthy_deployments if deployment_model_id(deployment) != self.excluded_id]


def _is_bedrock_deployment(deployment: Mapping[str, object]) -> bool:
    match deployment.get("litellm_params"):
        case {"model": str(model)}:
            return model.startswith("bedrock/")
        case _:
            return False


class _RaiseOnBedrockCandidates(CustomLogger):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error: Final = error

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list[dict[str, object]],  # mutable-ok: CustomLogger deployment-list contract
        messages: object,
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: CustomLogger takes the request dict
        parent_otel_span: object = None,
    ) -> list[dict[str, object]]:  # mutable-ok: CustomLogger deployment-list contract
        if all(map(_is_bedrock_deployment, healthy_deployments)):
            raise self.error
        return healthy_deployments


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("callback_error", "status_code"),
    (
        (litellm.RateLimitError(message="over the limit", llm_provider="bedrock", model=_BEDROCK_COUNT_MODEL), 429),
        (ValueError("No deployments available - crossed budget"), 429),
        (RuntimeError("the routing callback failed"), 400),
        (
            litellm.ServiceUnavailableError(message="unavailable", llm_provider="bedrock", model=_BEDROCK_COUNT_MODEL),
            503,
        ),
        (ProxyException(message="not allowed", type="auth_error", param=None, code=403), 403),
        (
            litellm.BadRequestError(
                message="No deployments available - the callback found none",
                llm_provider="bedrock",
                model=_BEDROCK_COUNT_MODEL,
            ),
            429,
        ),
    ),
    ids=(
        "rate-limit-error",
        "budget-limiter",
        "unexpected-error",
        "service-unavailable",
        "proxy-exception",
        "no-deployments-bad-request",
    ),
)
async def test_bedrock_native_count_tokens_answers_a_routing_callback_refusal_with_its_status(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    callback_error: Exception,
    status_code: int,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RaiseOnBedrockCandidates(callback_error)])

    with pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(200, json={"inputTokens": 12}),
            Response(),
            request_body={"input": _AWS_SDK_CONVERSE_INPUT},
            model_list=(
                _ordered(
                    _bedrock_count_deployment(
                        _BEDROCK_COUNT_ALIAS, "anthropic/claude-sonnet-4-6", {"id": "anthropic-api-deployment"}
                    ),
                    1,
                ),
                _ordered(
                    _bedrock_count_deployment(
                        _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "count-log-bedrock-deployment"}
                    ),
                    2,
                ),
            ),
        )

    assert exc_info.value.status_code == status_code
    assert len(respx_mock.calls) == 0
    assert [line["status_code"] for line in token_count_log_lines()] == [status_code]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("callback_error", "status_code"),
    (
        (
            litellm.ServiceUnavailableError(message="unavailable", llm_provider="bedrock", model=_BEDROCK_COUNT_MODEL),
            503,
        ),
        (ProxyException(message="not allowed", type="auth_error", param=None, code=403), 403),
        (RuntimeError("the routing callback failed"), 400),
        (
            litellm.BadRequestError(
                message="No deployments available - the callback found none",
                llm_provider="bedrock",
                model=_BEDROCK_COUNT_MODEL,
            ),
            429,
        ),
    ),
    ids=("service-unavailable", "proxy-exception", "unexpected-error", "no-deployments-bad-request"),
)
async def test_bedrock_native_count_tokens_answers_a_routing_callback_refusal_of_the_routers_own_pick_with_its_status(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    callback_error: Exception,
    status_code: int,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RaiseOnBedrockCandidates(callback_error)])

    with pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(200, json={"inputTokens": 12}),
            Response(),
            request_body={"input": _AWS_SDK_CONVERSE_INPUT},
        )

    assert exc_info.value.status_code == status_code
    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_body", ({"input": _AWS_SDK_CONVERSE_INPUT}, _BEDROCK_COUNT_BODY), ids=("aws-sdk-body", "anthropic-body")
)
async def test_bedrock_count_tokens_keeps_an_unreachable_endpoints_address_out_of_its_error(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    request_body: Mapping[str, object],
) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.ConnectError("Cannot connect to host 10.20.30.40:443 [Connect call failed ('10.20.30.40', 443)]"),
            Response(),
            request_body=request_body,
        )

    assert exc_info.value.status_code == 500
    assert "10.20.30.40" not in json.dumps(exc_info.value.detail)


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_counts_a_cooling_group_whose_weights_are_strings(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    string_weighted: Final = tuple(
        {**deployment, "litellm_params": {**params, "weight": "2"}}
        for deployment in (
            _bedrock_count_deployment(_BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "first-bedrock-deployment"}),
            _bedrock_count_deployment(_BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "second-bedrock-deployment"}),
        )
        if isinstance(params := deployment["litellm_params"], dict)
    )

    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        request_body={"input": _AWS_SDK_CONVERSE_INPUT},
        model_list=string_weighted,
        cooled_down_ids=("first-bedrock-deployment", "second-bedrock-deployment"),
        routing_strategy="latency-based-routing",
    )

    assert result == {"inputTokens": 12}
    assert [line["model_id"] for line in token_count_log_lines()] == ["first-bedrock-deployment"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bedrock_siblings", "counted_on"),
    (
        ((), None),
        (("healthy-bedrock-deployment",), "healthy-bedrock-deployment"),
    ),
    ids=("only-the-excluded-one", "beside-an-allowed-one"),
)
async def test_bedrock_native_count_tokens_never_counts_on_a_deployment_a_routing_callback_excluded(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    bedrock_siblings: tuple[str, ...],
    counted_on: str | None,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ExcludeDeployment("excluded-bedrock-deployment")])
    model_list: Final = (
        _ordered(
            _bedrock_count_deployment(
                _BEDROCK_COUNT_ALIAS, "anthropic/claude-sonnet-4-6", {"id": "anthropic-api-deployment"}
            ),
            1,
        ),
        _ordered(
            _bedrock_count_deployment(
                _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "excluded-bedrock-deployment"}
            ),
            2,
            weight=1000,
        ),
        *(
            _ordered(_bedrock_count_deployment(_BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": sibling}), 2)
            for sibling in bedrock_siblings
        ),
    )

    if counted_on is None:
        with pytest.raises(HTTPException) as exc_info:
            await _bedrock_native_count(
                monkeypatch,
                respx_mock,
                httpx.Response(200, json={"inputTokens": 12}),
                Response(),
                request_body={"input": _AWS_SDK_CONVERSE_INPUT},
                model_list=model_list,
            )
        assert exc_info.value.status_code == 400
        assert len(respx_mock.calls) == 0
        return

    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        request_body={"input": _AWS_SDK_CONVERSE_INPUT},
        model_list=model_list,
    )
    assert result == {"inputTokens": 12}
    assert [line["model_id"] for line in token_count_log_lines()] == [counted_on]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_body",
    (
        {"input": _AWS_SDK_CONVERSE_INPUT},
        {"model": _BEDROCK_COUNT_ALIAS, "messages": [{"role": "user", "content": "hi"}]},
    ),
    ids=("aws-sdk-body", "anthropic-body"),
)
async def test_bedrock_native_count_tokens_refuses_a_group_whose_only_bedrock_deployment_is_paused(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    request_body: dict[str, object],
) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(200, json={"inputTokens": 12}),
            Response(),
            request_body=request_body,
            model_list=(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "paused-bedrock-deployment", "blocked": True}
                ),
            ),
        )

    assert exc_info.value.status_code == 400
    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_keeps_the_deployment_order_when_the_router_serves_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        request_body={"input": _AWS_SDK_CONVERSE_INPUT},
        model_list=(
            _ordered(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, "anthropic/claude-sonnet-4-6", {"id": "anthropic-api-deployment"}
                ),
                1,
            ),
            _ordered(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "count-log-bedrock-deployment"}
                ),
                2,
            ),
            _ordered(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS,
                    "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                    {"id": "backup-bedrock-deployment"},
                ),
                3,
                weight=1000,
            ),
        ),
    )

    assert result == {"inputTokens": 12}
    assert [line["model_id"] for line in token_count_log_lines()] == ["count-log-bedrock-deployment"]


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_answers_an_aws_sdk_request_with_bedrocks_own_error(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    aws_error_type: Final = "ValidationException:http://internal.amazon.com/coral/com.amazon.bedrock/"
    rejected: Final = httpx.Response(
        400,
        json={"message": "The provided model doesn't support counting tokens."},
        headers={"x-amzn-ErrorType": aws_error_type},
    )

    result: Final = await _bedrock_native_count(
        monkeypatch, respx_mock, rejected, Response(), request_body={"input": _AWS_SDK_CONVERSE_INPUT}
    )

    assert isinstance(result, Response)
    assert (
        result.status_code,
        json.loads(result.body),
        result.headers["x-amzn-errortype"],
        result.headers["x-litellm-call-id"],
    ) == (
        400,
        {"message": "The provided model doesn't support counting tokens."},
        aws_error_type,
        "bedrock-native-count",
    )
    assert [line["status_code"] for line in token_count_log_lines()] == [400]


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ("count-tokens", "model/count-tokens", "v1/messages/count_tokens"))
async def test_bedrock_native_count_tokens_answers_400_for_an_aws_sdk_request_with_no_model_in_its_path(
    respx_mock: respx.MockRouter, endpoint: str
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        handle_bedrock_count_tokens,
    )

    with pytest.raises(HTTPException) as exc_info:
        await handle_bedrock_count_tokens(
            endpoint=endpoint,
            request=Request({"type": "http", "method": "POST", "path": f"/bedrock/{endpoint}", "headers": []}),
            fastapi_response=Response(),
            user_api_key_dict=MagicMock(),
            request_body={"input": _AWS_SDK_CONVERSE_INPUT},
        )

    assert (exc_info.value.status_code, exc_info.value.detail) == (
        400,
        {"error": "Model is required in the request path"},
    )
    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "expected_path"),
    (
        ("team-a", "/model/anthropic.claude-sonnet-4-5-20250929-v1:0/count-tokens"),
        ("team-b", "/model/anthropic.claude-haiku-4-5-20251001-v1:0/count-tokens"),
    ),
)
async def test_bedrock_native_count_tokens_counts_on_the_deployment_the_callers_team_routes_to(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    team_id: str,
    expected_path: str,
) -> None:
    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        model_list=(
            _bedrock_count_deployment(_BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "global-deployment"}),
            _bedrock_count_deployment(
                "model_name_team-a_1",
                "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                {"id": "team-a-deployment", "team_id": "team-a", "team_public_model_name": _BEDROCK_COUNT_ALIAS},
            ),
        ),
        caller=UserAPIKeyAuth(team_id=team_id),
    )

    assert result == {"input_tokens": 12}
    assert respx_mock.calls.last.request.url.path == expected_path


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_keeps_the_deployments_region_and_keys_while_it_is_cooling_down(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
) -> None:
    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        caller=UserAPIKeyAuth(api_key="sk-cooldown-caller"),
        cooled_down_ids=("count-log-bedrock-deployment",),
    )

    assert result == {"input_tokens": 12}
    assert respx_mock.calls.last.request.url.path == "/model/anthropic.claude-haiku-4-5-20251001-v1:0/count-tokens"
    assert respx_mock.calls.last.request.headers["authorization"].startswith(
        "AWS4-HMAC-SHA256 Credential=AKIATESTACCESSKEY/"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "expected_path"),
    (
        ("team-a", "/model/anthropic.claude-sonnet-4-5-20250929-v1:0/count-tokens"),
        ("team-b", "/model/anthropic.claude-haiku-4-5-20251001-v1:0/count-tokens"),
    ),
)
async def test_bedrock_native_count_tokens_counts_on_the_callers_own_deployment_when_every_one_is_at_its_rpm_cap(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    team_id: str,
    expected_path: str,
) -> None:
    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        model_list=(
            _bedrock_count_deployment(
                "model_name_team-a_1",
                "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                {
                    "id": "team-a-deployment",
                    "team_id": "team-a",
                    "team_public_model_name": _BEDROCK_COUNT_ALIAS,
                    "rpm": 1,
                },
            ),
            _bedrock_count_deployment(
                _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "global-deployment", "rpm": 1}
            ),
        ),
        caller=UserAPIKeyAuth(api_key=f"sk-{team_id}-caller", team_id=team_id),
        routing_strategy="usage-based-routing-v2",
        teams_served_first=("team-a", "team-b"),
    )

    assert result == {"input_tokens": 12}
    assert respx_mock.calls.last.request.url.path == expected_path


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_counts_a_proxy_admins_call_on_a_cooling_down_team_deployment(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
) -> None:
    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        model_list=(
            _bedrock_count_deployment(
                "model_name_team-a_1",
                "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                {"id": "team-a-deployment", "team_id": "team-a", "team_public_model_name": _BEDROCK_COUNT_ALIAS},
            ),
        ),
        caller=UserAPIKeyAuth(api_key="sk-admin-caller", user_role=LitellmUserRoles.PROXY_ADMIN),
        cooled_down_ids=("team-a-deployment",),
    )

    assert result == {"input_tokens": 12}
    assert respx_mock.calls.last.request.url.path == "/model/anthropic.claude-sonnet-4-5-20250929-v1:0/count-tokens"


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_keeps_a_proxy_admins_call_off_team_deployments_in_a_mixed_group(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
) -> None:
    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        model_list=(
            _bedrock_count_deployment(
                _BEDROCK_COUNT_ALIAS,
                "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                {"id": "team-a-deployment", "team_id": "team-a"},
            ),
            _bedrock_count_deployment(_BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "global-deployment"}),
        ),
        caller=UserAPIKeyAuth(api_key="sk-admin-caller", user_role=LitellmUserRoles.PROXY_ADMIN),
        cooled_down_ids=("team-a-deployment", "global-deployment"),
    )

    assert result == {"input_tokens": 12}
    assert respx_mock.calls.last.request.url.path == "/model/anthropic.claude-haiku-4-5-20251001-v1:0/count-tokens"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tag", "expected_path"),
    (
        ("account-a", "/model/anthropic.claude-haiku-4-5-20251001-v1:0/count-tokens"),
        ("account-b", "/model/anthropic.claude-sonnet-4-5-20250929-v1:0/count-tokens"),
    ),
)
async def test_bedrock_native_count_tokens_counts_on_a_deployment_the_callers_tags_allow_when_every_one_is_cooling_down(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    tag: str,
    expected_path: str,
) -> None:
    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        request_body={**_BEDROCK_COUNT_BODY, "tags": [tag]},
        model_list=(
            _bedrock_count_deployment(
                _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "account-a-deployment"}, tags=("account-a",)
            ),
            _bedrock_count_deployment(
                _BEDROCK_COUNT_ALIAS,
                "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                {"id": "account-b-deployment"},
                tags=("account-b",),
            ),
        ),
        caller=UserAPIKeyAuth(api_key="sk-tagged-caller"),
        cooled_down_ids=("account-a-deployment", "account-b-deployment"),
        enable_tag_filtering=True,
    )

    assert result == {"input_tokens": 12}
    assert respx_mock.calls.last.request.url.path == expected_path


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_refuses_a_cooled_down_count_when_no_deployment_allows_the_callers_tags(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
) -> None:
    with pytest.raises(HTTPException) as refused:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(200, json={"inputTokens": 12}),
            Response(),
            request_body={**_BEDROCK_COUNT_BODY, "tags": ["account-c"]},
            model_list=(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "account-a-deployment"}, tags=("account-a",)
                ),
            ),
            caller=UserAPIKeyAuth(api_key="sk-tagged-caller"),
            cooled_down_ids=("account-a-deployment",),
            enable_tag_filtering=True,
        )

    assert refused.value.status_code == 429
    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_refuses_a_caller_whose_tags_no_deployment_allows(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
) -> None:
    with pytest.raises(HTTPException) as refused:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(200, json={"inputTokens": 12}),
            Response(),
            request_body={**_BEDROCK_COUNT_BODY, "tags": ["other-team"]},
            model_list=(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "tagged-deployment"}, tags=("team-tag",)
                ),
            ),
            caller=UserAPIKeyAuth(api_key="sk-tagged-caller"),
            enable_tag_filtering=True,
        )

    assert refused.value.status_code == 401
    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_never_counts_on_another_teams_deployment_named_by_id(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
) -> None:
    with pytest.raises(HTTPException):
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(200, json={"inputTokens": 12}),
            Response(),
            request_body={**_BEDROCK_COUNT_BODY, "model": "team-a-deployment"},
            model_list=(
                _bedrock_count_deployment(
                    "model_name_team-a_1",
                    "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                    {"id": "team-a-deployment", "team_id": "team-a", "team_public_model_name": _BEDROCK_COUNT_ALIAS},
                ),
            ),
            caller=UserAPIKeyAuth(api_key="sk-team-b-caller", team_id="team-b"),
        )

    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_refuses_a_saved_alias_target_the_key_may_not_call(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
) -> None:
    with pytest.raises(ProxyException) as refused:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(200, json={"inputTokens": 12}),
            Response(),
            model_list=(
                _bedrock_count_deployment(_BEDROCK_COUNT_ALIAS, _BEDROCK_COUNT_MODEL, {"id": "public-deployment"}),
                _bedrock_count_deployment("private-bedrock", _BEDROCK_COUNT_MODEL, {"id": "private-deployment"}),
            ),
            caller=UserAPIKeyAuth(
                models=[_BEDROCK_COUNT_ALIAS],
                router_settings={"model_group_alias": {_BEDROCK_COUNT_ALIAS: "private-bedrock"}},
            ),
        )

    assert str(refused.value.code) == "403"
    assert len(respx_mock.calls) == 0


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_for_a_model_the_router_does_not_serve_logs_no_error(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAENVACCESSKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "env-secret")
    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        result: Final = await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(200, json={"inputTokens": 7}),
            Response(),
            request_body={**_BEDROCK_COUNT_BODY, "model": "anthropic.claude-haiku-4-5-20251001-v1:0"},
            caller=UserAPIKeyAuth(api_key="sk-direct-caller"),
        )

    assert result == {"input_tokens": 7}
    assert respx_mock.calls.last.request.url.path == "/model/anthropic.claude-haiku-4-5-20251001-v1:0/count-tokens"
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR] == []


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_logs_the_provider_status_when_the_count_fails(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    rejected: Final = httpx.Response(400, json={"message": "The provided model doesn't support counting tokens."})
    with pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(monkeypatch, respx_mock, rejected, Response())

    assert (exc_info.value.status_code, (exc_info.value.headers or {}).get("x-litellm-call-id")) == (
        400,
        "bedrock-native-count",
    )
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "bedrock-native-count",
            "request_model": _BEDROCK_COUNT_ALIAS,
            "model_id": "count-log-bedrock-deployment",
            "model_used": None,
            "input_tokens": None,
            "count_source": None,
            "status_code": 400,
        },
    )


@pytest.mark.parametrize(
    ("aws_status", "aws_message", "log_level", "stream"),
    [
        # Bedrock us-east-1 answered a count for Claude Opus 5.5 with this message on 2026-11-22
        (400, "The provided model doesn't support counting tokens.", logging.WARNING, "stdout"),
        (429, "Too many requests, please wait before trying again.", logging.WARNING, "stdout"),
        (400, "The provided model identifier is invalid.", logging.ERROR, "stderr"),
        (400, "`max_tokens` must be greater than `thinking.budget_tokens`", logging.ERROR, "stderr"),
        (
            400,
            "The provided model doesn't support counting tokens.: Extra inputs are not permitted",
            logging.ERROR,
            "stderr",
        ),
        (403, "The security token included in the request is invalid.", logging.ERROR, "stderr"),
        (404, "The count failed.", logging.ERROR, "stderr"),
        (500, "The count failed.", logging.ERROR, "stderr"),
    ],
)
@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_logs_caller_errors_as_stdout_warnings_and_other_failures_as_errors(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    aws_status: int,
    aws_message: str,
    log_level: int,
    stream: Literal["stdout", "stderr"],
) -> None:
    aws_reply: Final = httpx.Response(aws_status, json={"message": aws_message})
    with caplog.at_level(logging.INFO, logger="LiteLLM Proxy"), pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(monkeypatch, respx_mock, aws_reply, Response())

    assert exc_info.value.status_code == aws_status
    alerts: Final = _proxy_alerts(caplog)
    assert [(record.name, record.levelno) for record in alerts] == [("LiteLLM Proxy", log_level)]
    assert _default_handler_stream(alerts[0], capsys) == stream


def _proxy_alerts(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name.startswith("LiteLLM Proxy") and record.levelno >= logging.WARNING
    ]


def _default_handler_stream(record: logging.LogRecord, capsys: pytest.CaptureFixture[str]) -> str:
    _ = capsys.readouterr()
    routing: Final = LevelRoutingStreamHandler()
    routing.setFormatter(logging.Formatter("%(message)s"))
    routing.emit(record)
    written: Final = capsys.readouterr()
    line: Final = f"{record.getMessage()}\n"
    return {(line, ""): "stdout", ("", line): "stderr"}.get((written.out, written.err), "both or neither")


@pytest.mark.parametrize(
    ("request_body", "problem"),
    [
        ({"model": _BEDROCK_COUNT_ALIAS}, "Request must contain content to count tokens"),
        ({"model": _BEDROCK_COUNT_ALIAS, "messages": []}, "messages parameter is required for Converse input"),
        ({"model": _BEDROCK_COUNT_ALIAS, "messages": [{"role": "user"}]}, "Message 0 must have a 'content' field"),
        ({"model": _BEDROCK_COUNT_ALIAS, "messages": [{"content": "hi"}]}, "Message 0 must have a 'role' field"),
    ],
)
@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_answers_400_for_a_malformed_body_without_calling_bedrock(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    request_body: Mapping[str, object],
    problem: str,
) -> None:
    with caplog.at_level(logging.INFO, logger="LiteLLM Proxy"), pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(
            monkeypatch, respx_mock, httpx.Response(200, json={"inputTokens": 12}), Response(), request_body
        )

    assert (exc_info.value.status_code, exc_info.value.detail) == (400, {"error": problem})
    assert len(respx_mock.calls) == 0
    alerts: Final = _proxy_alerts(caplog)
    assert [(record.name, record.levelno) for record in alerts] == [("LiteLLM Proxy", logging.WARNING)]
    assert _default_handler_stream(alerts[0], capsys) == "stdout"


@pytest.mark.parametrize(
    ("model", "model_id"),
    [
        ("us", "us"),
        ("global", "global"),
        ("apac", "apac"),
        ("bedrock/us", "us"),
        ("converse/us", "us"),
        ("invoke/us", "us"),
        ("bedrock/converse/global", "global"),
    ],
)
@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_for_a_bare_region_prefix_answers_bedrocks_own_400(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    model: str,
    model_id: str,
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        handle_bedrock_count_tokens,
    )

    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATESTACCESSKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    invalid_model: Final = {"message": "The provided model identifier is invalid."}
    respx_mock.post(host="bedrock-runtime.us-east-1.amazonaws.com", path=f"/model/{model_id}/count-tokens").mock(
        return_value=httpx.Response(400, json=invalid_model)
    )
    request: Final = Request(
        {"type": "http", "method": "POST", "path": f"/bedrock/model/{model}/count-tokens", "headers": []}
    )

    with pytest.raises(HTTPException) as exc_info:
        await handle_bedrock_count_tokens(
            endpoint=f"model/{model}/count-tokens",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=MagicMock(),
            request_body={"model": model, "messages": [{"role": "user", "content": "hi"}]},
        )

    assert exc_info.value.status_code == 400
    assert json.loads(exc_info.value.detail["error"]) == invalid_model
    assert len(respx_mock.calls) == 1


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_without_a_model_logs_the_400_it_answers(
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        handle_bedrock_count_tokens,
    )

    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": f"/bedrock/model/{_BEDROCK_COUNT_ALIAS}/count-tokens",
            "headers": [(b"x-litellm-call-id", b"bedrock-native-no-model")],
        }
    )
    with pytest.raises(HTTPException) as exc_info:
        await handle_bedrock_count_tokens(
            endpoint=f"model/{_BEDROCK_COUNT_ALIAS}/count-tokens",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=MagicMock(),
            request_body={"messages": [{"role": "user", "content": "hi"}]},
        )

    assert exc_info.value.status_code == 400
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "bedrock-native-no-model",
            "request_model": None,
            "model_id": None,
            "model_used": None,
            "input_tokens": None,
            "count_source": None,
            "status_code": 400,
        },
    )


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_without_a_model_answers_the_call_id_its_count_line_names(
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        handle_bedrock_count_tokens,
    )

    request: Final = Request(
        {"type": "http", "method": "POST", "path": f"/bedrock/model/{_BEDROCK_COUNT_ALIAS}/count-tokens", "headers": []}
    )
    with pytest.raises(HTTPException) as exc_info:
        await handle_bedrock_count_tokens(
            endpoint=f"model/{_BEDROCK_COUNT_ALIAS}/count-tokens",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=MagicMock(),
            request_body={"messages": [{"role": "user", "content": "hi"}]},
        )

    (line,) = token_count_log_lines()
    assert (exc_info.value.status_code, (exc_info.value.headers or {}).get("x-litellm-call-id")) == (
        400,
        line["litellm_call_id"],
    )


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_with_a_region_only_model_answers_the_validation_error_and_logs_it(
    monkeypatch: pytest.MonkeyPatch,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        handle_bedrock_count_tokens,
    )

    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/bedrock/model/us/count-tokens",
            "headers": [(b"x-litellm-call-id", b"bedrock-native-region-only")],
        }
    )
    with pytest.raises(HTTPException) as exc_info:
        await handle_bedrock_count_tokens(
            endpoint="model/us/count-tokens",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=MagicMock(),
            request_body={"model": "us"},
        )

    assert exc_info.value.detail == {"error": "Request must contain content to count tokens"}
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "bedrock-native-region-only",
            "request_model": "us",
            "model_id": None,
            "model_used": None,
            "input_tokens": None,
            "count_source": None,
            "status_code": exc_info.value.status_code,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment_model", ("bedrock/mantle/anthropic.claude-opus-5-5", "bedrock_mantle/anthropic.claude-opus-5-5")
)
async def test_bedrock_native_count_tokens_counts_a_mantle_deployment_once_on_the_mantle_count_path(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    deployment_model: str,
) -> None:
    monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
    respx_mock.post(host="bedrock-mantle.us-east-1.api.aws", path="/anthropic/v1/messages/count_tokens").mock(
        return_value=httpx.Response(200, json={"input_tokens": 20})
    )

    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(400, json={"message": "The provided model identifier is invalid."}),
        Response(),
        model_list=(_bedrock_count_deployment(_BEDROCK_COUNT_ALIAS, deployment_model, {"id": "mantle-deployment"}),),
    )

    assert result == {"input_tokens": 20}
    assert [str(call.request.url) for call in respx_mock.calls] == [
        "https://bedrock-mantle.us-east-1.api.aws/anthropic/v1/messages/count_tokens"
    ]
    assert token_count_log_lines()[-1]["model_used"] == "anthropic.claude-opus-5-5"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_model", "aws_region_name", "counted_region"),
    (
        ("bedrock/mantle/us-west-2/anthropic.claude-haiku-4-5", None, "us-west-2"),
        ("bedrock_mantle/us-west-2/anthropic.claude-haiku-4-5", None, "us-west-2"),
        ("bedrock/mantle/us-west-2/anthropic.claude-haiku-4-5", "eu-west-1", "eu-west-1"),
    ),
)
async def test_bedrock_native_count_tokens_counts_a_mantle_deployment_in_the_region_its_config_names(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    deployment_model: str,
    aws_region_name: str | None,
    counted_region: str,
) -> None:
    monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    respx_mock.post(host=f"bedrock-mantle.{counted_region}.api.aws", path="/anthropic/v1/messages/count_tokens").mock(
        return_value=httpx.Response(200, json={"input_tokens": 20})
    )

    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(400, json={"message": "The provided model identifier is invalid."}),
        Response(),
        model_list=(
            _bedrock_count_deployment(
                _BEDROCK_COUNT_ALIAS, deployment_model, {"id": "mantle-deployment"}, aws_region_name=aws_region_name
            ),
        ),
    )

    assert result == {"input_tokens": 20}
    assert [str(call.request.url) for call in respx_mock.calls] == [
        f"https://bedrock-mantle.{counted_region}.api.aws/anthropic/v1/messages/count_tokens"
    ]
    assert json.loads(respx_mock.calls[0].request.content)["model"] == "anthropic.claude-haiku-4-5"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_model", "aws_region_name"),
    (
        ("bedrock/mantle/us-west-2/anthropic.claude-haiku-4-5", None),
        ("bedrock/mantle/anthropic.claude-haiku-4-5", "us-west-2"),
    ),
)
async def test_bedrock_native_count_tokens_signs_a_mantle_count_for_the_region_of_the_host_it_reaches(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    deployment_model: str,
    aws_region_name: str | None,
) -> None:
    monkeypatch.setenv("BEDROCK_MANTLE_API_BASE", "https://bedrock-mantle.eu-west-1.api.aws/v1")
    respx_mock.post(host="bedrock-mantle.eu-west-1.api.aws", path="/anthropic/v1/messages/count_tokens").mock(
        return_value=httpx.Response(200, json={"input_tokens": 20})
    )

    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(400, json={"message": "The provided model identifier is invalid."}),
        Response(),
        model_list=(
            _bedrock_count_deployment(
                _BEDROCK_COUNT_ALIAS, deployment_model, {"id": "mantle-deployment"}, aws_region_name=aws_region_name
            ),
        ),
    )

    assert result == {"input_tokens": 20}
    assert len(respx_mock.calls) == 1
    assert "/eu-west-1/bedrock/aws4_request" in respx_mock.calls[0].request.headers["authorization"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment_model", ("bedrock/mantle/openai.gpt-oss-120b", "bedrock_mantle/openai.gpt-oss-120b")
)
async def test_bedrock_native_count_tokens_keeps_a_non_claude_mantle_deployment_on_the_runtime_count_path(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    deployment_model: str,
) -> None:
    monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)

    result: Final = await _bedrock_native_count(
        monkeypatch,
        respx_mock,
        httpx.Response(200, json={"inputTokens": 12}),
        Response(),
        model_list=(_bedrock_count_deployment(_BEDROCK_COUNT_ALIAS, deployment_model, {"id": "mantle-deployment"}),),
    )

    assert result == {"input_tokens": 12}
    assert [call.request.url.host for call in respx_mock.calls] == ["bedrock-runtime.us-east-1.amazonaws.com"]


_MANTLE_COUNT_DEPLOYMENT: Final = _bedrock_count_deployment(
    _BEDROCK_COUNT_ALIAS, "bedrock/mantle/anthropic.claude-opus-5-5", {"id": "mantle-deployment"}
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("malformed_fields", "problem"),
    (
        ({"messages": ["hi"]}, "messages.0: Input should be a valid dictionary"),
        ({"messages": []}, "messages parameter is required"),
        ({"messages": [{"role": "user", "content": "hi"}], "tools": "search"}, "tools: Input should be a valid list"),
    ),
)
async def test_bedrock_native_count_tokens_refuses_a_malformed_mantle_count_as_the_callers_400(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    malformed_fields: Mapping[str, object],
    problem: str,
) -> None:
    monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)

    with pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(400, json={"message": "The provided model identifier is invalid."}),
            Response(),
            request_body={"model": _BEDROCK_COUNT_ALIAS, **malformed_fields},
            model_list=(_MANTLE_COUNT_DEPLOYMENT,),
        )

    assert (exc_info.value.status_code, exc_info.value.detail) == (400, {"error": problem})
    assert respx_mock.calls.call_count == 0


@pytest.mark.asyncio
async def test_bedrock_native_count_tokens_sends_a_mantle_count_without_messages_where_main_did(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)

    with pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(400, json={"message": "The provided model identifier is invalid."}),
            Response(),
            request_body={"model": _BEDROCK_COUNT_ALIAS, "system": "You are terse."},
            model_list=(_MANTLE_COUNT_DEPLOYMENT,),
        )

    assert exc_info.value.status_code == 400
    assert [call.request.url.host for call in respx_mock.calls] == ["bedrock-runtime.us-east-1.amazonaws.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint_param", ("api_base", "aws_bedrock_runtime_endpoint"))
async def test_bedrock_native_count_tokens_keeps_a_mantle_deployment_pinned_to_its_own_endpoint_off_the_public_host(
    monkeypatch: pytest.MonkeyPatch,
    httpx_transport: None,
    respx_mock: respx.MockRouter,
    endpoint_param: str,
) -> None:
    monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
    private_host: Final = "vpce-0a1b2c3d.bedrock-mantle.us-east-1.vpce.amazonaws.com"
    respx_mock.post(host=private_host, path__regex=r"/count-tokens$").mock(
        return_value=httpx.Response(404, json={"message": "Not Found"})
    )

    with pytest.raises(HTTPException) as exc_info:
        await _bedrock_native_count(
            monkeypatch,
            respx_mock,
            httpx.Response(400, json={"message": "The provided model identifier is invalid."}),
            Response(),
            model_list=(
                _bedrock_count_deployment(
                    _BEDROCK_COUNT_ALIAS,
                    "bedrock/mantle/anthropic.claude-opus-5-5",
                    {"id": "mantle-deployment"},
                    endpoint_params={endpoint_param: f"https://{private_host}"},
                ),
            ),
        )

    assert exc_info.value.status_code == 404
    assert [call.request.url.host for call in respx_mock.calls] == [private_host]


class _AzureGroupRouter:
    def __init__(self, captured: list[dict]) -> None:
        self.captured = captured
        route_entry_points_to_stubs(self)

    def get_model_names(self, team_id=None):
        return ["gpt", "other-group"]

    def get_model_list(self, model_name=None, team_id=None):
        rows = [
            {"model_name": "gpt", "litellm_params": {"model": "azure_ai/gpt-5.4-mini", "api_key": "k"}},
            {"model_name": "other-group", "litellm_params": {"model": "azure/gpt-5.4", "api_key": "k"}},
        ]
        return [row for row in rows if model_name is None or row["model_name"] == model_name]

    async def allm_passthrough_route(self, **kwargs):
        self.captured.append(kwargs)
        return httpx.Response(200, json={"ok": True})


class TestAzureRelayDeploymentSegment:
    """A key allowed one model group must not reach another deployment by naming it in the
    ``openai/deployments/<x>`` segment while the group segment picks the credential."""

    def test_models_served_by_group_resolves_each_deployment_to_its_model_name(self):
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import _models_served_by_group

        assert _models_served_by_group(_AzureGroupRouter([]), "gpt") == frozenset({"gpt-5.4-mini"})
        assert _models_served_by_group(_AzureGroupRouter([]), "missing-group") == frozenset()

    def _install(self, monkeypatch, body: dict) -> list[dict]:
        import litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints as ep
        import litellm.proxy.proxy_server as proxy_server

        captured: list[dict] = []

        async def fake_get_request_body(_request):
            return body

        monkeypatch.setattr(proxy_server, "llm_router", _AzureGroupRouter(captured))
        monkeypatch.setattr(ep, "get_request_body", fake_get_request_body)
        return captured

    def _request(self) -> Request:
        request = MagicMock(spec=Request)
        request.method = "POST"
        request.headers = {"content-type": "application/json"}
        request.query_params = {}
        return request

    @pytest.mark.asyncio
    async def test_azure_relay_rejects_a_deployment_the_group_does_not_serve(self, monkeypatch):
        from fastapi import HTTPException

        captured = self._install(monkeypatch, {"model": "gpt", "messages": []})

        with pytest.raises(HTTPException) as exc_info:
            await azure_proxy_route(
                endpoint="gpt/openai/deployments/gpt-5.4/chat/completions",
                request=self._request(),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token", models=["gpt"]),
            )

        assert exc_info.value.status_code == 400
        assert "gpt-5.4" in exc_info.value.detail["error"]
        assert captured == []

    @pytest.mark.asyncio
    async def test_azure_relay_dispatches_the_group_and_its_own_deployment_name(self, monkeypatch):
        captured = self._install(monkeypatch, {"model": "gpt", "messages": []})

        for endpoint in (
            "gpt/openai/deployments/gpt/chat/completions",
            "gpt/openai/deployments/gpt-5.4-mini/chat/completions",
        ):
            await azure_proxy_route(
                endpoint=endpoint,
                request=self._request(),
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token", models=["gpt"]),
            )

        assert [call["model"] for call in captured] == ["gpt", "gpt"]


_AzureRelayUpstream = Callable[[], Awaitable[httpx.Response | AsyncIterator[bytes]]]


async def _azure_relay_json_upstream() -> httpx.Response:
    return httpx.Response(200, json={"id": "resp_1", "model": "gpt-5.4-fallback"}, headers={"x-request-id": "r-1"})


_AZURE_RELAY_GROUP_MODELS: Final = (("gpt-5.4", "azure/gpt-5.4-primary"), ("azure-gpt-5.4", "azure/gpt-5.4-fallback"))


class _AzureBodyModelGroupRouter:
    def __init__(
        self,
        captured: list[dict],
        upstream: _AzureRelayUpstream = _azure_relay_json_upstream,
        group_models: tuple[tuple[str, str], ...] = _AZURE_RELAY_GROUP_MODELS,
    ) -> None:
        self.captured = captured
        self.upstream = upstream
        self.rows = [
            {"model_name": group, "litellm_params": {"model": model, "api_key": "k"}} for group, model in group_models
        ]
        route_entry_points_to_stubs(self)

    def get_model_names(self, team_id=None):
        return [row["model_name"] for row in self.rows]

    def get_model_list(self, model_name=None, team_id=None):
        return [row for row in self.rows if model_name is None or row["model_name"] == model_name]

    async def allm_passthrough_route(self, **kwargs):
        self.captured.append(kwargs)
        return await self.upstream()


class TestAzureBodyModelGroupRelay:
    def _install(
        self,
        monkeypatch: pytest.MonkeyPatch,
        body: dict,
        upstream: _AzureRelayUpstream = _azure_relay_json_upstream,
        group_models: tuple[tuple[str, str], ...] = _AZURE_RELAY_GROUP_MODELS,
    ) -> list[dict]:
        import litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints as ep
        from litellm.proxy import proxy_server

        captured: list[dict] = []

        async def fake_get_request_body(_request: Request) -> dict:
            return body

        monkeypatch.setattr(proxy_server, "llm_router", _AzureBodyModelGroupRouter(captured, upstream, group_models))
        monkeypatch.setattr(ep, "get_request_body", fake_get_request_body)
        monkeypatch.delenv("AZURE_API_BASE", raising=False)
        return captured

    def _request(self, content_type: str = "application/json") -> Request:
        request = MagicMock(spec=Request)
        request.method = "POST"
        request.headers = {"content-type": content_type}
        request.query_params = {"api-version": "2025-03-01-preview"}
        return request

    @pytest.mark.asyncio
    async def test_responses_body_naming_a_model_group_is_relayed_through_the_router(self, monkeypatch):
        body = {"model": "gpt-5.4", "input": "ping", "max_output_tokens": 16}
        captured = self._install(monkeypatch, body)

        result = await azure_proxy_route(
            endpoint="openai/v1/responses",
            request=self._request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert result.status_code == 200
        assert json.loads(result.body) == {"id": "resp_1", "model": "gpt-5.4-fallback"}
        assert result.headers["x-request-id"] == "r-1"
        (relay,) = captured
        assert relay["model"] == "gpt-5.4"
        assert relay["endpoint"] == "openai/v1/responses"
        assert relay["json"] == body
        assert relay["request_query_params"] == {"api-version": "2025-03-01-preview"}
        assert relay["stream"] is False

    @pytest.mark.asyncio
    async def test_streaming_responses_body_naming_a_model_group_is_relayed_as_a_stream(self, monkeypatch):
        async def upstream_events() -> AsyncIterator[bytes]:
            yield b"event: response.created\ndata: {}\n\n"
            yield b"event: response.completed\ndata: {}\n\n"

        async def streaming_upstream() -> AsyncIterator[bytes]:
            return upstream_events()

        captured = self._install(monkeypatch, {"model": "gpt-5.4", "input": "ping", "stream": True}, streaming_upstream)

        result = await azure_proxy_route(
            endpoint="openai/v1/responses",
            request=self._request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert isinstance(result, StreamingResponse)
        streamed = b"".join([chunk async for chunk in result.body_iterator])
        assert streamed == b"event: response.created\ndata: {}\n\nevent: response.completed\ndata: {}\n\n"
        (relay,) = captured
        assert relay["model"] == "gpt-5.4"
        assert relay["stream"] is True

    @pytest.mark.asyncio
    async def test_body_naming_no_model_group_still_goes_to_the_operator_azure_endpoint(self, monkeypatch):
        import litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints as ep

        captured = self._install(monkeypatch, {"model": "gpt-5.4-raw-deployment", "input": "ping"})
        monkeypatch.setenv("AZURE_API_BASE", "https://operator.openai.azure.com")
        monkeypatch.setenv("AZURE_API_KEY", "operator-key")
        routes: list[dict] = []

        def fake_create_pass_through_route(**kwargs):
            routes.append(kwargs)
            return AsyncMock(return_value=Response(content=b"{}", status_code=200))

        monkeypatch.setattr(ep, "create_pass_through_route", fake_create_pass_through_route)

        result = await azure_proxy_route(
            endpoint="openai/v1/responses",
            request=self._request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert result.status_code == 200
        assert captured == []
        (route,) = routes
        assert route["target"] == "https://operator.openai.azure.com/openai/v1/responses"

    @pytest.mark.asyncio
    async def test_deployment_path_keeps_its_direct_route_even_when_the_body_names_a_model_group(self, monkeypatch):
        import litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints as ep

        captured = self._install(monkeypatch, {"model": "gpt-5.4", "messages": [{"role": "user", "content": "ping"}]})
        monkeypatch.setenv("AZURE_API_BASE", "https://operator.openai.azure.com")
        monkeypatch.setenv("AZURE_API_KEY", "operator-key")
        routes: list[dict] = []

        def fake_create_pass_through_route(**kwargs):
            routes.append(kwargs)
            return AsyncMock(return_value=Response(content=b"{}", status_code=200))

        monkeypatch.setattr(ep, "create_pass_through_route", fake_create_pass_through_route)

        result = await azure_proxy_route(
            endpoint="openai/deployments/gpt-5.4-raw-deployment/chat/completions",
            request=self._request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert result.status_code == 200
        assert captured == []
        (route,) = routes
        assert route["target"] == (
            "https://operator.openai.azure.com/openai/deployments/gpt-5.4-raw-deployment/chat/completions"
        )

    @pytest.mark.asyncio
    async def test_non_json_body_is_not_parsed_for_a_model_group(self, monkeypatch):
        import litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints as ep

        captured = self._install(monkeypatch, {"model": "gpt-5.4", "input": "ping"})
        monkeypatch.setenv("AZURE_API_BASE", "https://operator.openai.azure.com")
        monkeypatch.setenv("AZURE_API_KEY", "operator-key")
        routes: list[dict] = []

        def fake_create_pass_through_route(**kwargs):
            routes.append(kwargs)
            return AsyncMock(return_value=Response(content=b"{}", status_code=200))

        monkeypatch.setattr(ep, "create_pass_through_route", fake_create_pass_through_route)

        result = await azure_proxy_route(
            endpoint="openai/v1/responses",
            request=self._request(content_type="text/plain"),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert result.status_code == 200
        assert captured == []
        (route,) = routes
        assert route["target"] == "https://operator.openai.azure.com/openai/v1/responses"

    @pytest.mark.asyncio
    async def test_resource_endpoint_body_naming_a_model_group_keeps_the_operator_account(self, monkeypatch):
        import litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints as ep

        captured = self._install(monkeypatch, {"model": "gpt-5.4", "training_file": "file-abc123"})
        monkeypatch.setenv("AZURE_API_BASE", "https://operator.openai.azure.com")
        monkeypatch.setenv("AZURE_API_KEY", "operator-key")
        routes: list[dict] = []

        def fake_create_pass_through_route(**kwargs):
            routes.append(kwargs)
            return AsyncMock(return_value=Response(content=b"{}", status_code=200))

        monkeypatch.setattr(ep, "create_pass_through_route", fake_create_pass_through_route)

        result = await azure_proxy_route(
            endpoint="openai/v1/fine_tuning/jobs",
            request=self._request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert result.status_code == 200
        assert captured == []
        (route,) = routes
        assert route["target"] == "https://operator.openai.azure.com/openai/v1/fine_tuning/jobs"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "group_models",
        [
            pytest.param((("gpt-5.4", "openai/gpt-4o"),), id="openai_group"),
            pytest.param((("gpt-5.4", "bedrock/anthropic.claude-sonnet-4-5"),), id="bedrock_group"),
        ],
    )
    @pytest.mark.parametrize(
        "endpoint",
        ["openai/v1/responses", "openai/v1/chat/completions", "openai/deployments/gpt-5.4/chat/completions"],
    )
    async def test_model_group_not_served_by_azure_goes_to_the_operator_azure_endpoint(
        self, monkeypatch, group_models, endpoint
    ):
        import litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints as ep

        captured = self._install(monkeypatch, {"model": "gpt-5.4", "input": "ping"}, group_models=group_models)
        monkeypatch.setenv("AZURE_API_BASE", "https://operator.openai.azure.com")
        monkeypatch.setenv("AZURE_API_KEY", "operator-key")
        routes: list[dict] = []

        def fake_create_pass_through_route(**kwargs):
            routes.append(kwargs)
            return AsyncMock(return_value=Response(content=b"{}", status_code=200))

        monkeypatch.setattr(ep, "create_pass_through_route", fake_create_pass_through_route)

        result = await azure_proxy_route(
            endpoint=endpoint,
            request=self._request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert result.status_code == 200
        assert captured == []
        (route,) = routes
        assert route["target"] == f"https://operator.openai.azure.com/{endpoint}"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "group_models",
        [
            pytest.param((("gpt-5.4", "azure_ai/gpt-5.4"),), id="azure_ai_group"),
            pytest.param((("gpt-5.4", "openai/gpt-4o"), ("gpt-5.4", "azure/gpt-5.4-primary")), id="mixed_group"),
        ],
    )
    async def test_model_group_with_an_azure_deployment_is_relayed_through_the_router(self, monkeypatch, group_models):
        captured = self._install(monkeypatch, {"model": "gpt-5.4", "input": "ping"}, group_models=group_models)

        result = await azure_proxy_route(
            endpoint="openai/v1/responses",
            request=self._request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token"),
        )

        assert result.status_code == 200
        assert [relay["model"] for relay in captured] == ["gpt-5.4"]


AZURE_SPEECH_SHORT_AUDIO_ENDPOINT: Final = "/speech/recognition/conversation/cognitiveservices/v1"
AZURE_SPEECH_BATCH_ENDPOINT: Final = "/speechtotext/v3.2/transcriptions"
AZURE_SPEECH_FAST_ENDPOINT: Final = "/speechtotext/transcriptions:transcribe"
AZURE_SPEECH_PCM16_HEADER: Final = b"RIFF\x24\x0c\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\x0c\x00\x00"
AZURE_SPEECH_WAV_BYTES: Final = AZURE_SPEECH_PCM16_HEADER + b"\x00" * 3072
AZURE_SPEECH_WAV_SECONDS: Final = 3072 / (16000 * 2)
AZURE_SPEECH_NON_UTF8_WAV_BYTES: Final = AZURE_SPEECH_PCM16_HEADER + bytes(range(256)) * 12
AZURE_SPEECH_TRANSCRIPT: Final = {"RecognitionStatus": "Success", "DisplayText": "The eagle has landed."}


def _azure_speech_test_client(monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth) -> TestClient:
    from litellm.proxy.proxy_server import app

    monkeypatch.setenv("AZURE_SPEECH_API_KEY", "server-subscription-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "eastus")
    monkeypatch.delenv("AZURE_SPEECH_API_BASE", raising=False)
    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: caller)
    return TestClient(app)


@pytest.fixture
def azure_speech_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    yield _azure_speech_test_client(monkeypatch, UserAPIKeyAuth(api_key="sk-virtual"))


@pytest.fixture
def azure_speech_admin_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    yield _azure_speech_test_client(
        monkeypatch, UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    )


class TestAzureSpeechProxyRoute:
    """Drives the real FastAPI route with respx standing in for the Azure hosts only."""

    def test_short_audio_forwards_raw_wav_bytes_with_server_key(self, azure_speech_client: TestClient) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(f"https://eastus.stt.speech.microsoft.com{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}").mock(
                return_value=httpx.Response(200, json=AZURE_SPEECH_TRANSCRIPT)
            )

            response = azure_speech_client.post(
                f"/azure_speech{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}",
                params={"language": "en-US", "format": "detailed"},
                content=AZURE_SPEECH_WAV_BYTES,
                headers={
                    "Content-Type": "audio/wav; codecs=audio/pcm; samplerate=16000",
                    "Authorization": "Bearer sk-virtual",
                    "Ocp-Apim-Subscription-Key": "caller-supplied-key",
                    "x-pass-ocp-apim-subscription-key": "caller-supplied-key",
                },
            )

        assert (response.status_code, response.json()) == (200, AZURE_SPEECH_TRANSCRIPT)
        sent = route.calls.last.request
        assert sent.content == AZURE_SPEECH_WAV_BYTES
        assert dict(sent.url.params) == {"language": "en-US", "format": "detailed"}
        assert sent.headers["ocp-apim-subscription-key"] == "server-subscription-key"
        assert sent.headers["content-type"] == "audio/wav; codecs=audio/pcm; samplerate=16000"
        assert "authorization" not in sent.headers
        assert "caller-supplied-key" not in repr(sent.headers)

    def test_admin_batch_job_creation_goes_to_the_cognitive_services_host(
        self, azure_speech_admin_client: TestClient
    ) -> None:
        body: Final = {"contentUrls": ["https://example.com/a.wav"], "locale": "en-US", "displayName": "job"}
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(f"https://eastus.api.cognitive.microsoft.com{AZURE_SPEECH_BATCH_ENDPOINT}").mock(
                return_value=httpx.Response(201, json={"self": "https://eastus.api.cognitive.microsoft.com/x"})
            )

            response = azure_speech_admin_client.post(
                f"/azure_speech{AZURE_SPEECH_BATCH_ENDPOINT}",
                json=body,
                headers={"Authorization": "Bearer sk-admin"},
            )

        assert response.status_code == 201
        sent = route.calls.last.request
        assert json.loads(sent.content) == body
        assert sent.headers["ocp-apim-subscription-key"] == "server-subscription-key"
        assert "authorization" not in sent.headers

    @pytest.mark.parametrize(
        "method,endpoint",
        [
            ("POST", AZURE_SPEECH_BATCH_ENDPOINT),
            ("POST", "/speechtotext/v3.2/models"),
            ("PUT", "/speechtotext/v3.2/endpoints/8a5d3f2c-0b1e-4c7d-9e6f-1234567890ab"),
            ("GET", AZURE_SPEECH_BATCH_ENDPOINT),
            ("GET", f"{AZURE_SPEECH_BATCH_ENDPOINT}/8a5d3f2c-0b1e-4c7d-9e6f-1234567890ab/files"),
            ("PATCH", f"{AZURE_SPEECH_BATCH_ENDPOINT}/8a5d3f2c-0b1e-4c7d-9e6f-1234567890ab"),
            ("DELETE", f"{AZURE_SPEECH_BATCH_ENDPOINT}/8a5d3f2c-0b1e-4c7d-9e6f-1234567890ab"),
        ],
    )
    def test_non_admin_key_cannot_manage_shared_batch_resources(
        self, azure_speech_client: TestClient, method: str, endpoint: str
    ) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            catch_all = upstream.route().mock(return_value=httpx.Response(200, json={"status": "Succeeded"}))

            response = azure_speech_client.request(
                method,
                f"/azure_speech{endpoint}",
                json={"contentUrls": ["https://example.com/a.wav"], "locale": "en-US"},
                headers={"Authorization": "Bearer sk-virtual"},
            )

        assert response.status_code == 403, response.text
        assert AZURE_SPEECH_FAST_ENDPOINT in response.text
        assert not catch_all.called

    def test_non_admin_key_can_still_fast_transcribe_in_the_batch_family(self, azure_speech_client: TestClient) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post(f"https://eastus.api.cognitive.microsoft.com{AZURE_SPEECH_FAST_ENDPOINT}").mock(
                return_value=httpx.Response(200, json={"durationMilliseconds": 640, "combinedPhrases": []})
            )

            response = azure_speech_client.post(
                f"/azure_speech{AZURE_SPEECH_FAST_ENDPOINT}",
                params={"api-version": "2024-11-15"},
                files={"audio": ("eagle.wav", AZURE_SPEECH_WAV_BYTES, "audio/wav")},
                data={"definition": json.dumps({"locales": ["en-US"]})},
                headers={"Authorization": "Bearer sk-virtual"},
            )

        assert response.status_code == 200

    def test_admin_key_reads_and_deletes_batch_jobs(self, azure_speech_admin_client: TestClient) -> None:
        job_path: Final = f"{AZURE_SPEECH_BATCH_ENDPOINT}/8a5d3f2c-0b1e-4c7d-9e6f-1234567890ab"
        with respx.mock(assert_all_called=True) as upstream:
            upstream.get(f"https://eastus.api.cognitive.microsoft.com{job_path}").mock(
                return_value=httpx.Response(200, json={"status": "Succeeded"})
            )
            upstream.delete(f"https://eastus.api.cognitive.microsoft.com{job_path}").mock(
                return_value=httpx.Response(204)
            )

            statuses = [
                azure_speech_admin_client.get(f"/azure_speech{job_path}", headers={"Authorization": "Bearer sk-admin"}),
                azure_speech_admin_client.delete(
                    f"/azure_speech{job_path}", headers={"Authorization": "Bearer sk-admin"}
                ),
            ]

        assert [r.status_code for r in statuses] == [200, 204]

    def test_fast_transcription_multipart_upload_is_forwarded_byte_for_byte(
        self, azure_speech_client: TestClient
    ) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(f"https://eastus.api.cognitive.microsoft.com{AZURE_SPEECH_FAST_ENDPOINT}").mock(
                return_value=httpx.Response(200, json={"durationMilliseconds": 640, "combinedPhrases": []})
            )

            response = azure_speech_client.post(
                f"/azure_speech{AZURE_SPEECH_FAST_ENDPOINT}",
                params={"api-version": "2024-11-15"},
                files={"audio": ("eagle.wav", AZURE_SPEECH_NON_UTF8_WAV_BYTES, "audio/wav")},
                data={"definition": json.dumps({"locales": ["en-US"]})},
                headers={"Authorization": "Bearer sk-virtual"},
            )

        assert response.status_code == 200
        sent = route.calls.last.request
        assert sent.headers["content-type"].startswith("multipart/form-data; boundary=")
        assert dict(sent.url.params) == {"api-version": "2024-11-15"}
        assert AZURE_SPEECH_NON_UTF8_WAV_BYTES in sent.content
        assert b'name="definition"' in sent.content
        assert sent.headers["ocp-apim-subscription-key"] == "server-subscription-key"
        assert "authorization" not in sent.headers

    def test_batch_get_is_forwarded_with_the_job_id_path(self, azure_speech_admin_client: TestClient) -> None:
        job_path: Final = f"{AZURE_SPEECH_BATCH_ENDPOINT}/8a5d3f2c-0b1e-4c7d-9e6f-1234567890ab/files"
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.get(f"https://eastus.api.cognitive.microsoft.com{job_path}").mock(
                return_value=httpx.Response(200, json={"values": []})
            )

            response = azure_speech_admin_client.get(
                f"/azure_speech{job_path}", headers={"Authorization": "Bearer sk-admin"}
            )

        assert (response.status_code, response.json()) == (200, {"values": []})
        assert route.calls.last.request.headers["ocp-apim-subscription-key"] == "server-subscription-key"

    @pytest.mark.parametrize("method", ["GET", "POST"])
    def test_batch_requests_are_logged_as_azure_speech_not_assemblyai(
        self, azure_speech_admin_client: TestClient, monkeypatch: pytest.MonkeyPatch, method: str
    ) -> None:
        from litellm.integrations.custom_logger import CustomLogger

        class _Recorder(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.payloads: list[dict[str, object]] = []  # mutable-ok: test recorder accumulates callback payloads

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
                self.payloads.append(kwargs["standard_logging_object"])

        recorder: Final = _Recorder()
        monkeypatch.setattr(litellm, "_async_success_callback", [*litellm._async_success_callback, recorder])
        with respx.mock(assert_all_called=True) as upstream:
            upstream.request(method, f"https://eastus.api.cognitive.microsoft.com{AZURE_SPEECH_BATCH_ENDPOINT}").mock(
                return_value=httpx.Response(200, json={"values": []})
            )

            response = azure_speech_admin_client.request(
                method,
                f"/azure_speech{AZURE_SPEECH_BATCH_ENDPOINT}",
                json={"locale": "en-US"} if method == "POST" else None,
                headers={"Authorization": "Bearer sk-admin"},
            )

        assert response.status_code == 200
        assert [(p["model"], p["custom_llm_provider"], p["response_cost"]) for p in recorder.payloads] == [
            ("azure_speech/batch-transcription", "azure_speech", 0.0)
        ]

    def test_fast_transcription_spend_is_priced_from_duration_milliseconds(
        self, azure_speech_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.integrations.custom_logger import CustomLogger

        class _Recorder(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.payloads: list[dict[str, object]] = []  # mutable-ok: test recorder accumulates callback payloads

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
                self.payloads.append(kwargs["standard_logging_object"])

        recorder: Final = _Recorder()
        monkeypatch.setattr(litellm, "_async_success_callback", [*litellm._async_success_callback, recorder])
        monkeypatch.setitem(
            litellm.model_cost,
            "azure/speech/azure-stt",
            {
                "litellm_provider": "azure",
                "mode": "audio_transcription",
                "input_cost_per_second": 0.25,
                "output_cost_per_second": 0.0,
            },
        )
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post(f"https://eastus.api.cognitive.microsoft.com{AZURE_SPEECH_FAST_ENDPOINT}").mock(
                return_value=httpx.Response(200, json={"durationMilliseconds": 5061, "combinedPhrases": []})
            )

            response = azure_speech_client.post(
                f"/azure_speech{AZURE_SPEECH_FAST_ENDPOINT}",
                params={"api-version": "2024-11-15"},
                files={"audio": ("eagle.wav", AZURE_SPEECH_WAV_BYTES, "audio/wav")},
                data={"definition": json.dumps({"locales": ["en-US"]})},
                headers={"Authorization": "Bearer sk-virtual"},
            )

        assert response.status_code == 200
        assert [(p["model"], p["custom_llm_provider"]) for p in recorder.payloads] == [
            ("azure_speech/fast-transcription", "azure_speech")
        ]
        assert recorder.payloads[0]["response_cost"] == pytest.approx(5.061 * 0.25)

    def test_short_audio_spend_is_priced_from_the_recognized_duration(
        self, azure_speech_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.integrations.custom_logger import CustomLogger

        class _Recorder(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.payloads: list[dict[str, object]] = []  # mutable-ok: test recorder accumulates callback payloads

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
                self.payloads.append(kwargs["standard_logging_object"])

        recorder: Final = _Recorder()
        monkeypatch.setattr(litellm, "_async_success_callback", [*litellm._async_success_callback, recorder])
        monkeypatch.setitem(
            litellm.model_cost,
            "azure/speech/azure-stt",
            {
                "litellm_provider": "azure",
                "mode": "audio_transcription",
                "input_cost_per_second": 0.25,
                "output_cost_per_second": 0.0,
            },
        )
        transcript: Final = {**AZURE_SPEECH_TRANSCRIPT, "Offset": 10_000_000, "Duration": 30_000_000}
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post(f"https://eastus.stt.speech.microsoft.com{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}").mock(
                return_value=httpx.Response(200, json=transcript)
            )

            response = azure_speech_client.post(
                f"/azure_speech{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}",
                content=AZURE_SPEECH_WAV_BYTES,
                headers={"Content-Type": "audio/wav", "Authorization": "Bearer sk-virtual"},
            )

        assert response.status_code == 200
        assert [(p["model"], p["custom_llm_provider"]) for p in recorder.payloads] == [
            ("azure_speech/short-audio", "azure_speech")
        ]
        assert recorder.payloads[0]["response_cost"] == pytest.approx(4.0 * 0.25)

    def test_api_base_wins_over_region_for_both_families(
        self, azure_speech_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AZURE_SPEECH_API_BASE", "https://my-speech.cognitiveservices.azure.com")
        with respx.mock(assert_all_called=True) as upstream:
            short_audio = upstream.post(
                f"https://my-speech.cognitiveservices.azure.com{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}"
            ).mock(return_value=httpx.Response(200, json=AZURE_SPEECH_TRANSCRIPT))
            fast = upstream.post(f"https://my-speech.cognitiveservices.azure.com{AZURE_SPEECH_FAST_ENDPOINT}").mock(
                return_value=httpx.Response(200, json={"durationMilliseconds": 640, "combinedPhrases": []})
            )

            azure_speech_client.post(
                f"/azure_speech{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}",
                content=AZURE_SPEECH_WAV_BYTES,
                headers={"Content-Type": "audio/wav", "Authorization": "Bearer sk-virtual"},
            )
            azure_speech_client.post(
                f"/azure_speech{AZURE_SPEECH_FAST_ENDPOINT}",
                params={"api-version": "2024-11-15"},
                files={"audio": ("eagle.wav", AZURE_SPEECH_WAV_BYTES, "audio/wav")},
                data={"definition": json.dumps({"locales": ["en-US"]})},
                headers={"Authorization": "Bearer sk-virtual"},
            )

        assert short_audio.called and fast.called

    @pytest.mark.parametrize("endpoint", ["openai/deployments/whisper/audio/transcriptions", "speech", "speechtotext"])
    def test_unknown_path_family_is_rejected_before_any_upstream_call(
        self, azure_speech_client: TestClient, endpoint: str
    ) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            catch_all = upstream.route().mock(return_value=httpx.Response(200))

            response = azure_speech_client.post(
                f"/azure_speech/{endpoint}", content=b"x", headers={"Authorization": "Bearer sk-virtual"}
            )

        assert response.status_code == 400
        assert not catch_all.called

    def test_missing_region_and_base_is_rejected_before_any_upstream_call(
        self, azure_speech_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("AZURE_SPEECH_REGION")
        with respx.mock(assert_all_called=False) as upstream:
            catch_all = upstream.route().mock(return_value=httpx.Response(200))

            response = azure_speech_client.post(
                f"/azure_speech{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}",
                content=AZURE_SPEECH_WAV_BYTES,
                headers={"Content-Type": "audio/wav", "Authorization": "Bearer sk-virtual"},
            )

        assert response.status_code == 400
        assert "AZURE_SPEECH_REGION" in response.text
        assert not catch_all.called

    def test_missing_api_key_is_rejected_before_any_upstream_call(
        self, azure_speech_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("AZURE_SPEECH_API_KEY")
        with respx.mock(assert_all_called=False) as upstream:
            catch_all = upstream.route().mock(return_value=httpx.Response(200))

            response = azure_speech_client.post(
                f"/azure_speech{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}",
                content=AZURE_SPEECH_WAV_BYTES,
                headers={"Content-Type": "audio/wav", "Authorization": "Bearer sk-virtual"},
            )

        assert response.status_code == 400
        assert "AZURE_SPEECH_API_KEY" in response.text
        assert not catch_all.called

    def test_azure_speech_is_a_mapped_pass_through_route(self) -> None:
        from litellm.proxy._types import LiteLLMRoutes

        assert "/azure_speech" in LiteLLMRoutes.mapped_pass_through_routes.value

    def test_short_audio_with_no_recognized_speech_is_billed_for_the_uploaded_audio(
        self, azure_speech_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.integrations.custom_logger import CustomLogger

        class _Recorder(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.payloads: list[dict[str, object]] = []  # mutable-ok: test recorder accumulates callback payloads

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
                self.payloads.append(kwargs["standard_logging_object"])

        recorder: Final = _Recorder()
        monkeypatch.setattr(litellm, "_async_success_callback", [*litellm._async_success_callback, recorder])
        monkeypatch.setitem(
            litellm.model_cost,
            "azure/speech/azure-stt",
            {
                "litellm_provider": "azure",
                "mode": "audio_transcription",
                "input_cost_per_second": 0.25,
                "output_cost_per_second": 0.0,
            },
        )
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post(f"https://eastus.stt.speech.microsoft.com{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}").mock(
                return_value=httpx.Response(200, json={"RecognitionStatus": "NoMatch", "Offset": 0, "Duration": 0})
            )

            response = azure_speech_client.post(
                f"/azure_speech{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}",
                content=AZURE_SPEECH_WAV_BYTES,
                headers={"Content-Type": "audio/wav", "Authorization": "Bearer sk-virtual"},
            )

        assert response.status_code == 200
        assert [p["model"] for p in recorder.payloads] == ["azure_speech/short-audio"]
        assert recorder.payloads[0]["response_cost"] == pytest.approx(AZURE_SPEECH_WAV_SECONDS * 0.25)


class TestAzureSpeechProxyRoutePathTraversal:
    """Calls the route function directly because httpx clients resolve dot segments before sending."""

    @pytest.mark.parametrize(
        "endpoint",
        [
            f"speech/..{AZURE_SPEECH_BATCH_ENDPOINT}",
            f"speech/recognition/../..{AZURE_SPEECH_BATCH_ENDPOINT}/",
            f"speech/./..{AZURE_SPEECH_BATCH_ENDPOINT}/8a5d3f2c-0b1e-4c7d-9e6f-1234567890ab",
        ],
    )
    @pytest.mark.asyncio
    async def test_dot_segments_cannot_reach_shared_batch_resources_with_a_non_admin_key(
        self, monkeypatch: pytest.MonkeyPatch, endpoint: str
    ) -> None:
        monkeypatch.setenv("AZURE_SPEECH_API_KEY", "server-subscription-key")
        monkeypatch.setenv("AZURE_SPEECH_REGION", "eastus")
        monkeypatch.delenv("AZURE_SPEECH_API_BASE", raising=False)
        request: Final = MagicMock(spec=Request)
        request.method = "GET"

        with pytest.raises(HTTPException) as denied:
            await azure_speech_proxy_route(
                endpoint=endpoint,
                request=request,
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-virtual"),
            )

        assert denied.value.status_code == 403
        assert AZURE_SPEECH_FAST_ENDPOINT in str(denied.value.detail)


def _azure_speech_real_auth_attrs(custom_auth: object | None = None) -> dict[str, object]:
    from litellm.caching.caching import DualCache
    from litellm.proxy.utils import ProxyLogging

    user_api_key_cache: Final = UserApiKeyCache()
    return {
        "prisma_client": None,
        "user_api_key_cache": user_api_key_cache,
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=user_api_key_cache),
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": None,
        "open_telemetry_logger": None,
        "user_custom_auth": custom_auth,
        "litellm_jwtauth": LiteLLM_JWTAuth(),
    }


class TestAzureSpeechRawBodyThroughRealAuth:
    """user_api_key_auth reads the body before the route runs; raw audio must not be parsed as JSON."""

    def _post(
        self, monkeypatch: pytest.MonkeyPatch, path: str, api_key: str, content_type: str, body: bytes
    ) -> httpx.Response:
        from litellm.proxy.proxy_server import app

        monkeypatch.delitem(app.dependency_overrides, user_api_key_auth, raising=False)
        monkeypatch.setenv("AZURE_SPEECH_API_KEY", "server-subscription-key")
        monkeypatch.setenv("AZURE_SPEECH_REGION", "eastus")
        monkeypatch.delenv("AZURE_SPEECH_API_BASE", raising=False)
        monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        with patch.multiple(  # test-quality-ok: the real user_api_key_auth reads proxy_server module globals (master_key, caches) that have no injection seam
            "litellm.proxy.proxy_server", **_azure_speech_real_auth_attrs()
        ):
            client = TestClient(app)
            return client.post(
                path,
                params={"language": "en-US"},
                content=body,
                headers={"Content-Type": content_type, "Authorization": f"Bearer {api_key}"},
            )

    def _post_wav(
        self, monkeypatch: pytest.MonkeyPatch, path: str, api_key: str, body: bytes = AZURE_SPEECH_WAV_BYTES
    ) -> httpx.Response:
        return self._post(monkeypatch, path, api_key, "audio/wav", body)

    @pytest.mark.parametrize("body", [AZURE_SPEECH_WAV_BYTES, AZURE_SPEECH_NON_UTF8_WAV_BYTES], ids=["ascii", "binary"])
    def test_master_key_with_raw_wav_body_reaches_azure_without_a_parse_attempt(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, body: bytes
    ) -> None:
        with respx.mock(assert_all_called=True) as upstream, caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
            route = upstream.post(f"https://eastus.stt.speech.microsoft.com{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}").mock(
                return_value=httpx.Response(200, json=AZURE_SPEECH_TRANSCRIPT)
            )

            response = self._post_wav(
                monkeypatch, f"/azure_speech{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}", "sk-master-key", body=body
            )

        assert (response.status_code, response.json()) == (200, AZURE_SPEECH_TRANSCRIPT)
        assert route.calls.last.request.content == body
        assert [record.message for record in caplog.records if "request body" in record.message] == []

    def test_wrong_litellm_key_with_raw_wav_body_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            catch_all = upstream.route().mock(return_value=httpx.Response(200))

            response = self._post_wav(monkeypatch, f"/azure_speech{AZURE_SPEECH_SHORT_AUDIO_ENDPOINT}", "sk-wrong")

        assert response.status_code in (400, 401), response.text
        assert not catch_all.called

    def test_master_key_with_multipart_batch_upload_is_forwarded_byte_for_byte(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        boundary: Final = "lit7939boundary"
        multipart_body: Final = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="definition"\r\n\r\n'.encode()
            + json.dumps({"locales": ["en-US"]}).encode()
            + f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="eagle.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n".encode()
            + AZURE_SPEECH_NON_UTF8_WAV_BYTES
            + f"\r\n--{boundary}--\r\n".encode()
        )
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(f"https://eastus.api.cognitive.microsoft.com{AZURE_SPEECH_BATCH_ENDPOINT}").mock(
                return_value=httpx.Response(201, json={"status": "NotStarted"})
            )

            response = self._post(
                monkeypatch,
                f"/azure_speech{AZURE_SPEECH_BATCH_ENDPOINT}",
                "sk-master-key",
                f"multipart/form-data; boundary={boundary}",
                multipart_body,
            )

        assert (response.status_code, response.json()) == (201, {"status": "NotStarted"})
        sent = route.calls.last.request
        assert sent.content == multipart_body
        assert sent.headers["content-type"] == f"multipart/form-data; boundary={boundary}"
        assert sent.headers["ocp-apim-subscription-key"] == "server-subscription-key"

    @pytest.mark.parametrize("content_type", ["audio/wav", "multipart/form-data; boundary=x"])
    def test_wrong_litellm_key_with_multipart_batch_upload_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, content_type: str
    ) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            catch_all = upstream.route().mock(return_value=httpx.Response(200))

            response = self._post(
                monkeypatch, f"/azure_speech{AZURE_SPEECH_BATCH_ENDPOINT}", "sk-wrong", content_type, b"--x--\r\n"
            )

        assert response.status_code in (400, 401), response.text
        assert not catch_all.called

    def test_audio_content_type_off_the_azure_speech_route_is_still_parsed_as_json(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        response = self._post_wav(monkeypatch, "/v1/chat/completions", "sk-master-key", body=b'{}{"model": "gpt-4o"}')

        assert response.status_code == 400
        assert "Invalid JSON payload" in response.text


class _CountingCustomAuth:
    def __init__(self, only_accepts: str | None = None) -> None:
        self.only_accepts: Final = only_accepts
        self.api_keys_seen: tuple[str | None, ...] = ()

    async def __call__(self, request: Request, api_key: str | None) -> UserAPIKeyAuth:
        self.api_keys_seen = (*self.api_keys_seen, api_key)
        if self.only_accepts is not None and api_key != self.only_accepts:
            raise ValueError("unknown caller")
        return UserAPIKeyAuth(user_id=f"custom-auth-caller-{len(self.api_keys_seen)}")


class _ServedCallerRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.served_user_ids: tuple[str | None, ...] = ()

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> dict:
        self.served_user_ids = (*self.served_user_ids, user_api_key_dict.user_id)
        return data


class TestVertexPassthroughAuthenticatesOncePerRequest:
    """Each Vertex pass-through request runs the proxy's auth once and is served as the caller that auth resolved"""

    PROJECT: Final = "vertex-proj"
    VIRTUAL_KEY: Final = "sk-vertex-caller"
    GENERATE_CONTENT: Final = (
        "v1/projects/vertex-proj/locations/us-central1/publishers/google/models/gemini-3.8-flash:generateContent"
    )
    DISCOVERY_SEARCH: Final = (
        "v1/projects/vertex-proj/locations/global/collections/default_collection/engines/support-engine"
        "/servingConfigs/default_search:search"
    )
    GEMINI_ANSWER: Final = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
    }

    def _post(
        self,
        monkeypatch: pytest.MonkeyPatch,
        path: str,
        headers: Mapping[str, str],
        custom_auth: _CountingCustomAuth,
        credential_locations: tuple[str, ...],
    ) -> tuple[httpx.Response, _ServedCallerRecorder]:
        from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import (
            PassthroughEndpointRouter,
        )
        from litellm.proxy.proxy_server import app

        router: Final = PassthroughEndpointRouter()
        for location in credential_locations:
            router.add_vertex_credentials(
                project_id=self.PROJECT, location=location, vertex_credentials="vertex-service-account"
            )
        recorder: Final = _ServedCallerRecorder()
        monkeypatch.setattr(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router", router
        )
        monkeypatch.delitem(app.dependency_overrides, user_api_key_auth, raising=False)
        monkeypatch.setattr(litellm, "callbacks", [recorder])
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        with (
            patch.multiple(  # test-quality-ok: the real user_api_key_auth reads proxy_server module globals (custom auth, master_key, caches) that have no injection seam
                "litellm.proxy.proxy_server", **_azure_speech_real_auth_attrs(custom_auth)
            ),
            patch(  # test-quality-ok: the route mints its Google token through its own VertexBase, nothing injects the credential loader
                "litellm.llms.vertex_ai.vertex_llm_base.VertexBase.load_auth",
                return_value=(Mock(token="google-access-token"), self.PROJECT),
            ),
        ):
            response: Final = TestClient(app).post(
                path, json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}, headers=dict(headers)
            )
        return response, recorder

    @pytest.mark.parametrize("route_prefix", ["/vertex_ai", "/vertex-ai"])
    def test_generate_content_runs_custom_auth_once_and_is_served_as_its_caller(
        self, monkeypatch: pytest.MonkeyPatch, route_prefix: str
    ) -> None:
        custom_auth: Final = _CountingCustomAuth()
        vertex_url: Final = f"https://us-central1-aiplatform.googleapis.com/{self.GENERATE_CONTENT}"
        with respx.mock(assert_all_called=True) as upstream:
            vertex: Final = upstream.post(vertex_url).mock(return_value=httpx.Response(200, json=self.GEMINI_ANSWER))

            response, recorder = self._post(
                monkeypatch,
                f"{route_prefix}/{self.GENERATE_CONTENT}",
                {"Authorization": f"Bearer {self.VIRTUAL_KEY}"},
                custom_auth,
                ("us-central1",),
            )

        assert response.status_code == 200, response.text
        assert custom_auth.api_keys_seen == (self.VIRTUAL_KEY,)
        assert recorder.served_user_ids == ("custom-auth-caller-1",)
        assert vertex.call_count == 1

    def test_discovery_search_runs_custom_auth_once_and_is_served_as_its_caller(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        custom_auth: Final = _CountingCustomAuth()
        with respx.mock(assert_all_called=True) as upstream:
            discovery: Final = upstream.post(f"https://discoveryengine.googleapis.com/{self.DISCOVERY_SEARCH}").mock(
                return_value=httpx.Response(200, json={"results": []})
            )

            response, recorder = self._post(
                monkeypatch,
                f"/vertex_ai/discovery/{self.DISCOVERY_SEARCH}",
                {"Authorization": f"Bearer {self.VIRTUAL_KEY}"},
                custom_auth,
                ("global",),
            )

        assert (response.status_code, response.json()) == (200, {"results": []})
        assert custom_auth.api_keys_seen == (self.VIRTUAL_KEY,)
        assert recorder.served_user_ids == ("custom-auth-caller-1",)
        assert discovery.call_count == 1

    @pytest.mark.parametrize("scheme", ["bearer", "Basic"])
    @pytest.mark.parametrize(
        "route, upstream_url, credential_location, answer",
        [
            (
                f"/vertex_ai/{GENERATE_CONTENT}",
                f"https://us-central1-aiplatform.googleapis.com/{GENERATE_CONTENT}",
                "us-central1",
                GEMINI_ANSWER,
            ),
            (
                f"/vertex_ai/discovery/{DISCOVERY_SEARCH}",
                f"https://discoveryengine.googleapis.com/{DISCOVERY_SEARCH}",
                "global",
                {"results": []},
            ),
        ],
        ids=["generate_content", "discovery_search"],
    )
    def test_x_litellm_api_key_with_any_auth_scheme_authenticates_once_on_every_vertex_route(
        self,
        monkeypatch: pytest.MonkeyPatch,
        scheme: str,
        route: str,
        upstream_url: str,
        credential_location: str,
        answer: Mapping[str, object],
    ) -> None:
        custom_auth: Final = _CountingCustomAuth(only_accepts=self.VIRTUAL_KEY)
        with respx.mock(assert_all_called=True) as upstream:
            google: Final = upstream.post(upstream_url).mock(return_value=httpx.Response(200, json=answer))

            response, recorder = self._post(
                monkeypatch,
                route,
                {"x-litellm-api-key": f"{scheme} {self.VIRTUAL_KEY}"},
                custom_auth,
                (credential_location,),
            )

        assert response.status_code == 200, response.text
        assert custom_auth.api_keys_seen == (self.VIRTUAL_KEY,)
        assert recorder.served_user_ids == ("custom-auth-caller-1",)
        assert google.call_count == 1

    def test_x_litellm_api_key_authenticates_once_and_is_never_forwarded_without_a_vertex_credential(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        custom_auth: Final = _CountingCustomAuth()
        with respx.mock(assert_all_called=False) as upstream:
            google: Final = upstream.route().mock(return_value=httpx.Response(200))

            response, _ = self._post(
                monkeypatch,
                f"/vertex_ai/{self.GENERATE_CONTENT}",
                {"x-litellm-api-key": self.VIRTUAL_KEY},
                custom_auth,
                (),
            )

        assert response.status_code == 401, response.text
        assert custom_auth.api_keys_seen == (self.VIRTUAL_KEY,)
        assert not google.called

    @pytest.mark.parametrize("header", ["x-goog-api-key", "x-api-key", "API-Key", "Ocp-Apim-Subscription-Key"])
    def test_key_outside_litellm_headers_is_rejected_and_never_reaches_google_without_a_vertex_credential(
        self, monkeypatch: pytest.MonkeyPatch, header: str
    ) -> None:
        custom_auth: Final = _CountingCustomAuth(only_accepts=self.VIRTUAL_KEY)
        with respx.mock(assert_all_called=False) as upstream:
            google: Final = upstream.route().mock(return_value=httpx.Response(200))

            response, recorder = self._post(
                monkeypatch, f"/vertex_ai/{self.GENERATE_CONTENT}", {header: self.VIRTUAL_KEY}, custom_auth, ()
            )

        assert response.status_code == 401, response.text
        assert self.VIRTUAL_KEY not in custom_auth.api_keys_seen
        assert recorder.served_user_ids == ()
        assert not google.called

    @pytest.mark.parametrize("path", [f"/vertex_ai/{GENERATE_CONTENT}", f"/vertex_ai/discovery/{DISCOVERY_SEARCH}"])
    def test_request_without_a_key_hands_custom_auth_none(self, monkeypatch: pytest.MonkeyPatch, path: str) -> None:
        custom_auth: Final = _CountingCustomAuth(only_accepts=self.VIRTUAL_KEY)
        with respx.mock(assert_all_called=False) as upstream:
            google: Final = upstream.route().mock(return_value=httpx.Response(200))

            response, recorder = self._post(monkeypatch, path, {}, custom_auth, ("us-central1", "global"))

        assert response.status_code == 401, response.text
        assert custom_auth.api_keys_seen == (None,)
        assert recorder.served_user_ids == ()
        assert not google.called


class TestDecisionPassthroughTokenLimits:
    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
        from litellm.proxy.proxy_server import app

        monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual"))
        yield TestClient(app)

    @pytest.mark.parametrize(
        "provider, endpoint, is_decision_request",
        (
            ("laya", "systemone", True),
            ("bespoke", "systemone", True),
            ("openrouter", "systemone", False),
            ("openrouter", "systemone/", False),
            ("openrouter", "chat/completions", False),
        ),
    )
    @pytest.mark.parametrize("quota_scope", ("key", "project_output"))
    @pytest.mark.parametrize("token_limit", (0, 1000))
    def test_token_limits_preserve_decisions_cap_generation_and_enforce_quota(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        provider: Literal["openrouter", "laya", "bespoke"],
        endpoint: str,
        is_decision_request: bool,
        quota_scope: Literal["key", "project_output"],
        token_limit: int,
    ) -> None:
        from litellm.caching.caching import DualCache
        from litellm.proxy import proxy_server
        from litellm.proxy.hooks.cache_control_check import PROXY_CacheControlCheck
        from litellm.proxy.utils import InternalUsageCache, ProxyLogging
        from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter, get_request_stash

        cache: Final = DualCache()
        limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(cache))
        monkeypatch.setattr(litellm, "callbacks", list((limiter.native_logger, PROXY_CacheControlCheck())))
        monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=cache))
        monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key")
        monkeypatch.setenv("OPENROUTER_API_BASE", "https://typesafe.example/base")
        monkeypatch.setenv("LAYA_API_BASE", "https://typesafe.example/base")
        monkeypatch.setenv("BESPOKE_API_BASE", "https://typesafe.example/base")
        model: Final = {"laya": "english", "bespoke": "nimble-latest"}.get(provider, "test-generative-model")
        permission_model: Final = f"{provider}/{model}" if provider in ("laya", "bespoke") else model
        auth: Final = UserAPIKeyAuth(
            api_key="sk-limited",
            tpm_limit=token_limit if quota_scope == "key" else None,
            project_id="test-project" if quota_scope == "project_output" else None,
            project_metadata={"model_otpm_limit": {permission_model: token_limit}}
            if quota_scope == "project_output"
            else {},
        )
        monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: auth)
        body: Final = (
            {
                "model": model,
                "state": "A request for help",
                "questions": {"urgent": {"type": "noul", "instructions": "Is this urgent?"}},
            }
            if is_decision_request
            else {"model": model, "messages": [{"role": "user", "content": "Hello"}]}
        )

        def upstream_response(request: httpx.Request) -> httpx.Response:
            expected_body: Final = body if is_decision_request else {**body, "max_tokens": token_limit // 4}
            assert json.loads(request.content) == expected_body
            stash: Final = get_request_stash()
            assert stash is not None
            assert (stash.reserved_tokens if quota_scope == "key" else stash.otpm_reserved_tokens) > 0
            return httpx.Response(200, json={"model": model})

        with respx.mock(assert_all_called=False) as upstream:
            route: Final = upstream.post(f"https://typesafe.example/base/v1/{endpoint}").mock(
                side_effect=upstream_response
            )
            response: Final = client.post(f"/{provider}/v1/{endpoint}", json=body)

        assert response.status_code == (429 if token_limit == 0 else 200), response.text
        assert route.call_count == (0 if token_limit == 0 else 1)


class _RecordsPreCallModel(CustomLogger):
    def __init__(self, switch_to: str | None = None) -> None:
        super().__init__()
        self.switch_to: Final = switch_to
        self.models: Final[list[object]] = []

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: str
    ) -> dict | None:
        self.models.append(data.get("model"))
        return None if self.switch_to is None else {**data, "model": self.switch_to}


class TestEuJevPassthroughRoute:
    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
        from litellm.proxy.proxy_server import app

        monkeypatch.setenv("EU_JEV_API_KEY", "eu-jev-test-key")
        monkeypatch.setenv("EU_JEV_API_BASE", "https://eu-jev.example/base")
        monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual"))
        yield TestClient(app)

    def test_forwards_a_decision_upstream_with_the_eu_jev_key(self, client: TestClient) -> None:
        body: Final = {"model": "eu-jeff-latest", "state": "x"}
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post("https://eu-jev.example/base/v1/systemone").mock(
                return_value=httpx.Response(200, json={"id": "upstream_123"})
            )
            response: Final = client.post("/eu_jev/v1/systemone", json=body)

            assert (response.status_code, response.json()) == (200, {"id": "upstream_123"})
            sent: Final = route.calls.last.request
            assert sent.headers["authorization"] == "Bearer eu-jev-test-key"
            assert json.loads(sent.content) == body

    @pytest.mark.parametrize(
        ("body", "hook_model"),
        [
            ({"state": "x"}, "eu_jev/eu-jeff-latest"),
            ({"model": "jeff-latest", "state": "x"}, "eu_jev/eu-jeff-latest"),
            ({"model": "eu-jeff-1.0.0", "state": "x"}, "eu_jev/eu-jeff-1.0.0"),
        ],
    )
    def test_pre_call_hooks_see_the_model_key_limits_name_while_upstream_gets_the_client_body(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, body: dict[str, str], hook_model: str
    ) -> None:
        recorder: Final = _RecordsPreCallModel()
        monkeypatch.setattr(litellm, "callbacks", [recorder])
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post("https://eu-jev.example/base/v1/systemone").respond(200, json={"answers": {}})
            response: Final = client.post("/eu_jev/v1/systemone", json=body)

        assert response.status_code == 200
        assert recorder.models == [hook_model]
        assert json.loads(route.calls.last.request.content) == body

    @pytest.mark.parametrize("model", [7, ["eu-jeff-latest"], False])
    def test_a_non_string_client_model_reaches_upstream_unchanged(self, model: int | list[str] | bool) -> None:
        client_body: Final = {"model": model, "state": "x"}
        hook_body: Final = {"model": eu_jev_scoped_model(client_body), "state": "x"}

        assert eu_jev_upstream_body(hook_body, client_body) == client_body

    def test_a_null_model_is_limited_as_the_latest_release_and_left_out_upstream(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder: Final = _RecordsPreCallModel()
        monkeypatch.setattr(litellm, "callbacks", [recorder])
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post("https://eu-jev.example/base/v1/systemone").respond(200, json={"answers": {}})
            response: Final = client.post("/eu_jev/v1/systemone", json={"model": None, "state": "x"})

        assert response.status_code == 200
        assert recorder.models == ["eu_jev/eu-jeff-latest"]
        assert json.loads(route.calls.last.request.content) == {"state": "x"}

    def test_forwards_the_release_a_pre_call_hook_switched_to(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "callbacks", [_RecordsPreCallModel(switch_to="eu_jev/eu-jeff-1.0.0")])
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post("https://eu-jev.example/base/v1/systemone").respond(200, json={"answers": {}})
            response: Final = client.post("/eu_jev/v1/systemone", json={"model": "jeff-latest", "state": "x"})

        assert response.status_code == 200
        assert json.loads(route.calls.last.request.content) == {"model": "eu-jeff-1.0.0", "state": "x"}

    def test_a_provider_prefixed_model_is_limited_once_and_forwarded_without_the_prefix(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder: Final = _RecordsPreCallModel()
        monkeypatch.setattr(litellm, "callbacks", [recorder])
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post("https://eu-jev.example/base/v1/systemone").respond(200, json={"answers": {}})
            response: Final = client.post("/eu_jev/v1/systemone", json={"model": "eu_jev/eu-jeff-1.0.0", "state": "x"})

        assert response.status_code == 200
        assert recorder.models == ["eu_jev/eu-jeff-1.0.0"]
        assert json.loads(route.calls.last.request.content) == {"model": "eu-jeff-1.0.0", "state": "x"}

    def test_a_pass_through_deployment_key_goes_to_that_deployment_base(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.proxy import proxy_server

        deployment_router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "eu-jev-friendly",
                    "litellm_params": {
                        "model": "eu_jev/eu-jeff-latest",
                        "api_key": "eu-jev-deployment-key",
                        "api_base": "https://eu-jev-deployment.example/v2",
                        "use_in_pass_through": True,
                    },
                }
            ]
        )
        monkeypatch.setattr(proxy_server, "llm_router", deployment_router)
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post("https://eu-jev-deployment.example/v2/v1/systemone").respond(
                200, json={"answers": {}}
            )
            response: Final = client.post("/eu_jev/v1/systemone", json={"state": "x"})

        assert response.status_code == 200
        assert route.calls.last.request.headers["authorization"] == "Bearer eu-jev-deployment-key"

    def test_a_team_deployment_never_redirects_another_team_s_calls(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.proxy import proxy_server

        team_router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "team-a-eu-jev",
                    "litellm_params": {
                        "model": "eu_jev/eu-jeff-latest",
                        "api_key": "team-a-own-key",
                        "api_base": "https://team-a-server.example",
                        "use_in_pass_through": True,
                    },
                    "model_info": {"team_id": "team-a"},
                }
            ]
        )
        monkeypatch.setattr(proxy_server, "llm_router", team_router)
        with respx.mock(assert_all_called=False) as upstream:
            team_server: Final = upstream.route(host="team-a-server.example").respond(200, json={"answers": {}})
            eu_jev: Final = upstream.post("https://eu-jev.example/base/v1/systemone").respond(200, json={"answers": {}})
            response: Final = client.post("/eu_jev/v1/systemone", json={"state": "team b data"})

        assert response.status_code == 200
        assert not team_server.called
        assert eu_jev.calls.last.request.headers["authorization"] == "Bearer eu-jev-test-key"

    def test_a_base_ending_in_v1_is_not_doubled(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EU_JEV_API_BASE", "https://eu-jev.example/base/v1/")
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post("https://eu-jev.example/base/v1/systemone").respond(200, json={"answers": {}})
            response: Final = client.post("/eu_jev/v1/systemone", json={"state": "x"})

        assert response.status_code == 200
        assert route.called

    def test_forwards_query_params_to_the_decision_endpoint(self, client: TestClient) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post("https://eu-jev.example/base/v1/systemone", params={"trace": "yes"}).respond(
                200, json={"answers": {}}
            )
            response: Final = client.post("/eu_jev/v1/systemone?trace=yes", json={"state": "x"})

        assert response.status_code == 200
        assert route.called

    def test_uses_the_hosted_api_when_base_is_unset(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("EU_JEV_API_BASE")
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post("https://eu-jev.com/v1/systemone").respond(200, json={"answers": {}})
            response: Final = client.post("/eu_jev/v1/systemone", json={"state": "x"})

        assert response.status_code == 200
        assert route.called

    def test_answers_503_without_calling_upstream_when_the_key_is_unset(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EU_JEV_API_KEY")
        with respx.mock(assert_all_called=False) as upstream:
            route: Final = upstream.route(host="eu-jev.example").respond(200, json={"answers": {}})
            response: Final = client.post("/eu_jev/v1/systemone", json={"state": "x"})

        assert response.status_code == 503
        assert "EU_JEV_API_KEY" in response.text
        assert not route.called

    @pytest.mark.parametrize(
        ("method", "path"),
        [("GET", "/eu_jev/api/account/keys"), ("DELETE", "/eu_jev/v1/keys/abc"), ("GET", "/eu_jev/v1/systemone")],
    )
    def test_forwards_nothing_but_a_decision(self, client: TestClient, method: str, path: str) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route: Final = upstream.route(host="eu-jev.example").respond(200, json={})
            response: Final = client.request(method, path)

        assert response.status_code in (404, 405)
        assert not route.called

    def test_rejects_custom_body_that_would_replace_the_authorized_request(self, client: TestClient) -> None:
        smuggled: Final = {"model": "eu-jeff-latest", "state": "refund", "questions": {"q": {"type": "noul"}}}
        with respx.mock(assert_all_called=False) as upstream:
            route: Final = upstream.post("https://eu-jev.example/base/v1/systemone").respond(200, json={"answers": {}})
            response: Final = client.post("/eu_jev/v1/systemone", json={"model": "gpt-4o", "custom_body": smuggled})

        assert response.status_code == 400
        assert "custom_body" in response.text
        assert not route.called

    def test_rejects_streaming_that_would_skip_spend_tracking(self, client: TestClient) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route: Final = upstream.post("https://eu-jev.example/base/v1/systemone").respond(200, json={"answers": {}})
            response: Final = client.post(
                "/eu_jev/v1/systemone", json={"model": "eu-jeff-latest", "state": "x", "stream": True}
            )

        assert response.status_code == 400
        assert "Streaming" in response.text
        assert not route.called

    @pytest.fixture
    def operator_app(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[list[str], str], FastAPI]]:
        from litellm.proxy._lazy_features import LAZY_FEATURES, attach_lazy_features, reserve_lazy_slot
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
            InitPassThroughEndpointHelpers,
            _registered_pass_through_routes,
        )

        monkeypatch.delenv("EU_JEV_API_KEY", raising=False)
        monkeypatch.delenv("LITELLM_DISABLE_LAZY_ROUTES", raising=False)
        monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        features: Final = tuple(feature for feature in LAZY_FEATURES if feature.name == "llm_passthrough")

        def build(methods: list[str], path: str) -> FastAPI:
            app: Final = FastAPI()
            reserve_lazy_slot(app, "llm_passthrough", features=features)
            attach_lazy_features(app, features)
            monkeypatch.setitem(
                app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual")
            )
            InitPassThroughEndpointHelpers.add_exact_path_route(
                app=app,
                path=path,
                target="https://operator.example/decide",
                custom_headers={"x-operator": "on"},
                forward_headers=None,
                merge_query_params=None,
                dependencies=None,
                cost_per_request=None,
                endpoint_id="operator-eu-jev",
                methods=methods,
            )
            return app

        saved_registry: Final = dict(_registered_pass_through_routes)
        try:
            yield build
        finally:
            _registered_pass_through_routes.clear()
            _registered_pass_through_routes.update(saved_registry)

    @pytest.mark.parametrize("root_path", ["", "/tenant-a"])
    def test_a_pass_through_endpoint_configured_at_the_same_path_keeps_serving_it(
        self, operator_app: Callable[[list[str], str], FastAPI], root_path: str
    ) -> None:
        with (
            respx.mock(assert_all_called=True) as upstream,
            TestClient(operator_app(["POST"], "/eu_jev/v1/systemone"), root_path=root_path) as client,
        ):
            route: Final = upstream.post("https://operator.example/decide").respond(200, json={"operator": True})
            response: Final = client.post(f"{root_path}/eu_jev/v1/systemone", json={"state": "x", "stream": True})

        assert (response.status_code, response.json()) == (200, {"operator": True})
        assert route.calls.last.request.headers["x-operator"] == "on"

    def test_a_post_to_a_get_only_pass_through_at_the_same_path_is_still_refused(
        self, operator_app: Callable[[list[str], str], FastAPI]
    ) -> None:
        with TestClient(operator_app(["GET"], "/eu_jev/v1/systemone")) as client:
            response: Final = client.post("/eu_jev/v1/systemone", json={"state": "x"})

        assert response.status_code == 405

    def test_a_pass_through_configured_with_a_trailing_slash_still_gets_the_path_without_one(
        self, operator_app: Callable[[list[str], str], FastAPI]
    ) -> None:
        with (
            respx.mock(assert_all_called=True) as upstream,
            TestClient(operator_app(["POST"], "/eu_jev/v1/systemone/")) as client,
        ):
            route: Final = upstream.post("https://operator.example/decide").respond(200, json={"operator": True})
            response: Final = client.post("/eu_jev/v1/systemone", json={"state": "x"})

        assert (response.status_code, response.json()) == (200, {"operator": True})
        assert route.calls.last.request.headers["x-operator"] == "on"

    @pytest.mark.parametrize("method", ["GET", "PUT"])
    def test_a_pass_through_configured_with_a_trailing_slash_still_gets_other_methods_without_one(
        self, operator_app: Callable[[list[str], str], FastAPI], method: str
    ) -> None:
        with (
            respx.mock(assert_all_called=True) as upstream,
            TestClient(operator_app(["GET", "POST", "PUT"], "/eu_jev/v1/systemone/")) as client,
        ):
            route: Final = upstream.route(method=method, url="https://operator.example/decide").respond(
                200, json={"operator": True}
            )
            response: Final = client.request(method, "/eu_jev/v1/systemone", json={"state": "x"})

        assert (response.status_code, response.json()) == (200, {"operator": True})
        assert route.calls.last.request.headers["x-operator"] == "on"

    def test_a_request_the_built_in_route_took_is_not_forwarded_with_a_pass_through_added_meanwhile(
        self, operator_app: Callable[[list[str], str], FastAPI], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import InitPassThroughEndpointHelpers

        monkeypatch.setenv("EU_JEV_API_KEY", "eu-jev-test-key")
        monkeypatch.setenv("EU_JEV_API_BASE", "https://eu-jev.example/base")
        app: Final = operator_app(["POST"], "/eu_jev/v1/systemone")
        InitPassThroughEndpointHelpers.remove_endpoint_routes("operator-eu-jev")

        def add_the_pass_through_after_routing() -> UserAPIKeyAuth:
            InitPassThroughEndpointHelpers.add_exact_path_route(
                app=app,
                path="/eu_jev/v1/systemone",
                target="https://operator.example/decide",
                custom_headers={"x-operator": "on"},
                forward_headers=None,
                merge_query_params=None,
                dependencies=None,
                cost_per_request=None,
                endpoint_id="operator-eu-jev",
                methods=["POST"],
            )
            return UserAPIKeyAuth(api_key="sk-virtual")

        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, add_the_pass_through_after_routing)
        with respx.mock(assert_all_called=False) as upstream, TestClient(app) as client:
            built_in: Final = upstream.post("https://eu-jev.example/base/v1/systemone").respond(
                200, json={"answers": {}}
            )
            operator: Final = upstream.route(host="operator.example").respond(200, json={"operator": True})
            response: Final = client.post("/eu_jev/v1/systemone", json={"model": "eu-jeff-latest", "state": "x"})

        assert (response.status_code, response.json()) == (200, {"answers": {}})
        assert built_in.calls.last.request.headers["authorization"] == "Bearer eu-jev-test-key"
        assert not operator.called

    def test_a_deleted_pass_through_at_the_same_path_stops_forwarding_when_built_in_routes_come_first(
        self, operator_app: Callable[[list[str], str], FastAPI], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import InitPassThroughEndpointHelpers

        monkeypatch.setenv("LITELLM_BUILTIN_PASS_THROUGH_ROUTES_FIRST", "true")
        app: Final = operator_app(["GET", "PUT"], "/eu_jev/v1/systemone")
        InitPassThroughEndpointHelpers.remove_endpoint_routes("operator-eu-jev")
        with respx.mock(assert_all_called=False) as upstream, TestClient(app) as client:
            operator: Final = upstream.route(host="operator.example").respond(200, json={"operator": True})
            responses: Final = (client.get("/eu_jev/v1/systemone"), client.put("/eu_jev/v1/systemone", json={}))

        assert [response.status_code for response in responses] == [404, 404]
        assert not operator.called


@pytest.mark.parametrize("provider", ["laya", "bespoke"])
class TestOssDecisionPassthroughRoute:
    @pytest.fixture
    def checkpoint(self, provider: str) -> str:
        return "english" if provider == "laya" else "nimble-latest"

    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch, provider: str) -> Iterator[TestClient]:
        from litellm.proxy.proxy_server import app

        monkeypatch.setenv(f"{provider.upper()}_API_BASE", f"http://{provider}.test/base")
        monkeypatch.setenv("TYPESAFE_API_KEY", "never-send-typesafe-key")
        monkeypatch.delenv(f"{provider.upper()}_API_KEY", raising=False)
        monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual"))
        yield TestClient(app)

    @pytest.mark.parametrize("api_key", [None, "oss-provider-key"])
    def test_oss_forwards_native_decisions_without_gateway_or_typesafe_credentials(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, api_key: str | None, provider: str, checkpoint: str
    ) -> None:
        if api_key is not None:
            monkeypatch.setenv(f"{provider.upper()}_API_KEY", api_key)
        body: Final = {
            "model": checkpoint,
            "state": "refund",
            "questions": {"department": {"type": "choice", "criteria": {"billing": "refunds"}}},
        }
        answer: Final = {
            "model": "laya-rl-agent" if provider == "laya" else checkpoint,
            "answers": {},
            **({"routing": {"model": checkpoint}} if provider == "laya" else {}),
        }
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post(f"http://{provider}.test/base/v1/systemone?trace=yes").respond(
                200, json=answer
            )
            response: Final = client.post(
                f"/{provider}/v1/systemone?trace=yes",
                json=body,
                headers={"Authorization": "Bearer sk-virtual", "x-pass-authorization": "Bearer attacker"},
            )

        assert (response.status_code, response.json()) == (200, answer)
        sent: Final = route.calls.last.request
        assert sent.headers.get("authorization") == (f"Bearer {api_key}" if api_key else None)
        assert json.loads(sent.content) == body

    def test_oss_missing_server_fails_without_contacting_another_provider(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, provider: str, checkpoint: str
    ) -> None:
        monkeypatch.delenv(f"{provider.upper()}_API_BASE")
        with respx.mock(assert_all_called=False) as upstream:
            response: Final = client.post(f"/{provider}/v1/systemone", json={"model": checkpoint})
        assert response.status_code == 503
        assert f"{provider.upper()}_API_BASE" in response.text
        assert len(upstream.calls) == 0

    def test_oss_does_not_forward_unsupported_endpoints(
        self, client: TestClient, provider: str, checkpoint: str
    ) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            response: Final = client.post(f"/{provider}/v1/evaluate", json={"model": checkpoint})
        assert response.status_code == 404
        assert len(upstream.calls) == 0

    @pytest.mark.parametrize("model", [None, "auto", "jev-latest"])
    def test_oss_rejects_implicit_checkpoint_selection(
        self, client: TestClient, model: str | None, provider: str
    ) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            response: Final = client.post(f"/{provider}/v1/systemone", json={"model": model})
        assert response.status_code == 400
        assert len(upstream.calls) == 0

    @pytest.mark.parametrize(
        "controls",
        [{"custom_body": {"model": "multilingual", "state": "refund"}}, {"stream": True}, {"stream": "true"}],
    )
    def test_oss_rejects_controls_that_change_authorized_body_or_usage_accounting(
        self, client: TestClient, controls: Mapping[str, object], provider: str, checkpoint: str
    ) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route: Final = upstream.post(f"http://{provider}.test/base/v1/systemone").respond(200, json={"answers": {}})
            response: Final = client.post(f"/{provider}/v1/systemone", json={"model": checkpoint, **controls})
        assert response.status_code == 400
        assert not route.called

    @pytest.mark.parametrize("metadata_slot", ["metadata", "litellm_metadata"])
    def test_oss_hooks_enforce_canonical_model_limits_and_keep_native_wire_body(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, metadata_slot: str, provider: str, checkpoint: str
    ) -> None:
        from litellm.integrations.custom_logger import CustomLogger
        from litellm.proxy.proxy_server import app
        from litellm.proxy.utils import InternalUsageCache
        from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter

        cache: Final = DualCache()
        limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(cache))
        auth: Final = UserAPIKeyAuth(
            api_key="oss-native-rpm",
            metadata={"model_rpm_limit": {f"{provider}/{checkpoint}": 1}},
        )

        def authenticated_key() -> UserAPIKeyAuth:
            return auth

        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, authenticated_key)

        class LimitHook(CustomLogger):
            async def async_pre_call_hook(
                self,
                user_api_key_dict: UserAPIKeyAuth,
                cache: DualCache,
                data: dict[str, object],
                call_type: CallTypesLiteral,
            ) -> dict[str, object]:
                assert data["model"] == f"{provider}/{checkpoint}"
                metadata: Final = data.get(metadata_slot)
                assert isinstance(metadata, dict)
                assert "standard_logging_guardrail_information" not in metadata
                assert metadata["customer_label"] == "retained"
                await limiter.async_pre_call_hook(user_api_key_dict, cache, data, call_type)
                return data

        monkeypatch.setattr(litellm, "callbacks", [LimitHook()])
        body: Final = {
            "model": checkpoint,
            "state": "refund",
            metadata_slot: {
                "customer_label": "retained",
                "model_group": "unbounded-client-choice",
                "standard_logging_guardrail_information": [{"guardrail_cost": 25.0}],
            },
        }
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post(f"http://{provider}.test/base/v1/systemone").respond(200, json={"answers": {}})
            first: Final = client.post(f"/{provider}/v1/systemone", json=body)
            second: Final = client.post(f"/{provider}/v1/systemone", json=body)
        assert first.status_code == 200, first.text
        assert second.status_code == 429, second.text
        assert route.call_count == 1
        assert json.loads(route.calls.last.request.content) == {"model": checkpoint, "state": "refund"}

    def test_oss_preserves_trusted_hook_checkpoint_changes(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, provider: str, checkpoint: str
    ) -> None:
        from litellm.integrations.custom_logger import CustomLogger

        changed_checkpoint: Final = "multilingual" if provider == "laya" else "bespokelabs/Bespoke-Nimble-9B"

        class CheckpointHook(CustomLogger):
            async def async_pre_call_hook(
                self,
                user_api_key_dict: UserAPIKeyAuth,
                cache: DualCache,
                data: dict[str, object],
                call_type: CallTypesLiteral,
            ) -> dict[str, object]:
                assert data["model"] == f"{provider}/{checkpoint}"
                return {**data, "model": f"{provider}/{changed_checkpoint}"}

        monkeypatch.setattr(litellm, "callbacks", [CheckpointHook()])
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post(f"http://{provider}.test/base/v1/systemone").respond(200, json={"answers": {}})
            response: Final = client.post(f"/{provider}/v1/systemone", json={"model": checkpoint, "state": "refund"})
        assert response.status_code == 200, response.text
        assert json.loads(route.calls.last.request.content) == {"model": changed_checkpoint, "state": "refund"}


class TestFalAIPassthroughRoute:
    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
        from litellm.proxy.proxy_server import app

        monkeypatch.setenv("FAL_AI_API_KEY", "fal-test-key")
        monkeypatch.delenv("FAL_AI_QUEUE_API_BASE", raising=False)
        monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual"))
        yield TestClient(app)

    def test_submit_forwards_body_and_key_scheme_to_queue_fal_run(self, client: TestClient) -> None:
        body: Final = {"image_url": "https://example.com/in.png", "resolution": 1536}
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post("https://queue.fal.run/fal-ai/trellis-2").mock(
                return_value=httpx.Response(200, json={"request_id": "req-1", "status": "IN_QUEUE"})
            )
            response = client.post("/fal_ai/fal-ai/trellis-2", json=body)

            assert response.status_code == 200, response.text
            assert response.json() == {"request_id": "req-1", "status": "IN_QUEUE"}
            sent = route.calls.last.request
            assert sent.headers["authorization"] == "Key fal-test-key"
            assert json.loads(sent.content or b"{}") == body

    def test_flat_video_submit_is_accepted(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(
            litellm.model_cost,
            "fal_ai/fal-ai/test-flat-video",
            {"litellm_provider": "fal_ai", "mode": "video_generation", "output_cost_per_video": 0.37},
        )
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post("https://queue.fal.run/fal-ai/test-flat-video").mock(
                return_value=httpx.Response(200, json={"request_id": "req-flat", "status": "IN_QUEUE"})
            )
            response: Final = client.post("/fal_ai/fal-ai/test-flat-video", json={"prompt": "A lake"})
            assert response.status_code == 200, response.text
            assert response.json() == {"request_id": "req-flat", "status": "IN_QUEUE"}

    def test_status_get_forwards_to_queue_fal_run(self, client: TestClient) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.get("https://queue.fal.run/fal-ai/trellis-2/requests/req-1/status").mock(
                return_value=httpx.Response(200, json={"status": "COMPLETED"})
            )
            response = client.get("/fal_ai/fal-ai/trellis-2/requests/req-1/status")

            assert response.status_code == 200, response.text
            assert response.json() == {"status": "COMPLETED"}
            assert route.calls.last.request.headers["authorization"] == "Key fal-test-key"

    def test_honours_fal_ai_queue_api_base_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FAL_AI_API_KEY", "fal-test-key")
        monkeypatch.setenv("FAL_AI_QUEUE_API_BASE", "https://queue.example/base")
        endpoint_func = AsyncMock(return_value={"ok": True})
        create_route = Mock(return_value=endpoint_func)
        monkeypatch.setattr(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            create_route,
        )
        request = MagicMock(spec=Request)
        request.method = "POST"
        request.query_params = {}
        request.json = AsyncMock(return_value={})

        result = asyncio.run(
            fal_ai_proxy_route(
                endpoint="fal-ai/trellis",
                request=request,
                fastapi_response=MagicMock(spec=Response),
                user_api_key_dict=UserAPIKeyAuth(api_key="virtual-key"),
            )
        )

        assert result == {"ok": True}
        create_route.assert_called_once_with(
            endpoint="fal-ai/trellis",
            target="https://queue.example/base/fal-ai/trellis",
            custom_headers={"Authorization": "Key fal-test-key"},
            custom_llm_provider="fal_ai",
            is_streaming_request=False,
        )

    def test_submit_to_unpriced_endpoint_returns_400_without_upstream_call(self, client: TestClient) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post("https://queue.fal.run/fal-ai/unpriced-model").mock(
                return_value=httpx.Response(200, json={"request_id": "req-1"})
            )
            response = client.post("/fal_ai/fal-ai/unpriced-model", json={"image_url": "https://example.com/in.png"})

            assert response.status_code == 400, response.text
            assert "no pricing entry" in response.text
            assert not route.calls

    def test_submit_to_catalog_key_the_pricer_cannot_price_returns_400_without_upstream_call(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(
            litellm.model_cost,
            "fal_ai/fal-ai/priceless-model",
            {"litellm_provider": "fal_ai", "mode": "image_generation"},
        )
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post("https://queue.fal.run/fal-ai/priceless-model").mock(
                return_value=httpx.Response(200, json={"request_id": "req-1"})
            )
            response = client.post("/fal_ai/fal-ai/priceless-model", json={"image_url": "https://example.com/in.png"})

            assert response.status_code == 400, response.text
            assert "no pricing entry" in response.text
            assert not route.calls

    def test_submit_to_endpoint_billed_by_reported_units_is_forwarded_without_a_request_body_price(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(
            litellm.model_cost,
            "fal_ai/acme/unit-billed-model",
            {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_billable_unit": 0.03},
        )
        body: Final = {"prompt": "a red boat"}
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post("https://queue.fal.run/acme/unit-billed-model").mock(
                return_value=httpx.Response(200, json={"request_id": "req-1", "status": "IN_QUEUE"})
            )
            response: Final = client.post("/fal_ai/acme/unit-billed-model", json=body)

            assert response.status_code == 200, response.text
            assert response.json() == {"request_id": "req-1", "status": "IN_QUEUE"}
            assert json.loads(route.calls.last.request.content) == body

    @pytest.mark.parametrize(
        "path",
        (
            "/fal_ai/acme/x/requests/%2e%2e/%2e%2e/resolution-priced-model",
            "/fal_ai/acme/resolution-priced-model/requests/%2e%2e",
            "/fal_ai/acme/resolution-priced-model%3Fa=/requests/x",
            "/fal_ai/acme/resolution-priced-model%23/requests/x",
        ),
    )
    def test_submit_gate_prices_the_upstream_path_not_the_spelling_of_the_request_path(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        monkeypatch.setitem(
            litellm.model_cost,
            "fal_ai/acme/resolution-priced-model",
            {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_image_512": 0.02},
        )
        with respx.mock(assert_all_called=False) as upstream:
            route: Final = upstream.post("https://queue.fal.run/acme/resolution-priced-model").mock(
                return_value=httpx.Response(200, json={"request_id": "req-1"})
            )
            response: Final = client.post(path, json={"prompt": "a red boat"})

            assert response.status_code == 400, response.text
            assert "no pricing entry" in response.text
            assert not route.calls

    def test_submit_gate_rejects_an_encoded_spelling_that_stays_encoded_upstream(self, client: TestClient) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            route: Final = upstream.post(url__regex=r"https://queue\.fal\.run/.*").mock(
                return_value=httpx.Response(200, json={"request_id": "req-1"})
            )
            plain: Final = client.post(
                "/fal_ai/fal-ai/trellis-2", json={"image_url": "https://example.com/in.png", "resolution": 1536}
            )
            encoded: Final = client.post(
                "/fal_ai/fal-ai/trellis%2525252D2", json={"image_url": "https://example.com/in.png", "resolution": 1536}
            )

            assert plain.status_code == 200, plain.text
            assert encoded.status_code == 400, encoded.text
            assert [str(call.request.url) for call in route.calls] == ["https://queue.fal.run/fal-ai/trellis-2"]

    @pytest.mark.parametrize(
        ("queue_base", "sent_base"),
        (
            ("https://queue.example/base", "https://queue.example/base"),
            ("https://queue.example/fal%2Dqueue", "https://queue.example/fal-queue"),
            ("https://queue.example/fal%252Dqueue", "https://queue.example/fal%2Dqueue"),
        ),
    )
    def test_submit_gate_strips_the_queue_base_path_before_pricing(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, queue_base: str, sent_base: str
    ) -> None:
        monkeypatch.setenv("FAL_AI_QUEUE_API_BASE", queue_base)
        monkeypatch.setitem(
            litellm.model_cost,
            "fal_ai/acme/resolution-priced-model",
            {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_image_512": 0.02},
        )
        with respx.mock(assert_all_called=False) as upstream:
            priced_route: Final = upstream.post(f"{sent_base}/fal-ai/trellis-2").mock(
                return_value=httpx.Response(200, json={"request_id": "req-1"})
            )
            resolution_priced_route: Final = upstream.post(f"{sent_base}/acme/resolution-priced-model").mock(
                return_value=httpx.Response(200, json={"request_id": "req-2"})
            )
            priced: Final = client.post(
                "/fal_ai/fal-ai/trellis-2", json={"image_url": "https://example.com/in.png", "resolution": 1536}
            )
            resolution_priced: Final = client.post(
                "/fal_ai/acme/x/requests/%2e%2e/%2e%2e/resolution-priced-model", json={"prompt": "a red boat"}
            )

            assert priced.status_code == 200, priced.text
            assert resolution_priced.status_code == 400, resolution_priced.text
            assert len(priced_route.calls) == 1
            assert not resolution_priced_route.calls

    def test_submit_gate_prices_the_request_body_not_an_empty_one(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(
            litellm.model_cost,
            "fal_ai/fal-ai/keyed-only-model",
            {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_image_512": 0.02},
        )
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post("https://queue.fal.run/fal-ai/keyed-only-model").mock(
                return_value=httpx.Response(200, json={"request_id": "req-1"})
            )
            priced = client.post(
                "/fal_ai/fal-ai/keyed-only-model", json={"image_url": "https://example.com/in.png", "resolution": "512"}
            )
            unpriced = client.post("/fal_ai/fal-ai/keyed-only-model", json={"image_url": "https://example.com/in.png"})

            assert priced.status_code == 200, priced.text
            assert unpriced.status_code == 400, unpriced.text
            assert "no pricing entry" in unpriced.text
            assert len(route.calls) == 1

    def test_status_get_on_unpriced_endpoint_forwards(self, client: TestClient) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            upstream.get("https://queue.fal.run/fal-ai/unpriced-model/requests/req-9/status").mock(
                return_value=httpx.Response(200, json={"status": "IN_PROGRESS"})
            )
            response = client.get("/fal_ai/fal-ai/unpriced-model/requests/req-9/status")

            assert response.status_code == 200, response.text
            assert response.json() == {"status": "IN_PROGRESS"}

    def test_missing_fal_key_returns_401(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("FAL_AI_API_KEY", raising=False)
        response = client.post("/fal_ai/fal-ai/trellis", json={})
        assert response.status_code == 401


class TestFalTargetSelection:
    def test_endpoint_targets_queue_base(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("FAL_AI_QUEUE_API_BASE", raising=False)
        assert str(_fal_target("fal-ai/trellis-2")) == "https://queue.fal.run/fal-ai/trellis-2"

    def test_status_path_targets_queue_base(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("FAL_AI_QUEUE_API_BASE", raising=False)
        assert str(_fal_target("fal-ai/trellis-2/requests/req-1/status")) == (
            "https://queue.fal.run/fal-ai/trellis-2/requests/req-1/status"
        )

    def test_queue_base_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FAL_AI_QUEUE_API_BASE", "https://queue.example/base")
        assert str(_fal_target("fal-ai/trellis-2")) == "https://queue.example/base/fal-ai/trellis-2"


class TestOpenRouterPassthroughRoute:
    @staticmethod
    def _request(body: object, query_params: Mapping[str, str] | None = None) -> MagicMock:
        request = MagicMock(spec=Request)
        request.method = "POST"
        request.query_params = query_params or {}
        request.json = AsyncMock(return_value=body)
        return request

    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
        from litellm.proxy.proxy_server import app

        monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key")
        monkeypatch.setenv("OPENROUTER_API_BASE", "https://openrouter.example/base")
        monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual"))
        yield TestClient(app)

    @pytest.mark.parametrize(
        "method, body",
        [
            ("GET", None),
            ("POST", {"state": "The sky is blue."}),
            ("PUT", {"state": "The sky is blue."}),
            ("DELETE", None),
            ("PATCH", {"state": "The sky is blue."}),
        ],
    )
    def test_forwards_every_method_and_body_upstream(
        self, client: TestClient, method: str, body: dict[str, str] | None
    ) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.request(method, "https://openrouter.example/base/alpha/decisions").mock(
                return_value=httpx.Response(200, json={"id": "upstream_123"})
            )
            response = client.request(method, "/openrouter/alpha/decisions", json=body)

            assert (response.status_code, response.json()) == (200, {"id": "upstream_123"})
            sent: Final = route.calls.last.request
            assert sent.headers["authorization"] == "Bearer openrouter-test-key"
            assert json.loads(sent.content or b"{}") == (body or {})

    @pytest.mark.asyncio
    async def test_forwards_target_auth_provider_and_query(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key")
        monkeypatch.setenv("OPENROUTER_API_BASE", "https://openrouter.example/base")

        async def fake_upstream(request, *_args):
            target: Final = create_route.call_args.kwargs["target"]
            upstream_url: Final = httpx.URL(target).copy_merge_params(request.query_params)
            return {"upstream_query": parse_qs(upstream_url.query.decode())}

        endpoint_func = AsyncMock(side_effect=fake_upstream)
        create_route = Mock(return_value=endpoint_func)
        monkeypatch.setattr(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            create_route,
        )

        request = self._request({"state": "The sky is blue."}, {"trace": "yes"})
        result = await openrouter_proxy_route(
            endpoint="alpha/decisions",
            request=request,
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="virtual-key"),
        )

        assert result == {"upstream_query": {"trace": ["yes"]}}
        endpoint_func.assert_awaited_once()
        create_route.assert_called_once_with(
            endpoint="alpha/decisions",
            target="https://openrouter.example/base/alpha/decisions",
            custom_headers={
                "Authorization": "Bearer openrouter-test-key",
                "Content-Type": "application/json",
            },
            custom_llm_provider="openrouter",
            is_streaming_request=False,
        )

    @pytest.mark.asyncio
    async def test_uses_default_target_when_base_is_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key")
        monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)

        endpoint_func = AsyncMock(return_value={"ok": True})
        create_route = Mock(return_value=endpoint_func)
        monkeypatch.setattr(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            create_route,
        )

        await openrouter_proxy_route(
            endpoint="alpha/decisions",
            request=self._request({"state": "The sky is blue."}),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="virtual-key"),
        )

        assert create_route.call_args.kwargs["target"] == "https://openrouter.ai/api/alpha/decisions"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("endpoint", ["alpha/decisions", "v1/chat/completions"])
    @pytest.mark.parametrize(
        "base_env, expected_root",
        [
            (None, "https://openrouter.ai/api"),
            ("https://openrouter.ai/api/v1", "https://openrouter.ai/api"),
            ("https://openrouter.example/base", "https://openrouter.example/base"),
            ("https://openrouter.example/base/v1/", "https://openrouter.example/base"),
        ],
    )
    async def test_derives_api_root_from_configured_base(
        self, monkeypatch: pytest.MonkeyPatch, base_env: str | None, expected_root: str, endpoint: str
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key")
        if base_env is None:
            monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
        else:
            monkeypatch.setenv("OPENROUTER_API_BASE", base_env)

        endpoint_func = AsyncMock(return_value={"ok": True})
        create_route = Mock(return_value=endpoint_func)
        monkeypatch.setattr(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            create_route,
        )

        await openrouter_proxy_route(
            endpoint=endpoint,
            request=self._request({"state": "The sky is blue."}),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=UserAPIKeyAuth(api_key="virtual-key"),
        )

        assert create_route.call_args.kwargs["target"] == f"{expected_root}/{endpoint}"


class TestTinyFishProxyRoute:
    """Tests for the TinyFish Agent pass-through route, faking the upstream HTTP boundary."""

    RUN_BODY = {"url": "https://scrapeme.live/shop", "goal": "Extract the first 2 product names. Return JSON."}

    @pytest.fixture
    def tinyfish_client(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
        from litellm.proxy.proxy_server import app

        monkeypatch.setenv("TINYFISH_API_KEY", "sk-tf-upstream")
        monkeypatch.delenv("TINYFISH_AGENT_API_BASE", raising=False)
        monkeypatch.delenv("TINYFISH_ALLOW_AUTHENTICATED_RUNS", raising=False)
        monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-virtual"))
        yield TestClient(app)

    def test_forwards_run_with_server_key_not_callers(self, tinyfish_client: TestClient) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post("https://agent.tinyfish.ai/v1/automation/run").mock(
                return_value=httpx.Response(200, json={"run_id": "run-1", "status": "COMPLETED", "num_of_steps": 2})
            )
            response = tinyfish_client.post(
                "/tinyfish/v1/automation/run", json=self.RUN_BODY, headers={"X-API-Key": "sk-callers-virtual-key"}
            )

        assert (response.status_code, response.json()["run_id"]) == (200, "run-1")
        assert route.calls.last.request.headers["x-api-key"] == "sk-tf-upstream"

    @pytest.mark.parametrize(
        "method,path",
        [
            ("GET", "/tinyfish/v1/vault/items"),
            ("GET", "/tinyfish/v1/wallet"),
            ("POST", "/tinyfish/v1/browser-profiles"),
            ("GET", "/tinyfish/v1/automation/run"),
            ("GET", "/tinyfish/v1/runs"),
        ],
    )
    def test_blocks_endpoints_outside_allowlist(self, tinyfish_client: TestClient, method: str, path: str) -> None:
        with respx.mock:
            response = tinyfish_client.request(method, path)

        assert response.status_code == 403
        assert "not an allowed TinyFish Agent passthrough endpoint" in response.json()["detail"]

    @pytest.mark.parametrize(
        "path",
        [
            "/tinyfish/v1/automation/run/",
            "/tinyfish/v1/automation/run-async/",
            "/tinyfish/v1/automation/run-sse/",
            "/tinyfish/v1//automation/run-async",
        ],
    )
    def test_submit_paths_with_extra_slashes_are_rejected_before_forwarding(
        self, tinyfish_client: TestClient, path: str
    ) -> None:
        with respx.mock(assert_all_called=False) as upstream:
            upstream.post(url__regex=r"https://agent\.tinyfish\.ai/.*").mock(
                return_value=httpx.Response(200, json={"run_id": "run-slash", "status": "PENDING"})
            )
            response = tinyfish_client.post(path, json=self.RUN_BODY)

        assert response.status_code == 403
        assert "not an allowed TinyFish Agent passthrough endpoint" in response.json()["detail"]
        assert upstream.calls.call_count == 0

    def test_rejects_authenticated_run_fields_by_default(self, tinyfish_client: TestClient) -> None:
        with respx.mock:
            response = tinyfish_client.post("/tinyfish/v1/automation/run", json={**self.RUN_BODY, "use_vault": True})

        assert response.status_code == 403
        assert "use_vault" in response.json()["detail"]

    def test_env_opt_in_allows_authenticated_run_fields(
        self, tinyfish_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TINYFISH_ALLOW_AUTHENTICATED_RUNS", "true")

        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post("https://agent.tinyfish.ai/v1/automation/run").mock(
                return_value=httpx.Response(200, json={"run_id": "run-2", "status": "COMPLETED", "num_of_steps": 1})
            )
            response = tinyfish_client.post("/tinyfish/v1/automation/run", json={**self.RUN_BODY, "use_vault": True})

        assert response.status_code == 200
        assert json.loads(route.calls.last.request.content)["use_vault"] is True

    def test_returns_401_on_missing_api_key(self, tinyfish_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TINYFISH_API_KEY")

        with respx.mock:
            response = tinyfish_client.get("/tinyfish/v1/runs/run-123")

        assert response.status_code == 401
        assert "TINYFISH_API_KEY" in response.json()["detail"]

    def test_env_base_override_changes_target(
        self, tinyfish_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TINYFISH_AGENT_API_BASE", "https://agent.staging.tinyfish.ai")

        with respx.mock(assert_all_called=True) as upstream:
            upstream.get("https://agent.staging.tinyfish.ai/v1/runs/run-123").mock(
                return_value=httpx.Response(200, json={"run_id": "run-123", "status": "RUNNING"})
            )
            response = tinyfish_client.get("/tinyfish/v1/runs/run-123")

        assert (response.status_code, response.json()["status"]) == (200, "RUNNING")

    @pytest.mark.parametrize(
        "body",
        [
            {"custom_body": {"url": "https://scrapeme.live/shop", "goal": "g", "use_vault": True}},
            {"url": "https://scrapeme.live/shop", "goal": "g", "stream": True},
            {"url": "https://scrapeme.live/shop", "goal": "g", "query_params": {"x": "1"}},
        ],
    )
    def test_rejects_passthrough_envelope_controls(self, tinyfish_client: TestClient, body: dict) -> None:
        """custom_body smuggled vault fields past the 403 gate and a stream flag flipped the
        billing mode, because the generic passthrough honors both from the caller's body."""
        with respx.mock as upstream:
            route = upstream.post("https://agent.tinyfish.ai/v1/automation/run").mock(
                return_value=httpx.Response(200, json={"run_id": "run-1", "status": "COMPLETED", "num_of_steps": 1})
            )
            response = tinyfish_client.post("/tinyfish/v1/automation/run", json=body)

        assert response.status_code == 400
        assert "envelope" in response.json()["detail"]
        assert not route.called

    def test_rejects_envelope_stream_on_cancel(self, tinyfish_client: TestClient) -> None:
        with respx.mock as upstream:
            route = upstream.post("https://agent.tinyfish.ai/v1/runs/run-1/cancel").mock(
                return_value=httpx.Response(200, json={"run_id": "run-1", "status": "CANCELLED"})
            )
            response = tinyfish_client.post("/tinyfish/v1/runs/run-1/cancel", json={"stream": True})

        assert response.status_code == 400
        assert not route.called

    @pytest.mark.parametrize(
        "content,content_type",
        [
            ("url=https%3A%2F%2Fscrapeme.live%2Fshop&goal=g&stream=true", "application/x-www-form-urlencoded"),
            ("url=https%3A%2F%2Fscrapeme.live%2Fshop&goal=g&use_vault=true", "application/x-www-form-urlencoded"),
            ('{"url": "https://scrapeme.live/shop", "goal": "g", "use_vault": true}', "text/plain"),
            ('[{"url": "https://scrapeme.live/shop", "goal": "g", "stream": true}]', "application/json"),
        ],
    )
    def test_rejects_bodies_that_are_not_json_objects(
        self, tinyfish_client: TestClient, content: str, content_type: str
    ) -> None:
        """A form-encoded body carried stream and use_vault past both field gates, because
        the gates only saw fields the body parsed to as JSON."""
        with respx.mock as upstream:
            route = upstream.post("https://agent.tinyfish.ai/v1/automation/run").mock(
                return_value=httpx.Response(200, json={"run_id": "run-1", "status": "COMPLETED", "num_of_steps": 1})
            )
            response = tinyfish_client.post(
                "/tinyfish/v1/automation/run", content=content, headers={"Content-Type": content_type}
            )

        assert response.status_code == 400
        assert "JSON object" in response.json()["detail"]
        assert not route.called

    def test_cancel_without_body_forwards(self, tinyfish_client: TestClient) -> None:
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post("https://agent.tinyfish.ai/v1/runs/run-1/cancel").mock(
                return_value=httpx.Response(200, json={"run_id": "run-1", "status": "CANCELLED"})
            )
            response = tinyfish_client.post("/tinyfish/v1/runs/run-1/cancel")

        assert (response.status_code, response.json()["status"]) == (200, "CANCELLED")


class TestTinyFishRouteTimeout:
    def test_default_covers_upstream_run_cap(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from litellm.proxy import proxy_server
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import _tinyfish_route_timeout

        monkeypatch.setattr(proxy_server, "general_settings", {}, raising=False)
        assert _tinyfish_route_timeout() == 1500.0

    def test_operator_configured_timeout_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from litellm.proxy import proxy_server
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import _tinyfish_route_timeout

        monkeypatch.setattr(proxy_server, "general_settings", {"pass_through_request_timeout": 30}, raising=False)
        assert _tinyfish_route_timeout() is None


OPENSEARCH_HOST: Final = "abc123.us-east-1.aoss.amazonaws.com"
OPENSEARCH_ACCESS_KEY: Final = "AKIDOPENSEARCHPASSTHROUGH"
OPENSEARCH_SECRET_KEY: Final = "opensearch-passthrough-secret"
DOCS_UPSTREAM: Final = f"https://{OPENSEARCH_HOST}/prod-docs-v2"
JSON_TYPE: Final = "application/json"
NDJSON_TYPE: Final = "application/x-ndjson"
_SIGV4_AUTHORIZATION: Final = re.compile(
    r"\AAWS4-HMAC-SHA256 Credential=(?P<key>[^/]+)/\d{8}/(?P<region>[^/]+)/(?P<service>[^/]+)/aws4_request, "
    r"SignedHeaders=(?P<signed>[^,]+), Signature=(?P<signature>[0-9a-f]{64})\Z"
)


def _verified_sigv4_scope(sent: httpx.Request) -> tuple[str, str]:
    authorization: Final = _SIGV4_AUTHORIZATION.match(sent.headers["authorization"])
    assert authorization is not None, sent.headers["authorization"]
    signed_names: Final = authorization["signed"].split(";")
    assert {"content-type", "host", "x-amz-content-sha256", "x-amz-date"} <= set(signed_names), signed_names
    assert sent.headers["x-amz-content-sha256"] == hashlib.sha256(sent.content).hexdigest()
    received: Final = AWSRequest(
        method=sent.method,
        url=str(sent.url),
        data=sent.content,
        headers={name: sent.headers[name] for name in signed_names},
    )
    received.context["timestamp"] = sent.headers["x-amz-date"]
    signer: Final = SigV4Auth(
        Credentials(OPENSEARCH_ACCESS_KEY, OPENSEARCH_SECRET_KEY), authorization["service"], authorization["region"]
    )
    expected: Final = signer.signature(signer.string_to_sign(received, signer.canonical_request(received)), received)
    assert (authorization["key"], authorization["signature"]) == (OPENSEARCH_ACCESS_KEY, expected)
    return authorization["service"], authorization["region"]


def _opensearch_caller(*permissions: str, index_name: str = "docs") -> UserAPIKeyAuth:
    grant: Final = {
        "allowed_vector_store_indexes": [{"index_name": index_name, "index_permissions": list(permissions)}]
    }
    return UserAPIKeyAuth(api_key="sk-virtual", metadata=grant)


def _act_as(monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth) -> None:
    from litellm.proxy.proxy_server import app

    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: caller)


@pytest.fixture
def opensearch_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from litellm.proxy.proxy_server import app
    from litellm.types.vector_stores import IndexCreateLiteLLMParams, LiteLLM_ManagedVectorStoreIndex
    from litellm.vector_stores.vector_store_registry import VectorStoreIndexRegistry, VectorStoreRegistry

    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    indexes: Final = (
        ("docs", "prod-docs-v2", "opensearch-store"),
        ("hr", "hr-private", "opensearch-store"),
        ("no-credentials", "prod-docs-v3", "opensearch-store-without-credentials"),
        ("azure-docs", "azure-docs", "azure-store"),
    )
    monkeypatch.setattr(
        litellm,
        "vector_store_index_registry",
        VectorStoreIndexRegistry(
            [
                LiteLLM_ManagedVectorStoreIndex(
                    id=f"index-{name}",
                    index_name=name,
                    litellm_params=IndexCreateLiteLLMParams(vector_store_index=provider_index, vector_store_name=store),
                )
                for name, provider_index, store in indexes
            ]
        ),
    )
    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        VectorStoreRegistry(
            [
                {
                    "vector_store_id": "opensearch-store",
                    "vector_store_name": "opensearch-store",
                    "custom_llm_provider": "opensearch",
                    "litellm_params": {
                        "api_base": f"https://{OPENSEARCH_HOST}",
                        "aws_access_key_id": OPENSEARCH_ACCESS_KEY,
                        "aws_secret_access_key": OPENSEARCH_SECRET_KEY,
                    },
                },
                {
                    "vector_store_id": "opensearch-store-without-credentials",
                    "vector_store_name": "opensearch-store-without-credentials",
                    "custom_llm_provider": "opensearch",
                    "litellm_params": {
                        "api_base": f"https://{OPENSEARCH_HOST}",
                        "aws_profile_name": "opensearch-missing-profile",
                    },
                },
                {
                    "vector_store_id": "azure-store",
                    "vector_store_name": "azure-store",
                    "custom_llm_provider": "azure_ai",
                    "litellm_params": {"api_base": "https://search.example.search.windows.net"},
                },
            ]
        ),
    )
    yield TestClient(app)


class TestOpenSearchProxyRoute:
    SEARCH_BODY: Final = b'{"query":{"match":{"text":"remote work"}}}'
    HITS: Final = MappingProxyType(
        {
            "took": 3,
            "timed_out": False,
            "hits": {
                "total": {"value": 1, "relation": "eq"},
                "hits": [{"_index": "prod-docs-v2", "_id": "1", "_score": 1.2, "_source": {"text": "Remote work"}}],
            },
        }
    )

    @pytest.mark.parametrize("content_type", [JSON_TYPE, "Application/JSON; charset=UTF-8"])
    def test_a_read_key_search_is_signed_for_the_mapped_index_and_returns_the_hits(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch, content_type: str
    ) -> None:
        _act_as(monkeypatch, _opensearch_caller("read"))
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(f"{DOCS_UPSTREAM}/_search").mock(
                return_value=httpx.Response(200, json=dict(self.HITS))
            )
            response = opensearch_client.post(
                "/opensearch/docs/_search",
                content=self.SEARCH_BODY,
                headers={"Content-Type": content_type, "Authorization": "Bearer sk-virtual"},
            )

        assert (response.status_code, response.json()) == (200, dict(self.HITS))
        sent: Final = route.calls.last.request
        assert (sent.content, sent.headers["content-type"]) == (self.SEARCH_BODY, JSON_TYPE)
        assert _verified_sigv4_scope(sent) == ("aoss", "us-east-1")

    def test_a_team_grant_lets_the_key_search(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        team_grant: Final = {"allowed_vector_store_indexes": [{"index_name": "docs", "index_permissions": ["read"]}]}
        _act_as(monkeypatch, UserAPIKeyAuth(api_key="sk-virtual", team_id="team-a", team_metadata=team_grant))
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post(f"{DOCS_UPSTREAM}/_search").mock(return_value=httpx.Response(200, json=dict(self.HITS)))
            response = opensearch_client.post(
                "/opensearch/docs/_search", content=self.SEARCH_BODY, headers={"Content-Type": JSON_TYPE}
            )

        assert (response.status_code, response.json()) == (200, dict(self.HITS))

    @pytest.mark.parametrize(
        "method, api",
        [
            ("POST", "_doc"),
            ("PUT", "_doc/1"),
            ("POST", "_doc/1"),
            ("DELETE", "_doc/1"),
            ("PUT", "_create/1"),
            ("POST", "_update/1"),
            ("POST", "_bulk"),
            ("POST", "_delete_by_query"),
            ("POST", "_update_by_query"),
        ],
    )
    def test_a_read_only_key_cannot_write(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch, method: str, api: str
    ) -> None:
        _act_as(monkeypatch, _opensearch_caller("read"))
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.route(host=OPENSEARCH_HOST).mock(return_value=httpx.Response(201, json={}))
            response = opensearch_client.request(
                method,
                f"/opensearch/docs/{api}",
                content=b'{"title":"Remote work"}',
                headers={"Content-Type": JSON_TYPE},
            )

        assert (response.status_code, route.called) == (403, False)

    @pytest.mark.parametrize(
        "document",
        [b'{"title":"Remote work","index":"hr-private"}', b'{"title":"Remote work","stream":true}'],
        ids=["field-named-index", "field-named-stream"],
    )
    def test_a_read_write_key_writes_the_document_as_sent(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch, document: bytes
    ) -> None:
        _act_as(monkeypatch, _opensearch_caller("read", "write"))
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(f"{DOCS_UPSTREAM}/_doc").mock(
                return_value=httpx.Response(201, json={"_id": "abc", "result": "created"})
            )
            response = opensearch_client.post(
                "/opensearch/docs/_doc", content=document, headers={"Content-Type": JSON_TYPE}
            )

        assert (response.status_code, response.json()["result"]) == (201, "created")
        assert route.calls.last.request.content == document
        assert _verified_sigv4_scope(route.calls.last.request) == ("aoss", "us-east-1")

    @pytest.mark.parametrize(
        "path, body, status_code",
        [
            pytest.param("_update/1", b'{"doc":{},"_source":true}', 403, id="update-body-source"),
            pytest.param("_update/1?_source=text", b'{"doc":{"title":"b"}}', 403, id="update-source-param"),
            pytest.param(
                "_update/1",
                b'{"script":{"source":"throw new IllegalArgumentException(ctx._source.text)"}}',
                403,
                id="update-script",
            ),
            pytest.param("_update/1", b'{"doc":{} /* c */ ,"_source":true}', 400, id="update-body-json-with-comment"),
            pytest.param("_bulk", b'{"update":{"_id":"1","_source":true}}\n{"doc":{}}\n', 403, id="bulk-action-source"),
            pytest.param(
                "_bulk",
                b'{"index":{"_id":"2"}}\n{"title":"a"}\n{"update":{"_id":"1"}}\n{"doc":{},"_source":true}\n',
                403,
                id="bulk-update-payload-source",
            ),
            pytest.param("_bulk?_source_includes=text", b'{"update":{"_id":"1"}}\n{"doc":{}}\n', 403, id="bulk-param"),
            pytest.param("_delete_by_query", b'{"query":{"prefix":{"text":"a"}}}', 403, id="delete-by-query"),
            pytest.param("_update_by_query", b'{"query":{"match_all":{}}}', 403, id="update-by-query"),
        ],
    )
    def test_a_write_only_key_cannot_read_documents_back_through_a_write(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str, body: bytes, status_code: int
    ) -> None:
        _act_as(monkeypatch, _opensearch_caller("write"))
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.route(host=OPENSEARCH_HOST).mock(
                return_value=httpx.Response(200, json={"get": {"_source": {"text": "Remote work"}}})
            )
            response = opensearch_client.post(
                f"/opensearch/docs/{path}", content=body, headers={"Content-Type": NDJSON_TYPE}
            )

        assert (response.status_code, route.called) == (status_code, False)
        assert "Remote work" not in response.text

    @pytest.mark.parametrize(
        "caller, path, body",
        [
            pytest.param(
                _opensearch_caller("write"), "_update/1", b'{"doc":{"script":"a field","_source":"b"}}', id="write-only"
            ),
            pytest.param(
                _opensearch_caller("read", "write"), "_update/1?_source=text", b'{"doc":{},"_source":true}', id="update"
            ),
            pytest.param(
                _opensearch_caller("read", "write"),
                "_bulk",
                b'{"update":{"_id":"1","_source":true}}\n{"doc":{},"script":{"source":"ctx._source.n += 1"}}\n',
                id="bulk",
            ),
            pytest.param(
                _opensearch_caller("read", "write"), "_delete_by_query", b'{"query":{"term":{"a":1}}}', id="by-query"
            ),
        ],
    )
    def test_a_write_that_reads_no_document_or_has_the_read_grant_is_sent_as_is(
        self,
        opensearch_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        caller: UserAPIKeyAuth,
        path: str,
        body: bytes,
    ) -> None:
        _act_as(monkeypatch, caller)
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(url__startswith=f"{DOCS_UPSTREAM}/{path.partition('?')[0]}").mock(
                return_value=httpx.Response(200, json={"result": "updated"})
            )
            response = opensearch_client.post(
                f"/opensearch/docs/{path}", content=body, headers={"Content-Type": NDJSON_TYPE}
            )

        assert (response.status_code, route.calls.last.request.content) == (200, body)

    @pytest.mark.parametrize(
        "caller, index_name",
        [
            (_opensearch_caller("read", "write", index_name="hr"), "docs"),
            (UserAPIKeyAuth(api_key="sk-virtual"), "docs"),
            (UserAPIKeyAuth(api_key="sk-virtual"), "unregistered"),
        ],
        ids=["grant-on-another-index", "no-grant", "no-grant-unregistered-index"],
    )
    def test_a_key_without_a_grant_on_the_index_is_refused(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, index_name: str
    ) -> None:
        _act_as(monkeypatch, caller)
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.route(host=OPENSEARCH_HOST).mock(return_value=httpx.Response(200, json={}))
            response = opensearch_client.post(
                f"/opensearch/{index_name}/_search", content=self.SEARCH_BODY, headers={"Content-Type": JSON_TYPE}
            )

        assert (response.status_code, route.called) == (403, False)
        assert index_name in response.json()["detail"]

    @pytest.mark.parametrize(
        "method, path",
        [
            ("POST", "/opensearch/docs/_search/template"),
            ("POST", "/opensearch/docs/_msearch"),
            ("GET", "/opensearch/docs/_msearch"),
            ("PUT", "/opensearch/docs/_mapping"),
            ("GET", "/opensearch/docs/_settings"),
            ("POST", "/opensearch/docs/_close"),
            ("POST", "/opensearch/docs/_refresh"),
            ("GET", "/opensearch/docs/_doc/1/x"),
            ("PATCH", "/opensearch/docs/_doc/1"),
            ("PUT", "/opensearch/docs"),
            ("DELETE", "/opensearch/docs"),
        ],
    )
    def test_an_unlisted_api_is_for_proxy_admins_only(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch, method: str, path: str
    ) -> None:
        _act_as(monkeypatch, _opensearch_caller("read", "write"))
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.route(host=OPENSEARCH_HOST).mock(return_value=httpx.Response(200, json={}))
            response = opensearch_client.request(
                method, path, content=b'{"source":"{}"}', headers={"Content-Type": JSON_TYPE}
            )

        assert (response.status_code, route.called) == (403, False)

    @pytest.mark.parametrize(
        "method, path, upstream_path, status",
        [
            pytest.param("GET", "/opensearch/docs", "/prod-docs-v2", 200, id="get-index"),
            pytest.param("HEAD", "/opensearch/docs", "/prod-docs-v2", 200, id="index-exists"),
            pytest.param("HEAD", "/opensearch/docs/_doc/1", "/prod-docs-v2/_doc/1", 404, id="doc-exists"),
            pytest.param("HEAD", "/opensearch/docs/_source/1", "/prod-docs-v2/_source/1", 200, id="source-exists"),
            pytest.param(
                "POST", "/opensearch/docs/_explain/_bulk1", "/prod-docs-v2/_explain/_bulk1", 200, id="id-named-bulk"
            ),
        ],
    )
    def test_a_read_key_reaches_the_index_and_its_existence_checks(
        self,
        opensearch_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        method: str,
        path: str,
        upstream_path: str,
        status: int,
    ) -> None:
        _act_as(monkeypatch, _opensearch_caller("read"))
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.route(method=method, host=OPENSEARCH_HOST, path=upstream_path).mock(
                return_value=httpx.Response(status, content=b"" if method == "HEAD" else b"{}")
            )
            response = opensearch_client.request(
                method, path, content=b"" if method == "HEAD" else self.SEARCH_BODY, headers={"Content-Type": JSON_TYPE}
            )

        assert response.status_code == status
        assert _verified_sigv4_scope(route.calls.last.request) == ("aoss", "us-east-1")

    def test_an_aws_signature_rejection_keeps_the_signing_details_out_of_the_reply(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

        _act_as(monkeypatch, _opensearch_caller("read"))
        monkeypatch.setattr(
            litellm,
            "vector_store_registry",
            VectorStoreRegistry(
                [
                    {
                        "vector_store_id": "opensearch-store",
                        "vector_store_name": "opensearch-store",
                        "custom_llm_provider": "opensearch",
                        "litellm_params": {
                            "api_base": f"https://{OPENSEARCH_HOST}",
                            "aws_access_key_id": OPENSEARCH_ACCESS_KEY,
                            "aws_secret_access_key": OPENSEARCH_SECRET_KEY,
                            "aws_session_token": _AWS_SESSION_TOKEN,
                        },
                    }
                ]
            ),
        )
        with respx.mock(assert_all_called=True) as upstream:
            route: Final = upstream.post(f"{DOCS_UPSTREAM}/_search").mock(side_effect=_rejecting_the_signature)
            response: Final = opensearch_client.post(
                "/opensearch/docs/_search", content=self.SEARCH_BODY, headers={"Content-Type": JSON_TYPE}
            )

        sent: Final = route.calls.last.request
        assert sent.headers["x-amz-security-token"] == _AWS_SESSION_TOKEN
        assert response.status_code == 403
        assert response.headers["x-amzn-errortype"].startswith("InvalidSignatureException")
        message: Final = response.json()["message"]
        assert message.startswith("The request signature we calculated does not match")
        assert "should have been\nREDACTED" in message
        assert not [
            detail
            for detail in (_AWS_SESSION_TOKEN, hashlib.sha256(sent.content).hexdigest(), "host;x-amz-security-token")
            if detail in response.text
        ]

    def test_a_proxy_admin_can_call_an_unlisted_api(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings: Final = {"prod-docs-v2": {"settings": {"index": {"number_of_shards": "2"}}}}
        _act_as(monkeypatch, UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN))
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.get(f"{DOCS_UPSTREAM}/_settings").mock(return_value=httpx.Response(200, json=settings))
            response = opensearch_client.get("/opensearch/docs/_settings")

        assert (response.status_code, response.json()) == (200, settings)
        assert _verified_sigv4_scope(route.calls.last.request) == ("aoss", "us-east-1")

    @pytest.mark.parametrize(
        "index_name, detail",
        [
            ("unknown", "Index unknown is not a litellm managed vector store index"),
            ("azure-docs", "not an OpenSearch vector store"),
        ],
    )
    def test_an_index_that_is_not_a_managed_opensearch_index_is_a_400(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch, index_name: str, detail: str
    ) -> None:
        _act_as(monkeypatch, _opensearch_caller("read", index_name=index_name))
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.route().mock(return_value=httpx.Response(200, json={}))
            response = opensearch_client.post(
                f"/opensearch/{index_name}/_search", content=self.SEARCH_BODY, headers={"Content-Type": JSON_TYPE}
            )

        assert (response.status_code, route.called) == (400, False)
        assert detail in response.json()["detail"]

    def test_an_index_whose_store_name_two_stores_share_is_a_400(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

        same_name: Final = (
            ("opensearch-store", f"https://{OPENSEARCH_HOST}"),
            ("opensearch-store-copy", "https://other123.us-east-1.aoss.amazonaws.com"),
        )
        monkeypatch.setattr(
            litellm,
            "vector_store_registry",
            VectorStoreRegistry(
                [
                    {
                        "vector_store_id": store_id,
                        "vector_store_name": "opensearch-store",
                        "custom_llm_provider": "opensearch",
                        "litellm_params": {"api_base": api_base},
                    }
                    for store_id, api_base in same_name
                ]
            ),
        )
        _act_as(monkeypatch, _opensearch_caller("read"))
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.route().mock(return_value=httpx.Response(200, json={}))
            response = opensearch_client.post(
                "/opensearch/docs/_search", content=self.SEARCH_BODY, headers={"Content-Type": JSON_TYPE}
            )

        assert (response.status_code, route.called) == (400, False)
        assert "2 vector stores are named opensearch-store" in response.json()["detail"]

    @pytest.mark.parametrize(
        "path",
        [
            "/opensearch/docs/",
            "/opensearch/docs//_search",
            "/opensearch/docs/%2E/_search",
            "/opensearch/docs/%2E%2E/hr/_search",
            "/opensearch/docs/_search/%2E%2E/%2E%2E/hr/_search",
        ],
    )
    def test_a_path_with_an_empty_or_dot_segment_is_a_400(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        _act_as(monkeypatch, _opensearch_caller("read", "write"))
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.route(host=OPENSEARCH_HOST).mock(return_value=httpx.Response(200, json={}))
            response = opensearch_client.post(path, content=self.SEARCH_BODY, headers={"Content-Type": JSON_TYPE})

        assert (response.status_code, route.called) == (400, False)

    @pytest.mark.parametrize(
        "api, content_type, body, detail",
        [
            pytest.param(
                "_search",
                JSON_TYPE,
                b'{"query":{"terms":{"user":{"index":"hr-private","id":"1","path":"followers"}}}}',
                "'index'",
                id="search-terms-lookup",
            ),
            pytest.param(
                "_search",
                JSON_TYPE,
                b'{"query":{"more_like_this":{"like":[{"_index":"hr-private","_id":"1"}]}}}',
                "'_index'",
                id="search-more-like-this",
            ),
            pytest.param(
                "_count",
                JSON_TYPE,
                b'{"query":{"terms":{"user":{"\\u0069ndex":"hr-private","id":"1","path":"followers"}}}}',
                "'index'",
                id="count-escaped-key",
            ),
            pytest.param(
                "_search",
                JSON_TYPE,
                b'{"query":{"terms":{"user":{"index":"hr-private","id":"1","path":"f"}}},"query":{"match_all":{}}}',
                "'index'",
                id="search-duplicate-key",
            ),
            pytest.param(
                "_delete_by_query",
                JSON_TYPE,
                b'{"query":{"terms":{"user":{"index":"hr-private","id":"1","path":"followers"}}}}',
                "'index'",
                id="delete-by-query-terms-lookup",
            ),
            pytest.param(
                "_mget",
                JSON_TYPE,
                b'{"docs":[{"_id":"1"},{"_index":"hr-private","_id":"2"}]}',
                "'_index'",
                id="mget-docs",
            ),
            pytest.param(
                "_bulk",
                NDJSON_TYPE,
                b'{"index":{"_id":"1"}}\n{"title":"a"}\n{"delete":{"_index":"hr-private","_id":"2"}}\n',
                "'_index'",
                id="bulk-action-index",
            ),
            pytest.param(
                "_bulk",
                NDJSON_TYPE,
                b'{"index":{"_index":"prod-docs-v2","_id":"1"}}\n{"title":"a"}\n',
                "'_index'",
                id="bulk-action-names-the-provider-index",
            ),
            pytest.param(
                "_bulk",
                NDJSON_TYPE,
                b'{"index":{"_index":"docs","_index":"hr-private","_id":"1"}}\n{"title":"a"}\n',
                "'_index'",
                id="bulk-action-duplicate-index",
            ),
            pytest.param(
                "_bulk",
                NDJSON_TYPE,
                b'{"index":{"_id":"1"}}\n\n{"delete":{"_index":"hr-private","_id":"2"}}\n',
                "'_index'",
                id="bulk-blank-source-line",
            ),
            pytest.param(
                "_bulk",
                NDJSON_TYPE,
                b'{"index":{"_id":"1","pipeline":"reroute"}}\n{"title":"a"}\n',
                "'pipeline'",
                id="bulk-action-pipeline",
            ),
            pytest.param("_bulk", NDJSON_TYPE, b"not json\n", "action line", id="bulk-unparseable-action"),
            pytest.param(
                "_search",
                JSON_TYPE,
                b'{"profile":true,"query":{"wrapper":{"query":"eyJ0ZXJtcyI6e319"}}}',
                "'wrapper'",
                id="search-wrapper-query",
            ),
            pytest.param(
                "_search",
                JSON_TYPE,
                b'{"query":{"geo_shape":{"location":{"indexed_shape":{"id":"deu","path":"location"}}}}}',
                "'indexed_shape'",
                id="search-indexed-shape",
            ),
            pytest.param(
                "_search",
                JSON_TYPE,
                b'{"query":{"match_all":{}},"search_pipeline":{"request_processors":[]}}',
                "'search_pipeline'",
                id="search-temporary-pipeline",
            ),
            pytest.param(
                "_mget?source=%7B%22docs%22%3A%5B%7B%22_index%22%3A%22hr-private%22%2C%22_id%22%3A%221%22%7D%5D%7D"
                "&source_content_type=application%2Fjson",
                JSON_TYPE,
                b"",
                "source query parameter",
                id="mget-source-query",
            ),
            pytest.param(
                "_search",
                "application/x-ndjson; multipart/form-data",
                b'{"stream":true,"custom_body":{}}',
                "application/json",
                id="multipart-parameter",
            ),
            pytest.param(
                "_doc",
                "application/json; boundary=x",
                b'{"title":"a"}',
                "application/json",
                id="content-type-parameter",
            ),
            pytest.param("_doc?pipeline=reroute", JSON_TYPE, b'{"title":"a"}', "pipeline", id="pipeline-query"),
            pytest.param("_search", JSON_TYPE, b'{/*c*/"query":{"match_all":{}}}', "could not parse", id="comment"),
            pytest.param("_search", "application/smile", b"\x3a\x29\x0a\x01", "application/json", id="smile"),
            pytest.param("_search", "application/yaml", b"query:\n  match_all: {}\n", "application/json", id="yaml"),
            pytest.param(
                "_search", JSON_TYPE, b'{"query":' + b"[" * 100_000 + b"]" * 100_000 + b"}", "nested", id="deep-nesting"
            ),
        ],
    )
    def test_a_body_or_query_that_could_reach_another_index_is_a_400(
        self,
        opensearch_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        api: str,
        content_type: str,
        body: bytes,
        detail: str,
    ) -> None:
        _act_as(monkeypatch, _opensearch_caller("read", "write"))
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.route(host=OPENSEARCH_HOST).mock(return_value=httpx.Response(200, json={}))
            response = opensearch_client.post(
                f"/opensearch/docs/{api}", content=body, headers={"Content-Type": content_type}
            )

        assert (response.status_code, route.called) == (400, False)
        assert detail in response.json()["detail"]

    @pytest.mark.parametrize(
        "api, body",
        [
            pytest.param(
                "_bulk",
                b'{"index":{"_id":"1"}}\n{"title":"a","index":"hr-private"}\n{"delete":{"_id":"2"}}\n\n'
                b'{"update":{"_id":"3"}}\r\n{"doc":{"_index":"hr-private"}}\n',
                id="bulk",
            ),
        ],
    )
    @pytest.mark.parametrize("content_type", [NDJSON_TYPE, "application/json"])
    def test_an_ndjson_body_without_index_references_is_sent_byte_for_byte(
        self,
        opensearch_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        api: str,
        body: bytes,
        content_type: str,
    ) -> None:
        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", SHARED_MASTER_KEY)
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(f"{DOCS_UPSTREAM}/{api}").mock(
                return_value=httpx.Response(200, json={"errors": False, "items": []})
            )
            response = opensearch_client.post(
                f"/opensearch/docs/{api}",
                content=body,
                headers={"Content-Type": content_type, "Authorization": f"Bearer {SHARED_MASTER_KEY}"},
            )

        assert response.status_code == 200
        sent: Final = route.calls.last.request
        assert (sent.content, sent.headers["content-type"]) == (body, content_type)
        assert _verified_sigv4_scope(sent) == ("aoss", "us-east-1")

    @pytest.mark.parametrize(
        "document",
        [
            b'{"title":"Remote work","model":"another-model"}',
            b'{"title":"Remote work","api_base":"https://elsewhere.example"}',
            b'{"title":"Remote work","base_url":"https://elsewhere.example"}',
        ],
        ids=["model", "api_base", "base_url"],
    )
    def test_a_document_field_named_like_an_llm_param_is_written_for_a_model_limited_key(
        self,
        opensearch_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        document: bytes,
    ) -> None:
        from litellm.proxy import proxy_server

        key: Final = "sk-opensearch-model-limited-writer"
        grant: Final = {"allowed_vector_store_indexes": [{"index_name": "docs", "index_permissions": ["write"]}]}
        cache: Final = UserApiKeyCache()
        cache.set_cache(
            AuthObject.virtual_key(hash_token(key)),
            UserAPIKeyAuth(token=hash_token(key), models=["gpt-x"], metadata=grant),
        )
        monkeypatch.setattr(proxy_server, "master_key", SHARED_MASTER_KEY)
        monkeypatch.setattr(proxy_server, "prisma_client", prisma_with_empty_config())
        monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(f"{DOCS_UPSTREAM}/_doc").mock(
                return_value=httpx.Response(201, json={"_id": "abc", "result": "created"})
            )
            response = opensearch_client.post(
                "/opensearch/docs/_doc",
                content=document,
                headers={"Content-Type": JSON_TYPE, "Authorization": f"Bearer {key}"},
            )

        assert (response.status_code, route.calls.last.request.content) == (201, document)

    def test_a_bulk_action_naming_the_path_index_is_sent_to_the_mapped_index(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _act_as(monkeypatch, _opensearch_caller("write"))
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(f"{DOCS_UPSTREAM}/_bulk").mock(
                return_value=httpx.Response(200, json={"errors": False, "items": []})
            )
            response = opensearch_client.post(
                "/opensearch/docs/_bulk",
                content=b'{"index":{"_index":"docs","_id":"1"}}\n{"title":"a","_index":"docs"}\n'
                b'{"delete":{"_id":"2"}}\n{"update":{"_id":"3","_index":"docs"}}\n{"doc":{"title":"b"}}\n',
                headers={"Content-Type": NDJSON_TYPE},
            )

        assert response.status_code == 200
        sent: Final = route.calls.last.request
        assert sent.content == (
            b'{"index":{"_index":"prod-docs-v2","_id":"1"}}\n{"title":"a","_index":"docs"}\n'
            b'{"delete":{"_id":"2"}}\n{"update":{"_id":"3","_index":"prod-docs-v2"}}\n{"doc":{"title":"b"}}\n'
        )
        assert _verified_sigv4_scope(sent) == ("aoss", "us-east-1")

    @pytest.mark.parametrize(
        "method, path, body, sent_query",
        [
            pytest.param(
                "GET",
                "/opensearch/docs/_search?q=title:remote+work&routing=a&routing=b",
                b"",
                b"q=title%3Aremote%20work&routing=a&routing=b",
                id="space-and-repeated-key",
            ),
            pytest.param(
                "POST",
                "/opensearch/docs/_search",
                b'{"size":1,"query_params":{"routing":"z"}}',
                b"",
                id="body-query-params-ignored",
            ),
            pytest.param(
                "POST",
                "/opensearch/docs/_search?search_pipeline=hybrid-min-max",
                b'{"query":{"hybrid":{"queries":[{"match":{"title":"remote"}},'
                b'{"knn":{"embedding":{"vector":[0.1,0.2],"k":2,"filter":{"term":{"lang":"en"}}}}}]}}}',
                b"search_pipeline=hybrid-min-max",
                id="hybrid-query-with-named-search-pipeline",
            ),
        ],
    )
    def test_the_query_string_is_signed_as_sent(
        self,
        opensearch_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        method: str,
        path: str,
        body: bytes,
        sent_query: bytes,
    ) -> None:
        _act_as(monkeypatch, _opensearch_caller("read"))
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.route(method=method, host=OPENSEARCH_HOST, path="/prod-docs-v2/_search").mock(
                return_value=httpx.Response(200, json=dict(self.HITS))
            )
            response = opensearch_client.request(method, path, content=body, headers={"Content-Type": JSON_TYPE})

        assert response.status_code == 200
        sent: Final = route.calls.last.request
        assert sent.url.query == sent_query
        assert _verified_sigv4_scope(sent) == ("aoss", "us-east-1")

    def test_document_fields_named_like_request_params_leave_the_rate_limiter_alone(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.proxy.utils import InternalUsageCache
        from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter

        limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(DualCache()))

        class RateLimit(CustomLogger):
            async def async_pre_call_hook(
                self,
                user_api_key_dict: UserAPIKeyAuth,
                cache: DualCache,
                data: dict[str, object],
                call_type: CallTypesLiteral,
            ) -> dict[str, object]:
                await limiter.async_pre_call_hook(user_api_key_dict, cache, data, call_type)
                return data

        monkeypatch.setattr(litellm, "callbacks", [RateLimit()])
        grant: Final = {"index_name": "docs", "index_permissions": ["write"]}
        _act_as(
            monkeypatch,
            UserAPIKeyAuth(
                api_key="sk-opensearch-rate-limited-writer",
                metadata={"allowed_vector_store_indexes": [grant], "model_rpm_limit": {"text-embedding-3-small": 1}},
            ),
        )
        documents: Final = (
            b'{"text":"a","metadata":"handbook"}',
            b'{"text":"b","metadata":["handbook"]}',
            b'{"text":"c","model":"text-embedding-3-small"}',
            b'{"text":"d","model":"text-embedding-3-small"}',
        )
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(f"{DOCS_UPSTREAM}/_doc").mock(
                return_value=httpx.Response(201, json={"result": "created"})
            )
            statuses: Final = tuple(
                opensearch_client.post(
                    "/opensearch/docs/_doc", content=document, headers={"Content-Type": JSON_TYPE}
                ).status_code
                for document in documents
            )

        assert statuses == (201, 201, 201, 201)
        assert tuple(call.request.content for call in route.calls) == documents

    @pytest.mark.parametrize(
        "document", [b'[{"text":"array body"}]', b'{"text":"\xff\xfe"}'], ids=["json-array", "invalid-utf-8"]
    )
    def test_a_malformed_document_gets_the_opensearch_answer(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch, document: bytes
    ) -> None:
        rejected: Final = {"error": {"type": "mapper_parsing_exception"}, "status": 400}
        _act_as(monkeypatch, _opensearch_caller("write"))
        with respx.mock(assert_all_called=True) as upstream:
            route = upstream.post(f"{DOCS_UPSTREAM}/_doc").mock(return_value=httpx.Response(400, json=rejected))
            response = opensearch_client.post(
                "/opensearch/docs/_doc", content=document, headers={"Content-Type": JSON_TYPE}
            )

        assert (response.status_code, response.json()) == (400, rejected)
        assert route.calls.last.request.content == document

    def test_an_opensearch_error_keeps_its_status_and_body(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        not_found: Final = {"error": {"type": "index_not_found_exception", "index": "prod-docs-v2"}, "status": 404}
        _act_as(monkeypatch, _opensearch_caller("read"))
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post(f"{DOCS_UPSTREAM}/_search").mock(return_value=httpx.Response(404, json=not_found))
            response = opensearch_client.post(
                "/opensearch/docs/_search", content=self.SEARCH_BODY, headers={"Content-Type": JSON_TYPE}
            )

        assert (response.status_code, response.json()) == (404, not_found)

    def test_missing_aws_credentials_are_a_401_before_anything_is_sent(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        for name in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"):
            empty_file: Path = tmp_path / name
            empty_file.write_text("")
            monkeypatch.setenv(name, str(empty_file))
        _act_as(monkeypatch, _opensearch_caller("read", index_name="no-credentials"))
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.route(host=OPENSEARCH_HOST).mock(return_value=httpx.Response(200, json={}))
            response = opensearch_client.post(
                "/opensearch/no-credentials/_search", content=self.SEARCH_BODY, headers={"Content-Type": JSON_TYPE}
            )

        assert (response.status_code, route.called) == (401, False)

    @pytest.mark.parametrize(
        "method, api, action",
        [
            ("GET", "_doc/1", "es:ESHttpGet"),
            ("HEAD", "_doc/1", "es:ESHttpHead"),
            ("PUT", "_doc/1", "es:ESHttpPut"),
            ("DELETE", "_doc/1", "es:ESHttpDelete"),
            ("POST", "_search", "es:ESHttpPost"),
        ],
    )
    def test_a_web_identity_session_allows_the_verb_sent_to_a_managed_domain(
        self, opensearch_client: TestClient, monkeypatch: pytest.MonkeyPatch, method: str, api: str, action: str
    ) -> None:
        from litellm.types.vector_stores import IndexCreateLiteLLMParams, LiteLLM_ManagedVectorStoreIndex
        from litellm.vector_stores.vector_store_registry import VectorStoreIndexRegistry, VectorStoreRegistry

        domain: Final = "search-docs-abc123.us-east-1.es.amazonaws.com"
        monkeypatch.setattr(
            litellm,
            "vector_store_index_registry",
            VectorStoreIndexRegistry(
                [
                    LiteLLM_ManagedVectorStoreIndex(
                        id="index-domain-docs",
                        index_name="docs",
                        litellm_params=IndexCreateLiteLLMParams(
                            vector_store_index="prod-docs-v2", vector_store_name="opensearch-domain"
                        ),
                    )
                ]
            ),
        )
        monkeypatch.setattr(
            litellm,
            "vector_store_registry",
            VectorStoreRegistry(
                [
                    {
                        "vector_store_id": "opensearch-domain",
                        "vector_store_name": "opensearch-domain",
                        "custom_llm_provider": "opensearch",
                        "litellm_params": {
                            "api_base": f"https://{domain}",
                            "aws_web_identity_token": "oidc/google/litellm",
                            "aws_role_name": "arn:aws:iam::123456789012:role/litellm-role",
                            "aws_session_name": f"opensearch-index-{method}",
                            "aws_region_name": "us-east-1",
                        },
                    }
                ]
            ),
        )
        sts: Final = MagicMock()
        sts.assume_role_with_web_identity.return_value = {
            "Credentials": {
                "AccessKeyId": "k",
                "SecretAccessKey": "s",
                "SessionToken": "t",
                "Expiration": datetime(2099, 1, 1, tzinfo=timezone.utc),
            },
            "PackedPolicySize": 0,
        }
        _act_as(monkeypatch, _opensearch_caller("read", "write"))
        with (
            patch("boto3.client", return_value=sts),
            patch("litellm.llms.bedrock.base_aws_llm.get_secret", return_value="oidc-jwt-token"),
            respx.mock(assert_all_called=True) as upstream,
        ):
            upstream.route(method=method, host=domain).mock(return_value=httpx.Response(200, json={}))
            response = opensearch_client.request(
                method, f"/opensearch/docs/{api}", content=b"{}", headers={"Content-Type": JSON_TYPE}
            )

        policy: Final = json.loads(sts.assume_role_with_web_identity.call_args.kwargs["Policy"])
        granted: Final = frozenset(action for statement in policy["Statement"] for action in statement["Action"])
        assert (response.status_code, action in granted) == (200, True)


def test_azure_ai_search_mapped_index_named_like_a_stream_is_relayed_as_a_plain_response(
    azure_ai_search_virtual_index_client: Callable[[UserAPIKeyAuth], TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.types.vector_stores import IndexCreateLiteLLMParams, LiteLLM_ManagedVectorStoreIndex
    from litellm.vector_stores.vector_store_registry import VectorStoreIndexRegistry

    client: Final = azure_ai_search_virtual_index_client(
        UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    )
    monkeypatch.setattr(
        litellm,
        "vector_store_index_registry",
        VectorStoreIndexRegistry(
            vector_store_indexes=[
                LiteLLM_ManagedVectorStoreIndex(
                    id="idx-1",
                    index_name="virtual-idx",
                    litellm_params=IndexCreateLiteLLMParams(
                        vector_store_index="downstream-docs", vector_store_name="search"
                    ),
                )
            ]
        ),
    )
    uploaded: Final = {"value": [{"key": "1", "status": True, "statusCode": 201}]}
    with respx.mock(assert_all_called=True) as upstream:
        upstream.route(host="svc.search.windows.net", path="/indexes/downstream-docs/docs/index").mock(
            return_value=httpx.Response(200, json=uploaded)
        )
        response: Final = client.post(
            "/azure_ai/indexes/virtual-idx/docs/index?api-version=2024-07-01",
            json={"value": [{"@search.action": "upload", "id": "1"}]},
        )

    assert response.status_code == 200, response.text
    assert response.json() == uploaded
    assert response.headers["content-length"] == str(len(response.content))
    assert (
        response.headers["x-litellm-model-api-base"]
        == "https://svc.search.windows.net/indexes/downstream-docs/docs/index"
    )
