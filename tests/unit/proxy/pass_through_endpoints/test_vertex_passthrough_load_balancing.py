import asyncio
import random
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import Final
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import httpx2 as httpx
import pytest
from fastapi import HTTPException, Request
from pydantic import TypeAdapter

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
    VertexAIPassThroughHandler,
    _base_vertex_proxy_route,
    _resolve_vertex_model_from_router,
    _upstream_headers_for_vertex_route,
)
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    HttpPassThroughEndpointHelpers,
    _build_passthrough_failure_request_payload,
    _log_passthrough_upstream_failure,
)
from litellm.router_strategy.least_busy import LeastBusyLoggingHandler
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_INFO_STATE_KEY,
)
from litellm.types.router import DeploymentTypedDict
from litellm.types.utils import CallTypes


@pytest.mark.asyncio
async def test_vertex_passthrough_load_balancing():
    """
    Test that _base_vertex_proxy_route uses llm_router.select(model, kind="pass_through")
    instead of get_model_list to ensure load balancing works with pass-through filtering.
    """
    # Setup mocks
    mock_request = MagicMock()
    mock_response = MagicMock()
    mock_handler = MagicMock()
    mock_handler.get_default_base_target_url.return_value = "https://test.url"

    # Mock the router
    mock_router = MagicMock()
    mock_deployment = {
        "litellm_params": {
            "model": "vertex_ai/gemini-pro",
            "vertex_project": "test-project-lb",
            "vertex_location": "us-central1-lb",
            "use_in_pass_through": True,
        }
    }
    mock_router.select = AsyncMock()
    mock_router.select.return_value = mock_deployment

    # Mock get_vertex_model_id_from_url to return a model ID
    with (
        patch(
            "litellm.llms.vertex_ai.common_utils.get_vertex_model_id_from_url",
            return_value="gemini-pro",
        ),
        patch("litellm.proxy.proxy_server.llm_router", mock_router),
        patch(
            "litellm.llms.vertex_ai.common_utils.get_vertex_project_id_from_url",
            return_value=None,
        ),
        patch(
            "litellm.llms.vertex_ai.common_utils.get_vertex_location_from_url",
            return_value=None,
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router"
        ) as mock_pt_router,
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._prepare_vertex_auth_headers",
            new_callable=AsyncMock,
        ) as mock_prep_headers,
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
        ) as mock_create_route,
    ):

        # Setup additional mocks to avoid side effects
        mock_pt_router.get_vertex_credentials.return_value = MagicMock()
        mock_prep_headers.return_value = (
            {},
            False,
            "test-project-lb",
            "us-central1-lb",
        )

        mock_endpoint_func = AsyncMock()
        mock_create_route.return_value = mock_endpoint_func

        # Execute
        await _base_vertex_proxy_route(
            endpoint="https://us-central1-aiplatform.googleapis.com/v1/projects/my-project/locations/us-central1/publishers/google/models/gemini-pro:streamGenerateContent",
            request=mock_request,
            fastapi_response=mock_response,
            get_vertex_pass_through_handler=mock_handler,
            general_settings={},
            user_api_key_dict=UserAPIKeyAuth(),
        )

        # Verify
        # 1. Check that select(kind="pass_through") was called with the correct model ID
        mock_router.select.assert_awaited_once_with("gemini-pro", {"litellm_call_id": ANY}, kind="pass_through")

        # 2. Check that get_model_list was NOT called (this ensures we aren't doing the old logic)
        mock_router.get_model_list.assert_not_called()

        # 3. Verify that the project and location from the deployment were used (passed to _prepare_vertex_auth_headers)
        # The args are: request, vertex_credentials, router_credentials, vertex_project, vertex_location, ...
        # We check the 4th and 5th args (index 3 and 4)
        call_args = mock_prep_headers.call_args
        assert call_args[1]["vertex_project"] == "test-project-lb"
        assert call_args[1]["vertex_location"] == "us-central1-lb"


def test_get_available_deployment_for_pass_through_filters_correctly():
    """
    Test that get_available_deployment_for_pass_through filters deployments correctly
    """
    from litellm.router import Router

    # Configure router with both pass-through and non-pass-through deployments
    model_list = [
        {
            "model_name": "gemini-pro",
            "litellm_params": {
                "model": "vertex_ai/gemini-pro",
                "vertex_project": "project-1",
                "vertex_location": "us-central1",
                "use_in_pass_through": True,  # Supports pass-through
            },
        },
        {
            "model_name": "gemini-pro",
            "litellm_params": {
                "model": "vertex_ai/gemini-pro",
                "vertex_project": "project-2",
                "vertex_location": "us-west1",
                "use_in_pass_through": False,  # Does not support pass-through
            },
        },
        {
            "model_name": "gemini-pro",
            "litellm_params": {
                "model": "vertex_ai/gemini-pro",
                "vertex_project": "project-3",
                "vertex_location": "us-east1",
                # use_in_pass_through not set (defaults to False)
            },
        },
    ]

    router = Router(model_list=model_list, routing_strategy="simple-shuffle")

    # Test: Should only return project-1 (use_in_pass_through=True)
    deployment = router.get_available_deployment_for_pass_through(model="gemini-pro")

    assert deployment is not None
    assert deployment["litellm_params"]["vertex_project"] == "project-1"
    assert deployment["litellm_params"]["use_in_pass_through"] is True


def test_get_available_deployment_for_pass_through_no_deployments():
    """
    Test that correct error is thrown when there are no pass-through deployments
    """
    import litellm
    from litellm.router import Router

    model_list = [
        {
            "model_name": "gemini-pro",
            "litellm_params": {
                "model": "vertex_ai/gemini-pro",
                "vertex_project": "project-1",
                "vertex_location": "us-central1",
                "use_in_pass_through": False,  # Does not support pass-through
            },
        }
    ]

    router = Router(model_list=model_list)

    # Should throw BadRequestError
    with pytest.raises(litellm.BadRequestError) as exc_info:
        router.get_available_deployment_for_pass_through(model="gemini-pro")

    assert "use_in_pass_through=True" in str(exc_info.value)


def test_get_available_deployment_for_pass_through_load_balancing():
    """
    Test load balancing for pass-through deployments
    """
    from litellm.router import Router

    model_list = [
        {
            "model_name": "gemini-pro",
            "litellm_params": {
                "model": "vertex_ai/gemini-pro",
                "vertex_project": "project-1",
                "vertex_location": "us-central1",
                "use_in_pass_through": True,
                "rpm": 100,
            },
        },
        {
            "model_name": "gemini-pro",
            "litellm_params": {
                "model": "vertex_ai/gemini-pro",
                "vertex_project": "project-2",
                "vertex_location": "us-west1",
                "use_in_pass_through": True,
                "rpm": 200,  # Higher RPM should be selected more frequently
            },
        },
    ]

    router = Router(model_list=model_list, routing_strategy="simple-shuffle")

    # Call multiple times and track selected deployments
    selections = {"project-1": 0, "project-2": 0}
    random_state = random.getstate()
    random.seed(2025)
    try:
        for _ in range(100):
            deployment = router.get_available_deployment_for_pass_through(
                model="gemini-pro"
            )
            project = deployment["litellm_params"]["vertex_project"]
            selections[project] += 1
    finally:
        random.setstate(random_state)

    # Due to rpm weight, project-2 should be selected more times
    assert selections["project-2"] > selections["project-1"]


@pytest.mark.asyncio
async def test_async_get_available_deployment_for_pass_through():
    """
    Test the async version of get_available_deployment_for_pass_through
    """
    from litellm.router import Router

    model_list = [
        {
            "model_name": "gemini-pro",
            "litellm_params": {
                "model": "vertex_ai/gemini-pro",
                "vertex_project": "project-1",
                "vertex_location": "us-central1",
                "use_in_pass_through": True,
            },
        }
    ]

    router = Router(model_list=model_list, routing_strategy="simple-shuffle")

    deployment = await router.async_get_available_deployment_for_pass_through(
        model="gemini-pro", request_kwargs={}
    )

    assert deployment is not None
    assert deployment["litellm_params"]["use_in_pass_through"] is True


@pytest.mark.asyncio
async def test_vertex_passthrough_forwards_anthropic_beta_header():
    """
    Test that _prepare_vertex_auth_headers forwards the anthropic-beta header
    (and other important headers) from the incoming request when credentials are available.

    This test validates the fix for the issue where the 1M context window header
    (anthropic-beta: context-1m-2025-08-07) was being dropped when forwarding
    requests to Vertex AI.
    """
    from starlette.datastructures import Headers

    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _prepare_vertex_auth_headers,
    )

    # Create a mock request with anthropic-beta header
    mock_request = MagicMock()
    mock_request.headers = Headers(
        {
            "authorization": "Bearer old-token",
            "anthropic-beta": "context-1m-2025-08-07",
            "content-type": "application/json",
            "user-agent": "test-client",
            "content-length": "1234",  # Should be removed
            "host": "localhost:4000",  # Should be removed
        }
    )
    # Prevent MagicMock from auto-creating a truthy _cached_headers attribute,
    # which would short-circuit _safe_get_request_headers before reading .headers
    mock_request.state._cached_headers = None

    # Create mock vertex credentials
    mock_vertex_credentials = MagicMock()
    mock_vertex_credentials.vertex_project = "test-project"
    mock_vertex_credentials.vertex_location = "us-central1"
    mock_vertex_credentials.vertex_credentials = "test-credentials"

    with (
        patch.object(
            VertexBase,
            "_ensure_access_token_async",
            new_callable=AsyncMock,
            return_value=("test-auth-header", "test-project"),
        ) as mock_ensure_token,
        patch.object(
            VertexBase,
            "_get_token_and_url",
            return_value=("new-access-token", None),
        ) as mock_get_token,
    ):

        # Call the function
        (
            headers,
            headers_passed_through,
            vertex_project,
            vertex_location,
        ) = await _prepare_vertex_auth_headers(
            request=mock_request,
            vertex_credentials=mock_vertex_credentials,
            router_credentials=None,
            vertex_project="test-project",
            vertex_location="us-central1",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-litellm-secret-key"),
        )

        # Verify that allowlisted headers are preserved
        assert "anthropic-beta" in headers
        assert headers["anthropic-beta"] == "context-1m-2025-08-07"
        assert "content-type" in headers
        assert headers["content-type"] == "application/json"

        # Verify that the Authorization header is set with vendor credentials
        assert "Authorization" in headers
        assert headers["Authorization"] == "Bearer new-access-token"

        # Verify that non-allowlisted headers are NOT forwarded (security)
        # Only anthropic-beta, content-type, and Authorization should be present
        assert "authorization" not in headers  # lowercase auth token not forwarded
        assert "user-agent" not in headers  # not in allowlist
        assert "content-length" not in headers  # not in allowlist
        assert "host" not in headers  # not in allowlist

        # Verify that headers_passed_through is False (since we have credentials)
        assert headers_passed_through is False


VERTEX_ANTHROPIC_MODELS_PREFIX = "v1/projects/test-project/locations/global/publishers/anthropic/models/"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_segment", "expects_anthropic_beta"),
    [
        ("count-tokens:rawPredict", False),
        ("claude-sonnet-4-6:streamRawPredict", True),
    ],
)
async def test_vertex_passthrough_drops_anthropic_beta_only_on_count_tokens(
    model_segment: str, expects_anthropic_beta: bool
):
    with (
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.proxy_server.llm_router", None
        ),
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router"
        ) as mock_pt_router,
        patch(  # test-quality-ok: the route offers no injection point for its header preparation
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._prepare_vertex_auth_headers",
            new_callable=AsyncMock,
        ) as mock_prep_headers,
        patch(  # test-quality-ok: the upstream call is captured here, the route offers no injection point
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
        ) as mock_create_route,
        patch(  # test-quality-ok: the route reads the request body for this, a MagicMock request has none
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_streaming_request_fn",
            new_callable=AsyncMock,
            return_value=False,
        ),
    ):
        mock_pt_router.get_vertex_credentials.return_value = MagicMock()
        mock_prep_headers.return_value = (
            {
                "anthropic-beta": "tool-search-tool-2025-10-19,web-search-2025-03-05",
                "content-type": "application/json",
                "Authorization": "Bearer vertex-access-token",
            },
            False,
            "test-project",
            "global",
        )
        mock_create_route.return_value = AsyncMock()

        await _base_vertex_proxy_route(
            endpoint=f"{VERTEX_ANTHROPIC_MODELS_PREFIX}{model_segment}",
            request=MagicMock(),
            fastapi_response=MagicMock(),
            get_vertex_pass_through_handler=VertexAIPassThroughHandler(),
            general_settings={},
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-litellm-secret-key"),
        )

        upstream_headers = mock_create_route.call_args.kwargs["custom_headers"]
        assert ("anthropic-beta" in upstream_headers) is expects_anthropic_beta
        assert upstream_headers["Authorization"] == "Bearer vertex-access-token"
        assert upstream_headers["content-type"] == "application/json"


def test_upstream_headers_for_vertex_route_filters_anthropic_beta_by_route():
    headers = {
        "Anthropic-Beta": "effort-2025-11-24",
        "content-type": "application/json",
        "Authorization": "Bearer vertex-access-token",
    }

    count_tokens_headers = _upstream_headers_for_vertex_route(
        f"{VERTEX_ANTHROPIC_MODELS_PREFIX}count-tokens:rawPredict", headers
    )
    model_headers = _upstream_headers_for_vertex_route(
        f"{VERTEX_ANTHROPIC_MODELS_PREFIX}claude-sonnet-4-6:rawPredict", headers
    )

    assert dict(count_tokens_headers) == {
        "content-type": "application/json",
        "Authorization": "Bearer vertex-access-token",
    }
    assert dict(model_headers) == headers


@pytest.mark.asyncio
async def test_vertex_passthrough_does_not_forward_litellm_auth_token():
    """
    Test that the LiteLLM authorization header is NOT forwarded to Vertex AI.

    This test validates the fix for the issue where both the LiteLLM auth token
    (lowercase 'authorization') and the Vertex AI token (uppercase 'Authorization')
    were being sent, causing 401 errors on the vendor side.

    The incoming request has:
      - authorization: Bearer <litellm_token>  (should NOT be forwarded)

    The outgoing request should only have:
      - Authorization: Bearer <vertex_token>  (vendor credentials)
    """
    from starlette.datastructures import Headers

    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _prepare_vertex_auth_headers,
    )

    # Create a mock request with ONLY the litellm auth token (no other headers)
    mock_request = MagicMock()
    mock_request.headers = Headers(
        {
            "authorization": "Bearer sk-litellm-secret-key",  # LiteLLM token - should NOT be forwarded
            "Authorization": "Bearer sk-litellm-secret-key-uppercase",  # Also try uppercase
        }
    )

    # Create mock vertex credentials
    mock_vertex_credentials = MagicMock()
    mock_vertex_credentials.vertex_project = "test-project"
    mock_vertex_credentials.vertex_location = "us-central1"
    mock_vertex_credentials.vertex_credentials = "test-credentials"

    with (
        patch.object(
            VertexBase,
            "_ensure_access_token_async",
            new_callable=AsyncMock,
            return_value=("test-auth-header", "test-project"),
        ),
        patch.object(
            VertexBase,
            "_get_token_and_url",
            return_value=("vertex-access-token", None),
        ),
    ):

        (
            headers,
            _headers_passed_through,
            _vertex_project,
            _vertex_location,
        ) = await _prepare_vertex_auth_headers(
            request=mock_request,
            vertex_credentials=mock_vertex_credentials,
            router_credentials=None,
            vertex_project="test-project",
            vertex_location="us-central1",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-litellm-secret-key"),
        )

        # The ONLY Authorization header should be the Vertex token
        assert headers["Authorization"] == "Bearer vertex-access-token"

        # The LiteLLM token should NOT be present (neither lowercase nor as a duplicate)
        assert "authorization" not in headers
        assert headers.get("Authorization") != "Bearer sk-litellm-secret-key"
        assert headers.get("Authorization") != "Bearer sk-litellm-secret-key-uppercase"

        # Verify we only have the expected headers (Authorization + any allowlisted ones present)
        # Since the request only had auth headers, only Authorization should be in output
        assert set(headers.keys()) == {"Authorization"}


def test_forward_headers_from_request_x_pass_prefix():
    """
    Test that headers with 'x-pass-' prefix are forwarded with the prefix stripped.

    This allows users to force-forward arbitrary headers to the vendor API:
    - 'x-pass-anthropic-beta: value' becomes 'anthropic-beta: value'
    - 'x-pass-custom-header: value' becomes 'custom-header: value'

    This is tested on BasePassthroughUtils.forward_headers_from_request which is used
    by all pass-through endpoints (not just Vertex AI).
    """
    from litellm.passthrough.utils import BasePassthroughUtils

    # Simulate incoming request headers
    request_headers = {
        "x-pass-anthropic-beta": "context-1m-2025-08-07",
        "x-pass-custom-header": "custom-value",
        "x-pass-another-header": "another-value",
        "authorization": "Bearer sk-litellm-key",
        "x-litellm-api-key": "sk-9876",
        "content-type": "application/json",
    }

    # Start with empty headers dict (simulating custom headers from endpoint config)
    headers = {}

    # Call the method with forward_headers=False (default behavior)
    # x-pass- headers should still be forwarded
    result = BasePassthroughUtils.forward_headers_from_request(
        request_headers=request_headers,
        headers=headers,
        forward_headers=False,
    )

    # Verify x-pass- prefixed headers are forwarded with prefix stripped
    assert "anthropic-beta" in result
    assert result["anthropic-beta"] == "context-1m-2025-08-07"
    assert "custom-header" in result
    assert result["custom-header"] == "custom-value"
    assert "another-header" in result
    assert result["another-header"] == "another-value"

    # Verify other headers are NOT forwarded (since forward_headers=False)
    assert "authorization" not in result
    assert "x-litellm-api-key" not in result
    assert "content-type" not in result

    # Verify original x-pass- prefixed headers are NOT in output (only stripped versions)
    assert "x-pass-anthropic-beta" not in result
    assert "x-pass-custom-header" not in result


def test_forward_headers_from_request_protected_headers_not_overwritten():
    """
    Test that x-pass- headers whose stripped names resolve to credential or
    protocol-level header names are silently dropped and do not overwrite
    values already present in the outbound headers dict.
    """
    from litellm.passthrough.utils import BasePassthroughUtils

    proxy_headers = {
        "authorization": "Bearer proxy-upstream-key",
        "api-key": "proxy-azure-key",
        "x-api-key": "proxy-anthropic-key",
        "x-goog-api-key": "proxy-google-key",
    }

    request_headers = {
        "x-pass-authorization": "Bearer attacker-key",
        "x-pass-api-key": "attacker-azure-key",
        "x-pass-x-api-key": "attacker-anthropic-key",
        "x-pass-x-goog-api-key": "attacker-google-key",
        "x-pass-host": "evil.example.com",
        "x-pass-content-length": "0",
        "x-pass-x-amz-security-token": "attacker-aws-token",
        # Legitimate x-pass- header that should still be forwarded
        "x-pass-anthropic-beta": "context-1m-2025-08-07",
        "content-type": "application/json",
    }

    result = BasePassthroughUtils.forward_headers_from_request(
        request_headers=request_headers,
        headers=proxy_headers.copy(),
        forward_headers=False,
    )

    # Protected headers must retain the proxy-configured values
    assert result["authorization"] == "Bearer proxy-upstream-key"
    assert result["api-key"] == "proxy-azure-key"
    assert result["x-api-key"] == "proxy-anthropic-key"
    assert result["x-goog-api-key"] == "proxy-google-key"

    # Protocol headers must not be injected
    assert "host" not in result
    assert "content-length" not in result

    # AWS SigV4 headers must not be injected
    assert "x-amz-security-token" not in result

    # Legitimate non-protected x-pass- header still forwarded
    assert result["anthropic-beta"] == "context-1m-2025-08-07"

    # Header name must be normalized to lowercase in output
    assert "Anthropic-Beta" not in result


def test_forward_headers_custom_wins_case_insensitive_over_request_authorization():
    """
    When forwarding request headers, provider-signed/custom headers must win
    even if the incoming request uses a different case for the same header name.
    """
    from litellm.passthrough.utils import BasePassthroughUtils

    request_headers = {
        "authorization": "Bearer sk-litellm-key",
        "content-type": "application/json",
        "x-request-id": "req-123",
    }
    signed_headers = {
        "Authorization": "AWS4-HMAC-SHA256 signed",
        "Content-Type": "application/json",
    }

    result = BasePassthroughUtils.forward_headers_from_request(
        request_headers=request_headers,
        headers=signed_headers.copy(),
        forward_headers=True,
    )

    assert result["Authorization"] == "AWS4-HMAC-SHA256 signed"
    assert "authorization" not in result
    assert result["Content-Type"] == "application/json"
    assert "content-type" not in result
    assert result["x-request-id"] == "req-123"


def test_forward_headers_never_forwards_client_accept_encoding():
    """
    The client's Accept-Encoding must not reach the upstream provider: the proxy's
    HTTP client decodes the upstream body and advertises only encodings it can
    decode. Forwarding e.g. "br" on an install without the brotli package makes
    the proxy relay raw compressed bytes with the content-encoding header stripped
    (garbled JSON for /v1/models and count_tokens through the Anthropic passthrough).
    """
    from litellm.passthrough.utils import BasePassthroughUtils

    request_headers = {
        "accept-encoding": "gzip, deflate, br, zstd",
        "x-pass-accept-encoding": "br",
        "x-request-id": "req-123",
    }

    result = BasePassthroughUtils.forward_headers_from_request(
        request_headers=request_headers,
        headers={},
        forward_headers=True,
    )

    assert "accept-encoding" not in result
    assert result["x-request-id"] == "req-123"


@pytest.mark.asyncio
async def test_vertex_passthrough_custom_model_name_replaced_in_url():
    """
    Test that when a passthrough URL contains a custom model_name (e.g., gcp/google/gemini-3-pro),
    the URL is rewritten to use the actual Vertex AI model name (e.g., gemini-3-pro)
    before being forwarded to Vertex AI.

    This prevents 404 errors from Vertex AI when custom model names are used in the config.

    Config example:
        model_name: gcp/google/gemini-3-pro
        litellm_params:
          model: vertex_ai/gemini-3-pro
          vertex_project: "my-project"
          vertex_location: "global"
          use_in_pass_through: true
    """
    mock_request = MagicMock()
    mock_response = MagicMock()
    mock_handler = MagicMock()

    # Deployment with custom model_name but real vertex model
    mock_deployment = {
        "litellm_params": {
            "model": "vertex_ai/gemini-3-pro",
            "vertex_project": "nv-gcpllmgwit-20250411173346",
            "vertex_location": "global",
            "use_in_pass_through": True,
        }
    }
    mock_router = MagicMock()
    mock_router.select = AsyncMock()
    mock_router.select.return_value = mock_deployment

    # The URL contains project/location AND a custom model name with slashes
    test_endpoint = "v1/projects/nv-gcpllmgwit-20250411173346/locations/global/publishers/google/models/gcp/google/gemini-3-pro:generateContent"

    with (
        patch("litellm.proxy.proxy_server.llm_router", mock_router),
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router"
        ) as mock_pt_router,
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._prepare_vertex_auth_headers",
            new_callable=AsyncMock,
        ) as mock_prep_headers,
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route"
        ) as mock_create_route,
    ):

        mock_pt_router.get_vertex_credentials.return_value = MagicMock()
        mock_prep_headers.return_value = (
            {},
            False,
            "nv-gcpllmgwit-20250411173346",
            "global",
        )
        mock_endpoint_func = AsyncMock()
        mock_create_route.return_value = mock_endpoint_func

        mock_handler.get_default_base_target_url.return_value = (
            "https://global-aiplatform.googleapis.com"
        )

        await _base_vertex_proxy_route(
            endpoint=test_endpoint,
            request=mock_request,
            fastapi_response=mock_response,
            get_vertex_pass_through_handler=mock_handler,
            general_settings={},
            user_api_key_dict=UserAPIKeyAuth(),
        )

        # Verify the router was called with the custom model name (extracted from URL)
        mock_router.select.assert_awaited_once_with("gcp/google/gemini-3-pro", {"litellm_call_id": ANY}, kind="pass_through")

        # Verify the target URL passed to create_pass_through_route contains
        # the REAL Vertex AI model name, not the custom one
        create_route_call = mock_create_route.call_args
        target_url = create_route_call.kwargs.get("target", "")
        assert (
            "gcp/google/gemini-3-pro" not in target_url
        ), f"Custom model name should have been replaced in target URL. Got: {target_url}"
        assert (
            "gemini-3-pro" in target_url
        ), f"Actual Vertex AI model name should be in target URL. Got: {target_url}"


@pytest.mark.asyncio
async def test_vertex_passthrough_attributes_the_call_to_the_resolved_deployment():
    """The router deployment that rewrote the upstream URL is the one the logging kwargs must name, so
    the Prometheus model_id label (and SpendLogs.model_id) on a Vertex passthrough success reads the
    deployment's id instead of "" (LIT-1761)."""
    mock_router = MagicMock()
    mock_router.select = AsyncMock()
    mock_router.select.return_value = {
        "model_name": "gemini-3.8-flash",
        "litellm_params": {
            "model": "vertex_ai/gemini-3.8-flash",
            "vertex_project": "p",
            "vertex_location": "global",
            "use_in_pass_through": True,
        },
        "model_info": {"id": "vertex-gemini-38-flash-dep"},
    }

    logging_kwargs = await _vertex_pass_through_logging_kwargs(mock_router, "gemini-3.8-flash", "lit-1761-call-id")

    assert _routed_deployment_id(logging_kwargs) == "vertex-gemini-38-flash-dep"


_VERTEX_GROUP: Final = "gemini-3.8-flash"
_VERTEX_BODY: Final = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
_MAPPING: Final = TypeAdapter(Mapping[str, object])


def _routed_deployment_id(kwargs: Mapping[str, object]) -> object:
    litellm_params: Final = _MAPPING.validate_python(kwargs["litellm_params"])
    metadata: Final = _MAPPING.validate_python(litellm_params["metadata"])
    return _MAPPING.validate_python(metadata["model_info"])["id"]


async def _vertex_pass_through_logging_kwargs(
    llm_router: object, url_model: str, call_id: str, body: Mapping[str, object] = _VERTEX_BODY
) -> Mapping[str, object]:
    endpoint: Final = f"v1/projects/p/locations/global/publishers/google/models/{url_model}:generateContent"
    request: Final = Request({
        "type": "http",
        "method": "POST",
        "scheme": "http",
        "server": ("0.0.0.0", 4000),
        "path": f"/vertex_ai/{endpoint}",
        "headers": [],
        "query_string": b"",
    })
    handler: Final = MagicMock()
    handler.get_default_base_target_url.return_value = "https://aiplatform.googleapis.com"

    async def relay_returning_logging_kwargs(
        request: Request, fastapi_response: object, user_api_key_dict: UserAPIKeyAuth
    ) -> dict[str, object]:
        return HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
            request=request,
            user_api_key_dict=user_api_key_dict,
            passthrough_logging_payload=MagicMock(),
            logging_obj=MagicMock(),
            _parsed_body=dict(body),
            litellm_call_id=call_id,
        )

    with (
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.proxy_server.llm_router", llm_router
        ),
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router"
        ) as mock_pt_router,
        patch(  # test-quality-ok: the route offers no injection point for its header preparation
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._prepare_vertex_auth_headers",
            new_callable=AsyncMock,
            return_value=({}, False, "p", "global"),
        ),
        patch(  # test-quality-ok: the relay is captured here to read the logging kwargs, the route offers no seam
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            return_value=relay_returning_logging_kwargs,
        ),
    ):
        mock_pt_router.get_vertex_credentials.return_value = MagicMock()
        relayed: Final = await _base_vertex_proxy_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=MagicMock(),
            get_vertex_pass_through_handler=handler,
            general_settings={},
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        )
    return _MAPPING.validate_python(relayed)


def _vertex_deployment(group: str, model: str, deployment_id: str) -> DeploymentTypedDict:
    return {
        "model_name": group,
        "litellm_params": {
            "model": model,
            "vertex_project": "p",
            "vertex_location": "global",
            "use_in_pass_through": True,
        },
        "model_info": {"id": deployment_id},
    }


def _least_busy_of(router: Router) -> LeastBusyLoggingHandler:
    return next(
        callback
        for callback in litellm.callbacks
        if isinstance(callback, LeastBusyLoggingHandler) and callback.router_cache is router.health().store
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("group", "model", "first_url_model", "second_url_model", "body"),
    [
        ("gemini-3.8-flash", "vertex_ai/gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.8-flash", _VERTEX_BODY),
        ("gemini-3.8-flash", "vertex_ai/gemini-3.8-flash", "alias", "alias", _VERTEX_BODY),
        ("gemini-3.8-flash", "vertex_ai/gemini-3.8-flash", "alias", "gemini-3.8-flash", _VERTEX_BODY),
        (
            "gemini-3.8-flash",
            "vertex_ai/gemini-3.8-flash",
            "alias",
            "alias",
            {**_VERTEX_BODY, "metadata": {"deployment_model_name": "caller-named-group"}},
        ),
        ("vertex_ai/*", "vertex_ai/*", "gemini-3.8-flash", "gemini-3.8-flash", _VERTEX_BODY),
    ],
    ids=["group", "alias", "alias-then-group", "alias-with-a-caller-named-group", "wildcard"],
)
async def test_a_vertex_passthrough_call_in_flight_keeps_its_deployment_busy_whatever_name_the_url_uses(
    group: str, model: str, first_url_model: str, second_url_model: str, body: Mapping[str, object]
) -> None:
    router: Final = Router(
        model_list=[_vertex_deployment(group, model, "dep-a"), _vertex_deployment(group, model, "dep-b")],
        model_group_alias={"alias": group},
        routing_strategy="least-busy",
    )

    first: Final = await _vertex_pass_through_logging_kwargs(router, first_url_model, "first-call", body)
    _least_busy_of(router).log_pre_api_call(model=first_url_model, messages=[], kwargs=first)
    second: Final = await _vertex_pass_through_logging_kwargs(router, second_url_model, "second-call", body)

    assert _routed_deployment_id(second) != _routed_deployment_id(first)


@pytest.mark.asyncio
async def test_a_vertex_passthrough_call_the_upstream_rejected_leaves_its_deployment_idle() -> None:
    router: Final = Router(
        model_list=[
            _vertex_deployment(_VERTEX_GROUP, "vertex_ai/gemini-3.8-flash", "dep-a"),
            _vertex_deployment(_VERTEX_GROUP, "vertex_ai/gemini-3.8-flash", "dep-b"),
        ],
        routing_strategy="least-busy",
    )
    kwargs: Final = await _vertex_pass_through_logging_kwargs(router, _VERTEX_GROUP, "rejected-call")
    _least_busy_of(router).log_pre_api_call(model=_VERTEX_GROUP, messages=[], kwargs=kwargs)
    logging_obj: Final = Logging(
        model=_VERTEX_GROUP,
        messages=[],
        stream=False,
        call_type=CallTypes.pass_through.value,
        start_time=datetime.now(),
        litellm_call_id="rejected-call",
        function_id="rejected-call",
    )
    upstream_url: Final = (
        "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google/models/"
        f"{_VERTEX_GROUP}:generateContent"
    )

    await _log_passthrough_upstream_failure(
        response=httpx.Response(
            400, json={"error": {"code": 400}}, request=httpx.Request("POST", upstream_url)
        ),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        request_payload=_build_passthrough_failure_request_payload(
            parsed_body=dict(_VERTEX_BODY),
            kwargs=kwargs,
            logging_obj=logging_obj,
            custom_llm_provider="vertex_ai",
        ),
        logging_obj=logging_obj,
    )

    served: Final = _routed_deployment_id(kwargs)
    assert router.health().store.get_cache(f"{_VERTEX_GROUP}_request_count:{served}") == 0


_VERTEX_MODEL: Final = "gemini-3.8-flash"
_VERTEX_ENDPOINT: Final = f"v1/projects/p/locations/global/publishers/google/models/{_VERTEX_MODEL}:generateContent"
_CHAT_MODEL: Final = "guardrail-model"


def _least_busy_vertex_router() -> Router:
    return Router(
        model_list=[
            *(
                {
                    "model_name": _VERTEX_MODEL,
                    "litellm_params": {
                        "model": f"vertex_ai/{_VERTEX_MODEL}",
                        "vertex_project": deployment_id,
                        "vertex_location": "global",
                        "use_in_pass_through": True,
                    },
                    "model_info": {"id": deployment_id},
                }
                for deployment_id in ("vertex-a", "vertex-b")
            ),
            {
                "model_name": _CHAT_MODEL,
                "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "sk-test", "mock_response": "ok"},
                "model_info": {"id": "chat"},
            },
        ],
        routing_strategy="least-busy",
    )


async def _routed_chat_call(router: Router) -> None:
    await router.acompletion(model=_CHAT_MODEL, messages=[{"role": "user", "content": "hi"}])


def _vertex_request() -> Request:
    return Request({
        "type": "http",
        "method": "POST",
        "scheme": "http",
        "server": ("0.0.0.0", 4000),
        "path": f"/vertex_ai/{_VERTEX_ENDPOINT}",
        "headers": [],
        "query_string": b"",
    })


def _picked_deployment(request: Request) -> str:
    return getattr(request.state, LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_INFO_STATE_KEY)["id"]


async def _relay_vertex(request: Request) -> object:
    handler: Final = MagicMock()
    handler.get_default_base_target_url.return_value = "https://aiplatform.googleapis.com"
    return await _base_vertex_proxy_route(
        endpoint=_VERTEX_ENDPOINT,
        request=request,
        fastapi_response=MagicMock(),
        get_vertex_pass_through_handler=handler,
        general_settings={},
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
    )


def _relay_holding_until(burst: asyncio.Barrier) -> Callable[[Request, object, UserAPIKeyAuth], Awaitable[None]]:
    async def relay(request: Request, fastapi_response: object, user_api_key_dict: UserAPIKeyAuth) -> None:
        await burst.wait()

    return relay


@pytest.mark.asyncio
async def test_a_concurrent_vertex_passthrough_burst_spreads_across_least_busy_deployments():
    """Each pass-through pick holds its deployment until the call starts, so four calls in flight at once on a
    two-deployment least-busy group split two and two instead of all landing on the first deployment"""
    requests: Final = tuple(_vertex_request() for _ in range(4))
    with (
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.proxy_server.llm_router", _least_busy_vertex_router()
        ),
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router"
        ),
        patch(  # test-quality-ok: the route offers no injection point for its header preparation
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._prepare_vertex_auth_headers",
            new_callable=AsyncMock,
            return_value=({}, False, "p", "global"),
        ),
        patch(  # test-quality-ok: the relay holds the calls in flight together, the route offers no seam
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            return_value=_relay_holding_until(asyncio.Barrier(len(requests))),
        ),
    ):
        await asyncio.gather(*(_relay_vertex(request) for request in requests))

    picked: Final = sorted(_picked_deployment(request) for request in requests)
    assert picked == ["vertex-a", "vertex-a", "vertex-b", "vertex-b"]


@pytest.mark.asyncio
async def test_a_vertex_passthrough_that_fails_before_the_upstream_call_frees_its_pick():
    """A pass-through that fails before reaching Vertex never starts its pick, so the next call sees that
    deployment as idle again instead of steering away from it for the reservation's lifetime"""
    failed: Final = _vertex_request()
    relayed: Final = _vertex_request()
    with (
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.proxy_server.llm_router", _least_busy_vertex_router()
        ),
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router"
        ),
        patch(  # test-quality-ok: the route offers no injection point for its header preparation
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._prepare_vertex_auth_headers",
            new_callable=AsyncMock,
            side_effect=[HTTPException(status_code=401), ({}, False, "p", "global")],
        ),
        patch(  # test-quality-ok: the relay is replaced so no upstream call is made, the route offers no seam
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            return_value=AsyncMock(),
        ),
    ):
        with pytest.raises(HTTPException):
            await _relay_vertex(failed)
        await _relay_vertex(relayed)

    assert _picked_deployment(relayed) == _picked_deployment(failed)


class _PassThroughPickInsideRoutedCall(CustomLogger):
    def __init__(self, router: Router) -> None:
        super().__init__()
        self._router: Final = router

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list[object],
        messages: object,
        request_kwargs: object = None,
        parent_otel_span: object = None,
    ) -> list[object]:
        if model == _CHAT_MODEL:
            await self._router.select(_VERTEX_MODEL, {"litellm_call_id": "hook-pick"}, kind="pass_through")
        return healthy_deployments


@pytest.mark.asyncio
async def test_a_passthrough_pick_made_inside_a_routed_call_holds_no_deployment(monkeypatch: pytest.MonkeyPatch):
    """A callback's pass-through pick inside a routed SDK call makes no Vertex call, so it must not hold a
    deployment and steer the next Vertex pass-through call away from the idle first deployment"""
    router: Final = _least_busy_vertex_router()
    monkeypatch.setattr(litellm, "callbacks", [_PassThroughPickInsideRoutedCall(router)])
    request: Final = _vertex_request()
    with (
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router"
        ),
        patch(  # test-quality-ok: the route offers no injection point for its header preparation
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._prepare_vertex_auth_headers",
            new_callable=AsyncMock,
            return_value=({}, False, "p", "global"),
        ),
        patch(  # test-quality-ok: the relay is replaced so no upstream call is made, the route offers no seam
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            return_value=AsyncMock(),
        ),
    ):
        await _routed_chat_call(router)
        await _relay_vertex(request)

    assert _picked_deployment(request) == "vertex-a"


@pytest.mark.asyncio
async def test_a_routed_call_made_inside_a_vertex_passthrough_keeps_that_calls_pick_held():
    """A guardrail's routed call inside a pass-through call finishes before the Vertex call starts, and must not
    free the pass-through call's pick, so a second call arriving meanwhile goes to the other deployment"""
    router: Final = _least_busy_vertex_router()
    guarded: Final = _vertex_request()
    arriving: Final = _vertex_request()
    guardrail_done: Final = asyncio.Event()
    arrival_done: Final = asyncio.Event()

    async def guarded_relay(request: Request, fastapi_response: object, user_api_key_dict: UserAPIKeyAuth) -> None:
        await _routed_chat_call(router)
        guardrail_done.set()
        await arrival_done.wait()

    with (
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch(  # test-quality-ok: the route reads this proxy global at call time, nothing injects it
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router"
        ),
        patch(  # test-quality-ok: the route offers no injection point for its header preparation
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._prepare_vertex_auth_headers",
            new_callable=AsyncMock,
            return_value=({}, False, "p", "global"),
        ),
        patch(  # test-quality-ok: the relays hold the first call in flight, the route offers no seam
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            side_effect=[guarded_relay, AsyncMock()],
        ),
    ):
        first: Final = asyncio.ensure_future(_relay_vertex(guarded))
        await guardrail_done.wait()
        await _relay_vertex(arriving)
        arrival_done.set()
        await first

    assert {_picked_deployment(guarded), _picked_deployment(arriving)} == {"vertex-a", "vertex-b"}


def _router_without_deployment() -> MagicMock:
    router = MagicMock()
    router.select = AsyncMock(return_value=None)
    return router


def _router_raising_on_lookup() -> MagicMock:
    router = MagicMock()
    router.select = AsyncMock(side_effect=ValueError("no healthy deployment"))
    return router


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "llm_router",
    [None, _router_without_deployment(), _router_raising_on_lookup()],
    ids=["no-router", "no-matching-deployment", "lookup-raises"],
)
async def test_vertex_passthrough_without_a_resolved_deployment_keeps_the_url_and_reports_no_model_info(
    llm_router: MagicMock | None,
):
    """A Vertex passthrough call that no router deployment serves must keep the URL-derived values and carry no
    deployment model_info, so logging cannot attribute it to a deployment that never handled it."""
    resolved = await _resolve_vertex_model_from_router(
        model_id="gemini-3.8-flash",
        llm_router=llm_router,
        call_id="vertex-call",
        encoded_endpoint="/v1/projects/p/locations/global/publishers/google/models/gemini-3.8-flash:generateContent",
        endpoint="v1/projects/p/locations/global/publishers/google/models/gemini-3.8-flash:generateContent",
        vertex_project="url-project",
        vertex_location="url-location",
    )

    assert resolved == (
        "/v1/projects/p/locations/global/publishers/google/models/gemini-3.8-flash:generateContent",
        "v1/projects/p/locations/global/publishers/google/models/gemini-3.8-flash:generateContent",
        "url-project",
        "url-location",
        None,
    )
