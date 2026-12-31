"""
Unit tests for watsonx_proxy_route endpoint.

Tests the Watsonx pass-through endpoint that handles automatic IAM token management
and version parameter injection.
"""

import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException, Request, Response


import litellm
from litellm.exceptions import UnloadedCredentialError
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.router_api import ChangeSet
from litellm.types.router import Deployment
from litellm.types.utils import CredentialItem
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
    watsonx_proxy_route,
)


def _http_request(
    method: str, body: bytes = b"", content_type: str | None = None, query_string: bytes = b""
) -> Request:
    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    headers: Final = [(b"content-type", content_type.encode())] if content_type else []
    scope: Final = {
        "type": "http",
        "method": method,
        "path": "/watsonx/ml/v1/text/generation",
        "headers": headers,
        "query_string": query_string,
    }
    return Request(scope, receive)


def _json_request(body: dict[str, object]) -> Request:
    return _http_request("POST", json.dumps(body).encode(), "application/json")


def _multipart_request(fields: dict[str, str]) -> Request:
    encoded: Final = httpx.Request("POST", "http://testserver", data=fields, files={"file": ("input.txt", b"test_file")})
    return _http_request("POST", encoded.read(), encoded.headers["content-type"])


class TestWatsonxProxyRoute:
    """Tests for the Watsonx pass-through route."""

    @pytest.mark.asyncio
    async def test_watsonx_proxy_route_success_non_streaming(self):
        """Test successful non-streaming request through Watsonx proxy route."""
        # Setup mocks
        mock_request = _json_request({"stream": False, "input": "test"})
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = UserAPIKeyAuth()

        # Mock provider config
        mock_provider_config = MagicMock()
        mock_provider_config.get_complete_url.return_value = (
            "https://us-south.ml.cloud.ibm.com/ml/v1/text/generation",
            {},
        )
        mock_provider_config.validate_environment.return_value = {
            "Authorization": "Bearer test-iam-token"
        }

        # Mock endpoint function
        mock_endpoint_func = AsyncMock(
            return_value={"model_id": "ibm/granite-13b-chat-v2", "results": []}
        )

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_passthrough_config",
                return_value=mock_provider_config,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
                return_value=mock_endpoint_func,
            ) as mock_create_route,
        ):
            result = await watsonx_proxy_route(
                endpoint="ml/v1/text/generation",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify provider config was called correctly
            mock_provider_config.get_complete_url.assert_called_once()
            mock_provider_config.validate_environment.assert_called_once()

            # Verify create_pass_through_route was called with correct parameters
            mock_create_route.assert_called_once()
            call_args = mock_create_route.call_args[1]
            assert call_args["endpoint"] == "ml/v1/text/generation"
            assert (
                call_args["target"]
                == "https://us-south.ml.cloud.ibm.com/ml/v1/text/generation"
            )
            assert (
                call_args["custom_headers"]["Authorization"] == "Bearer test-iam-token"
            )
            assert call_args["is_streaming_request"] is False
            assert call_args["custom_llm_provider"] == "watsonx"
            assert (
                call_args["query_params"]["version"]
                == litellm.WATSONX_DEFAULT_API_VERSION
            )

            # Verify endpoint function was called
            mock_endpoint_func.assert_called_once_with(
                mock_request, mock_response, mock_user_api_key_dict
            )

            assert result == {"model_id": "ibm/granite-13b-chat-v2", "results": []}

    @pytest.mark.asyncio
    async def test_watsonx_proxy_route_success_streaming(self):
        """Test successful streaming request through Watsonx proxy route."""
        # Setup mocks
        mock_request = _json_request({"stream": True, "input": "test"})
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = UserAPIKeyAuth()

        # Mock provider config
        mock_provider_config = MagicMock()
        mock_provider_config.get_complete_url.return_value = (
            "https://us-south.ml.cloud.ibm.com/ml/v1/text/generation_stream",
            {},
        )
        mock_provider_config.validate_environment.return_value = {
            "Authorization": "Bearer test-iam-token"
        }

        # Mock endpoint function
        mock_endpoint_func = AsyncMock(return_value="streaming_response")

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_passthrough_config",
                return_value=mock_provider_config,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
                return_value=mock_endpoint_func,
            ) as mock_create_route,
        ):
            result = await watsonx_proxy_route(
                endpoint="ml/v1/text/generation_stream",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify create_pass_through_route was called with streaming enabled
            mock_create_route.assert_called_once()
            call_args = mock_create_route.call_args[1]
            assert call_args["is_streaming_request"] is True

            assert result == "streaming_response"

    @pytest.mark.asyncio
    async def test_watsonx_proxy_route_get_request(self):
        """Test GET request through Watsonx proxy route."""
        # Setup mocks
        mock_request = _http_request("GET", query_string=b"project_id=test-project")
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = UserAPIKeyAuth()

        # Mock provider config
        mock_provider_config = MagicMock()
        mock_provider_config.get_complete_url.return_value = (
            "https://us-south.ml.cloud.ibm.com/ml/v1/models",
            {},
        )
        mock_provider_config.validate_environment.return_value = {
            "Authorization": "Bearer test-iam-token"
        }

        # Mock endpoint function
        mock_endpoint_func = AsyncMock(return_value={"resources": []})

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_passthrough_config",
                return_value=mock_provider_config,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
                return_value=mock_endpoint_func,
            ) as mock_create_route,
        ):
            result = await watsonx_proxy_route(
                endpoint="ml/v1/models",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify is_streaming_request is False for GET requests
            mock_create_route.assert_called_once()
            call_args = mock_create_route.call_args[1]
            assert call_args["is_streaming_request"] is False

            assert result == {"resources": []}

    @pytest.mark.asyncio
    async def test_watsonx_proxy_route_multipart_form_data(self):
        """Test multipart/form-data request through Watsonx proxy route."""
        # Setup mocks
        mock_request = _multipart_request({"input": "test"})
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = UserAPIKeyAuth()

        # Mock provider config
        mock_provider_config = MagicMock()
        mock_provider_config.get_complete_url.return_value = (
            "https://us-south.ml.cloud.ibm.com/ml/v1/text/tokenization",
            {},
        )
        mock_provider_config.validate_environment.return_value = {
            "Authorization": "Bearer test-iam-token"
        }

        # Mock endpoint function
        mock_endpoint_func = AsyncMock(return_value={"token_count": 10})

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_passthrough_config",
                return_value=mock_provider_config,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
                return_value=mock_endpoint_func,
            ) as mock_create_route,
        ):
            result = await watsonx_proxy_route(
                endpoint="ml/v1/text/tokenization",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify is_streaming_request is False for non-streaming form data
            mock_create_route.assert_called_once()
            call_args = mock_create_route.call_args[1]
            assert call_args["is_streaming_request"] is False

            assert result == {"token_count": 10}

    @pytest.mark.asyncio
    async def test_watsonx_proxy_route_no_provider_config(self):
        """Test that HTTPException is raised when provider config is not found."""
        # Setup mocks
        mock_request = _json_request({"input": "test"})
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = UserAPIKeyAuth()

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_passthrough_config",
                return_value=None,
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await watsonx_proxy_route(
                    endpoint="ml/v1/text/generation",
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=mock_user_api_key_dict,
                )

            assert exc_info.value.status_code == 404
            assert exc_info.value.detail == "Watsonx passthrough config not found"

    @pytest.mark.asyncio
    async def test_watsonx_proxy_route_version_parameter_injection(self):
        """Test that version parameter is correctly injected into query params."""
        # Setup mocks
        mock_request = _json_request({"input": "test"})
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = UserAPIKeyAuth()

        # Mock provider config
        mock_provider_config = MagicMock()
        mock_provider_config.get_complete_url.return_value = (
            "https://us-south.ml.cloud.ibm.com/ml/v1/text/generation",
            {},
        )
        mock_provider_config.validate_environment.return_value = {
            "Authorization": "Bearer test-iam-token"
        }

        # Mock endpoint function
        mock_endpoint_func = AsyncMock(return_value={})

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_passthrough_config",
                return_value=mock_provider_config,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
                return_value=mock_endpoint_func,
            ) as mock_create_route,
        ):
            await watsonx_proxy_route(
                endpoint="ml/v1/text/generation",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify version parameter is injected
            mock_create_route.assert_called_once()
            call_args = mock_create_route.call_args[1]
            assert "query_params" in call_args
            assert "version" in call_args["query_params"]
            assert (
                call_args["query_params"]["version"]
                == litellm.WATSONX_DEFAULT_API_VERSION
            )

    @pytest.mark.asyncio
    async def test_watsonx_proxy_route_custom_headers_from_validate_environment(self):
        """Test that custom headers from validate_environment are passed through."""
        # Setup mocks
        mock_request = _json_request({"input": "test"})
        mock_response = MagicMock(spec=Response)
        mock_user_api_key_dict = UserAPIKeyAuth()

        # Mock provider config with custom headers
        mock_provider_config = MagicMock()
        mock_provider_config.get_complete_url.return_value = (
            "https://us-south.ml.cloud.ibm.com/ml/v1/text/generation",
            {},
        )
        mock_provider_config.validate_environment.return_value = {
            "Authorization": "Bearer test-iam-token",
            "X-Custom-Header": "custom-value",
        }

        # Mock endpoint function
        mock_endpoint_func = AsyncMock(return_value={})

        with (
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_passthrough_config",
                return_value=mock_provider_config,
            ),
            patch(
                "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
                return_value=mock_endpoint_func,
            ) as mock_create_route,
        ):
            await watsonx_proxy_route(
                endpoint="ml/v1/text/generation",
                request=mock_request,
                fastapi_response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify custom headers are passed through
            mock_create_route.assert_called_once()
            call_args = mock_create_route.call_args[1]
            assert "custom_headers" in call_args
            assert (
                call_args["custom_headers"]["Authorization"] == "Bearer test-iam-token"
            )
            assert call_args["custom_headers"]["X-Custom-Header"] == "custom-value"

    @pytest.mark.asyncio
    async def test_watsonx_proxy_route_different_endpoints(self):
        """Test various Watsonx endpoint paths."""
        endpoints = [
            "ml/v1/text/generation",
            "ml/v1/text/tokenization",
            "ml/v1/deployments/test-deployment/text/generation",
            "ml/v1/models",
        ]

        for endpoint_path in endpoints:
            # Setup mocks
            mock_request = _json_request({"input": "test"})
            mock_response = MagicMock(spec=Response)
            mock_user_api_key_dict = UserAPIKeyAuth()

            # Mock provider config
            mock_provider_config = MagicMock()
            mock_provider_config.get_complete_url.return_value = (
                f"https://us-south.ml.cloud.ibm.com/{endpoint_path}",
                {},
            )
            mock_provider_config.validate_environment.return_value = {
                "Authorization": "Bearer test-iam-token"
            }

            # Mock endpoint function
            mock_endpoint_func = AsyncMock(return_value={})

            with (
                patch(
                    "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_passthrough_config",
                    return_value=mock_provider_config,
                ),
                patch(
                    "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
                    return_value=mock_endpoint_func,
                ) as mock_create_route,
            ):
                await watsonx_proxy_route(
                    endpoint=endpoint_path,
                    request=mock_request,
                    fastapi_response=mock_response,
                    user_api_key_dict=mock_user_api_key_dict,
                )

                # Verify endpoint is passed correctly
                mock_create_route.assert_called_once()
                call_args = mock_create_route.call_args[1]
                assert call_args["endpoint"] == endpoint_path
                assert (
                    call_args["target"]
                    == f"https://us-south.ml.cloud.ibm.com/{endpoint_path}"
                )


_WATSONX_ENV = (
    "WATSONX_API_KEY",
    "WATSONX_APIKEY",
    "WX_API_KEY",
    "WATSONX_API_BASE",
    "WATSONX_URL",
    "WX_URL",
    "WML_URL",
    "WATSONX_TOKEN",
    "WATSONX_ZENAPIKEY",
)


def _watsonx_deployment(api_key: str, api_base: str, use_in_pass_through: bool) -> dict[str, object]:
    return {
        "model_name": "granite",
        "litellm_params": {
            "model": "watsonx/ibm/granite-3-8b-instruct",
            "api_key": api_key,
            "api_base": api_base,
            "project_id": "proj",
            "use_in_pass_through": use_in_pass_through,
        },
    }


def _iam_response(token: str) -> MagicMock:
    response = MagicMock()
    response.json.return_value = {"access_token": token, "expires_in": 3600}
    return response


async def _route_target_and_iam_apikey(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: litellm.Router,
    env: dict[str, str],
    body: dict[str, object] | None = None,
    caller: UserAPIKeyAuth | None = None,
    request: Request | None = None,
    endpoint: str = "ml/v1/text/generation",
    credentials: list[CredentialItem] | None = None,
) -> tuple[str, str, str | None]:
    from litellm.llms.watsonx.common_utils import iam_token_cache
    from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter

    for name in _WATSONX_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(litellm, "credential_list", credentials or [])
    iam_token_cache.flush_cache()
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.passthrough_endpoint_router",
        PassthroughEndpointRouter(llm_router_getter=lambda: llm_router),
    )
    endpoint_func: Final = AsyncMock(return_value={"results": []})
    with (
        patch.object(litellm.module_level_client, "post", return_value=_iam_response("iam-token-1")) as iam_post,
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.create_pass_through_route",
            return_value=endpoint_func,
        ) as create_route,
    ):
        await watsonx_proxy_route(
            endpoint=endpoint,
            request=request or _json_request(body or {"input": "hi", "project_id": "proj"}),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=caller or UserAPIKeyAuth(),
        )
    route_kwargs: Final = create_route.call_args.kwargs
    return (
        route_kwargs["target"],
        route_kwargs["custom_headers"]["Authorization"],
        iam_post.call_args.kwargs["data"]["apikey"] if iam_post.call_args else None,
    )


@pytest.mark.asyncio
async def test_watsonx_route_uses_the_use_in_pass_through_deployment_key_and_base(monkeypatch):
    llm_router = litellm.Router(
        model_list=[_watsonx_deployment("wx-deployment-key", "https://eu-de.ml.cloud.ibm.com", use_in_pass_through=True)]
    )

    target, authorization, iam_apikey = await _route_target_and_iam_apikey(monkeypatch, llm_router, env={})

    assert target == "https://eu-de.ml.cloud.ibm.com/ml/v1/text/generation"
    assert authorization == "Bearer iam-token-1"
    assert iam_apikey == "wx-deployment-key"


@pytest.mark.asyncio
async def test_watsonx_route_falls_back_to_env_when_no_deployment_is_flagged(monkeypatch):
    llm_router = litellm.Router(
        model_list=[_watsonx_deployment("wx-deployment-key", "https://eu-de.ml.cloud.ibm.com", use_in_pass_through=False)]
    )

    target, authorization, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch,
        llm_router,
        env={
            "WX_API_KEY": "wx-env-key",
            "WATSONX_API_KEY": "watsonx-env-key",
            "WATSONX_API_BASE": "https://us-south.ml.cloud.ibm.com",
        },
    )

    assert target == "https://us-south.ml.cloud.ibm.com/ml/v1/text/generation"
    assert authorization == "Bearer iam-token-1"
    assert iam_apikey == "wx-env-key"


_GRANITE = "ibm/granite-4-h-small"
_EU_DE = "https://eu-de.ml.cloud.ibm.com"
_US_SOUTH = "https://us-south.ml.cloud.ibm.com"
_JP_TOK = "https://jp-tok.ml.cloud.ibm.com"


def _flagged(
    model_name: str, api_base: str, api_key: str | None = None, team_id: str | None = None, **params: str
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": f"watsonx/{_GRANITE}",
            "api_base": api_base,
            "use_in_pass_through": True,
            **({"api_key": api_key} if api_key is not None else {}),
            **params,
        },
        "model_info": {"team_id": team_id} if team_id is not None else {},
    }


def _generation(**selector: str) -> dict[str, str]:
    return {"model_id": _GRANITE, "input": "hi", **selector}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("project_id", "expected_base", "expected_key"),
    [("project-a", _EU_DE, "key-a"), ("project-b", _US_SOUTH, "key-b")],
)
async def test_watsonx_route_sends_each_project_to_its_own_deployment(
    monkeypatch, project_id, expected_base, expected_key
):
    llm_router = litellm.Router(
        model_list=[
            _flagged("wx-project-a", _EU_DE, "key-a", project_id="project-a"),
            _flagged("wx-project-b", _US_SOUTH, "key-b", project_id="project-b"),
        ]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={}, body=_generation(project_id=project_id)
    )

    assert (target, iam_apikey) == (f"{expected_base}/ml/v1/text/generation", expected_key)


@pytest.mark.asyncio
async def test_watsonx_route_selects_by_the_project_in_a_get_query_string(monkeypatch):
    llm_router = litellm.Router(
        model_list=[
            _flagged("wx-project-a", _EU_DE, "key-a", project_id="project-a"),
            _flagged("wx-project-b", _US_SOUTH, "key-b", project_id="project-b"),
        ]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={}, request=_http_request("GET", query_string=b"project_id=project-b")
    )

    assert (target, iam_apikey) == (f"{_US_SOUTH}/ml/v1/text/generation", "key-b")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("space_id", "expected_base", "expected_key"),
    [("space-1", _EU_DE, "key-1"), ("space-2", _US_SOUTH, "key-2")],
)
async def test_watsonx_route_sends_each_space_to_its_own_deployment(monkeypatch, space_id, expected_base, expected_key):
    llm_router = litellm.Router(
        model_list=[
            _flagged("wx-space-1", _EU_DE, "key-1", space_id="space-1"),
            _flagged("wx-space-2", _US_SOUTH, "key-2", space_id="space-2"),
        ]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={}, body=_generation(space_id=space_id)
    )

    assert (target, iam_apikey) == (f"{expected_base}/ml/v1/text/generation", expected_key)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "named"),
    [
        pytest.param({"model_id": "ibm/other-model", "project_id": "project-a"}, "ibm/other-model", id="model-id"),
        pytest.param(
            {"model_id": f"{_GRANITE}-v2", "project_id": "project-a"}, f"{_GRANITE}-v2", id="model-id-extends-exact"
        ),
        pytest.param(_generation(project_id="project-c"), "project-c", id="project-id"),
        pytest.param(_generation(space_id="space-9"), "space-9", id="space-id"),
    ],
)
async def test_watsonx_route_refuses_a_request_no_flagged_deployment_matches(monkeypatch, body, named):
    llm_router = litellm.Router(
        model_list=[
            _flagged("wx-project-a", _EU_DE, "key-a", project_id="project-a"),
            _flagged("wx-space-1", _US_SOUTH, "key-1", space_id="space-1"),
        ]
    )

    with pytest.raises(ProxyException) as refused:
        await _route_target_and_iam_apikey(monkeypatch, llm_router, env={"WX_API_KEY": "env-key"}, body=body)

    assert (refused.value.code, refused.value.type, refused.value.param) == ("400", "bad_request_error", None)
    assert refused.value.message.startswith("No watsonx deployment with use_in_pass_through matches this request")
    assert named in refused.value.message


@pytest.mark.asyncio
async def test_watsonx_route_follows_deployments_added_and_removed_after_a_request(monkeypatch):
    llm_router: Final = litellm.Router(model_list=[_flagged("wx-project-a", _EU_DE, "key-a", project_id="project-a")])
    project_b: Final = _generation(project_id="project-b")

    with pytest.raises(ProxyException) as before_add:
        await _route_target_and_iam_apikey(monkeypatch, llm_router, env={}, body=project_b)
    project_b_deployment: Final = {
        **_flagged("wx-project-b", _US_SOUTH, "key-b", project_id="project-b"),
        "model_info": {"id": "wx-b"},
    }
    _ = llm_router.apply(ChangeSet(upsert=[Deployment(**project_b_deployment)]))
    target, _, iam_apikey = await _route_target_and_iam_apikey(monkeypatch, llm_router, env={}, body=project_b)
    _ = llm_router.apply(ChangeSet(delete=["wx-b"]))
    with pytest.raises(ProxyException) as after_delete:
        await _route_target_and_iam_apikey(monkeypatch, llm_router, env={}, body=project_b)

    assert (target, iam_apikey) == (f"{_US_SOUTH}/ml/v1/text/generation", "key-b")
    assert before_add.value.code == after_delete.value.code == "400"


@pytest.mark.asyncio
async def test_watsonx_route_follows_deployments_written_through_the_live_model_list(monkeypatch):
    llm_router: Final = litellm.Router(model_list=[_flagged("wx-project-a", _EU_DE, "key-a", project_id="project-a")])
    project_b: Final = _generation(project_id="project-b")

    with pytest.raises(ProxyException) as before_append:
        await _route_target_and_iam_apikey(monkeypatch, llm_router, env={}, body=project_b)
    llm_router.registry().all().append(
        {**_flagged("wx-project-b", _US_SOUTH, "key-b", project_id="project-b"), "model_info": {"id": "wx-b"}}
    )
    target, _, iam_apikey = await _route_target_and_iam_apikey(monkeypatch, llm_router, env={}, body=project_b)
    _ = llm_router.registry().all().pop()
    with pytest.raises(ProxyException) as after_pop:
        await _route_target_and_iam_apikey(monkeypatch, llm_router, env={}, body=project_b)

    assert (target, iam_apikey) == (f"{_US_SOUTH}/ml/v1/text/generation", "key-b")
    assert before_append.value.code == after_pop.value.code == "400"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("project_id", "expected_base", "expected_key"),
    [("project-a", _EU_DE, "key-a"), ("project-z", _US_SOUTH, "key-any")],
)
async def test_watsonx_route_prefers_the_project_deployment_over_an_unscoped_one(
    monkeypatch, project_id, expected_base, expected_key
):
    llm_router = litellm.Router(
        model_list=[
            _flagged("wx-any-project", _US_SOUTH, "key-any"),
            _flagged("wx-project-a", _EU_DE, "key-a", project_id="project-a"),
        ]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={}, body=_generation(project_id=project_id)
    )

    assert (target, iam_apikey) == (f"{expected_base}/ml/v1/text/generation", expected_key)


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", ["team-t", "team-other", None])
async def test_watsonx_route_falls_back_to_env_when_only_a_team_deployment_is_flagged(monkeypatch, team_id):
    llm_router = litellm.Router(
        model_list=[_flagged("wx-team", _JP_TOK, "key-team", project_id="project-a", team_id="team-t")]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch,
        llm_router,
        env={"WX_API_KEY": "env-key", "WATSONX_API_BASE": _US_SOUTH},
        body=_generation(project_id="project-a"),
        caller=UserAPIKeyAuth(team_id=team_id),
    )

    assert (target, iam_apikey) == (f"{_US_SOUTH}/ml/v1/text/generation", "env-key")


@pytest.mark.asyncio
async def test_watsonx_route_uses_the_env_key_for_a_flagged_deployment_without_one(monkeypatch):
    llm_router = litellm.Router(model_list=[_flagged("wx-project-a", _EU_DE, project_id="project-a")])

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch,
        llm_router,
        env={"WX_API_KEY": "env-key", "WATSONX_API_BASE": _US_SOUTH},
        body=_generation(project_id="project-a"),
    )

    assert (target, iam_apikey) == (f"{_EU_DE}/ml/v1/text/generation", "env-key")


@pytest.mark.asyncio
async def test_watsonx_route_skips_a_flagged_deployment_whose_provider_comes_from_its_api_base(monkeypatch):
    llm_router = litellm.Router(
        model_list=[
            {
                "model_name": "groq-by-base",
                "litellm_params": {
                    "model": "llama-3.3-70b",
                    "api_base": "https://api.groq.com/openai/v1",
                    "api_key": "key-groq",
                    "use_in_pass_through": True,
                },
            },
            _flagged("wx-project-a", _EU_DE, "key-a", project_id="project-a"),
        ]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={}, body=_generation(project_id="project-a")
    )

    assert (target, iam_apikey) == (f"{_EU_DE}/ml/v1/text/generation", "key-a")


@pytest.mark.asyncio
async def test_watsonx_route_serves_any_model_id_from_a_single_wildcard_deployment(monkeypatch):
    llm_router = litellm.Router(model_list=[_flagged("wx-any", _EU_DE, "key-any", model="watsonx/*")])

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={}, body={"model_id": "meta-llama/llama-3-3-70b-instruct", "input": "hi"}
    )

    assert (target, iam_apikey) == (f"{_EU_DE}/ml/v1/text/generation", "key-any")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "expected_base", "expected_key"),
    [
        pytest.param(_generation(), _US_SOUTH, "key-granite", id="exact-model-over-wildcard"),
        pytest.param({"model_id": "ibm/other-model", "input": "hi"}, _EU_DE, "key-any", id="wildcard-serves-other"),
        pytest.param(_generation(project_id="project-a"), _JP_TOK, "key-a-any", id="scope-before-model"),
    ],
)
async def test_watsonx_route_ranks_scope_first_then_an_exact_model_over_a_wildcard(
    monkeypatch, body, expected_base, expected_key
):
    llm_router = litellm.Router(
        model_list=[
            _flagged("wx-any", _EU_DE, "key-any", model="watsonx/*"),
            _flagged("wx-granite", _US_SOUTH, "key-granite"),
            _flagged("wx-project-a-any", _JP_TOK, "key-a-any", model="watsonx/*", project_id="project-a"),
        ]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(monkeypatch, llm_router, env={}, body=body)

    assert (target, iam_apikey) == (f"{expected_base}/ml/v1/text/generation", expected_key)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_list", "env"),
    [
        pytest.param([_flagged("wx-any", _EU_DE, "key-any", model="watsonx/*")], {}, id="flagged"),
        pytest.param([], {"WATSONX_API_KEY": "env-key", "WATSONX_API_BASE": _US_SOUTH}, id="env"),
    ],
)
@pytest.mark.parametrize(
    ("body", "query_string", "reason"),
    [
        pytest.param({"input": "hi", "model_id": 7}, b"", "model_id must be a non-empty string", id="non-string-model"),
        pytest.param(
            {"input": "hi", "model_id": "", "model": _GRANITE}, b"", "model_id must be a non-empty string", id="blank-model"
        ),
        pytest.param({"input": "hi", "project_id": 7}, b"", "project_id must be a non-empty string", id="non-string-project"),
        pytest.param({"input": "hi", "space_id": " "}, b"", "space_id must be a non-empty string", id="blank-space"),
        pytest.param(
            {"input": "hi", "base_model_id": ""}, b"", "base_model_id must be a non-empty string", id="blank-base-model"
        ),
        pytest.param(
            {"parameters": {"base_model": {"model_id": 7}}},
            b"",
            "parameters.base_model.model_id must be a non-empty string",
            id="non-string-tuning-base-model",
        ),
        pytest.param(
            {"prompt_tuning": {"base_model": {"model_id": " "}}},
            b"",
            "prompt_tuning.base_model.model_id must be a non-empty string",
            id="blank-prompt-tuning-base-model",
        ),
        pytest.param(
            {"base_model_id": _GRANITE},
            b"base_model_id=meta-llama%2Fllama-3-3-70b-instruct",
            "the query string and body send different values for base_model_id",
            id="query-and-body-base-model-disagree",
        ),
        pytest.param(
            {"input": "hi", "project_id": "project-a"},
            b"project_id=project-b",
            "the query string and body send different values for project_id",
            id="query-and-body-disagree",
        ),
        pytest.param(
            {"model_id": _GRANITE, "model": "meta-llama/llama-3-3-70b-instruct"},
            b"",
            f"the request names more than one model: {_GRANITE}, meta-llama/llama-3-3-70b-instruct",
            id="model-id-and-model-disagree",
        ),
        pytest.param(
            {"model_id": _GRANITE, "parameters": {"base_model": {"model_id": "meta-llama/llama-3-3-70b-instruct"}}},
            b"",
            "the request names more than one model",
            id="nested-model-disagrees",
        ),
        pytest.param(
            {"model_id": _GRANITE, "custom_body": {"model_id": "meta-llama/llama-3-3-70b-instruct", "input": "hi"}},
            b"",
            "custom_body and query_params are not supported here",
            id="custom-body-wrapper",
        ),
        pytest.param(
            {"model_id": _GRANITE, "input": "hi", "query_params": {"project_id": "project-b"}},
            b"",
            "custom_body and query_params are not supported here",
            id="query-params-wrapper",
        ),
        pytest.param(
            {"model_id": _GRANITE, "input": "hi"},
            b"query_params=1",
            "custom_body and query_params are not supported here",
            id="query-params-wrapper-in-query-string",
        ),
        pytest.param(
            {"model_id": _GRANITE, "input": "hi"},
            b"custom_body=x",
            "custom_body and query_params are not supported here",
            id="custom-body-wrapper-in-query-string",
        ),
    ],
)
async def test_watsonx_route_refuses_a_malformed_selector_whether_or_not_a_deployment_is_flagged(
    monkeypatch, model_list, env, body, query_string, reason
):
    request: Final = _http_request("POST", json.dumps(body).encode(), "application/json", query_string)

    with pytest.raises(ProxyException) as refused:
        await _route_target_and_iam_apikey(
            monkeypatch, litellm.Router(model_list=model_list), env=env, request=request
        )

    assert (refused.value.code, refused.value.type) == ("400", "bad_request_error")
    assert refused.value.message.startswith("Invalid watsonx pass-through request: ")
    assert reason in refused.value.message


@pytest.mark.asyncio
async def test_watsonx_route_selects_by_a_model_id_nested_in_the_body(monkeypatch):
    llm_router: Final = litellm.Router(
        model_list=[
            _flagged("wx-granite-a", _EU_DE, "key-granite", project_id="project-a"),
            _flagged(
                "wx-llama-a",
                _US_SOUTH,
                "key-llama",
                model="watsonx/meta-llama/llama-3-3-70b-instruct",
                project_id="project-a",
            ),
        ]
    )
    tuning_job: Final = {
        "name": "tune",
        "project_id": "project-a",
        "parameters": {"base_model": {"model_id": "meta-llama/llama-3-3-70b-instruct"}},
    }

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={}, body=tuning_job, endpoint="ml/v1/fine_tunings"
    )

    assert (target, iam_apikey) == (f"{_US_SOUTH}/ml/v1/fine_tunings", "key-llama")


@pytest.mark.asyncio
async def test_watsonx_route_selects_by_a_prompt_tuning_base_model(monkeypatch):
    llm_router: Final = litellm.Router(
        model_list=[
            _flagged("wx-granite-a", _EU_DE, "key-granite", project_id="project-a"),
            _flagged(
                "wx-llama-a",
                _US_SOUTH,
                "key-llama",
                model="watsonx/meta-llama/llama-3-3-70b-instruct",
                project_id="project-a",
            ),
        ]
    )
    training: Final = {
        "name": "tune",
        "project_id": "project-a",
        "prompt_tuning": {"base_model": {"model_id": "meta-llama/llama-3-3-70b-instruct"}},
    }

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={}, body=training, endpoint="ml/v1/trainings"
    )

    assert (target, iam_apikey) == (f"{_US_SOUTH}/ml/v1/trainings", "key-llama")


@pytest.mark.asyncio
async def test_watsonx_route_ignores_model_ids_inside_a_chat_tool_schema(monkeypatch):
    llm_router: Final = litellm.Router(model_list=[_flagged("wx-granite-a", _EU_DE, "key-granite", project_id="project-a")])
    chat: Final = {
        "model_id": _GRANITE,
        "project_id": "project-a",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "pick",
                    "parameters": {
                        "type": "object",
                        "properties": {"choice": {"type": "object", "default": {"model_id": "example"}}},
                    },
                },
            }
        ],
    }

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={}, body=chat, endpoint="ml/v1/text/chat"
    )

    assert (target, iam_apikey) == (f"{_EU_DE}/ml/v1/text/chat", "key-granite")


def _tag_filtering_key(tag: str) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(metadata={"tags": [tag]}, router_settings={"enable_tag_filtering": True})


@pytest.mark.asyncio
async def test_watsonx_route_sends_a_key_whose_tags_allow_the_deployment(monkeypatch):
    llm_router = litellm.Router(
        model_list=[_flagged("wx-project-a", _EU_DE, "key-a", project_id="project-a", tags=["team-a"])]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={}, body=_generation(project_id="project-a"), caller=_tag_filtering_key("team-a")
    )

    assert (target, iam_apikey) == (f"{_EU_DE}/ml/v1/text/generation", "key-a")


@pytest.mark.asyncio
async def test_watsonx_route_refuses_a_key_whose_tags_exclude_the_deployment(monkeypatch):
    llm_router = litellm.Router(
        model_list=[_flagged("wx-project-a", _EU_DE, "key-a", project_id="project-a", tags=["team-a"])]
    )

    with pytest.raises(ProxyException) as refused:
        await _route_target_and_iam_apikey(
            monkeypatch,
            llm_router,
            env={},
            body=_generation(project_id="project-a"),
            caller=_tag_filtering_key("team-b"),
        )

    assert refused.value.to_dict() == {
        "message": "This key's or team's tags do not allow the watsonx deployment wx-project-a",
        "type": "auth_error",
        "param": None,
        "code": "403",
    }


@pytest.mark.asyncio
async def test_watsonx_route_refuses_an_untagged_key_a_deployment_its_group_keeps_for_other_tags(monkeypatch):
    llm_router = litellm.Router(
        model_list=[
            _flagged("granite", _EU_DE, "key-premium", project_id="project-premium", tags=["premium"]),
            _flagged("granite", _US_SOUTH, "key-default", project_id="project-default", tags=["default"]),
        ]
    )

    with pytest.raises(ProxyException) as refused:
        await _route_target_and_iam_apikey(
            monkeypatch,
            llm_router,
            env={},
            body=_generation(project_id="project-premium"),
            caller=UserAPIKeyAuth(router_settings={"enable_tag_filtering": True}),
        )

    assert refused.value.code == "403"


@pytest.mark.asyncio
async def test_watsonx_route_judges_tags_only_within_the_selected_deployments_group(monkeypatch):
    llm_router = litellm.Router(
        model_list=[
            _flagged("wx-project-a", _EU_DE, "key-a", project_id="project-a"),
            _flagged("wx-any-project", _US_SOUTH, "key-any", tags=["default"]),
        ]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch,
        llm_router,
        env={},
        body=_generation(project_id="project-a"),
        caller=UserAPIKeyAuth(router_settings={"enable_tag_filtering": True}),
    )

    assert (target, iam_apikey) == (f"{_EU_DE}/ml/v1/text/generation", "key-a")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_project", "credential_project", "expected_base", "expected_key"),
    [
        pytest.param(None, "project-b", _US_SOUTH, "key-b", id="credential-scopes-the-deployment"),
        pytest.param("project-b", "project-x", _US_SOUTH, "key-b", id="deployment-value-beats-the-credential"),
    ],
)
async def test_watsonx_route_scopes_a_deployment_by_the_project_in_its_saved_credential(
    monkeypatch, deployment_project, credential_project, expected_base, expected_key
):
    project: dict[str, str] = {"project_id": deployment_project} if deployment_project else {}
    llm_router = litellm.Router(
        model_list=[
            _flagged("wx-any-project", _EU_DE, "key-any"),
            _flagged("wx-project-b", _US_SOUTH, litellm_credential_name="wx-b", **project),
        ]
    )
    credential = CredentialItem(
        credential_name="wx-b",
        credential_values={"api_key": "key-b", "project_id": credential_project},
        credential_info={},
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={}, body=_generation(project_id="project-b"), credentials=[credential]
    )

    assert (target, iam_apikey) == (f"{expected_base}/ml/v1/text/generation", expected_key)


@pytest.mark.asyncio
async def test_watsonx_route_serves_a_loaded_deployment_beside_one_whose_credential_is_not_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm_router: Final = litellm.Router(
        model_list=[
            _flagged("wx-any-project", _EU_DE, "key-any"),
            _flagged("wx-project-b", _US_SOUTH, litellm_credential_name="wx-b"),
        ]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch, llm_router, env={"WATSONX_API_KEY": "watsonx-env-key"}, body=_generation(project_id="project-b")
    )

    assert (target, iam_apikey) == (f"{_EU_DE}/ml/v1/text/generation", "key-any")


@pytest.mark.asyncio
async def test_watsonx_route_refuses_when_only_a_deployment_whose_credential_is_not_loaded_could_serve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm_router: Final = litellm.Router(
        model_list=[
            _flagged("wx-project-a", _EU_DE, "key-a", project_id="project-a"),
            _flagged("wx-project-b", _US_SOUTH, litellm_credential_name="wx-b"),
        ]
    )

    with pytest.raises(UnloadedCredentialError) as refusal:
        await _route_target_and_iam_apikey(
            monkeypatch,
            llm_router,
            env={"WATSONX_API_KEY": "watsonx-env-key"},
            body=_generation(project_id="project-b"),
        )

    assert "'wx-b'" in refusal.value.message


@pytest.mark.asyncio
async def test_watsonx_route_selects_by_the_model_form_field_of_a_multipart_request(monkeypatch):
    llm_router = litellm.Router(
        model_list=[
            _flagged("wx-granite", _EU_DE, "key-granite"),
            _flagged("wx-whisper", _US_SOUTH, "key-whisper", model="watsonx/whisper-large-v3-turbo"),
        ]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch,
        llm_router,
        env={},
        request=_multipart_request({"model": "whisper-large-v3-turbo", "project_id": "proj"}),
        endpoint="ml/v1/audio/transcriptions",
    )

    assert (target, iam_apikey) == (f"{_US_SOUTH}/ml/v1/audio/transcriptions", "key-whisper")


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{"input": "hi"}, _generation()], ids=["no-model-id", "path-over-model-id"])
@pytest.mark.parametrize(
    "endpoint",
    ["ml/v1/deployments/dep-b/text/generation", "ml/v4/deployments/dep-b/predictions", "ml/v4/deployments/dep-b"],
)
async def test_watsonx_route_selects_the_deployment_the_endpoint_path_names(monkeypatch, body, endpoint):
    llm_router = litellm.Router(
        model_list=[
            _flagged("wx-granite", _EU_DE, "key-granite"),
            _flagged("wx-dep-b", _US_SOUTH, "key-dep-b", model="watsonx/deployment/dep-b"),
        ]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch,
        llm_router,
        env={},
        body=body,
        endpoint=endpoint,
    )

    assert (target, iam_apikey) == (f"{_US_SOUTH}/{endpoint}", "key-dep-b")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    [
        "ml/v1/deployments/dep-a/../dep-b/text/generation",
        "ml/v1/text/generation/../../deployments/dep-b/text/generation",
        "ml/v1/deployments/./dep-b/text/generation",
        "ml/v1/deployments/dep-a/%2e%2e/dep-b/text/generation",
        "ml/v1//deployments/dep-b/text/generation",
        "ml/v1/deployments/dep-a%2f..%2fdep-b/text/generation",
        "ml/v1/deployments/dep-a/%252e%252e/dep-b/text/generation",
        f"ml/v1/deployments/dep-a/%{'25' * 9}2e%{'25' * 9}2e/dep-b/text/generation",
    ],
)
@pytest.mark.parametrize(
    ("model_list", "env"),
    [
        pytest.param(
            [
                _flagged("wx-dep-a", _EU_DE, "key-dep-a", model="watsonx/deployment/dep-a"),
                _flagged("wx-any", _US_SOUTH, "key-any", model="watsonx/*"),
            ],
            {},
            id="flagged",
        ),
        pytest.param([], {"WATSONX_API_KEY": "env-key", "WATSONX_API_BASE": _US_SOUTH}, id="env"),
    ],
)
async def test_watsonx_route_refuses_a_path_whose_dot_or_empty_segments_could_reach_another_deployment(
    monkeypatch, endpoint, model_list, env
):
    with pytest.raises(ProxyException) as refused:
        await _route_target_and_iam_apikey(
            monkeypatch, litellm.Router(model_list=model_list), env=env, body={"input": "hi"}, endpoint=endpoint
        )

    assert (refused.value.code, refused.value.type) == ("400", "bad_request_error")
    assert endpoint in refused.value.message


@pytest.mark.asyncio
async def test_watsonx_route_refuses_a_model_a_wildcard_deployment_matches_only_as_a_prefix(monkeypatch):
    llm_router = litellm.Router(
        model_list=[_flagged("wx-granite-8b", _EU_DE, "key-8b", model="watsonx/ibm/granite-*-8b")]
    )

    with pytest.raises(ProxyException) as refused:
        await _route_target_and_iam_apikey(
            monkeypatch, llm_router, env={}, body={"model_id": "ibm/granite-3-8b-instruct", "input": "hi"}
        )

    assert refused.value.code == "400"
    assert "model=ibm/granite-3-8b-instruct" in refused.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_auth", "credential_values", "expected_authorization"),
    [
        pytest.param({"token": "dep-token"}, {}, "Bearer dep-token", id="token"),
        pytest.param({"zen_api_key": "dep-zen"}, {}, "ZenApiKey dep-zen", id="zen-api-key"),
        pytest.param(
            {"litellm_credential_name": "wx-zen"}, {"zen_api_key": "cred-zen"}, "ZenApiKey cred-zen", id="credential"
        ),
    ],
)
async def test_watsonx_route_authenticates_with_the_deployments_token_or_zen_api_key(
    monkeypatch, deployment_auth, credential_values, expected_authorization
):
    llm_router = litellm.Router(model_list=[_flagged("wx-project-a", _EU_DE, project_id="project-a", **deployment_auth)])

    _, authorization, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch,
        llm_router,
        env={"WX_API_KEY": "env-key"},
        body=_generation(project_id="project-a"),
        credentials=[CredentialItem(credential_name="wx-zen", credential_values=credential_values, credential_info={})],
    )

    assert (authorization, iam_apikey) == (expected_authorization, None)


@pytest.mark.asyncio
async def test_watsonx_route_prefers_the_deployments_own_auth_over_its_saved_credential(monkeypatch):
    llm_router = litellm.Router(
        model_list=[
            _flagged("wx-project-a", _US_SOUTH, "dep-key", project_id="project-a", litellm_credential_name="wx-a")
        ]
    )

    target, _, iam_apikey = await _route_target_and_iam_apikey(
        monkeypatch,
        llm_router,
        env={},
        body=_generation(project_id="project-a"),
        credentials=[
            CredentialItem(
                credential_name="wx-a", credential_values={"api_key": "cred-key", "api_base": _EU_DE}, credential_info={}
            )
        ],
    )

    assert (target, iam_apikey) == (f"{_US_SOUTH}/ml/v1/text/generation", "dep-key")
