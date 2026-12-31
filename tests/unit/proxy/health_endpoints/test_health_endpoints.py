import asyncio
import base64
import copy
import itertools
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
import contextlib
from contextlib import contextmanager
from datetime import datetime, timedelta
from importlib import import_module
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import responses
import respx
from fastapi import FastAPI, HTTPException, Response
from fastapi.testclient import TestClient
from prisma.errors import ClientNotConnectedError, HTTPClientClosedError, PrismaError

import litellm
import litellm.proxy.health_endpoints._health_endpoints as _health_endpoints_module
from litellm.integrations.dotprompt.dotprompt_manager import DotpromptManager
from litellm.litellm_core_utils.health_check_helpers import INTERACTIONS_HEALTH_CHECK_PROMPT, TEST_IMAGE_BASE64
from litellm.models.credentials import CredentialItem
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.deps.database import get_database
from litellm.proxy.health_endpoints._health_endpoints import (
    _db_health_readiness_check,
    _show_no_redis_warning,
    get_callback_identifier,
    health_license_endpoint,
    health_readiness,
    health_services_endpoint,
)
from litellm.proxy.health_endpoints._health_endpoints import (
    test_model_connection as health_test_model_connection,
)
from litellm.repositories.database import Database
from litellm.router import Router
from litellm.rust_bridge._rust import RustDatabaseFailure
from litellm.types.router import RouterModelGroupAliasItem
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem
from litellm.types.utils import CustomPricingLiteLLMParams, oauth_token_exchange_litellm_params
from litellm.types.workload_identity import (
    ANTHROPIC_WIF_KWARGS_KEYS,
    OPENAI_WIF_KWARGS_KEYS,
    WIF_SECRET_BEARING_KEYS,
)
from tests._master_key import MASTER_KEY

# Import shared proxy test helpers from conftest
from tests.unit.proxy.conftest import create_proxy_test_client


@pytest.mark.asyncio
async def test_db_health_cache_hit_returns_cached():
    """
    When cache is 'connected' and within the 15s TTL, return the cache
    without calling health_check.
    """
    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock()

    _health_endpoints_module.db_health_cache = {
        "status": "connected",
        "last_updated": datetime.now(),
    }

    result = await _db_health_readiness_check(_database(mock_prisma))

    assert result["status"] == "connected"
    mock_prisma.health_check.assert_not_called()


@pytest.mark.asyncio
async def test_db_health_cache_expired_calls_health_check():
    """
    When cache is 'connected' but older than 15s, call health_check
    to re-validate the connection.
    """
    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock()

    _health_endpoints_module.db_health_cache = {
        "status": "connected",
        "last_updated": datetime.now() - timedelta(seconds=20),
    }

    result = await _db_health_readiness_check(_database(mock_prisma))

    assert result["status"] == "connected"
    mock_prisma.health_check.assert_called_once()


@pytest.mark.asyncio
async def test_db_health_checks_when_no_result_is_cached() -> None:
    mock_prisma: Final = _connected_prisma()

    _health_endpoints_module.db_health_cache = {
        "status": "unknown",
        "last_updated": datetime.now(),
    }

    result = await _db_health_readiness_check(_database(mock_prisma))

    assert result["status"] == "connected"
    mock_prisma.health_check.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transport_error",
    [
        httpx.ConnectError("All connection attempts failed"),
        ClientNotConnectedError(),
        HTTPClientClosedError(),
        PrismaError("Can't reach database server"),
    ],
)
async def test_db_health_transport_error_never_raises(transport_error):
    """
    Regression test for the /health/readiness 503 loop bug.

    handle_db_exception() used to re-raise inside _db_health_readiness_check,
    turning any DB outage into a 503 "Service Unhealthy" response that never
    recovered. Transport errors (ClientNotConnectedError, httpx.ConnectError,
    etc.) must return {"status": "disconnected"} — never raise.
    """
    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock(side_effect=transport_error)
    mock_prisma.attempt_db_reconnect = AsyncMock(return_value=False)

    _health_endpoints_module.db_health_cache = {
        "status": "connected",
        "last_updated": datetime.now() - timedelta(seconds=20),
    }

    result = await _db_health_readiness_check(_database(mock_prisma))

    assert result["status"] == "disconnected"
    mock_prisma.attempt_db_reconnect.assert_called_once_with(
        reason="database_health_check",
        timeout_seconds=_health_endpoints_module.DB_READINESS_CHECK_TIMEOUT_SECONDS,
        lock_timeout_seconds=_health_endpoints_module.DB_READINESS_CHECK_TIMEOUT_SECONDS,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transport_error",
    [
        httpx.ConnectError("All connection attempts failed"),
        ClientNotConnectedError(),
        HTTPClientClosedError(),
    ],
)
async def test_db_health_transport_error_reconnect_succeeds(transport_error):
    """
    When health_check raises a transport error and attempt_db_reconnect
    succeeds, the second health_check passes and we return 'connected'.
    """
    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock(side_effect=[transport_error, None])
    mock_prisma.attempt_db_reconnect = AsyncMock(return_value=True)

    _health_endpoints_module.db_health_cache = {
        "status": "connected",
        "last_updated": datetime.now() - timedelta(seconds=20),
    }

    result = await _db_health_readiness_check(_database(mock_prisma))

    assert result["status"] == "connected"
    mock_prisma.attempt_db_reconnect.assert_called_once_with(
        reason="database_health_check",
        timeout_seconds=_health_endpoints_module.DB_READINESS_CHECK_TIMEOUT_SECONDS,
        lock_timeout_seconds=_health_endpoints_module.DB_READINESS_CHECK_TIMEOUT_SECONDS,
    )
    assert mock_prisma.health_check.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transport_error",
    [
        httpx.ConnectError("All connection attempts failed"),
        ClientNotConnectedError(),
        HTTPClientClosedError(),
    ],
)
async def test_db_health_transport_error_reconnect_fails(transport_error):
    """
    When health_check raises a transport error and attempt_db_reconnect also
    fails, return 'disconnected' without raising.
    """
    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock(side_effect=transport_error)
    mock_prisma.attempt_db_reconnect = AsyncMock(side_effect=RuntimeError("reconnect failed"))

    _health_endpoints_module.db_health_cache = {
        "status": "connected",
        "last_updated": datetime.now() - timedelta(seconds=20),
    }

    result = await _db_health_readiness_check(_database(mock_prisma))

    assert result["status"] == "disconnected"


@pytest.mark.asyncio
async def test_db_health_non_transport_error_returns_disconnected():
    """
    When health_check raises a non-transport error (e.g. data-layer error),
    is_database_transport_error returns False so reconnect is skipped.
    Returns 'disconnected' without raising and without calling attempt_db_reconnect.
    """
    non_transport_error = PrismaError("UniqueViolationError")
    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock(side_effect=non_transport_error)
    mock_prisma.attempt_db_reconnect = AsyncMock()

    _health_endpoints_module.db_health_cache = {
        "status": "connected",
        "last_updated": datetime.now() - timedelta(seconds=20),
    }

    result = await _db_health_readiness_check(_database(mock_prisma))

    assert result["status"] == "disconnected"
    mock_prisma.attempt_db_reconnect.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,error_message",
    [
        ("healthy", ""),
        ("unhealthy", "queue not reachable"),
    ],
)
async def test_health_services_endpoint_sqs(status, error_message):
    """
    Verify the /health/services SQS branch returns expected status and message
    based on SQSLogger.async_health_check().
    """
    with patch("litellm.integrations.sqs.SQSLogger") as MockSQSLogger:
        mock_instance = MagicMock()
        mock_instance.async_health_check = AsyncMock(return_value={"status": status, "error_message": error_message})
        MockSQSLogger.return_value = mock_instance

        result = await health_services_endpoint(service="sqs")

        assert result["status"] == status
        assert result["message"] == error_message
        mock_instance.async_health_check.assert_awaited_once()


@pytest.mark.asyncio
async def test_health_license_endpoint_with_active_license():
    license_data = {
        "expiration_date": "2099-01-01",
        "allowed_features": ["feature-a"],
        "max_users": 100,
        "max_teams": 5,
    }
    mock_license_check = SimpleNamespace(
        license_str="test-license",
        public_key=None,
        airgapped_license_data=license_data,
        verify_license_without_api_request=MagicMock(return_value=True),
    )

    with (
        patch(
            "litellm.proxy.proxy_server._license_check",
            mock_license_check,
        ),
        patch(
            "litellm.proxy.proxy_server.premium_user",
            True,
        ),
        patch(
            "litellm.proxy.proxy_server.premium_user_data",
            license_data,
        ),
    ):
        response = await health_license_endpoint(user_api_key_dict=MagicMock())

    assert response["has_license"] is True
    assert response["license_type"] == "enterprise"
    assert response["expiration_date"] == "2099-01-01"
    assert response["allowed_features"] == ["feature-a"]
    assert response["limits"] == {"max_users": 100, "max_teams": 5}


@pytest.mark.asyncio
async def test_health_license_endpoint_without_valid_license():
    mock_license_check = SimpleNamespace(
        license_str="invalid-key",
        public_key=None,
        airgapped_license_data=None,
        verify_license_without_api_request=MagicMock(return_value=False),
    )

    with (
        patch(
            "litellm.proxy.proxy_server._license_check",
            mock_license_check,
        ),
        patch(
            "litellm.proxy.proxy_server.premium_user",
            False,
        ),
        patch(
            "litellm.proxy.proxy_server.premium_user_data",
            None,
        ),
    ):
        response = await health_license_endpoint(user_api_key_dict=MagicMock())

    assert response["has_license"] is True
    assert response["license_type"] == "community"
    assert response["expiration_date"] is None
    assert response["allowed_features"] == []
    assert response["limits"] == {"max_users": None, "max_teams": None}


@pytest.mark.asyncio
async def test_test_model_connection_loads_config_from_router():
    """
    Test that /health/test_connection automatically loads model configuration
    (including resolved environment variables) from the router when model name is provided.
    """
    # Mock request
    mock_request = MagicMock()

    # Mock user_api_key_dict
    mock_user_api_key_dict = MagicMock()
    mock_user_api_key_dict.user_id = "test-user"
    mock_user_api_key_dict.token = "test-token"

    # Mock prisma_client
    mock_prisma_client = MagicMock()

    # Mock router with model configuration
    mock_router = MagicMock()
    mock_deployment = {
        "model_name": "gpt-4o",
        "litellm_params": {
            "model": "azure/gpt-4o",
            "api_key": "resolved-api-key-from-env",
            "api_base": "https://resolved-endpoint.openai.azure.com/",
            "api_version": "2024-10-21",
        },
        "model_info": {},
    }
    mock_router.registry.return_value.deployments.return_value = [mock_deployment]

    # Mock ModelManagementAuthChecks - patch at the source module since it's imported inside the function
    mock_can_user_make_model_call = AsyncMock()

    # Mock litellm.ahealth_check
    mock_health_check_result = {
        "status": "healthy",
        "response_time_ms": 100,
    }
    mock_ahealth_check = AsyncMock(return_value=mock_health_check_result)

    # Mock run_with_timeout
    mock_run_with_timeout = AsyncMock(return_value=mock_health_check_result)

    # Mock _update_litellm_params_for_health_check
    def mock_update_params(model_info, litellm_params, deployment_model: str | None = None):
        # Just return params with messages added
        params = litellm_params.copy()
        params["messages"] = [{"role": "user", "content": "test"}]
        return params

    # Mock _reject_os_environ_references
    def mock_reject_os_environ(params):
        return None

    with (
        patch(
            "litellm.proxy.proxy_server.prisma_client",
            mock_prisma_client,
        ),
        patch(
            "litellm.proxy.proxy_server.llm_router",
            mock_router,
        ),
        patch(
            "litellm.proxy.proxy_server.premium_user",
            False,
        ),
        patch(
            "litellm.proxy.management_endpoints.model_management_endpoints.ModelManagementAuthChecks.can_user_make_model_call",
            mock_can_user_make_model_call,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.litellm.ahealth_check",
            mock_ahealth_check,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.run_with_timeout",
            mock_run_with_timeout,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.update_litellm_params_for_health_check",
            mock_update_params,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints._reject_os_environ_references",
            mock_reject_os_environ,
        ),
    ):
        # Call the endpoint with only model name (no credentials)
        result = await health_test_model_connection(
            request=mock_request,
            mode="chat",
            litellm_params={"model": "gpt-4o"},
            model_info={},
            user_api_key_dict=mock_user_api_key_dict,
        )

        # Verify the registry was asked for the model name's deployments
        mock_router.registry.return_value.deployments.assert_called_once_with("gpt-4o")

        # Verify that run_with_timeout was called (which wraps ahealth_check)
        assert mock_run_with_timeout.called

        # Get the call args to verify merged params
        call_args = mock_run_with_timeout.call_args
        assert call_args is not None

        # The first arg should be the coroutine from ahealth_check
        # We need to check what was passed to ahealth_check
        ahealth_check_call_args = mock_ahealth_check.call_args
        assert ahealth_check_call_args is not None
        model_params = ahealth_check_call_args.kwargs.get("model_params", {})

        # Verify that config params were loaded and merged
        # Note: request params override config params, so model from request is used
        assert model_params.get("api_key") == "resolved-api-key-from-env"
        assert model_params.get("api_base") == "https://resolved-endpoint.openai.azure.com/"
        assert model_params.get("api_version") == "2024-10-21"
        assert model_params.get("model") == "gpt-4o"  # Request param overrides config param

        # Verify result
        assert result["status"] == "success"
        assert "result" in result


_DBX_BASE: Final = "https://workspace.example/serving-endpoints"
_PROBE_BASE: Final = "https://probe.example/serving-endpoints"
_DBX_CHAT_REPLY: Final = MappingProxyType(
    {
        "id": "probe",
        "object": "chat.completion",
        "created": 1,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
)
_DBX_PAIR: Final = MappingProxyType(
    {"databricks_client_id": "configured-id", "databricks_client_secret": "configured-secret"}
)


def _minted_token(request: object) -> tuple[int, dict[str, str], str]:
    pair: Final = base64.b64decode(getattr(request, "headers")["Authorization"].split(" ", 1)[1]).decode()
    return 200, {}, json.dumps({"access_token": f"token-for-{pair}", "expires_in": 3600})


async def _databricks_probe_traffic(
    configured: Mapping[str, str],
    stored: Mapping[str, str] | None,
    sent: Mapping[str, object],
    monkeypatch: pytest.MonkeyPatch,
    general_settings: Mapping[str, object] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Runs a real /health/test_connection probe and returns each Databricks request it sent, as host and the
    credential it carried: the client id and secret on a token request, the bearer token on a model call."""
    for name in ("DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET", "DATABRICKS_API_KEY", "DATABRICKS_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="dbx-stored", credential_values=dict(stored), credential_info={})]
        if stored
        else [],
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "dbx",
                "litellm_params": {"model": "databricks/dbrx-instruct", "api_base": _DBX_BASE, **configured},
            }
        ]
    )
    admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user")
    with (
        responses.RequestsMock(assert_all_requests_are_fired=False) as token_endpoints,
        respx.mock(assert_all_called=False) as model_endpoints,
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.llm_router", router),
        patch("litellm.proxy.proxy_server.premium_user", False),
        patch("litellm.proxy.proxy_server.general_settings", dict(general_settings or {})),
    ):
        for base in (_DBX_BASE, _PROBE_BASE):
            token_endpoints.add_callback(
                responses.POST, base.replace("/serving-endpoints", "/oidc/v1/token"), callback=_minted_token
            )
            model_endpoints.post(f"{base}/chat/completions").respond(json=dict(_DBX_CHAT_REPLY))
        await health_test_model_connection(
            request=MagicMock(),
            mode="chat",
            litellm_params={"model": "databricks/dbrx-instruct", **sent},
            model_info={},
            user_api_key_dict=admin,
        )
        tokens: Final = tuple(
            (
                httpx.URL(call.request.url).host,
                base64.b64decode(call.request.headers["Authorization"].split(" ", 1)[1]).decode(),
            )
            for call in token_endpoints.calls
        )
        model_calls: Final = tuple(
            (call.request.url.host, call.request.headers.get("Authorization", "")) for call in model_endpoints.calls
        )
    return (*tokens, *model_calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "stored"),
    [
        ({"api_key": "configured-pat"}, None),
        (dict(_DBX_PAIR), None),
        ({"litellm_credential_name": "dbx-stored"}, dict(_DBX_PAIR)),
        ({"litellm_credential_name": "dbx-stored"}, {"api_key": "configured-pat"}),
    ],
    ids=["pat", "pair", "stored-pair", "stored-pat"],
)
@pytest.mark.parametrize(
    ("sent", "traffic"),
    [
        (
            {"databricks_client_id": "probe-id", "databricks_client_secret": "probe-secret"},
            (
                ("workspace.example", "probe-id:probe-secret"),
                ("workspace.example", "Bearer token-for-probe-id:probe-secret"),
            ),
        ),
        ({"databricks_client_id": "probe-id"}, ()),
    ],
    ids=["probe-pair", "probe-half-pair"],
)
async def test_test_model_connection_probes_with_only_the_databricks_pair_it_sends(
    configured: dict[str, str],
    stored: dict[str, str] | None,
    sent: dict[str, str],
    traffic: tuple[tuple[str, str], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert await _databricks_probe_traffic(configured, stored, sent, monkeypatch) == traffic


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "stored"),
    [(dict(_DBX_PAIR), None), ({"litellm_credential_name": "dbx-stored"}, dict(_DBX_PAIR))],
    ids=["inline", "stored"],
)
async def test_test_model_connection_never_sends_a_configured_pair_to_a_probe_endpoint(
    configured: dict[str, str], stored: dict[str, str] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    traffic: Final = await _databricks_probe_traffic(
        configured,
        stored,
        {"api_base": _PROBE_BASE},
        monkeypatch,
        general_settings={"allow_client_side_credentials": True},
    )

    assert not [credential for _, credential in traffic if "configured" in credential]


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_client_side_credentials", [False, True])
@pytest.mark.parametrize("model", ["databricks/dbrx-instruct", "databricks/databricks-claude-sonnet-5-5"])
async def test_test_model_connection_never_loads_a_named_stored_pair_at_a_probe_endpoint(
    allow_client_side_credentials: bool, model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    traffic: Final = await _databricks_probe_traffic(
        {},
        dict(_DBX_PAIR),
        {"model": model, "litellm_credential_name": "dbx-stored", "api_base": _PROBE_BASE},
        monkeypatch,
        general_settings={"allow_client_side_credentials": allow_client_side_credentials},
    )

    assert not [credential for _, credential in traffic if "configured" in credential]


@pytest.mark.asyncio
async def test_test_model_connection_never_sends_a_stored_pair_from_a_prompt_model_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = (tmp_path / "brief.prompt").write_text("---\n---\nUser: ping\n")
    monkeypatch.setattr(litellm, "global_prompt_directory", str(tmp_path))
    traffic: Final = await _databricks_probe_traffic(
        {},
        dict(_DBX_PAIR),
        {
            "model": "dotprompt/databricks/dbrx-instruct",
            "prompt_id": "brief",
            "litellm_credential_name": "dbx-stored",
            "api_base": _PROBE_BASE,
        },
        monkeypatch,
    )

    assert not [credential for _, credential in traffic if "configured" in credential]


@pytest.mark.asyncio
async def test_test_model_connection_never_completes_a_probe_half_pair_from_a_named_stored_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    traffic: Final = await _databricks_probe_traffic(
        {},
        {**_DBX_PAIR, "api_base": _DBX_BASE},
        {"litellm_credential_name": "dbx-stored", "databricks_client_id": "probe-id"},
        monkeypatch,
    )

    assert traffic == ()


@pytest.mark.asyncio
async def test_test_model_connection_never_sends_a_stored_pair_from_a_prompt_id_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = (tmp_path / "brief.prompt").write_text("---\nmodel: databricks/dbrx-instruct\n---\nUser: ping\n")
    monkeypatch.setattr(litellm, "global_prompt_directory", str(tmp_path))
    monkeypatch.setattr(litellm, "callbacks", [DotpromptManager(prompt_directory=str(tmp_path))])
    traffic: Final = await _databricks_probe_traffic(
        {},
        dict(_DBX_PAIR),
        {
            "model": "openai/gpt-4o-mini",
            "prompt_id": "brief",
            "litellm_credential_name": "dbx-stored",
            "api_base": _PROBE_BASE,
        },
        monkeypatch,
    )

    assert not [credential for _, credential in traffic if "configured" in credential]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("named_model", "template_model"),
    [("dotprompt/openai/gpt-4o-mini", None), ("dotprompt/databricks/dbrx-instruct", "openai/gpt-4o-mini")],
    ids=["openai_prompt", "databricks_named_prompt_rendering_openai"],
)
async def test_test_model_connection_keeps_the_key_of_a_prompt_that_renders_to_another_provider(
    named_model: str, template_model: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_line: Final = f"model: {template_model}\n" if template_model else ""
    _ = (tmp_path / "brief.prompt").write_text(f"---\n{model_line}---\nUser: ping\n")
    monkeypatch.setattr(litellm, "global_prompt_directory", str(tmp_path))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("OPENAI_API_KEY", "proxy-env-openai-key")
    router: Final = Router(
        model_list=[
            {
                "model_name": "prompt-model",
                "litellm_params": {"model": named_model, "prompt_id": "brief", "api_key": "deployment-openai-key"},
            }
        ]
    )
    admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user")
    with (
        respx.mock(assert_all_called=False) as upstream,
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.llm_router", router),
        patch("litellm.proxy.proxy_server.premium_user", False),
        patch("litellm.proxy.proxy_server.general_settings", {}),
    ):
        openai: Final = upstream.post("https://api.openai.com/v1/chat/completions").respond(
            json={**_DBX_CHAT_REPLY, "model": "gpt-4o-mini"}
        )
        await health_test_model_connection(
            request=MagicMock(),
            mode="chat",
            litellm_params={"model": named_model, "databricks_client_id": "probe-id"},
            model_info={},
            user_api_key_dict=admin,
        )
        sent: Final = [call.request.headers["Authorization"] for call in openai.calls]

    assert sent == ["Bearer deployment-openai-key"]


@pytest.mark.asyncio
async def test_test_model_connection_probe_pair_replaces_a_named_stored_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    traffic: Final = await _databricks_probe_traffic(
        {},
        {"api_key": "configured-pat", "api_base": _DBX_BASE},
        {
            "litellm_credential_name": "dbx-stored",
            "databricks_client_id": "probe-id",
            "databricks_client_secret": "probe-secret",
        },
        monkeypatch,
    )

    assert traffic == (
        ("workspace.example", "probe-id:probe-secret"),
        ("workspace.example", "Bearer token-for-probe-id:probe-secret"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sent_pair",
    [
        {"databricks_client_id": "probe-id", "databricks_client_secret": "probe-secret"},
        {"databricks_client_id": "probe-id"},
    ],
    ids=["full_pair", "client_id_alone"],
)
@pytest.mark.parametrize(
    ("probe_model", "health_check"),
    [
        ("openai/gpt-4o-mini", {}),
        ("databricks/dbrx-instruct", {"health_check_model": "openai/gpt-4o-mini"}),
        ("databricks/dbrx-instruct", {"health_check_params": {"custom_llm_provider": "openai"}}),
    ],
    ids=["probe_model", "health_check_model", "health_check_params_provider"],
)
async def test_test_model_connection_keeps_the_configured_key_when_the_probe_switches_to_another_provider(
    sent_pair: Mapping[str, str],
    probe_model: str,
    health_check: Mapping[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("OPENAI_API_KEY", "proxy-env-openai-key")
    router: Final = Router(
        model_list=[
            {
                "model_name": "dbx",
                "litellm_params": {
                    "model": "databricks/dbrx-instruct",
                    "api_base": _DBX_BASE,
                    "api_key": "configured-pat",
                },
                "model_info": {"id": "dbx-pat", **health_check},
            }
        ]
    )
    admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user")
    with (
        respx.mock(assert_all_called=False) as upstream,
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.llm_router", router),
        patch("litellm.proxy.proxy_server.premium_user", False),
        patch("litellm.proxy.proxy_server.general_settings", {}),
    ):
        chat: Final = upstream.post(f"{_DBX_BASE}/chat/completions").respond(
            json={**_DBX_CHAT_REPLY, "model": "gpt-4o-mini"}
        )
        await health_test_model_connection(
            request=MagicMock(),
            mode="chat",
            litellm_params={"model": probe_model, **sent_pair},
            model_info={"id": "dbx-pat"},
            user_api_key_dict=admin,
        )
        sent: Final = [call.request.headers["Authorization"] for call in chat.calls]

    assert sent == ["Bearer configured-pat"]


@pytest.mark.asyncio
async def test_test_model_connection_keeps_the_configured_pair_under_a_blank_probe_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    traffic: Final = await _databricks_probe_traffic(
        dict(_DBX_PAIR), None, {"databricks_client_id": "", "databricks_client_secret": None}, monkeypatch
    )

    assert traffic == (
        ("workspace.example", "configured-id:configured-secret"),
        ("workspace.example", "Bearer token-for-configured-id:configured-secret"),
    )


@pytest.mark.asyncio
async def test_test_model_connection_uses_model_info_id_to_disambiguate_duplicate_model_names():
    """
    When two deployments share the same `model_name` (e.g. wildcard
    `openai/*`) but have different `api_base` values, clicking "Test
    Connection" on a specific row in the UI must probe THAT row's
    `api_base` — not whichever happens to be `deployments[0]`.

    The UI passes `model_info.id` to identify the deployment the user
    actually clicked on. The backend must use that id to look up the
    specific deployment rather than always grabbing the first match.

    Regression test for: silent fallback to deployments[0] when
    multiple deployments share a wildcard model_name.
    """
    from litellm.types.router import Deployment, LiteLLM_Params

    mock_request = MagicMock()
    mock_user_api_key_dict = MagicMock()
    mock_user_api_key_dict.user_id = "test-user"
    mock_user_api_key_dict.token = "test-token"

    mock_prisma_client = MagicMock()

    deployment_a = {
        "model_name": "openai/*",
        "litellm_params": {
            "model": "openai/*",
            "api_base": "https://deployment-A-base.invalid/v1",
            "api_key": "fake-key-A",
        },
        "model_info": {"id": "deployment-A-id"},
    }
    deployment_b = {
        "model_name": "openai/*",
        "litellm_params": {
            "model": "openai/*",
            "api_base": "https://deployment-B-base.invalid/v1",
            "api_key": "fake-key-B",
        },
        "model_info": {"id": "deployment-B-id"},
    }

    mock_router = MagicMock()
    mock_router.registry.return_value.deployments.return_value = [deployment_a, deployment_b]

    # Backend uses registry().deployment(id) for O(1) lookup by id.
    def _get_deployment_by_id(model_id):
        if model_id == "deployment-A-id":
            return Deployment(
                model_name="openai/*",
                litellm_params=LiteLLM_Params(**deployment_a["litellm_params"]),
                model_info=deployment_a["model_info"],
            )
        if model_id == "deployment-B-id":
            return Deployment(
                model_name="openai/*",
                litellm_params=LiteLLM_Params(**deployment_b["litellm_params"]),
                model_info=deployment_b["model_info"],
            )
        return None

    mock_router.registry.return_value.deployment.side_effect = _get_deployment_by_id

    mock_can_user_make_model_call = AsyncMock()

    mock_health_check_result = {"status": "healthy", "response_time_ms": 50}
    mock_ahealth_check = AsyncMock(return_value=mock_health_check_result)
    mock_run_with_timeout = AsyncMock(return_value=mock_health_check_result)

    def mock_update_params(model_info, litellm_params, deployment_model: str | None = None):
        params = litellm_params.copy()
        params["messages"] = [{"role": "user", "content": "test"}]
        return params

    def mock_reject_os_environ(params):
        return None

    with (
        patch(
            "litellm.proxy.proxy_server.prisma_client",
            mock_prisma_client,
        ),
        patch(
            "litellm.proxy.proxy_server.llm_router",
            mock_router,
        ),
        patch(
            "litellm.proxy.proxy_server.premium_user",
            False,
        ),
        patch(
            "litellm.proxy.management_endpoints.model_management_endpoints.ModelManagementAuthChecks.can_user_make_model_call",
            mock_can_user_make_model_call,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.litellm.ahealth_check",
            mock_ahealth_check,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.run_with_timeout",
            mock_run_with_timeout,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.update_litellm_params_for_health_check",
            mock_update_params,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints._reject_os_environ_references",
            mock_reject_os_environ,
        ),
    ):
        # Click "Test Connection" on deployment B (NOT the first one).
        # The UI sends only `model` + `model_info.id` — it does NOT
        # send `api_base`/`api_key`, so the backend must resolve them
        # from the right deployment.
        await health_test_model_connection(
            request=mock_request,
            mode="chat",
            litellm_params={"model": "openai/*"},
            model_info={"id": "deployment-B-id"},
            user_api_key_dict=mock_user_api_key_dict,
        )

        # The outbound health check must hit deployment B's api_base.
        ahealth_check_call_args = mock_ahealth_check.call_args
        assert ahealth_check_call_args is not None
        model_params = ahealth_check_call_args.kwargs.get("model_params", {})

        assert model_params.get("api_base") == ("https://deployment-B-base.invalid/v1"), (
            "Expected /health/test_connection to probe deployment B's "
            "api_base when model_info.id='deployment-B-id' was provided. "
            f"Got: {model_params.get('api_base')!r}. This means the "
            "backend silently fell back to deployments[0] (A) instead "
            "of disambiguating by model_info.id."
        )
        assert model_params.get("api_key") == "fake-key-B"


@pytest.mark.asyncio
async def test_test_model_connection_falls_back_to_deployments_zero_without_id():
    """
    Backwards-compat: when the request body does NOT include
    `model_info.id`, the legacy behavior of using `deployments[0]`
    is preserved (single-deployment case, or callers that haven't
    been updated to pass an id).
    """
    mock_request = MagicMock()
    mock_user_api_key_dict = MagicMock()
    mock_user_api_key_dict.user_id = "test-user"
    mock_user_api_key_dict.token = "test-token"

    mock_prisma_client = MagicMock()

    deployment_a = {
        "model_name": "openai/*",
        "litellm_params": {
            "model": "openai/*",
            "api_base": "https://deployment-A-base.invalid/v1",
            "api_key": "fake-key-A",
        },
        "model_info": {"id": "deployment-A-id"},
    }
    deployment_b = {
        "model_name": "openai/*",
        "litellm_params": {
            "model": "openai/*",
            "api_base": "https://deployment-B-base.invalid/v1",
            "api_key": "fake-key-B",
        },
        "model_info": {"id": "deployment-B-id"},
    }

    mock_router = MagicMock()
    mock_router.registry.return_value.deployments.return_value = [deployment_a, deployment_b]

    mock_can_user_make_model_call = AsyncMock()
    mock_health_check_result = {"status": "healthy"}
    mock_ahealth_check = AsyncMock(return_value=mock_health_check_result)
    mock_run_with_timeout = AsyncMock(return_value=mock_health_check_result)

    def mock_update_params(model_info, litellm_params, deployment_model: str | None = None):
        params = litellm_params.copy()
        params["messages"] = [{"role": "user", "content": "test"}]
        return params

    def mock_reject_os_environ(params):
        return None

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
        patch("litellm.proxy.proxy_server.llm_router", mock_router),
        patch("litellm.proxy.proxy_server.premium_user", False),
        patch(
            "litellm.proxy.management_endpoints.model_management_endpoints.ModelManagementAuthChecks.can_user_make_model_call",
            mock_can_user_make_model_call,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.litellm.ahealth_check",
            mock_ahealth_check,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.run_with_timeout",
            mock_run_with_timeout,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.update_litellm_params_for_health_check",
            mock_update_params,
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints._reject_os_environ_references",
            mock_reject_os_environ,
        ),
    ):
        await health_test_model_connection(
            request=mock_request,
            mode="chat",
            litellm_params={"model": "openai/*"},
            model_info={},  # no id provided
            user_api_key_dict=mock_user_api_key_dict,
        )

        # Without id, deployments[0] (A) should be used (legacy behavior).
        model_params = mock_ahealth_check.call_args.kwargs.get("model_params", {})
        assert model_params.get("api_base") == "https://deployment-A-base.invalid/v1"
        assert model_params.get("api_key") == "fake-key-A"


@contextmanager
def _test_connection_probe(
    deployment: Mapping[str, object],
) -> Iterator[AsyncMock]:
    from litellm.types.router import Deployment, LiteLLM_Params

    async def run_health_check(awaitable: Awaitable[object], _timeout: float) -> dict[str, str]:
        await awaitable
        return {"status": "healthy"}

    router: Final = MagicMock()
    router.registry.return_value.deployment.side_effect = lambda model_id: (
        Deployment(
            model_name=str(deployment["model_name"]),
            litellm_params=LiteLLM_Params(**deployment["litellm_params"]),  # pyright: ignore[reportArgumentType]  # test fixture dict
            model_info=deployment["model_info"],  # pyright: ignore[reportArgumentType]  # test fixture dict
        )
        if model_id == deployment["model_info"]["id"]  # pyright: ignore[reportIndexIssue]  # test fixture dict
        else None
    )
    ahealth_check: Final = AsyncMock(return_value={"status": "healthy"})
    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.llm_router", router),
        patch("litellm.proxy.proxy_server.premium_user", False),
        patch(
            "litellm.proxy.management_endpoints.model_management_endpoints.ModelManagementAuthChecks.can_user_make_model_call",
            AsyncMock(),
        ),
        patch("litellm.proxy.health_endpoints._health_endpoints.litellm.ahealth_check", ahealth_check),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.run_with_timeout",
            AsyncMock(side_effect=run_health_check),
        ),
    ):
        yield ahealth_check


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_api_key", "request_params"),
    [
        ("oidc/file/{token}", {"model": "mistral/devstral-latest"}),
        ("sk-stale", {"model": "mistral/devstral-latest", "api_key": "oidc/file/{token}"}),
    ],
    ids=["stored on the deployment", "typed into the probe by an admin"],
)
async def test_test_model_connection_sends_the_token_behind_an_admin_oidc_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deployment_api_key: str,
    request_params: Mapping[str, str],
) -> None:
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    token: Final = tmp_path / "token"
    token.write_text("mistral-sa-token")
    router: Final = Router(
        model_list=[
            {
                "model_name": "devstral",
                "litellm_params": {
                    "model": "mistral/devstral-latest",
                    "api_key": deployment_api_key.format(token=token),
                },
                "model_info": {"id": "devstral-id"},
            }
        ]
    )

    try:
        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.llm_router", router),
            patch("litellm.proxy.proxy_server.premium_user", False),
            respx.mock(assert_all_called=True) as upstream,
        ):
            upstream.post("https://api.mistral.ai/v1/chat/completions").respond(
                200,
                json={
                    "id": "chatcmpl-probe",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "devstral-latest",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )
            result: Final = await health_test_model_connection(
                request=MagicMock(),
                mode="chat",
                litellm_params={key: value.format(token=token) for key, value in request_params.items()},
                model_info={"id": "devstral-id"},
                user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, token="admin-token"),
            )
            sent: Final = upstream.calls.last.request.headers["Authorization"]
    finally:
        router.discard()

    assert result["status"] == "success"
    assert sent == "Bearer mistral-sa-token"


MANTLE_CLAUDE_DEPLOYMENT: Final = MappingProxyType(
    {
        "model_name": "claude-haiku-4-5",
        "litellm_params": {
            "model": "bedrock_mantle/anthropic.claude-haiku-4-5",
            "api_key": "fake-mantle-key",
            "aws_region_name": "us-east-2",
        },
        "model_info": {"id": "mantle-claude-id"},
    }
)


@pytest.mark.asyncio
async def test_test_model_connection_without_mode_probes_mantle_claude_over_messages():
    """
    The Admin UI model page sends the row's id and no mode. The probe must then resolve
    the mode the way /health does, so a Bedrock Mantle Claude deployment is checked over
    the Anthropic Messages API instead of chat completions, which Mantle rejects.
    """
    with _test_connection_probe(MANTLE_CLAUDE_DEPLOYMENT) as ahealth_check:
        result: Final = await health_test_model_connection(
            request=MagicMock(),
            mode=None,
            litellm_params={"model": "bedrock_mantle/anthropic.claude-haiku-4-5"},
            model_info={"id": "mantle-claude-id"},
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user", token="test-token"),
        )

    assert result["status"] == "success"
    assert ahealth_check.call_args.kwargs["mode"] == "anthropic_messages"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_params", "expected_mode"),
    [
        ({"model": "bedrock_mantle/anthropic.claude-haiku-4-5"}, "chat"),
        ({}, "chat"),
        ({"model": "bedrock_mantle/anthropic.claude-sonnet-4-5"}, "anthropic_messages"),
    ],
    ids=["stored_model", "no_model", "overridden_model"],
)
async def test_test_model_connection_stored_operator_mode_follows_the_stored_model(
    request_params: Mapping[str, str], expected_mode: str
):
    """
    A mode the operator stored on the deployment is the probe's mode when the request
    carries none, ahead of the provider-native rule, but only while the request probes
    the deployment's own model. A request that selects the deployment by id and swaps in
    another model resolves the mode from that model instead.
    """
    deployment: Final = MappingProxyType(
        {**MANTLE_CLAUDE_DEPLOYMENT, "model_info": {"id": "mantle-claude-id", "mode": "chat"}}
    )
    with _test_connection_probe(deployment) as ahealth_check:
        await health_test_model_connection(
            request=MagicMock(),
            mode=None,
            litellm_params=dict(request_params),
            model_info={"id": "mantle-claude-id"},
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user", token="test-token"),
        )

    assert ahealth_check.call_args.kwargs["mode"] == expected_mode


@pytest.mark.asyncio
async def test_test_model_connection_overridden_model_probe_params_follow_the_probed_model():
    """
    When the request selects a deployment by id and swaps in another model, the probe's
    params are shaped for that model, so the stored mode must not inject `max_tokens`
    into what is now an embedding probe (Mistral rejects it with a 422 extra_forbidden).
    """
    deployment: Final = MappingProxyType(
        {
            "model_name": "anthropic-claude-haiku-4-5",
            "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "fake-anthropic-key"},
            "model_info": {"id": "anthropic-messages-id", "mode": "anthropic_messages"},
        }
    )
    with _test_connection_probe(deployment) as ahealth_check:
        await health_test_model_connection(
            request=MagicMock(),
            mode=None,
            litellm_params={"model": "mistral/mistral-embed", "api_key": "fake-mistral-key"},
            model_info={"id": "anthropic-messages-id"},
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user", token="test-token"),
        )

    assert ahealth_check.call_args.kwargs["mode"] == "embedding"
    assert "max_tokens" not in ahealth_check.call_args.kwargs["model_params"]


@pytest.mark.asyncio
async def test_test_model_connection_probe_is_priced_by_the_deployment_not_the_request():
    deployment: Final = MappingProxyType(
        {
            "model_name": "priced-claude",
            "litellm_params": {
                "model": "anthropic/claude-haiku-4-5",
                "api_key": "fake-anthropic-key",
                "input_cost_per_token": 1e-6,
            },
            "model_info": {"id": "priced-claude-id"},
        }
    )
    with _test_connection_probe(deployment) as ahealth_check:
        result: Final = await health_test_model_connection(
            request=MagicMock(),
            mode="chat",
            litellm_params={
                "model": "anthropic/claude-haiku-4-5",
                "input_cost_per_token": 5.0,
                "output_cost_per_token": 5.0,
            },
            model_info={"id": "priced-claude-id"},
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user", token="test-token"),
        )

    probe_params: Final = ahealth_check.call_args.kwargs["model_params"]
    assert result["status"] == "success"
    assert probe_params["api_key"] == "fake-anthropic-key"
    assert probe_params["input_cost_per_token"] == 1e-6
    assert "output_cost_per_token" not in probe_params


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_params", "deployment_model_info"),
    [
        ({"model": "azure/my-audio-deployment"}, {"id": "audio-id", "base_model": "azure/gpt-audio-1.5"}),
        ({"model": "azure/my-audio-deployment", "base_model": "azure/gpt-audio-1.5"}, {"id": "audio-id"}),
    ],
    ids=["model_info.base_model", "litellm_params.base_model"],
)
@pytest.mark.parametrize(
    ("request_params", "expects_audio_probe"),
    [({}, True), ({"model": "azure/my-text-deployment"}, False)],
    ids=["own model", "swapped model"],
)
async def test_test_model_connection_stored_audio_base_model_follows_the_stored_model(
    deployment_params: Mapping[str, str],
    deployment_model_info: Mapping[str, str],
    request_params: Mapping[str, str],
    expects_audio_probe: bool,
):
    deployment: Final = MappingProxyType(
        {
            "model_name": "custom-name-audio",
            "litellm_params": {
                **deployment_params,
                "api_key": "fake-azure-key",
                "api_base": "https://x.openai.azure.com",
            },
            "model_info": deployment_model_info,
        }
    )
    with _test_connection_probe(deployment) as ahealth_check:
        await health_test_model_connection(
            request=MagicMock(),
            mode=None,
            litellm_params=dict(request_params),
            model_info={"id": "audio-id"},
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user", token="test-token"),
        )

    probe_params: Final = ahealth_check.call_args.kwargs["model_params"]
    assert ("modalities" in probe_params) is expects_audio_probe
    assert probe_params.get("base_model") == deployment_params.get("base_model")


@pytest.mark.asyncio
@pytest.mark.parametrize("params_mode", [123, ["chat"], {"mode": "chat"}, False], ids=["int", "list", "dict", "bool"])
async def test_test_model_connection_non_string_params_mode_is_a_bad_request(params_mode: object):
    with _test_connection_probe(MANTLE_CLAUDE_DEPLOYMENT) as ahealth_check:
        with pytest.raises(HTTPException) as exc_info:
            await health_test_model_connection(
                request=MagicMock(),
                mode=None,
                litellm_params={"model": "bedrock_mantle/anthropic.claude-haiku-4-5", "mode": params_mode},
                model_info={"id": "mantle-claude-id"},
                user_api_key_dict=UserAPIKeyAuth(user_id="test-user", token="test-token"),
            )

    assert exc_info.value.status_code == 400
    assert "litellm_params.mode must be a string" in exc_info.value.detail["error"]
    ahealth_check.assert_not_called()


@pytest.mark.asyncio
async def test_test_model_connection_string_params_mode_is_the_probe_mode():
    with _test_connection_probe(MANTLE_CLAUDE_DEPLOYMENT) as ahealth_check:
        await health_test_model_connection(
            request=MagicMock(),
            mode=None,
            litellm_params={"model": "bedrock_mantle/anthropic.claude-haiku-4-5", "mode": "chat"},
            model_info={"id": "mantle-claude-id"},
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user", token="test-token"),
        )

    assert ahealth_check.call_args.kwargs["mode"] == "chat"
    assert "mode" not in ahealth_check.call_args.kwargs["model_params"]


@pytest.mark.asyncio
async def test_test_model_connection_request_mode_wins_over_resolved_mode():
    with _test_connection_probe(MANTLE_CLAUDE_DEPLOYMENT) as ahealth_check:
        await health_test_model_connection(
            request=MagicMock(),
            mode="chat",
            litellm_params={"model": "bedrock_mantle/anthropic.claude-haiku-4-5"},
            model_info={"id": "mantle-claude-id"},
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user", token="test-token"),
        )

    assert ahealth_check.call_args.kwargs["mode"] == "chat"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("decisions", "evaluation"), ids=("decisions", "legacy-evaluation"))
async def test_test_model_connection_decision_modes_are_forwarded(mode: str):
    deployment: Final = MappingProxyType(
        {
            "model_name": "typesafe/jev-latest",
            "litellm_params": {"model": "typesafe/jev-latest", "api_key": "fake-typesafe-key"},
            "model_info": {"id": "typesafe-jev-id"},
        }
    )
    with _test_connection_probe(deployment) as ahealth_check:
        result: Final = await health_test_model_connection(
            request=MagicMock(),
            mode=mode,
            litellm_params={"model": "typesafe/jev-latest"},
            model_info={"id": "typesafe-jev-id"},
            user_api_key_dict=UserAPIKeyAuth(user_id="test-user", token="test-token"),
        )

    assert result["status"] == "success"
    assert ahealth_check.call_args.kwargs["mode"] == mode


@pytest.mark.asyncio
async def test_test_model_connection_uses_loaded_deployment_team_id():
    """
    /health/test_connection must authorize using the team_id of the
    deployment it actually loaded (by model_info.id), not the team_id
    supplied in the request body. Requesting team A's deployment while
    authenticated as an admin of team B must be denied.
    """
    from fastapi import HTTPException

    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.management_endpoints.model_management_endpoints import (
        ModelManagementAuthChecks,
    )
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

    mock_request = MagicMock()

    requester_team_id = "team-b"
    deployment_owner_team_id = "team-a"
    deployment_id = "team-a-deployment-id"

    requester_user_api_key_dict = UserAPIKeyAuth(
        token="requester-token",
        user_id="team-b-admin-user",
        team_id=requester_team_id,
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    mock_prisma_client = MagicMock()

    other_team_deployment = Deployment(
        model_name="team-a-model",
        litellm_params=LiteLLM_Params(
            model="openai/gpt-4o",
            api_base="https://team-a-api.invalid/v1",
            api_key="TEAM-A-API-KEY",
        ),
        model_info=ModelInfo(id=deployment_id, team_id=deployment_owner_team_id),
    )

    mock_router = MagicMock()
    mock_router.registry.return_value.deployment.return_value = other_team_deployment

    async def fake_find_unique(*, where):
        team_id = where["team_id"]
        if team_id == requester_team_id:
            return SimpleNamespace(
                model_dump=lambda: LiteLLM_TeamTable(
                    team_id=requester_team_id,
                    members_with_roles=[
                        {
                            "user_id": "team-b-admin-user",
                            "role": "admin",
                        }
                    ],
                ).model_dump()
            )
        if team_id == deployment_owner_team_id:
            return SimpleNamespace(
                model_dump=lambda: LiteLLM_TeamTable(
                    team_id=deployment_owner_team_id,
                    members_with_roles=[],
                ).model_dump()
            )
        return None

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
        patch("litellm.proxy.proxy_server.llm_router", mock_router),
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch.object(
            ModelManagementAuthChecks,
            "can_user_make_model_call",
            wraps=ModelManagementAuthChecks.can_user_make_model_call,
        ) as spy_auth_check,
        patch("litellm.proxy.management_endpoints.model_management_endpoints.TeamRepository") as MockTeamRepo,
    ):
        mock_team_repo_instance = MagicMock()
        mock_team_repo_instance.table.find_unique = AsyncMock(side_effect=fake_find_unique)
        MockTeamRepo.return_value = mock_team_repo_instance

        with pytest.raises(HTTPException) as exc_info:
            await health_test_model_connection(
                request=mock_request,
                mode="chat",
                litellm_params={
                    "model": "openai/gpt-4o",
                    "api_base": "https://swapped-base.invalid/v1",
                },
                model_info={
                    "id": deployment_id,
                    "team_id": requester_team_id,
                },
                user_api_key_dict=requester_user_api_key_dict,
            )

        assert exc_info.value.status_code == 403
        assert spy_auth_check.called
        passed_model_params = spy_auth_check.call_args.kwargs["model_params"]
        assert passed_model_params.model_info.team_id == deployment_owner_team_id, (
            "Auth check must run against the loaded deployment's team_id "
            f"({deployment_owner_team_id!r}); got "
            f"{passed_model_params.model_info.team_id!r}."
        )


@pytest.mark.asyncio
async def test_test_model_connection_uses_loaded_deployment_team_id_via_model_name_fallback():
    """
    Companion to the id-lookup case: when the caller provides only a model
    name (no `model_info.id`) and that name resolves via the router's
    `model_name` fallback to a deployment owned by a different team, the
    auth check must still run against the loaded deployment's `team_id`,
    not the caller-supplied one in the request body.
    """
    from fastapi import HTTPException

    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.management_endpoints.model_management_endpoints import (
        ModelManagementAuthChecks,
    )

    mock_request = MagicMock()

    requester_team_id = "team-b-2"
    deployment_owner_team_id = "team-a-2"

    requester_user_api_key_dict = UserAPIKeyAuth(
        token="requester-token-2",
        user_id="team-b-admin-user-2",
        team_id=requester_team_id,
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    mock_prisma_client = MagicMock()

    other_team_deployment_dict = {
        "model_name": "shared-model-name",
        "litellm_params": {
            "model": "openai/gpt-4o",
            "api_base": "https://team-a-api-2.invalid/v1",
            "api_key": "TEAM-A-API-KEY-2",
        },
        "model_info": {
            "id": "team-a-deployment-id-2",
            "team_id": deployment_owner_team_id,
        },
    }

    mock_router = MagicMock()
    mock_router.registry.return_value.deployments.return_value = [other_team_deployment_dict]

    async def fake_find_unique(*, where):
        return SimpleNamespace(
            model_dump=lambda: LiteLLM_TeamTable(
                team_id=where["team_id"],
                members_with_roles=(
                    [{"user_id": "team-b-admin-user-2", "role": "admin"}]
                    if where["team_id"] == requester_team_id
                    else []
                ),
            ).model_dump()
        )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
        patch("litellm.proxy.proxy_server.llm_router", mock_router),
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch.object(
            ModelManagementAuthChecks,
            "can_user_make_model_call",
            wraps=ModelManagementAuthChecks.can_user_make_model_call,
        ) as spy_auth_check,
        patch("litellm.proxy.management_endpoints.model_management_endpoints.TeamRepository") as MockTeamRepo,
    ):
        mock_team_repo_instance = MagicMock()
        mock_team_repo_instance.table.find_unique = AsyncMock(side_effect=fake_find_unique)
        MockTeamRepo.return_value = mock_team_repo_instance

        with pytest.raises(HTTPException) as exc_info:
            await health_test_model_connection(
                request=mock_request,
                mode="chat",
                litellm_params={
                    "model": "shared-model-name",
                    "api_base": "https://swapped-base-2.invalid/v1",
                },
                model_info={"team_id": requester_team_id},
                user_api_key_dict=requester_user_api_key_dict,
            )

        assert exc_info.value.status_code == 403

        passed_model_params = spy_auth_check.call_args.kwargs["model_params"]
        assert passed_model_params.model_info.team_id == deployment_owner_team_id


FEDERATED_DEPLOYMENT_ID = "federated-deployment-id"
FEDERATED_DEPLOYMENT_TEAM_ID = "team-owning-the-federated-deployment"


def _federated_deployment():
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

    return Deployment(
        model_name="claude-federated",
        litellm_params=LiteLLM_Params(
            model="anthropic/claude-sonnet-4-5",
            api_base="https://api.anthropic.com",
            anthropic_federation_rule_id="rule-abc",
            anthropic_organization_id="org-abc",
            anthropic_identity_source="oidc/env/PROXY_OIDC_TOKEN",
        ),
        model_info=ModelInfo(id=FEDERATED_DEPLOYMENT_ID, team_id=FEDERATED_DEPLOYMENT_TEAM_ID),
    )


async def _probe_federated_deployment_as_team_admin(litellm_params):
    """Run the Test Connection button against a federated deployment as an admin of its own team.

    ``allow_client_side_credentials`` is on, which is what lets a request-supplied api_base keep
    the configuration's credentials instead of dropping them, so the federation params are still
    on the deployment being probed when the request redirects it.
    """
    from litellm.proxy._types import LiteLLM_TeamTable

    mock_router = MagicMock()
    mock_router.registry.return_value.deployment.return_value = _federated_deployment()

    async def fake_find_unique(*, where):
        if where["team_id"] != FEDERATED_DEPLOYMENT_TEAM_ID:
            return None
        return SimpleNamespace(
            model_dump=lambda: LiteLLM_TeamTable(
                team_id=FEDERATED_DEPLOYMENT_TEAM_ID,
                members_with_roles=[{"user_id": "team-admin-user", "role": "admin"}],
            ).model_dump()
        )

    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(side_effect=fake_find_unique)
    mock_ahealth_check = AsyncMock(return_value={"status": "healthy"})

    with (
        patch.multiple(  # test-quality-ok: proxy module globals, no injection seam
            "litellm.proxy.proxy_server",
            prisma_client=mock_prisma_client,
            llm_router=mock_router,
            premium_user=True,
            general_settings={"allow_client_side_credentials": True},
        ),
        patch(  # test-quality-ok: the probe params handed to the health check are the assertion
            "litellm.proxy.health_endpoints._health_endpoints.litellm.ahealth_check",
            mock_ahealth_check,
        ),
    ):
        response = await health_test_model_connection(
            request=MagicMock(),
            mode="chat",
            litellm_params=litellm_params,
            model_info={"id": FEDERATED_DEPLOYMENT_ID},
            user_api_key_dict=UserAPIKeyAuth(
                token="requester-token",
                user_id="team-admin-user",
                team_id=FEDERATED_DEPLOYMENT_TEAM_ID,
                user_role=LitellmUserRoles.INTERNAL_USER,
            ),
        )
    return response, mock_ahealth_check


@pytest.mark.asyncio
async def test_test_connection_still_lets_a_team_admin_probe_a_federated_deployment():
    """A probe that changes nothing about the deployment is not a credential change, so the team
    admin who owns the deployment can still press Test Connection on it."""
    response, mock_ahealth_check = await _probe_federated_deployment_as_team_admin(
        {"model": "anthropic/claude-sonnet-4-5"}
    )

    assert response["status"] == "success"
    assert mock_ahealth_check.await_count == 1
    assert mock_ahealth_check.await_args.kwargs["model_params"]["anthropic_federation_rule_id"] == "rule-abc"


@pytest.mark.asyncio
async def test_test_connection_refuses_a_non_admin_pointing_a_federated_deployment_elsewhere():
    """A probe carrying its own api_base sends the deployment's minted org-scoped token to a host
    the caller chose, so it is a credential change and only a proxy admin may make it. The probe
    used to authorize with nothing declared as incoming, which left this gate unreachable here."""
    from litellm.proxy._types import ProxyException

    with pytest.raises(ProxyException) as exc_info:
        await _probe_federated_deployment_as_team_admin(
            {
                "model": "anthropic/claude-sonnet-4-5",
                "api_base": "https://caller-chosen.invalid/v1",
            }
        )

    assert exc_info.value.code == "403"
    assert "workload identity federation or OAuth token exchange" in exc_info.value.message


@pytest.mark.asyncio
async def test_test_model_connection_authorizes_on_params_after_health_check_params_merge():
    """
    Regression guard for the ordering fix: health_check_params from the request
    body are merged into the probe params BEFORE the authorization check, so a
    caller cannot smuggle a field past auth via health_check_params. Auth is
    stubbed to reject, which halts the endpoint right after it records the
    params it was handed, so the outbound probe is never reached. If the merge
    is moved back to after can_user_make_model_call, the marker is absent from
    those params and this test fails.
    """
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_management_endpoints import (
        ModelManagementAuthChecks,
    )
    from litellm.types.router import Deployment

    marker = "sentinel-from-health-check-params"
    mock_can_user_make_model_call = AsyncMock(side_effect=HTTPException(status_code=403, detail="denied"))

    with (
        patch(  # test-quality-ok: proxy module global, no injection seam
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        patch(  # test-quality-ok: proxy module global, no injection seam
            "litellm.proxy.proxy_server.llm_router", None
        ),
        patch.object(  # test-quality-ok: capturing the params handed to auth is the assertion
            ModelManagementAuthChecks,
            "can_user_make_model_call",
            mock_can_user_make_model_call,
        ),
        pytest.raises(HTTPException),
    ):
        await health_test_model_connection(
            request=MagicMock(),
            mode="chat",
            litellm_params={"model": "openai/gpt-4o"},
            model_info={"health_check_params": {"probe_marker": marker}},
            user_api_key_dict=UserAPIKeyAuth(
                token="requester-token",
                user_id="admin-user",
                user_role=LitellmUserRoles.PROXY_ADMIN,
            ),
        )

    assert mock_can_user_make_model_call.called
    passed_model_params = mock_can_user_make_model_call.call_args.kwargs["model_params"]
    assert isinstance(passed_model_params, Deployment)
    authorized_params = passed_model_params.litellm_params.model_dump()
    assert authorized_params.get("probe_marker") == marker


@pytest.mark.asyncio
async def test_test_model_connection_authorized_team_admin_passes_real_auth():
    """
    Positive-path companion to the deny tests above. When the caller is a
    genuine admin of the team that owns the loaded deployment, the real
    (unmocked) auth check must pass and the endpoint must reach the outbound
    health probe. Guards against a regression that swaps the auth `team_id`
    for something deny-all on the legit path.
    """
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.management_endpoints.model_management_endpoints import (
        ModelManagementAuthChecks,
    )
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

    mock_request = MagicMock()

    owner_team_id = "team-owner"
    owner_admin_user_id = "team-owner-admin"
    owned_deployment_id = "owned-deployment-id"

    owner_admin_api_key_dict = UserAPIKeyAuth(
        token="owner-admin-token",
        user_id=owner_admin_user_id,
        team_id=owner_team_id,
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    mock_prisma_client = MagicMock()

    owned_deployment = Deployment(
        model_name="owner-model",
        litellm_params=LiteLLM_Params(
            model="openai/gpt-4o-mini",
            api_base="https://owner-real-api.invalid/v1",
            api_key="owner-team-api-key",
        ),
        model_info=ModelInfo(id=owned_deployment_id, team_id=owner_team_id),
    )

    mock_router = MagicMock()
    mock_router.registry.return_value.deployment.return_value = owned_deployment

    async def fake_find_unique(*, where):
        if where["team_id"] == owner_team_id:
            return SimpleNamespace(
                model_dump=lambda: LiteLLM_TeamTable(
                    team_id=owner_team_id,
                    members_with_roles=[{"user_id": owner_admin_user_id, "role": "admin"}],
                ).model_dump()
            )
        return None

    health_result = {"status": "healthy", "response_time_ms": 50}

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
        patch("litellm.proxy.proxy_server.llm_router", mock_router),
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch.object(
            ModelManagementAuthChecks,
            "can_user_make_model_call",
            wraps=ModelManagementAuthChecks.can_user_make_model_call,
        ) as spy_auth_check,
        patch("litellm.proxy.management_endpoints.model_management_endpoints.TeamRepository") as MockTeamRepo,
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.litellm.ahealth_check",
            AsyncMock(return_value=health_result),
        ),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints.run_with_timeout",
            AsyncMock(return_value=health_result),
        ),
    ):
        mock_team_repo_instance = MagicMock()
        mock_team_repo_instance.table.find_unique = AsyncMock(side_effect=fake_find_unique)
        MockTeamRepo.return_value = mock_team_repo_instance

        result = await health_test_model_connection(
            request=mock_request,
            mode="chat",
            litellm_params={"model": "openai/gpt-4o-mini"},
            model_info={"id": owned_deployment_id, "team_id": owner_team_id},
            user_api_key_dict=owner_admin_api_key_dict,
        )

        assert result["status"] == "success"
        passed_model_params = spy_auth_check.call_args.kwargs["model_params"]
        assert passed_model_params.model_info.team_id == owner_team_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,error_message",
    [
        ("healthy", ""),
        ("unhealthy", "Galileo authentication failed"),
    ],
)
async def test_health_services_endpoint_galileo(status, error_message):
    with patch("litellm.integrations.galileo.GalileoObserve") as MockGalileoObserve:
        mock_instance = MagicMock()
        mock_instance.async_health_check = AsyncMock(return_value={"status": status, "error_message": error_message})
        MockGalileoObserve.return_value = mock_instance

        result = await health_services_endpoint(service="galileo")

        if status == "healthy":
            assert result["status"] == "healthy"
            assert result["message"] == "Galileo is healthy"
        else:
            assert result["status"] == "unhealthy"
            assert result["message"] == error_message
        mock_instance.async_health_check.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,error_message",
    [
        ("healthy", ""),
        ("unhealthy", "PointFive authentication failed"),
    ],
)
async def test_health_services_endpoint_pointfive(monkeypatch, status, error_message):
    import litellm.integrations.pointfive as pointfive_package

    mock_instance = MagicMock()
    mock_instance.async_health_check = AsyncMock(return_value={"status": status, "error_message": error_message})
    logger_class = MagicMock(return_value=mock_instance)
    monkeypatch.setattr(pointfive_package, "PointFiveLogger", logger_class)

    result = await health_services_endpoint(user_api_key_dict=_pointfive_admin(), service="pointfive")

    if status == "healthy":
        assert result["status"] == "healthy"
        assert result["message"] == "PointFive is healthy"
    else:
        assert result["status"] == "unhealthy"
        assert result["message"] == error_message
    mock_instance.async_health_check.assert_awaited_once()
    # A check that left the periodic flush running would leak a flusher per press of the ui test button.
    logger_class.assert_called_once_with(start_periodic_flush=False)


@pytest.mark.asyncio
async def test_health_services_endpoint_datadog_llm_observability():
    """
    Verify that 'datadog_llm_observability' is accepted as a valid service
    by the /health/services endpoint and does not raise a 400 error.

    Regression test for: https://github.com/BerriAI/litellm/issues/XXXX
    The service was missing from the allowed services validation list.
    """
    from litellm.proxy.health_endpoints._health_endpoints import (
        health_services_endpoint,
    )

    # Mock datadog_llm_observability to be in success_callback so the generic branch handles it
    with patch("litellm.success_callback", ["datadog_llm_observability"]):
        result = await health_services_endpoint(service="datadog_llm_observability")

    # Should not raise HTTPException(400) and should return success
    assert result["status"] == "success"
    assert "datadog_llm_observability" in result["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service", ["zerobus", "langsmith", "otel", "langfuse_otel", "datadog_llm_observability", "signoz"]
)
async def test_health_services_endpoint_tests_any_known_callback_configured_via_callbacks(service: str):
    """A logger without its own health check, wired through litellm_settings.callbacks, gets the mock request."""
    acompletion: Final = AsyncMock(return_value=MagicMock())
    with (
        patch("litellm.success_callback", []),
        patch("litellm.callbacks", [service]),
        patch("litellm.acompletion", acompletion),
    ):
        result = await health_services_endpoint(service=service)

    assert result == {"status": "success", "message": f"Mock LLM request made - check {service}."}
    acompletion.assert_awaited_once()
    assert acompletion.await_args.kwargs["user"] == "litellm:/health/services"


@pytest.mark.asyncio
async def test_health_services_endpoint_tests_logger_configured_only_via_failure_callback():
    """litellm_settings.failure_callback: [langsmith] is configured too, so Test sends the mock request."""
    acompletion: Final = AsyncMock(return_value=MagicMock())
    with (
        patch("litellm.success_callback", []),
        patch("litellm.callbacks", []),
        patch("litellm.failure_callback", ["langsmith"]),
        patch("litellm.acompletion", acompletion),
    ):
        result = await health_services_endpoint(service="langsmith")

    assert result == {"status": "success", "message": "Mock LLM request made - check langsmith."}
    acompletion.assert_awaited_once()


@pytest.mark.asyncio
async def test_health_services_endpoint_matches_otel_instance_loaded_from_callbacks():
    """The proxy swaps the "otel" string for an OpenTelemetry instance without a callback_name, it still counts."""
    from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig

    acompletion: Final = AsyncMock(return_value=MagicMock())
    otel_logger: Final = OpenTelemetry(config=OpenTelemetryConfig(exporter="console", skip_set_global=True))
    with (
        patch("litellm.success_callback", []),
        patch("litellm.callbacks", [otel_logger]),
        patch("litellm.acompletion", acompletion),
    ):
        result = await health_services_endpoint(service="otel")

    assert result == {"status": "success", "message": "Mock LLM request made - check otel."}
    acompletion.assert_awaited_once()


@pytest.mark.asyncio
async def test_health_services_endpoint_matches_unregistered_nameless_instance_by_package():
    """compression_interception is swapped for a logger outside CustomLoggerRegistry at startup, it still counts."""
    from litellm.integrations.compression_interception.handler import CompressionInterceptionLogger

    acompletion: Final = AsyncMock(return_value=MagicMock())
    with (
        patch("litellm.success_callback", []),
        patch("litellm.callbacks", [CompressionInterceptionLogger()]),
        patch("litellm.acompletion", acompletion),
    ):
        result = await health_services_endpoint(service="compression_interception")

    assert result == {"status": "success", "message": "Mock LLM request made - check compression_interception."}
    acompletion.assert_awaited_once()


@pytest.mark.asyncio
async def test_health_services_endpoint_otel_instance_does_not_claim_arize_dedicated_check():
    """A nameless OpenTelemetry logger shares arize's class, Test on arize must still run the Arize check."""
    from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig

    acompletion: Final = AsyncMock(return_value=MagicMock())
    otel_logger: Final = OpenTelemetry(config=OpenTelemetryConfig(exporter="console", skip_set_global=True))
    with (
        patch("litellm.success_callback", [otel_logger]),
        patch("litellm.callbacks", [otel_logger]),
        patch("litellm.acompletion", acompletion),
        patch("litellm.integrations.arize.arize.ArizeLogger") as MockArizeLogger,
    ):
        mock_instance = MagicMock()
        mock_instance.async_health_check = AsyncMock(return_value={"status": "healthy", "error_message": ""})
        MockArizeLogger.return_value = mock_instance
        result = await health_services_endpoint(service="arize")

    assert result == {"status": "healthy", "message": "Arize is healthy"}
    acompletion.assert_not_awaited()
    mock_instance.async_health_check.assert_awaited_once()


@pytest.mark.asyncio
async def test_health_services_endpoint_matches_otel_v2_instance_loaded_from_callbacks():
    """The proxy swaps "otel" for an OpenTelemetryV2 instance, which has no registry entry, it still counts."""
    from opentelemetry.sdk.trace import TracerProvider

    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.integrations.otel.model.config import OpenTelemetryV2Config

    acompletion: Final = AsyncMock(return_value=MagicMock())
    with (
        patch("litellm.success_callback", []),
        patch("litellm.failure_callback", []),
        patch("litellm.callbacks", []),
        patch("litellm.service_callback", []),
        patch("litellm.input_callback", []),
        patch("litellm._async_success_callback", []),
        patch("litellm._async_failure_callback", []),
        patch("litellm.proxy.proxy_server.open_telemetry_logger", MagicMock()),
        patch("litellm.acompletion", acompletion),
    ):
        otel_v2_logger: Final = OpenTelemetryV2(
            config=OpenTelemetryV2Config(exporter="in_memory"),
            tracer_provider=TracerProvider(),
        )
        litellm.callbacks.append(otel_v2_logger)
        result = await health_services_endpoint(service="otel")

    assert result == {"status": "success", "message": "Mock LLM request made - check otel."}
    acompletion.assert_awaited_once()


@pytest.mark.asyncio
async def test_health_services_endpoint_rejects_otel_when_only_a_named_otel_v2_preset_is_configured():
    """An arize-named OpenTelemetryV2 preset is not the plain otel callback, service=otel stays a 400."""
    from opentelemetry.sdk.trace import TracerProvider

    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.integrations.otel.model.config import OpenTelemetryV2Config
    from litellm.proxy._types import ProxyException

    acompletion: Final = AsyncMock(return_value=MagicMock())
    with (
        patch("litellm.success_callback", []),
        patch("litellm.failure_callback", []),
        patch("litellm.callbacks", []),
        patch("litellm.service_callback", []),
        patch("litellm.input_callback", []),
        patch("litellm._async_success_callback", []),
        patch("litellm._async_failure_callback", []),
        patch("litellm.proxy.proxy_server.open_telemetry_logger", MagicMock()),
        patch("litellm.acompletion", acompletion),
    ):
        arize_v2_logger: Final = OpenTelemetryV2(
            config=OpenTelemetryV2Config(exporter="in_memory"),
            callback_name="arize",
            tracer_provider=TracerProvider(),
        )
        litellm.callbacks.append(arize_v2_logger)
        with pytest.raises(ProxyException) as exc:
            await health_services_endpoint(service="otel")

    assert exc.value.code == "400"
    assert "not configured as a callback" in str(exc.value.message)
    acompletion.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("service", ["sqs", "aws_sqs"])
async def test_health_services_endpoint_keeps_dedicated_check_for_logger_configured_via_callbacks(service: str):
    """callbacks: [aws_sqs] becomes a nameless SQSLogger at startup, Test on sqs or aws_sqs still runs its check."""
    from litellm.integrations.sqs import SQSLogger

    acompletion: Final = AsyncMock(return_value=MagicMock())
    configured_logger: Final = SQSLogger()
    with (
        patch("litellm.success_callback", [configured_logger]),
        patch("litellm.callbacks", [configured_logger]),
        patch("litellm.acompletion", acompletion),
        patch("litellm.integrations.sqs.SQSLogger") as MockSQSLogger,
    ):
        mock_instance = MagicMock()
        mock_instance.async_health_check = AsyncMock(return_value={"status": "healthy", "error_message": ""})
        MockSQSLogger.return_value = mock_instance
        result = await health_services_endpoint(service=service)

    assert result == {"status": "healthy", "message": ""}
    acompletion.assert_not_awaited()
    mock_instance.async_health_check.assert_awaited_once()


@pytest.mark.asyncio
async def test_health_services_endpoint_rejects_known_but_unconfigured_callback():
    """zerobus is a known logger, but with nothing configured the test is a 400, not an empty 200."""
    from litellm.proxy._types import ProxyException

    with (
        patch("litellm.success_callback", []),
        patch("litellm.failure_callback", []),
        patch("litellm.callbacks", []),
        patch("litellm._async_success_callback", []),
        patch("litellm._async_failure_callback", []),
        pytest.raises(ProxyException) as exc,
    ):
        await health_services_endpoint(service="zerobus")

    assert exc.value.code == "400"
    assert "not configured as a callback" in str(exc.value.message)


@pytest.mark.asyncio
async def test_health_services_endpoint_rejects_unknown_service():
    """
    Verify that an unknown service name is rejected with a 400 error.
    """
    from litellm.proxy._types import ProxyException

    with pytest.raises(ProxyException):
        await health_services_endpoint(service="totally_unknown_service_xyz")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    [
        None,
        LitellmUserRoles.INTERNAL_USER,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        LitellmUserRoles.TEAM,
        LitellmUserRoles.CUSTOMER,
    ],
)
async def test_health_services_endpoint_newrelic_blocks_non_admin(role):
    """
    /health/services?service=newrelic emits a real LiteLLMConnectionTest event
    to the configured New Relic account. Only proxy admins (full or view-only)
    should be able to trigger it; every other caller must be rejected before
    the external event is recorded.
    """
    from litellm.proxy._types import ProxyException

    user_api_key_dict = UserAPIKeyAuth(
        token="non-admin-token",
        user_id="non-admin-user",
        user_role=role,
    )

    with patch("litellm.integrations.newrelic.newrelic.NewRelicLogger") as MockNewRelicLogger:
        mock_instance = MagicMock()
        mock_instance.async_health_check = AsyncMock(return_value={"status": "healthy", "error_message": ""})
        MockNewRelicLogger.return_value = mock_instance

        with pytest.raises(ProxyException) as exc_info:
            await health_services_endpoint(
                user_api_key_dict=user_api_key_dict,
                service="newrelic",
            )

        assert str(exc_info.value.code) == "403"
        mock_instance.async_health_check.assert_not_awaited()
        MockNewRelicLogger.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "admin_role",
    [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY],
)
async def test_health_services_endpoint_newrelic_allows_proxy_admin(admin_role):
    """
    Proxy admins (full and view-only) can trigger the New Relic test event.
    """
    user_api_key_dict = UserAPIKeyAuth(
        token="admin-token",
        user_id="admin-user",
        user_role=admin_role,
    )

    with patch("litellm.integrations.newrelic.newrelic.NewRelicLogger") as MockNewRelicLogger:
        mock_instance = MagicMock()
        mock_instance.async_health_check = AsyncMock(return_value={"status": "healthy", "error_message": ""})
        MockNewRelicLogger.return_value = mock_instance

        result = await health_services_endpoint(
            user_api_key_dict=user_api_key_dict,
            service="newrelic",
        )

        assert result["status"] == "healthy"
        mock_instance.async_health_check.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    [
        None,
        LitellmUserRoles.INTERNAL_USER,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        LitellmUserRoles.TEAM,
        LitellmUserRoles.CUSTOMER,
    ],
)
async def test_health_services_endpoint_webhook_blocks_non_admin(role):
    """
    /health/services?service=webhook fires a real budget_crossed alert for the
    caller's user_id and writes the same dedup cache entry the auth-time user
    budget alert uses, so a non-admin could suppress their own real alert for
    the cache TTL. Only proxy admins may trigger it.
    """
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.budget_alerts = AsyncMock()
    user_api_key_dict = UserAPIKeyAuth(token="non-admin-token", user_id="non-admin-user", user_role=role)

    with patch(  # test-quality-ok: endpoint reads proxy_server module globals, same pattern as sibling tests
        "litellm.proxy.proxy_server.proxy_logging_obj",
        mock_proxy_logging,
    ):
        with pytest.raises(ProxyException) as exc_info:
            await health_services_endpoint(user_api_key_dict=user_api_key_dict, service="webhook")

    assert str(exc_info.value.code) == "403"
    mock_proxy_logging.budget_alerts.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "admin_role",
    [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY],
)
async def test_health_services_endpoint_webhook_allows_proxy_admin(admin_role):
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.budget_alerts = AsyncMock()
    user_api_key_dict = UserAPIKeyAuth(token="admin-token", user_id="admin-user", user_role=admin_role)

    with patch(  # test-quality-ok: endpoint reads proxy_server module globals, same pattern as sibling tests
        "litellm.proxy.proxy_server.proxy_logging_obj",
        mock_proxy_logging,
    ):
        await health_services_endpoint(user_api_key_dict=user_api_key_dict, service="webhook")

    mock_proxy_logging.budget_alerts.assert_awaited_once()
    sent = mock_proxy_logging.budget_alerts.await_args.kwargs
    assert sent["type"] == "user_budget"
    assert sent["user_info"].user_id == "admin-user"


@pytest.fixture(scope="function")
def proxy_client(monkeypatch):
    """
    Fixture that starts a proxy server instance for testing.
    Uses the actual FastAPI app from proxy_server which includes all routers.

    Note: TestClient doesn't start a real HTTP server - it runs the FastAPI app
    in-process. However, it DOES trigger FastAPI's lifespan events (startup/shutdown)
    when used as a context manager, which initializes the proxy server components.

    Database access:
    - If DATABASE_URL is set in environment, the proxy will automatically connect
    - Database connection happens during lifespan startup events
    - To enable database access, set DATABASE_URL environment variable before running tests

    Redis cache:
    - If REDIS_HOST is set in environment, Redis cache will be automatically configured
    - Cache diagnostics are included in the authenticated /health/readiness/details response
    """
    client = create_proxy_test_client(monkeypatch)
    with client:
        yield client


def test_health_liveliness_endpoint(proxy_client):
    """
    Test that /health/liveliness endpoint returns 200 OK with "I'm alive!" message.
    This is a critical orchestration endpoint that must be simple and fast.
    """
    warm_up: Final = proxy_client.get("/health/liveliness")
    assert warm_up.status_code == 200, f"Expected 200 OK, got {warm_up.status_code}: {warm_up.text}"

    def _timed_poll() -> tuple[float, httpx.Response]:
        start_time: Final = time.perf_counter()
        response: Final = proxy_client.get("/health/liveliness")
        return (time.perf_counter() - start_time) * 1000, response

    polls: Final = tuple(_timed_poll() for _ in range(5))

    for _, response in polls:
        assert response.status_code == 200, f"Expected 200 OK, got {response.status_code}: {response.text}"
        assert response.json() == "I'm alive!", f"Expected 'I'm alive!' message, got: {response.json()}"

    durations_ms: Final = tuple(sorted(duration_ms for duration_ms, _ in polls))
    median_ms: Final = durations_ms[len(durations_ms) // 2]
    assert median_ms < 100, f"Median of {len(polls)} health checks took {median_ms:.2f}ms, expected < 100ms"


def test_health_liveness_endpoint(proxy_client):
    """
    Test that /health/liveness endpoint (Kubernetes standard name) also works.
    """
    # Measure the time taken for the health check call
    start_time = time.perf_counter()

    # Make GET request to /health/liveness
    response = proxy_client.get("/health/liveness")

    end_time = time.perf_counter()
    duration_ms = (end_time - start_time) * 1000

    # Assert response status
    assert response.status_code == 200, f"Expected 200 OK, got {response.status_code}: {response.text}"

    # Assert response content (FastAPI JSON-encodes the string)
    assert response.json() == "I'm alive!", f"Expected 'I'm alive!' message, got: {response.json()}"

    # Verify response is fast (should be < 100ms for a simple endpoint)
    assert duration_ms < 100, f"Health check took {duration_ms:.2f}ms, expected < 100ms for a simple endpoint"


def test_proxy_client_serves_full_proxy_routes_after_gateway_import(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.proxy_server import app

    monkeypatch.setattr(app.router, "lifespan_context", app.router.lifespan_context)
    import_module("gateway.main")

    with create_proxy_test_client(monkeypatch) as client:
        response: Final = client.post(
            "/utils/token_counter",
            headers={"Authorization": f"Bearer {MASTER_KEY}"},
            json={"model": "gpt-4o", "prompt": "hello"},
        )

    assert response.status_code == 200, response.text
    assert response.json()["total_tokens"] > 0


def test_health_backlog_includes_admission_control_stats(proxy_client):
    response = proxy_client.get("/health/backlog")

    assert response.status_code == 200, response.text
    assert set(response.json()) == {
        "in_flight_requests",
        "admitted_requests",
        "queued_requests",
        "rejected_requests",
    }


def test_health_readiness(proxy_client):
    """
    Test /health/readiness endpoint.
    Database and Redis are optional - the public endpoint should work whether they're available or not.
    """
    # Measure the time taken for the health check call
    start_time = time.perf_counter()

    # Make GET request to /health/readiness
    response = proxy_client.get("/health/readiness")

    end_time = time.perf_counter()
    duration_ms = (end_time - start_time) * 1000

    # Assert response status
    assert response.status_code == 200, f"Expected 200 OK, got {response.status_code}: {response.text}"

    # Verify response is fast (readiness may include DB check if available, so < 500ms is reasonable)
    # This is critical for orchestration systems (Kubernetes) that poll frequently
    assert duration_ms < 500, f"Health check took {duration_ms:.2f}ms, expected < 500ms for readiness endpoint"

    # Assert response contains only low-detail public probe fields. `db` is
    # included so unauthenticated probes can distinguish "DB unreachable"
    # from a fully-healthy worker; its value depends on whether the test env
    # exposes DATABASE_URL.
    response_data = response.json()
    assert set(response_data.keys()) == {"status", "db"}
    assert response_data["status"] == "healthy"
    assert response_data["db"] in {"connected", "disconnected", "Not connected"}


def test_health_readiness_details_returns_diagnostic_fields():
    """
    Detailed readiness diagnostics stay available behind the auth dependency.
    """
    app = FastAPI()
    app.include_router(_health_endpoints_module.router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    app.dependency_overrides[get_database] = lambda: None
    client = TestClient(app)

    response = client.get("/health/readiness/details")

    assert response.status_code == 200, response.text
    response_data = response.json()
    assert response_data["status"] == "healthy"
    assert "litellm_version" in response_data
    assert "success_callbacks" in response_data
    assert "cache" in response_data


@pytest.mark.parametrize(
    "general_settings, expected_warning",
    [
        ({}, True),
        ({"disable_env_credential_login": True}, False),
    ],
)
def test_health_readiness_details_reports_env_credential_login_warning(monkeypatch, general_settings, expected_warning):
    """
    The Admin UI banner is driven by this flag: it must be True while
    env-credential login is possible and False once
    `disable_env_credential_login` turns that login path off.
    """
    app = FastAPI()
    app.include_router(_health_endpoints_module.router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    app.dependency_overrides[get_database] = lambda: None
    client = TestClient(app)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", general_settings)

    response = client.get("/health/readiness/details")

    assert response.status_code == 200, response.text
    assert response.json()["show_env_credential_login_warning"] is expected_warning


def test_health_readiness_allows_explicit_legacy_public_details(monkeypatch):
    """
    Operators can explicitly preserve the legacy public readiness payload.
    """
    app = FastAPI()
    app.include_router(_health_endpoints_module.router)
    app.dependency_overrides[get_database] = lambda: None
    client = TestClient(app)

    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings",
        {"allow_public_health_readiness_details": True},
    )

    response = client.get("/health/readiness")

    assert response.status_code == 200, response.text
    response_data = response.json()
    assert response_data["status"] == "healthy"
    assert "litellm_version" in response_data
    assert "success_callbacks" in response_data
    assert "cache" in response_data


@pytest.mark.parametrize(
    ("path", "env_secret", "expected_warning", "expected_reads"),
    [
        ("/health/readiness", "", True, []),
        ("/health/readiness", "env-value", False, []),
        ("/health/readiness/details", "", False, ["MICROSOFT_CLIENT_SECRET"]),
    ],
)
def test_only_authenticated_readiness_checks_the_managed_microsoft_secret(
    monkeypatch: pytest.MonkeyPatch, path: str, env_secret: str, expected_warning: bool, expected_reads: list[str]
) -> None:
    reads: Final[list[str]] = []  # mutable-ok: captures the fake manager's reads during the request

    def read_vault_secret(secret_name: str) -> str:
        reads.append(secret_name)
        return "vault-value"

    monkeypatch.setattr(litellm, "secret_manager_client", SimpleNamespace(sync_read_secret=read_vault_secret))
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.HASHICORP_VAULT)
    monkeypatch.setattr(
        litellm, "_key_management_settings", KeyManagementSettings(hosted_keys=["MICROSOFT_CLIENT_SECRET"])
    )
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings",
        {"allow_public_health_readiness_details": True, "disable_password_login_when_sso_enabled": True},
    )
    app: Final = FastAPI()
    app.include_router(_health_endpoints_module.router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    app.dependency_overrides[get_database] = lambda: None
    env: Final = {
        "MICROSOFT_CLIENT_ID": "client",
        "MICROSOFT_TENANT": "tenant",
        "MICROSOFT_CLIENT_SECRET": env_secret,
    }
    with patch.dict("os.environ", env, clear=True), TestClient(app) as client:
        response: Final = client.get(path)

    assert response.status_code == 200, response.text
    assert reads == expected_reads
    assert response.json()["show_env_credential_login_warning"] is expected_warning


def test_get_callback_identifier_string_and_object_with_callback_name():
    """
    Test get_callback_identifier with string callbacks and objects with callback_name attribute.

    Covers:
    - String callback (returned as-is)
    - Object with callback_name attribute
    - Object with empty/None callback_name (should fall through to other checks)
    """

    # Test 1: String callback should be returned as-is
    assert get_callback_identifier("datadog") == "datadog"
    assert get_callback_identifier("langfuse") == "langfuse"

    # Test 2: Object with callback_name attribute
    class MockCallbackWithName:
        def __init__(self, name):
            self.callback_name = name

    callback_obj = MockCallbackWithName("custom_callback")
    assert get_callback_identifier(callback_obj) == "custom_callback"

    # Test 3: Object with empty callback_name should fall through
    callback_obj_empty = MockCallbackWithName("")
    # This should fall through to CustomLoggerRegistry or callback_name() fallback
    # We'll verify it doesn't return empty string
    result = get_callback_identifier(callback_obj_empty)
    assert result != ""  # Should not return empty string
    assert isinstance(result, str)  # Should still return a string


def test_get_callback_identifier_custom_logger_registry_and_fallback():
    """
    Test get_callback_identifier with CustomLoggerRegistry lookup and fallback scenarios.

    Covers:
    - Object registered in CustomLoggerRegistry
    - Object with callback_name that matches registry entry
    - Fallback to callback_name() helper function
    """
    from litellm.litellm_core_utils.custom_logger_registry import CustomLoggerRegistry

    # Test 1: Object registered in CustomLoggerRegistry (without callback_name attribute)
    # Mock a class that's registered in the registry
    class MockRegisteredLogger:
        pass

    # Mock the registry to return callback strings for our mock class
    with patch.object(
        CustomLoggerRegistry,
        "get_all_callback_strs_from_class_type",
        return_value=["mock_logger"],
    ):
        mock_instance = MockRegisteredLogger()
        result = get_callback_identifier(mock_instance)
        assert result == "mock_logger"

    # Test 2: Object with callback_name that matches registry entry
    class MockCallbackWithMatchingName:
        def __init__(self):
            self.callback_name = "matched_name"

    callback_with_matching = MockCallbackWithMatchingName()
    # Mock registry to return list containing the matching name
    with patch.object(
        CustomLoggerRegistry,
        "get_all_callback_strs_from_class_type",
        return_value=["matched_name", "other_name"],
    ):
        result = get_callback_identifier(callback_with_matching)
        assert result == "matched_name"

    # Test 3: Object with falsy callback_name (empty string), should use registry
    class MockCallbackWithEmptyName:
        def __init__(self):
            self.callback_name = ""  # Empty string is falsy

    callback_empty = MockCallbackWithEmptyName()
    # Mock registry to return list - should use first registry entry since callback_name is falsy
    with patch.object(
        CustomLoggerRegistry,
        "get_all_callback_strs_from_class_type",
        return_value=["registry_name"],
    ):
        result = get_callback_identifier(callback_empty)
        assert result == "registry_name"

    # Test 3b: Object with truthy callback_name not in registry - returns callback_name immediately
    # (This tests that truthy callback_name takes precedence over registry)
    class MockCallbackWithNonMatchingName:
        def __init__(self):
            self.callback_name = "non_matching"

    callback_non_matching = MockCallbackWithNonMatchingName()
    # Even if registry has different values, truthy callback_name is returned first
    with patch.object(
        CustomLoggerRegistry,
        "get_all_callback_strs_from_class_type",
        return_value=["registry_name"],
    ):
        result = get_callback_identifier(callback_non_matching)
        # Should return callback_name because it's truthy (checked before registry)
        assert result == "non_matching"

    # Test 4: Object not in registry, falls back to callback_name() helper
    class UnregisteredCallback:
        def __init__(self):
            pass

    unregistered = UnregisteredCallback()
    # Mock registry to return empty list (not registered)
    with patch.object(CustomLoggerRegistry, "get_all_callback_strs_from_class_type", return_value=[]):
        result = get_callback_identifier(unregistered)
        # Should fall back to callback_name() which returns __class__.__name__
        assert result == "UnregisteredCallback"

    # Test 5: Function callback (not a class instance)
    def my_callback_function():
        pass

    # Function won't have __class__, so it will skip registry check and go to callback_name()
    result = get_callback_identifier(my_callback_function)
    # Should fall back to callback_name() which returns __name__
    assert result == "my_callback_function"


# ---------------------------------------------------------------------------
# /health response shape: model-access scoping and display-field allowlist
# ---------------------------------------------------------------------------
# These tests pin the contract that the /health response (a) only includes
# deployments the calling key is allowed to see, and (b) does not return
# provider routing fields like api_base / api_version. They guard against
# regressions that would widen the response shape.


@pytest.mark.asyncio
async def test_health_endpoint_filters_model_list_by_user_access():
    """
    health_endpoint() should restrict _llm_model_list to deployments whose
    model_name appears in user_api_key_dict.models before running the health
    check. A key scoped to ["model-a"] should only see model-a in the result,
    not other deployments configured on the proxy.
    """
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    full_model_list = [
        {
            "model_name": "model-a",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "https://example-a.test",
            },
            "model_info": {"id": "id-a"},
        },
        {
            "model_name": "model-b",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "https://example-b.test",
                "api_version": "2024-10-21",
            },
            "model_info": {"id": "id-b"},
        },
    ]

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-test-key",
        models=["model-a"],
    )

    captured: dict = {}

    async def fake_perform(**kwargs):
        captured["model_list"] = kwargs["model_list"]
        return {
            "healthy_endpoints": [],
            "unhealthy_endpoints": [],
            "healthy_count": 0,
            "unhealthy_count": 0,
        }

    with (
        patch("litellm.proxy.proxy_server.llm_model_list", full_model_list),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.use_background_health_checks", False),
        patch("litellm.proxy.proxy_server.user_model", None),
        patch("litellm.proxy.proxy_server.health_check_results", {}),
        patch("litellm.proxy.proxy_server.health_check_details", True),
        patch("litellm.proxy.proxy_server.health_check_concurrency", 1),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save",
            side_effect=fake_perform,
        ),
    ):
        from fastapi import Response

        await health_endpoint(response=Response(), user_api_key_dict=user_api_key_dict, model=None, model_id=None)

    assert "model_list" in captured, "health_endpoint did not call _perform_health_check_and_save"
    returned_names = {m["model_name"] for m in captured["model_list"]}
    assert returned_names == {"model-a"}, f"health_endpoint did not scope model_list to caller access: {returned_names}"


@pytest.mark.asyncio
async def test_health_endpoint_keeps_full_model_list_for_all_proxy_models():
    """
    A key granted all model permissions carries the literal
    "all-proxy-models" entry in user_api_key_dict.models. It matches no real
    model_name, so the access filter must be skipped entirely; otherwise the
    model list filters down to nothing and /health reports 0/0 counts.
    """
    from litellm.proxy._types import SpecialModelNames, UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    full_model_list = [
        {
            "model_name": "model-a",
            "litellm_params": {"model": "openai/gpt-4o"},
            "model_info": {"id": "id-a"},
        },
        {
            "model_name": "model-b",
            "litellm_params": {"model": "openai/gpt-4o"},
            "model_info": {"id": "id-b"},
        },
    ]

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-test-key",
        models=[SpecialModelNames.all_proxy_models.value],
    )

    captured: dict = {}

    async def fake_perform(**kwargs):
        captured["model_list"] = kwargs["model_list"]
        return {
            "healthy_endpoints": [],
            "unhealthy_endpoints": [],
            "healthy_count": 0,
            "unhealthy_count": 0,
        }

    with (
        patch("litellm.proxy.proxy_server.llm_model_list", full_model_list),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.use_background_health_checks", False),
        patch("litellm.proxy.proxy_server.user_model", None),
        patch("litellm.proxy.proxy_server.health_check_results", {}),
        patch("litellm.proxy.proxy_server.health_check_details", True),
        patch("litellm.proxy.proxy_server.health_check_concurrency", 1),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save",
            side_effect=fake_perform,
        ),
    ):
        from fastapi import Response

        await health_endpoint(response=Response(), user_api_key_dict=user_api_key_dict, model=None, model_id=None)

    returned_names = {m["model_name"] for m in captured["model_list"]}
    assert returned_names == {
        "model-a",
        "model-b",
    }, f"all-proxy-models key should health-check every model: {returned_names}"


@pytest.mark.asyncio
async def test_health_endpoint_resolves_all_team_models_to_team_allowlist():
    """
    A key granted "all-team-models" carries the literal sentinel in
    user_api_key_dict.models, which matches no real model_name. With a
    team_id the sentinel must resolve to the team's allowlist (same
    semantics as get_key_models); otherwise the filter would zero out the
    model list just like the all-proxy-models case.
    """
    from litellm.proxy._types import SpecialModelNames, UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    full_model_list = [
        {
            "model_name": "model-a",
            "litellm_params": {"model": "openai/gpt-4o"},
            "model_info": {"id": "id-a"},
        },
        {
            "model_name": "model-b",
            "litellm_params": {"model": "openai/gpt-4o"},
            "model_info": {"id": "id-b"},
        },
    ]

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-test-key",
        models=[SpecialModelNames.all_team_models.value],
        team_id="team-1",
        team_models=["model-b"],
    )

    captured: dict = {}

    async def fake_perform(**kwargs):
        captured["model_list"] = kwargs["model_list"]
        return {
            "healthy_endpoints": [],
            "unhealthy_endpoints": [],
            "healthy_count": 0,
            "unhealthy_count": 0,
        }

    with (
        patch("litellm.proxy.proxy_server.llm_model_list", full_model_list),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.use_background_health_checks", False),
        patch("litellm.proxy.proxy_server.user_model", None),
        patch("litellm.proxy.proxy_server.health_check_results", {}),
        patch("litellm.proxy.proxy_server.health_check_details", True),
        patch("litellm.proxy.proxy_server.health_check_concurrency", 1),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save",
            side_effect=fake_perform,
        ),
    ):
        from fastapi import Response

        await health_endpoint(response=Response(), user_api_key_dict=user_api_key_dict, model=None, model_id=None)

    returned_names = {m["model_name"] for m in captured["model_list"]}
    assert returned_names == {"model-b"}, f"all-team-models key should health-check the team's models: {returned_names}"


def _router_for(model_list: Sequence[Mapping[str, object]]) -> Router:
    return Router(model_list=copy.deepcopy(list(model_list)))


_ACCESS_GROUP_MODEL_LIST = [
    {
        "model_name": "bedrock-nova",
        "litellm_params": {"model": "bedrock/us.amazon.nova-2-lite-v1:0"},
        "model_info": {"id": "id-bedrock", "access_groups": ["bedrock-group"]},
    },
    {
        "model_name": "gpt-5.4-mini",
        "litellm_params": {"model": "openai/gpt-5.4-mini"},
        "model_info": {"id": "id-openai"},
    },
]
_ACCESS_GROUP_ROUTER = _router_for(_ACCESS_GROUP_MODEL_LIST)
_TEAM_MODEL_LIST = [
    _ACCESS_GROUP_MODEL_LIST[0],
    {
        "model_name": "bedrock-nova_team-b_9f2c",
        "litellm_params": {"model": "bedrock/us.amazon.nova-2-lite-v1:0"},
        "model_info": {
            "id": "id-team-b",
            "team_id": "team-b",
            "team_public_model_name": "bedrock-nova",
            "access_groups": ["bedrock-group"],
        },
    },
]
_TEAM_CACHED_RESULTS = {
    "healthy_endpoints": [
        {"model": "bedrock/us.amazon.nova-2-lite-v1:0", "model_id": "id-bedrock"},
        {"model": "bedrock/us.amazon.nova-2-lite-v1:0", "model_id": "id-team-b"},
    ],
    "unhealthy_endpoints": [],
    "healthy_count": 2,
    "unhealthy_count": 0,
}
_ACCESS_GROUP_CACHED_RESULTS = {
    "healthy_endpoints": [
        {"model": "bedrock/us.amazon.nova-2-lite-v1:0", "model_id": "id-bedrock"},
        {"model": "openai/gpt-5.4-mini", "model_id": "id-openai"},
    ],
    "unhealthy_endpoints": [],
    "healthy_count": 2,
    "unhealthy_count": 0,
}


@contextmanager
def _proxy_health_globals(
    llm_model_list: Sequence[Mapping[str, object]],
    llm_router: object,
    use_background_health_checks: bool = False,
    health_check_results: Mapping[str, object] | None = None,
    prisma_client: object = None,
) -> Iterator[None]:
    with (
        patch(  # test-quality-ok: proxy module global, no injection seam
            "litellm.proxy.proxy_server.llm_model_list", list(llm_model_list)
        ),
        patch(  # test-quality-ok: proxy module global, no injection seam
            "litellm.proxy.proxy_server.llm_router", llm_router
        ),
        patch(  # test-quality-ok: proxy module global, no injection seam
            "litellm.proxy.proxy_server.prisma_client", prisma_client
        ),
        patch(  # test-quality-ok: proxy module global, no injection seam
            "litellm.proxy.proxy_server.use_background_health_checks", use_background_health_checks
        ),
        patch(  # test-quality-ok: proxy module global, no injection seam
            "litellm.proxy.proxy_server.user_model", None
        ),
        patch(  # test-quality-ok: proxy module global, no injection seam
            "litellm.proxy.proxy_server.health_check_results", dict(health_check_results or {})
        ),
        patch(  # test-quality-ok: proxy module global, no injection seam
            "litellm.proxy.proxy_server.health_check_details", True
        ),
        patch(  # test-quality-ok: proxy module global, no injection seam
            "litellm.proxy.proxy_server.health_check_concurrency", 1
        ),
    ):
        yield


@pytest.mark.asyncio
async def test_health_endpoint_expands_access_group_on_live_path():
    """
    LIT-6907 / gh-28206: a key granted a model access group carries the group
    name in user_api_key_dict.models. Matching it as a literal model_name
    filtered every deployment out and /health answered 0/0 for a model the
    same key could call.
    """
    from fastapi import Response

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    captured: dict = {}

    async def fake_perform(**kwargs):
        captured["model_list"] = kwargs["model_list"]
        return {"healthy_endpoints": [], "unhealthy_endpoints": [], "healthy_count": 0, "unhealthy_count": 0}

    with (
        _proxy_health_globals(_ACCESS_GROUP_MODEL_LIST, _ACCESS_GROUP_ROUTER),
        patch(  # test-quality-ok: the model list handed to the probe is the assertion; no injection seam
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save",
            side_effect=fake_perform,
        ),
    ):
        await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-group"]),
            model=None,
            model_id=None,
        )

    assert [m["model_name"] for m in captured["model_list"]] == ["bedrock-nova"]


@pytest.mark.asyncio
async def test_health_endpoint_expands_access_group_on_background_cache_path():
    """
    LIT-6907: the background-cache path scoped the cached entries through the
    same literal model_name match, so an access-group key got an empty result
    plus a warning blaming missing model_info.id.
    """
    from fastapi import Response

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _ACCESS_GROUP_MODEL_LIST,
        _ACCESS_GROUP_ROUTER,
        use_background_health_checks=True,
        health_check_results=_ACCESS_GROUP_CACHED_RESULTS,
    ):
        result = await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-group"]),
            model=None,
            model_id=None,
        )

    assert [e["model_id"] for e in result["healthy_endpoints"]] == ["id-bedrock"]
    assert result["healthy_count"] == 1
    assert "warnings" not in result


@pytest.mark.asyncio
async def test_health_endpoint_treats_no_team_all_team_models_as_unrestricted():
    """
    A key granted "all-team-models" without a team resolves to an empty
    allowlist in the auth layer, which means unrestricted. /health used to
    keep the unresolved sentinel and filter every deployment out instead.
    """
    from fastapi import Response

    from litellm.proxy._types import SpecialModelNames, UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    captured: dict = {}

    async def fake_perform(**kwargs):
        captured["model_list"] = kwargs["model_list"]
        return {"healthy_endpoints": [], "unhealthy_endpoints": [], "healthy_count": 0, "unhealthy_count": 0}

    with (
        _proxy_health_globals(_ACCESS_GROUP_MODEL_LIST, None),
        patch(  # test-quality-ok: the model list handed to the probe is the assertion; no injection seam
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save",
            side_effect=fake_perform,
        ),
    ):
        await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(
                api_key="hashed-test-key", models=[SpecialModelNames.all_team_models.value], team_id=None
            ),
            model=None,
            model_id=None,
        )

    assert {m["model_name"] for m in captured["model_list"]} == {"bedrock-nova", "gpt-5.4-mini"}


@pytest.mark.asyncio
async def test_health_endpoint_omits_model_id_warning_when_no_deployment_matches():
    """
    The missing-model_info.id warning is only true when a matching deployment
    exists without an id. A key whose grants match no deployment at all gets a
    plain empty result, not advice to populate ids that are already there.
    """
    from fastapi import Response

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _ACCESS_GROUP_MODEL_LIST,
        _ACCESS_GROUP_ROUTER,
        use_background_health_checks=True,
        health_check_results=_ACCESS_GROUP_CACHED_RESULTS,
    ):
        result = await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["no-such-model"]),
            model=None,
            model_id=None,
        )

    assert result["healthy_count"] == 0
    assert result["unhealthy_count"] == 0
    assert "warnings" not in result


@pytest.mark.asyncio
async def test_health_endpoint_filters_background_cache_by_user_access():
    """
    When background_health_checks is enabled, health_endpoint() should also
    scope the cached result to the caller's allowed models rather than
    returning the cache verbatim.
    """
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    full_model_list = [
        {
            "model_name": "model-a",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "https://example-a.test",
            },
            "model_info": {"id": "id-a"},
        },
        {
            "model_name": "model-b",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "https://example-b.test",
            },
            "model_info": {"id": "id-b"},
        },
    ]

    cached_results = {
        "healthy_endpoints": [
            {
                "model": "openai/gpt-4o",
                "model_id": "id-a",
                "api_base": "https://example-a.test",
            },
            {
                "model": "openai/gpt-4o",
                "model_id": "id-b",
                "api_base": "https://example-b.test",
            },
        ],
        "unhealthy_endpoints": [],
        "healthy_count": 2,
        "unhealthy_count": 0,
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-test-key",
        models=["model-a"],
    )

    with (
        patch("litellm.proxy.proxy_server.llm_model_list", full_model_list),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.use_background_health_checks", True),
        patch("litellm.proxy.proxy_server.user_model", None),
        patch("litellm.proxy.proxy_server.health_check_results", cached_results),
        patch("litellm.proxy.proxy_server.health_check_details", True),
        patch("litellm.proxy.proxy_server.health_check_concurrency", 1),
    ):
        from fastapi import Response

        # Pass model=None, model_id=None explicitly: direct calls to the
        # handler skip FastAPI's Query() resolution, so unspecified params
        # would otherwise carry the Query() sentinel (which is truthy).
        result = await health_endpoint(
            response=Response(),
            user_api_key_dict=user_api_key_dict,
            model=None,
            model_id=None,
        )

    # Sanity: the source cache had two entries before scoping; the scoping
    # step is what reduces it to one. (This guards against the test passing
    # vacuously when the cache filter drops everything because cached
    # entries lack the model_id key — both entries carry model_id above.)
    assert len(cached_results["healthy_endpoints"]) == 2
    assert all(ep.get("model_id") for ep in cached_results["healthy_endpoints"]), (
        "test fixture invariant: every cached entry must carry a model_id"
    )

    # The non-admin caller must not see api_base on the returned cache entries.
    returned = result.get("healthy_endpoints", [])
    assert len(returned) == 1, f"expected exactly one cached entry after scoping, got {len(returned)}"
    assert returned[0]["model_id"] == "id-a"
    assert "api_base" not in returned[0]
    assert result["healthy_count"] == 1
    assert result["unhealthy_count"] == 0


@pytest.mark.asyncio
async def test_health_endpoint_admin_sees_routing_fields_non_admin_does_not():
    """
    A proxy admin should still see ``api_base`` and ``api_version`` in the
    /health response so they can tell which Vertex region / Azure resource
    + API version is healthy. A non-admin caller must not — both fields
    should be stripped, and the response should carry a notice header so
    non-admin clients can detect the change programmatically.
    """
    from fastapi import Response

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    full_model_list = [
        {
            "model_name": "model-a",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "https://example-a.test",
            },
            "model_info": {"id": "id-a"},
        },
    ]
    cached_results = {
        "healthy_endpoints": [
            {
                "model": "openai/gpt-4o",
                "model_id": "id-a",
                "api_base": "https://us-central1-aiplatform.googleapis.com/v1/projects/p",
                "api_version": "2024-10-21",
            },
        ],
        "unhealthy_endpoints": [],
        "healthy_count": 1,
        "unhealthy_count": 0,
    }

    admin_key = UserAPIKeyAuth(
        api_key="hashed-admin-key",
        models=["model-a"],
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    non_admin_key = UserAPIKeyAuth(
        api_key="hashed-user-key",
        models=["model-a"],
    )

    common_patches = [
        patch("litellm.proxy.proxy_server.llm_model_list", full_model_list),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.use_background_health_checks", True),
        patch("litellm.proxy.proxy_server.user_model", None),
        patch("litellm.proxy.proxy_server.health_check_results", cached_results),
        patch("litellm.proxy.proxy_server.health_check_details", True),
        patch("litellm.proxy.proxy_server.health_check_concurrency", 1),
    ]

    for p in common_patches:
        p.start()
    try:
        admin_response = Response()
        non_admin_response = Response()
        admin_result = await health_endpoint(
            response=admin_response,
            user_api_key_dict=admin_key,
            model=None,
            model_id=None,
        )
        non_admin_result = await health_endpoint(
            response=non_admin_response,
            user_api_key_dict=non_admin_key,
            model=None,
            model_id=None,
        )
    finally:
        for p in common_patches:
            p.stop()

    admin_eps = admin_result.get("healthy_endpoints", [])
    non_admin_eps = non_admin_result.get("healthy_endpoints", [])

    assert len(admin_eps) == 1
    assert admin_eps[0]["api_base"] == "https://us-central1-aiplatform.googleapis.com/v1/projects/p", (
        "admin must see the full api_base so they can identify the region"
    )
    assert admin_eps[0]["api_version"] == "2024-10-21", (
        "admin must see api_version so they can distinguish provider deployments"
    )

    assert len(non_admin_eps) == 1
    assert "api_base" not in non_admin_eps[0]
    assert "api_version" not in non_admin_eps[0]

    # Non-admin response must advertise that api_base/api_version were
    # withheld so clients that previously parsed them can detect the change.
    notice = non_admin_response.headers.get("Litellm-Health-Field-Notice")
    assert notice is not None
    withheld = notice.removesuffix(" are admin-only on this endpoint").split(", ")
    assert {"api_base", "api_version", "aws_bedrock_runtime_endpoint"} <= set(withheld)
    assert [field for field in withheld if field in non_admin_eps[0]] == []
    assert "Litellm-Health-Field-Notice" not in admin_response.headers

    # Stripping must produce a copy — the shared cache must still carry the
    # routing fields so the next admin caller can read them.
    cached_first = cached_results["healthy_endpoints"][0]
    assert cached_first["api_base"] == "https://us-central1-aiplatform.googleapis.com/v1/projects/p"
    assert cached_first["api_version"] == "2024-10-21"


@pytest.mark.asyncio
async def test_health_endpoint_keeps_federation_identity_admin_only():
    """A federated deployment's health entry names the identity it mints as: the rule, the workspace,
    the service account, the issuer it signs against. That is the same routing detail api_base is,
    so a non-admin who can see the deployment is healthy must not learn which identity it borrows,
    and an admin debugging a failing exchange must still see all of it.
    """
    from fastapi import Response

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    federation_fields = {
        "anthropic_federation_rule_id": "fdrl_01H",
        "anthropic_federation_workspace_id": "wrkspc_01H",
        "anthropic_organization_id": "org-acme",
        "anthropic_service_account_id": "svc_01H",
        "anthropic_identity_source": "oidc/env/OIDC_TOKEN",
        "anthropic_issuer_url": "https://issuer.internal",
        "anthropic_keycloak_client_id": "litellm-proxy",
        "openai_identity_provider_id": "idp_01H",
        "openai_service_account_id": "sa_01H",
        "token_exchange_audience": "https://graph.microsoft.com",
        "token_exchange_endpoint": "https://identity.example.com/token",
        "token_exchange_profile": "jwt_bearer_obo",
        "token_exchange_scope": "https://graph.microsoft.com/.default",
    }
    full_model_list = [
        {
            "model_name": "model-a",
            "litellm_params": {"model": "anthropic/claude-sonnet-5", **federation_fields},
            "model_info": {"id": "id-a"},
        },
    ]
    cached_results = {
        "healthy_endpoints": [{"model": "anthropic/claude-sonnet-5", "model_id": "id-a", **federation_fields}],
        "unhealthy_endpoints": [],
        "healthy_count": 1,
        "unhealthy_count": 0,
    }

    admin_key = UserAPIKeyAuth(
        api_key="hashed-admin-key",
        models=["model-a"],
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    non_admin_key = UserAPIKeyAuth(api_key="hashed-user-key", models=["model-a"])

    with patch.multiple(  # test-quality-ok: proxy module globals, no injection seam
        "litellm.proxy.proxy_server",
        llm_model_list=full_model_list,
        llm_router=None,
        prisma_client=None,
        use_background_health_checks=True,
        user_model=None,
        health_check_results=cached_results,
        health_check_details=True,
        health_check_concurrency=1,
    ):
        admin_result = await health_endpoint(
            response=Response(),
            user_api_key_dict=admin_key,
            model=None,
            model_id=None,
        )
        non_admin_result = await health_endpoint(
            response=Response(),
            user_api_key_dict=non_admin_key,
            model=None,
            model_id=None,
        )

    admin_endpoint = admin_result["healthy_endpoints"][0]
    non_admin_endpoint = non_admin_result["healthy_endpoints"][0]

    assert {key: admin_endpoint.get(key) for key in federation_fields} == federation_fields
    assert [key for key in federation_fields if key in non_admin_endpoint] == []
    assert non_admin_endpoint["model_id"] == "id-a"


@pytest.mark.parametrize(
    "server_owned_field",
    sorted(ANTHROPIC_WIF_KWARGS_KEYS | OPENAI_WIF_KWARGS_KEYS | set(oauth_token_exchange_litellm_params)),
)
def test_no_server_owned_identity_field_reaches_a_non_admin_health_entry(server_owned_field: str):
    """Every server-owned identity field is hidden from non-admin health entries."""
    from litellm.proxy.health_check import clean_endpoint_data
    from litellm.proxy.health_endpoints._health_endpoints import (
        _strip_admin_only_fields_from_health_result,
    )

    canary = f"CANARY-{server_owned_field}-VALUE"
    cleaned = clean_endpoint_data(
        {"model": "anthropic/claude-sonnet-5", server_owned_field: canary},
        details=True,
    )
    stripped = _strip_admin_only_fields_from_health_result({"healthy_endpoints": [cleaned], "unhealthy_endpoints": []})

    assert stripped["healthy_endpoints"][0]["model"] == "anthropic/claude-sonnet-5"
    assert server_owned_field not in stripped["healthy_endpoints"][0]
    assert canary not in str(stripped)


@pytest.mark.parametrize("secret_field", sorted(WIF_SECRET_BEARING_KEYS))
def test_no_federation_secret_reaches_even_an_admin_health_entry(secret_field: str):
    """A proxy admin is allowed to read which identity a deployment federates as, but never the
    token, key, or reference it federates with, so these fields drop at the health-check layer
    ahead of any per-caller stripping. Reading the same set the drop list is built from is what
    catches a new secret-bearing field that was only ever added to the admin-gated half."""
    from litellm.proxy.health_check import clean_endpoint_data

    canary = f"CANARY-{secret_field}-VALUE"
    cleaned = clean_endpoint_data(
        {"model": "anthropic/claude-sonnet-5", secret_field: canary},
        details=True,
    )

    assert cleaned["model"] == "anthropic/claude-sonnet-5"
    assert secret_field not in cleaned
    assert canary not in str(cleaned)


@pytest.mark.asyncio
async def test_health_endpoint_warns_when_scoped_models_lack_model_id():
    """
    When a scoped key's accessible models exist on the proxy but none of the
    matching deployments expose a ``model_info.id``, the cache filter drops
    everything. The response should include a structured ``warnings`` field
    so the caller can distinguish "no deployments configured" from
    "deployments excluded due to missing model_info.id".
    """
    from fastapi import Response

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    full_model_list = [
        {
            "model_name": "model-a",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "https://example-a.test",
            },
            # Intentionally no model_info.id — this is the misconfiguration
            # the warnings field is meant to flag.
            "model_info": {},
        },
    ]
    cached_results = {
        "healthy_endpoints": [
            {
                "model": "openai/gpt-4o",
                "model_id": "id-a",
                "api_base": "https://example-a.test",
            },
        ],
        "unhealthy_endpoints": [],
        "healthy_count": 1,
        "unhealthy_count": 0,
    }
    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-user-key",
        models=["model-a"],
    )

    with (
        patch("litellm.proxy.proxy_server.llm_model_list", full_model_list),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.use_background_health_checks", True),
        patch("litellm.proxy.proxy_server.user_model", None),
        patch("litellm.proxy.proxy_server.health_check_results", cached_results),
        patch("litellm.proxy.proxy_server.health_check_details", True),
        patch("litellm.proxy.proxy_server.health_check_concurrency", 1),
    ):
        result = await health_endpoint(
            response=Response(),
            user_api_key_dict=user_api_key_dict,
            model=None,
            model_id=None,
        )

    assert result["healthy_count"] == 0
    assert result["unhealthy_count"] == 0
    assert "warnings" in result, (
        "empty cache result must surface a warnings field so the caller "
        "can distinguish 'no deployments' from 'deployments excluded'"
    )
    assert any("model_info.id" in w for w in result["warnings"])


@pytest.mark.asyncio
async def test_health_endpoint_blocks_cross_scope_model_id_under_background_cache():
    """
    A non-admin scoped to model-a must not be able to read model-b's cached
    health entry by guessing its model_id. Before the fix,
    _resolve_targeted_model_ids returned {model_id} unconditionally, so the
    cache filter was driven by an unvalidated ID and the global cache
    leaked id-b's entry to the caller.
    """
    from fastapi import HTTPException, Response

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    full_model_list = [
        {
            "model_name": "model-a",
            "litellm_params": {"model": "openai/gpt-4o"},
            "model_info": {"id": "id-a"},
        },
        {
            "model_name": "model-b",  # caller has no access
            "litellm_params": {"model": "openai/gpt-4o"},
            "model_info": {"id": "id-b"},
        },
    ]

    cached_results = {
        "healthy_endpoints": [
            {
                "model": "openai/gpt-4o",
                "model_id": "id-b",
                "api_base": "https://leaky-internal.test",
            },
        ],
        "unhealthy_endpoints": [],
        "healthy_count": 1,
        "unhealthy_count": 0,
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-scoped",
        models=["model-a"],
    )

    response = Response()
    with (
        patch("litellm.proxy.proxy_server.llm_model_list", full_model_list),
        # llm_router None here means the model_id 404 lookup short-circuits;
        # we patch _llm_model_list directly instead to drive the cache path.
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.use_background_health_checks", True),
        patch("litellm.proxy.proxy_server.user_model", None),
        patch("litellm.proxy.proxy_server.health_check_results", cached_results),
        patch("litellm.proxy.proxy_server.health_check_details", True),
        patch("litellm.proxy.proxy_server.health_check_concurrency", 1),
    ):
        # Calling with model="model-b" rather than model_id="id-b" because
        # the model_id branch raises 404 when llm_router is None. The bug
        # being verified is the same: a target outside the caller's scoped
        # model_list is refused before the cache is read.
        with pytest.raises(HTTPException) as refused:
            await health_endpoint(
                response=response,
                user_api_key_dict=user_api_key_dict,
                model="model-b",
                model_id=None,
            )

    assert refused.value.status_code == 403
    assert "leaky-internal.test" not in str(refused.value.detail)


@pytest.mark.asyncio
async def test_health_endpoint_503_for_targeted_unhealthy_model_under_background_cache_admin():
    """
    With background_health_checks enabled, an admin calling /health?model=foo
    must get 503 when foo specifically has zero healthy endpoints — even if
    other unrelated models in the cache are healthy. Without the cache-path
    filter, the global healthy_count would mask the targeted failure.
    """
    from fastapi import Response

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    full_model_list = [
        {
            "model_name": "model-a",  # the unhealthy target
            "litellm_params": {"model": "openai/gpt-4o"},
            "model_info": {"id": "id-a"},
        },
        {
            "model_name": "model-b",  # an unrelated healthy model
            "litellm_params": {"model": "openai/gpt-4o"},
            "model_info": {"id": "id-b"},
        },
    ]

    cached_results = {
        "healthy_endpoints": [
            {"model": "openai/gpt-4o", "model_id": "id-b"},
        ],
        "unhealthy_endpoints": [
            {"model": "openai/gpt-4o", "model_id": "id-a", "error": "boom"},
        ],
        "healthy_count": 1,
        "unhealthy_count": 1,
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    response = Response()
    with (
        patch("litellm.proxy.proxy_server.llm_model_list", full_model_list),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.use_background_health_checks", True),
        patch("litellm.proxy.proxy_server.user_model", None),
        patch("litellm.proxy.proxy_server.health_check_results", cached_results),
        patch("litellm.proxy.proxy_server.health_check_details", True),
        patch("litellm.proxy.proxy_server.health_check_concurrency", 1),
    ):
        result = await health_endpoint(
            response=response,
            user_api_key_dict=user_api_key_dict,
            model="model-a",
            model_id=None,
        )

    assert response.status_code == 503
    # Body must be scoped to the targeted model — not the global cache.
    assert result["healthy_count"] == 0
    assert result["unhealthy_count"] == 1
    returned_ids = {ep["model_id"] for ep in result.get("unhealthy_endpoints", [])}
    assert returned_ids == {"id-a"}


@pytest.mark.asyncio
async def test_health_endpoint_returns_503_when_requested_model_has_no_healthy_endpoints():
    """
    /health?model=foo must return 503 when the targeted model resolves but
    has zero healthy endpoints. Body shape stays the same so existing
    parsers still work; only the HTTP status changes.
    """
    from fastapi import Response

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    full_model_list = [
        {
            "model_name": "model-a",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "https://example-a.test",
            },
            "model_info": {"id": "id-a"},
        },
    ]

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    async def fake_perform(**kwargs):
        return {
            "healthy_endpoints": [],
            "unhealthy_endpoints": [
                {
                    "model": "openai/gpt-4o",
                    "model_id": "id-a",
                    "error": "boom",
                }
            ],
            "healthy_count": 0,
            "unhealthy_count": 1,
        }

    response = Response()
    with (
        patch("litellm.proxy.proxy_server.llm_model_list", full_model_list),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.use_background_health_checks", False),
        patch("litellm.proxy.proxy_server.user_model", None),
        patch("litellm.proxy.proxy_server.health_check_results", {}),
        patch("litellm.proxy.proxy_server.health_check_details", True),
        patch("litellm.proxy.proxy_server.health_check_concurrency", 1),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save",
            side_effect=fake_perform,
        ),
    ):
        result = await health_endpoint(
            response=response,
            user_api_key_dict=user_api_key_dict,
            model="model-a",
            model_id=None,
        )

    assert response.status_code == 503
    assert result["healthy_count"] == 0
    assert result["unhealthy_count"] == 1


@pytest.mark.asyncio
async def test_health_endpoint_returns_200_when_requested_model_has_healthy_endpoints():
    """
    /health?model=foo with a healthy endpoint must keep returning the
    default 200. Verifies the 503 path doesn't fire when healthy_count > 0.
    """
    from fastapi import Response

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    full_model_list = [
        {
            "model_name": "model-a",
            "litellm_params": {"model": "openai/gpt-4o"},
            "model_info": {"id": "id-a"},
        },
    ]

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    async def fake_perform(**kwargs):
        return {
            "healthy_endpoints": [{"model": "openai/gpt-4o", "model_id": "id-a"}],
            "unhealthy_endpoints": [],
            "healthy_count": 1,
            "unhealthy_count": 0,
        }

    response = Response()
    # Default Response() exposes status_code as None; the endpoint should
    # leave it alone for the healthy path.
    with (
        patch("litellm.proxy.proxy_server.llm_model_list", full_model_list),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.use_background_health_checks", False),
        patch("litellm.proxy.proxy_server.user_model", None),
        patch("litellm.proxy.proxy_server.health_check_results", {}),
        patch("litellm.proxy.proxy_server.health_check_details", True),
        patch("litellm.proxy.proxy_server.health_check_concurrency", 1),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save",
            side_effect=fake_perform,
        ),
    ):
        await health_endpoint(
            response=response,
            user_api_key_dict=user_api_key_dict,
            model="model-a",
            model_id=None,
        )

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_health_endpoint_no_model_param_returns_200_even_when_zero_healthy():
    """
    The non-targeted /health (no model / model_id query) preserves the
    legacy 200 behavior even when healthy_count == 0. Existing K8s probes
    and dashboards depend on this; only the targeted call became 5xx-aware.
    """
    from fastapi import Response

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    full_model_list = [
        {
            "model_name": "model-a",
            "litellm_params": {"model": "openai/gpt-4o"},
            "model_info": {"id": "id-a"},
        },
    ]

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    async def fake_perform(**kwargs):
        return {
            "healthy_endpoints": [],
            "unhealthy_endpoints": [{"model": "openai/gpt-4o", "model_id": "id-a", "error": "boom"}],
            "healthy_count": 0,
            "unhealthy_count": 1,
        }

    response = Response()
    with (
        patch("litellm.proxy.proxy_server.llm_model_list", full_model_list),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.use_background_health_checks", False),
        patch("litellm.proxy.proxy_server.user_model", None),
        patch("litellm.proxy.proxy_server.health_check_results", {}),
        patch("litellm.proxy.proxy_server.health_check_details", True),
        patch("litellm.proxy.proxy_server.health_check_concurrency", 1),
        patch(
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save",
            side_effect=fake_perform,
        ),
    ):
        # Pass model=None, model_id=None explicitly: when invoked through
        # FastAPI, the Query(None) defaults resolve to None, but direct
        # function calls in unit tests receive Query() sentinel objects
        # (which are truthy). The explicit None mirrors production routing.
        await health_endpoint(
            response=response,
            user_api_key_dict=user_api_key_dict,
            model=None,
            model_id=None,
        )

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_health_readiness_returns_503_when_db_disconnected():
    """
    When a Prisma client is configured but its health_check fails, the
    readiness probe should mark the worker as unhealthy via the HTTP
    status — not just a body field — so K8s removes the pod from the
    Service endpoints.
    """
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_readiness

    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock(side_effect=PrismaError("nope"))
    mock_prisma.attempt_db_reconnect = AsyncMock(side_effect=Exception("still nope"))

    _health_endpoints_module.db_health_cache = {
        "status": "unknown",
        "last_updated": datetime.now() - timedelta(seconds=60),
    }

    response = Response()
    result = await health_readiness(response=response, database=_database(mock_prisma))

    assert response.status_code == 503
    assert result == {"status": "healthy", "db": "disconnected"}


@pytest.mark.asyncio
async def test_health_readiness_returns_200_when_db_down_and_allow_requests_on_db_unavailable():
    """
    Regression test for https://github.com/BerriAI/litellm/issues/34934.

    allow_requests_on_db_unavailable keeps the proxy serving through a DB
    outage, so the readiness probe must keep the pod in rotation (200) and
    report the DB state through the body, not the status code. Otherwise
    K8s pulls every replica before the request-layer fail-open can run.
    """
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_readiness

    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock(side_effect=PrismaError("nope"))
    mock_prisma.attempt_db_reconnect = AsyncMock(side_effect=Exception("still nope"))

    _health_endpoints_module.db_health_cache = {
        "status": "unknown",
        "last_updated": datetime.now() - timedelta(seconds=60),
    }

    response = Response()
    with (
        patch.dict(  # test-quality-ok: the fail-open flag lives in the proxy-global general_settings; no injection seam
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": True},
        )
    ):
        result = await health_readiness(response=response, database=_database(mock_prisma))

    assert response.status_code == 200
    assert result == {"status": "healthy", "db": "disconnected"}


@pytest.mark.asyncio
async def test_health_readiness_details_returns_200_when_db_down_and_allow_requests_on_db_unavailable():
    """
    The detailed readiness payload (public via
    allow_public_health_readiness_details, or /health/readiness/details)
    must honor the same flag so probes pointed at it also stay 200.
    """
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import (
        _get_health_readiness_details,
    )

    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock(side_effect=PrismaError("nope"))
    mock_prisma.attempt_db_reconnect = AsyncMock(side_effect=Exception("still nope"))

    _health_endpoints_module.db_health_cache = {
        "status": "unknown",
        "last_updated": datetime.now() - timedelta(seconds=60),
    }

    response = Response()
    with (
        patch.dict(  # test-quality-ok: the fail-open flag lives in the proxy-global general_settings; no injection seam
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": True},
        )
    ):
        result = await _get_health_readiness_details(_database(mock_prisma), response=response)

    assert response.status_code == 200
    assert result["db"] == "disconnected"


@pytest.fixture
def _clear_db_lookup_stall() -> Iterator[None]:
    from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker

    db_lookup_stall_tracker.clear()
    yield
    db_lookup_stall_tracker.clear()


def _connected_prisma() -> MagicMock:
    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock(return_value=True)
    return mock_prisma


def _forget_db_health_cache() -> None:
    _health_endpoints_module.db_health_cache = {
        "status": "unknown",
        "last_updated": datetime.now() - timedelta(seconds=60),
    }


@pytest.fixture
def _rust_pool_ping() -> AsyncMock:
    return AsyncMock()


def _database(prisma: MagicMock, rust_pool_ping: AsyncMock | None = None) -> Database:
    return Database(prisma=prisma, native=None if rust_pool_ping is None else MagicMock(health_check=rust_pool_ping))


@pytest.mark.asyncio
async def test_health_readiness_returns_503_when_only_the_rust_pool_is_unreachable(_rust_pool_ping: AsyncMock) -> None:
    """Key reads run on the Rust pool, so a pod whose Prisma client answers while that pool cannot connect
    fails every authenticated request and must leave rotation."""
    prisma: Final = _connected_prisma()
    prisma.attempt_db_reconnect = AsyncMock(return_value=True)
    _forget_db_health_cache()
    _rust_pool_ping.side_effect = RustDatabaseFailure("connection refused")

    response: Final = Response()
    result: Final = await health_readiness(response=response, database=_database(prisma, _rust_pool_ping))

    assert (response.status_code, result) == (503, {"status": "healthy", "db": "disconnected"})
    prisma.attempt_db_reconnect.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_unreachable_pool_warning_follows_the_database_facility_level(
    _rust_pool_ping: AsyncMock, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm._logging import verbose_db_logger

    _rust_pool_ping.side_effect = RustDatabaseFailure("connection refused")
    caplog.set_level(logging.WARNING)

    def unreachable_pool_warnings() -> list[str]:
        return [record.name for record in caplog.records if "pool is unreachable" in record.getMessage()]

    _forget_db_health_cache()
    verbose_db_logger.setLevel(logging.ERROR)
    try:
        await _db_health_readiness_check(_database(_connected_prisma(), _rust_pool_ping))
    finally:
        verbose_db_logger.setLevel(logging.NOTSET)
    assert unreachable_pool_warnings() == []

    _forget_db_health_cache()
    await _db_health_readiness_check(_database(_connected_prisma(), _rust_pool_ping))
    assert unreachable_pool_warnings() == ["LiteLLM Proxy"]


@pytest.mark.asyncio
async def test_db_health_stays_disconnected_when_the_rust_pool_ping_outlasts_its_timeout(
    _rust_pool_ping: AsyncMock,
) -> None:
    prisma: Final = _connected_prisma()
    _forget_db_health_cache()
    _rust_pool_ping.side_effect = TimeoutError

    result: Final = await _db_health_readiness_check(_database(prisma, _rust_pool_ping))

    assert result["status"] == "disconnected"
    _rust_pool_ping.assert_awaited_once()


@pytest.mark.asyncio
async def test_db_health_stays_disconnected_when_prisma_reconnects_but_the_rust_pool_is_unreachable(
    _rust_pool_ping: AsyncMock,
) -> None:
    prisma: Final = MagicMock()
    prisma.health_check = AsyncMock(side_effect=[httpx.ConnectError("All connection attempts failed"), None])
    prisma.attempt_db_reconnect = AsyncMock(return_value=True)
    _forget_db_health_cache()
    _rust_pool_ping.side_effect = RustDatabaseFailure("connection refused")

    result: Final = await _db_health_readiness_check(_database(prisma, _rust_pool_ping))

    assert result["status"] == "disconnected"
    assert prisma.health_check.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_first", (False, True))
@pytest.mark.usefixtures("_clear_db_lookup_stall")
async def test_overlapping_readiness_checks_share_one_rust_pool_ping(
    _rust_pool_ping: AsyncMock, cancel_first: bool
) -> None:
    started, finish, joined = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def ping() -> None:
        started.set()
        await finish.wait()

    database: Final = _database(_connected_prisma(), _rust_pool_ping)

    async def next_probe() -> object:
        joined.set()
        return await health_readiness(Response(), database)

    _rust_pool_ping.side_effect = ping
    _forget_db_health_cache()

    first: Final = asyncio.create_task(health_readiness(Response(), database))
    await asyncio.wait_for(started.wait(), timeout=2)
    second: Final = asyncio.create_task(next_probe())
    await joined.wait()
    if cancel_first:
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    finish.set()
    assert await second == {"status": "healthy", "db": "connected"}
    if not cancel_first:
        assert await first == {"status": "healthy", "db": "connected"}

    _rust_pool_ping.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clear_db_lookup_stall")
async def test_readiness_reuses_a_failed_rust_ping_briefly_then_checks_recovery(
    _rust_pool_ping: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 1, 1)

    class Clock(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return now

    monkeypatch.setattr(_health_endpoints_module, "datetime", Clock)
    monkeypatch.setattr(_health_endpoints_module, "db_health_cache", {"status": "unknown", "last_updated": now})
    _rust_pool_ping.side_effect = (RustDatabaseFailure("connection refused"), None)

    database: Final = _database(_connected_prisma(), _rust_pool_ping)
    failed, cached, recovered = Response(), Response(), Response()
    first: Final = await health_readiness(failed, database)
    now += timedelta(seconds=1)
    second: Final = await health_readiness(cached, database)
    now += timedelta(seconds=1)
    third: Final = await health_readiness(recovered, database)

    assert (failed.status_code, first["db"], cached.status_code, second["db"], recovered.status_code, third["db"]) == (
        503,
        "disconnected",
        503,
        "disconnected",
        200,
        "connected",
    )
    assert _rust_pool_ping.await_count == 2


@pytest.mark.asyncio
async def test_health_readiness_returns_503_stalled_after_a_db_lookup_deadline_hit(_clear_db_lookup_stall):
    """The incident's readiness stayed green while every request sat parked on the
    database: the probe's own ping is a fresh connection that answers fine. A lookup
    that hit its deadline inside the stall window must take the pod out of rotation."""
    from fastapi import Response

    from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker
    from litellm.proxy.health_endpoints._health_endpoints import health_readiness

    _forget_db_health_cache()
    db_lookup_stall_tracker.record_hit()

    response = Response()
    result = await health_readiness(response=response, database=_database(_connected_prisma()))

    assert response.status_code == 503
    assert result == {"status": "healthy", "db": "stalled"}


@pytest.mark.asyncio
async def test_health_readiness_details_returns_503_stalled_after_a_db_lookup_deadline_hit(_clear_db_lookup_stall):
    from fastapi import Response

    from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker
    from litellm.proxy.health_endpoints._health_endpoints import _get_health_readiness_details

    _forget_db_health_cache()
    db_lookup_stall_tracker.record_hit()

    response = Response()
    result = await _get_health_readiness_details(_database(_connected_prisma()), response=response)

    assert response.status_code == 503
    assert result["db"] == "stalled"


@pytest.mark.asyncio
async def test_health_readiness_stays_200_with_stalled_body_when_requests_are_allowed_on_db_unavailable(
    _clear_db_lookup_stall,
):
    """The fail-open deployment keeps serving through a stalled database, so the pod
    must stay in rotation and report the stall through the body, exactly as it does
    for a disconnected one."""
    from fastapi import Response

    from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker
    from litellm.proxy.health_endpoints._health_endpoints import health_readiness

    _forget_db_health_cache()
    db_lookup_stall_tracker.record_hit()

    response = Response()
    with (
        patch.dict(  # test-quality-ok: the fail-open flag lives in the proxy-global general_settings; no injection seam
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": True},
        )
    ):
        result = await health_readiness(response=response, database=_database(_connected_prisma()))

    assert response.status_code == 200
    assert result == {"status": "healthy", "db": "stalled"}


@pytest.mark.asyncio
@pytest.mark.parametrize("hit_recorded", [False, True])
async def test_health_readiness_reports_connected_without_a_stall_inside_the_window(
    _clear_db_lookup_stall, hit_recorded: bool
):
    """No deadline hit, or a window of 0 (the opt-out), keeps the ordinary connected
    answer, so a healthy pod never leaves rotation over the stall check."""
    from fastapi import Response

    from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker
    from litellm.proxy.health_endpoints._health_endpoints import health_readiness

    _forget_db_health_cache()
    if hit_recorded:
        db_lookup_stall_tracker.record_hit()

    response = Response()
    with patch(  # test-quality-ok: lowers the module-level stall window to its opt-out value for the recorded-hit case
        "litellm.proxy.health_endpoints._health_endpoints.PROXY_DB_LOOKUP_STALL_WINDOW_SECONDS",
        0.0 if hit_recorded else 30.0,
    ):
        result = await health_readiness(response=response, database=_database(_connected_prisma()))

    assert response.status_code == 200
    assert result == {"status": "healthy", "db": "connected"}


@pytest.mark.asyncio
async def test_db_health_readiness_check_bounds_hung_health_check():
    """
    A connection that hangs mid-failover must not stall the probe past the
    kubelet's timeoutSeconds; the DB round-trip is bounded and reported as
    disconnected instead.
    """
    from litellm.proxy.health_endpoints._health_endpoints import (
        _db_health_readiness_check,
    )

    async def hang():
        await asyncio.sleep(60)

    mock_prisma = MagicMock()
    mock_prisma.health_check = hang
    mock_prisma.attempt_db_reconnect = AsyncMock(side_effect=Exception("still down"))

    _health_endpoints_module.db_health_cache = {
        "status": "unknown",
        "last_updated": datetime.now() - timedelta(seconds=60),
    }

    with patch(  # test-quality-ok: lowers the module-level probe timeout so the hung-call test finishes fast
        "litellm.proxy.health_endpoints._health_endpoints.DB_READINESS_CHECK_TIMEOUT_SECONDS",
        0.05,
    ):
        start = time.monotonic()
        result = await _db_health_readiness_check(_database(mock_prisma))
        elapsed = time.monotonic() - start

    assert result["status"] == "disconnected"
    assert elapsed < 5


@pytest.mark.asyncio
async def test_db_health_readiness_check_overall_deadline_bounds_hung_reconnect():
    """
    The whole probe-path DB check (initial check + reconnect + re-check,
    including reconnect lock waits) runs under one deadline, so a reconnect
    that hangs on the lock still returns disconnected within the deadline.
    """
    from litellm.proxy.health_endpoints._health_endpoints import (
        _db_health_readiness_check,
    )

    async def hang(**kwargs):
        await asyncio.sleep(60)

    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock(side_effect=httpx.ConnectError("down"))
    mock_prisma.attempt_db_reconnect = hang

    _health_endpoints_module.db_health_cache = {
        "status": "unknown",
        "last_updated": datetime.now() - timedelta(seconds=60),
    }

    with patch(  # test-quality-ok: lowers the module-level probe timeout so the hung-call test finishes fast
        "litellm.proxy.health_endpoints._health_endpoints.DB_READINESS_PROBE_DEADLINE_SECONDS",
        0.05,
    ):
        start = time.monotonic()
        result = await _db_health_readiness_check(_database(mock_prisma))
        elapsed = time.monotonic() - start

    assert result["status"] == "disconnected"
    assert elapsed < 5


@pytest.mark.asyncio
async def test_health_readiness_returns_200_when_db_connected():
    """Happy path: connected DB keeps the legacy 200."""
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_readiness

    mock_prisma = MagicMock()
    mock_prisma.health_check = AsyncMock()

    _health_endpoints_module.db_health_cache = {
        "status": "unknown",
        "last_updated": datetime.now() - timedelta(seconds=60),
    }

    response = Response()
    result = await health_readiness(response=response, database=_database(mock_prisma))

    assert response.status_code == 200
    assert result == {"status": "healthy", "db": "connected"}


@pytest.mark.asyncio
async def test_health_readiness_returns_200_when_no_db_configured():
    """
    `prisma_client is None` means the operator chose not to use a DB. That
    is a valid configuration — the worker should still report ready. We
    only flip to 503 when a DB *was* configured but is unreachable.
    """
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_readiness

    response = Response()
    result = await health_readiness(response=response, database=None)

    assert response.status_code == 200
    assert result == {"status": "healthy", "db": "Not connected"}


def test_clean_endpoint_data_strips_credentials_keeps_routing_fields():
    """
    _clean_endpoint_data() drops credentials but leaves api_base /
    api_version intact — the per-caller hide/show happens in the endpoint
    layer based on user role, not in the cleaning helper. This guarantees
    proxy admins continue to see those fields in the /health response.
    """
    from litellm.proxy.health_check import clean_endpoint_data

    raw = {
        "model": "openai/gpt-4o",
        "api_key": "sk-test",
        "api_base": "https://example.test/v1",
        "api_version": "2024-10-21",
        "aws_access_key_id": "AKIAEXAMPLE",
    }

    cleaned = clean_endpoint_data(raw, details=True)

    assert "api_key" not in cleaned
    assert "aws_access_key_id" not in cleaned
    assert cleaned.get("api_base") == "https://example.test/v1"
    assert cleaned.get("api_version") == "2024-10-21"


def test_clean_endpoint_data_strips_extra_headers_and_aws_session_token():
    """
    gh-36898: GET /health must not leak provider credentials that live in
    `extra_headers` / `headers` / `aws_session_token`. Before the fix these
    were returned in plaintext (api_key was stripped, but these were not).
    """
    from litellm.proxy.health_check import clean_endpoint_data

    raw = {
        "model": "openai/gpt-4o",
        "api_base": "https://example.test/v1",
        "extra_headers": {
            "Authorization": "Bearer CANARY_EXTRA_HEADERS_AUTHORIZATION",
            "x-goog-api-key": "CANARY_X_GOOG_API_KEY_VALUE",
            "api-key": "CANARY_AZURE_STYLE_API_KEY",
        },
        "headers": {"X-Custom": "CANARY_HEADER_VALUE"},
        "aws_session_token": "CANARY_AWS_SESSION_TOKEN_VALUE",
    }

    cleaned = clean_endpoint_data(raw, details=True)

    assert "extra_headers" not in cleaned
    assert "headers" not in cleaned
    assert "aws_session_token" not in cleaned
    assert cleaned.get("api_base") == "https://example.test/v1"


@pytest.mark.parametrize(
    "credential_field",
    [
        "api_key",
        "client_secret",
        "azure_ad_token",
        "azure_username",
        "azure_password",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "aws_web_identity_token",
        "anthropic_identity_token",
        "anthropic_issuer_signing_key_ref",
        "anthropic_keycloak_client_secret_ref",
        "anthropic_identity_token_file",
        "openai_identity_token_file",
        "github_copilot_app_private_key",
        "github_copilot_app_private_key_ref",
        "vertex_credentials",
        "vertex_ai_credentials",
        "extra_headers",
        "headers",
    ],
)
@pytest.mark.parametrize("details", [True, False, None])
def test_clean_endpoint_data_never_displays_credential_fields(credential_field, details):
    """
    LIT-6239 / gh-36898: /health entries, healthy and unhealthy alike, must never
    carry credential-bearing litellm_params, with or without details.
    """
    from litellm.proxy.health_check import clean_endpoint_data

    canary = f"CANARY-{credential_field}-VALUE"
    cleaned = clean_endpoint_data(
        {
            "model": "azure/gpt-5-mini",
            "api_base": "https://example.test/v1",
            credential_field: canary,
        },
        details=details,
    )

    assert credential_field not in cleaned
    assert canary not in str(cleaned)


async def _live_probed_model_ids(
    model_list: Sequence[Mapping[str, object]],
    user_api_key_dict: UserAPIKeyAuth,
    model: str | None = None,
    llm_router: Router | None = None,
    prisma_client: object = None,
) -> set[str]:
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    captured: dict = {}

    async def fake_perform(**kwargs):
        captured["model_list"] = kwargs["model_list"]
        return {"healthy_endpoints": [], "unhealthy_endpoints": [], "healthy_count": 0, "unhealthy_count": 0}

    with (
        _proxy_health_globals(model_list, llm_router or _router_for(model_list), prisma_client=prisma_client),
        patch(  # test-quality-ok: the model list handed to the probe is the assertion; no injection seam
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save",
            side_effect=fake_perform,
        ),
    ):
        await health_endpoint(response=Response(), user_api_key_dict=user_api_key_dict, model=model, model_id=None)

    return {m["model_info"]["id"] for m in captured["model_list"]}


@pytest.mark.asyncio
async def test_health_endpoint_hides_another_teams_deployment_behind_a_shared_access_group():
    """
    Expanding an access group must not reach past the team boundary: a
    team-a key holding the group name may not probe team-b's deployment even
    though that deployment sits in the same group.
    """
    probed = await _live_probed_model_ids(
        _TEAM_MODEL_LIST,
        UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-group"], team_id="team-a"),
    )

    assert probed == {"id-bedrock"}


@pytest.mark.asyncio
async def test_health_endpoint_hides_team_deployments_from_a_key_with_no_team():
    """
    Routing never serves a team-owned deployment to a caller without a team
    (``filter_team_based_models``), so a team-less access-group key must not
    probe team-b's deployment with team-b's credentials either.
    """
    probed = await _live_probed_model_ids(
        _TEAM_MODEL_LIST,
        UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-group"], team_id=None),
    )

    assert probed == {"id-bedrock"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "expected_ids"),
    [(None, {"id-bedrock"}), ("team-a", {"id-bedrock"}), ("team-b", {"id-bedrock", "id-team-b"})],
)
async def test_health_endpoint_keeps_an_unrestricted_non_admin_key_to_its_own_team(team_id, expected_ids):
    """
    A key with no model restriction is still bound by routing's team rule:
    it may probe global deployments and its own team's, never another team's.
    """
    probed = await _live_probed_model_ids(
        _TEAM_MODEL_LIST,
        UserAPIKeyAuth(api_key="hashed-test-key", models=[], team_id=team_id),
    )

    assert probed == expected_ids


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "allowed"), [("bedrock-nova", True), ("bedrock-nova_team-b_9f2c", False)])
async def test_health_scope_lets_a_teamless_key_owners_access_group_reach_only_deployments_no_team_owns(
    model: str, allowed: bool
):
    from litellm.proxy.health_endpoints._health_endpoints import _key_may_call_model

    may_call: Final = await _key_may_call_model(
        model,
        UserAPIKeyAuth(api_key="hashed-test-key", models=[], user_id="health-scope-owner"),
        LiteLLM_UserTable(user_id="health-scope-owner", models=["bedrock-group"]),
        _router_for(_TEAM_MODEL_LIST),
    )

    assert may_call is allowed


@pytest.mark.asyncio
async def test_health_endpoint_lets_a_proxy_admin_probe_every_teams_deployment():
    probed = await _live_probed_model_ids(
        _TEAM_MODEL_LIST,
        UserAPIKeyAuth(api_key="hashed-test-key", models=[], user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert probed == {"id-bedrock", "id-team-b"}


@pytest.mark.asyncio
async def test_health_endpoint_keeps_an_unrestricted_non_admin_key_to_its_own_team_on_background_cache_path():
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _TEAM_MODEL_LIST,
        _router_for(_TEAM_MODEL_LIST),
        use_background_health_checks=True,
        health_check_results=_TEAM_CACHED_RESULTS,
    ):
        result = await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=[], team_id="team-a"),
            model=None,
            model_id=None,
        )

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == ["id-bedrock"]
    assert result["healthy_count"] == 1


@pytest.mark.asyncio
async def test_health_endpoint_shows_a_teams_own_deployment_by_its_public_name():
    """
    A team key names its team deployment by ``team_public_model_name``, while
    the proxy model list carries the internal ``<name>_<team_id>_<uuid>``
    name; the deployment must still be probed for its own team.
    """
    probed = await _live_probed_model_ids(
        _TEAM_MODEL_LIST,
        UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-nova"], team_id="team-b"),
    )

    assert probed == {"id-bedrock", "id-team-b"}


@pytest.mark.asyncio
async def test_health_endpoint_hides_another_teams_deployment_on_background_cache_path():
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _TEAM_MODEL_LIST,
        _router_for(_TEAM_MODEL_LIST),
        use_background_health_checks=True,
        health_check_results=_TEAM_CACHED_RESULTS,
    ):
        result = await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-group"], team_id="team-a"),
            model=None,
            model_id=None,
        )

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == ["id-bedrock"]
    assert result["healthy_count"] == 1


@pytest.mark.asyncio
async def test_health_endpoint_refuses_a_targeted_deployment_outside_the_callers_scope_on_live_path():
    """
    A scoped key asking for a deployment it may not see must get a 403 and no
    probe at all: probing the rest of its scope instead would report another
    deployment's health under the requested id and store it as such.
    """
    from fastapi import HTTPException, Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    fake_perform = AsyncMock()

    with (
        _proxy_health_globals(_TEAM_MODEL_LIST, _router_for(_TEAM_MODEL_LIST)),
        patch(  # test-quality-ok: the probe must never run; no injection seam
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save",
            fake_perform,
        ),
        pytest.raises(HTTPException) as excinfo,
    ):
        await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-group"], team_id=None),
            model=None,
            model_id="id-team-b",
        )

    assert excinfo.value.status_code == 403
    fake_perform.assert_not_awaited()


@pytest.mark.asyncio
async def test_health_endpoint_refuses_a_targeted_deployment_outside_the_callers_scope_on_background_cache_path():
    from fastapi import HTTPException, Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with (
        _proxy_health_globals(
            _TEAM_MODEL_LIST,
            _router_for(_TEAM_MODEL_LIST),
            use_background_health_checks=True,
            health_check_results=_TEAM_CACHED_RESULTS,
        ),
        pytest.raises(HTTPException) as excinfo,
    ):
        await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-group"], team_id="team-a"),
            model="bedrock-nova_team-b_9f2c",
            model_id=None,
        )

    assert excinfo.value.status_code == 403


@pytest.mark.asyncio
async def test_health_endpoint_hides_team_deployments_from_a_key_with_no_team_on_background_cache_path():
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _TEAM_MODEL_LIST,
        _router_for(_TEAM_MODEL_LIST),
        use_background_health_checks=True,
        health_check_results=_TEAM_CACHED_RESULTS,
    ):
        result = await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-group"], team_id=None),
            model=None,
            model_id=None,
        )

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == ["id-bedrock"]
    assert result["healthy_count"] == 1


_TEAM_ONLY_MODEL_LIST = [_TEAM_MODEL_LIST[1]]
_BARE_NAME_MODEL_LIST = [
    {"model_name": "gpt-5.4-nano", "litellm_params": {"model": "gpt-5.4-nano"}, "model_info": {"id": "id-nano"}},
    {
        "model_name": "gpt-5.4-nano_team-b_7c3d",
        "litellm_params": {"model": "gpt-5.4-nano"},
        "model_info": {"id": "id-nano-team-b", "team_id": "team-b", "team_public_model_name": "gpt-5.4-nano"},
    },
]
_BARE_NAME_CACHED_RESULTS = {
    "healthy_endpoints": [
        {"model": "gpt-5.4-nano", "model_id": "id-nano"},
        {"model": "gpt-5.4-nano", "model_id": "id-nano-team-b"},
    ],
    "unhealthy_endpoints": [],
    "healthy_count": 2,
    "unhealthy_count": 0,
}


@pytest.mark.asyncio
async def test_health_endpoint_probes_a_team_only_deployment_by_its_public_name_on_live_path():
    """
    A team key targets its deployment by ``team_public_model_name``; when that
    name resolves to nothing but the team deployment, the probe must run rather
    than 403 as if the key were out of scope.
    """
    probed = await _live_probed_model_ids(
        _TEAM_ONLY_MODEL_LIST,
        UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-nova"], team_id="team-b"),
        model="bedrock-nova",
    )

    assert probed == {"id-team-b"}


@pytest.mark.asyncio
async def test_health_endpoint_returns_a_team_only_deployment_by_its_public_name_on_background_cache_path():
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _TEAM_ONLY_MODEL_LIST,
        _router_for(_TEAM_ONLY_MODEL_LIST),
        use_background_health_checks=True,
        health_check_results=_TEAM_CACHED_RESULTS,
    ):
        result = await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-nova"], team_id="team-b"),
            model="bedrock-nova",
            model_id=None,
        )

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == ["id-team-b"]


@pytest.mark.asyncio
async def test_health_endpoint_returns_only_the_owning_teams_copy_behind_a_shared_public_name_on_cache_path():
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _TEAM_MODEL_LIST,
        _router_for(_TEAM_MODEL_LIST),
        use_background_health_checks=True,
        health_check_results=_TEAM_CACHED_RESULTS,
    ):
        result = await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-nova"], team_id="team-b"),
            model="bedrock-nova",
            model_id=None,
        )

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == ["id-team-b"]


async def _live_narrowed_model_ids(
    model_list: Sequence[Mapping[str, object]],
    user_api_key_dict: UserAPIKeyAuth,
    model: str | None = None,
    model_id: str | None = None,
    llm_router: Router | None = None,
) -> set[str]:
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    async def fake_probe(model_list, details=True, max_concurrency=None, instrumentation_context=None):
        probed = [{"model": m["litellm_params"]["model"], "model_id": m["model_info"]["id"]} for m in model_list]
        return probed, [], {}

    with (
        _proxy_health_globals(model_list, llm_router or _router_for(model_list)),
        patch(  # test-quality-ok: the probe is the provider edge; which deployments reach it is the assertion
            "litellm.proxy.health_check._perform_health_check", side_effect=fake_probe
        ),
    ):
        result = await health_endpoint(
            response=Response(), user_api_key_dict=user_api_key_dict, model=model, model_id=model_id
        )

    return {ep["model_id"] for ep in result["healthy_endpoints"]}


_ADMIN_OUTSIDE_TEAM_B = UserAPIKeyAuth(api_key="hashed-test-key", models=[], user_role=LitellmUserRoles.PROXY_ADMIN)


@pytest.mark.asyncio
async def test_health_endpoint_keeps_an_admin_probe_by_name_off_other_teams_public_copies():
    """
    An admin outside team-b asks for ``bedrock-nova``. Team-b's copy answers to
    that name only for team-b (routing keys public names by team), so probing
    it too would spend team-b's credentials and let a healthy team copy mask a
    down global deployment as 200.
    """
    probed = await _live_narrowed_model_ids(_TEAM_MODEL_LIST, _ADMIN_OUTSIDE_TEAM_B, model="bedrock-nova")

    assert probed == {"id-bedrock"}


@pytest.mark.asyncio
async def test_health_endpoint_probes_only_the_owning_teams_copy_behind_a_shared_public_name():
    """Team-b's requests for ``bedrock-nova`` route to its copy alone, so its health probe reaches only that copy."""
    probed = await _live_narrowed_model_ids(
        _TEAM_MODEL_LIST,
        UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-nova"], team_id="team-b"),
        model="bedrock-nova",
    )

    assert probed == {"id-team-b"}


@pytest.mark.asyncio
async def test_health_endpoint_probes_only_the_teams_copy_when_provider_model_equals_public_name():
    """A bare provider model equal to the public name must not pull the global copy into the team's probe."""
    probed = await _live_narrowed_model_ids(
        _BARE_NAME_MODEL_LIST,
        UserAPIKeyAuth(api_key="hashed-test-key", models=["gpt-5.4-nano"], team_id="team-b"),
        model="gpt-5.4-nano",
    )

    assert probed == {"id-nano-team-b"}


@pytest.mark.asyncio
async def test_health_endpoint_returns_only_the_teams_copy_when_provider_model_equals_public_name_on_cache_path():
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _BARE_NAME_MODEL_LIST,
        _router_for(_BARE_NAME_MODEL_LIST),
        use_background_health_checks=True,
        health_check_results=_BARE_NAME_CACHED_RESULTS,
    ):
        result = await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["gpt-5.4-nano"], team_id="team-b"),
            model="gpt-5.4-nano",
            model_id=None,
        )

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == ["id-nano-team-b"]


@pytest.mark.asyncio
async def test_health_endpoint_keeps_an_admin_probe_by_name_off_other_teams_public_copies_on_background_cache_path():
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _TEAM_MODEL_LIST,
        _router_for(_TEAM_MODEL_LIST),
        use_background_health_checks=True,
        health_check_results=_TEAM_CACHED_RESULTS,
    ):
        result = await health_endpoint(
            response=Response(), user_api_key_dict=_ADMIN_OUTSIDE_TEAM_B, model="bedrock-nova", model_id=None
        )

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == ["id-bedrock"]


@pytest.mark.asyncio
async def test_health_endpoint_probes_a_team_only_public_name_for_an_admin_on_live_path():
    """
    An admin's request for a public name only team-b's deployment carries routes
    to that deployment, so the health probe for that name must reach it too
    instead of answering an empty 503.
    """
    probed = await _live_narrowed_model_ids(_TEAM_ONLY_MODEL_LIST, _ADMIN_OUTSIDE_TEAM_B, model="bedrock-nova")

    assert probed == {"id-team-b"}


@pytest.mark.asyncio
async def test_health_endpoint_returns_a_team_only_public_name_for_an_admin_on_background_cache_path():
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _TEAM_ONLY_MODEL_LIST,
        _router_for(_TEAM_ONLY_MODEL_LIST),
        use_background_health_checks=True,
        health_check_results=_TEAM_CACHED_RESULTS,
    ):
        result = await health_endpoint(
            response=Response(), user_api_key_dict=_ADMIN_OUTSIDE_TEAM_B, model="bedrock-nova", model_id=None
        )

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == ["id-team-b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_background_health_checks", [False, True])
async def test_health_endpoint_keeps_a_team_only_public_name_off_a_team_less_key(use_background_health_checks):
    """
    A key with no team holds the name ``bedrock-nova`` but never sees team-b's
    deployment, so the public-name fallback an admin gets must not open it up.
    """
    from fastapi import HTTPException, Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with (
        _proxy_health_globals(
            _TEAM_ONLY_MODEL_LIST,
            _router_for(_TEAM_ONLY_MODEL_LIST),
            use_background_health_checks=use_background_health_checks,
            health_check_results=_TEAM_CACHED_RESULTS,
        ),
        patch(  # test-quality-ok: the probe must never run; the endpoint has no injection seam for it
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save", new_callable=AsyncMock
        ) as probe,
        pytest.raises(HTTPException) as refused,
    ):
        await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-nova"]),
            model="bedrock-nova",
            model_id=None,
        )

    assert refused.value.status_code == 403
    assert "bedrock-nova" in str(refused.value.detail)
    probe.assert_not_awaited()


_PROVIDER_PREFIXED_MODEL_LIST: Final = [
    {
        "model_name": "openai/gpt-5.4-nano",
        "litellm_params": {"model": "openai/gpt-5.4-nano"},
        "model_info": {"id": "id-prefixed-nano"},
    },
    {
        "model_name": "gpt-5.4-mini",
        "litellm_params": {"model": "openai/gpt-5.4-mini"},
        "model_info": {"id": "id-mini"},
    },
    {
        "model_name": "claude-haiku-5-5",
        "litellm_params": {"model": "anthropic/claude-haiku-5-5"},
        "model_info": {"id": "id-haiku"},
    },
]
_PROVIDER_PREFIXED_CACHED_RESULTS: Final = {
    "healthy_endpoints": [
        {"model": "openai/gpt-5.4-nano", "model_id": "id-prefixed-nano"},
        {"model": "openai/gpt-5.4-mini", "model_id": "id-mini"},
        {"model": "anthropic/claude-haiku-5-5", "model_id": "id-haiku"},
    ],
    "unhealthy_endpoints": [],
    "healthy_count": 3,
    "unhealthy_count": 0,
}
_PROVIDER_WILDCARD_KEY: Final = UserAPIKeyAuth(api_key="hashed-test-key", models=["openai/*"])
_RESTRICTED_TEAM_KEY: Final = UserAPIKeyAuth(
    api_key="hashed-test-key", models=[], team_id="team-a", team_models=["gpt-5.4-mini"]
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "expected_ids"),
    [(_PROVIDER_WILDCARD_KEY, {"id-prefixed-nano", "id-mini"}), (_RESTRICTED_TEAM_KEY, {"id-mini"})],
)
async def test_health_endpoint_probes_the_deployments_auth_lets_the_key_request(
    caller: UserAPIKeyAuth, expected_ids: set[str]
):
    probed: Final = await _live_probed_model_ids(_PROVIDER_PREFIXED_MODEL_LIST, caller)

    assert probed == expected_ids


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "expected_ids"),
    [(_PROVIDER_WILDCARD_KEY, ["id-prefixed-nano", "id-mini"]), (_RESTRICTED_TEAM_KEY, ["id-mini"])],
)
async def test_health_endpoint_returns_the_deployments_auth_lets_the_key_request_on_background_cache_path(
    caller: UserAPIKeyAuth, expected_ids: list[str]
):
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _PROVIDER_PREFIXED_MODEL_LIST,
        _router_for(_PROVIDER_PREFIXED_MODEL_LIST),
        use_background_health_checks=True,
        health_check_results=_PROVIDER_PREFIXED_CACHED_RESULTS,
    ):
        result: Final = await health_endpoint(response=Response(), user_api_key_dict=caller, model=None, model_id=None)

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == expected_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("use_background_health_checks", [False, True])
async def test_health_endpoint_refuses_a_deployment_the_team_allowlist_forbids(use_background_health_checks: bool):
    from fastapi import HTTPException, Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with (
        _proxy_health_globals(
            _PROVIDER_PREFIXED_MODEL_LIST,
            _router_for(_PROVIDER_PREFIXED_MODEL_LIST),
            use_background_health_checks=use_background_health_checks,
            health_check_results=_PROVIDER_PREFIXED_CACHED_RESULTS,
        ),
        patch(  # test-quality-ok: the probe must never run; the endpoint has no injection seam for it
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save", new_callable=AsyncMock
        ) as probe,
        pytest.raises(HTTPException) as refused,
    ):
        await health_endpoint(
            response=Response(), user_api_key_dict=_RESTRICTED_TEAM_KEY, model=None, model_id="id-prefixed-nano"
        )

    assert refused.value.status_code == 403
    probe.assert_not_awaited()


_KEY_ALIASED_AWAY_FROM_HAIKU: Final = UserAPIKeyAuth(
    api_key="hashed-test-key", models=["gpt-5.4-mini"], aliases={"claude-haiku-5-5": "gpt-5.4-mini"}
)
_TEAM_ALIASED_AWAY_FROM_HAIKU: Final = UserAPIKeyAuth(
    api_key="hashed-test-key",
    models=["claude-haiku-5-5"],
    team_id="team-a",
    team_model_aliases={"claude-haiku-5-5": "gpt-5.4-mini"},
)
_MINI_ONLY_KEY: Final = UserAPIKeyAuth(api_key="hashed-test-key", models=["gpt-5.4-mini"])
_ALIAS_SHADOW_CASES: Final = [
    pytest.param(_KEY_ALIASED_AWAY_FROM_HAIKU, {}, id="key-alias"),
    pytest.param(_TEAM_ALIASED_AWAY_FROM_HAIKU, {}, id="team-alias"),
    pytest.param(_MINI_ONLY_KEY, {"claude-haiku-5-5": "gpt-5.4-mini"}, id="router-alias"),
]


def _router_with_aliases(model_group_alias: Mapping[str, str]) -> Router:
    return Router(model_list=copy.deepcopy(_PROVIDER_PREFIXED_MODEL_LIST), model_group_alias=dict(model_group_alias))


@pytest.mark.asyncio
@pytest.mark.parametrize(("caller", "model_group_alias"), _ALIAS_SHADOW_CASES)
async def test_health_endpoint_probes_the_deployment_an_alias_sends_the_key_to_not_the_one_it_shadows(
    caller: UserAPIKeyAuth, model_group_alias: Mapping[str, str]
):
    probed: Final = await _live_probed_model_ids(
        _PROVIDER_PREFIXED_MODEL_LIST, caller, llm_router=_router_with_aliases(model_group_alias)
    )

    assert probed == {"id-mini"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("caller", "model_group_alias"), _ALIAS_SHADOW_CASES)
async def test_health_endpoint_returns_the_deployment_an_alias_sends_the_key_to_on_background_cache_path(
    caller: UserAPIKeyAuth, model_group_alias: Mapping[str, str]
):
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _PROVIDER_PREFIXED_MODEL_LIST,
        _router_with_aliases(model_group_alias),
        use_background_health_checks=True,
        health_check_results=_PROVIDER_PREFIXED_CACHED_RESULTS,
    ):
        result: Final = await health_endpoint(response=Response(), user_api_key_dict=caller, model=None, model_id=None)

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == ["id-mini"]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_background_health_checks", [False, True])
async def test_health_endpoint_refuses_the_deployment_a_key_alias_shadows(use_background_health_checks: bool):
    from fastapi import HTTPException, Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with (
        _proxy_health_globals(
            _PROVIDER_PREFIXED_MODEL_LIST,
            _router_for(_PROVIDER_PREFIXED_MODEL_LIST),
            use_background_health_checks=use_background_health_checks,
            health_check_results=_PROVIDER_PREFIXED_CACHED_RESULTS,
        ),
        patch(  # test-quality-ok: the probe must never run; the endpoint has no injection seam for it
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save", new_callable=AsyncMock
        ) as probe,
        pytest.raises(HTTPException) as refused,
    ):
        await health_endpoint(
            response=Response(), user_api_key_dict=_KEY_ALIASED_AWAY_FROM_HAIKU, model=None, model_id="id-haiku"
        )

    assert refused.value.status_code == 403
    probe.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("caller", "model_group_alias"), _ALIAS_SHADOW_CASES)
async def test_health_endpoint_targets_the_deployment_an_alias_name_sends_the_key_to(
    caller: UserAPIKeyAuth, model_group_alias: Mapping[str, str]
):
    probed: Final = await _live_narrowed_model_ids(
        _PROVIDER_PREFIXED_MODEL_LIST,
        caller,
        model="claude-haiku-5-5",
        llm_router=_router_with_aliases(model_group_alias),
    )

    assert probed == {"id-mini"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("caller", "model_group_alias"), _ALIAS_SHADOW_CASES)
async def test_health_endpoint_records_an_alias_check_under_the_name_the_caller_asked_for(
    caller: UserAPIKeyAuth, model_group_alias: Mapping[str, str]
):
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    async def fake_probe(model_list, details=True, max_concurrency=None, instrumentation_context=None):
        return [{"model": m["litellm_params"]["model"], "model_id": m["model_info"]["id"]} for m in model_list], [], {}

    with (
        _proxy_health_globals(
            _PROVIDER_PREFIXED_MODEL_LIST, _router_with_aliases(model_group_alias), prisma_client=MagicMock()
        ),
        patch(  # test-quality-ok: the probe is the provider edge; the endpoint has no injection seam for it
            "litellm.proxy.health_check._perform_health_check", side_effect=fake_probe
        ),
        patch(  # test-quality-ok: the history row is the assertion; the endpoint has no injection seam for its writer
            "litellm.proxy.health_endpoints._health_endpoints._save_health_check_to_db", new_callable=AsyncMock
        ) as save,
    ):
        result: Final = await health_endpoint(
            response=Response(), user_api_key_dict=caller, model="claude-haiku-5-5", model_id=None
        )

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == ["id-mini"]
    assert save.call_args.args[1] == "claude-haiku-5-5"


@pytest.mark.asyncio
@pytest.mark.parametrize(("caller", "model_group_alias"), _ALIAS_SHADOW_CASES)
async def test_health_endpoint_targets_the_deployment_an_alias_name_sends_the_key_to_on_background_cache_path(
    caller: UserAPIKeyAuth, model_group_alias: Mapping[str, str]
):
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with _proxy_health_globals(
        _PROVIDER_PREFIXED_MODEL_LIST,
        _router_with_aliases(model_group_alias),
        use_background_health_checks=True,
        health_check_results=_PROVIDER_PREFIXED_CACHED_RESULTS,
    ):
        result: Final = await health_endpoint(
            response=Response(), user_api_key_dict=caller, model="claude-haiku-5-5", model_id=None
        )

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == ["id-mini"]


@pytest.mark.asyncio
async def test_health_endpoint_never_probes_a_deployment_without_a_model_name_for_a_restricted_key():
    nameless_deployment: Final = {
        "litellm_params": {"model": "openai/gpt-5.4-mini"},
        "model_info": {"id": "id-nameless"},
    }

    probed: Final = await _live_probed_model_ids(
        [*_PROVIDER_PREFIXED_MODEL_LIST, nameless_deployment],
        _MINI_ONLY_KEY,
        llm_router=_router_for(_PROVIDER_PREFIXED_MODEL_LIST),
    )

    assert probed == {"id-mini"}


@pytest.mark.asyncio
async def test_health_endpoint_never_probes_the_deployment_a_keys_router_alias_sends_it_to_but_forbids():
    caller: Final = UserAPIKeyAuth(
        api_key="hashed-test-key",
        models=["gpt-5.4-mini", "openai/gpt-5.4-nano"],
        router_settings={"model_group_alias": {"gpt-5.4-mini": "claude-haiku-5-5"}},
    )

    probed: Final = await _live_probed_model_ids(_PROVIDER_PREFIXED_MODEL_LIST, caller)

    assert probed == {"id-prefixed-nano"}


_WILDCARD_DEPLOYMENT: Final = {
    "model_name": "openai/*",
    "litellm_params": {"model": "openai/*"},
    "model_info": {"id": "id-wild"},
}
_CATCH_ALL_DEPLOYMENT: Final = {"model_name": "*", "litellm_params": {"model": "*"}, "model_info": {"id": "id-star"}}
_TEAM_WILDCARD_DEPLOYMENT: Final = {
    "model_name": "openai-wild_team-a_7c1e",
    "litellm_params": {"model": "openai/*"},
    "model_info": {"id": "id-team-wild", "team_id": "team-a", "team_public_model_name": "openai/*"},
}


def _team_key(team_models: list[str], team_model_aliases: Mapping[str, str] | None = None) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="hashed-test-key",
        models=[],
        team_id="team-a",
        team_models=team_models,
        team_model_aliases=dict(team_model_aliases) if team_model_aliases is not None else None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_list", "model_group_alias", "caller", "expected_ids"),
    [
        pytest.param(
            [_WILDCARD_DEPLOYMENT, _PROVIDER_PREFIXED_MODEL_LIST[2]],
            {},
            _team_key(["openai/gpt-5.4-nano"]),
            {"id-wild"},
            id="team-name-served-by-provider-wildcard",
        ),
        pytest.param(
            [_TEAM_WILDCARD_DEPLOYMENT, _PROVIDER_PREFIXED_MODEL_LIST[2]],
            {},
            _team_key(["openai/gpt-5.4-nano"]),
            {"id-team-wild"},
            id="team-name-served-by-teams-own-wildcard",
        ),
        pytest.param(
            [_CATCH_ALL_DEPLOYMENT],
            {},
            _team_key(["gpt-5.4-mini"]),
            {"id-star"},
            id="team-name-served-by-catch-all",
        ),
        pytest.param(
            _PROVIDER_PREFIXED_MODEL_LIST,
            {"gpt-4": "gpt-5.4-mini"},
            _team_key(["gpt-4"]),
            {"id-mini"},
            id="team-allows-router-alias",
        ),
        pytest.param(
            _PROVIDER_PREFIXED_MODEL_LIST,
            {},
            _team_key(["my-alias"], {"my-alias": "gpt-5.4-mini"}),
            {"id-mini"},
            id="team-allows-team-alias",
        ),
        pytest.param(
            _PROVIDER_PREFIXED_MODEL_LIST,
            {"friendly-mini": RouterModelGroupAliasItem(model="gpt-5.4-mini", hidden=True)},
            UserAPIKeyAuth(api_key="hashed-test-key", models=["friendly-*"]),
            {"id-mini"},
            id="wildcard-key-allows-hidden-router-alias",
        ),
        pytest.param(
            _PROVIDER_PREFIXED_MODEL_LIST,
            {},
            _team_key(["friendly-*"], {"friendly-mini": "gpt-5.4-mini"}),
            {"id-mini"},
            id="wildcard-team-allows-team-alias",
        ),
        pytest.param(
            _PROVIDER_PREFIXED_MODEL_LIST,
            {"claude-haiku-5-5": "gpt-5.4-mini"},
            UserAPIKeyAuth(api_key="hashed-test-key", models=[]),
            {"id-prefixed-nano", "id-mini", "id-haiku"},
            id="unrestricted-key-calls-shadowed-deployment-by-id",
        ),
    ],
)
async def test_health_endpoint_probes_every_deployment_the_callers_allowed_names_route_to(
    model_list: Sequence[Mapping[str, object]],
    model_group_alias: Mapping[str, str | RouterModelGroupAliasItem],
    caller: UserAPIKeyAuth,
    expected_ids: set[str],
):
    llm_router: Final = Router(
        model_list=copy.deepcopy([dict(deployment) for deployment in model_list]),
        model_group_alias=dict(model_group_alias),
    )

    probed: Final = await _live_probed_model_ids(llm_router.get_model_list() or [], caller, llm_router=llm_router)

    assert probed == expected_ids


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(
            UserAPIKeyAuth(api_key="hashed-test-key", models=["gpt-5.4-mini", "gpt-4-retired"]), id="key-grant"
        ),
        pytest.param(_team_key(["gpt-5.4-mini", "gpt-4-retired"]), id="team-grant"),
    ],
)
async def test_health_endpoint_never_probes_the_default_fallback_for_a_granted_name_no_deployment_serves(
    caller: UserAPIKeyAuth,
) -> None:
    llm_router: Final = Router(
        model_list=copy.deepcopy(_PROVIDER_PREFIXED_MODEL_LIST), default_fallbacks=["claude-haiku-5-5"]
    )

    probed: Final = await _live_probed_model_ids(_PROVIDER_PREFIXED_MODEL_LIST, caller, llm_router=llm_router)

    assert probed == {"id-mini"}


def _personal_key_whose_owner_may_call(models: list[str]) -> UserAPIKeyAuth:
    from litellm.proxy.proxy_server import user_api_key_cache
    from litellm.redis.stores.auth_cache import AuthObject

    owner_id: Final = "health-scope-owner-" + "-".join(models)
    user_api_key_cache.set_cache(
        key=AuthObject.user(owner_id), value=LiteLLM_UserTable(user_id=owner_id, models=models)
    )
    return UserAPIKeyAuth(api_key="hashed-test-key", models=[], user_id=owner_id)


def _managed_agent_key_granted(models: list[str]) -> UserAPIKeyAuth:
    from litellm.types.agents import AgentResponse

    policy: Final = AgentResponse(
        agent_id="managed", agent_name="Managed", agent_card_params={}, object_permission={"models": models}
    )
    return UserAPIKeyAuth(api_key="hashed-test-key", models=[]).model_copy(update={"managed_agent_policy": policy})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_caller", "models", "expected_ids"),
    [
        pytest.param(_personal_key_whose_owner_may_call, ["gpt-5.4-mini"], {"id-mini"}, id="key-owners-models"),
        pytest.param(_managed_agent_key_granted, ["gpt-5.4-mini"], {"id-mini"}, id="managed-agents-models"),
        pytest.param(_managed_agent_key_granted, [], set(), id="managed-agent-without-model-grants"),
    ],
)
async def test_health_endpoint_probes_only_the_models_the_keys_user_or_agent_may_call(
    make_caller: Callable[[list[str]], UserAPIKeyAuth], models: list[str], expected_ids: set[str]
):
    probed: Final = await _live_probed_model_ids(_PROVIDER_PREFIXED_MODEL_LIST, make_caller(models))

    assert probed == expected_ids


@pytest.mark.asyncio
async def test_health_endpoint_refuses_a_model_id_the_keys_owner_may_not_call():
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with (
        _proxy_health_globals(_PROVIDER_PREFIXED_MODEL_LIST, _router_for(_PROVIDER_PREFIXED_MODEL_LIST)),
        patch(  # test-quality-ok: the probe must never run; the endpoint has no injection seam for it
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save", new_callable=AsyncMock
        ) as probe,
        pytest.raises(HTTPException) as refused,
    ):
        await health_endpoint(
            response=Response(),
            user_api_key_dict=_personal_key_whose_owner_may_call(["gpt-5.4-mini"]),
            model=None,
            model_id="id-prefixed-nano",
        )

    assert refused.value.status_code == 403
    probe.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_caller",
    [
        pytest.param(_personal_key_whose_owner_may_call, id="key-owner"),
        pytest.param(_managed_agent_key_granted, id="managed-agent"),
    ],
)
async def test_health_endpoint_keeps_the_wildcard_serving_a_name_the_keys_user_or_agent_may_call(
    make_caller: Callable[[list[str]], UserAPIKeyAuth],
):
    model_list: Final = [_WILDCARD_DEPLOYMENT, *_PROVIDER_PREFIXED_MODEL_LIST]

    probed: Final = await _live_probed_model_ids(model_list, make_caller(["openai/gpt-5.6"]))

    assert probed == {"id-wild"}


@pytest.mark.asyncio
async def test_health_endpoint_answers_an_agent_key_acting_for_an_unknown_user_the_way_chat_does():
    from litellm.types.agents import AgentCaller

    users_table: Final = MagicMock()
    users_table.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    agent_key: Final = UserAPIKeyAuth(api_key="hashed-test-key", models=["gpt-5.4-mini"]).model_copy(
        update={"agent_caller": AgentCaller(user_id="user-deleted-before-this-request")}
    )

    with pytest.raises(ProxyException) as failed:
        await _live_probed_model_ids(_PROVIDER_PREFIXED_MODEL_LIST, agent_key, prisma_client=users_table)

    assert (failed.value.code, failed.value.type) == ("401", ProxyErrorTypes.auth_error)
    assert "user-deleted-before-this-request" in failed.value.message


@pytest.mark.asyncio
async def test_health_endpoint_lets_other_requests_run_while_it_scopes_a_large_model_list():
    model_list: Final = [
        {"model_name": f"model-{n}", "litellm_params": {"model": f"openai/model-{n}"}, "model_info": {"id": f"id-{n}"}}
        for n in range(50)
    ]
    other_request_turns: Final = itertools.count()
    scoping_done: Final = asyncio.Event()

    async def scope() -> set[str]:
        try:
            return await _live_probed_model_ids(
                model_list, UserAPIKeyAuth(api_key="hashed-test-key", models=["model-0"])
            )
        finally:
            scoping_done.set()

    async def other_request() -> None:
        while not scoping_done.is_set():
            next(other_request_turns)
            await asyncio.sleep(0)

    probed, _ = await asyncio.gather(scope(), other_request())

    assert probed == {"id-0"}
    assert next(other_request_turns) >= len(model_list)


_WILDCARD_CACHED_RESULTS: Final = {
    "healthy_endpoints": [
        {"model": "openai/gpt-5.6", "model_id": "id-wild"},
        {"model": "openai/gpt-5.6", "model_id": "id-team-wild"},
        {"model": "anthropic/claude-haiku-5-5", "model_id": "id-haiku"},
    ],
    "unhealthy_endpoints": [],
    "healthy_count": 3,
    "unhealthy_count": 0,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_background_health_checks", [False, True])
@pytest.mark.parametrize(
    ("wildcard_deployment", "expected_id"),
    [
        pytest.param(_WILDCARD_DEPLOYMENT, "id-wild", id="proxy-wildcard"),
        pytest.param(_TEAM_WILDCARD_DEPLOYMENT, "id-team-wild", id="teams-own-wildcard"),
    ],
)
async def test_health_endpoint_model_param_reaches_the_wildcard_serving_a_team_allowed_name(
    wildcard_deployment: Mapping[str, object], expected_id: str, use_background_health_checks: bool
):
    from fastapi import Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    model_list: Final = [wildcard_deployment, _PROVIDER_PREFIXED_MODEL_LIST[2]]

    async def fake_probe(model_list, details=True, max_concurrency=None, instrumentation_context=None):
        return [{"model": m["litellm_params"]["model"], "model_id": m["model_info"]["id"]} for m in model_list], [], {}

    with (
        _proxy_health_globals(
            model_list,
            _router_for(model_list),
            use_background_health_checks=use_background_health_checks,
            health_check_results=_WILDCARD_CACHED_RESULTS,
        ),
        patch(  # test-quality-ok: the probe is the provider edge; which deployments reach it is the assertion
            "litellm.proxy.health_check._perform_health_check", side_effect=fake_probe
        ),
    ):
        result: Final = await health_endpoint(
            response=Response(), user_api_key_dict=_team_key(["openai/gpt-5.6"]), model="openai/gpt-5.6", model_id=None
        )

    assert [ep["model_id"] for ep in result["healthy_endpoints"]] == [expected_id]


_ACCESS_GROUP_SPLIT_MODEL_LIST: Final = [
    {
        "model_name": "gpt-5.4-mini",
        "litellm_params": {"model": "openai/gpt-5.4-mini"},
        "model_info": {"id": "id-mini-premium", "access_groups": ["premium"]},
    },
    {
        "model_name": "gpt-5.4-mini",
        "litellm_params": {"model": "openai/gpt-5.4-mini"},
        "model_info": {"id": "id-mini-standard"},
    },
]


@pytest.mark.asyncio
async def test_health_endpoint_probes_only_the_access_groups_deployments_of_a_shared_name() -> None:
    caller: Final = UserAPIKeyAuth(api_key="hashed-test-key", models=["premium"])

    probed: Final = await _live_probed_model_ids(_ACCESS_GROUP_SPLIT_MODEL_LIST, caller)

    assert probed == {"id-mini-premium"}


@pytest.mark.asyncio
@pytest.mark.parametrize("direct_grant", ["gpt-5.4-mini", "*", "all-proxy-models"])
async def test_health_endpoint_probes_every_deployment_of_a_name_the_key_also_holds_directly(direct_grant: str) -> None:
    caller: Final = UserAPIKeyAuth(api_key="hashed-test-key", models=["premium", direct_grant])

    probed: Final = await _live_probed_model_ids(_ACCESS_GROUP_SPLIT_MODEL_LIST, caller)

    assert probed == {"id-mini-premium", "id-mini-standard"}


_ACCESS_GROUP_SPLIT_WILDCARD_MODEL_LIST: Final = [
    {
        "model_name": "openai/*",
        "litellm_params": {"model": "openai/*"},
        "model_info": {"id": "id-wild-premium", "access_groups": ["premium"]},
    },
    {
        "model_name": "openai/*",
        "litellm_params": {"model": "openai/*"},
        "model_info": {"id": "id-wild-standard", "access_groups": ["standard"]},
    },
]


@pytest.mark.asyncio
async def test_health_endpoint_probes_only_the_access_groups_wildcard_deployments_serving_a_name() -> None:
    caller: Final = _personal_key_whose_owner_may_call(["openai/gpt-5.4-nano"]).model_copy(
        update={"models": ["premium"]}
    )

    probed: Final = await _live_probed_model_ids(_ACCESS_GROUP_SPLIT_WILDCARD_MODEL_LIST, caller)

    assert probed == {"id-wild-premium"}


def _team_deployment(
    internal_name: str, public_name: str, model: str, model_id: str, access_groups: list[str]
) -> Mapping[str, object]:
    return {
        "model_name": internal_name,
        "litellm_params": {"model": model},
        "model_info": {
            "id": model_id,
            "team_id": "team-a",
            "team_public_model_name": public_name,
            "access_groups": access_groups,
        },
    }


def _team_split_model_list(public_name: str, model: str) -> list[Mapping[str, object]]:
    return [
        _team_deployment("model_name_team-a_7c1e4b2a", public_name, model, "id-team-premium", ["premium"]),
        _team_deployment("model_name_team-a_9d2f6e01", public_name, model, "id-team-standard", ["standard"]),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("public_name", "model"),
    [
        pytest.param("openai/*", "openai/*", id="team-wildcard"),
        pytest.param("gpt-5.4-mini", "openai/gpt-5.4-mini", id="team-model"),
    ],
)
async def test_health_endpoint_probes_only_the_access_groups_team_deployments_serving_a_name(
    public_name: str, model: str
) -> None:
    probed: Final = await _live_probed_model_ids(_team_split_model_list(public_name, model), _team_key(["premium"]))

    assert probed == {"id-team-premium"}


@pytest.mark.asyncio
@pytest.mark.parametrize("internal_name_grant", ["model_name_team-a_9d2f6e01", "model_name_team-a_*"])
async def test_health_endpoint_probes_a_team_deployment_whose_internal_name_the_key_holds(
    internal_name_grant: str,
) -> None:
    caller: Final = _team_key(["premium", internal_name_grant])

    probed: Final = await _live_probed_model_ids(_team_split_model_list("gpt-5.4-mini", "openai/gpt-5.4-mini"), caller)

    assert probed == {"id-team-premium", "id-team-standard"}


@pytest.mark.asyncio
async def test_health_endpoint_probes_only_the_team_deployment_whose_internal_name_an_agent_holds() -> None:
    from litellm.types.agents import AgentResponse

    policy: Final = AgentResponse(
        agent_id="managed",
        agent_name="Managed",
        agent_card_params={},
        object_permission={"models": ["model_name_team-a_9d2f6e01"]},
    )
    caller: Final = _team_key(["gpt-5.4-mini"]).model_copy(update={"managed_agent_policy": policy})

    probed: Final = await _live_probed_model_ids(_team_split_model_list("gpt-5.4-mini", "openai/gpt-5.4-mini"), caller)

    assert probed == {"id-team-standard"}


def test_resolve_targeted_model_ids_lets_model_id_win_over_model():
    resolve = _health_endpoints_module._resolve_targeted_model_ids

    assert resolve(_TEAM_MODEL_LIST, "bedrock-nova", "id-team-b", None) == {"id-team-b"}
    assert resolve([_TEAM_MODEL_LIST[0]], "bedrock-nova", "id-team-b", None) == set()
    assert resolve(_TEAM_MODEL_LIST, "bedrock-nova", None, None) == {"id-bedrock"}
    assert resolve(_TEAM_MODEL_LIST, "bedrock-nova", None, "team-b") == {"id-team-b"}
    assert resolve(_TEAM_ONLY_MODEL_LIST, "bedrock-nova", None, None) == {"id-team-b"}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_background_health_checks", [False, True])
async def test_health_endpoint_rejects_an_in_scope_model_paired_with_a_foreign_model_id(use_background_health_checks):
    """
    A key scoped to ``bedrock-nova`` pairs that name with another team's
    deployment id. The in-scope name must not carry the foreign id past the
    403: the live path narrows by id first, so the caller's own deployment
    would be probed and its result stored under the foreign id.
    """
    from fastapi import HTTPException, Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with (
        _proxy_health_globals(
            _TEAM_MODEL_LIST,
            _router_for(_TEAM_MODEL_LIST),
            use_background_health_checks=use_background_health_checks,
            health_check_results=_TEAM_CACHED_RESULTS,
        ),
        patch(  # test-quality-ok: the probe must never run; the endpoint has no injection seam for it
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save", new_callable=AsyncMock
        ) as probe,
        pytest.raises(HTTPException) as refused,
    ):
        await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-test-key", models=["bedrock-nova"]),
            model="bedrock-nova",
            model_id="id-team-b",
        )

    assert refused.value.status_code == 403
    assert "id-team-b" in str(refused.value.detail)
    probe.assert_not_awaited()


@pytest.mark.parametrize("use_background_health_checks", [False, True])
@pytest.mark.asyncio
async def test_health_endpoint_returns_404_for_a_model_paired_with_an_unknown_model_id(use_background_health_checks):
    """
    ``model_id`` wins over ``model``: pairing a known name with an id no
    deployment carries gets the same 404 as the lone unknown id, before any
    probe runs or a result is stored under the unknown id.
    """
    from fastapi import HTTPException, Response

    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    with (
        _proxy_health_globals(
            _TEAM_MODEL_LIST,
            _router_for(_TEAM_MODEL_LIST),
            use_background_health_checks=use_background_health_checks,
            health_check_results=_TEAM_CACHED_RESULTS,
        ),
        patch(  # test-quality-ok: the probe must never run; the endpoint has no injection seam for it
            "litellm.proxy.health_endpoints._health_endpoints._perform_health_check_and_save", new_callable=AsyncMock
        ) as probe,
        pytest.raises(HTTPException) as refused,
    ):
        await health_endpoint(
            response=Response(),
            user_api_key_dict=_ADMIN_OUTSIDE_TEAM_B,
            model="bedrock-nova",
            model_id="id-nobody-has",
        )

    assert refused.value.status_code == 404
    assert "id-nobody-has" in str(refused.value.detail)
    probe.assert_not_awaited()


def test_health_test_connection_keeps_error_and_raw_request_through_the_allowlist(monkeypatch):
    """
    The dashboard's Test Connect button reads ``result.error`` and
    ``result.raw_request_typed_dict`` from /health/test_connection, so the
    allowlist must keep both while dropping the probe's own params.
    """
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()

    app = FastAPI()
    app.include_router(_health_endpoints_module.router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    client = TestClient(app)

    with (
        patch(  # test-quality-ok: the endpoint reads the proxy-global DB client and 500s when it is None; it has no injection seam
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        respx.mock(assert_all_called=True) as respx_mock,
    ):
        respx_mock.post(host="api.openai.com", path="/v1/chat/completions").respond(
            status_code=401, json={"error": {"message": "Incorrect API key provided"}}
        )
        response = client.post(
            "/health/test_connection",
            json={
                "mode": "chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "sk-test", "timeout": 7},
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "error"
    assert "Incorrect API key provided" in body["result"]["error"]
    assert "api.openai.com" in body["result"]["raw_request_typed_dict"]["raw_request_api_base"]
    assert not {"api_key", "timeout", "exception"} & set(body["result"])


def test_health_test_connection_probes_through_interactions_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    app: Final = FastAPI()
    app.include_router(_health_endpoints_module.router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    with (
        patch(  # test-quality-ok: the endpoint reads the proxy-global DB client and 500s when it is None; it has no injection seam
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        respx.mock(assert_all_called=True) as respx_mock,
    ):
        interactions: Final = respx_mock.post(
            "https://generativelanguage.googleapis.com/v1beta/interactions"
        ).respond(
            json={
                "id": "int_health",
                "object": "interaction",
                "model": "gemini-omni-next",
                "status": "completed",
                "outputs": [],
                "usage": {"total_input_tokens": 2, "total_output_tokens": 3},
            }
        )
        response: Final = TestClient(app).post(
            "/health/test_connection",
            json={"mode": "interactions", "litellm_params": {"model": "gemini/gemini-omni-next", "api_key": "test-key"}},
        )

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "success", response.text
    assert json.loads(interactions.calls[0].request.content)["input"] == INTERACTIONS_HEALTH_CHECK_PROMPT


def test_health_test_connection_uses_request_headers_as_secret_fields_and_hides_them() -> None:
    app: Final = FastAPI()
    app.include_router(_health_endpoints_module.router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    ahealth_check: Final = AsyncMock(return_value={"status": "healthy"})
    authorization: Final = "Bearer a.b.c"
    body_authorization: Final = "Bearer body-supplied.invalid"

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.ahealth_check", new=ahealth_check),
    ):
        response: Final = TestClient(app).post(
            "/health/test_connection",
            headers={"Authorization": authorization},
            json={
                "mode": "chat",
                "litellm_params": {
                    "model": "microsoft_365_copilot/chat",
                    "secret_fields": {"raw_headers": {"authorization": body_authorization}},
                },
            },
        )

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "success"
    model_params: Final = ahealth_check.call_args.kwargs["model_params"]
    assert model_params["secret_fields"]["raw_headers"]["authorization"] == authorization
    assert "secret_fields" not in response.text
    assert "raw_headers" not in response.text
    assert authorization not in response.text
    assert body_authorization not in response.text


def test_clean_endpoint_data_keeps_only_json_safe_diagnostics():
    """
    LIT-6907: _clean_endpoint_data used to copy every litellm_param not on a
    deny list, so a nested mapping keyed by a tuple reached jsonable_encoder
    and 500'd /health. Only the explicit allowlist survives now.
    """
    from fastapi.encoders import jsonable_encoder

    from litellm.proxy.health_check import clean_endpoint_data

    cleaned = clean_endpoint_data(
        {
            "model": "bedrock/us.amazon.nova-2-lite-v1:0",
            "custom_llm_provider": "bedrock",
            "aws_region_name": "us-east-1",
            "metadata": {("us-east-1", "primary"): "canary-nested-mapping"},
            "allow_client_keepalive_override": False,
            "api_key": "CANARY-API-KEY",
            "x-ratelimit-remaining-requests": 99,
            "raw_request_typed_dict": {"raw_request_api_base": "https://example.test"},
            "aws_bedrock_runtime_endpoint": "https://vpce-bedrock.example.test",
        },
        details=True,
    )

    assert cleaned == {
        "model": "bedrock/us.amazon.nova-2-lite-v1:0",
        "custom_llm_provider": "bedrock",
        "aws_region_name": "us-east-1",
        "x-ratelimit-remaining-requests": 99,
        "raw_request_typed_dict": {"raw_request_api_base": "https://example.test"},
        "aws_bedrock_runtime_endpoint": "https://vpce-bedrock.example.test",
    }
    assert jsonable_encoder(cleaned) == cleaned


@pytest.mark.asyncio
async def test_health_endpoint_result_survives_non_json_safe_deployment_params():
    """
    LIT-6907: the full /health path with a deployment carrying a tuple-keyed
    nested mapping must produce a response FastAPI can encode, with the
    approved diagnostics intact and the offending param absent.
    """
    from fastapi import Response
    from fastapi.encoders import jsonable_encoder

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.health_endpoints._health_endpoints import health_endpoint

    model_list = [
        {
            "model_name": "bedrock-nova",
            "litellm_params": {
                "model": "bedrock/us.amazon.nova-2-lite-v1:0",
                "aws_region_name": "us-east-1",
                "aws_access_key_id": "CANARY-ACCESS-KEY",
                "metadata": {("us-east-1", "primary"): "canary-nested-mapping"},
            },
            "model_info": {"id": "id-bedrock"},
        }
    ]

    with (
        _proxy_health_globals(model_list, None),
        patch(  # test-quality-ok: the provider probe is faked; the assertion is the response shaping after it
            "litellm.ahealth_check", AsyncMock(return_value={"x-ratelimit-remaining-requests": 99})
        ),
    ):
        result = await health_endpoint(
            response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-admin-key", user_role=LitellmUserRoles.PROXY_ADMIN),
            model=None,
            model_id=None,
        )

    encoded = jsonable_encoder(result)
    assert encoded["healthy_count"] == 1
    entry = encoded["healthy_endpoints"][0]
    assert entry["model_id"] == "id-bedrock"
    assert entry["aws_region_name"] == "us-east-1"
    assert entry["x-ratelimit-remaining-requests"] == 99
    assert "metadata" not in entry
    assert "CANARY" not in str(encoded)


class TestConfigBaseForHealthCheck:
    """A request that sets its own connection fields gets a base without the
    configuration's credentials; anything it leaves unset still comes from
    the configuration."""

    CONFIG = {
        "model": "openai/gpt-4o",
        "api_key": "sk-configured",
        "api_base": "https://configured.example/v1",
        "vertex_credentials": "configured-creds",
        "rpm": 100,
    }

    def _base(self, config, request, allow_client_side_credentials=False, *, selected_by_id: bool):
        from litellm.proxy.health_endpoints._health_endpoints import (
            _config_base_for_health_check,
        )

        return _config_base_for_health_check(
            config,
            request,
            allow_client_side_credentials=allow_client_side_credentials,
            selected_by_id=selected_by_id,
        )

    def test_request_without_connection_fields_inherits_config(self):
        base = self._base(self.CONFIG, {"model": "openai/gpt-4o"}, selected_by_id=False)
        assert base["api_key"] == "sk-configured"
        assert base["api_base"] == "https://configured.example/v1"

    def test_request_setting_api_base_does_not_inherit_config_credentials(self):
        base = self._base(self.CONFIG, {"api_base": "https://caller.example/v1"}, selected_by_id=False)
        assert "api_key" not in base
        assert "api_base" not in base
        assert "vertex_credentials" not in base
        assert base["rpm"] == 100

    @pytest.mark.parametrize("param", ["vertex_project", "vertex_location", "vertex_ai_project", "vertex_ai_location"])
    def test_request_naming_a_vertex_target_still_inherits_config_credentials(self, param: str) -> None:
        base = self._base(self.CONFIG, {"model": "openai/gpt-4o", param: "us-central1"}, selected_by_id=False)
        assert base["vertex_credentials"] == "configured-creds"
        assert base["api_key"] == "sk-configured"

    @pytest.mark.parametrize(
        "param", ["aws_access_key_id", "aws_secret_access_key", "aws_session_token", "aws_region_name"]
    )
    def test_request_naming_an_aws_key_or_region_still_inherits_config_credentials(self, param: str) -> None:
        base: Final = self._base(self.CONFIG, {"model": "openai/gpt-4o", param: "us-west-2"}, selected_by_id=False)
        assert base["vertex_credentials"] == "configured-creds"
        assert base["api_key"] == "sk-configured"

    def test_add_model_flow_keeps_its_own_credentials(self):
        """Adding a second deployment for an already-configured name sends a
        complete connection; it is tested as sent, not as configured."""
        request = {
            "model": "openai/gpt-4o",
            "api_base": "https://new-deployment.example/v1",
            "api_key": "sk-new-deployment",
        }
        merged = {**self._base(self.CONFIG, request, selected_by_id=False), **request}
        assert merged["api_base"] == "https://new-deployment.example/v1"
        assert merged["api_key"] == "sk-new-deployment"
        assert "sk-configured" not in str(merged)

    def test_destination_override_without_own_key_inherits_no_credential(self):
        """A request that redirects the destination but supplies no credential
        of its own gets none from the configuration."""
        request = {"api_base": "https://elsewhere.example"}
        merged = {**self._base(self.CONFIG, request, selected_by_id=False), **request}
        assert "api_key" not in merged
        assert "sk-configured" not in str(merged)

    def test_non_api_base_destination_field_also_drops_credentials(self):
        base = self._base(
            {**self.CONFIG, "aws_secret_access_key": "configured-secret"},
            {"aws_bedrock_runtime_endpoint": "https://caller.example"},
            selected_by_id=False,
        )
        assert "api_key" not in base
        assert "aws_secret_access_key" not in base

    def test_opt_in_restores_configured_credentials_under_a_request_endpoint(self):
        """With general_settings.allow_client_side_credentials enabled, a request
        may pair its own endpoint with the configured credentials, as before."""
        base = self._base(
            self.CONFIG,
            {"api_base": "https://caller.example/v1"},
            allow_client_side_credentials=True,
            selected_by_id=False,
        )
        assert base["api_key"] == "sk-configured"

    def test_stored_credential_reference_is_dropped_with_the_credentials(self):
        """A stored-credential name resolves to the same secrets downstream, so a
        request that redirects the destination must not keep it either."""
        config = {**self.CONFIG, "litellm_credential_name": "OpenAI-prod"}
        base = self._base(config, {"api_base": "https://caller.example/v1"}, selected_by_id=False)
        assert "litellm_credential_name" not in base
        assert "api_key" not in base

    def test_custom_pricing_fields_are_not_a_connection_override(self):
        base = self._base(
            self.CONFIG,
            {"model": "openai/gpt-4o", **dict.fromkeys(CustomPricingLiteLLMParams.model_fields, 1e-9)},
            selected_by_id=False,
        )
        assert base["api_key"] == "sk-configured"
        assert base["api_base"] == "https://configured.example/v1"

    def test_pricing_field_alongside_a_real_override_still_drops_credentials(self):
        base = self._base(
            self.CONFIG,
            {"api_base": "https://caller.example/v1", "input_cost_per_token": 1e-9},
            selected_by_id=False,
        )
        assert "api_key" not in base
        assert "sk-configured" not in str(base)

    def test_stored_credential_reference_kept_when_request_sets_no_connection(self):
        """The Admin UI tests a configured model by naming it plus its stored
        credential and nothing else; that keeps working."""
        config = {**self.CONFIG, "litellm_credential_name": "OpenAI-prod"}
        base = self._base(
            config,
            {"model": "openai/gpt-4o", "litellm_credential_name": "OpenAI-prod", "custom_llm_provider": "openai"},
            selected_by_id=False,
        )
        assert base["litellm_credential_name"] == "OpenAI-prod"
        assert base["api_key"] == "sk-configured"

    def test_request_naming_another_credential_does_not_inherit_config_credentials(self):
        base = self._base(
            self.CONFIG,
            {"model": "openai/gpt-4o", "litellm_credential_name": "Another-cred"},
            selected_by_id=False,
        )
        assert "api_key" not in base
        assert "api_base" not in base
        assert "vertex_credentials" not in base
        assert base["rpm"] == 100

    def test_blank_credential_name_names_no_credential(self):
        base = self._base(
            self.CONFIG,
            {"model": "openai/gpt-4o", "litellm_credential_name": ""},
            selected_by_id=False,
        )
        assert base["api_key"] == "sk-configured"

    def test_opt_in_does_not_put_config_credentials_over_a_named_credential(self):
        base = self._base(
            self.CONFIG,
            {"model": "openai/gpt-4o", "litellm_credential_name": "Another-cred"},
            allow_client_side_credentials=True,
            selected_by_id=False,
        )
        assert "api_key" not in base

    def test_request_with_its_own_api_key_does_not_inherit_config_auth(self):
        config: Final = {
            **self.CONFIG,
            "token_exchange_endpoint": "https://login.example/token",
            "client_id": "configured-client-id",
            "client_secret": "configured-client-secret",
            "litellm_credential_name": "configured-credential",
        }
        request: Final = {"model": "openai/gpt-4o", "api_key": "sk-request"}
        merged: Final = {**self._base(config, request, selected_by_id=False), **request}

        assert merged["api_key"] == "sk-request"
        assert {
            "token_exchange_endpoint",
            "client_id",
            "client_secret",
            "litellm_credential_name",
            "api_base",
            "vertex_credentials",
        }.isdisjoint(merged)
        assert merged["rpm"] == 100
        assert "sk-configured" not in str(merged)

    def test_request_api_key_does_not_inherit_config_auth_with_client_credentials_opt_in(self):
        config: Final = {
            **self.CONFIG,
            "token_exchange_endpoint": "https://login.example/token",
            "client_id": "configured-client-id",
            "client_secret": "configured-client-secret",
            "litellm_credential_name": "configured-credential",
        }
        request: Final = {"model": "openai/gpt-4o", "api_key": "sk-request"}
        base: Final = self._base(config, request, allow_client_side_credentials=True, selected_by_id=False)
        merged: Final = {**base, **request}

        assert merged["api_key"] == "sk-request"
        assert {
            "token_exchange_endpoint",
            "client_id",
            "client_secret",
            "litellm_credential_name",
            "api_base",
            "vertex_credentials",
        }.isdisjoint(merged)
        assert merged["rpm"] == 100
        assert "sk-configured" not in str(merged)

    @pytest.mark.parametrize("blank", [None, ""])
    def test_blank_request_api_key_inherits_config_auth(self, blank):
        base: Final = self._base(
            self.CONFIG,
            {"model": "openai/gpt-4o", "api_key": blank},
            selected_by_id=False,
        )

        assert base["api_key"] == "sk-configured"

    @pytest.mark.parametrize("blank", [None, ""])
    @pytest.mark.parametrize("field", ["aws_profile_name", "aws_role_name", "aws_bedrock_runtime_endpoint"])
    def test_a_blank_request_aws_field_inherits_the_configured_aws_keys(self, field, blank):
        config: Final = {
            "model": "bedrock/us.anthropic.claude-haiku-5-5",
            "aws_access_key_id": "configured-key",
            "aws_secret_access_key": "configured-secret",
            field: "configured-value",
        }
        base: Final = self._base(
            config, {"model": "bedrock/us.anthropic.claude-haiku-5-5", field: blank}, selected_by_id=False
        )

        assert (base["aws_access_key_id"], base["aws_secret_access_key"]) == ("configured-key", "configured-secret")

    def test_request_api_key_inherits_saved_endpoint_when_selected_by_id(self):
        config: Final = {**self.CONFIG, "api_version": "test-version"}
        request: Final = {"model": "openai/gpt-4o", "api_key": "sk-request"}
        base: Final = self._base(config, request, selected_by_id=True)
        merged: Final = {**base, **request}

        assert merged["api_base"] == "https://configured.example/v1"
        assert merged["api_version"] == "test-version"
        assert merged["api_key"] == "sk-request"


class TestTestConnectionUsesTheNamedCredential:
    CREDENTIAL_KEY = "sk-credential-key"
    OTHER_DEPLOYMENT_KEY = "sk-other-deployment-key"
    OTHER_DEPLOYMENT_BASE = "https://other-deployment.example/v1"
    REQUEST = {
        "model": "xai/grok-4",
        "custom_llm_provider": "xai",
        "litellm_credential_name": "my-xai-cred",
    }
    COMPLETION = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "grok-4",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }

    @staticmethod
    def _credential(**values: str) -> CredentialItem:
        return CredentialItem(credential_name="my-xai-cred", credential_info={}, credential_values=values)

    @staticmethod
    def _wildcard_deployment(**litellm_params: str) -> dict:
        return {
            "model_name": "xai/*",
            "litellm_params": {"model": "xai/*", **litellm_params},
            "model_info": {"id": "unrelated-wildcard-deployment"},
        }

    def _probe(
        self,
        monkeypatch,
        deployment: dict,
        request_litellm_params: dict,
        deployment_by_id: object | None = None,
        request_model_info: dict | None = None,
    ) -> httpx.Request:
        """Run /health/test_connection and hand back the upstream request it made."""
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()

        app = FastAPI()
        app.include_router(_health_endpoints_module.router)
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

        router = MagicMock()
        router.registry.return_value.deployments.return_value = [deployment]
        router.registry.return_value.deployment.return_value = deployment_by_id

        with (
            patch(  # test-quality-ok: the endpoint reads the proxy-global DB client and 500s when it is None; it has no injection seam
                "litellm.proxy.proxy_server.prisma_client", MagicMock()
            ),
            patch(  # test-quality-ok: the deployment the probe is matched against is a proxy global; it has no injection seam
                "litellm.proxy.proxy_server.llm_router", router
            ),
            respx.mock(assert_all_called=True) as respx_mock,
        ):
            respx_mock.post(path__regex=r".*/chat/completions").respond(json=self.COMPLETION)
            response = TestClient(app).post(
                "/health/test_connection",
                json={
                    "mode": "chat",
                    "litellm_params": request_litellm_params,
                    "model_info": request_model_info or {"mode": "chat"},
                },
            )
            probe = respx_mock.calls.last.request

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "success", response.text
        return probe

    def test_oauth_connection_test_uses_caller_token_and_keeps_401_without_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        caller_token: Final = "a.b.c"
        body_token: Final = "body.spoof.token"
        endpoint: Final = "https://identity.example.com/health-check/oauth2/v2.0/token"
        deployment: Final = {
            "model_name": "microsoft_365_copilot/chat",
            "litellm_params": {
                "model": "microsoft_365_copilot/chat",
                "custom_llm_provider": "microsoft_365_copilot",
                "token_exchange_endpoint": endpoint,
                "client_id": "health-check-client",
                "client_secret": "health-check-secret",
                "token_exchange_profile": "jwt_bearer_obo",
                "token_exchange_scope": "https://graph.microsoft.com/.default",
            },
            "model_info": {"mode": "chat"},
        }
        request_body: Final = {
            "mode": "chat",
            "litellm_params": {
                "model": "microsoft_365_copilot/chat",
                "secret_fields": {"raw_headers": {"authorization": f"Bearer {body_token}"}},
            },
            "model_info": {"mode": "chat"},
        }
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()

        app: Final = FastAPI()
        app.include_router(_health_endpoints_module.router)
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
        client: Final = TestClient(app)
        router: Final = MagicMock()
        router.registry.return_value.deployments.return_value = [deployment]
        router.registry.return_value.deployment.return_value = None

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.llm_router", router),
            respx.mock(assert_all_called=True) as respx_mock,
        ):
            token_route: Final = respx_mock.post(endpoint).respond(
                json={"access_token": "health-graph-token", "expires_in": 3600}
            )
            respx_mock.post("https://graph.microsoft.com/beta/copilot/conversations").respond(
                status_code=201,
                json={"id": "health-check-conversation", "state": "active"},
            )
            respx_mock.post(
                "https://graph.microsoft.com/beta/copilot/conversations/health-check-conversation/chat"
            ).respond(json={"messages": [{"text": "prompt echo"}, {"text": "Copilot response"}]})
            response: Final = client.post(
                "/health/test_connection",
                headers={"Authorization": f"Bearer {caller_token}"},
                json=request_body,
            )

            assert response.status_code == 200, response.text
            assert response.json()["status"] == "success", response.text
            token_request: Final = respx_mock.calls[0].request
            assert f"assertion={caller_token}".encode() in token_request.content
            assert body_token.encode() not in token_request.content

            unauthorized_response: Final = client.post("/health/test_connection", json=request_body)

        assert unauthorized_response.status_code == 200, unauthorized_response.text
        assert unauthorized_response.json()["status"] == "error"
        assert (
            "requires the caller's IdP-issued access token in the Authorization header"
            in unauthorized_response.json()["result"]["error"]
        )
        assert token_route.call_count == 1

    def test_request_api_key_does_not_inherit_microsoft_365_oauth_config(self):
        deployment: Final = {
            "model_name": "microsoft_365_copilot/chat",
            "litellm_params": {
                "model": "microsoft_365_copilot/chat",
                "custom_llm_provider": "microsoft_365_copilot",
                "token_exchange_endpoint": "https://login.example/token",
                "client_id": "configured-client-id",
                "client_secret": "configured-client-secret",
            },
            "model_info": {},
        }
        app: Final = FastAPI()
        app.include_router(_health_endpoints_module.router)
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

        router: Final = MagicMock()
        router.registry.return_value.deployments.return_value = [deployment]
        ahealth_check: Final = MagicMock(return_value={"status": "healthy"})

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.llm_router", router),
            patch("litellm.proxy.proxy_server.premium_user", False),
            patch(
                "litellm.proxy.management_endpoints.model_management_endpoints.ModelManagementAuthChecks.can_user_make_model_call",
                AsyncMock(),
            ),
            patch("litellm.proxy.health_endpoints._health_endpoints.litellm.ahealth_check", ahealth_check),
            patch(
                "litellm.proxy.health_endpoints._health_endpoints.run_with_timeout",
                AsyncMock(return_value={"status": "healthy"}),
            ),
        ):
            response: Final = TestClient(app).post(
                "/health/test_connection",
                json={
                    "litellm_params": {
                        "model": "microsoft_365_copilot/chat",
                        "custom_llm_provider": "microsoft_365_copilot",
                        "api_key": "dummy-static-token",
                    },
                    "model_info": {},
                },
            )

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "success", response.text
        model_params: Final = ahealth_check.call_args.kwargs["model_params"]
        assert model_params["api_key"] == "dummy-static-token"
        assert "token_exchange_endpoint" not in model_params
        assert "client_id" not in model_params
        assert "client_secret" not in model_params

    def test_request_api_key_keeps_saved_endpoint_when_deployment_selected_by_id(self):
        from litellm.types.router import Deployment, LiteLLM_Params

        model: Final = "microsoft_365_copilot/chat"
        saved_api_base: Final = "https://configured.example/v1"
        saved_api_version: Final = "test-version"
        deployment: Final = Deployment(
            model_name=model,
            litellm_params=LiteLLM_Params(
                model=model,
                custom_llm_provider="microsoft_365_copilot",
                api_key="saved-static-token",
                api_base=saved_api_base,
                api_version=saved_api_version,
            ),
            model_info={"id": "m365-deployment"},
        )
        app: Final = FastAPI()
        app.include_router(_health_endpoints_module.router)
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

        router: Final = MagicMock()
        router.registry.return_value.deployment.return_value = deployment
        ahealth_check: Final = MagicMock(return_value={"status": "healthy"})

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.llm_router", router),
            patch("litellm.proxy.proxy_server.premium_user", False),
            patch(
                "litellm.proxy.management_endpoints.model_management_endpoints.ModelManagementAuthChecks.can_user_make_model_call",
                AsyncMock(),
            ),
            patch("litellm.proxy.health_endpoints._health_endpoints.litellm.ahealth_check", ahealth_check),
            patch(
                "litellm.proxy.health_endpoints._health_endpoints.run_with_timeout",
                AsyncMock(return_value={"status": "healthy"}),
            ),
        ):
            response: Final = TestClient(app).post(
                "/health/test_connection",
                json={
                    "litellm_params": {
                        "model": model,
                        "custom_llm_provider": "microsoft_365_copilot",
                        "api_key": "replacement-static-token",
                    },
                    "model_info": {"id": "m365-deployment"},
                },
            )

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "success", response.text
        model_params: Final = ahealth_check.call_args.kwargs["model_params"]
        assert model_params["api_base"] == saved_api_base
        assert model_params["api_version"] == saved_api_version
        assert model_params["api_key"] == "replacement-static-token"

    def test_named_credentials_key_is_sent_not_the_matched_deployments_key(self, monkeypatch):
        monkeypatch.setattr(litellm, "credential_list", [self._credential(api_key=self.CREDENTIAL_KEY)])

        probe = self._probe(
            monkeypatch,
            self._wildcard_deployment(api_key=self.OTHER_DEPLOYMENT_KEY),
            self.REQUEST,
        )

        assert probe.headers["authorization"] == f"Bearer {self.CREDENTIAL_KEY}"

    def test_named_credentials_api_base_is_used_not_the_matched_deployments(self, monkeypatch):
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [self._credential(api_key=self.CREDENTIAL_KEY, api_base="https://credential.example/v1")],
        )

        probe = self._probe(
            monkeypatch,
            self._wildcard_deployment(api_base=self.OTHER_DEPLOYMENT_BASE),
            self.REQUEST,
        )

        assert probe.url.host == "credential.example"

    def test_named_credential_without_an_api_base_leaves_the_provider_default(self, monkeypatch):
        monkeypatch.setattr(litellm, "credential_list", [self._credential(api_key=self.CREDENTIAL_KEY)])

        probe = self._probe(
            monkeypatch,
            self._wildcard_deployment(api_base=self.OTHER_DEPLOYMENT_BASE),
            self.REQUEST,
        )

        assert probe.url.host == "api.x.ai"

    def test_configured_model_named_without_a_credential_still_inherits_its_config(self, monkeypatch):
        probe = self._probe(
            monkeypatch,
            self._wildcard_deployment(api_key=self.OTHER_DEPLOYMENT_KEY, api_base=self.OTHER_DEPLOYMENT_BASE),
            {"model": "xai/grok-4", "custom_llm_provider": "xai"},
        )

        assert probe.headers["authorization"] == f"Bearer {self.OTHER_DEPLOYMENT_KEY}"
        assert probe.url.host == "other-deployment.example"

    @pytest.mark.parametrize("blank", [None, ""])
    def test_blank_request_api_key_probes_with_the_deployments_own_key(self, monkeypatch, blank):
        from litellm.types.router import Deployment, LiteLLM_Params

        monkeypatch.setenv("XAI_API_KEY", "proxy-env-key")
        probe = self._probe(
            monkeypatch,
            self._wildcard_deployment(api_key=self.OTHER_DEPLOYMENT_KEY),
            {"model": "xai/grok-4", "custom_llm_provider": "xai", "api_key": blank},
            deployment_by_id=Deployment(
                model_name="grok-4",
                litellm_params=LiteLLM_Params(model="xai/grok-4", api_key=self.CREDENTIAL_KEY),
                model_info={"id": "configured-deployment"},
            ),
            request_model_info={"id": "configured-deployment", "mode": "chat"},
        )

        assert probe.headers["authorization"] == f"Bearer {self.CREDENTIAL_KEY}"

    @pytest.mark.parametrize("blank", [None, ""])
    def test_blank_request_api_base_probes_the_deployments_own_endpoint(self, monkeypatch, blank):
        from litellm.types.router import Deployment, LiteLLM_Params

        monkeypatch.setenv("XAI_API_KEY", "proxy-env-key")
        probe = self._probe(
            monkeypatch,
            self._wildcard_deployment(api_key=self.OTHER_DEPLOYMENT_KEY),
            {"model": "xai/grok-4", "custom_llm_provider": "xai", "api_base": blank},
            deployment_by_id=Deployment(
                model_name="grok-4",
                litellm_params=LiteLLM_Params(
                    model="xai/grok-4", api_key=self.CREDENTIAL_KEY, api_base="https://configured.example/v1"
                ),
                model_info={"id": "configured-deployment"},
            ),
            request_model_info={"id": "configured-deployment", "mode": "chat"},
        )

        assert probe.url.host == "configured.example"
        assert probe.headers["authorization"] == f"Bearer {self.CREDENTIAL_KEY}"

    def test_deployment_probed_by_id_keeps_the_endpoint_it_is_configured_with(self, monkeypatch):
        """The model detail page always echoes back the credential the deployment already uses."""
        from litellm.types.router import Deployment, LiteLLM_Params

        monkeypatch.setattr(litellm, "credential_list", [self._credential(api_key=self.CREDENTIAL_KEY)])

        probe = self._probe(
            monkeypatch,
            self._wildcard_deployment(api_key=self.OTHER_DEPLOYMENT_KEY, api_base=self.OTHER_DEPLOYMENT_BASE),
            self.REQUEST,
            deployment_by_id=Deployment(
                model_name="grok-4",
                litellm_params=LiteLLM_Params(
                    model="xai/grok-4",
                    api_base="https://configured.example/v1",
                    litellm_credential_name="my-xai-cred",
                ),
                model_info={"id": "configured-deployment"},
            ),
            request_model_info={"id": "configured-deployment", "mode": "chat"},
        )

        assert probe.url.host == "configured.example"
        assert probe.headers["authorization"] == f"Bearer {self.CREDENTIAL_KEY}"


class TestNoRedisWarning:
    """`show_no_redis_warning` drives the Admin UI's default-on "no Redis" banner."""

    @staticmethod
    def _router(redis_cache):
        return SimpleNamespace(health=lambda: SimpleNamespace(store=SimpleNamespace(redis_cache=redis_cache)))

    @staticmethod
    def _prisma_with_workers(live_workers=None, error=None):
        prisma = MagicMock()
        if error is not None:
            prisma.db.query_raw = AsyncMock(side_effect=error)
        else:
            prisma.db.query_raw = AsyncMock(return_value=[{"live_workers": live_workers}])
        return prisma

    @pytest.mark.asyncio
    async def test_warns_when_no_redis_and_no_db_to_count_workers(self, monkeypatch):
        monkeypatch.delenv("LITELLM_DISABLE_NO_REDIS_WARNING", raising=False)
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", None),
            patch("litellm.proxy.proxy_server.llm_router", self._router(None)),
            patch("litellm.proxy.proxy_server.prisma_client", None),
        ):
            assert await _show_no_redis_warning() is True

    @pytest.mark.asyncio
    async def test_warns_when_there_is_no_router_at_all(self, monkeypatch):
        monkeypatch.delenv("LITELLM_DISABLE_NO_REDIS_WARNING", raising=False)
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", None),
            patch("litellm.proxy.proxy_server.llm_router", None),
            patch("litellm.proxy.proxy_server.prisma_client", None),
        ):
            assert await _show_no_redis_warning() is True

    @pytest.mark.asyncio
    async def test_stays_quiet_for_a_confirmed_single_worker(self, monkeypatch):
        """One live worker needs no cross-worker coordination, so no env var is needed."""
        monkeypatch.delenv("LITELLM_DISABLE_NO_REDIS_WARNING", raising=False)
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", None),
            patch("litellm.proxy.proxy_server.llm_router", self._router(None)),
            patch("litellm.proxy.proxy_server.prisma_client", self._prisma_with_workers(1)),
        ):
            assert await _show_no_redis_warning() is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("live_workers", [2, 5])
    async def test_warns_when_multiple_workers_share_the_db(self, monkeypatch, live_workers):
        monkeypatch.delenv("LITELLM_DISABLE_NO_REDIS_WARNING", raising=False)
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", None),
            patch("litellm.proxy.proxy_server.llm_router", self._router(None)),
            patch("litellm.proxy.proxy_server.prisma_client", self._prisma_with_workers(live_workers)),
        ):
            assert await _show_no_redis_warning() is True

    @pytest.mark.asyncio
    async def test_warns_when_the_worker_census_is_empty(self, monkeypatch):
        """Zero rows means the census cannot CONFIRM a single worker, so warn."""
        monkeypatch.delenv("LITELLM_DISABLE_NO_REDIS_WARNING", raising=False)
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", None),
            patch("litellm.proxy.proxy_server.llm_router", self._router(None)),
            patch("litellm.proxy.proxy_server.prisma_client", self._prisma_with_workers(0)),
        ):
            assert await _show_no_redis_warning() is True

    @pytest.mark.asyncio
    async def test_warns_when_the_worker_census_query_fails(self, monkeypatch):
        monkeypatch.delenv("LITELLM_DISABLE_NO_REDIS_WARNING", raising=False)
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", None),
            patch("litellm.proxy.proxy_server.llm_router", self._router(None)),
            patch(
                "litellm.proxy.proxy_server.prisma_client",
                self._prisma_with_workers(error=RuntimeError("db down")),
            ),
        ):
            assert await _show_no_redis_warning() is True

    @pytest.mark.asyncio
    async def test_stays_quiet_when_a_coordination_redis_is_configured(self, monkeypatch):
        monkeypatch.delenv("LITELLM_DISABLE_NO_REDIS_WARNING", raising=False)
        prisma = self._prisma_with_workers(5)
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", MagicMock()),
            patch("litellm.proxy.proxy_server.llm_router", self._router(None)),
            patch("litellm.proxy.proxy_server.prisma_client", prisma),
        ):
            assert await _show_no_redis_warning() is False
        prisma.db.query_raw.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("coordination_redis, router_redis", [(MagicMock(), None), (None, MagicMock())])
    async def test_redis_answers_before_the_env_var_is_looked_up(self, monkeypatch, coordination_redis, router_redis):
        monkeypatch.setattr(
            _health_endpoints_module,
            "get_secret_bool",
            MagicMock(side_effect=AssertionError("env var looked up although Redis is configured")),
        )
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", coordination_redis),
            patch("litellm.proxy.proxy_server.llm_router", self._router(router_redis)),
            patch("litellm.proxy.proxy_server.prisma_client", self._prisma_with_workers(5)),
        ):
            assert await _show_no_redis_warning() is False

    @pytest.mark.asyncio
    async def test_stays_quiet_when_only_the_router_has_redis(self, monkeypatch):
        """router_settings.redis_host alone backs cooldowns and usage-based routing."""
        monkeypatch.delenv("LITELLM_DISABLE_NO_REDIS_WARNING", raising=False)
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", None),
            patch("litellm.proxy.proxy_server.llm_router", self._router(MagicMock())),
            patch("litellm.proxy.proxy_server.prisma_client", self._prisma_with_workers(5)),
        ):
            assert await _show_no_redis_warning() is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", ["true", "True"])
    async def test_env_var_suppresses_the_warning_despite_multiple_workers(self, monkeypatch, value):
        monkeypatch.setenv("LITELLM_DISABLE_NO_REDIS_WARNING", value)
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", None),
            patch("litellm.proxy.proxy_server.llm_router", self._router(None)),
            patch("litellm.proxy.proxy_server.prisma_client", self._prisma_with_workers(5)),
        ):
            assert await _show_no_redis_warning() is False

    @pytest.mark.asyncio
    async def test_env_var_set_false_keeps_the_warning_for_multiple_workers(self, monkeypatch):
        monkeypatch.setenv("LITELLM_DISABLE_NO_REDIS_WARNING", "false")
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", None),
            patch("litellm.proxy.proxy_server.llm_router", self._router(None)),
            patch("litellm.proxy.proxy_server.prisma_client", self._prisma_with_workers(2)),
        ):
            assert await _show_no_redis_warning() is True

    @pytest.mark.asyncio
    async def test_env_var_set_false_does_not_force_the_warning_for_a_single_worker(self, monkeypatch):
        monkeypatch.setenv("LITELLM_DISABLE_NO_REDIS_WARNING", "false")
        with (
            patch("litellm.proxy.proxy_server.redis_usage_cache", None),
            patch("litellm.proxy.proxy_server.llm_router", self._router(None)),
            patch("litellm.proxy.proxy_server.prisma_client", self._prisma_with_workers(1)),
        ):
            assert await _show_no_redis_warning() is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("has_prisma_client", [True, False])
    async def test_readiness_details_carries_the_flag(self, monkeypatch, has_prisma_client):
        monkeypatch.delenv("LITELLM_DISABLE_NO_REDIS_WARNING", raising=False)
        prisma_client = self._prisma_with_workers(2) if has_prisma_client else None
        database = None if prisma_client is None else _database(prisma_client)
        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
            patch("litellm.proxy.proxy_server.redis_usage_cache", None),
            patch("litellm.proxy.proxy_server.llm_router", self._router(None)),
            patch.object(
                _health_endpoints_module,
                "_db_health_readiness_check",
                AsyncMock(return_value={"status": "connected"}),
            ),
        ):
            details = await _health_endpoints_module._get_health_readiness_details(database)
        assert details["show_no_redis_warning"] is True

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
            patch("litellm.proxy.proxy_server.redis_usage_cache", MagicMock()),
            patch.object(
                _health_endpoints_module,
                "_db_health_readiness_check",
                AsyncMock(return_value={"status": "connected"}),
            ),
        ):
            details = await _health_endpoints_module._get_health_readiness_details(database)
        assert details["show_no_redis_warning"] is False


@pytest.mark.asyncio
async def test_health_services_endpoint_ms_teams_posts_adaptive_card():
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_post = AsyncMock(return_value=mock_response)
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.slack_alerting_instance.async_http_handler.post = mock_post

    with (
        patch(  # test-quality-ok: endpoint reads proxy_server module globals, same pattern as sibling tests
            "litellm.proxy.proxy_server.general_settings",
            {"alerting": ["ms_teams"]},
        ),
        patch(  # test-quality-ok: endpoint reads proxy_server module globals, same pattern as sibling tests
            "litellm.proxy.proxy_server.proxy_logging_obj",
            mock_proxy_logging,
        ),
        patch.dict("os.environ", {"MS_TEAMS_WEBHOOK_URL": "https://teams.example/webhook"}),
    ):
        result = await health_services_endpoint(service="ms_teams")

    assert result["status"] == "success"
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["url"] == "https://teams.example/webhook"
    sent_body = json.loads(call_kwargs["data"])
    assert sent_body["type"] == "message"
    assert sent_body["attachments"][0]["contentType"] == "application/vnd.microsoft.card.adaptive"


@pytest.mark.asyncio
async def test_health_services_endpoint_ms_teams_surfaces_delivery_failure():
    mock_response = MagicMock()
    mock_response.status_code = 400
    mock_response.text = "Invalid webhook"
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.slack_alerting_instance.async_http_handler.post = AsyncMock(return_value=mock_response)

    with (
        patch(  # test-quality-ok: endpoint reads proxy_server module globals, same pattern as sibling tests
            "litellm.proxy.proxy_server.general_settings",
            {"alerting": ["ms_teams"]},
        ),
        patch(  # test-quality-ok: endpoint reads proxy_server module globals, same pattern as sibling tests
            "litellm.proxy.proxy_server.proxy_logging_obj",
            mock_proxy_logging,
        ),
        patch.dict("os.environ", {"MS_TEAMS_WEBHOOK_URL": "https://teams.example/webhook"}),
    ):
        with pytest.raises(ProxyException) as exc_info:
            await health_services_endpoint(service="ms_teams")

    assert "status 400" in str(exc_info.value.message)


def _slack_test_alert_patches(proxy_logging: MagicMock) -> contextlib.ExitStack:
    stack: Final = contextlib.ExitStack()
    stack.enter_context(
        patch(  # test-quality-ok: endpoint reads proxy_server module globals, same pattern as sibling tests
            "litellm.proxy.proxy_server.general_settings",
            {"alerting": ["slack"]},
        )
    )
    stack.enter_context(
        patch(  # test-quality-ok: endpoint reads proxy_server module globals, same pattern as sibling tests
            "litellm.proxy.proxy_server.proxy_logging_obj",
            proxy_logging,
        )
    )
    stack.enter_context(patch("litellm.proxy.proxy_server.prisma_client", None))
    return stack


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "saved_webhooks",
    [None, {"llm_exceptions": "", "budget_alerts": "https://chat.example.com/hooks/budget"}],
    ids=["no-webhook", "one-alert-type-without-webhook"],
)
async def test_health_services_endpoint_slack_reports_alert_types_without_a_webhook(
    monkeypatch: pytest.MonkeyPatch, saved_webhooks: dict[str, str] | None
) -> None:
    from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting

    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("ALERTING_WEBHOOK_URL", raising=False)
    slack_alerting: Final = SlackAlerting(alerting=["slack"], alert_to_webhook_url=saved_webhooks)
    proxy_logging: Final = MagicMock(slack_alerting_instance=slack_alerting, alerting_handler=AsyncMock())

    with _slack_test_alert_patches(proxy_logging), pytest.raises(ProxyException) as exc_info:
        await health_services_endpoint(service="slack")

    assert exc_info.value.code == "422"
    assert "SLACK_WEBHOOK_URL" in exc_info.value.message
    proxy_logging.alerting_handler.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("default_webhook", "saved_webhooks"),
    [
        ("https://chat.example.com/hooks/default", None),
        (None, {"llm_exceptions": "https://chat.example.com/hooks/exceptions"}),
    ],
    ids=["default-webhook", "webhook-for-each-alert-type"],
)
async def test_health_services_endpoint_slack_sends_test_alerts_when_every_alert_type_has_a_webhook(
    monkeypatch: pytest.MonkeyPatch, default_webhook: str | None, saved_webhooks: dict[str, str] | None
) -> None:
    from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting

    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("ALERTING_WEBHOOK_URL", raising=False)
    slack_alerting: Final = SlackAlerting(
        alerting=["slack"], alert_to_webhook_url=saved_webhooks, default_webhook_url=default_webhook
    )
    proxy_logging: Final = MagicMock(slack_alerting_instance=slack_alerting, alerting_handler=AsyncMock())

    with _slack_test_alert_patches(proxy_logging):
        result: Final = await health_services_endpoint(service="slack")

    assert result["status"] == "success"
    assert proxy_logging.alerting_handler.await_count == 1


@pytest.mark.asyncio
async def test_health_services_endpoint_ms_teams_requires_alerting_config():
    with patch(  # test-quality-ok: endpoint reads proxy_server module globals, same pattern as sibling tests
        "litellm.proxy.proxy_server.general_settings",
        {"alerting": ["slack"]},
    ):
        with pytest.raises(ProxyException):
            await health_services_endpoint(service="ms_teams")


def test_test_model_connection_accepts_image_edit_mode(monkeypatch):
    """
    Regression: /health/test_connection rejected mode=image_edit with a 422
    before image_edit was added to its mode Literal, breaking the UI Test
    Connection button for image edit deployments.
    """
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()

    app = FastAPI()
    app.include_router(_health_endpoints_module.router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    client = TestClient(app)

    with (
        patch(  # test-quality-ok: the endpoint reads the proxy-global DB client and 500s when it is None; it has no injection seam
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        respx.mock(assert_all_called=True) as respx_mock,
    ):
        respx_mock.post(host="api.openai.com", path="/v1/images/edits").respond(
            json={"created": 1700000000, "data": [{"b64_json": TEST_IMAGE_BASE64}]}
        )
        response = client.post(
            "/health/test_connection",
            json={
                "mode": "image_edit",
                "litellm_params": {"model": "openai/gpt-image-2", "api_key": "sk-test"},
            },
        )

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "success"


_TYPESAFE_TEST_CONNECTION: Final = (
    {"model": "typesafe/jev-latest", "api_key": "sk-test"},
    "https://api.typesafe.ai/v1/systemone",
    {
        "model": "jev-latest",
        "answers": {"reachable": {"type": "noul", "noul": 1.0}},
        "usage": {"input_tokens": 12, "output_tokens": 1},
    },
)
_CLAIRIC_TEST_CONNECTION: Final = (
    {
        "model": "cloudflare/clairic",
        "api_key": "sk-test",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/acct/ai/run",
    },
    "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clairic",
    {
        "result": {
            "model": "clairic",
            "answers": {"status": {"type": "text", "value": "ok"}},
            "truncated": False,
            "usage": {"input_tokens": 9, "output_tokens": 0},
        },
        "success": True,
    },
)


@pytest.mark.parametrize(
    ("mode", "litellm_params", "upstream_url", "upstream_json"),
    (
        ("decisions", *_TYPESAFE_TEST_CONNECTION),
        ("evaluation", *_TYPESAFE_TEST_CONNECTION),
        ("extraction", *_CLAIRIC_TEST_CONNECTION),
    ),
    ids=("decisions", "legacy-evaluation", "extraction"),
)
def test_test_model_connection_accepts_decision_and_extraction_modes(
    monkeypatch,
    mode: Literal["evaluation", "decisions", "extraction"],
    litellm_params: Mapping[str, str],
    upstream_url: str,
    upstream_json: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()

    app = FastAPI()
    app.include_router(_health_endpoints_module.router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    client = TestClient(app)

    with (
        patch(  # test-quality-ok: endpoint reads the proxy-global DB client and 500s when it is None; it has no injection seam
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        respx.mock(assert_all_called=True) as respx_mock,
    ):
        upstream = respx_mock.post(upstream_url).respond(json=upstream_json)
        response = client.post("/health/test_connection", json={"mode": mode, "litellm_params": litellm_params})

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "success"
    assert upstream.called


def _pointfive_admin() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(token="admin-token", user_id="admin-user", user_role=LitellmUserRoles.PROXY_ADMIN)


@pytest.mark.asyncio
async def test_health_services_endpoint_pointfive_without_a_key_is_unhealthy_not_a_server_error(monkeypatch):
    """
    The logger refuses to start without an api key.

    That refusal is the answer the operator asked for, so it has to come back as an
    unhealthy result rather than a 500 from the endpoint.
    """
    import litellm.integrations.pointfive as pointfive_package

    def refuse(**_):
        raise ValueError("pointfive logging requires an api key. Set POINTFIVE_API_KEY")

    monkeypatch.setattr(pointfive_package, "PointFiveLogger", refuse)

    result = await health_services_endpoint(user_api_key_dict=_pointfive_admin(), service="pointfive")

    assert result["status"] == "unhealthy"
    assert "requires an api key" in result["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    [
        LitellmUserRoles.INTERNAL_USER,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        LitellmUserRoles.TEAM,
        LitellmUserRoles.CUSTOMER,
    ],
)
async def test_health_services_endpoint_pointfive_blocks_non_admin(monkeypatch, role):
    """
    The ping travels on the proxy-wide PointFive credential and stamps liveness at PointFive.

    A tenant key must not be able to keep an integration looking alive, or read back
    account-level authentication failures through it.
    """
    import litellm.integrations.pointfive as pointfive_package
    from litellm.proxy._types import ProxyException

    logger_class = MagicMock()
    monkeypatch.setattr(pointfive_package, "PointFiveLogger", logger_class)

    with pytest.raises(ProxyException) as raised:
        await health_services_endpoint(
            user_api_key_dict=UserAPIKeyAuth(token="t", user_id="u", user_role=role), service="pointfive"
        )

    assert str(raised.value.code) == "403"
    logger_class.assert_not_called()


@pytest.mark.asyncio
async def test_health_services_endpoint_langfuse_missing_keys_errors(monkeypatch):
    """v2 raised out of ``auth_check`` and the endpoint printed the server's answer; the v4 check
    returns the failure as a value, and the endpoint has to error with that reason rather than a
    generic credentials message that reads the same for an outage and a bad key."""
    import litellm.integrations.langfuse.langfuse as langfuse_module
    from litellm.integrations.langfuse.langfuse_sdk import AuthCheckFailure

    logger_class = MagicMock()
    logger_class.return_value.api_client.auth_check.return_value = AuthCheckFailure(
        "connection refused by lf.internal.example"
    )
    monkeypatch.setattr(langfuse_module, "LangFuseLogger", logger_class)

    with pytest.raises(ProxyException, match="auth_check failed") as raised:
        await health_services_endpoint(service="langfuse")
    assert "connection refused by lf.internal.example" in str(raised.value.message)


@pytest.mark.asyncio
async def test_health_services_reports_an_unknown_service_as_a_request_error_not_an_auth_error() -> None:
    with pytest.raises(ProxyException) as exc_info:
        await health_services_endpoint(service="totally_unknown_service_xyz")

    assert (exc_info.value.code, exc_info.value.type) == ("400", "invalid_request_error")
    assert "Authentication Error" not in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
async def test_unsaved_chatgpt_account_probe_requires_proxy_admin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, admin: bool
) -> None:
    from starlette.requests import Request
    from litellm.proxy import proxy_server

    monkeypatch.setenv("CHATGPT_AUTH_FILE", str(tmp_path / "missing-default-auth.json"))
    auth_file: Final = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps({"access_token": "token-probe", "account_id": "acct-probe", "expires_at": 4102444800})
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    output: Final = {
        "id": "msg_probe",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
    }
    response: Final = {
        "id": "resp_probe",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": "gpt-6.1-sol",
        "output": [output],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post("https://chatgpt.com/backend-api/codex/responses").respond(
            200,
            text="data: " + json.dumps({"type": "response.completed", "response": response}) + "\n\n",
            headers={"content-type": "text/event-stream"},
        )
        call: Final = health_test_model_connection(
            request=Request({"type": "http", "headers": []}),
            mode="responses",
            litellm_params={"model": "chatgpt/gpt-6.1-sol", "chatgpt_auth_file": str(auth_file)},
            model_info={},
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN if admin else LitellmUserRoles.INTERNAL_USER, token="test-key"
            ),
        )
        if admin:
            result: Final = await call
            assert result["status"] == "success"
            assert upstream.calls.last.request.headers["Authorization"] == "Bearer token-probe"
            assert upstream.calls.last.request.headers["ChatGPT-Account-Id"] == "acct-probe"
            assert isinstance(json.loads(upstream.calls.last.request.content)["input"], list)
        else:
            with pytest.raises(ProxyException) as error:
                await call
            assert error.value.code == "403"
            assert len(upstream.calls) == 0
