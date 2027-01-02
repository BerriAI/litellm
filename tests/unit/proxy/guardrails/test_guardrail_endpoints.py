import json
import socket
import types
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import partial
from datetime import datetime, timezone
from types import MappingProxyType, ModuleType
from typing import Dict, Final, List, Literal, NamedTuple, Optional, cast
from unittest.mock import AsyncMock, Mock, create_autospec

import httpx
import pytest
import yaml
from fastapi import FastAPI, HTTPException, Request
from pydantic import JsonValue, ValidationError
from pytest_mock import MockerFixture

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.exceptions import ModifyResponseException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy._types import ConfigGeneralSettings, LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.guardrails.content_filter_data import DATA_ROOTS
from litellm.proxy.guardrails.guardrail_endpoints import (
    CreateGuardrailRequest,
    ListGuardrailsResponse,
    PatchGuardrailRequest,
    RegisterGuardrailRequest,
    TestCustomCodeGuardrailRequest,
    UpdateGuardrailRequest,
    _get_guardrails_list_response,
    _guardrail_request_metadata,
    apply_guardrail,
    approve_guardrail_submission,
    create_guardrail,
    delete_guardrail,
    get_category_yaml,
    get_guardrail_info,
    get_guardrail_submission,
    get_guardrail_ui_settings,
    list_guardrail_submissions,
    list_guardrails_v2,
    patch_guardrail,
    register_guardrail,
    reject_guardrail_submission,
    update_guardrail,
)
from litellm.proxy.guardrails.guardrail_endpoints import (
    test_custom_code_guardrail as run_custom_code_test_endpoint,
)
from litellm.proxy.guardrails.guardrail_hooks.azure.prompt_shield import AzureContentSafetyPromptShieldGuardrail
from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import BedrockGuardrail
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

MOCK_ADMIN_USER = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
_REQUEST: Final = Request(scope={"type": "http"})
from litellm.proxy.guardrails.guardrail_registry import (
    InMemoryGuardrailHandler,
    encrypt_guardrail_litellm_params,
    guardrail_from_db_row,
)
from litellm.types.guardrails import (
    ApplyGuardrailRequest,
    BaseLitellmParams,
    Guardrail,
    GuardrailEventHooks,
    GuardrailInfoResponse,
    LitellmParams,
)
from litellm.types.utils import GenericGuardrailAPIInputs


@pytest.fixture(autouse=True)
def _hostnames_resolve_to_a_public_address(monkeypatch: pytest.MonkeyPatch) -> None:
    def getaddrinfo(host: str, port: int, *args: object, **kwargs: object) -> list[tuple[object, ...]]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr("litellm.litellm_core_utils.url_utils.socket.getaddrinfo", getaddrinfo)


# Mock data for testing
MOCK_DB_GUARDRAIL = {
    "guardrail_id": "test-db-guardrail",
    "guardrail_name": "Test DB Guardrail",
    "litellm_params": {
        "guardrail": "test.guardrail",
        "mode": "pre_call",
    },
    "guardrail_info": {"description": "Test guardrail from DB"},
    "created_at": datetime.now(),
    "updated_at": datetime.now(),
}


def test_get_guardrails_list_response() -> None:
    sample_config: Final = [
        {
            "guardrail_name": "test-guard",
            "litellm_params": {
                "guardrail": "test-guard",
                "mode": "pre_call",
                "api_key": "test-api-key",
                "api_base": "test-api-base",
            },
            "guardrail_info": {
                "params": [
                    {
                        "name": "toxicity_score",
                        "type": "float",
                        "description": "Score between 0-1",
                    }
                ]
            },
        }
    ]

    response: Final = _get_guardrails_list_response(sample_config)
    assert isinstance(response, ListGuardrailsResponse)
    assert response.guardrails[0].guardrail_name == "test-guard"
    assert response.guardrails[0].guardrail_info == {
        "params": [
            {
                "name": "toxicity_score",
                "type": "float",
                "description": "Score between 0-1",
            }
        ]
    }

    empty_response: Final = _get_guardrails_list_response([])
    assert isinstance(empty_response, ListGuardrailsResponse)
    assert empty_response.guardrails == []

    minimal_response: Final = _get_guardrails_list_response(
        [
            {
                "guardrail_name": "minimal-guard",
                "litellm_params": {"guardrail": "minimal-guard", "mode": "pre_call"},
            }
        ]
    )
    assert isinstance(minimal_response, ListGuardrailsResponse)
    assert minimal_response.guardrails[0].guardrail_name == "minimal-guard"
    assert minimal_response.guardrails[0].guardrail_info is None


_INVALID_SCOPE_LITELLM_PARAMS: Final = MappingProxyType(
    {
        "guardrail": "litellm_content_filter",
        "mode": "pre_call",
        "logging_only_scope": "Input",
        "blocked_words": [{"keyword": "synthetic blocked phrase", "action": "BLOCK"}],
    }
)
_INVALID_SCOPE_DB_GUARDRAIL: Final = MappingProxyType(
    {
        "guardrail_id": "invalid-scope-db-guardrail",
        "guardrail_name": "Invalid scope DB guardrail",
        "litellm_params": _INVALID_SCOPE_LITELLM_PARAMS,
        "guardrail_info": MappingProxyType({}),
    }
)
_INVALID_SCOPE_IN_MEMORY_GUARDRAIL: Final = MappingProxyType(
    {
        "guardrail_id": "invalid-scope-in-memory-guardrail",
        "guardrail_name": "Invalid scope in-memory guardrail",
        "litellm_params": _INVALID_SCOPE_LITELLM_PARAMS,
        "guardrail_info": MappingProxyType({}),
    }
)
_VALID_SCOPE_DB_GUARDRAIL: Final = MappingProxyType(
    {
        "guardrail_id": "valid-scope-db-guardrail",
        "guardrail_name": "Valid scope DB guardrail",
        "litellm_params": MappingProxyType(
            {
                "guardrail": "litellm_content_filter",
                "mode": "pre_call",
                "logging_only_scope": "output",
                "blocked_words": [{"keyword": "synthetic blocked phrase", "action": "BLOCK"}],
            }
        ),
        "guardrail_info": MappingProxyType({}),
    }
)

MOCK_CONFIG_GUARDRAIL = {
    "guardrail_id": "test-config-guardrail",
    "guardrail_name": "Test Config Guardrail",
    "litellm_params": {
        "guardrail": "hide-secrets",
        "mode": "during_call",
    },
    "guardrail_info": {"description": "Test guardrail from config"},
}

MOCK_GUARDRAIL = Guardrail(
    guardrail_name=MOCK_CONFIG_GUARDRAIL["guardrail_name"],
    litellm_params=LitellmParams(**MOCK_CONFIG_GUARDRAIL["litellm_params"]),
    guardrail_info=MOCK_CONFIG_GUARDRAIL["guardrail_info"],
)

MOCK_CREATE_REQUEST = CreateGuardrailRequest(guardrail=MOCK_GUARDRAIL)
MOCK_UPDATE_REQUEST = UpdateGuardrailRequest(guardrail=MOCK_GUARDRAIL)
MOCK_PATCH_REQUEST = PatchGuardrailRequest(
    guardrail_name="Updated Test Guardrail",
    litellm_params={"guardrail": "presidio", "mode": "post_call"},
    guardrail_info={"description": "Updated test guardrail"},
)


class _PatchScopeSupportedGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: str,
        logging_obj: object | None = None,
    ) -> GenericGuardrailAPIInputs:
        return inputs


class _PatchDescriptionScanGuardrail(_PatchScopeSupportedGuardrail):
    def supports_scan_tool_descriptions_as_text(self) -> bool:
        return True


class _PatchScopeUnsupportedGuardrail(_PatchScopeSupportedGuardrail):
    async def async_logging_hook(
        self,
        kwargs: dict[str, object],
        result: object,
        call_type: str,
    ) -> tuple[dict[str, object], object]:
        return kwargs, result


def _patch_scope_initializer(
    callback_type: type[CustomGuardrail],
) -> Callable[[LitellmParams, Guardrail], CustomGuardrail]:
    def _initializer(litellm_params: LitellmParams, guardrail: Guardrail) -> CustomGuardrail:
        import litellm

        callback = callback_type(
            guardrail_name=guardrail["guardrail_name"],
            event_hook=litellm_params.mode,
            default_on=litellm_params.default_on,
        )
        litellm.logging_callback_manager.add_litellm_callback(callback)
        return callback

    return _initializer


@pytest.fixture
def mock_prisma_client(mocker):
    """Mock Prisma client for testing"""
    mock_client = mocker.Mock()
    # Create async mocks for the database methods
    mock_client.db = mocker.Mock()
    mock_client.db.litellm_guardrailstable = mocker.Mock()
    mock_client.db.litellm_guardrailstable.find_many = AsyncMock(return_value=[MOCK_DB_GUARDRAIL])
    mock_client.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=MOCK_DB_GUARDRAIL)
    return mock_client


@pytest.fixture
def mock_in_memory_handler(mocker):
    """Mock InMemoryGuardrailHandler for testing"""
    mock_handler = mocker.Mock(spec=InMemoryGuardrailHandler)
    mock_handler.list_in_memory_guardrails.return_value = [MOCK_CONFIG_GUARDRAIL]
    mock_handler.get_guardrail_by_id.return_value = MOCK_CONFIG_GUARDRAIL
    mock_handler.get_source.return_value = "config"
    mock_handler.initialize_guardrail = mocker.Mock()
    mock_handler.sync_guardrail_from_db = mocker.Mock()
    mock_handler.delete_in_memory_guardrail = mocker.Mock()
    mock_handler.reconcile_db_guardrails = mocker.Mock(return_value=[])
    return mock_handler


@pytest.fixture
def mock_guardrail_registry(mocker):
    """Mock GuardrailRegistry for testing"""
    mock_registry = mocker.Mock()
    mock_registry.add_guardrail_to_db = AsyncMock(
        return_value={**MOCK_DB_GUARDRAIL, "guardrail_id": "new-test-guardrail-id"}
    )
    mock_registry.delete_guardrail_from_db = AsyncMock(return_value=MOCK_DB_GUARDRAIL)
    mock_registry.get_guardrail_by_id_from_db = AsyncMock(return_value=MOCK_DB_GUARDRAIL)
    mock_registry.update_guardrail_in_db = AsyncMock(return_value=MOCK_DB_GUARDRAIL)
    return mock_registry


def _setup_patch_scope_guardrail(
    mocker,
    monkeypatch,
    mock_guardrail_registry,
    callback_type: type[CustomGuardrail],
    guardrail_type: str,
    litellm_params: dict[str, object],
) -> tuple[InMemoryGuardrailHandler, Guardrail]:
    from litellm.proxy.guardrails import guardrail_registry as registry_module

    guardrail: Guardrail = {
        "guardrail_id": "patch-scope-test",
        "guardrail_name": "Patch scope test",
        "litellm_params": {"guardrail": guardrail_type, **litellm_params},
        "guardrail_info": {},
    }
    mock_guardrail_registry.get_guardrail_by_id_from_db.return_value = guardrail
    mock_guardrail_registry.update_guardrail_in_db.return_value = guardrail
    monkeypatch.setitem(
        registry_module.guardrail_initializer_registry,
        guardrail_type,
        _patch_scope_initializer(callback_type),
    )
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=guardrail, source="db")
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())
    mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_guardrail_registry)
    mocker.patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", handler)
    return handler, guardrail


@pytest.mark.asyncio
async def test_list_guardrails_v2_with_db_and_config(mocker, mock_prisma_client, mock_in_memory_handler):
    """Test listing guardrails from both DB and config"""
    # Mock the prisma client
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    # Mock the in-memory handler
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    admin_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    response = await list_guardrails_v2(user_api_key_dict=admin_auth)

    assert len(response.guardrails) == 2

    # Check DB guardrail
    db_guardrail = next(g for g in response.guardrails if g.guardrail_id == "test-db-guardrail")
    assert db_guardrail.guardrail_name == "Test DB Guardrail"
    assert db_guardrail.guardrail_definition_location == "db"
    assert isinstance(db_guardrail.litellm_params, BaseLitellmParams)

    # Check config guardrail
    config_guardrail = next(g for g in response.guardrails if g.guardrail_id == "test-config-guardrail")
    assert config_guardrail.guardrail_name == "Test Config Guardrail"
    assert config_guardrail.guardrail_definition_location == "config"
    assert isinstance(config_guardrail.litellm_params, BaseLitellmParams)


@pytest.mark.asyncio
async def test_list_guardrails_v2_normalizes_invalid_scope_and_keeps_other_db_rows(
    mocker, mock_prisma_client, mock_in_memory_handler
):
    mock_prisma_client.db.litellm_guardrailstable.find_many.return_value = (
        _INVALID_SCOPE_DB_GUARDRAIL,
        _VALID_SCOPE_DB_GUARDRAIL,
    )
    mock_in_memory_handler.list_in_memory_guardrails.return_value = ()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    response: Final = await list_guardrails_v2(user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN))

    invalid_scope_row: Final = next(
        guardrail for guardrail in response.guardrails if guardrail.guardrail_id == "invalid-scope-db-guardrail"
    )
    assert invalid_scope_row.litellm_params is not None
    assert invalid_scope_row.litellm_params.logging_only_scope is None
    assert invalid_scope_row.litellm_params.mode == "pre_call"
    assert invalid_scope_row.litellm_params.guardrail == "litellm_content_filter"
    assert any(guardrail.guardrail_id == "valid-scope-db-guardrail" for guardrail in response.guardrails)


@pytest.mark.asyncio
async def test_list_guardrails_v2_normalizes_invalid_scope_in_memory(
    mocker, mock_prisma_client, mock_in_memory_handler
):
    mock_prisma_client.db.litellm_guardrailstable.find_many.return_value = ()
    mock_in_memory_handler.list_in_memory_guardrails.return_value = (_INVALID_SCOPE_IN_MEMORY_GUARDRAIL,)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    response: Final = await list_guardrails_v2(user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN))

    assert len(response.guardrails) == 1
    assert response.guardrails[0].litellm_params is not None
    assert response.guardrails[0].litellm_params.logging_only_scope is None
    assert response.guardrails[0].litellm_params.mode == "pre_call"
    assert response.guardrails[0].litellm_params.guardrail == "litellm_content_filter"


@pytest.mark.asyncio
async def test_list_guardrails_v2_skips_stale_db_backed_in_memory_entries(mocker):
    """
    A guardrail that's still in this pod's memory tagged source='db' but is no
    longer in the DB result (deleted on another pod, awaiting reconcile) must
    NOT surface in the list response — pre-fix it leaked as 'config'.
    """
    stale_guardrail = {
        "guardrail_id": "stale-db-id",
        "guardrail_name": "Stale DB Guardrail",
        "litellm_params": {"guardrail": "bedrock", "mode": "pre_call"},
        "guardrail_info": {},
    }
    mock_prisma_client = mocker.Mock()
    mock_prisma_client.db = mocker.Mock()
    mock_prisma_client.db.litellm_guardrailstable = mocker.Mock()
    mock_prisma_client.db.litellm_guardrailstable.find_many = AsyncMock(return_value=[])

    mock_in_memory_handler = mocker.Mock()
    mock_in_memory_handler.list_in_memory_guardrails.return_value = [stale_guardrail]
    mock_in_memory_handler.get_source.return_value = "db"

    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    admin_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    response = await list_guardrails_v2(user_api_key_dict=admin_auth)

    assert response.guardrails == []
    mock_in_memory_handler.get_source.assert_called_with("stale-db-id")


@pytest.mark.asyncio
async def test_get_guardrail_info_404s_stale_db_backed_entry(mocker, mock_prisma_client, mock_in_memory_handler):
    """
    Stale DB-backed entry (in-memory but not in DB) must 404 instead of being
    returned as if it were a config-loaded guardrail.
    """
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )
    mock_prisma_client.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=None)
    # In-memory still has it, but it's tagged as 'db' (stale, awaiting reconcile)
    mock_in_memory_handler.get_source.return_value = "db"

    with pytest.raises(HTTPException) as exc_info:
        await get_guardrail_info("stale-db-id", request=_REQUEST)

    assert exc_info.value.status_code == 404
    assert "not found" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_list_guardrails_v2_masks_sensitive_data_in_db_guardrails(mocker):
    """Test that sensitive litellm_params are masked for DB guardrails in list response"""
    db_guardrail_with_secrets = {
        "guardrail_id": "secret-db-guardrail",
        "guardrail_name": "DB Guardrail with Secrets",
        "litellm_params": {
            "guardrail": "azure/text_moderations",
            "mode": "pre_call",
            "api_key": "sk-9876567890abcdef",
            "api_base": "https://api.secret.example.com",
        },
        "guardrail_info": {"description": "Test guardrail"},
        "created_at": datetime.now(),
        "updated_at": datetime.now(),
    }

    mock_prisma_client = mocker.Mock()
    mock_prisma_client.db = mocker.Mock()
    mock_prisma_client.db.litellm_guardrailstable = mocker.Mock()
    mock_prisma_client.db.litellm_guardrailstable.find_many = AsyncMock(return_value=[db_guardrail_with_secrets])

    mock_in_memory_handler = mocker.Mock()
    mock_in_memory_handler.list_in_memory_guardrails.return_value = []

    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    admin_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    response = await list_guardrails_v2(user_api_key_dict=admin_auth)

    assert len(response.guardrails) == 1
    guardrail = response.guardrails[0]
    litellm_params = guardrail.litellm_params
    if isinstance(litellm_params, dict):
        params = litellm_params
    else:
        params = litellm_params.model_dump() if hasattr(litellm_params, "model_dump") else dict(litellm_params)

    # Sensitive keys (containing "key", "secret", "token", etc.) should be masked
    assert params["api_key"] != "sk-9876567890abcdef"
    assert "****" in str(params["api_key"])
    # Non-sensitive keys should remain unchanged
    assert params["guardrail"] == "azure/text_moderations"
    assert params["mode"] == "pre_call"
    assert params["api_base"] == "https://api.secret.example.com"


@pytest.mark.asyncio
async def test_list_guardrails_v2_masks_sensitive_data_in_config_guardrails(mocker):
    """Test that sensitive litellm_params are masked for in-memory/config guardrails in list response"""
    config_guardrail_with_secrets = {
        "guardrail_id": "secret-config-guardrail",
        "guardrail_name": "Config Guardrail with Secrets",
        "litellm_params": {
            "guardrail": "bedrock",
            "mode": "during_call",
            "api_key": "my-secret-bedrock-key",
            "vertex_credentials": "{sensitive_creds}",
        },
        "guardrail_info": {"description": "Test guardrail from config"},
    }

    mock_prisma_client = mocker.Mock()
    mock_prisma_client.db = mocker.Mock()
    mock_prisma_client.db.litellm_guardrailstable = mocker.Mock()
    mock_prisma_client.db.litellm_guardrailstable.find_many = AsyncMock(return_value=[])

    mock_in_memory_handler = mocker.Mock()
    mock_in_memory_handler.list_in_memory_guardrails.return_value = [config_guardrail_with_secrets]

    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    admin_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    response = await list_guardrails_v2(user_api_key_dict=admin_auth)

    assert len(response.guardrails) == 1
    guardrail = response.guardrails[0]
    litellm_params = guardrail.litellm_params
    if isinstance(litellm_params, dict):
        params = litellm_params
    else:
        params = litellm_params.model_dump() if hasattr(litellm_params, "model_dump") else dict(litellm_params)

    # Sensitive keys should be masked
    assert params["api_key"] != "my-secret-bedrock-key"
    assert "****" in str(params["api_key"])
    assert params["vertex_credentials"] != "{sensitive_creds}"
    assert "****" in str(params["vertex_credentials"])
    # Non-sensitive keys should remain unchanged
    assert params["guardrail"] == "bedrock"
    assert params["mode"] == "during_call"


@pytest.mark.asyncio
async def test_list_guardrails_v2_admin_viewer_sees_guardrails_of_teams_they_are_not_in(
    mocker,
):
    """
    proxy_admin_viewer reads the same unscoped list as proxy_admin: a team-owned
    guardrail must surface even though the viewer belongs to no teams.
    """
    other_team_guardrail = {
        "guardrail_id": "other-team-guardrail",
        "guardrail_name": "Other Team Guardrail",
        "litellm_params": {"guardrail": "bedrock", "mode": "pre_call"},
        "guardrail_info": {"description": "owned by a team the viewer is not in"},
        "team_id": "team-viewer-is-not-in",
        "created_at": datetime.now(),
        "updated_at": datetime.now(),
    }

    mock_prisma_client = mocker.Mock()
    mock_prisma_client.db = mocker.Mock()
    mock_prisma_client.db.litellm_guardrailstable = mocker.Mock()
    mock_prisma_client.db.litellm_guardrailstable.find_many = AsyncMock(return_value=[other_team_guardrail])

    mock_in_memory_handler = mocker.Mock()
    mock_in_memory_handler.list_in_memory_guardrails.return_value = []

    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )
    mock_get_user_team_ids = mocker.patch(
        "litellm.proxy.guardrails.guardrail_endpoints._get_user_team_ids",
        AsyncMock(return_value=[]),
    )

    viewer_auth = UserAPIKeyAuth(user_id="viewer-1", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
    response = await list_guardrails_v2(user_api_key_dict=viewer_auth)

    assert [g.guardrail_id for g in response.guardrails] == ["other-team-guardrail"]
    mock_get_user_team_ids.assert_not_called()


@pytest.mark.asyncio
async def test_list_guardrails_v2_masks_sensitive_data_for_admin_viewer(mocker):
    """
    Read parity for proxy_admin_viewer must not also hand out unmasked secrets.
    The guardrail is team-owned so it only reaches the viewer via the admin path.
    """
    other_team_guardrail_with_secrets = {
        "guardrail_id": "other-team-secret-guardrail",
        "guardrail_name": "Other Team Guardrail with Secrets",
        "litellm_params": {
            "guardrail": "azure/text_moderations",
            "mode": "pre_call",
            "api_key": "sk-viewer-must-not-see-this",
        },
        "guardrail_info": {},
        "team_id": "team-viewer-is-not-in",
        "created_at": datetime.now(),
        "updated_at": datetime.now(),
    }

    mock_prisma_client = mocker.Mock()
    mock_prisma_client.db = mocker.Mock()
    mock_prisma_client.db.litellm_guardrailstable = mocker.Mock()
    mock_prisma_client.db.litellm_guardrailstable.find_many = AsyncMock(
        return_value=[other_team_guardrail_with_secrets]
    )

    mock_in_memory_handler = mocker.Mock()
    mock_in_memory_handler.list_in_memory_guardrails.return_value = []

    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_endpoints._get_user_team_ids",
        AsyncMock(return_value=[]),
    )

    viewer_auth = UserAPIKeyAuth(user_id="viewer-1", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
    response = await list_guardrails_v2(user_api_key_dict=viewer_auth)

    guardrail = next(g for g in response.guardrails if g.guardrail_id == "other-team-secret-guardrail")
    params = guardrail.litellm_params.model_dump()
    assert params["api_key"] != "sk-viewer-must-not-see-this"
    assert "****" in str(params["api_key"])
    assert params["guardrail"] == "azure/text_moderations"


@pytest.mark.asyncio
async def test_get_guardrail_info_from_db(mocker, mock_prisma_client):
    """Test getting guardrail info from DB"""
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    response: Final = await get_guardrail_info("test-db-guardrail", request=_REQUEST)

    assert response.guardrail_id == "test-db-guardrail"
    assert response.guardrail_name == "Test DB Guardrail"
    assert isinstance(response.litellm_params, BaseLitellmParams)
    assert response.guardrail_info == {"description": "Test guardrail from DB"}


@pytest.mark.asyncio
async def test_get_guardrail_info_tolerates_invalid_stored_stream_scope(mocker, mock_prisma_client):
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mock_prisma_client.db.litellm_guardrailstable.find_unique = AsyncMock(
        return_value={
            **MOCK_DB_GUARDRAIL,
            "litellm_params": {
                **MOCK_DB_GUARDRAIL["litellm_params"],
                "stream_scope": "sometimes",
            },
        }
    )

    response = await get_guardrail_info("test-db-guardrail", request=_REQUEST)

    assert response.litellm_params.stream_scope is None


@pytest.mark.asyncio
async def test_get_guardrail_info_masks_header_secrets_but_not_user_chosen_names(mocker, mock_prisma_client):
    authorization = "-".join(("bearer", "header", "value", "one"))
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mock_prisma_client.db.litellm_guardrailstable.find_unique = AsyncMock(
        return_value={
            **MOCK_DB_GUARDRAIL,
            "litellm_params": {
                **MOCK_DB_GUARDRAIL["litellm_params"],
                "mode": {"tags": {"secret-project": "pre_call", "team-a": "post_call"}, "default": "pre_call"},
                "headers": {"Authorization": authorization, "X-Trace": "visible"},
                "custom_headers": {"X-Api-Token": authorization},
                "pii_entities_config": {"API_KEY": "BLOCK", "EMAIL_ADDRESS": "MASK"},
                "keyword_redaction_tag": "[REDACTED]",
            },
        }
    )

    params = (await get_guardrail_info("test-db-guardrail", request=_REQUEST)).litellm_params.model_dump(mode="json")

    assert params["keyword_redaction_tag"] == "[REDACTED]"
    assert params["headers"] == {"Authorization": "be****ne", "X-Trace": "visible"}
    assert params["custom_headers"] == {"X-Api-Token": "be****ne"}
    assert params["mode"]["tags"] == {"secret-project": "pre_call", "team-a": "post_call"}
    assert params["pii_entities_config"] == {"API_KEY": "BLOCK", "EMAIL_ADDRESS": "MASK"}


async def test_get_guardrail_info_normalizes_invalid_scope_from_db(
    mocker, mock_guardrail_registry, mock_in_memory_handler
):
    mock_guardrail_registry.get_guardrail_by_id_from_db.return_value = _INVALID_SCOPE_DB_GUARDRAIL
    mock_in_memory_handler.get_guardrail_by_id.return_value = None
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())
    mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_guardrail_registry)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    response: Final = await get_guardrail_info("invalid-scope-db-guardrail", request=_REQUEST)

    assert response.guardrail_id == "invalid-scope-db-guardrail"
    assert response.litellm_params is not None
    assert response.litellm_params.logging_only_scope is None
    assert response.litellm_params.mode == "pre_call"
    assert response.litellm_params.guardrail == "litellm_content_filter"


@pytest.mark.asyncio
async def test_get_guardrail_info_from_config(mocker, mock_prisma_client, mock_in_memory_handler):
    """Test getting guardrail info from config when not found in DB"""
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    # Mock DB to return None
    mock_prisma_client.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=None)

    response = await get_guardrail_info("test-config-guardrail", request=_REQUEST)

    assert response.guardrail_id == "test-config-guardrail"
    assert response.guardrail_name == "Test Config Guardrail"
    assert isinstance(response.litellm_params, BaseLitellmParams)
    assert response.guardrail_info == {"description": "Test guardrail from config"}


@pytest.mark.asyncio
async def test_get_guardrail_info_not_found(mocker, mock_prisma_client, mock_in_memory_handler):
    """Test getting guardrail info when not found in either DB or config"""
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    # Mock both DB and in-memory handler to return None
    mock_prisma_client.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=None)
    mock_in_memory_handler.get_guardrail_by_id.return_value = None

    with pytest.raises(HTTPException) as exc_info:
        await get_guardrail_info("non-existent-guardrail", request=_REQUEST)

    assert exc_info.value.status_code == 404
    assert "not found" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_list_guardrails_v2_without_prisma_returns_config_guardrails(mocker, mock_in_memory_handler):
    """
    A proxy without a DB must still list config-defined guardrails instead of
    raising 500 'Prisma client not initialized'.
    """
    mocker.patch("litellm.proxy.proxy_server.prisma_client", None)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    response = await list_guardrails_v2(user_api_key_dict=MOCK_ADMIN_USER)

    assert len(response.guardrails) == 1
    config_guardrail = response.guardrails[0]
    assert config_guardrail.guardrail_id == "test-config-guardrail"
    assert config_guardrail.guardrail_name == "Test Config Guardrail"
    assert config_guardrail.guardrail_definition_location == "config"


@pytest.mark.asyncio
async def test_list_guardrails_v2_without_prisma_non_admin_sees_unrestricted_config_guardrails(
    mocker, mock_in_memory_handler
):
    """
    A non-admin caller on a no-DB proxy must see config guardrails that carry
    no team_id restriction; the team lookup must not blow up without a DB.
    """
    mocker.patch("litellm.proxy.proxy_server.prisma_client", None)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    non_admin_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="internal-user-1")
    response = await list_guardrails_v2(user_api_key_dict=non_admin_auth)

    assert [g.guardrail_id for g in response.guardrails] == ["test-config-guardrail"]


@pytest.mark.asyncio
async def test_get_guardrail_info_without_prisma_returns_config_guardrail(mocker, mock_in_memory_handler):
    """
    The info endpoint must serve config-defined guardrails from the in-memory
    registry when no DB is attached instead of raising 500.
    """
    mocker.patch("litellm.proxy.proxy_server.prisma_client", None)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    response = await get_guardrail_info("test-config-guardrail", request=_REQUEST)

    assert response.guardrail_id == "test-config-guardrail"
    assert response.guardrail_name == "Test Config Guardrail"
    assert response.guardrail_definition_location == "config"


@pytest.mark.asyncio
async def test_get_guardrail_info_without_prisma_404s_unknown_id(mocker, mock_in_memory_handler):
    mocker.patch("litellm.proxy.proxy_server.prisma_client", None)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )
    mock_in_memory_handler.get_guardrail_by_id.return_value = None

    with pytest.raises(HTTPException) as exc_info:
        await get_guardrail_info("non-existent-guardrail", request=_REQUEST)

    assert exc_info.value.status_code == 404


def test_get_guardrails_list_response_includes_guardrail_id():
    """
    The v1 list response is the UI's fallback when v2 fails; without ids every
    row click requests /guardrails/undefined/info.
    """
    from litellm.proxy.guardrails.guardrail_endpoints import (
        _get_guardrails_list_response,
    )

    response = _get_guardrails_list_response(
        [
            {
                "guardrail_id": "stable-config-id",
                "guardrail_name": "tooling",
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": "pre_call",
                },
            }
        ]
    )

    assert response.guardrails[0].guardrail_id == "stable-config-id"


def test_get_guardrails_list_response_tolerates_invalid_config_stream_scope():
    from litellm.proxy.guardrails.guardrail_endpoints import (
        _get_guardrails_list_response,
    )

    response = _get_guardrails_list_response(
        [
            {
                "guardrail_id": "invalid-scope",
                "guardrail_name": "invalid-scope",
                "litellm_params": {
                    "guardrail": "generic_guardrail_api",
                    "mode": "pre_call",
                    "stream_scope": "sometimes",
                },
            },
            {
                "guardrail_id": "valid-scope",
                "guardrail_name": "valid-scope",
                "litellm_params": {
                    "guardrail": "generic_guardrail_api",
                    "mode": "pre_call",
                    "stream_scope": "STREAMING",
                },
            },
        ]
    )

    assert response.guardrails[0].litellm_params is not None
    assert response.guardrails[0].litellm_params.stream_scope is None
    assert response.guardrails[1].litellm_params is not None
    assert response.guardrails[1].litellm_params.stream_scope == "streaming"


def test_get_guardrails_list_response_tolerates_invalid_config_logging_only_scope():
    from litellm.proxy.guardrails.guardrail_endpoints import (
        _get_guardrails_list_response,
    )

    response = _get_guardrails_list_response(
        [
            {
                "guardrail_id": "removed-both-scope",
                "guardrail_name": "removed-both-scope",
                "litellm_params": {
                    "guardrail": "generic_guardrail_api",
                    "mode": "logging_only",
                    "logging_only_scope": "both",
                },
            },
            {
                "guardrail_id": "input-scope",
                "guardrail_name": "input-scope",
                "litellm_params": {
                    "guardrail": "generic_guardrail_api",
                    "mode": "logging_only",
                    "logging_only_scope": "input",
                },
            },
        ]
    )

    assert response.guardrails[0].litellm_params is not None
    assert response.guardrails[0].litellm_params.logging_only_scope is None
    assert response.guardrails[1].litellm_params is not None
    assert response.guardrails[1].litellm_params.logging_only_scope == "input"


def test_get_provider_specific_params():
    """Test getting provider-specific parameters"""
    from litellm.proxy.guardrails.guardrail_endpoints import _get_fields_from_model
    from litellm.proxy.guardrails.guardrail_hooks.azure import (
        AzureContentSafetyTextModerationGuardrail,
    )

    config_model = AzureContentSafetyTextModerationGuardrail.get_config_model()
    if config_model is None:
        pytest.skip("Azure config model not available")

    fields = _get_fields_from_model(config_model)
    print("FIELDS", fields)

    # Test that we get the expected nested structure
    assert isinstance(fields, dict)

    # Check that we have the expected top-level fields
    assert "api_key" in fields
    assert "api_base" in fields
    assert "api_version" in fields
    assert "optional_params" in fields

    # Check the structure of a simple field
    assert fields["api_key"]["description"] == (
        "API key for the Azure Content Safety resource. Optional: omit it to authenticate with "
        "Microsoft Entra ID, which needs the Cognitive Services User role on the resource and a "
        "custom subdomain api_base"
    )
    assert fields["api_key"]["required"] == False
    assert fields["api_key"]["type"] == "string"  # Should be string, not None

    # Check the structure of the nested optional_params field
    assert fields["optional_params"]["type"] == "nested"
    assert fields["optional_params"]["required"] == True
    assert "fields" in fields["optional_params"]

    # Check nested fields within optional_params
    nested_fields = fields["optional_params"]["fields"]
    assert "severity_threshold" in nested_fields
    assert "severity_threshold_by_category" in nested_fields
    assert "categories" in nested_fields
    assert "blocklistNames" in nested_fields
    assert "haltOnBlocklistHit" in nested_fields
    assert "outputType" in nested_fields

    # Check structure of a nested field
    assert (
        nested_fields["severity_threshold"]["description"]
        == "Severity threshold for the Azure Content Safety Text Moderation guardrail across all categories"
    )
    assert nested_fields["severity_threshold"]["required"] == False
    assert nested_fields["severity_threshold"]["type"] == "number"  # Should be number, not None

    # Check other field types
    assert nested_fields["categories"]["type"] == "multiselect"
    assert nested_fields["blocklistNames"]["type"] == "array"
    assert nested_fields["haltOnBlocklistHit"]["type"] == "boolean"
    assert nested_fields["outputType"]["type"] == "select"  # Literal type should be select


@pytest.mark.asyncio
async def test_provider_specific_params_includes_embedding_toggle():
    from litellm.proxy.guardrails.guardrail_endpoints import get_provider_specific_params

    provider_params = await get_provider_specific_params()

    for provider in ("aim", "cato_networks"):
        field = provider_params[provider]["inspect_embeddings"]
        assert field["type"] == "bool"
        assert field["default_value"] is False


@pytest.mark.asyncio
async def test_provider_specific_params_offers_forward_messages_as_sent_off_by_default():
    from litellm.proxy.guardrails.guardrail_endpoints import get_provider_specific_params

    provider_params = await get_provider_specific_params()

    field = provider_params["generic_guardrail_api"]["optional_params"]["fields"]["forward_messages_as_sent"]
    assert field["type"] == "boolean"
    assert field["default_value"] is False


@pytest.mark.asyncio
async def test_provider_specific_params_exposes_bedrock_streaming_flags():
    from litellm.proxy.guardrails.guardrail_endpoints import get_provider_specific_params

    provider_params = await get_provider_specific_params()

    bedrock = provider_params["bedrock"]
    assert "guardrailIdentifier" in bedrock
    assert "guardrailVersion" in bedrock
    assert bedrock["streaming_buffer_release_on_scan"]["type"] == "boolean"
    assert bedrock["streaming_buffer_release_on_scan"]["default_value"] is False
    assert bedrock["streaming_buffer_until_moderated"]["default_value"] is True
    assert bedrock["streaming_end_of_stream_only"]["type"] == "boolean"
    assert bedrock["streaming_sampling_rate"]["type"] == "number"


@pytest.mark.asyncio
async def test_provider_specific_params_includes_hide_secrets():
    """hide-secrets lives in the enterprise package so it is not in
    guardrail_class_registry; the endpoint must still advertise it or the
    Add Guardrail UI dropdown never offers it (LIT-3548)."""
    from litellm.proxy.guardrails.guardrail_endpoints import (
        get_provider_specific_params,
    )

    provider_params = await get_provider_specific_params()

    assert "hide-secrets" in provider_params
    # populateGuardrailProviders() in the dashboard only lists providers whose
    # entry carries a ui_friendly_name.
    assert provider_params["hide-secrets"]["ui_friendly_name"] == "Hide Secrets"
    assert provider_params["hide-secrets"]["detect_secrets_config"]["required"] is False


@pytest.mark.asyncio
async def test_add_guardrail_settings_restricts_hide_secrets_to_pre_call():
    """hide-secrets only implements async_pre_call_hook, so offering the other
    modes in the UI would create configs that boot clean and never run."""
    from litellm.proxy.guardrails.guardrail_endpoints import (
        get_guardrail_ui_settings,
    )

    settings = await get_guardrail_ui_settings()

    assert settings.supported_modes_by_provider["hide-secrets"] == ["pre_call"]


def test_optional_params_not_returned_when_not_overridden():
    """Test that optional_params is not returned when the config model doesn't override it"""
    from typing import Optional

    from pydantic import Field

    from litellm.proxy.guardrails.guardrail_endpoints import _get_fields_from_model
    from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel

    class TestGuardrailConfig(GuardrailConfigModel):
        api_key: Optional[str] = Field(
            default=None,
            description="Test API key",
        )
        api_base: Optional[str] = Field(
            default=None,
            description="Test API base",
        )

        @staticmethod
        def ui_friendly_name() -> str:
            return "Test Guardrail"

    # Get fields from the model
    fields = _get_fields_from_model(TestGuardrailConfig)
    print("FIELDS", fields)
    assert "optional_params" not in fields


def test_optional_params_returned_when_properly_overridden():
    """Test that optional_params IS returned when the config model properly overrides it"""
    from typing import Optional

    from pydantic import BaseModel, Field

    from litellm.proxy.guardrails.guardrail_endpoints import _get_fields_from_model
    from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel

    # Create specific optional params model
    class SpecificOptionalParams(BaseModel):
        threshold: Optional[float] = Field(default=0.5, description="Detection threshold")
        categories: Optional[List[str]] = Field(default=None, description="Categories to check")

    # Create a config model that DOES override optional_params with a specific type
    class TestGuardrailConfigWithOptionalParams(GuardrailConfigModel[SpecificOptionalParams]):
        api_key: Optional[str] = Field(
            default=None,
            description="Test API key",
        )

        @staticmethod
        def ui_friendly_name() -> str:
            return "Test Guardrail With Optional Params"

    # Get fields from the model
    fields = _get_fields_from_model(TestGuardrailConfigWithOptionalParams)

    print("FIELDS", fields)
    assert "optional_params" in fields


@pytest.mark.asyncio
async def test_bedrock_guardrail_prepare_request_with_api_key():
    """Test _prepare_request method uses Bearer token when api_key is provided in data"""
    from unittest.mock import Mock

    from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import (
        BedrockGuardrail,
    )

    # Setup guardrail hook
    guardrail_hook = BedrockGuardrail(guardrailIdentifier="test-guardrail-id", guardrailVersion="1")
    mock_credentials = Mock()
    test_data = {"source": "INPUT", "content": [{"text": {"text": "test content"}}]}

    prepared_request = guardrail_hook._prepare_request(
        credentials=mock_credentials,
        data=test_data,
        optional_params={},
        aws_region_name="us-east-1",
        api_key="test-bearer-token-123",
    )

    # Verify Bearer token is used in Authorization header
    assert "Authorization" in prepared_request.headers
    assert prepared_request.headers["Authorization"] == "Bearer test-bearer-token-123"

    # Verify URL is correct
    expected_url = "https://bedrock-runtime.us-east-1.amazonaws.com/guardrail/test-guardrail-id/version/1/apply"
    assert prepared_request.url == expected_url


@pytest.mark.asyncio
async def test_bedrock_guardrail_prepare_request_without_api_key(monkeypatch):
    """Test _prepare_request method falls back to SigV4 when no api_key is provided"""
    from unittest.mock import Mock, patch

    from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import (
        BedrockGuardrail,
    )

    # Setup guardrail hook
    guardrail_hook = BedrockGuardrail(guardrailIdentifier="test-guardrail-id", guardrailVersion="1")

    # Mock credentials
    mock_credentials = Mock()

    # Test data without api_key
    test_data = {"source": "INPUT", "content": [{"text": {"text": "test content"}}]}
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

    with (
        patch("botocore.auth.SigV4Auth") as mock_sigv4_auth,
        patch("botocore.awsrequest.AWSRequest") as mock_aws_request,
    ):
        # Mock SigV4Auth
        mock_sigv4_instance = Mock()
        mock_sigv4_auth.return_value = mock_sigv4_instance

        # Mock AWSRequest
        mock_request_instance = Mock()
        mock_request_instance.prepare.return_value = Mock()
        mock_aws_request.return_value = mock_request_instance

        # Call _prepare_request
        prepared_request = guardrail_hook._prepare_request(
            credentials=mock_credentials,
            data=test_data,
            optional_params={},
            aws_region_name="us-east-1",
        )

        # Verify SigV4 auth was used
        mock_sigv4_auth.assert_called_once_with(mock_credentials, "bedrock", "us-east-1")
        mock_sigv4_instance.add_auth.assert_called_once()


@pytest.mark.asyncio
async def test_bedrock_guardrail_prepare_request_with_bearer_token_env(monkeypatch):
    """Test _prepare_request method uses Bearer token from environment when available"""
    from unittest.mock import Mock, patch

    from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import (
        BedrockGuardrail,
    )

    # Setup guardrail hook
    guardrail_hook = BedrockGuardrail(guardrailIdentifier="test-guardrail-id", guardrailVersion="1")

    # Mock credentials
    mock_credentials = Mock()

    # Test data without api_key
    test_data = {"source": "INPUT", "content": [{"text": {"text": "test content"}}]}
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-bearer-token-456")

    with patch("botocore.awsrequest.AWSRequest") as mock_aws_request:
        mock_request_instance = Mock()
        mock_request_instance.prepare.return_value = Mock()
        mock_aws_request.return_value = mock_request_instance

        prepared_request = guardrail_hook._prepare_request(
            credentials=mock_credentials,
            data=test_data,
            optional_params={},
            aws_region_name="us-east-1",
        )

        # Verify Bearer token from environment is used
        mock_aws_request.assert_called_once()
        call_args = mock_aws_request.call_args
        headers = call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer env-bearer-token-456"


@pytest.mark.asyncio
async def test_bedrock_guardrail_make_api_request_passes_api_key():
    """Test make_bedrock_api_request method correctly passes api_key from request_data"""
    from unittest.mock import AsyncMock, Mock, patch

    from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import (
        BedrockGuardrail,
    )

    guardrail_hook = BedrockGuardrail(guardrailIdentifier="test-guardrail-id", guardrailVersion="1")

    guardrail_hook.async_handler = Mock()
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"action": "NONE", "outputs": []}

    test_request_data = {"api_key": "test-api-key-789"}

    with (
        patch.object(guardrail_hook.async_handler, "post", AsyncMock(return_value=mock_response)),
        patch.object(guardrail_hook, "_load_credentials") as mock_load_creds,
        patch.object(guardrail_hook, "convert_to_bedrock_format") as mock_convert,
        patch.object(guardrail_hook, "get_guardrail_dynamic_request_body_params") as mock_get_params,
        patch.object(guardrail_hook, "add_standard_logging_guardrail_information_to_request_data"),
        patch("botocore.awsrequest.AWSRequest") as mock_aws_request,
    ):
        mock_load_creds.return_value = (Mock(), "us-east-1")
        mock_convert.return_value = {"source": "INPUT", "content": [{"text": {"text": "test"}}]}
        mock_get_params.return_value = {}

        mock_request_instance = Mock()
        mock_request_instance.url = "test-url"
        mock_request_instance.body = b"test-body"
        mock_request_instance.headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer test-api-key-789",
        }
        mock_request_instance.prepare.return_value = Mock(headers=mock_request_instance.headers)
        mock_aws_request.return_value = mock_request_instance

        await guardrail_hook.make_bedrock_api_request(
            source="INPUT",
            messages=[{"role": "user", "content": "test"}],
            request_data=test_request_data,
        )

        # Verify _prepare_request was invoked and used the api_key
        mock_aws_request.assert_called_once()
        call_args = mock_aws_request.call_args
        headers = call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer test-api-key-789"


@pytest.mark.parametrize(
    "scenario,expected_result,expected_exception",
    [
        ("success_with_sync", "new-test-guardrail-id", None),
        ("success_sync_fails", "new-test-guardrail-id", None),
        ("database_failure", None, HTTPException),
        ("no_prisma_client", None, HTTPException),
    ],
    ids=[
        "success_with_immediate_sync",
        "success_but_sync_fails",
        "database_error",
        "missing_prisma_client",
    ],
)
@pytest.mark.asyncio
async def test_create_guardrail_endpoint(
    scenario,
    expected_result,
    expected_exception,
    mocker,
    mock_guardrail_registry,
    mock_in_memory_handler,
):
    """Test create_guardrail endpoint with different scenarios"""

    # Configure mocks based on scenario
    mock_logger = None
    if scenario == "success_with_sync":
        mock_prisma_client = mocker.Mock()
        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
            mock_in_memory_handler,
        )

    elif scenario == "success_sync_fails":
        mock_prisma_client = mocker.Mock()
        mock_in_memory_handler.initialize_guardrail.side_effect = Exception("Sync failed")
        mock_logger = mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.verbose_proxy_logger")

        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
            mock_in_memory_handler,
        )

    elif scenario == "database_failure":
        mock_prisma_client = mocker.Mock()
        mock_guardrail_registry.add_guardrail_to_db.side_effect = Exception("Database error")

        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )

    elif scenario == "no_prisma_client":
        mocker.patch("litellm.proxy.proxy_server.prisma_client", None)

    # Run the test
    if expected_exception:
        with pytest.raises(expected_exception) as exc_info:
            await create_guardrail(MOCK_CREATE_REQUEST, user_api_key_dict=MOCK_ADMIN_USER)

        if scenario == "database_failure":
            assert "Database error" in str(exc_info.value.detail)
        elif scenario == "no_prisma_client":
            assert "Prisma client not initialized" in str(exc_info.value.detail)

    else:
        result = await create_guardrail(MOCK_CREATE_REQUEST, user_api_key_dict=MOCK_ADMIN_USER)

        assert result["guardrail_id"] == expected_result
        assert result["guardrail_name"] == "Test DB Guardrail"

        mock_guardrail_registry.add_guardrail_to_db.assert_called_once_with(
            guardrail=MOCK_CREATE_REQUEST.guardrail, prisma_client=mocker.ANY, activated_mounted_class=None
        )

        mock_in_memory_handler.initialize_guardrail.assert_called_once()

        if scenario == "success_sync_fails":
            assert mock_logger is not None
            mock_logger.warning.assert_called_once()
            assert "Failed to initialize guardrail" in str(mock_logger.warning.call_args)


@pytest.mark.parametrize(
    "scenario,expected_result,expected_exception",
    [
        ("success_with_sync", "test-db-guardrail", None),
        ("success_sync_fails_unexpected_error", "test-db-guardrail", None),
        ("sync_fails_invalid_config", None, HTTPException),
        ("database_failure", None, HTTPException),
        ("no_prisma_client", None, HTTPException),
    ],
    ids=[
        "success_with_immediate_sync",
        "success_but_sync_fails_with_unexpected_error",
        "sync_rejects_invalid_config",
        "database_error",
        "missing_prisma_client",
    ],
)
@pytest.mark.asyncio
async def test_update_guardrail_endpoint(
    scenario,
    expected_result,
    expected_exception,
    mocker,
    mock_guardrail_registry,
    mock_in_memory_handler,
):
    """Test update_guardrail endpoint with different scenarios"""

    # Configure mocks based on scenario
    mock_logger = None
    if scenario == "success_with_sync":
        mock_prisma_client = mocker.Mock()
        mock_in_memory_handler.sync_guardrail_from_db = mocker.Mock()
        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
            mock_in_memory_handler,
        )

    elif scenario == "success_sync_fails_unexpected_error":
        # A non-ValueError/TypeError failure is not a config-rejection signal,
        # so it keeps the pre-existing swallow-and-warn behavior rather than
        # rolling back the DB write.
        mock_prisma_client = mocker.Mock()
        mock_in_memory_handler.sync_guardrail_from_db = mocker.Mock(side_effect=Exception("Sync failed"))
        mock_logger = mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.verbose_proxy_logger")

        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
            mock_in_memory_handler,
        )

    elif scenario == "sync_fails_invalid_config":
        # Regression for the PUT half of the fix: a TypeError from the sync (the
        # in-place update_in_memory_guardrail raised exactly this on every PUT)
        # must roll back the DB write and surface a 422, not persist the
        # rejected config with a 200.
        mock_prisma_client = mocker.Mock()
        mock_in_memory_handler.sync_guardrail_from_db = mocker.Mock(
            side_effect=TypeError("vars() argument must have __dict__ attribute")
        )
        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)  # test-quality-ok: reused pattern
        mocker.patch(  # test-quality-ok: reused pattern
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )
        mocker.patch(  # test-quality-ok: reused pattern
            "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
            mock_in_memory_handler,
        )

    elif scenario == "database_failure":
        mock_prisma_client = mocker.Mock()
        mock_guardrail_registry.update_guardrail_in_db.side_effect = Exception("Database error")

        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )

    elif scenario == "no_prisma_client":
        mocker.patch("litellm.proxy.proxy_server.prisma_client", None)

    # Run the test
    if expected_exception:
        with pytest.raises(expected_exception) as exc_info:
            await update_guardrail(
                "test-guardrail-id",
                MOCK_UPDATE_REQUEST,
                user_api_key_dict=MOCK_ADMIN_USER,
            )

        if scenario == "database_failure":
            assert "Database error" in str(exc_info.value.detail)
        elif scenario == "no_prisma_client":
            assert "Prisma client not initialized" in str(exc_info.value.detail)
        elif scenario == "sync_fails_invalid_config":
            assert exc_info.value.status_code == 422
            assert "update rejected" in str(exc_info.value.detail)
            # Rolled back: update_guardrail_in_db is called once for the
            # rejected write and once more to restore the previous config.
            assert mock_guardrail_registry.update_guardrail_in_db.call_count == 2
            assert mock_guardrail_registry.update_guardrail_in_db.call_args.kwargs["guardrail"] == MOCK_DB_GUARDRAIL

    else:
        result = await update_guardrail("test-guardrail-id", MOCK_UPDATE_REQUEST, user_api_key_dict=MOCK_ADMIN_USER)

        assert result["guardrail_id"] == expected_result
        assert result["guardrail_name"] == "Test DB Guardrail"

        mock_guardrail_registry.update_guardrail_in_db.assert_called_once_with(
            guardrail_id="test-guardrail-id",
            guardrail=MOCK_UPDATE_REQUEST.guardrail,
            prisma_client=mocker.ANY,
            activated_mounted_class=None,
            preserve_activation=False,
        )

        mock_in_memory_handler.sync_guardrail_from_db.assert_called_once_with(
            guardrail=mocker.ANY,
            reject_invalid_logging_only_scope=True,
        )

        if scenario == "success_sync_fails_unexpected_error":
            assert mock_logger is not None
            mock_logger.warning.assert_called_once()
            assert "Failed to update" in str(mock_logger.warning.call_args)


@pytest.mark.parametrize(
    "scenario,expected_result,expected_exception",
    [
        ("success_with_sync", "test-db-guardrail", None),
        ("success_sync_fails_unexpected_error", "test-db-guardrail", None),
        ("sync_fails_invalid_config", None, HTTPException),
        ("database_failure", None, HTTPException),
        ("no_prisma_client", None, HTTPException),
    ],
    ids=[
        "success_with_immediate_sync",
        "success_but_sync_fails_with_unexpected_error",
        "sync_rejects_invalid_config",
        "database_error",
        "missing_prisma_client",
    ],
)
@pytest.mark.asyncio
async def test_patch_guardrail_endpoint(
    scenario,
    expected_result,
    expected_exception,
    mocker,
    mock_guardrail_registry,
    mock_in_memory_handler,
):
    """Test patch_guardrail endpoint with different scenarios"""

    # Configure mocks based on scenario
    mock_logger = None
    if scenario == "success_with_sync":
        mock_prisma_client = mocker.Mock()
        mock_in_memory_handler.sync_guardrail_from_db = mocker.Mock()
        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
            mock_in_memory_handler,
        )

    elif scenario == "success_sync_fails_unexpected_error":
        # A non-ValueError/TypeError failure (e.g. a transient bug) is not a
        # config-rejection signal, so it keeps the pre-existing swallow-and-warn
        # behavior rather than rolling back the DB write.
        mock_prisma_client = mocker.Mock()
        mock_in_memory_handler.sync_guardrail_from_db = mocker.Mock(side_effect=Exception("Sync failed"))
        mock_logger = mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.verbose_proxy_logger")

        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
            mock_in_memory_handler,
        )

    elif scenario == "sync_fails_invalid_config":
        # Maintainer finding on BerriAI/litellm#34940: a ValueError from
        # sync_guardrail_from_db (e.g. an invalid on_flagged combination) must
        # roll back the DB write and surface a 422, not persist the rejected
        # config with a 200.
        mock_prisma_client = mocker.Mock()
        mock_in_memory_handler.sync_guardrail_from_db = mocker.Mock(
            side_effect=ValueError("on_flagged='inject_system_message' requires payload=True and breakdown=True")
        )
        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)  # test-quality-ok: reused pattern
        mocker.patch(  # test-quality-ok: reused pattern
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )
        mocker.patch(  # test-quality-ok: reused pattern
            "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
            mock_in_memory_handler,
        )

    elif scenario == "database_failure":
        mock_prisma_client = mocker.Mock()
        mock_guardrail_registry.update_guardrail_in_db.side_effect = Exception("Database error")

        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )

    elif scenario == "no_prisma_client":
        mocker.patch("litellm.proxy.proxy_server.prisma_client", None)

    # Run the test
    if expected_exception:
        with pytest.raises(expected_exception) as exc_info:
            await patch_guardrail(
                "test-guardrail-id",
                MOCK_PATCH_REQUEST,
                user_api_key_dict=MOCK_ADMIN_USER,
            )

        if scenario == "database_failure":
            assert "Database error" in str(exc_info.value.detail)
        elif scenario == "no_prisma_client":
            assert "Prisma client not initialized" in str(exc_info.value.detail)
        elif scenario == "sync_fails_invalid_config":
            assert exc_info.value.status_code == 422
            assert "update rejected" in str(exc_info.value.detail)
            # Rolled back: update_guardrail_in_db is called once for the
            # rejected write and once more to restore the previous config.
            assert mock_guardrail_registry.update_guardrail_in_db.call_count == 2

    else:
        result = await patch_guardrail("test-guardrail-id", MOCK_PATCH_REQUEST, user_api_key_dict=MOCK_ADMIN_USER)

        assert result["guardrail_id"] == expected_result
        assert result["guardrail_name"] == "Test DB Guardrail"

        mock_guardrail_registry.update_guardrail_in_db.assert_called_once()

        mock_in_memory_handler.sync_guardrail_from_db.assert_called_once_with(
            guardrail=mocker.ANY,
            reject_invalid_logging_only_scope=False,
        )

        if scenario == "success_sync_fails_unexpected_error":
            assert mock_logger is not None
            mock_logger.warning.assert_called_once()
            assert "Failed to update" in str(mock_logger.warning.call_args)


@pytest.mark.asyncio
async def test_patch_guardrail_rejects_mcp_only_on_violation_with_422(mocker, mock_guardrail_registry):
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())  # test-quality-ok: endpoint has no DI seam
    mocker.patch(  # test-quality-ok: endpoint has no DI seam
        "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_guardrail_registry
    )
    request = PatchGuardrailRequest(litellm_params=BaseLitellmParams(on_violation="block"))

    with pytest.raises(HTTPException) as exc_info:
        await patch_guardrail("test-guardrail-id", request, user_api_key_dict=MOCK_ADMIN_USER)

    assert exc_info.value.status_code == 422
    assert "only supported by guardrail='mcp_security'" in str(exc_info.value.detail)
    mock_guardrail_registry.update_guardrail_in_db.assert_not_called()


@pytest.mark.asyncio
async def test_patch_guardrail_rejects_invalid_logging_only_scope_with_422(mocker, mock_guardrail_registry):
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
        mock_guardrail_registry,
    )
    mock_in_memory_handler = mocker.Mock(spec=InMemoryGuardrailHandler)
    mock_in_memory_handler.sync_guardrail_from_db.side_effect = ValueError(
        "Guardrail test-db-guardrail: logging_only_scope is set, but mode does not include logging_only"
    )
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )
    request = PatchGuardrailRequest(litellm_params=BaseLitellmParams(mode="pre_call", logging_only_scope="input"))

    with pytest.raises(HTTPException) as exc_info:
        await patch_guardrail("test-guardrail-id", request, user_api_key_dict=MOCK_ADMIN_USER)

    assert exc_info.value.status_code == 422
    assert "update rejected" in str(exc_info.value.detail)
    mock_in_memory_handler.sync_guardrail_from_db.assert_called_once_with(
        guardrail=mocker.ANY,
        reject_invalid_logging_only_scope=True,
    )


@pytest.mark.asyncio
async def test_patch_guardrail_clears_scope_when_logging_only_mode_is_removed(
    mocker, monkeypatch, mock_guardrail_registry
):
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchScopeSupportedGuardrail,
        "patch_scope_supported_test",
        {
            "mode": ["pre_call", "logging_only"],
            "logging_only_scope": "output",
            "default_on": True,
        },
    )
    request = PatchGuardrailRequest(litellm_params=BaseLitellmParams(mode=["pre_call"]))

    try:
        result = await patch_guardrail(
            stored_guardrail["guardrail_id"],
            request,
            user_api_key_dict=MOCK_ADMIN_USER,
        )

        assert result["guardrail_id"] == stored_guardrail["guardrail_id"]
        persisted_guardrail = mock_guardrail_registry.update_guardrail_in_db.call_args.kwargs["guardrail"]
        assert persisted_guardrail["litellm_params"].logging_only_scope is None
        callback = handler.guardrail_id_to_custom_guardrail[stored_guardrail["guardrail_id"]]
        assert callback.logging_only_scope is None
        assert callback.should_run_guardrail(data={}, event_type=GuardrailEventHooks.pre_call) is True
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_params", "patch_params"),
    [
        (
            {"mode": "pre_call", "scan_tool_descriptions_as_text": True},
            BaseLitellmParams(mode="post_call"),
        ),
        ({"mode": "post_call"}, BaseLitellmParams(scan_tool_descriptions_as_text=True)),
    ],
    ids=["mode_drops_pre_call", "description_scan_added_to_post_call"],
)
async def test_patch_guardrail_rejects_description_scan_that_never_runs_with_422(
    mocker, monkeypatch, mock_guardrail_registry, stored_params: dict[str, object], patch_params: BaseLitellmParams
):
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchDescriptionScanGuardrail,
        "patch_description_scan_test",
        stored_params,
    )
    request = PatchGuardrailRequest(litellm_params=patch_params)

    try:
        with pytest.raises(HTTPException) as exc_info:
            await patch_guardrail(stored_guardrail["guardrail_id"], request, user_api_key_dict=MOCK_ADMIN_USER)

        assert exc_info.value.status_code == 422
        assert "tool descriptions would never be scanned" in str(exc_info.value.detail)
        assert mock_guardrail_registry.update_guardrail_in_db.call_args.kwargs["guardrail"] == stored_guardrail
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


@pytest.mark.asyncio
async def test_patch_guardrail_keeps_accepting_unrelated_edits_on_a_stored_unscanned_description_setting(
    mocker, monkeypatch, mock_guardrail_registry
):
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchDescriptionScanGuardrail,
        "patch_description_scan_test",
        {"mode": "post_call", "scan_tool_descriptions_as_text": True},
    )
    request = PatchGuardrailRequest(litellm_params=BaseLitellmParams(default_on=True))

    try:
        result = await patch_guardrail(stored_guardrail["guardrail_id"], request, user_api_key_dict=MOCK_ADMIN_USER)

        assert result["guardrail_id"] == stored_guardrail["guardrail_id"]
        callback = handler.guardrail_id_to_custom_guardrail[stored_guardrail["guardrail_id"]]
        assert callback.default_on is True
        assert callback.scan_tool_descriptions_as_text is None
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


@pytest.mark.asyncio
async def test_patch_guardrail_with_blank_value_clears_the_stored_value(mocker, monkeypatch, mock_guardrail_registry):
    """
    Regression: blank litellm_params were dropped before validation, so a PATCH that cleared
    api_base with "" returned 200 but kept the stored value.
    """
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchScopeSupportedGuardrail,
        "patch_blank_value_test",
        {"mode": "pre_call", "api_base": "https://old.example.com"},
    )
    request = PatchGuardrailRequest.model_validate({"litellm_params": {"api_base": ""}})

    try:
        await patch_guardrail(stored_guardrail["guardrail_id"], request, user_api_key_dict=MOCK_ADMIN_USER)

        persisted_guardrail = mock_guardrail_registry.update_guardrail_in_db.call_args.kwargs["guardrail"]
        assert persisted_guardrail["litellm_params"].api_base is None
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


async def _patch_params(guardrail_id: str, params: dict[str, object]) -> None:
    await patch_guardrail(
        guardrail_id,
        PatchGuardrailRequest.model_validate({"litellm_params": params}),
        user_api_key_dict=MOCK_ADMIN_USER,
    )


async def _put_params(guardrail_id: str, params: dict[str, object]) -> None:
    guardrail = {"guardrail_name": "Patch scope test", "litellm_params": {"guardrail": "masked_values_test", **params}}
    await update_guardrail(
        guardrail_id, UpdateGuardrailRequest.model_validate({"guardrail": guardrail}), user_api_key_dict=MOCK_ADMIN_USER
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("send", (_patch_params, _put_params), ids=("patch", "put"))
async def test_guardrail_update_keeps_stored_values_the_reads_showed_masked(
    mocker, monkeypatch, mock_guardrail_registry, send
):
    api_key = "-".join(("api", "key", "top", "level"))
    authorization = "-".join(("bearer", "header", "value", "one"))
    header_key = "-".join(("api", "key", "header", "value"))
    client_secret = "-".join(("deep", "client", "secret", "value"))
    rotated_token = "-".join(("rotated", "token", "value"))
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchScopeSupportedGuardrail,
        "masked_values_test",
        {
            "mode": "pre_call",
            "api_key": api_key,
            "headers": {
                "Authorization": authorization,
                "X-API-Key": header_key,
                "X-Upstream-Token": rotated_token,
                "X-Trace": "old",
            },
            "service_credentials": {"oauth_token": {"client_secret": client_secret, "region": "us"}},
        },
    )

    try:
        await send(
            stored_guardrail["guardrail_id"],
            {
                "mode": "pre_call",
                "api_key": "ap****el",
                "headers": {
                    "Authorization": "be****ne",
                    "X-API-Key": "replaced-key",
                    "X-Upstream-Token": "or****en",
                    "X-Trace": "tr****ce",
                    "X-Added": "x",
                },
                "service_credentials": {"oauth_token": {"client_secret": "de****ue", "region": "eu"}},
            },
        )

        persisted = mock_guardrail_registry.update_guardrail_in_db.call_args.kwargs["guardrail"]["litellm_params"]
        assert {name: persisted.model_dump()[name] for name in ("api_key", "headers", "service_credentials")} == {
            "api_key": api_key,
            "headers": {
                "Authorization": authorization,
                "X-API-Key": "replaced-key",
                "X-Upstream-Token": rotated_token,
                "X-Trace": "tr****ce",
                "X-Added": "x",
            },
            "service_credentials": {"oauth_token": {"client_secret": client_secret, "region": "eu"}},
        }
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


@pytest.mark.asyncio
@pytest.mark.parametrize("send", (_patch_params, _put_params), ids=("patch", "put"))
@pytest.mark.parametrize("new_tag", ("*****", "[R****D]"))
async def test_guardrail_update_saves_a_redaction_tag_made_of_asterisks(
    mocker, monkeypatch, mock_guardrail_registry, send, new_tag
):
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchScopeSupportedGuardrail,
        "masked_values_test",
        {"mode": "pre_call", "keyword_redaction_tag": "[REDACTED]"},
    )

    try:
        await send(stored_guardrail["guardrail_id"], {"mode": "pre_call", "keyword_redaction_tag": new_tag})

        persisted = mock_guardrail_registry.update_guardrail_in_db.call_args.kwargs["guardrail"]["litellm_params"]
        assert persisted.keyword_redaction_tag == new_tag
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


@pytest.mark.asyncio
async def test_patch_guardrail_tolerates_stored_unsupported_scope_on_unrelated_update(
    mocker, monkeypatch, mock_guardrail_registry, caplog
):
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchScopeUnsupportedGuardrail,
        "patch_scope_unsupported_test",
        {"mode": "logging_only", "logging_only_scope": "output", "default_on": True},
    )
    caplog.clear()
    request = PatchGuardrailRequest(litellm_params=BaseLitellmParams(default_on=False))

    try:
        result = await patch_guardrail(
            stored_guardrail["guardrail_id"],
            request,
            user_api_key_dict=MOCK_ADMIN_USER,
        )

        assert result["guardrail_id"] == stored_guardrail["guardrail_id"]
        callback = handler.guardrail_id_to_custom_guardrail[stored_guardrail["guardrail_id"]]
        assert callback.logging_only_scope is None
        assert any("Ignoring logging_only_scope" in record.getMessage() for record in caplog.records)
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


@pytest.mark.asyncio
async def test_patch_guardrail_tolerates_invalid_stored_scope_on_unrelated_update(
    mocker, monkeypatch, mock_guardrail_registry
):
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchScopeUnsupportedGuardrail,
        "patch_scope_invalid_literal_test",
        {"mode": "logging_only", "logging_only_scope": "sideways", "default_on": True},
    )
    request = PatchGuardrailRequest(litellm_params=BaseLitellmParams(default_on=False))

    try:
        result = await patch_guardrail(
            stored_guardrail["guardrail_id"],
            request,
            user_api_key_dict=MOCK_ADMIN_USER,
        )

        assert result["guardrail_id"] == stored_guardrail["guardrail_id"]
        persisted_guardrail = mock_guardrail_registry.update_guardrail_in_db.call_args.kwargs["guardrail"]
        assert persisted_guardrail["litellm_params"].logging_only_scope is None
        assert persisted_guardrail["litellm_params"].default_on is False
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


@pytest.mark.asyncio
async def test_patch_guardrail_rejects_explicit_unsupported_scope_and_rolls_back(
    mocker, monkeypatch, mock_guardrail_registry
):
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchScopeUnsupportedGuardrail,
        "patch_scope_unsupported_test",
        {"mode": "logging_only", "logging_only_scope": "output", "default_on": True},
    )
    request = PatchGuardrailRequest(litellm_params=BaseLitellmParams(logging_only_scope="output"))

    try:
        with pytest.raises(HTTPException) as exc_info:
            await patch_guardrail(
                stored_guardrail["guardrail_id"],
                request,
                user_api_key_dict=MOCK_ADMIN_USER,
            )

        assert exc_info.value.status_code == 422
        assert mock_guardrail_registry.update_guardrail_in_db.call_count == 2
        restored_guardrail = mock_guardrail_registry.update_guardrail_in_db.call_args_list[-1].kwargs["guardrail"]
        assert restored_guardrail["litellm_params"] == stored_guardrail["litellm_params"]
        callback = handler.guardrail_id_to_custom_guardrail[stored_guardrail["guardrail_id"]]
        assert callback.logging_only_scope is None
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


@pytest.mark.asyncio
async def test_patch_guardrail_rejects_invalid_continue_flag_with_422(mocker, monkeypatch, mock_guardrail_registry):
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchScopeSupportedGuardrail,
        "patch_scope_supported_test",
        {"mode": "pre_call", "default_on": True},
    )
    request = PatchGuardrailRequest(
        litellm_params=BaseLitellmParams(mode="pre_call", logging_only_continue_on_input_failure=True)
    )

    try:
        with pytest.raises(HTTPException) as exc_info:
            await patch_guardrail(
                stored_guardrail["guardrail_id"],
                request,
                user_api_key_dict=MOCK_ADMIN_USER,
            )

        assert exc_info.value.status_code == 422
        assert "update rejected" in str(exc_info.value.detail)
        assert "logging_only_continue_on_input_failure is set, but mode does not include logging_only" in str(
            exc_info.value.detail
        )
        assert mock_guardrail_registry.update_guardrail_in_db.call_count == 2
        restored_guardrail = mock_guardrail_registry.update_guardrail_in_db.call_args_list[-1].kwargs["guardrail"]
        assert restored_guardrail["litellm_params"] == stored_guardrail["litellm_params"]
        callback = handler.guardrail_id_to_custom_guardrail[stored_guardrail["guardrail_id"]]
        assert callback.logging_only_continue_on_input_failure is False
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


@pytest.mark.asyncio
async def test_patch_guardrail_clears_continue_flag_when_logging_only_mode_is_removed(
    mocker, monkeypatch, mock_guardrail_registry
):
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchScopeSupportedGuardrail,
        "patch_scope_supported_test",
        {
            "mode": ["pre_call", "logging_only"],
            "logging_only_continue_on_input_failure": True,
            "default_on": True,
        },
    )
    request = PatchGuardrailRequest(litellm_params=BaseLitellmParams(mode=["pre_call"]))

    try:
        result = await patch_guardrail(
            stored_guardrail["guardrail_id"],
            request,
            user_api_key_dict=MOCK_ADMIN_USER,
        )

        assert result["guardrail_id"] == stored_guardrail["guardrail_id"]
        persisted_guardrail = mock_guardrail_registry.update_guardrail_in_db.call_args.kwargs["guardrail"]
        assert persisted_guardrail["litellm_params"].logging_only_continue_on_input_failure is None
        callback = handler.guardrail_id_to_custom_guardrail[stored_guardrail["guardrail_id"]]
        assert callback.logging_only_continue_on_input_failure is False
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


@pytest.mark.asyncio
async def test_add_guardrail_rejects_continue_flag_outside_logging_only_with_400(
    mocker, monkeypatch, mock_guardrail_registry
):
    import litellm
    from litellm.proxy.guardrails import guardrail_registry as registry_module

    guardrail_type: Final = "patch_scope_supported_test"
    litellm_params: Final = {
        "guardrail": guardrail_type,
        "mode": "pre_call",
        "logging_only_continue_on_input_failure": True,
    }
    mock_guardrail_registry.add_guardrail_to_db = AsyncMock(
        return_value={
            "guardrail_id": "flag-400-test",
            "guardrail_name": "flag-400-test",
            "litellm_params": litellm_params,
            "guardrail_info": {},
        }
    )
    monkeypatch.setitem(
        registry_module.guardrail_initializer_registry,
        guardrail_type,
        _patch_scope_initializer(_PatchScopeSupportedGuardrail),
    )
    handler: Final = InMemoryGuardrailHandler()
    mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_guardrail_registry)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())
    mocker.patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", handler)
    delete_row = mocker.patch("litellm.proxy.guardrails.guardrail_endpoints._delete_guardrail_row", AsyncMock())

    with pytest.raises(HTTPException) as exc_info:
        await create_guardrail(
            CreateGuardrailRequest(
                guardrail={
                    "guardrail_name": "flag-400-test",
                    "litellm_params": litellm_params,
                    "guardrail_info": {},
                }
            ),
            user_api_key_dict=MOCK_ADMIN_USER,
        )

    assert exc_info.value.status_code == 400
    assert "logging_only_continue_on_input_failure is set, but mode does not include logging_only" in str(
        exc_info.value.detail
    )
    assert "flag-400-test" not in handler.guardrail_id_to_custom_guardrail
    assert all(getattr(callback, "guardrail_name", None) != "flag-400-test" for callback in litellm.callbacks)
    delete_row.assert_awaited_once()


@pytest.mark.asyncio
async def test_patch_guardrail_rejected_update_restores_invalid_stored_scope_verbatim(
    mocker, monkeypatch, mock_guardrail_registry
):
    handler, stored_guardrail = _setup_patch_scope_guardrail(
        mocker,
        monkeypatch,
        mock_guardrail_registry,
        _PatchScopeUnsupportedGuardrail,
        "patch_scope_invalid_rollback_test",
        {"mode": "logging_only", "logging_only_scope": "sideways", "default_on": True},
    )
    request = PatchGuardrailRequest(litellm_params=BaseLitellmParams(logging_only_scope="output"))

    try:
        with pytest.raises(HTTPException) as exc_info:
            await patch_guardrail(
                stored_guardrail["guardrail_id"],
                request,
                user_api_key_dict=MOCK_ADMIN_USER,
            )

        assert exc_info.value.status_code == 422
        assert mock_guardrail_registry.update_guardrail_in_db.call_count == 2
        restored_guardrail = mock_guardrail_registry.update_guardrail_in_db.call_args_list[-1].kwargs["guardrail"]
        assert restored_guardrail["litellm_params"] == stored_guardrail["litellm_params"]
        callback = handler.guardrail_id_to_custom_guardrail[stored_guardrail["guardrail_id"]]
        assert callback.logging_only_scope is None
    finally:
        handler.delete_in_memory_guardrail(stored_guardrail["guardrail_id"])


@pytest.mark.parametrize(
    "scenario,expected_result,expected_exception",
    [
        ("success_with_sync", "test-db-guardrail", None),
        ("success_sync_fails", "test-db-guardrail", None),
    ],
    ids=["success_with_immediate_sync", "success_but_sync_fails"],
)
@pytest.mark.asyncio
async def test_delete_guardrail_endpoint(
    scenario,
    expected_result,
    expected_exception,
    mocker,
    mock_guardrail_registry,
    mock_in_memory_handler,
):
    """Test delete_guardrail endpoint with different scenarios"""

    # Configure mocks based on scenario
    mock_prisma_client = mocker.Mock()
    mock_logger = None

    if scenario == "success_with_sync":
        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
            mock_in_memory_handler,
        )

    elif scenario == "success_sync_fails":
        mock_in_memory_handler.delete_in_memory_guardrail.side_effect = Exception("Sync failed")
        mock_logger = mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.verbose_proxy_logger")
        mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY",
            mock_guardrail_registry,
        )
        mocker.patch(
            "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
            mock_in_memory_handler,
        )

    if expected_exception:
        with pytest.raises(expected_exception):
            await delete_guardrail(guardrail_id=expected_result, user_api_key_dict=MOCK_ADMIN_USER)
    else:
        result = await delete_guardrail(guardrail_id=expected_result, user_api_key_dict=MOCK_ADMIN_USER)

        assert result == MOCK_DB_GUARDRAIL

        mock_guardrail_registry.get_guardrail_by_id_from_db.assert_called_once_with(
            guardrail_id=expected_result, prisma_client=mock_prisma_client
        )
        mock_guardrail_registry.delete_guardrail_from_db.assert_called_once_with(
            guardrail_id=expected_result, prisma_client=mock_prisma_client
        )

        mock_in_memory_handler.delete_in_memory_guardrail.assert_called_once_with(guardrail_id=expected_result)

        if scenario == "success_sync_fails":
            assert mock_logger is not None
            mock_logger.warning.assert_called_once()
            assert "Failed to remove guardrail" in str(mock_logger.warning.call_args)


PLANTED_API_KEY: Final = "sk-planted-guardrail-api-key"
PLANTED_AUTH_HEADER: Final = "Bearer planted-guardrail-auth-header"
PLANTED_APIKEY_HEADER: Final = "planted-guardrail-apikey-header"
ROTATED_API_KEY: Final = "sk-planted-rotated-api-key"
PLANTED_SECRETS: Final = (PLANTED_API_KEY, ROTATED_API_KEY, PLANTED_AUTH_HEADER, PLANTED_APIKEY_HEADER, "litellm_enc::")
AUDIT_ADMIN: Final = UserAPIKeyAuth(
    user_role=LitellmUserRoles.PROXY_ADMIN, user_id="security-admin", api_key="hashed-admin-key"
)
STORED_PARAMS: Final = MappingProxyType(
    {
        "guardrail": "generic_guardrail_api",
        "mode": "pre_call",
        "default_on": False,
        "api_base": "https://guardrails.example.com/validate",
        "api_key": PLANTED_API_KEY,
        "headers": {"Authorization": PLANTED_AUTH_HEADER, "apikey": PLANTED_APIKEY_HEADER, "X-Tenant": "acme"},
    }
)
STORED_GUARDRAIL_SNAPSHOT: Final = MappingProxyType(
    {
        "guardrail_id": "gr-audit",
        "guardrail_name": "audited-guard",
        "guardrail_info": {"description": "audited"},
        "status": "active",
        "litellm_params": {"guardrail": "generic_guardrail_api", "mode": "pre_call", "default_on": False},
    }
)
SAVED_AT: Final = datetime(2026, 11, 11, 12, 0, 0)


def _requested_guardrail(**params: object) -> Guardrail:
    return Guardrail(
        guardrail_name="audited-guard",
        litellm_params=LitellmParams(**{**STORED_PARAMS, **params}),
        guardrail_info={"description": "audited"},
    )


def _row_as_written(where: Mapping[str, object], data: Mapping[str, object]):
    """The guardrails table row holding exactly what the registry wrote, as Prisma returns it."""
    from prisma.models import LiteLLM_GuardrailsTable

    return LiteLLM_GuardrailsTable(
        **{"guardrail_id": where["guardrail_id"], "status": "active", "created_at": SAVED_AT, **data}
    )


def _stored_row():
    return _row_as_written(
        {"guardrail_id": "gr-audit"},
        {
            "guardrail_name": "audited-guard",
            "litellm_params": json.dumps(
                encrypt_guardrail_litellm_params(LitellmParams(**STORED_PARAMS).model_dump()), default=str
            ),
            "guardrail_info": json.dumps({"description": "audited"}),
            "updated_at": SAVED_AT,
        },
    )


@pytest.fixture
def audit_prisma(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Audit logging on, with a prisma client whose LiteLLM_AuditLog inserts are recorded and whose guardrails
    table holds one stored guardrail and returns whatever the registry writes."""
    import litellm

    monkeypatch.setattr(litellm, "store_audit_logs", True)
    monkeypatch.setattr(litellm, "audit_log_callbacks", [])
    monkeypatch.delenv("GENERIC_GUARDRAIL_API_BASE", raising=False)
    mocker.patch("litellm.proxy.proxy_server.premium_user", True)
    prisma: Final = Mock()
    prisma.db.litellm_auditlog.create = AsyncMock()
    prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=_stored_row())
    prisma.db.litellm_guardrailstable.update = AsyncMock(side_effect=_row_as_written)
    prisma.db.litellm_guardrailstable.create = AsyncMock(
        side_effect=lambda data: _row_as_written({"guardrail_id": "gr-audit"}, data)
    )
    prisma.db.litellm_guardrailstable.delete = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", prisma)
    return prisma


def _live_guardrails(mocker: MockerFixture, loaded: Sequence[object] = ()) -> InMemoryGuardrailHandler:
    handler: Final = InMemoryGuardrailHandler()
    for row in loaded:
        handler.initialize_guardrail(guardrail=guardrail_from_db_row(row), source="db")
    mocker.patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", handler)
    return handler


async def _written_audit_rows(prisma: Mock) -> tuple[Mapping[str, object], ...]:
    from litellm.proxy.management_helpers.audit_logs import drain_audit_tasks

    await drain_audit_tasks()
    insert: Final[AsyncMock] = prisma.db.litellm_auditlog.create
    return tuple(MappingProxyType(call.kwargs["data"]) for call in insert.call_args_list)


def _audit_snapshot(row: Mapping[str, object], field: str) -> Mapping[str, object]:
    value: Final = row[field]
    assert isinstance(value, str), f"{field} should be a JSON string, got {value!r}"
    return json.loads(value)


def _assert_no_planted_secret(row: Mapping[str, object]) -> None:
    serialized: Final = json.dumps(dict(row), default=str)
    for secret in PLANTED_SECRETS:
        assert secret not in serialized, f"{secret!r} leaked into the audit row: {serialized}"


@pytest.mark.asyncio
async def test_create_guardrail_audit_row_records_the_caller_and_no_provider_secret(
    mocker: MockerFixture, audit_prisma: Mock
):
    _live_guardrails(mocker)

    await create_guardrail(CreateGuardrailRequest(guardrail=_requested_guardrail()), user_api_key_dict=AUDIT_ADMIN)

    rows: Final = await _written_audit_rows(audit_prisma)
    assert [
        {
            k: row.get(k)
            for k in ("action", "table_name", "object_id", "changed_by", "changed_by_api_key", "before_value")
        }
        for row in rows
    ] == [
        {
            "action": "created",
            "table_name": "LiteLLM_GuardrailsTable",
            "object_id": "gr-audit",
            "changed_by": "security-admin",
            "changed_by_api_key": "hashed-admin-key",
            "before_value": None,
        }
    ], rows
    assert _audit_snapshot(rows[0], "updated_values") == STORED_GUARDRAIL_SNAPSHOT
    _assert_no_planted_secret(rows[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["put", "patch"])
async def test_update_guardrail_audit_row_shows_the_mode_change_and_names_only_the_rotated_key(
    method: str, mocker: MockerFixture, audit_prisma: Mock
):
    _live_guardrails(mocker, loaded=(_stored_row(),))

    if method == "put":
        await update_guardrail(
            "gr-audit",
            UpdateGuardrailRequest(guardrail=_requested_guardrail(mode="post_call", api_key=ROTATED_API_KEY)),
            user_api_key_dict=AUDIT_ADMIN,
        )
    else:
        await patch_guardrail(
            "gr-audit",
            PatchGuardrailRequest(litellm_params={"api_key": ROTATED_API_KEY, "mode": "post_call"}),
            user_api_key_dict=AUDIT_ADMIN,
        )

    rows: Final = await _written_audit_rows(audit_prisma)
    assert [(r["action"], r["object_id"], r["changed_by"]) for r in rows] == [
        ("updated", "gr-audit", "security-admin")
    ], rows
    assert _audit_snapshot(rows[0], "before_value") == STORED_GUARDRAIL_SNAPSHOT
    assert _audit_snapshot(rows[0], "updated_values") == {
        **STORED_GUARDRAIL_SNAPSHOT,
        "litellm_params": {"guardrail": "generic_guardrail_api", "mode": "post_call", "default_on": False},
        "changed_litellm_params": ["api_key"],
    }, "only api_key changed, so headers the live guardrail adds for itself must not show up"
    _assert_no_planted_secret(rows[0])


@pytest.mark.asyncio
async def test_delete_guardrail_audit_row_keeps_the_deleted_guardrail_without_secrets(
    mocker: MockerFixture, audit_prisma: Mock
):
    _live_guardrails(mocker, loaded=(_stored_row(),))

    await delete_guardrail(guardrail_id="gr-audit", user_api_key_dict=AUDIT_ADMIN)

    rows: Final = await _written_audit_rows(audit_prisma)
    assert [(r["action"], r["object_id"], r.get("updated_values")) for r in rows] == [("deleted", "gr-audit", None)], (
        rows
    )
    assert _audit_snapshot(rows[0], "before_value") == STORED_GUARDRAIL_SNAPSHOT
    _assert_no_planted_secret(rows[0])


@pytest.mark.asyncio
async def test_rejected_guardrail_update_writes_no_audit_row(mocker: MockerFixture, audit_prisma: Mock):
    _live_guardrails(mocker, loaded=(_stored_row(),))

    with pytest.raises(HTTPException) as exc_info:
        await update_guardrail(
            "gr-audit",
            UpdateGuardrailRequest(guardrail=_requested_guardrail(mode="post_call", api_base=None)),
            user_api_key_dict=AUDIT_ADMIN,
        )

    assert exc_info.value.status_code == 422, exc_info.value.detail
    assert await _written_audit_rows(audit_prisma) == (), "a rolled-back update must not be audited"


def _team_guardrail_row(status: str, params_stored_as_json_string: bool = False):
    encrypted: Final = encrypt_guardrail_litellm_params(dict(STORED_PARAMS))
    return _row_as_written(
        {"guardrail_id": "team-gr"},
        {
            "guardrail_name": "team-guard",
            "litellm_params": json.dumps(json.dumps(encrypted) if params_stored_as_json_string else encrypted),
            "guardrail_info": json.dumps({"description": "team"}),
            "status": status,
            "team_id": "team-1",
            "updated_at": SAVED_AT,
        },
    )


def _team_guardrail_snapshot(status: str) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "guardrail_id": "team-gr",
            "guardrail_name": "team-guard",
            "guardrail_info": {"description": "team"},
            "status": status,
            "team_id": "team-1",
            "litellm_params": {"guardrail": "generic_guardrail_api", "mode": "pre_call", "default_on": False},
        }
    )


@pytest.mark.asyncio
async def test_register_guardrail_audit_row_records_the_pending_submission_without_secrets(
    audit_prisma: Mock,
) -> None:
    audit_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=None)
    audit_prisma.db.litellm_guardrailstable.create = AsyncMock(return_value=_team_guardrail_row("pending_review"))
    request: Final = RegisterGuardrailRequest(
        guardrail_name="team-guard", litellm_params=dict(STORED_PARAMS), team_id="team-1"
    )

    await register_guardrail(request, AUDIT_ADMIN)

    rows: Final = await _written_audit_rows(audit_prisma)
    assert [(r["action"], r["object_id"]) for r in rows] == [("created", "team-gr")], rows
    assert _audit_snapshot(rows[0], "updated_values") == _team_guardrail_snapshot("pending_review")
    _assert_no_planted_secret(rows[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "review, new_status", [(approve_guardrail_submission, "active"), (reject_guardrail_submission, "rejected")]
)
@pytest.mark.parametrize("params_stored_as_json_string", [False, True], ids=["json_object", "json_string"])
async def test_guardrail_submission_review_audit_row_shows_the_status_change(
    review: Callable[[str, UserAPIKeyAuth], Awaitable[Mapping[str, object]]],
    new_status: str,
    params_stored_as_json_string: bool,
    mocker: MockerFixture,
    audit_prisma: Mock,
):
    audit_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(
        return_value=_team_guardrail_row("pending_review", params_stored_as_json_string)
    )
    audit_prisma.db.litellm_guardrailstable.update = AsyncMock(
        return_value=_team_guardrail_row(new_status, params_stored_as_json_string)
    )
    _live_guardrails(mocker)

    response: Final = await review("team-gr", AUDIT_ADMIN)

    assert response["status"] == new_status, response
    rows: Final = await _written_audit_rows(audit_prisma)
    assert [(r["action"], r["object_id"]) for r in rows] == [("updated", "team-gr")], rows
    assert _audit_snapshot(rows[0], "before_value") == _team_guardrail_snapshot("pending_review")
    assert _audit_snapshot(rows[0], "updated_values") == _team_guardrail_snapshot(new_status)
    _assert_no_planted_secret(rows[0])


@pytest.mark.asyncio
async def test_apply_guardrail_not_found(mocker):
    """
    Test apply_guardrail endpoint returns proper error when guardrail is not found.
    """
    from litellm.proxy._types import ProxyException, UserAPIKeyAuth

    # Mock the GUARDRAIL_REGISTRY to return None (guardrail not found)
    mock_registry = mocker.Mock()
    mock_registry.get_initialized_guardrail_callback.return_value = None
    mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_registry)

    mock_proxy_logging = mocker.Mock()
    mock_proxy_logging.post_call_failure_hook = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging)
    mocker.patch("litellm.proxy.proxy_server.general_settings", {})
    mocker.patch("litellm.proxy.proxy_server.proxy_config", mocker.Mock())
    mocker.patch("litellm.proxy.proxy_server.version", "test")

    # Create request
    request = ApplyGuardrailRequest(guardrail_name="non-existent-guardrail", text="Test input text")

    # Mock user auth
    mock_user_auth = UserAPIKeyAuth()

    # Call endpoint and expect ProxyException
    with pytest.raises(ProxyException) as exc_info:
        await apply_guardrail(
            fastapi_request=mocker.Mock(),
            request=request,
            user_api_key_dict=mock_user_auth,
        )

    # Verify error details
    assert str(exc_info.value.code) == "404"
    assert "not found" in str(exc_info.value.message).lower()


@pytest.mark.asyncio
async def test_apply_guardrail_execution_error(mocker):
    """
    Test apply_guardrail endpoint handles exceptions from guardrail execution properly.
    """
    from litellm.proxy._types import ProxyException, UserAPIKeyAuth

    # Mock guardrail that raises an exception
    mock_guardrail = mocker.Mock()
    mock_guardrail.apply_guardrail = AsyncMock(
        side_effect=Exception("Bedrock guardrail failed: Violated guardrail policy")
    )

    # Mock the GUARDRAIL_REGISTRY
    mock_registry = mocker.Mock()
    mock_registry.get_initialized_guardrail_callback.return_value = mock_guardrail
    mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_registry)

    mock_logging_obj = mocker.Mock()
    mock_logging_obj.async_failure_handler = AsyncMock()
    mock_logging_obj.model_call_details = {}
    mock_processor = mocker.Mock()
    mock_processor.common_processing_pre_call_logic = AsyncMock(
        return_value=({"guardrail_name": "test-guardrail"}, mock_logging_obj)
    )
    mocker.patch(
        "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing",
        return_value=mock_processor,
    )
    mock_proxy_logging = mocker.Mock()
    mock_proxy_logging.post_call_failure_hook = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging)
    mocker.patch("litellm.proxy.proxy_server.general_settings", {})
    mocker.patch("litellm.proxy.proxy_server.proxy_config", mocker.Mock())
    mocker.patch("litellm.proxy.proxy_server.version", "test")
    mocker.patch("litellm.litellm_core_utils.thread_pool_executor.executor")

    # Create request
    request = ApplyGuardrailRequest(guardrail_name="test-guardrail", text="Test input text with forbidden content")

    # Mock user auth
    mock_user_auth = UserAPIKeyAuth()

    # Call endpoint and expect ProxyException
    with pytest.raises(ProxyException) as exc_info:
        await apply_guardrail(
            fastapi_request=mocker.Mock(),
            request=request,
            user_api_key_dict=mock_user_auth,
        )

    # Verify error is properly handled
    assert "Bedrock guardrail failed" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_apply_guardrail_invokes_logging_pipeline(mocker):
    mock_guardrail = mocker.Mock()
    mock_guardrail.apply_guardrail = AsyncMock(return_value={"texts": ["masked"]})

    mock_registry = mocker.Mock()
    mock_registry.get_initialized_guardrail_callback.return_value = mock_guardrail
    mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_registry)

    mock_logging_obj = mocker.Mock()
    mock_logging_obj.async_success_handler = AsyncMock()
    mock_logging_obj.model_call_details = {}
    mock_processor = mocker.Mock()
    mock_processor.common_processing_pre_call_logic = AsyncMock(
        return_value=({"guardrail_name": "test-guardrail"}, mock_logging_obj)
    )
    mocker.patch(
        "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing",
        return_value=mock_processor,
    )

    mock_proxy_logging = mocker.Mock()
    mock_proxy_logging.post_call_success_hook = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging)
    mocker.patch("litellm.proxy.proxy_server.general_settings", {})
    mocker.patch("litellm.proxy.proxy_server.proxy_config", mocker.Mock())
    mocker.patch("litellm.proxy.proxy_server.version", "test")
    mock_executor = mocker.Mock()
    mocker.patch("litellm.litellm_core_utils.thread_pool_executor.executor", mock_executor)

    request = ApplyGuardrailRequest(guardrail_name="test-guardrail", text="hello@example.com")
    response = await apply_guardrail(
        fastapi_request=mocker.Mock(),
        request=request,
        user_api_key_dict=UserAPIKeyAuth(),
    )

    assert response.response_text == "masked"
    mock_processor.common_processing_pre_call_logic.assert_awaited_once()
    mock_proxy_logging.post_call_success_hook.assert_awaited_once()
    mock_logging_obj.async_success_handler.assert_awaited_once()
    assert mock_logging_obj.call_type == "pass_through_endpoint"
    assert mock_logging_obj.async_success_handler.await_args.kwargs["result"] == {
        "response": {"response_text": "masked"}
    }


def _patch_apply_guardrail_env(
    mocker: MockerFixture, guardrail_result: object
) -> Mock:
    mock_guardrail: Final = mocker.Mock()
    mock_guardrail.apply_guardrail = AsyncMock(return_value=guardrail_result)

    mock_registry: Final = mocker.Mock()
    mock_registry.get_initialized_guardrail_callback.return_value = mock_guardrail
    mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_registry)

    mock_logging_obj: Final = mocker.Mock()
    mock_logging_obj.async_success_handler = AsyncMock()
    mock_logging_obj.model_call_details = {}
    mock_processor: Final = mocker.Mock()
    mock_processor.common_processing_pre_call_logic = AsyncMock(
        return_value=({"guardrail_name": "test-guardrail"}, mock_logging_obj)
    )
    mocker.patch(
        "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing",
        return_value=mock_processor,
    )

    mock_proxy_logging: Final = mocker.Mock()
    mock_proxy_logging.post_call_success_hook = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging)
    mocker.patch("litellm.proxy.proxy_server.general_settings", {})
    mocker.patch("litellm.proxy.proxy_server.proxy_config", mocker.Mock())
    mocker.patch("litellm.proxy.proxy_server.version", "test")
    mocker.patch("litellm.litellm_core_utils.thread_pool_executor.executor")

    return mock_guardrail


class _NativeFindingGuardrail(CustomGuardrail):
    def __init__(self, findings: tuple[object, ...]):
        super().__init__(guardrail_name="grounding", event_hook=GuardrailEventHooks.post_call)
        self.findings = findings

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        for finding in self.findings:
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_json_response=finding, request_data=request_data, guardrail_status="success"
            )
        return inputs


class _InputDirectionGuardrail(_NativeFindingGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"input_type": input_type},
            request_data=request_data,
            guardrail_status="success",
        )
        return {"texts": [input_type]}


class _BusyGuardrail(_NativeFindingGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        raise HTTPException(
            status_code=429,
            detail="busy, retry later",
            headers={
                "Retry-After": "3",
                "Content-Length": "1",
                "Access-Control-Allow-Origin": "*",
                "Authorization": "<GUARDRAIL_CREDENTIAL>",
                "X-Busy-Reason": "queue full \u2192 retry",
            },
        )


async def _apply_finding_guardrail_over_http(
    mocker: MockerFixture,
    findings: tuple[object, ...],
    body: dict[str, object],
    hook_result: object = None,
    guardrail: CustomGuardrail | None = None,
) -> httpx.Response:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.guardrails.guardrail_endpoints import router
    from litellm.proxy.proxy_server import openai_exception_handler

    configured: Final = guardrail if guardrail is not None else _NativeFindingGuardrail(findings)
    patched: Final = _patch_apply_guardrail_env(mocker, {})
    patched.apply_guardrail = configured.apply_guardrail
    patched.event_hook = configured.event_hook
    mocker.patch(
        "litellm.proxy.proxy_server.proxy_logging_obj.post_call_success_hook", AsyncMock(return_value=hook_result)
    )
    app: Final = FastAPI()
    app.include_router(router)
    app.add_exception_handler(ProxyException, openai_exception_handler)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://guardrails.test") as client:
        return await client.post("/guardrails/apply_guardrail", json=body)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_grounded", [True, False])
async def test_apply_guardrail_native_response_preserves_structured_findings(
    mocker: MockerFixture, is_grounded: bool
) -> None:
    findings: Final = {"is_grounded": is_grounded, "reason": "Compared answer with evidence", "source_ids": ["doc-1"]}
    result: Final = await _apply_finding_guardrail_over_http(
        mocker,
        (findings,),
        {"guardrail_name": "grounding", "text": "answer", "response_format": "native"},
    )
    assert result.status_code == 200
    assert result.json() == findings


@pytest.mark.asyncio
async def test_apply_guardrail_answers_with_the_retry_after_a_busy_guardrail_raised(mocker: MockerFixture) -> None:
    result: Final = await _apply_finding_guardrail_over_http(
        mocker, (), {"guardrail_name": "grounding", "text": "hi"}, guardrail=_BusyGuardrail(())
    )

    assert result.status_code == 429, result.text
    assert result.headers.get("retry-after") == "3", result.headers
    assert result.headers.get("content-length") == str(len(result.content)), result.headers
    assert "access-control-allow-origin" not in result.headers, result.headers
    assert "authorization" not in result.headers, result.headers


@pytest.mark.asyncio
async def test_apply_guardrail_standard_response_stays_unchanged_with_native_findings(mocker: MockerFixture) -> None:
    result: Final = await _apply_finding_guardrail_over_http(
        mocker, ({"is_grounded": False},), {"guardrail_name": "grounding", "text": "answer"}
    )
    assert result.status_code == 200
    assert result.json() == {"response_text": "answer"}


@pytest.mark.asyncio
async def test_apply_guardrail_native_preserves_all_provider_results(mocker: MockerFixture) -> None:
    findings: Final = ({"is_grounded": False}, {"response_text": "native text", "additional_finding": [1, 2]})
    result: Final = await _apply_finding_guardrail_over_http(
        mocker, findings, {"guardrail_name": "grounding", "text": "answer", "response_format": "native"}
    )
    assert result.status_code == 200
    assert result.json() == list(findings)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finding", "expected"),
    [
        ({"is_grounded": True, "source_ids": ("doc-1",)}, {"is_grounded": True, "source_ids": ["doc-1"]}),
        ({"response_text": "native", "score": 0.2}, {"response_text": "native", "score": 0.2}),
        ([{"is_grounded": False}], [{"is_grounded": False}]),
    ],
)
async def test_apply_guardrail_native_preserves_provider_json_shape(
    mocker: MockerFixture, finding: object, expected: JsonValue
) -> None:
    result: Final = await _apply_finding_guardrail_over_http(
        mocker,
        (finding,),
        {"guardrail_name": "grounding", "text": "answer", "response_format": "native"},
    )
    assert result.status_code == 200
    assert result.json() == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("findings", [(), ("allow",)])
async def test_apply_guardrail_native_rejects_missing_findings_and_caller_supplied_verdicts(
    mocker: MockerFixture, findings: tuple[JsonValue, ...]
) -> None:
    result: Final = await _apply_finding_guardrail_over_http(
        mocker,
        findings,
        {
            "guardrail_name": "grounding",
            "text": "answer",
            "response_format": "native",
            "metadata": {
                "standard_logging_guardrail_information": [
                    {"guardrail_name": "grounding", "guardrail_response": {"is_grounded": True}}
                ]
            },
        },
    )
    assert result.status_code == 422
    assert "did not report structured native findings" in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", ["standard", "native"])
async def test_apply_guardrail_omitted_direction_uses_configured_post_call_hook(
    mocker: MockerFixture, response_format: str
) -> None:
    result: Final = await _apply_finding_guardrail_over_http(
        mocker,
        (),
        {"guardrail_name": "grounding", "text": "answer", "response_format": response_format},
        guardrail=_InputDirectionGuardrail(()),
    )
    assert result.status_code == 200
    assert result.json() == (
        {"response_text": "response"} if response_format == "standard" else {"input_type": "response"}
    )


@pytest.mark.asyncio
async def test_apply_guardrail_native_honors_explicit_input_direction(mocker: MockerFixture) -> None:
    result: Final = await _apply_finding_guardrail_over_http(
        mocker,
        (),
        {"guardrail_name": "grounding", "text": "prompt", "input_type": "request", "response_format": "native"},
        guardrail=_InputDirectionGuardrail(()),
    )
    assert result.status_code == 200
    assert result.json() == {"input_type": "request"}


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [{"is_grounded": False, "reason": "Revised"}, [{"score": 0.5}]])
async def test_apply_guardrail_native_preserves_success_hook_replacements(
    mocker: MockerFixture, replacement: JsonValue
) -> None:
    result: Final = await _apply_finding_guardrail_over_http(
        mocker,
        ({"is_grounded": True},),
        {"guardrail_name": "grounding", "text": "answer", "response_format": "native"},
        hook_result=replacement,
    )
    assert result.status_code == 200
    assert result.json() == replacement


@pytest.mark.asyncio
async def test_apply_guardrail_native_ignores_malformed_caller_logging_records(mocker: MockerFixture) -> None:
    result: Final = await _apply_finding_guardrail_over_http(
        mocker,
        ({"is_grounded": False},),
        {
            "guardrail_name": "grounding",
            "text": "answer",
            "response_format": "native",
            "metadata": {"standard_logging_guardrail_information": "caller-controlled"},
        },
    )
    assert result.status_code == 200
    assert result.json() == {"is_grounded": False}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("vendor_status", "expected_type"),
    [(401, "authentication_error"), (403, "permission_error")],
)
async def test_a_guardrail_vendors_rejection_is_labelled_the_way_chat_labels_it(
    mocker, vendor_status: int, expected_type: str
):
    """A vendor refusing the guardrail's own credentials is not the caller's key being rejected,
    so it must not read as the proxy's auth_error the way a 401 the proxy raises does."""
    mock_guardrail: Final = _patch_apply_guardrail_env(mocker, None)
    mock_guardrail.apply_guardrail.side_effect = HTTPException(
        status_code=vendor_status, detail="vendor refused the request"
    )
    mocker.patch("litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook", AsyncMock(return_value=None))

    with pytest.raises(ProxyException) as raised:
        await apply_guardrail(
            fastapi_request=mocker.Mock(),
            request=ApplyGuardrailRequest(guardrail_name="test-guardrail", text="hello"),
            user_api_key_dict=UserAPIKeyAuth(),
        )

    assert raised.value.to_dict() == {
        "message": "vendor refused the request",
        "type": expected_type,
        "param": None,
        "code": str(vendor_status),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "runs"),
    [
        (UserAPIKeyAuth(team_id="team-a"), True),
        (UserAPIKeyAuth(team_id="team-b"), False),
        (UserAPIKeyAuth(), False),
        (MOCK_ADMIN_USER, True),
    ],
    ids=["own-team", "other-team", "no-team", "proxy-admin"],
)
async def test_apply_guardrail_runs_a_team_guardrail_only_for_its_team_or_an_admin(mocker, caller, runs):
    from litellm.proxy._types import ProxyException

    mock_guardrail = _patch_apply_guardrail_env(mocker, {"texts": ["ok"]})
    mock_guardrail.team_id = "team-a"
    mock_guardrail.team_scope_allows = types.MethodType(CustomGuardrail.team_scope_allows, mock_guardrail)
    request: Final = ApplyGuardrailRequest(guardrail_name="test-guardrail", text="hello")

    try:
        await apply_guardrail(fastapi_request=mocker.Mock(), request=request, user_api_key_dict=caller)
        status = 200
    except ProxyException as e:
        status = int(e.code)

    assert (status, mock_guardrail.apply_guardrail.await_count) == ((200, 1) if runs else (404, 0))


@pytest.mark.asyncio
async def test_apply_guardrail_forwards_metadata_to_guardrail(mocker):
    """Client-supplied metadata must reach apply_guardrail via request_data so
    parameterized custom guardrails can read per-request configuration."""
    mock_guardrail = _patch_apply_guardrail_env(mocker, {"texts": ["ok"]})

    request = ApplyGuardrailRequest(
        guardrail_name="test-guardrail",
        text="What are tax loopholes?",
        metadata={"forbidden_topics": ["tax"]},
    )
    await apply_guardrail(
        fastapi_request=mocker.Mock(),
        request=request,
        user_api_key_dict=UserAPIKeyAuth(),
    )

    mock_guardrail.apply_guardrail.assert_awaited_once_with(
        inputs={"texts": ["What are tax loopholes?"]},
        request_data={"metadata": {"forbidden_topics": ["tax"]}},
        input_type="request",
    )


@pytest.mark.asyncio
async def test_apply_guardrail_forwards_metadata_and_messages_together(mocker):
    """metadata and messages must coexist in request_data; the dict merge must
    not clobber messages when both fields are sent."""
    mock_guardrail = _patch_apply_guardrail_env(mocker, {"texts": ["ok"]})

    messages = [{"role": "user", "content": "What are tax loopholes?"}]
    request = ApplyGuardrailRequest(
        guardrail_name="test-guardrail",
        text="What are tax loopholes?",
        messages=messages,
        metadata={"forbidden_topics": ["tax"]},
    )
    await apply_guardrail(
        fastapi_request=mocker.Mock(),
        request=request,
        user_api_key_dict=UserAPIKeyAuth(),
    )

    mock_guardrail.apply_guardrail.assert_awaited_once_with(
        inputs={"texts": ["What are tax loopholes?"]},
        request_data={
            "messages": messages,
            "metadata": {"forbidden_topics": ["tax"]},
        },
        input_type="request",
    )


def test_the_authenticated_key_identity_replaces_the_caller_version() -> None:
    metadata: Final = _guardrail_request_metadata(
        {"forbidden_topics": ["tax"], "user_api_key_alias": "someone-else"},
        {"user_api_key_alias": "billing-app", "user_api_key_user_id": "u-1"},
    )
    assert metadata == {
        "forbidden_topics": ["tax"],
        "user_api_key_alias": "billing-app",
        "user_api_key_user_id": "u-1",
    }


def test_the_bare_key_hash_cannot_come_from_the_caller() -> None:
    metadata: Final = _guardrail_request_metadata({"user_api_key": "spoof"}, {"user_api_key": "proxy-value"})
    assert metadata == {}


def test_the_end_user_comes_from_the_proxy_not_the_caller() -> None:
    """LLM routes resolve the end user and drop whatever the body said, so this endpoint does too."""
    metadata: Final = _guardrail_request_metadata(
        {"user_api_key_end_user_id": "someone-elses-customer"},
        {"user_api_key_end_user_id": "customer-42"},
    )
    assert metadata == {"user_api_key_end_user_id": "customer-42"}


def test_an_end_user_the_proxy_did_not_resolve_is_dropped() -> None:
    metadata: Final = _guardrail_request_metadata({"user_api_key_end_user_id": "someone-elses-customer"}, {})
    assert metadata == {}


def test_no_request_route_reaches_the_guardrail() -> None:
    """A route makes the tool policy guardrail read the request instead of the replayed tools."""
    metadata: Final = _guardrail_request_metadata(
        {"user_api_key_request_route": "/v1/chat/completions", "topic": "tax"},
        {"user_api_key_request_route": "/apply_guardrail"},
    )
    assert metadata == {"topic": "tax"}


def test_an_unbound_agent_is_not_taken_from_the_request() -> None:
    """Pre-call processing keeps the request's own agent_id when the key has none, so the proxy's
    metadata already carries a caller-chosen value and reserving the field is not enough."""
    metadata: Final = _guardrail_request_metadata(
        {"agent_id": "someone-elses-agent"}, {"agent_id": "someone-elses-agent"}
    )
    assert metadata == {}


def test_a_bound_agent_comes_from_the_authenticated_key() -> None:
    metadata: Final = _guardrail_request_metadata(
        {"agent_id": "someone-elses-agent"}, {"agent_id": "someone-elses-agent"}, agent_id="billing-agent"
    )
    assert metadata == {"agent_id": "billing-agent"}


def test_identity_fields_outside_the_key_namespace_are_reserved_too() -> None:
    """Pre-call processing fills every one of these from the key and the connection, so an LLM
    route never carries a caller value for them and neither may this endpoint."""
    metadata: Final = _guardrail_request_metadata(
        {
            "requester_ip_address": "203.0.113.9",
            "user_agent": "forged/1.0",
            "agent_id": "someone-elses-agent",
            "actor_agent_id": "someone-elses-actor",
            "target_agent_id": "someone-elses-target",
            "billing_agent_id": "someone-elses-payer",
            "agent_execution_mode": "forged",
            "verified_human_user_id": "someone-else",
            "topic": "tax",
        },
        {
            "requester_ip_address": "198.51.100.4",
            "user_agent": "litellm-cli/2.3",
            "actor_agent_id": "support-agent",
            "target_agent_id": "billing-agent",
            "billing_agent_id": "support-agent",
            "agent_execution_mode": "managed",
            "verified_human_user_id": "user-7",
        },
        agent_id="billing-agent",
    )
    assert metadata == {
        "topic": "tax",
        "requester_ip_address": "198.51.100.4",
        "user_agent": "litellm-cli/2.3",
        "actor_agent_id": "support-agent",
        "target_agent_id": "billing-agent",
        "billing_agent_id": "support-agent",
        "agent_execution_mode": "managed",
        "verified_human_user_id": "user-7",
        "agent_id": "billing-agent",
    }


def test_a_reserved_identity_field_the_proxy_left_empty_is_dropped() -> None:
    """Reserving the names is what keeps a forged value out when the proxy resolved none."""
    metadata: Final = _guardrail_request_metadata(
        {
            "actor_agent_id": "someone-elses-actor",
            "target_agent_id": "someone-elses-target",
            "billing_agent_id": "someone-elses-payer",
            "agent_execution_mode": "forged",
            "verified_human_user_id": "someone-else",
            "topic": "tax",
        },
        {},
    )
    assert metadata == {"topic": "tax"}


def test_the_end_user_budget_is_not_a_caller_field() -> None:
    metadata: Final = _guardrail_request_metadata(
        {"user_api_end_user_max_budget": 999.0, "topic": "tax"},
        {"user_api_end_user_max_budget": 10.0},
    )
    assert metadata == {"topic": "tax", "user_api_end_user_max_budget": 10.0}


def test_the_authenticated_key_object_is_left_behind() -> None:
    """A guardrail vendor receives this encoded as JSON, which the auth object does not survive."""
    metadata: Final = _guardrail_request_metadata(
        {},
        {
            "user_api_key_auth": UserAPIKeyAuth(key_alias="billing-app"),
            "user_api_key_metadata": {"tags": {"a", "b"}},
            "user_api_key_alias": "billing-app",
        },
    )
    assert metadata == {"user_api_key_alias": "billing-app"}


def test_no_key_field_reaches_the_guardrail_at_all() -> None:
    """Under custom_auth these hold the bearer token itself, and nothing on the auth object says
    whether a value was hashed, so a direct evaluation sends neither rather than a value of its own."""
    metadata: Final = _guardrail_request_metadata(
        {}, {"user_api_key": "tok-not-an-sk-key", "user_api_key_hash": "a" * 64, "user_api_key_alias": "billing-app"}
    )
    assert metadata == {"user_api_key_alias": "billing-app"}


def test_no_headers_reach_the_guardrail() -> None:
    """The bucket carries provider credentials and SSO assertions that no denylist names reliably,
    and before this endpoint resolved identity the headers it held were the caller's own."""
    metadata: Final = _guardrail_request_metadata(
        {"headers": {"x-caller": "forged"}, "topic": "tax"},
        {
            "headers": {
                "anthropic-api-key": "sk-ant-secret",
                "cf-access-jwt-assertion": "signed-assertion",
                "user-agent": "curl/8.7",
            }
        },
    )
    assert metadata == {"topic": "tax"}


def test_a_guardrail_can_annotate_what_it_is_handed() -> None:
    """OpenAI moderation and Presidio write their detection details into this mapping."""
    metadata: Final = _guardrail_request_metadata({}, {"user_api_key_alias": "billing-app"})
    metadata["moderation_model"] = "omni-moderation-latest"
    assert metadata == {"user_api_key_alias": "billing-app", "moderation_model": "omni-moderation-latest"}


class _MetadataRecordingGuardrail(CustomGuardrail):
    """A guardrail registered the way the proxy registers one, keeping what the endpoint hands it."""

    def __init__(self) -> None:
        super().__init__(guardrail_name="identity-probe")
        self.calls: Final[list[dict[str, object]]] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional[object] = None,
    ) -> GenericGuardrailAPIInputs:
        self.calls.append(dict(request_data))
        return inputs


async def _metadata_the_guardrail_was_handed(
    caller_metadata: dict[str, object] | None, auth: UserAPIKeyAuth
) -> dict[str, object]:
    """Drive the real endpoint with a real registered guardrail and report what reached it.

    A registered guardrail also runs as an ordinary callback on this request, so the endpoint's
    own call is the first one it receives."""
    import litellm
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.guardrails.guardrail_endpoints import router
    from litellm.proxy.proxy_server import openai_exception_handler

    guardrail: Final = _MetadataRecordingGuardrail()
    litellm.logging_callback_manager.add_litellm_callback(guardrail)
    body: Final[dict[str, object]] = {"guardrail_name": "identity-probe", "text": "hello"}
    if caller_metadata is not None:
        body["metadata"] = caller_metadata
    app: Final = FastAPI()
    app.include_router(router)
    app.add_exception_handler(ProxyException, openai_exception_handler)
    app.dependency_overrides[user_api_key_auth] = lambda: auth
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://guardrails.test"
        ) as client:
            response: Final = await client.post("/guardrails/apply_guardrail", json=body)
        assert response.status_code == 200, response.text
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(guardrail)
    assert guardrail.calls, "the endpoint never reached the registered guardrail"
    return dict(guardrail.calls[0].get("metadata") or {})


@pytest.mark.asyncio
async def test_apply_guardrail_replaces_caller_identity_with_the_authenticated_key() -> None:
    """Identity fields come from the proxy's own metadata, never from the caller, so a request
    cannot impersonate another key or probe its policy."""
    forwarded: Final = await _metadata_the_guardrail_was_handed(
        {
            "forbidden_topics": ["tax"],
            "user_api_key_alias": "someone-else",
            "user_api_key_user_email": "victim@example.com",
            "user_api_key": "hash-of-someone-else",
        },
        UserAPIKeyAuth(key_alias="billing-app", user_id="u-1"),
    )
    json.dumps(forwarded)
    assert forwarded["forbidden_topics"] == ["tax"]
    assert forwarded.get("user_api_key_alias") == "billing-app"
    assert "victim@example.com" not in forwarded.values()
    assert forwarded.get("user_api_key") != "hash-of-someone-else"


@pytest.mark.asyncio
async def test_apply_guardrail_attaches_key_identity_when_caller_sends_no_metadata() -> None:
    """A caller that sends no metadata still arrives with the key's identity attached, because
    pre-call processing fills it in."""
    forwarded: Final = await _metadata_the_guardrail_was_handed(None, UserAPIKeyAuth(key_alias="billing-app"))
    assert forwarded.get("user_api_key_alias") == "billing-app"


@pytest.mark.asyncio
async def test_apply_guardrail_prefers_the_agent_the_key_was_invoked_as() -> None:
    """A key bound to an agent can be invoked as another, and the invoked one is who is acting."""
    auth: Final = UserAPIKeyAuth(agent_id="support-agent").model_copy(
        update={"invoked_agent_id": "billing-agent"}
    )
    forwarded: Final = await _metadata_the_guardrail_was_handed(None, auth)
    assert forwarded.get("agent_id") == "billing-agent"


@pytest.mark.asyncio
async def test_apply_guardrail_forwards_explicit_empty_messages_and_metadata(mocker):
    """Explicitly-sent empty messages/metadata must be forwarded, not dropped;
    only omitted fields stay out of request_data."""
    mock_guardrail = _patch_apply_guardrail_env(mocker, {"texts": ["ok"]})

    request = ApplyGuardrailRequest(
        guardrail_name="test-guardrail",
        text="hello",
        messages=[],
        metadata={},
    )
    await apply_guardrail(
        fastapi_request=mocker.Mock(),
        request=request,
        user_api_key_dict=UserAPIKeyAuth(),
    )

    mock_guardrail.apply_guardrail.assert_awaited_once_with(
        inputs={"texts": ["hello"]},
        request_data={"messages": [], "metadata": {}},
        input_type="request",
    )


@pytest.mark.asyncio
async def test_get_guardrail_info_endpoint_config_guardrail(mocker):
    """
    Test get_guardrail_info endpoint returns proper response when guardrail is found in config.
    """
    from litellm.proxy.guardrails.guardrail_endpoints import get_guardrail_info

    # Mock prisma_client to not be None (patch at the source where it's imported from)
    mock_prisma = mocker.Mock()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    # Mock the GUARDRAIL_REGISTRY to return None from DB (so it checks config)
    mock_registry = mocker.Mock()
    mock_registry.get_guardrail_by_id_from_db = AsyncMock(return_value=None)
    mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_registry)

    # Mock IN_MEMORY_GUARDRAIL_HANDLER at its source to return config guardrail
    mock_in_memory_handler = mocker.Mock()
    mock_in_memory_handler.get_guardrail_by_id.return_value = MOCK_CONFIG_GUARDRAIL
    mock_in_memory_handler.get_source.return_value = "config"
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    # Mock _get_masked_values to return values as-is
    mocker.patch(
        "litellm.litellm_core_utils.litellm_logging.get_masked_values",
        side_effect=lambda x, **kwargs: x,
    )

    # Call endpoint and expect GuardrailInfoResponse
    result = await get_guardrail_info(guardrail_id="test-config-guardrail", request=_REQUEST)

    # Verify the response is of the correct type
    assert isinstance(result, GuardrailInfoResponse)
    assert result.guardrail_id == "test-config-guardrail"
    assert result.guardrail_name == "Test Config Guardrail"
    assert result.guardrail_definition_location == "config"


@pytest.mark.asyncio
async def test_get_guardrail_info_endpoint_db_guardrail(mocker):
    """
    Test get_guardrail_info endpoint returns proper response when guardrail is found in DB.
    """
    from litellm.proxy.guardrails.guardrail_endpoints import get_guardrail_info

    # Mock prisma_client to not be None (patch at the source where it's imported from)
    mock_prisma = mocker.Mock()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    # Mock the GUARDRAIL_REGISTRY to return a guardrail from DB
    mock_registry = mocker.Mock()
    mock_registry.get_guardrail_by_id_from_db = AsyncMock(return_value=MOCK_DB_GUARDRAIL)
    mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_registry)

    # Mock IN_MEMORY_GUARDRAIL_HANDLER to return None
    mock_in_memory_handler = mocker.Mock()
    mock_in_memory_handler.get_guardrail_by_id.return_value = None
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_in_memory_handler,
    )

    # Call endpoint and expect GuardrailInfoResponse
    result = await get_guardrail_info(guardrail_id="test-db-guardrail", request=_REQUEST)

    # Verify the response is of the correct type
    assert isinstance(result, GuardrailInfoResponse)
    assert result.guardrail_id == "test-db-guardrail"
    assert result.guardrail_name == "Test DB Guardrail"
    assert result.guardrail_definition_location == "db"


class TestBuildFieldDict:
    """Test _build_field_dict handles both enum and string ui_type values."""

    def test_build_field_dict_with_string_ui_type(self):
        """Test that _build_field_dict works when ui_type is a plain string (e.g. BlockCodeExecutionGuardrailConfigModel)."""
        from unittest.mock import MagicMock

        from litellm.proxy.guardrails.guardrail_endpoints import _build_field_dict

        field = MagicMock()
        field.json_schema_extra = {
            "ui_type": "multiselect",
            "options": ["python", "javascript"],
        }

        result = _build_field_dict(
            field=field,
            field_annotation=str,
            description="Test field",
            required=False,
        )

        assert result["type"] == "multiselect"
        assert result["description"] == "Test field"

    def test_build_field_dict_with_enum_ui_type(self):
        """Test that _build_field_dict works when ui_type is a GuardrailParamUITypes enum."""
        from unittest.mock import MagicMock

        from litellm.proxy.guardrails.guardrail_endpoints import _build_field_dict
        from litellm.types.guardrails import GuardrailParamUITypes

        field = MagicMock()
        field.json_schema_extra = {"ui_type": GuardrailParamUITypes.BOOL}

        result = _build_field_dict(
            field=field,
            field_annotation=bool,
            description="Test bool field",
            required=True,
        )

        assert result["type"] == "bool"
        assert result["required"] is True


# --- Team guardrail registration (register / submissions) ---

MOCK_REGISTER_REQUEST = RegisterGuardrailRequest(
    guardrail_name="team-prompt-guard",
    litellm_params={
        "guardrail": "generic_guardrail_api",
        "mode": "pre_call",
        "api_base": "https://guardrails.example.com/validate",
    },
    guardrail_info={"description": "Team prompt injection detector"},
)


@pytest.mark.asyncio
async def test_register_guardrail_success(mocker):
    """Register creates a row with status pending_review and returns guardrail_id."""
    mock_prisma = mocker.Mock()
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=None)
    created_row = mocker.Mock(
        guardrail_id="reg-123",
        guardrail_name=MOCK_REGISTER_REQUEST.guardrail_name,
        status="pending_review",
        submitted_at=datetime.now(),
    )
    mock_prisma.db.litellm_guardrailstable.create = AsyncMock(return_value=created_row)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    user = UserAPIKeyAuth(user_id="u1", user_email="alice@co.com", team_id="team-1")
    result = await register_guardrail(MOCK_REGISTER_REQUEST, user)

    assert result.guardrail_id == "reg-123"
    assert result.guardrail_name == MOCK_REGISTER_REQUEST.guardrail_name
    assert result.status == "pending_review"
    mock_prisma.db.litellm_guardrailstable.create.assert_called_once()
    call_data = mock_prisma.db.litellm_guardrailstable.create.call_args[1]["data"]
    assert call_data["status"] == "pending_review"
    assert call_data["guardrail_name"] == MOCK_REGISTER_REQUEST.guardrail_name


@pytest.mark.asyncio
async def test_register_guardrail_rejects_non_generic_api(mocker):
    """Register returns 400 when litellm_params.guardrail is not generic_guardrail_api."""
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())
    req = RegisterGuardrailRequest(
        guardrail_name="other-guard",
        litellm_params={
            "guardrail": "bedrock",
            "mode": "pre_call",
            "api_base": "https://x.com",
        },
    )
    user = UserAPIKeyAuth(user_id="u1", user_email="a@b.com", team_id="team-1")

    with pytest.raises(HTTPException) as exc_info:
        await register_guardrail(req, user)
    assert exc_info.value.status_code == 400
    assert "generic_guardrail_api" in exc_info.value.detail


@pytest.mark.asyncio
async def test_register_guardrail_requires_team_id(mocker):
    """Register returns 400 when API key has no associated team_id."""
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())
    user = UserAPIKeyAuth(user_id="u1", user_email="a@b.com", team_id=None)

    with pytest.raises(HTTPException) as exc_info:
        await register_guardrail(MOCK_REGISTER_REQUEST, user)
    assert exc_info.value.status_code == 400
    assert "team" in exc_info.value.detail.lower()


@pytest.mark.asyncio
async def test_register_guardrail_non_admin_cross_team_allowed(mocker):
    """Non-admin may register for a team in their user.teams list even if the key's team_id differs."""
    mock_prisma = mocker.Mock()
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=None)
    created = mocker.Mock(
        guardrail_id="g1",
        guardrail_name=MOCK_REGISTER_REQUEST.guardrail_name,
        status="pending_review",
        submitted_at=datetime.now(),
    )
    mock_prisma.db.litellm_guardrailstable.create = AsyncMock(return_value=created)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_endpoints._get_user_team_ids",
        AsyncMock(return_value=["team-alpha", "team-beta"]),
    )
    req = RegisterGuardrailRequest(
        guardrail_name=MOCK_REGISTER_REQUEST.guardrail_name,
        team_id="team-beta",
        litellm_params=MOCK_REGISTER_REQUEST.litellm_params,
    )
    user = UserAPIKeyAuth(user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER, team_id="team-alpha")

    result = await register_guardrail(req, user)

    assert result.guardrail_id == "g1"


@pytest.mark.asyncio
async def test_register_guardrail_non_admin_cross_team_forbidden(mocker):
    """Non-admin gets 403 when registering for a team they are not a member of."""
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_endpoints._get_user_team_ids",
        AsyncMock(return_value=["team-alpha"]),
    )
    req = RegisterGuardrailRequest(
        guardrail_name=MOCK_REGISTER_REQUEST.guardrail_name,
        team_id="team-other",
        litellm_params=MOCK_REGISTER_REQUEST.litellm_params,
    )
    user = UserAPIKeyAuth(user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER, team_id="team-alpha")

    with pytest.raises(HTTPException) as exc_info:
        await register_guardrail(req, user)
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_register_guardrail_duplicate_name(mocker):
    """Register returns 400 when guardrail_name already exists."""
    mock_prisma = mocker.Mock()
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(
        return_value={"guardrail_name": MOCK_REGISTER_REQUEST.guardrail_name}
    )
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    user = UserAPIKeyAuth(user_id="u1", user_email="a@b.com", team_id="team-1")

    with pytest.raises(HTTPException) as exc_info:
        await register_guardrail(MOCK_REGISTER_REQUEST, user)
    assert exc_info.value.status_code == 400
    assert "already exists" in exc_info.value.detail


@pytest.mark.asyncio
async def test_list_guardrail_submissions_non_admin_scoped_to_own_teams(mocker):
    """Non-admin callers see only submissions for teams they belong to."""
    mock_prisma = mocker.Mock()
    own_team_row = mocker.Mock(
        guardrail_id="mine",
        guardrail_name="mine-guard",
        status="pending_review",
        team_id="team-mine",
        litellm_params={},
        guardrail_info={},
        submitted_at=None,
        reviewed_at=None,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    find_many = AsyncMock(return_value=[own_team_row])
    mock_prisma.db.litellm_guardrailstable.find_many = find_many
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_endpoints._get_user_team_ids",
        AsyncMock(return_value=["team-mine"]),
    )
    user = UserAPIKeyAuth(user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER)

    result = await list_guardrail_submissions(user_api_key_dict=user)

    # DB query scoped to visible teams
    where_clause = find_many.call_args.kwargs["where"]
    assert where_clause["team_id"] == {"in": ["team-mine"]}
    assert len(result.submissions) == 1
    assert result.submissions[0].team_id == "team-mine"
    # Summary counts reflect only visible teams
    assert result.summary.total == 1
    assert result.summary.pending_review == 1


@pytest.mark.asyncio
async def test_list_guardrail_submissions_non_admin_no_teams(mocker):
    """Non-admin caller with no team memberships gets an empty list (not 403)."""
    mock_prisma = mocker.Mock()
    find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_guardrailstable.find_many = find_many
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_endpoints._get_user_team_ids",
        AsyncMock(return_value=[]),
    )
    user = UserAPIKeyAuth(user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER)

    result = await list_guardrail_submissions(user_api_key_dict=user)

    assert result.submissions == []
    assert result.summary.total == 0
    assert find_many.call_count == 0  # no DB query when user has no teams


@pytest.mark.asyncio
async def test_list_guardrail_submissions_non_admin_team_filter_forbidden(mocker):
    """Non-admin caller filtering by a team they're not in gets 403."""
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_endpoints._get_user_team_ids",
        AsyncMock(return_value=["team-mine"]),
    )
    user = UserAPIKeyAuth(user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER)

    with pytest.raises(HTTPException) as exc_info:
        await list_guardrail_submissions(team_id="team-other", user_api_key_dict=user)
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_list_guardrail_submissions_success(mocker):
    """List submissions returns list and summary for admin."""
    mock_prisma = mocker.Mock()
    row = mocker.Mock(
        guardrail_id="sub-1",
        guardrail_name="pending-guard",
        status="pending_review",
        team_id="t1",
        litellm_params={
            "guardrail": "generic_guardrail_api",
            "api_base": "https://x.com",
        },
        guardrail_info={
            "description": "A guard",
            "submitted_by_user_id": "u1",
            "submitted_by_email": "alice@co.com",
        },
        submitted_at=datetime.now(),
        reviewed_at=None,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    mock_prisma.db.litellm_guardrailstable.find_many = AsyncMock(return_value=[row])
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    result = await list_guardrail_submissions(user_api_key_dict=user)

    assert len(result.submissions) == 1
    assert result.submissions[0].guardrail_id == "sub-1"
    assert result.submissions[0].status == "pending_review"
    assert result.submissions[0].team_guardrail is True  # team_id is set
    assert result.summary.total >= 1
    assert result.summary.pending_review >= 1


@pytest.mark.asyncio
async def test_list_guardrail_submissions_returns_only_team_guardrails(mocker):
    """List submissions only returns team guardrails (team_id not null)."""
    mock_prisma = mocker.Mock()
    find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_guardrailstable.find_many = find_many
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    await list_guardrail_submissions(user_api_key_dict=user)

    calls = find_many.call_args_list
    assert len(calls) >= 1
    first_where = calls[0].kwargs.get("where", {})
    assert first_where.get("team_id") == {"not": None}


@pytest.mark.asyncio
async def test_list_guardrail_submissions_team_id_filter(mocker):
    """List submissions with team_id filter returns only that team's guardrails."""
    mock_prisma = mocker.Mock()
    row_abc = mocker.Mock(
        guardrail_id="team-1",
        guardrail_name="team-guard",
        status="active",
        team_id="team-abc",
        litellm_params={},
        guardrail_info={},
        submitted_at=None,
        reviewed_at=None,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    row_other = mocker.Mock(
        guardrail_id="team-2",
        guardrail_name="other-guard",
        status="active",
        team_id="team-xyz",
        litellm_params={},
        guardrail_info={},
        submitted_at=None,
        reviewed_at=None,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    find_many = AsyncMock(return_value=[row_abc, row_other])
    mock_prisma.db.litellm_guardrailstable.find_many = find_many
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    result = await list_guardrail_submissions(user_api_key_dict=user, team_id="team-abc")

    assert len(result.submissions) == 1
    assert result.submissions[0].guardrail_id == "team-1"
    assert result.submissions[0].team_guardrail is True
    assert result.summary.total == 2  # summary counts all team guardrails


@pytest.mark.asyncio
async def test_get_guardrail_submission_not_found(mocker):
    """Get submission returns 404 when guardrail_id does not exist."""
    mock_prisma = mocker.Mock()
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=None)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    with pytest.raises(HTTPException) as exc_info:
        await get_guardrail_submission("nonexistent-id", user)
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_get_guardrail_submission_non_admin_own_team(mocker):
    """Non-admin caller can fetch a submission belonging to one of their teams."""
    mock_prisma = mocker.Mock()
    row = mocker.Mock(
        guardrail_id="sub-1",
        guardrail_name="team-guard",
        status="pending_review",
        team_id="team-mine",
        litellm_params={},
        guardrail_info={},
        submitted_at=None,
        reviewed_at=None,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_endpoints._get_user_team_ids",
        AsyncMock(return_value=["team-mine"]),
    )
    user = UserAPIKeyAuth(user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER)

    result = await get_guardrail_submission("sub-1", user)

    assert result.guardrail_id == "sub-1"
    assert result.team_id == "team-mine"


@pytest.mark.asyncio
async def test_get_guardrail_submission_non_admin_other_team_forbidden(mocker):
    """Non-admin caller gets 403 when fetching a submission for a team they're not in."""
    mock_prisma = mocker.Mock()
    row = mocker.Mock(
        guardrail_id="sub-1",
        guardrail_name="team-guard",
        status="pending_review",
        team_id="team-other",
        litellm_params={},
        guardrail_info={},
        submitted_at=None,
        reviewed_at=None,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_endpoints._get_user_team_ids",
        AsyncMock(return_value=["team-mine"]),
    )
    user = UserAPIKeyAuth(user_id="u1", user_role=LitellmUserRoles.INTERNAL_USER)

    with pytest.raises(HTTPException) as exc_info:
        await get_guardrail_submission("sub-1", user)
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_get_guardrail_submission_admin_viewer_other_team_allowed(mocker):
    """proxy_admin_viewer reads any team's submission without the membership check."""
    mock_prisma = mocker.Mock()
    row = mocker.Mock(
        guardrail_id="sub-1",
        guardrail_name="team-guard",
        status="pending_review",
        team_id="team-other",
        litellm_params={},
        guardrail_info={},
        submitted_at=None,
        reviewed_at=None,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    mock_get_user_team_ids = mocker.patch(
        "litellm.proxy.guardrails.guardrail_endpoints._get_user_team_ids",
        AsyncMock(return_value=[]),
    )
    user = UserAPIKeyAuth(user_id="viewer-1", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)

    result = await get_guardrail_submission("sub-1", user)

    assert result.guardrail_id == "sub-1"
    assert result.team_id == "team-other"
    mock_get_user_team_ids.assert_not_called()


@pytest.mark.asyncio
async def test_approve_guardrail_submission_success(mocker):
    """Approve sets status to active and initializes guardrail in memory."""
    mock_prisma = mocker.Mock()
    row = mocker.Mock(
        guardrail_id="approve-me",
        guardrail_name="my-guard",
        status="pending_review",
        litellm_params={
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": "https://g.com",
        },
        guardrail_info={},
    )
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    mock_prisma.db.litellm_guardrailstable.update = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    mock_handler = mocker.Mock()
    mock_handler.initialize_guardrail = mocker.Mock()
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_handler,
    )
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    result = await approve_guardrail_submission("approve-me", user)

    assert result["status"] == "active"
    assert result["guardrail_id"] == "approve-me"
    mock_prisma.db.litellm_guardrailstable.update.assert_called_once()
    call_data = mock_prisma.db.litellm_guardrailstable.update.call_args[1]["data"]
    assert call_data["status"] == "active"


@pytest.mark.asyncio
async def test_approve_guardrail_submission_not_pending(mocker):
    """Approve returns 400 when status is not pending_review."""
    mock_prisma = mocker.Mock()
    row = mocker.Mock(guardrail_id="x", guardrail_name="y", status="active")
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    with pytest.raises(HTTPException) as exc_info:
        await approve_guardrail_submission("x", user)
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_reject_guardrail_submission_success(mocker):
    """Reject sets status to rejected."""
    mock_prisma = mocker.Mock()
    row = mocker.Mock(guardrail_id="rej-1", guardrail_name="r", status="pending_review")
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    mock_prisma.db.litellm_guardrailstable.update = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    result = await reject_guardrail_submission("rej-1", user)

    assert result["status"] == "rejected"
    mock_prisma.db.litellm_guardrailstable.update.assert_called_once()
    call_data = mock_prisma.db.litellm_guardrailstable.update.call_args[1]["data"]
    assert call_data["status"] == "rejected"


@pytest.mark.asyncio
async def test_reject_guardrail_submission_not_pending(mocker):
    """Reject returns 400 when status is not pending_review (e.g. already active)."""
    mock_prisma = mocker.Mock()
    row = mocker.Mock(guardrail_id="already-active", guardrail_name="g", status="active")
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    with pytest.raises(HTTPException) as exc_info:
        await reject_guardrail_submission("already-active", user)
    assert exc_info.value.status_code == 400
    assert "not pending review" in exc_info.value.detail.lower()


# --- Tests for review fixes ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api_base,expected_detail",
    [
        ("file:///etc/passwd", "http or https scheme"),
        ("ftp://internal.host/data", "http or https scheme"),
        ("javascript:alert(1)", "http or https scheme"),
        ("://missing-scheme", "http or https scheme"),
        ("https://", "valid hostname"),
    ],
    ids=[
        "file_scheme",
        "ftp_scheme",
        "javascript_scheme",
        "no_scheme",
        "no_hostname",
    ],
)
async def test_register_guardrail_rejects_bad_api_base(mocker, api_base, expected_detail):
    """Register returns 400 when api_base has invalid scheme or missing hostname."""
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())
    req = RegisterGuardrailRequest(
        guardrail_name="bad-url-guard",
        litellm_params={
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": api_base,
        },
    )
    user = UserAPIKeyAuth(user_id="u1", user_email="a@b.com", team_id="team-1")

    with pytest.raises(HTTPException) as exc_info:
        await register_guardrail(req, user)
    assert exc_info.value.status_code == 400
    assert expected_detail in exc_info.value.detail


@pytest.mark.asyncio
async def test_register_guardrail_accepts_valid_https_url(mocker):
    """Register accepts valid https api_base URLs."""
    mock_prisma = mocker.Mock()
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=None)
    created_row = mocker.Mock(
        guardrail_id="valid-url-123",
        guardrail_name="valid-guard",
        status="pending_review",
        submitted_at=datetime.now(),
    )
    mock_prisma.db.litellm_guardrailstable.create = AsyncMock(return_value=created_row)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    req = RegisterGuardrailRequest(
        guardrail_name="valid-guard",
        litellm_params={
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": "https://guardrails.example.com/v1/check",
        },
    )
    user = UserAPIKeyAuth(user_id="u1", user_email="a@b.com", team_id="team-1")

    result = await register_guardrail(req, user)
    assert result.guardrail_id == "valid-url-123"
    assert result.status == "pending_review"


@pytest.mark.asyncio
async def test_approve_guardrail_init_failure_returns_warning(mocker):
    """Approve returns a warning field when in-memory initialization fails."""
    mock_prisma = mocker.Mock()
    row = mocker.Mock(
        guardrail_id="warn-me",
        guardrail_name="fragile-guard",
        status="pending_review",
        litellm_params={
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": "https://g.com",
        },
        guardrail_info={},
    )
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    mock_prisma.db.litellm_guardrailstable.update = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    mock_handler = mocker.Mock()
    mock_handler.initialize_guardrail = mocker.Mock(side_effect=Exception("missing dependency"))
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_handler,
    )
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    result = await approve_guardrail_submission("warn-me", user)

    assert result["status"] == "active"
    assert "warning" in result
    assert "failed to initialize" in result["warning"].lower()
    assert "missing dependency" in result["warning"]


@pytest.mark.asyncio
async def test_approve_guardrail_no_warning_on_success(mocker):
    """Approve does NOT include a warning field when init succeeds."""
    mock_prisma = mocker.Mock()
    row = mocker.Mock(
        guardrail_id="ok-guard",
        guardrail_name="good-guard",
        status="pending_review",
        litellm_params={
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": "https://g.com",
        },
        guardrail_info={},
    )
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    mock_prisma.db.litellm_guardrailstable.update = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    mock_handler = mocker.Mock()
    mock_handler.initialize_guardrail = mocker.Mock()  # no exception
    mocker.patch(
        "litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER",
        mock_handler,
    )
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    result = await approve_guardrail_submission("ok-guard", user)

    assert result["status"] == "active"
    assert "warning" not in result


@pytest.mark.asyncio
async def test_list_submissions_single_db_query(mocker):
    """List submissions makes exactly one find_many call (no redundant query)."""
    mock_prisma = mocker.Mock()
    find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_guardrailstable.find_many = find_many
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    await list_guardrail_submissions(user_api_key_dict=user)

    assert find_many.call_count == 1


@pytest.mark.asyncio
async def test_list_submissions_summary_counts_unaffected_by_filters(mocker):
    """Summary counts reflect all team guardrails regardless of status filter."""
    mock_prisma = mocker.Mock()
    pending_row = mocker.Mock(
        guardrail_id="p1",
        guardrail_name="p",
        status="pending_review",
        team_id="t1",
        litellm_params={},
        guardrail_info={},
        submitted_at=None,
        reviewed_at=None,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    active_row = mocker.Mock(
        guardrail_id="a1",
        guardrail_name="a",
        status="active",
        team_id="t1",
        litellm_params={},
        guardrail_info={},
        submitted_at=None,
        reviewed_at=None,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    all_rows = [pending_row, active_row]
    mock_prisma.db.litellm_guardrailstable.find_many = AsyncMock(return_value=all_rows)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    # Filter to only pending, but summary should still show both
    result = await list_guardrail_submissions(status="pending_review", user_api_key_dict=user)

    assert len(result.submissions) == 1  # filtered
    assert result.summary.total == 2  # unfiltered
    assert result.summary.pending_review == 1
    assert result.summary.active == 1


@pytest.mark.asyncio
async def test_get_guardrail_ui_settings_returns_per_provider_supported_modes():
    """
    Regression test for LIT-4226. The Admin UI used to render `pre_mcp_call` as a
    selectable mode for every guardrail because the settings endpoint returned a
    single global `supported_modes` list. The proxy then rejected the save because
    Content Filter and Tool Permission do not accept `pre_mcp_call`. The endpoint
    must now return per-provider modes so the UI can filter its dropdown.
    """
    result = await get_guardrail_ui_settings()

    modes_by_provider = result.supported_modes_by_provider

    # Content Filter now supports pre_mcp_call (LIT-4226 feature half) but not
    # during_mcp_call; Tool Permission still supports neither, and the settings
    # endpoint must reflect both so the UI shows exactly the savable modes.
    assert "pre_mcp_call" in modes_by_provider["litellm_content_filter"]
    assert "during_mcp_call" not in modes_by_provider["litellm_content_filter"]
    assert modes_by_provider["tool_permission"] == ["pre_call", "post_call"]

    # MCP-capable guardrails must still advertise the MCP hooks so users who
    # picked one of them can actually configure pre_mcp_call / during_mcp_call.
    for provider in ("bedrock", "panw_prisma_airs", "cisco_ai_defense", "custom_code", "pillar"):
        assert "pre_mcp_call" in modes_by_provider[provider], provider
        assert "during_mcp_call" in modes_by_provider[provider], provider

    # The union list stays exhaustive for legacy clients that ignore the
    # per-provider map; it must cover every declared GuardrailEventHooks value.
    from litellm.types.guardrails import GuardrailEventHooks

    assert set(result.supported_modes) == {m.value for m in GuardrailEventHooks}


@pytest.mark.asyncio
async def test_ui_settings_map_matches_runtime_supported_event_hooks():
    """
    Regression guard against the two-copy-of-the-list drift risk. The map the
    UI reads must agree with what CustomGuardrail._validate_event_hook accepts
    at save time, otherwise the bug in LIT-4226 comes back one classname at a
    time as future guardrails drift.
    """
    from litellm.proxy.guardrails.guardrail_registry import guardrail_class_registry

    result = await get_guardrail_ui_settings()
    expected_without_directional_scope = {
        provider
        for provider, guardrail_class in guardrail_class_registry.items()
        if not guardrail_class.supports_logging_only_scope()
    }
    assert set(result.providers_without_directional_logging_only_scope) == expected_without_directional_scope
    assert "xecguard" in result.providers_without_directional_logging_only_scope

    for provider, guardrail_class in guardrail_class_registry.items():
        declared = guardrail_class.get_supported_event_hooks()
        if declared is None:
            assert provider not in result.supported_modes_by_provider, (
                f"{provider} returned None from classmethod but appears in map"
            )
            continue

        assert provider in result.supported_modes_by_provider, provider
        offered = result.supported_modes_by_provider[provider]
        assert offered[: len(declared)] == [hook.value for hook in declared], provider
        assert set(offered) - {hook.value for hook in declared} <= {"logging_only"}, provider
        assert offered.count("logging_only") == (
            1 if guardrail_class.accepts_logging_only_mode() or GuardrailEventHooks.logging_only in declared else 0
        ), provider


@pytest.mark.asyncio
async def test_ui_settings_offer_logging_only_where_the_generic_scan_runs():
    modes_by_provider = (await get_guardrail_ui_settings()).supported_modes_by_provider

    assert modes_by_provider["litellm_content_filter"] == [
        *(hook.value for hook in ContentFilterGuardrail.get_supported_event_hooks()),
        "logging_only",
    ]
    assert modes_by_provider["akto"].count("logging_only") == 1
    assert modes_by_provider["azure/prompt_shield"] == [
        hook.value for hook in AzureContentSafetyPromptShieldGuardrail.get_supported_event_hooks()
    ]
    with pytest.raises(ValueError, match="not in the supported event hooks"):
        AzureContentSafetyPromptShieldGuardrail(
            guardrail_name="native-logging-only",
            api_key="k",
            api_base="https://example.invalid",
            event_hook="logging_only",
        )
    assert (
        ContentFilterGuardrail(guardrail_name="cf-logging-only", event_hook="logging_only").event_hook == "logging_only"
    )


def test_content_filter_runtime_rejects_unsupported_mcp_hook():
    """
    Locks the runtime side of the LIT-4226 contract: the ContentFilterGuardrail
    validator must reject a hook missing from its supported list at
    construction. pre_mcp_call is supported since the LIT-4226 feature half, so
    during_mcp_call is the unsupported example now. If someone widens the
    UI classmethod but forgets to widen the runtime supported_event_hooks (or
    vice versa), the two-lists-must-agree test above catches the drift and this
    test catches the specific bug the ticket reported.
    """
    from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import (
        ContentFilterGuardrail,
    )
    from litellm.types.guardrails import GuardrailEventHooks

    with pytest.raises(ValueError, match="not in the supported event hooks"):
        ContentFilterGuardrail(
            guardrail_name="lit4226-runtime-check",
            event_hook=GuardrailEventHooks.during_mcp_call,
        )


def test_model_armor_runtime_supported_event_hooks_match_classmethod():
    """
    Regression for the drift Round 2 caught: the ModelArmorGuardrail classmethod
    declared its supported hooks for the UI, but __init__ did not seed the
    runtime instance's `supported_event_hooks` from that classmethod, so the
    runtime validator accepted any hook (including nonsense like logging_only)
    while the UI hid them. Ensures the two sides agree at instantiation time.
    """
    from litellm.proxy.guardrails.guardrail_hooks.model_armor.model_armor import (
        ModelArmorGuardrail,
    )

    instance = ModelArmorGuardrail(
        guardrail_name="lit4226-model-armor-drift",
        template_id="t",
        project_id="p",
    )
    assert instance.supported_event_hooks == ModelArmorGuardrail.get_supported_event_hooks()


def test_strict_guardrail_modes_flag_controls_raise_vs_warn(monkeypatch, caplog):
    """
    Escape hatch for the boot-time behavior change. Deployments upgrading from
    a build where a guardrail previously silently no-op'd on an unsupported
    mode should be able to set LITELLM_STRICT_GUARDRAIL_MODES=false and boot
    with a warning instead of a hard failure while they fix their config.
    """
    import logging

    from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import (
        ContentFilterGuardrail,
    )
    from litellm.types.guardrails import GuardrailEventHooks

    monkeypatch.delenv("LITELLM_STRICT_GUARDRAIL_MODES", raising=False)
    with pytest.raises(ValueError, match="not in the supported event hooks"):
        ContentFilterGuardrail(
            guardrail_name="lit4226-strict-default",
            event_hook=GuardrailEventHooks.during_mcp_call,
        )

    monkeypatch.setenv("LITELLM_STRICT_GUARDRAIL_MODES", "false")
    with caplog.at_level(logging.WARNING):
        instance = ContentFilterGuardrail(
            guardrail_name="lit4226-strict-off",
            event_hook=GuardrailEventHooks.during_mcp_call,
        )
    assert instance is not None
    assert any("not in the supported event hooks" in rec.message for rec in caplog.records)


def test_field_type_inference_handles_pep604_unions():
    from litellm.proxy.guardrails.guardrail_endpoints import (
        _get_field_type_from_annotation,
        _unwrap_optional_type,
    )

    assert _get_field_type_from_annotation(Optional[int]) == "number"
    assert _get_field_type_from_annotation(int | None) == "number"
    assert _get_field_type_from_annotation(list[str] | None) == "array"
    assert _get_field_type_from_annotation(bool | None) == "boolean"
    assert _unwrap_optional_type(str | None) is str


@pytest.mark.asyncio
@pytest.mark.timeout(20)
async def test_test_custom_code_endpoint_returns_a_timeout_for_an_infinite_loop():
    """The endpoint used to join the worker thread after its timeout fired, so an infinite
    loop hung the request forever."""
    request = TestCustomCodeGuardrailRequest(
        custom_code="def apply_guardrail(inputs, request_data, input_type):\n    n = 0\n    while True:\n        n += 1\n",
        test_input={"texts": ["x"]},
    )
    started = time.monotonic()

    response = await run_custom_code_test_endpoint(request=request, user_api_key_dict=MOCK_ADMIN_USER)

    assert response.success is False
    assert response.error_type == "execution"
    assert response.error is not None
    assert response.error.startswith("Execution timeout: code took longer than 5 seconds")
    assert time.monotonic() - started < 8.0


@pytest.mark.asyncio
@pytest.mark.timeout(20)
async def test_test_custom_code_endpoint_reports_a_module_level_infinite_loop_as_a_timeout():
    """Module-level code that outran the load deadline was reported as a compile failure, as if the
    source were invalid."""
    request = TestCustomCodeGuardrailRequest(
        custom_code=(
            "n = 0\nwhile True:\n    n += 1\n\n"
            "def apply_guardrail(inputs, request_data, input_type):\n    return allow()\n"
        ),
        test_input={"texts": ["x"]},
    )
    started = time.monotonic()

    response = await run_custom_code_test_endpoint(request=request, user_api_key_dict=MOCK_ADMIN_USER)

    assert response.success is False
    assert response.error_type == "execution"
    assert response.error is not None
    assert response.error.startswith("Execution timeout: code took longer than 5 seconds")
    assert time.monotonic() - started < 8.0


@pytest.mark.asyncio
async def test_test_custom_code_endpoint_awaits_an_async_guardrail():
    request = TestCustomCodeGuardrailRequest(
        custom_code=(
            'async def apply_guardrail(inputs, request_data, input_type):\n    return block("async said no")\n'
        ),
        test_input={"texts": ["x"]},
    )

    response = await run_custom_code_test_endpoint(request=request, user_api_key_dict=MOCK_ADMIN_USER)

    assert response.success is True
    assert response.result is not None
    assert response.result["action"] == "block"
    assert response.result["reason"] == "async said no"


@pytest.mark.asyncio
async def test_test_custom_code_endpoint_returns_a_sync_guardrails_result():
    request = TestCustomCodeGuardrailRequest(
        custom_code='def apply_guardrail(inputs, request_data, input_type):\n    return block("sync said no")\n',
        test_input={"texts": ["x"]},
    )

    response = await run_custom_code_test_endpoint(request=request, user_api_key_dict=MOCK_ADMIN_USER)

    assert response.success is True
    assert response.result is not None
    assert response.result["action"] == "block"
    assert response.result["reason"] == "sync said no"


@pytest.mark.asyncio
async def test_add_guardrail_rolls_back_a_custom_code_guardrail_that_fails_to_compile(mocker, mock_guardrail_registry):
    stored = {
        "guardrail_id": "custom-code-broken",
        "guardrail_name": "custom-code-broken",
        "litellm_params": {"guardrail": "custom_code", "mode": "pre_call", "custom_code": "x = 1\n"},
        "guardrail_info": {},
    }
    mock_guardrail_registry.add_guardrail_to_db = AsyncMock(return_value=stored)
    mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_guardrail_registry)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())
    delete_row = mocker.patch("litellm.proxy.guardrails.guardrail_endpoints._delete_guardrail_row", AsyncMock())

    with pytest.raises(HTTPException) as exc_info:
        await create_guardrail(CreateGuardrailRequest(guardrail=stored), user_api_key_dict=MOCK_ADMIN_USER)

    assert exc_info.value.status_code == 400
    assert "apply_guardrail" in exc_info.value.detail
    delete_row.assert_awaited_once_with(mocker.ANY, where={"guardrail_id": "custom-code-broken"})


@pytest.mark.asyncio
async def test_add_guardrail_rolls_back_a_content_filter_with_an_uncompilable_regex(mocker: MockerFixture) -> None:
    table: Final = Mock()
    table.create = AsyncMock(return_value=Mock(guardrail_id="content-filter-bad-regex"))
    table.delete = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", Mock(db=Mock(litellm_guardrailstable=table)))
    guardrail: Final = Guardrail(
        guardrail_name="content-filter-bad-regex",
        litellm_params=LitellmParams(
            guardrail="litellm_content_filter",
            mode="pre_call",
            patterns=[{"pattern_type": "regex", "pattern": "([a-z", "name": "bad", "action": "MASK"}],
        ),
    )

    with pytest.raises(HTTPException) as exc_info:
        await create_guardrail(CreateGuardrailRequest(guardrail=guardrail), user_api_key_dict=MOCK_ADMIN_USER)

    assert exc_info.value.status_code == 400
    assert "'bad'" in exc_info.value.detail
    table.delete.assert_awaited_once_with(where={"guardrail_id": "content-filter-bad-regex"})


@pytest.mark.asyncio
async def test_test_custom_code_endpoint_reports_a_system_exit_as_an_execution_error():
    request = TestCustomCodeGuardrailRequest(
        custom_code="def apply_guardrail(inputs, request_data, input_type):\n    raise SystemExit('bye')\n",
        test_input={"texts": ["x"]},
    )
    started = time.monotonic()

    response = await run_custom_code_test_endpoint(request=request, user_api_key_dict=MOCK_ADMIN_USER)

    assert response.success is False
    assert response.error == "Execution error: SystemExit: bye"
    assert response.error_type == "execution"
    assert time.monotonic() - started < 2.0


@pytest.mark.asyncio
async def test_team_guardrail_api_key_is_encrypted_at_rest_and_decrypted_on_review(mocker, monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-guardrail-test")
    mock_prisma = mocker.Mock()
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=None)
    mock_prisma.db.litellm_guardrailstable.create = AsyncMock(
        return_value=mocker.Mock(
            guardrail_id="reg-enc",
            guardrail_name="team-enc",
            status="pending_review",
            submitted_at=datetime.now(),
        )
    )
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    request = RegisterGuardrailRequest(
        guardrail_name="team-enc",
        litellm_params={
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": "https://guardrails.example.com/validate",
            "api_key": "team-vendor-secret-1234",
        },
    )
    await register_guardrail(request, UserAPIKeyAuth(user_id="u1", team_id="team-1"))

    stored_params = json.loads(mock_prisma.db.litellm_guardrailstable.create.call_args[1]["data"]["litellm_params"])
    assert stored_params["api_key"].startswith("litellm_enc::")
    assert "team-vendor-secret-1234" not in json.dumps(stored_params)

    row = mocker.Mock(
        guardrail_id="reg-enc",
        guardrail_name="team-enc",
        status="pending_review",
        team_id="team-1",
        litellm_params=stored_params,
        guardrail_info={},
        submitted_at=None,
        reviewed_at=None,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    mock_prisma.db.litellm_guardrailstable.update = AsyncMock()
    admin = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    submission = await get_guardrail_submission("reg-enc", admin)
    assert submission.litellm_params["api_key"] == "te****34"

    mock_handler = mocker.Mock()
    mocker.patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", mock_handler)
    await approve_guardrail_submission("reg-enc", admin)
    loaded = mock_handler.initialize_guardrail.call_args.kwargs["guardrail"]
    assert loaded["litellm_params"]["api_key"] == "team-vendor-secret-1234"


@pytest.mark.asyncio
async def test_approve_guardrail_submission_rejects_params_that_do_not_decrypt(mocker, monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-worker-key")
    stored_params = encrypt_guardrail_litellm_params(
        {"guardrail": "generic_guardrail_api", "mode": "pre_call", "api_key": "team-vendor-secret-1234"},
        new_encryption_key="sk-rotated-key-the-worker-lacks",
    )
    row = mocker.Mock(
        guardrail_id="reg-rotated",
        guardrail_name="team-rotated",
        status="pending_review",
        team_id="team-1",
        litellm_params=stored_params,
        guardrail_info={},
    )
    mock_prisma = mocker.Mock()
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    mock_prisma.db.litellm_guardrailstable.update = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    mock_handler = mocker.Mock()
    mocker.patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", mock_handler)

    with pytest.raises(HTTPException) as exc_info:
        await approve_guardrail_submission("reg-rotated", MOCK_ADMIN_USER)

    assert exc_info.value.status_code == 409
    mock_prisma.db.litellm_guardrailstable.update.assert_not_called()
    mock_handler.initialize_guardrail.assert_not_called()


@pytest.mark.asyncio
async def test_get_category_yaml_returns_bundled_category_and_its_file_type():
    result = await get_category_yaml("harmful_self_harm", roots=DATA_ROOTS)
    assert result["category_name"] == "harmful_self_harm"
    assert result["file_type"] == "yaml"
    assert yaml.safe_load(result["yaml_content"])["category_name"] == "harmful_self_harm"


@pytest.mark.asyncio
async def test_get_category_yaml_reports_json_file_type():
    result = await get_category_yaml("harm_toxic_abuse", roots=DATA_ROOTS)
    assert result["file_type"] == "json"
    json.loads(result["yaml_content"])


@pytest.mark.asyncio
async def test_get_category_yaml_rejects_traversal_with_400():
    with pytest.raises(HTTPException) as exc:
        await get_category_yaml("../../etc/passwd", roots=DATA_ROOTS)
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_get_category_yaml_unknown_category_is_404():
    with pytest.raises(HTTPException) as exc:
        await get_category_yaml("no_such_category_anywhere", roots=DATA_ROOTS)
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_get_category_yaml_refuses_a_symlink_pointing_outside_the_category_folders(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("db_password: hunter2\n")
    categories = tmp_path / "legacy" / "categories"
    categories.mkdir(parents=True)
    (categories / "escape.yaml").symlink_to(secret)

    with pytest.raises(HTTPException) as exc:
        await get_category_yaml("escape", roots=(*DATA_ROOTS, str(tmp_path / "legacy")))
    assert exc.value.status_code == 400
    assert "hunter2" not in str(exc.value.detail)


@pytest.mark.asyncio
async def test_get_category_yaml_serves_a_symlink_that_stays_inside_a_category_folder(tmp_path):
    categories = tmp_path / "legacy" / "categories"
    categories.mkdir(parents=True)
    (categories / "real.yaml").write_text('category_name: "real"\nkeywords: []\n')
    (categories / "alias.yaml").symlink_to(categories / "real.yaml")

    result = await get_category_yaml("alias", roots=(*DATA_ROOTS, str(tmp_path / "legacy")))
    assert result["file_type"] == "yaml"
    assert yaml.safe_load(result["yaml_content"])["category_name"] == "real"


_ENCRYPTED_MARKER_VALUE = "litellm_enc::opaque-value"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_params",
    [
        {"description": _ENCRYPTED_MARKER_VALUE},
        {"api_key": _ENCRYPTED_MARKER_VALUE},
        {"extra_headers": {"x-team": "a", "x-secret": _ENCRYPTED_MARKER_VALUE}},
        {"extra_headers": ["plain", _ENCRYPTED_MARKER_VALUE]},
    ],
    ids=["top_level_description", "top_level_api_key", "nested_object", "array_second_element"],
)
async def test_register_guardrail_rejects_encrypted_marker_values(mocker, extra_params):
    mock_prisma = mocker.Mock()
    mock_prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=None)
    mock_prisma.db.litellm_guardrailstable.create = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    req = RegisterGuardrailRequest(
        guardrail_name="marker-guard",
        litellm_params={
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": "https://guardrails.example.com/validate",
            **extra_params,
        },
    )
    user = UserAPIKeyAuth(user_id="u1", user_email="a@b.com", team_id="team-1")

    with pytest.raises(HTTPException) as exc_info:
        await register_guardrail(req, user)

    assert exc_info.value.status_code == 400
    assert "litellm_enc::" in exc_info.value.detail
    mock_prisma.db.litellm_guardrailstable.create.assert_not_called()


def _guardrail_with_encrypted_api_key() -> Guardrail:
    return Guardrail(
        guardrail_name="marker-guard",
        litellm_params=LitellmParams(
            guardrail="generic_guardrail_api",
            mode="pre_call",
            api_base="https://guardrails.example.com/validate",
            api_key=_ENCRYPTED_MARKER_VALUE,
        ),
    )


@pytest.mark.asyncio
async def test_create_guardrail_rejects_encrypted_marker_values(mocker, mock_guardrail_registry):
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())  # test-quality-ok: endpoint has no DI seam
    mocker.patch(  # test-quality-ok: endpoint has no DI seam
        "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_guardrail_registry
    )

    with pytest.raises(HTTPException) as exc_info:
        await create_guardrail(
            CreateGuardrailRequest(guardrail=_guardrail_with_encrypted_api_key()),
            user_api_key_dict=MOCK_ADMIN_USER,
        )

    assert exc_info.value.status_code == 400
    mock_guardrail_registry.add_guardrail_to_db.assert_not_called()


@pytest.mark.asyncio
async def test_update_guardrail_rejects_encrypted_marker_values(mocker, mock_guardrail_registry):
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())  # test-quality-ok: endpoint has no DI seam
    mocker.patch(  # test-quality-ok: endpoint has no DI seam
        "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_guardrail_registry
    )

    with pytest.raises(HTTPException) as exc_info:
        await update_guardrail(
            "test-guardrail-id",
            UpdateGuardrailRequest(guardrail=_guardrail_with_encrypted_api_key()),
            user_api_key_dict=MOCK_ADMIN_USER,
        )

    assert exc_info.value.status_code == 400
    mock_guardrail_registry.update_guardrail_in_db.assert_not_called()


@pytest.mark.asyncio
async def test_patch_guardrail_rejects_encrypted_marker_values(mocker, mock_guardrail_registry):
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())  # test-quality-ok: endpoint has no DI seam
    mocker.patch(  # test-quality-ok: endpoint has no DI seam
        "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", mock_guardrail_registry
    )
    request = PatchGuardrailRequest(litellm_params=BaseLitellmParams(api_key=_ENCRYPTED_MARKER_VALUE))

    with pytest.raises(HTTPException) as exc_info:
        await patch_guardrail("test-guardrail-id", request, user_api_key_dict=MOCK_ADMIN_USER)

    assert exc_info.value.status_code == 400
    mock_guardrail_registry.update_guardrail_in_db.assert_not_called()


@pytest.mark.asyncio
async def test_guardrail_success_delivers_sync_callback_once_with_overlapping_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from unittest.mock import Mock

    import litellm
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.litellm_core_utils import litellm_logging, thread_pool_executor
    from litellm.proxy.guardrails.guardrail_endpoints import _emit_guardrail_success_logs
    from litellm.proxy.guardrails.response_handlers import StandardGuardrailResponseHandler
    from litellm.types.guardrails import ApplyGuardrailResponse

    class OverlappingHook(CustomLogger):
        barrier: Barrier

        def logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            self.barrier.wait(timeout=5)
            return kwargs, result

    hook: Final = OverlappingHook()
    callback: Final = Mock()
    queued_executor: Final = Mock()
    proxy_logging: Final = Mock(post_call_success_hook=AsyncMock(return_value=None))

    def sync_callback(kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object) -> None:
        callback(response_obj)

    monkeypatch.setattr(litellm, "success_callback", [hook, sync_callback])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm_logging, "customLogger", CustomLogger())
    monkeypatch.setattr(litellm_logging, "executor", queued_executor)
    monkeypatch.setattr(thread_pool_executor, "executor", queued_executor)
    start: Final = datetime(2026, 1, 1)
    logging_obj: Final = litellm_logging.Logging(
        model="guardrail",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=start,
        litellm_call_id="guardrail-success",
        function_id="guardrail-success",
    )
    logging_obj.update_environment_variables(litellm_params={"metadata": {}}, optional_params={})
    response: Final = ApplyGuardrailResponse(response_text="masked")

    returned: Final = await _emit_guardrail_success_logs(
        StandardGuardrailResponseHandler(), proxy_logging, logging_obj, {}, UserAPIKeyAuth(), response, start
    )
    submissions: Final = tuple(queued_executor.submit.call_args_list)
    assert submissions
    hook.barrier = Barrier(len(submissions))
    with ThreadPoolExecutor(max_workers=len(submissions)) as pool:
        futures: Final = tuple(pool.submit(call.args[0], *call.args[1:], **call.kwargs) for call in submissions)
        for future in futures:
            future.result(timeout=10)

    assert returned is response
    callback.assert_called_once()
    assert callback.call_args.args[0] == {"response": {"response_text": "masked"}}


_GUARDRAIL_RECORDS: Final = "standard_logging_guardrail_information"
_PNG_BASE64: Final = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
_PNG: Final = f"data:image/png;base64,{_PNG_BASE64}"
_BEDROCK_TEXT_ALLOWED: Final = {"action": "NONE", "outputs": [], "assessments": []}
_BEDROCK_IMAGE_ALLOWED: Final = {**_BEDROCK_TEXT_ALLOWED, "guardrailCoverage": {"images": {"guarded": 1, "total": 1}}}
_BEDROCK_BLOCKED: Final = {
    "action": "GUARDRAIL_INTERVENED",
    "outputs": [{"text": "blocked"}],
    "assessments": [{"contentPolicy": {"filters": [{"type": "VIOLENCE", "confidence": "HIGH", "action": "BLOCKED"}]}}],
}


class _BedrockGuardrailCall(NamedTuple):
    response: httpx.Response
    bedrock_payloads: Sequence[Mapping[str, object]]
    logged: Mapping[str, object]
    failure_hook_request: Mapping[str, object]
    spend_rows: Sequence[Mapping[str, object]]


class _CapturingLogger(CustomLogger):
    def __init__(self, message_logging: bool = True, legacy_message_logging: bool = True) -> None:
        super().__init__(turn_off_message_logging=not message_logging, message_logging=legacy_message_logging)
        self.logged: Final[list[Mapping[str, object]]] = []
        self.failure_hook_requests: Final[list[Mapping[str, object]]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged.append(kwargs["standard_logging_object"])

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged.append(kwargs["standard_logging_object"])

    async def async_post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.failure_hook_requests.append(request_data)


def _bedrock_guard(handler: AsyncHTTPHandler, latest_user_message_only: bool = False) -> CustomGuardrail:
    return BedrockGuardrail(
        guardrail_name="bedrock-guard",
        guardrailIdentifier="gr-1",
        guardrailVersion="1",
        aws_region_name="us-east-1",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        async_handler=handler,
        experimental_use_latest_role_message_only=latest_user_message_only,
        event_hook=GuardrailEventHooks.pre_call,
    )


def _bedrock_guard_answering_blocks(handler: AsyncHTTPHandler) -> CustomGuardrail:
    return BedrockGuardrail(
        guardrail_name="bedrock-guard",
        guardrailIdentifier="gr-1",
        guardrailVersion="1",
        aws_region_name="us-east-1",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        async_handler=handler,
        disable_exception_on_block=True,
        event_hook=GuardrailEventHooks.pre_call,
    )


def _another_provider_guard(handler: AsyncHTTPHandler) -> CustomGuardrail:
    return CustomGuardrail(guardrail_name="bedrock-guard", event_hook=GuardrailEventHooks.pre_call)


async def _apply_bedrock_guardrail_over_http(
    mocker: MockerFixture,
    bedrock_answers: Sequence[Mapping[str, object]],
    body: Mapping[str, object],
    guardrail: Callable[[AsyncHTTPHandler], CustomGuardrail] = _bedrock_guard,
    capture_logger: Callable[[], _CapturingLogger] = _CapturingLogger,
    headers: Mapping[str, str] = MappingProxyType({}),
    other_loggers: Sequence[CustomLogger] = (),
) -> _BedrockGuardrailCall:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.guardrails.guardrail_endpoints import router
    from litellm.proxy.proxy_server import ProxyConfig, openai_exception_handler
    from litellm.proxy.utils import ProxyLogging

    sent: Final[list[httpx.Request]] = []

    def bedrock(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=bedrock_answers[len(sent) - 1])

    capture: Final = capture_logger()
    spend_writer: Final = create_autospec(DBSpendUpdateWriter, instance=True)
    mocker.patch.object(
        litellm,
        "callbacks",
        [
            guardrail(AsyncHTTPHandler(transport=httpx.MockTransport(bedrock))),
            *other_loggers,
            capture,
            ProxyDBLogger(spend_writer=lambda: spend_writer),
        ],
    )
    mocker.patch.object(litellm, "_async_success_callback", [])
    mocker.patch.object(litellm, "_async_failure_callback", [])
    mocker.patch.object(litellm, "success_callback", [])
    mocker.patch.object(litellm, "failure_callback", [])
    mocker.patch("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    mocker.patch("litellm.proxy.proxy_server.general_settings", {})
    mocker.patch("litellm.proxy.proxy_server.proxy_config", ProxyConfig())
    mocker.patch("litellm.litellm_core_utils.thread_pool_executor.executor")

    app: Final = FastAPI()
    app.include_router(router)
    app.add_exception_handler(ProxyException, openai_exception_handler)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test_api_key", request_route="/guardrails/apply_guardrail"
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://guardrails.test") as client:
        response: Final = await client.post(
            "/guardrails/apply_guardrail", json={"guardrail_name": "bedrock-guard", **body}, headers=dict(headers)
        )
    assert len(capture.logged) == 1
    return _BedrockGuardrailCall(
        response=response,
        bedrock_payloads=tuple(json.loads(request.content) for request in sent),
        logged=capture.logged[0],
        failure_hook_request=capture.failure_hook_requests[0] if capture.failure_hook_requests else {},
        spend_rows=tuple(call.kwargs for call in spend_writer.update_database.await_args_list),
    )


def _logged_verdicts(call: _BedrockGuardrailCall) -> list[tuple[object, object]]:
    return [(record["guardrail_name"], record["guardrail_status"]) for record in call.logged["guardrail_information"]]


def _scanned_content(call: _BedrockGuardrailCall) -> list[list[str]]:
    return [[next(iter(item)) for item in payload["content"]] for payload in call.bedrock_payloads]


@pytest.mark.asyncio
async def test_apply_guardrail_logs_a_blocked_request_with_the_guardrail_verdict(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(mocker, (_BEDROCK_BLOCKED,), {"text": "hello"})

    assert call.response.status_code == 400
    assert call.logged["status"] == "failure"
    assert _logged_verdicts(call) == [("bedrock-guard", "guardrail_intervened")]
    assert [record["guardrail_status"] for record in call.failure_hook_request["metadata"][_GUARDRAIL_RECORDS]] == [
        "guardrail_intervened"
    ]
    assert [row["kwargs"]["litellm_params"]["metadata"]["status"] for row in call.spend_rows] == ["failure"]
    assert [
        record["guardrail_status"]
        for record in call.spend_rows[0]["kwargs"]["litellm_params"]["metadata"][_GUARDRAIL_RECORDS]
    ] == ["guardrail_intervened"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response_format", "expected_body"),
    [("standard", {"response_text": "blocked"}), ("native", _BEDROCK_BLOCKED)],
)
async def test_apply_guardrail_answers_a_block_with_200_when_exceptions_on_block_are_disabled(
    mocker: MockerFixture, response_format: str, expected_body: Mapping[str, object]
) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker,
        (_BEDROCK_BLOCKED,),
        {"text": "hello", "response_format": response_format},
        guardrail=_bedrock_guard_answering_blocks,
    )

    assert call.response.status_code == 200, call.response.text
    assert call.response.json() == expected_body
    assert _logged_verdicts(call) == [("bedrock-guard", "guardrail_intervened")]


class _ReplyingGuardrail(CustomGuardrail):
    def __init__(self, log_as_failure: bool) -> None:
        super().__init__(guardrail_name="bedrock-guard", event_hook=GuardrailEventHooks.pre_call)
        self.log_as_failure: Final = log_as_failure

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        raise ModifyResponseException(
            message="no explosives",
            model="apply_guardrail",
            request_data=request_data,
            guardrail_name=self.guardrail_name,
            log_as_failure=self.log_as_failure,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", ["standard", "native"])
@pytest.mark.parametrize("log_as_failure", [False, True])
async def test_apply_guardrail_keeps_failing_a_block_from_a_guardrail_that_did_not_disable_exceptions_on_block(
    mocker: MockerFixture, response_format: str, log_as_failure: bool
) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker,
        (),
        {"text": "hello", "response_format": response_format},
        guardrail=lambda handler: _ReplyingGuardrail(log_as_failure),
    )

    assert call.response.status_code == 500, call.response.text
    assert call.response.json()["error"]["message"] == "no explosives"
    assert call.logged["status"] == "failure"
    assert [row["kwargs"]["litellm_params"]["metadata"]["status"] for row in call.spend_rows] == ["failure"]
    assert call.failure_hook_request != {}


@pytest.mark.asyncio
async def test_apply_guardrail_logs_an_allowed_request_with_the_guardrail_verdict(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(mocker, (_BEDROCK_TEXT_ALLOWED,), {"text": "hello"})

    assert call.response.status_code == 200
    assert call.logged["status"] == "success"
    assert _logged_verdicts(call) == [("bedrock-guard", "success")]


@pytest.mark.asyncio
async def test_apply_guardrail_never_logs_a_verdict_the_caller_supplied(mocker: MockerFixture) -> None:
    forged: Final = {"guardrail_name": "forged", "guardrail_status": "success"}

    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker, (_BEDROCK_TEXT_ALLOWED,), {"text": "hello", "metadata": {_GUARDRAIL_RECORDS: [forged]}}
    )

    assert _logged_verdicts(call) == [("bedrock-guard", "success")]


@pytest.mark.asyncio
@pytest.mark.parametrize("bedrock_action", ["ANONYMIZED", "BLOCKED"])
@pytest.mark.parametrize(
    ("capture_logger", "headers"),
    [
        pytest.param(
            partial(_CapturingLogger, message_logging=False),
            MappingProxyType({}),
            id="callback-turns-off-message-logging",
        ),
        pytest.param(
            partial(_CapturingLogger, legacy_message_logging=False),
            MappingProxyType({}),
            id="callback-sets-message-logging-false",
        ),
        pytest.param(
            _CapturingLogger, MappingProxyType({"litellm-enable-message-redaction": "true"}), id="request-header"
        ),
    ],
)
async def test_apply_guardrail_keeps_the_prompt_out_of_the_verdict_a_redacting_callback_receives(
    mocker: MockerFixture,
    bedrock_action: str,
    capture_logger: Callable[[], _CapturingLogger],
    headers: Mapping[str, str],
) -> None:
    answer: Final = {
        "action": "GUARDRAIL_INTERVENED",
        "outputs": [{"text": "please bill my card {CREDIT_DEBIT_CARD_NUMBER}"}],
        "assessments": [
            {
                "sensitiveInformationPolicy": {
                    "piiEntities": [
                        {"type": "CREDIT_DEBIT_CARD_NUMBER", "match": "4111111111111111", "action": bedrock_action}
                    ]
                }
            }
        ],
    }

    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker,
        (answer,),
        {"text": "please bill my card 4111111111111111"},
        capture_logger=capture_logger,
        headers=headers,
    )

    assert [name for name, _ in _logged_verdicts(call)] == ["bedrock-guard"]
    redacted_fields: Final = str(
        {field: call.logged[field] for field in ("messages", "response", "guardrail_information")}
    )
    assert "please bill my card" not in redacted_fields
    assert "4111111111111111" not in redacted_fields


@pytest.mark.asyncio
async def test_one_callback_opting_out_of_message_logging_leaves_the_guardrail_details_to_the_others(
    mocker: MockerFixture,
) -> None:
    answer: Final = {
        "action": "GUARDRAIL_INTERVENED",
        "outputs": [{"text": "please bill my card {CREDIT_DEBIT_CARD_NUMBER}"}],
        "assessments": [
            {
                "sensitiveInformationPolicy": {
                    "piiEntities": [
                        {"type": "CREDIT_DEBIT_CARD_NUMBER", "match": "4111111111111111", "action": "ANONYMIZED"}
                    ]
                }
            }
        ],
    }
    opted_out: Final = _CapturingLogger(legacy_message_logging=False)

    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker, (answer,), {"text": "please bill my card 4111111111111111"}, other_loggers=(opted_out,)
    )

    assert "please bill my card" in str(call.logged["guardrail_information"])
    assert [record["guardrail_name"] for record in opted_out.logged[0]["guardrail_information"]] == ["bedrock-guard"]
    assert "please bill my card" not in str(opted_out.logged[0]["guardrail_information"])


@pytest.mark.asyncio
async def test_apply_guardrail_scans_an_image_sent_without_text(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(mocker, (_BEDROCK_IMAGE_ALLOWED,), {"images": [_PNG]})

    assert call.response.status_code == 200
    assert call.response.json() == {"response_text": ""}
    assert _scanned_content(call) == [["image"]]
    assert _logged_verdicts(call) == [("bedrock-guard", "success")]
    assert _PNG_BASE64 not in json.dumps(call.logged, default=str)
    assert [[part["type"] for part in message["content"]] for message in call.logged["messages"]] == [["image_url"]]
    assert call.logged["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


@pytest.mark.asyncio
async def test_apply_guardrail_scans_an_image_and_its_text_separately(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker, (_BEDROCK_IMAGE_ALLOWED, _BEDROCK_TEXT_ALLOWED), {"text": "hello", "images": [_PNG]}
    )

    assert call.response.json() == {"response_text": "hello"}
    assert _scanned_content(call) == [["image"], ["text"]]
    assert call.logged["messages"][0]["content"][0] == {"type": "text", "text": "hello"}
    assert [part["type"] for part in call.logged["messages"][0]["content"]] == ["text", "image_url"]


@pytest.mark.asyncio
async def test_apply_guardrail_stops_at_a_blocked_image(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker, (_BEDROCK_BLOCKED, _BEDROCK_TEXT_ALLOWED), {"text": "hello", "images": [_PNG]}
    )

    assert call.response.status_code == 400
    assert _scanned_content(call) == [["image"]]
    assert _logged_verdicts(call) == [("bedrock-guard", "guardrail_intervened")]


@pytest.mark.asyncio
async def test_apply_guardrail_stores_the_image_in_the_spend_log_request(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(mocker, (_BEDROCK_BLOCKED,), {"images": [_PNG]})
    mocker.patch("litellm.proxy.proxy_server.general_settings", {"store_prompts_in_spend_logs": True})
    spend_row: Final = call.spend_rows[0]

    stored_request: Final = get_logging_payload(
        kwargs=spend_row["kwargs"],
        response_obj=spend_row["completion_response"],
        start_time=spend_row["start_time"],
        end_time=spend_row["end_time"],
    )["proxy_server_request"]

    assert call.response.status_code == 400
    assert json.loads(stored_request)["images"] == [_PNG]


@pytest.mark.asyncio
async def test_apply_guardrail_keeps_the_image_out_of_the_spend_log_when_message_logging_is_off(
    mocker: MockerFixture,
) -> None:
    mocker.patch.object(litellm, "turn_off_message_logging", True)
    call: Final = await _apply_bedrock_guardrail_over_http(mocker, (_BEDROCK_BLOCKED,), {"images": [_PNG]})
    mocker.patch("litellm.proxy.proxy_server.general_settings", {"store_prompts_in_spend_logs": True})
    spend_row: Final = call.spend_rows[0]

    stored_request: Final = get_logging_payload(
        kwargs=spend_row["kwargs"],
        response_obj=spend_row["completion_response"],
        start_time=spend_row["start_time"],
        end_time=spend_row["end_time"],
    )["proxy_server_request"]

    assert call.response.status_code == 400
    assert _PNG_BASE64[:64] not in stored_request


_ENV_KEY: Final = "os.environ/QA_GUARD_KEY"
_ENV_BASE: Final = "os.environ/QA_GUARD_BASE"
_RESOLVED: Final = ("real-guard-key", "https://guard.example.com/beta/litellm_basic_guardrail_api")
_LITERAL: Final = (_ENV_KEY, f"{_ENV_BASE}/beta/litellm_basic_guardrail_api")
_Flow = Callable[[MockerFixture, InMemoryGuardrailHandler], Awaitable[None]]


def _env_guardrail(team_id: str | None) -> Guardrail:
    params: Final = {
        "guardrail": "generic_guardrail_api",
        "mode": "pre_call",
        "api_base": _ENV_BASE,
        "api_key": _ENV_KEY,
    }
    row: Final = {"guardrail_id": "g-1", "guardrail_name": "g-1", "litellm_params": params, "guardrail_info": {}}
    return cast(Guardrail, row | ({} if team_id is None else {"team_id": team_id}))


def _init(source: str, team_id: str | None) -> _Flow:
    async def flow(mocker: MockerFixture, handler: InMemoryGuardrailHandler) -> None:
        handler.initialize_guardrail(guardrail=_env_guardrail(team_id), source=source)

    return flow


async def _approve(mocker: MockerFixture, handler: InMemoryGuardrailHandler) -> None:
    prisma: Final = mocker.Mock()
    row: Final = mocker.Mock(status="pending_review", **_env_guardrail("team-a"))
    prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=row)
    prisma.db.litellm_guardrailstable.update = AsyncMock()
    mocker.patch("litellm.proxy.proxy_server.prisma_client", prisma)  # test-quality-ok: reused pattern
    await approve_guardrail_submission("g-1", MOCK_ADMIN_USER)


async def _patch(mocker: MockerFixture, handler: InMemoryGuardrailHandler) -> None:
    row: Final = _env_guardrail("team-a")
    registry: Final = mocker.Mock(
        get_guardrail_by_id_from_db=AsyncMock(return_value=row), update_guardrail_in_db=AsyncMock(return_value=row)
    )
    handler.initialize_guardrail(guardrail=row, source="db")
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())  # test-quality-ok: reused pattern
    mocker.patch(  # test-quality-ok: reused pattern
        "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", registry
    )
    await patch_guardrail(
        "g-1", PatchGuardrailRequest(litellm_params={"mode": "post_call"}), user_api_key_dict=MOCK_ADMIN_USER
    )
    assert handler.IN_MEMORY_GUARDRAILS["g-1"]["litellm_params"].mode == "post_call"


async def _put(mocker: MockerFixture, handler: InMemoryGuardrailHandler) -> None:
    row: Final = _env_guardrail("team-a")
    updated: Final = cast(Guardrail, {**row, "litellm_params": {**row["litellm_params"], "mode": "post_call"}})
    registry: Final = mocker.Mock(
        get_guardrail_by_id_from_db=AsyncMock(return_value=row), update_guardrail_in_db=AsyncMock(return_value=updated)
    )
    handler.initialize_guardrail(guardrail=row, source="db")
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())  # test-quality-ok: reused pattern
    mocker.patch(  # test-quality-ok: reused pattern
        "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", registry
    )
    await update_guardrail("g-1", UpdateGuardrailRequest(guardrail=updated), user_api_key_dict=MOCK_ADMIN_USER)
    assert handler.IN_MEMORY_GUARDRAILS["g-1"]["litellm_params"].mode == "post_call"


async def _restore(mocker: MockerFixture, handler: InMemoryGuardrailHandler) -> None:
    row: Final = _env_guardrail("team-a")
    handler.initialize_guardrail(guardrail=row, source="db")
    invalid: Final = cast(Guardrail, {**row, "litellm_params": {**row["litellm_params"], "streaming_sampling_rate": 0}})
    with pytest.raises(ValueError, match="Guardrail initialization failed"):
        handler.reinitialize_guardrail(guardrail=invalid, source="db")


async def _sync(mocker: MockerFixture, handler: InMemoryGuardrailHandler) -> None:
    handler.sync_guardrail_from_db(guardrail=guardrail_from_db_row(_env_guardrail("team-a").items()))


async def _admin_create(mocker: MockerFixture, handler: InMemoryGuardrailHandler) -> None:
    registry: Final = mocker.Mock(
        add_guardrail_to_db=AsyncMock(
            side_effect=lambda guardrail, prisma_client, activated_mounted_class: {**guardrail, "guardrail_id": "g-1"}
        )
    )
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())  # test-quality-ok: reused pattern
    mocker.patch(  # test-quality-ok: reused pattern
        "litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", registry
    )
    await create_guardrail(
        CreateGuardrailRequest(guardrail=_env_guardrail("team-a")), user_api_key_dict=MOCK_ADMIN_USER
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flow", "settings", "expected"),
    [
        (_init("config", None), {}, _RESOLVED),
        (_init("config", "team-a"), {}, _RESOLVED),
        (_init("db", None), {}, _RESOLVED),
        (_init("db", ""), {}, _RESOLVED),
        (_init("db", "team-a"), {}, _LITERAL),
        (_init("db", "team-a"), {"team_guardrails_resolve_os_environ": False}, _LITERAL),
        (_init("db", "team-a"), {"team_guardrails_resolve_os_environ": "true"}, _LITERAL),
        (_init("db", "team-a"), {"team_guardrails_resolve_os_environ": True}, _RESOLVED),
        (_approve, {}, _LITERAL),
        (_approve, {"team_guardrails_resolve_os_environ": True}, _RESOLVED),
        (_patch, {}, _LITERAL),
        (_put, {}, _LITERAL),
        (_put, {"team_guardrails_resolve_os_environ": True}, _RESOLVED),
        (_restore, {}, _LITERAL),
        (_sync, {}, _LITERAL),
        (_admin_create, {}, _RESOLVED),
    ],
    ids=[
        "config",
        "config-with-team-id-key",
        "db-admin",
        "db-empty-team-id",
        "db-team",
        "db-team-setting-false",
        "db-team-setting-string",
        "db-team-setting-true",
        "approve",
        "approve-setting-true",
        "patch",
        "put",
        "put-setting-true",
        "failed-update-restore",
        "sync-from-db-row",
        "admin-create-drops-team-id",
    ],
)
async def test_env_references_resolve_only_for_operator_guardrails_unless_the_setting_is_true(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    flow: _Flow,
    settings: dict[str, object],
    expected: tuple[str, str],
) -> None:
    monkeypatch.setenv("QA_GUARD_KEY", "real-guard-key")
    monkeypatch.setenv("QA_GUARD_BASE", "https://guard.example.com")
    mocker.patch("litellm.proxy.proxy_server.general_settings", settings)
    handler: Final = InMemoryGuardrailHandler()
    mocker.patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", handler)

    await flow(mocker, handler)

    callback: Final = handler.guardrail_id_to_custom_guardrail["g-1"]
    assert (callback.headers.get("x-api-key"), callback.api_base) == expected


@pytest.mark.parametrize(
    ("source", "team_id"),
    [("config", None), ("config", "team-a"), ("db", None), ("db", "")],
    ids=["config", "config-with-team-id-key", "db-admin", "db-empty-team-id"],
)
def test_general_settings_are_read_only_for_database_guardrails_with_a_team(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, source: str, team_id: str | None
) -> None:
    monkeypatch.setenv("QA_GUARD_KEY", "real-guard-key")
    monkeypatch.setenv("QA_GUARD_BASE", "https://guard.example.com")
    mocker.patch.dict(sys.modules, {"litellm.proxy.proxy_server": ModuleType("proxy_server_without_settings")})
    handler: Final = InMemoryGuardrailHandler()

    handler.initialize_guardrail(guardrail=_env_guardrail(team_id), source=source)

    callback: Final = handler.guardrail_id_to_custom_guardrail["g-1"]
    assert (callback.headers.get("x-api-key"), callback.api_base) == _RESOLVED


def test_config_general_settings_requires_a_boolean_for_team_guardrail_env_references() -> None:
    assert ConfigGeneralSettings.model_validate({"team_guardrails_resolve_os_environ": True})
    with pytest.raises(ValidationError):
        ConfigGeneralSettings.model_validate({"team_guardrails_resolve_os_environ": "true"})


@pytest.mark.parametrize("request_model", [CreateGuardrailRequest, UpdateGuardrailRequest])
@pytest.mark.parametrize("team_id", [123, ["team-a"], {"id": "team-a"}, "team-a", None])
def test_guardrail_request_bodies_accept_any_team_id_value(
    request_model: type[CreateGuardrailRequest] | type[UpdateGuardrailRequest], team_id: object
) -> None:
    body: Final = {"guardrail_name": "g", "litellm_params": {"guardrail": "generic_guardrail_api", "mode": "pre_call"}}

    assert request_model(guardrail=cast(Guardrail, body | {"team_id": team_id})).guardrail["guardrail_name"] == "g"


def _request_data(team_id: str | None, *, requested: bool) -> dict[str, object]:
    return {
        "metadata": {} if team_id is None else {"user_api_key_team_id": team_id},
        **({"guardrails": ["g-1"]} if requested else {}),
    }


def _scoped_guardrail(team_id: str | None, *, default_on: bool) -> Guardrail:
    params: Final = {"guardrail": "generic_guardrail_api", "mode": "pre_call", "api_base": _ENV_BASE}
    row: Final = {
        "guardrail_id": "g-1",
        "guardrail_name": "g-1",
        "litellm_params": {**params, "default_on": default_on},
        "guardrail_info": {},
    }
    return cast(Guardrail, row | ({} if team_id is None else {"team_id": team_id}))


@pytest.mark.parametrize(
    ("source", "owner", "default_on", "request_team", "settings", "runs"),
    [
        ("db", "team-a", True, "team-a", {}, True),
        ("db", "team-a", True, "team-b", {}, False),
        ("db", "team-a", True, None, {}, False),
        ("db", "team-a", False, "team-a", {}, True),
        ("db", "team-a", False, "team-b", {}, False),
        ("db", "team-a", False, None, {}, False),
        ("db", None, True, "team-b", {}, True),
        ("db", None, False, "team-b", {}, True),
        ("db", "", True, "team-b", {}, True),
        ("config", None, True, "team-b", {}, True),
        ("config", "team-a", True, "team-b", {}, True),
        ("db", "team-a", True, "team-b", {"team_guardrails_apply_to_all_teams": True}, True),
        ("db", "team-a", False, "team-b", {"team_guardrails_apply_to_all_teams": True}, True),
        ("db", "team-a", True, None, {"team_guardrails_apply_to_all_teams": True}, True),
        ("db", "team-a", True, "team-b", {"team_guardrails_apply_to_all_teams": "true"}, False),
    ],
    ids=[
        "default-on-own-team",
        "default-on-other-team",
        "default-on-key-without-team",
        "requested-own-team",
        "requested-other-team",
        "requested-key-without-team",
        "admin-default-on",
        "admin-requested",
        "empty-team-id-default-on",
        "config-default-on",
        "config-with-team-id-key",
        "setting-true-default-on",
        "setting-true-requested",
        "setting-true-key-without-team",
        "setting-string",
    ],
)
def test_team_guardrail_runs_only_for_the_submitting_team_unless_the_setting_is_true(
    mocker: MockerFixture,
    source: str,
    owner: str | None,
    default_on: bool,
    request_team: str | None,
    settings: dict[str, object],
    runs: bool,
) -> None:
    mocker.patch("litellm.proxy.proxy_server.general_settings", settings)
    handler: Final = InMemoryGuardrailHandler()

    handler.initialize_guardrail(guardrail=_scoped_guardrail(owner, default_on=default_on), source=source)

    callback: Final = handler.guardrail_id_to_custom_guardrail["g-1"]
    data: Final = _request_data(request_team, requested=not default_on)
    assert callback.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call) is runs


@pytest.mark.parametrize(
    ("data_for", "event"),
    [
        (lambda team: {"metadata": {"user_api_key_team_id": team}}, GuardrailEventHooks.pre_call),
        (
            lambda team: {"metadata": {"user_api_key_team_id": team}, "litellm_metadata": {}},
            GuardrailEventHooks.pre_call,
        ),
        (lambda team: {"litellm_metadata": {"user_api_key_team_id": team}}, GuardrailEventHooks.pre_call),
        (
            lambda team: {"litellm_params": {"metadata": {"user_api_key_team_id": team}}},
            GuardrailEventHooks.logging_only,
        ),
        (
            lambda team: {"litellm_params": {"litellm_metadata": {"user_api_key_team_id": team}}},
            GuardrailEventHooks.logging_only,
        ),
    ],
    ids=[
        "metadata",
        "metadata-with-empty-litellm-metadata",
        "litellm-metadata",
        "params-metadata",
        "params-litellm-metadata",
    ],
)
def test_team_guardrail_finds_the_key_team_wherever_the_call_site_stamped_it(
    mocker: MockerFixture,
    data_for: Callable[[str], dict[str, object]],
    event: GuardrailEventHooks,
) -> None:
    mocker.patch("litellm.proxy.proxy_server.general_settings", {})
    handler: Final = InMemoryGuardrailHandler()
    row: Final = _scoped_guardrail("team-a", default_on=True)
    cast(dict[str, dict[str, object]], row)["litellm_params"]["mode"] = [event.value]
    handler.initialize_guardrail(guardrail=row, source="db")

    callback: Final = handler.guardrail_id_to_custom_guardrail["g-1"]

    assert callback.should_run_guardrail(data=data_for("team-a"), event_type=event) is True
    assert callback.should_run_guardrail(data=data_for("team-b"), event_type=event) is False


@pytest.mark.parametrize(
    ("before", "after", "other_team_runs"),
    [(True, False, False), (False, True, True)],
    ids=["setting-turned-off", "setting-turned-on"],
)
def test_sync_rescopes_a_loaded_team_guardrail_when_the_setting_changes(
    mocker: MockerFixture, before: bool, after: bool, other_team_runs: bool
) -> None:
    handler: Final = InMemoryGuardrailHandler()
    row: Final = _scoped_guardrail("team-a", default_on=True)
    mocker.patch("litellm.proxy.proxy_server.general_settings", {"team_guardrails_apply_to_all_teams": before})
    handler.initialize_guardrail(guardrail=row, source="db")
    callback: Final = handler.guardrail_id_to_custom_guardrail["g-1"]
    event: Final = GuardrailEventHooks.pre_call

    mocker.patch("litellm.proxy.proxy_server.general_settings", {"team_guardrails_apply_to_all_teams": after})
    handler.sync_guardrail_from_db(guardrail=guardrail_from_db_row(row.items()))

    assert callback.should_run_guardrail(data=_request_data("team-b", requested=False), event_type=event) is (
        other_team_runs
    )
    assert callback.should_run_guardrail(data=_request_data("team-a", requested=False), event_type=event) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flow", [_approve, _sync, _restore], ids=["approve", "sync-from-db-row", "failed-update-restore"]
)
async def test_a_team_guardrail_keeps_its_team_through_every_load_path(mocker: MockerFixture, flow: _Flow) -> None:
    mocker.patch("litellm.proxy.proxy_server.general_settings", {})
    handler: Final = InMemoryGuardrailHandler()
    mocker.patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", handler)

    await flow(mocker, handler)

    callback: Final = handler.guardrail_id_to_custom_guardrail["g-1"]
    event: Final = GuardrailEventHooks.pre_call
    assert callback.should_run_guardrail(data=_request_data("team-a", requested=True), event_type=event) is True
    assert callback.should_run_guardrail(data=_request_data("team-b", requested=True), event_type=event) is False


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ({"text": "hello", "images": [_PNG, _PNG]}, "at most 1 item"),
        ({}, "Provide 'text', 'images', or both"),
    ],
    ids=["two-images", "neither-text-nor-image"],
)
def test_apply_guardrail_request_refuses_a_body_it_cannot_judge(body: Mapping[str, object], reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        ApplyGuardrailRequest.model_validate({"guardrail_name": "bedrock-guard", **body})


@pytest.mark.asyncio
async def test_apply_guardrail_refuses_an_unreadable_image_without_calling_the_guardrail(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker, (_BEDROCK_IMAGE_ALLOWED,), {"text": "hello", "images": [f"data:image/webp;base64,{_PNG_BASE64}"]}
    )

    assert call.response.status_code == 422
    assert call.bedrock_payloads == ()


@pytest.mark.asyncio
async def test_apply_guardrail_native_response_returns_the_image_findings(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker, (_BEDROCK_IMAGE_ALLOWED,), {"images": [_PNG], "response_format": "native"}
    )

    assert call.response.status_code == 200
    assert call.response.json() == _BEDROCK_IMAGE_ALLOWED


@pytest.mark.asyncio
async def test_apply_guardrail_scans_a_response_image_as_model_output(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker, (_BEDROCK_IMAGE_ALLOWED,), {"images": [_PNG], "input_type": "response"}
    )

    assert call.response.status_code == 200
    assert [payload["source"] for payload in call.bedrock_payloads] == ["OUTPUT"]


@pytest.mark.asyncio
async def test_apply_guardrail_blocks_text_sent_with_an_allowed_image(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker, (_BEDROCK_IMAGE_ALLOWED, _BEDROCK_BLOCKED), {"text": "hello", "images": [_PNG]}
    )

    assert call.response.status_code == 400
    assert _logged_verdicts(call) == [("bedrock-guard", "success"), ("bedrock-guard", "guardrail_intervened")]


@pytest.mark.asyncio
async def test_apply_guardrail_still_scans_message_text_sent_with_an_image(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker,
        (_BEDROCK_IMAGE_ALLOWED, _BEDROCK_BLOCKED),
        {"images": [_PNG], "messages": [{"role": "user", "content": "hello"}]},
        guardrail=lambda handler: _bedrock_guard(handler, latest_user_message_only=True),
    )

    assert call.response.status_code == 400
    assert _scanned_content(call) == [["image"], ["text"]]


@pytest.mark.asyncio
async def test_apply_guardrail_refuses_message_text_a_bedrock_guardrail_would_not_scan(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker, (), {"images": [_PNG], "messages": [{"role": "user", "content": "hello"}]}
    )

    assert call.response.status_code == 422
    assert "ignores 'messages'" in call.response.text
    assert call.bedrock_payloads == ()


@pytest.mark.asyncio
async def test_apply_guardrail_refuses_an_image_for_a_guardrail_that_cannot_scan_it(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(
        mocker, (), {"text": "hello", "images": [_PNG]}, guardrail=_another_provider_guard
    )

    assert call.response.status_code == 422
    assert call.logged.get("guardrail_information") in (None, [])


@pytest.mark.asyncio
async def test_apply_guardrail_still_accepts_an_explicitly_empty_text(mocker: MockerFixture) -> None:
    call: Final = await _apply_bedrock_guardrail_over_http(mocker, (_BEDROCK_TEXT_ALLOWED,), {"text": ""})

    assert call.response.status_code == 200
    assert call.response.json() == {"response_text": ""}


@pytest.mark.asyncio
async def test_ui_settings_mcp_jwt_signer_advertises_only_pre_mcp_mode() -> None:
    settings: Final = await get_guardrail_ui_settings()

    assert settings.supported_modes_by_provider["mcp_jwt_signer"] == ["pre_mcp_call"]
