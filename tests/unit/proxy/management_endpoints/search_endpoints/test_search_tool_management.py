import contextlib
import json
import secrets
from collections.abc import Callable
from datetime import datetime
from types import SimpleNamespace
from typing import Final, NamedTuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import respx
from fastapi import HTTPException
from fastapi.testclient import TestClient

# Import proxy_server module first to ensure it's initialized
import litellm
import litellm.proxy.proxy_server as ps
from litellm.proxy._types import (
    LiteLLM_ObjectPermissionTable,
    LiteLLM_TeamTable,
    LitellmUserRoles,
    UserAPIKeyAuth,
)

# Now we can safely import app
from litellm.proxy.proxy_server import app
from litellm.router import Router
from litellm.types.search import SearchToolInfoResponse
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs

client = TestClient(app)


def test_dashboard_discovers_seltz_with_its_display_name() -> None:
    with _override_auth(UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)):
        response: Final = client.get("/search_tools/ui/available_providers")

    assert response.status_code == 200, response.text
    assert [provider for provider in response.json()["providers"] if provider["provider_name"] == "seltz"] == [
        {"provider_name": "seltz", "ui_friendly_name": "Seltz"}
    ]


def test_dashboard_discovers_webiq_with_its_display_name() -> None:
    with _override_auth(UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)):
        response: Final = client.get("/search_tools/ui/available_providers")

    assert response.status_code == 200, response.text
    assert [provider for provider in response.json()["providers"] if provider["provider_name"] == "webiq"] == [
        {"provider_name": "webiq", "ui_friendly_name": "Microsoft Web IQ"}
    ]


def test_dashboard_omits_the_litellm_proxy_provider_its_form_cannot_configure() -> None:
    with _override_auth(UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)):
        response: Final = client.get("/search_tools/ui/available_providers")

    assert response.status_code == 200, response.text
    provider_names: Final = [provider["provider_name"] for provider in response.json()["providers"]]
    assert "tavily" in provider_names
    assert "litellm_proxy" not in provider_names


@pytest.mark.asyncio
async def test_list_search_tools_db_only(monkeypatch):
    """Test listing search tools when only DB tools exist"""
    # Mock DB tools
    db_tools = [
        {
            "search_tool_id": "test-id-1",
            "search_tool_name": "db-tool-1",
            "litellm_params": {"search_provider": "perplexity", "api_key": "sk-test"},
            "search_tool_info": {"description": "DB tool 1"},
            "created_at": datetime(2023, 11, 9, 12, 34, 56),
            "updated_at": datetime(2023, 11, 9, 13, 45, 12),
        }
    ]

    # Mock SearchToolRegistry
    mock_registry = MagicMock()
    mock_registry.get_all_search_tools_from_db = AsyncMock(return_value=db_tools)
    with patch(
        "litellm.proxy.search_endpoints.search_tool_management.SEARCH_TOOL_REGISTRY",
        mock_registry,
    ):
        # Mock prisma_client
        mock_prisma = MagicMock()
        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
            # Mock proxy_config
            mock_proxy_config = MagicMock()
            mock_proxy_config.get_config = AsyncMock(return_value={})
            mock_proxy_config.parse_search_tools = MagicMock(return_value=None)
            with patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config):
                # Mock auth
                from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

                app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
                    user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
                )

                try:
                    test_client = TestClient(app)
                    response = test_client.get("/search_tools/list")
                    assert response.status_code == 200
                    data = response.json()
                    assert "search_tools" in data
                    assert len(data["search_tools"]) == 1

                    tool = data["search_tools"][0]
                    assert tool["search_tool_id"] == "test-id-1"
                    assert tool["search_tool_name"] == "db-tool-1"
                    assert tool["is_from_config"] is False
                    # Verify datetime conversion to ISO string
                    assert tool["created_at"] == "2023-11-09T12:34:56"
                    assert tool["updated_at"] == "2023-11-09T13:45:12"
                    # Verify masking of sensitive values
                    assert tool["litellm_params"]["api_key"] != "sk-test"
                    assert "****" in tool["litellm_params"]["api_key"]
                    assert tool["litellm_params"]["search_provider"] == "perplexity"
                finally:
                    app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_list_search_tools_config_only(monkeypatch):
    """Test listing search tools when only config tools exist"""
    # Mock DB tools - empty
    db_tools = []

    # Mock config tools
    config_tools = [
        {
            "search_tool_name": "config-tool-1",
            "litellm_params": {
                "search_provider": "tavily",
                "api_key": "tvly-secret-key",
            },
            "search_tool_info": {"description": "Config tool 1"},
        }
    ]

    # Mock SearchToolRegistry
    mock_registry = MagicMock()
    mock_registry.get_all_search_tools_from_db = AsyncMock(return_value=db_tools)
    with patch(
        "litellm.proxy.search_endpoints.search_tool_management.SEARCH_TOOL_REGISTRY",
        mock_registry,
    ):
        # Mock prisma_client
        mock_prisma = MagicMock()
        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
            # Mock proxy_config
            mock_proxy_config = MagicMock()
            mock_proxy_config.get_config = AsyncMock(return_value={"search_tools": config_tools})
            mock_proxy_config.parse_search_tools = MagicMock(return_value=config_tools)
            with patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config):
                # Mock auth
                from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

                app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
                    user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
                )

                try:
                    test_client = TestClient(app)
                    response = test_client.get("/search_tools/list")
                    assert response.status_code == 200
                    data = response.json()
                    assert "search_tools" in data
                    assert len(data["search_tools"]) == 1

                    tool = data["search_tools"][0]
                    assert tool["search_tool_name"] == "config-tool-1"
                    assert tool["is_from_config"] is True
                    assert tool["search_tool_id"] is None
                    assert tool["created_at"] is None
                    assert tool["updated_at"] is None
                    # Verify masking
                    assert "tv****ey" in tool["litellm_params"]["api_key"]
                finally:
                    app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_list_search_tools_filters_duplicate_config_tools(monkeypatch):
    """
    Test that config tools with the same name as DB tools are filtered out.
    This tests the new filtering logic added in lines 139-142.
    """
    # Mock DB tools
    db_tools = [
        {
            "search_tool_id": "db-id-1",
            "search_tool_name": "existing-tool",
            "litellm_params": {"search_provider": "perplexity", "api_key": "sk-db"},
            "search_tool_info": {"description": "DB tool"},
            "created_at": datetime(2023, 11, 9, 12, 34, 56),
            "updated_at": datetime(2023, 11, 9, 13, 45, 12),
        }
    ]

    # Mock config tools - one duplicate, one unique
    config_tools = [
        {
            "search_tool_name": "existing-tool",  # Duplicate - should be filtered
            "litellm_params": {"search_provider": "tavily", "api_key": "tvly-config"},
            "search_tool_info": {"description": "Config tool - duplicate"},
        },
        {
            "search_tool_name": "unique-config-tool",  # Unique - should be included
            "litellm_params": {"search_provider": "tavily", "api_key": "tvly-unique"},
            "search_tool_info": {"description": "Config tool - unique"},
        },
    ]

    # Mock SearchToolRegistry
    mock_registry = MagicMock()
    mock_registry.get_all_search_tools_from_db = AsyncMock(return_value=db_tools)
    with patch(
        "litellm.proxy.search_endpoints.search_tool_management.SEARCH_TOOL_REGISTRY",
        mock_registry,
    ):
        # Mock prisma_client
        mock_prisma = MagicMock()
        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
            # Mock proxy_config
            mock_proxy_config = MagicMock()
            mock_proxy_config.get_config = AsyncMock(return_value={"search_tools": config_tools})
            mock_proxy_config.parse_search_tools = MagicMock(return_value=config_tools)
            with patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config):
                # Mock auth
                from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

                app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
                    user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
                )

                try:
                    test_client = TestClient(app)
                    response = test_client.get("/search_tools/list")
                    assert response.status_code == 200
                    data = response.json()
                    assert "search_tools" in data
                    # Should have 1 DB tool + 1 unique config tool (duplicate filtered out)
                    assert len(data["search_tools"]) == 2

                    # Verify DB tool is present
                    db_tool = next(
                        (t for t in data["search_tools"] if t["search_tool_name"] == "existing-tool"),
                        None,
                    )
                    assert db_tool is not None
                    assert db_tool["is_from_config"] is False
                    assert db_tool["search_tool_id"] == "db-id-1"
                    # Verify masking of sensitive values in DB tool
                    assert db_tool["litellm_params"]["api_key"] != "sk-db"
                    assert "****" in db_tool["litellm_params"]["api_key"]
                    assert db_tool["litellm_params"]["search_provider"] == "perplexity"

                    # Verify unique config tool is present
                    config_tool = next(
                        (t for t in data["search_tools"] if t["search_tool_name"] == "unique-config-tool"),
                        None,
                    )
                    assert config_tool is not None
                    assert config_tool["is_from_config"] is True

                    # Verify duplicate config tool is NOT present
                    duplicate_tool = next(
                        (
                            t
                            for t in data["search_tools"]
                            if t["search_tool_name"] == "existing-tool" and t["is_from_config"] is True
                        ),
                        None,
                    )
                    assert duplicate_tool is None
                finally:
                    app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_list_search_tools_datetime_conversion(monkeypatch):
    """
    Test that datetime objects in DB tools are properly converted to ISO format strings.
    This tests the new datetime conversion logic using _convert_datetime_to_str.
    """
    # Mock DB tools with datetime objects
    db_tools = [
        {
            "search_tool_id": "test-id-1",
            "search_tool_name": "datetime-test-tool",
            "litellm_params": {"search_provider": "perplexity", "api_key": "sk-test"},
            "search_tool_info": {"description": "Test tool"},
            "created_at": datetime(2024, 1, 15, 10, 30, 45, 123456),
            "updated_at": datetime(2024, 1, 16, 14, 20, 30, 789012),
        },
        {
            "search_tool_id": "test-id-2",
            "search_tool_name": "null-datetime-tool",
            "litellm_params": {"search_provider": "tavily", "api_key": "tvly-test"},
            "search_tool_info": None,
            "created_at": None,
            "updated_at": None,
        },
        {
            "search_tool_id": "test-id-3",
            "search_tool_name": "string-datetime-tool",
            "litellm_params": {"search_provider": "perplexity", "api_key": "sk-test"},
            "search_tool_info": {"description": "Already string"},
            "created_at": "2024-01-17T08:15:00",  # Already a string
            "updated_at": "2024-01-18T09:25:00",  # Already a string
        },
    ]

    # Mock SearchToolRegistry
    mock_registry = MagicMock()
    mock_registry.get_all_search_tools_from_db = AsyncMock(return_value=db_tools)
    with patch(
        "litellm.proxy.search_endpoints.search_tool_management.SEARCH_TOOL_REGISTRY",
        mock_registry,
    ):
        # Mock prisma_client
        mock_prisma = MagicMock()
        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
            # Mock proxy_config
            mock_proxy_config = MagicMock()
            mock_proxy_config.get_config = AsyncMock(return_value={})
            mock_proxy_config.parse_search_tools = MagicMock(return_value=None)
            with patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config):
                # Mock auth
                from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

                app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
                    user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
                )

                try:
                    test_client = TestClient(app)
                    response = test_client.get("/search_tools/list")
                    assert response.status_code == 200
                    data = response.json()
                    assert "search_tools" in data
                    assert len(data["search_tools"]) == 3

                    # Test datetime conversion for tool 1
                    tool1 = next(
                        (t for t in data["search_tools"] if t["search_tool_name"] == "datetime-test-tool"),
                        None,
                    )
                    assert tool1 is not None
                    assert isinstance(tool1["created_at"], str)
                    assert tool1["created_at"] == "2024-01-15T10:30:45.123456"
                    assert isinstance(tool1["updated_at"], str)
                    assert tool1["updated_at"] == "2024-01-16T14:20:30.789012"
                    # Verify masking of sensitive values
                    assert tool1["litellm_params"]["api_key"] != "sk-test"
                    assert "****" in tool1["litellm_params"]["api_key"]

                    # Test None handling for tool 2
                    tool2 = next(
                        (t for t in data["search_tools"] if t["search_tool_name"] == "null-datetime-tool"),
                        None,
                    )
                    assert tool2 is not None
                    assert tool2["created_at"] is None
                    assert tool2["updated_at"] is None
                    # Verify masking of sensitive values
                    assert tool2["litellm_params"]["api_key"] != "tvly-test"
                    assert "****" in tool2["litellm_params"]["api_key"]

                    # Test string passthrough for tool 3
                    tool3 = next(
                        (t for t in data["search_tools"] if t["search_tool_name"] == "string-datetime-tool"),
                        None,
                    )
                    assert tool3 is not None
                    assert tool3["created_at"] == "2024-01-17T08:15:00"
                    assert tool3["updated_at"] == "2024-01-18T09:25:00"
                    # Verify masking of sensitive values
                    assert tool3["litellm_params"]["api_key"] != "sk-test"
                    assert "****" in tool3["litellm_params"]["api_key"]
                finally:
                    app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_list_search_tools_config_error_handling(monkeypatch):
    """Test that config errors are handled gracefully"""
    # Mock DB tools
    db_tools = [
        {
            "search_tool_id": "test-id-1",
            "search_tool_name": "db-tool-1",
            "litellm_params": {"search_provider": "perplexity", "api_key": "sk-test"},
            "search_tool_info": {"description": "DB tool"},
            "created_at": datetime(2023, 11, 9, 12, 34, 56),
            "updated_at": datetime(2023, 11, 9, 13, 45, 12),
        }
    ]

    # Mock SearchToolRegistry
    mock_registry = MagicMock()
    mock_registry.get_all_search_tools_from_db = AsyncMock(return_value=db_tools)
    with patch(
        "litellm.proxy.search_endpoints.search_tool_management.SEARCH_TOOL_REGISTRY",
        mock_registry,
    ):
        # Mock prisma_client
        mock_prisma = MagicMock()
        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
            # Mock proxy_config to raise an error
            mock_proxy_config = MagicMock()
            mock_proxy_config.get_config = AsyncMock(side_effect=Exception("Config error"))
            with patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config):
                # Mock auth
                from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

                app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
                    user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
                )

                try:
                    # Should still succeed and return DB tools only
                    response = client.get("/search_tools/list")
                    assert response.status_code == 200
                    data = response.json()
                    assert "search_tools" in data
                    # Should only have DB tools since config failed
                    assert len(data["search_tools"]) == 1
                    assert data["search_tools"][0]["search_tool_name"] == "db-tool-1"
                    # Verify masking of sensitive values
                    assert data["search_tools"][0]["litellm_params"]["api_key"] != "sk-test"
                    assert "****" in data["search_tools"][0]["litellm_params"]["api_key"]
                finally:
                    app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_list_search_tools_no_prisma_client(monkeypatch):
    """Test error handling when prisma_client is None"""
    with patch("litellm.proxy.proxy_server.prisma_client", None):
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
            user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
        )

        try:
            test_client = TestClient(app)
            response = test_client.get("/search_tools/list")
            assert response.status_code == 500
            data = response.json()
            assert "Prisma client not initialized" in data["detail"]
        finally:
            app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_list_search_tools_db_masking_sensitive_values(monkeypatch):
    """
    Test that sensitive values in DB search tools are properly masked.
    This tests the new masking logic added for database search tools.
    """
    # Mock DB tools with various sensitive fields
    db_tools = [
        {
            "search_tool_id": "test-id-1",
            "search_tool_name": "perplexity-tool",
            "litellm_params": {
                "search_provider": "perplexity",
                "api_key": "pplx-sk-9876567890abcdef",
                "api_base": "https://api.perplexity.ai",
            },
            "search_tool_info": {"description": "Perplexity tool"},
            "created_at": datetime(2023, 11, 9, 12, 34, 56),
            "updated_at": datetime(2023, 11, 9, 13, 45, 12),
        },
        {
            "search_tool_id": "test-id-2",
            "search_tool_name": "tavily-tool",
            "litellm_params": {
                "search_provider": "tavily",
                "api_key": "tvly-secret-key-12345",
                "api_base": "https://api.tavily.com",
            },
            "search_tool_info": {"description": "Tavily tool"},
            "created_at": datetime(2023, 11, 9, 12, 34, 56),
            "updated_at": datetime(2023, 11, 9, 13, 45, 12),
        },
        {
            "search_tool_id": "test-id-3",
            "search_tool_name": "tool-with-token",
            "litellm_params": {
                "search_provider": "custom",
                "access_token": "token-abcdefghijklmnop",
                "secret_key": "secret-xyz123",
            },
            "search_tool_info": {"description": "Tool with token"},
            "created_at": datetime(2023, 11, 9, 12, 34, 56),
            "updated_at": datetime(2023, 11, 9, 13, 45, 12),
        },
        {
            "search_tool_id": "test-id-4",
            "search_tool_name": "tool-with-non-sensitive",
            "litellm_params": {
                "search_provider": "custom",
                "max_results": 10,
                "timeout": 30,
            },
            "search_tool_info": {"description": "Tool without sensitive fields"},
            "created_at": datetime(2023, 11, 9, 12, 34, 56),
            "updated_at": datetime(2023, 11, 9, 13, 45, 12),
        },
    ]

    # Mock SearchToolRegistry
    mock_registry = MagicMock()
    mock_registry.get_all_search_tools_from_db = AsyncMock(return_value=db_tools)
    with patch(
        "litellm.proxy.search_endpoints.search_tool_management.SEARCH_TOOL_REGISTRY",
        mock_registry,
    ):
        # Mock prisma_client
        mock_prisma = MagicMock()
        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
            # Mock proxy_config
            mock_proxy_config = MagicMock()
            mock_proxy_config.get_config = AsyncMock(return_value={})
            mock_proxy_config.parse_search_tools = MagicMock(return_value=None)
            with patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config):
                # Mock auth
                from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

                app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
                    user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
                )

                try:
                    test_client = TestClient(app)
                    response = test_client.get("/search_tools/list")
                    assert response.status_code == 200
                    data = response.json()
                    assert "search_tools" in data
                    assert len(data["search_tools"]) == 4

                    # Test tool 1: api_key should be masked
                    tool1 = next(
                        (t for t in data["search_tools"] if t["search_tool_name"] == "perplexity-tool"),
                        None,
                    )
                    assert tool1 is not None
                    assert tool1["litellm_params"]["api_key"] != "pplx-sk-9876567890abcdef"
                    assert "****" in tool1["litellm_params"]["api_key"]
                    assert tool1["litellm_params"]["search_provider"] == "perplexity"
                    assert tool1["litellm_params"]["api_base"] == "https://api.perplexity.ai"

                    # Test tool 2: api_key should be masked
                    tool2 = next(
                        (t for t in data["search_tools"] if t["search_tool_name"] == "tavily-tool"),
                        None,
                    )
                    assert tool2 is not None
                    assert tool2["litellm_params"]["api_key"] != "tvly-secret-key-12345"
                    assert "****" in tool2["litellm_params"]["api_key"]
                    assert tool2["litellm_params"]["search_provider"] == "tavily"

                    # Test tool 3: access_token and secret_key should be masked
                    tool3 = next(
                        (t for t in data["search_tools"] if t["search_tool_name"] == "tool-with-token"),
                        None,
                    )
                    assert tool3 is not None
                    assert tool3["litellm_params"]["access_token"] != "token-abcdefghijklmnop"
                    assert "****" in tool3["litellm_params"]["access_token"]
                    assert tool3["litellm_params"]["secret_key"] != "secret-xyz123"
                    assert "****" in tool3["litellm_params"]["secret_key"]

                    # Test tool 4: non-sensitive fields should remain unmasked
                    tool4 = next(
                        (t for t in data["search_tools"] if t["search_tool_name"] == "tool-with-non-sensitive"),
                        None,
                    )
                    assert tool4 is not None
                    assert tool4["litellm_params"]["max_results"] == 10
                    assert tool4["litellm_params"]["timeout"] == 30
                    assert tool4["litellm_params"]["search_provider"] == "custom"
                finally:
                    app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_get_all_search_tools_from_db_retries_on_transport_error():
    """`SearchToolRegistry.get_all_search_tools_from_db` self-heals across one
    ClientNotConnectedError via call_with_db_reconnect_retry."""
    import prisma

    from litellm.proxy.search_endpoints.search_tool_registry import (
        SearchToolRegistry,
    )

    invocations: list = []

    async def _flaky_find_many(**kwargs):
        invocations.append(None)
        if len(invocations) == 1:
            raise prisma.errors.ClientNotConnectedError()
        return []

    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_searchtoolstable.find_many = AsyncMock(side_effect=_flaky_find_many)
    mock_prisma_client.attempt_db_reconnect = AsyncMock(return_value=True)
    mock_prisma_client._db_auth_reconnect_timeout_seconds = 2.0
    mock_prisma_client._db_auth_reconnect_lock_timeout_seconds = 0.1

    result = await SearchToolRegistry.get_all_search_tools_from_db(prisma_client=mock_prisma_client)

    assert result == []
    assert len(invocations) == 2
    mock_prisma_client.attempt_db_reconnect.assert_awaited_once()
    reconnect_kwargs = mock_prisma_client.attempt_db_reconnect.await_args.kwargs
    assert reconnect_kwargs["reason"] == "get_all_search_tools_from_db_lookup_failure"


@contextlib.contextmanager
def _mock_search_tool_backend(db_tools):
    """Patch the DB registry, prisma client, and config so /search_tools/list
    returns exactly ``db_tools`` (no config-defined tools)."""
    mock_registry = MagicMock()
    mock_registry.get_all_search_tools_from_db = AsyncMock(return_value=db_tools)
    mock_proxy_config = MagicMock()
    mock_proxy_config.get_config = AsyncMock(return_value={})
    mock_proxy_config.parse_search_tools = MagicMock(return_value=None)
    with (
        patch(
            "litellm.proxy.search_endpoints.search_tool_management.SEARCH_TOOL_REGISTRY",
            mock_registry,
        ),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.proxy_config", mock_proxy_config),
    ):
        yield


def _scoping_db_tools():
    return [
        {
            "search_tool_id": "db-id-1",
            "search_tool_name": "db-tool-1",
            "litellm_params": {
                "search_provider": "perplexity",
                "api_key": "pplx-secret-1",
                "api_base": "https://api.perplexity.ai",
            },
            "search_tool_info": {"description": "Perplexity"},
            "created_at": datetime(2024, 1, 1),
            "updated_at": datetime(2024, 1, 1),
        },
        {
            "search_tool_id": "db-id-2",
            "search_tool_name": "db-tool-2",
            "litellm_params": {
                "search_provider": "tavily",
                "api_key": "tvly-secret-2",
                "api_base": "https://api.tavily.com",
            },
            "search_tool_info": {"description": "Tavily"},
            "created_at": datetime(2024, 1, 1),
            "updated_at": datetime(2024, 1, 1),
        },
        {
            "search_tool_id": "db-id-3",
            "search_tool_name": "db-tool-3",
            "litellm_params": {"search_provider": "exa", "api_key": "exa-secret-3"},
            "search_tool_info": {"description": "Exa"},
            "created_at": datetime(2024, 1, 1),
            "updated_at": datetime(2024, 1, 1),
        },
    ]


@contextlib.contextmanager
def _override_auth(user):
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    app.dependency_overrides[user_api_key_auth] = lambda: user
    try:
        yield
    finally:
        app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_list_search_tools_scoped_to_key_object_permission():
    """
    Regression: an internal user whose key is restricted to specific search tools
    must only see those tools. Before the fix /search_tools/list returned every
    configured tool, leaking ids, api_base, and metadata for tools it cannot call.
    """
    restricted_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="internal_user",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-key",
            search_tools=["db-tool-1"],
        ),
    )

    with (
        _mock_search_tool_backend(_scoping_db_tools()),
        _override_auth(restricted_user),
    ):
        response = TestClient(app).get("/search_tools/list")

    assert response.status_code == 200
    tools = response.json()["search_tools"]
    assert [t["search_tool_name"] for t in tools] == ["db-tool-1"]
    leaked = {t["litellm_params"].get("api_base") for t in tools}
    assert "https://api.tavily.com" not in leaked


@pytest.mark.asyncio
async def test_list_search_tools_unrestricted_internal_user_sees_all():
    """An internal user with no search_tools allowlist is unrestricted and sees every tool."""
    unrestricted_user = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="internal_user")

    with (
        _mock_search_tool_backend(_scoping_db_tools()),
        _override_auth(unrestricted_user),
    ):
        response = TestClient(app).get("/search_tools/list")

    assert response.status_code == 200
    names = {t["search_tool_name"] for t in response.json()["search_tools"]}
    assert names == {"db-tool-1", "db-tool-2", "db-tool-3"}


@pytest.mark.asyncio
async def test_list_search_tools_scoped_to_team_object_permission():
    """A team-level search_tools allowlist also scopes the listing for a non-admin caller."""
    team_member = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="internal_user",
        team_id="team-1",
    )
    team_object = LiteLLM_TeamTable(
        team_id="team-1",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-team",
            search_tools=["db-tool-2"],
        ),
    )

    with (
        _mock_search_tool_backend(_scoping_db_tools()),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_object",
            AsyncMock(return_value=team_object),
        ),
        _override_auth(team_member),
    ):
        response = TestClient(app).get("/search_tools/list")

    assert response.status_code == 200
    assert [t["search_tool_name"] for t in response.json()["search_tools"]] == ["db-tool-2"]


@pytest.mark.asyncio
async def test_list_search_tools_admin_with_restricted_key_still_sees_all():
    """Proxy admins bypass search-tool scoping even if their key carries an allowlist."""
    admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin_user",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-admin",
            search_tools=["db-tool-1"],
        ),
    )

    with _mock_search_tool_backend(_scoping_db_tools()), _override_auth(admin_user):
        response = TestClient(app).get("/search_tools/list")

    assert response.status_code == 200
    names = {t["search_tool_name"] for t in response.json()["search_tools"]}
    assert names == {"db-tool-1", "db-tool-2", "db-tool-3"}


def _search_tool_responses(*names: str) -> list[SearchToolInfoResponse]:
    return [
        SearchToolInfoResponse(
            search_tool_id=f"id-{name}",
            search_tool_name=name,
            litellm_params={"search_provider": "perplexity"},
            search_tool_info=None,
            created_at=None,
            updated_at=None,
            is_from_config=False,
        )
        for name in names
    ]


def _team_ids_looked_up(lookup: AsyncMock) -> list[str]:
    return [awaited.args[0] for awaited in lookup.await_args_list]


@pytest.mark.asyncio
async def test_list_search_tools_dashboard_session_key_does_not_look_up_the_ui_team():
    """
    Regression: the Admin UI session key is stamped with the reserved team id
    ``litellm-dashboard``, which has no row in LiteLLM_TeamTable. Resolving it as a real team
    raised 404, which the endpoint reported as a 500, so the Search Tools page was broken for
    every non-admin browsing the dashboard.
    """
    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID

    dashboard_session_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="internal_user",
        team_id=UI_SESSION_TOKEN_TEAM_ID,
    )
    ui_team_is_not_a_real_team = AsyncMock(
        side_effect=HTTPException(
            status_code=404,
            detail={"error": f"Team doesn't exist in db. Team={UI_SESSION_TOKEN_TEAM_ID}."},
        )
    )

    with (
        _mock_search_tool_backend(_scoping_db_tools()),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_object",
            ui_team_is_not_a_real_team,
        ),
        _override_auth(dashboard_session_user),
    ):
        response = TestClient(app).get("/search_tools/list")

    assert response.status_code == 200
    names = {t["search_tool_name"] for t in response.json()["search_tools"]}
    assert names == {"db-tool-1", "db-tool-2", "db-tool-3"}
    ui_team_is_not_a_real_team.assert_not_awaited()


@pytest.mark.asyncio
async def test_filter_visible_search_tools_dashboard_session_still_honors_key_allowlist():
    """
    Skipping the synthetic team must not widen visibility: a dashboard session whose key
    carries a search_tools allowlist stays scoped to it.
    """
    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
    from litellm.proxy.search_endpoints.search_tool_management import (
        _filter_visible_search_tools,
    )

    restricted_dashboard_session = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="internal_user",
        team_id=UI_SESSION_TOKEN_TEAM_ID,
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-key",
            search_tools=["db-tool-3"],
        ),
    )
    lookup = AsyncMock()

    visible = await _filter_visible_search_tools(
        _search_tool_responses("db-tool-1", "db-tool-2", "db-tool-3"),
        restricted_dashboard_session,
        lookup,
    )

    assert [t["search_tool_name"] for t in visible] == ["db-tool-3"]
    lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_filter_visible_search_tools_still_applies_a_real_team_allowlist():
    """A caller with a real team is still resolved and scoped by that team's allowlist."""
    from litellm.proxy.search_endpoints.search_tool_management import (
        _filter_visible_search_tools,
    )

    team_member = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="internal_user",
        team_id="team-1",
    )
    lookup = AsyncMock(
        return_value=LiteLLM_TeamTable(
            team_id="team-1",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="op-team",
                search_tools=["db-tool-2"],
            ),
        )
    )

    visible = await _filter_visible_search_tools(
        _search_tool_responses("db-tool-1", "db-tool-2", "db-tool-3"),
        team_member,
        lookup,
    )

    assert [t["search_tool_name"] for t in visible] == ["db-tool-2"]
    assert _team_ids_looked_up(lookup) == ["team-1"]


@pytest.mark.asyncio
async def test_filter_visible_search_tools_propagates_a_real_team_lookup_failure():
    """
    A caller whose real team cannot be resolved must not fall through to "no team", which
    would drop that team's allowlist and show tools the caller may not call.
    """
    from litellm.proxy.search_endpoints.search_tool_management import (
        _filter_visible_search_tools,
    )

    team_member = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="internal_user",
        team_id="deleted-team",
    )
    lookup = AsyncMock(side_effect=HTTPException(status_code=404, detail={"error": "Team doesn't exist in db."}))

    with pytest.raises(HTTPException) as exc_info:
        await _filter_visible_search_tools(
            _search_tool_responses("db-tool-1", "db-tool-2"),
            team_member,
            lookup,
        )

    assert exc_info.value.status_code == 404
    assert _team_ids_looked_up(lookup) == ["deleted-team"]


@pytest.mark.asyncio
async def test_list_search_tools_reports_a_missing_real_team_as_404():
    """
    The endpoint surfaces a genuine team lookup failure with its own status instead of
    masking it as a 500 or quietly returning an unscoped list.
    """
    team_member = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="internal_user",
        team_id="deleted-team",
    )

    with (
        _mock_search_tool_backend(_scoping_db_tools()),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_object",
            AsyncMock(
                side_effect=HTTPException(
                    status_code=404,
                    detail={"error": "Team doesn't exist in db. Team=deleted-team."},
                )
            ),
        ),
        _override_auth(team_member),
    ):
        response = TestClient(app).get("/search_tools/list")

    assert response.status_code == 404
    assert "search_tools" not in response.json()


# ---------------------------------------------------------------------------
# Router sync on management writes (LIT-3379)
#
# The proxy resolves prisma_client / proxy_config / llm_router from
# litellm.proxy.proxy_server module globals at call time and reaches its DB layer through a
# module-level registry singleton, so there is no constructor or parameter to inject through.
# Patching those globals is the only seam that exercises the endpoint end to end.
# ---------------------------------------------------------------------------


def _search_tool_row(name: str, provider: str = "tavily") -> dict:
    return {
        "search_tool_id": f"{name}-id",
        "search_tool_name": name,
        "litellm_params": {"search_provider": provider, "api_key": "sk-test"},
        "search_tool_info": {"description": name},
    }


def _fake_registry(db_rows: list) -> MagicMock:
    """A registry singleton whose writes land in db_rows, so the refresh reads back real state."""

    async def _add(search_tool, **_):
        row = _search_tool_row(
            search_tool["search_tool_name"],
            provider=search_tool.get("litellm_params", {}).get("search_provider", "tavily"),
        )
        db_rows.append(row)
        return row

    async def _update(search_tool_id, search_tool, **_):
        row = {
            **_search_tool_row(search_tool["search_tool_name"]),
            "search_tool_id": search_tool_id,
            "litellm_params": dict(search_tool["litellm_params"]),
        }
        db_rows[:] = [row if existing["search_tool_id"] == search_tool_id else existing for existing in db_rows]
        return row

    async def _delete(search_tool_id, **_):
        db_rows[:] = [existing for existing in db_rows if existing["search_tool_id"] != search_tool_id]
        return {"message": "deleted", "search_tool_name": search_tool_id}

    async def _get_by_id(search_tool_id, **_):
        return next((row for row in db_rows if row["search_tool_id"] == search_tool_id), None)

    registry = MagicMock()
    registry.add_search_tool_to_db = AsyncMock(side_effect=_add)
    registry.update_search_tool_in_db = AsyncMock(side_effect=_update)
    registry.delete_search_tool_from_db = AsyncMock(side_effect=_delete)
    registry.get_search_tool_by_id_from_db = AsyncMock(side_effect=_get_by_id)
    return registry


@contextlib.contextmanager
def _live_router_and_db(db_rows: list):
    """Drive the endpoints against a real ProxyConfig so the router refresh actually runs."""
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config = ProxyConfig()
    proxy_config.update_config_state({})
    router = Router(model_list=[], search_tools=list(db_rows))

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock())
        )  # test-quality-ok: proxy globals are the only seam; see the module note above
        stack.enter_context(
            patch("litellm.proxy.proxy_server.proxy_config", proxy_config)
        )  # test-quality-ok: proxy globals are the only seam; see the module note above
        stack.enter_context(
            patch("litellm.proxy.proxy_server.llm_router", router)
        )  # test-quality-ok: proxy globals are the only seam; see the module note above
        stack.enter_context(
            patch(  # test-quality-ok: proxy globals are the only seam; see the module note above
                "litellm.proxy.search_endpoints.search_tool_management.SEARCH_TOOL_REGISTRY",
                _fake_registry(db_rows),
            )
        )
        stack.enter_context(
            patch(  # test-quality-ok: proxy globals are the only seam; see the module note above
                "litellm.proxy.search_endpoints.search_tool_registry.SearchToolRegistry.get_all_search_tools_from_db",
                AsyncMock(side_effect=lambda **_: list(db_rows)),
            )
        )
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
            user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
        )
        try:
            yield router
        finally:
            app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_create_search_tool_reaches_the_router_before_the_response():
    """A UI-created tool must be usable immediately, not only after the next config reload tick."""
    with _live_router_and_db([]) as router:
        response = TestClient(app).post(
            "/search_tools",
            json={
                "search_tool": {
                    "search_tool_name": "tavily-search",
                    "litellm_params": {"search_provider": "tavily"},
                }
            },
        )

    assert response.status_code == 200
    assert [tool["search_tool_name"] for tool in router.settings().search_tools] == ["tavily-search"]


@pytest.mark.asyncio
async def test_update_search_tool_reaches_the_router_before_the_response():
    with _live_router_and_db([_search_tool_row("tavily-search", provider="tavily")]) as router:
        response = TestClient(app).put(
            "/search_tools/tavily-search-id",
            json={
                "search_tool": {
                    "search_tool_name": "tavily-search",
                    "litellm_params": {"search_provider": "exa_ai"},
                }
            },
        )

    assert response.status_code == 200
    assert router.settings().search_tools[0]["litellm_params"]["search_provider"] == "exa_ai"


@pytest.mark.parametrize(
    ("sent_api_key", "expected_api_key"),
    [(None, "tvly-stored-secret"), ("tvly-replacement", "tvly-replacement")],
    ids=["masked-key-sent-back", "new-key-typed"],
)
def test_update_search_tool_keeps_the_stored_key_the_dashboard_sends_back_masked(
    sent_api_key: str | None, expected_api_key: str
) -> None:
    stored_row: Final = {
        **_search_tool_row("web"),
        "litellm_params": {"search_provider": "tavily", "api_key": "tvly-stored-secret"},
    }
    with _live_router_and_db([stored_row]) as router:
        client: Final = TestClient(app)
        shown_params: Final = client.get("/search_tools/web-id").json()["litellm_params"]
        sent_params: Final = {**shown_params, "api_key": sent_api_key or shown_params["api_key"]}
        response: Final = client.put(
            "/search_tools/web-id",
            json={
                "search_tool": {
                    "search_tool_name": "web",
                    "litellm_params": sent_params,
                    "search_tool_info": {"description": "edited"},
                }
            },
        )

    assert response.status_code == 200
    assert shown_params["api_key"] != "tvly-stored-secret"
    assert response.json()["litellm_params"]["api_key"] == sent_params["api_key"]
    assert router.settings().search_tools[0]["litellm_params"]["api_key"] == expected_api_key


def test_a_short_secret_keeps_its_mask_across_repeated_dashboard_edits() -> None:
    short_secret: Final = secrets.token_hex(2)
    stored_row: Final = {
        **_search_tool_row("web"),
        "litellm_params": {"search_provider": "tavily", "api_key": short_secret},
    }
    with _live_router_and_db([stored_row]) as router:
        client: Final = TestClient(app)
        shown_params: Final = client.get("/search_tools/web-id").json()["litellm_params"]
        first_edit: Final = client.put(
            "/search_tools/web-id",
            json={"search_tool": {"search_tool_name": "web", "litellm_params": shown_params}},
        )
        second_edit: Final = client.put(
            "/search_tools/web-id",
            json={"search_tool": {"search_tool_name": "web", "litellm_params": first_edit.json()["litellm_params"]}},
        )

    assert (first_edit.status_code, second_edit.status_code) == (200, 200), second_edit.text
    assert first_edit.json()["litellm_params"]["api_key"] == shown_params["api_key"]
    assert router.settings().search_tools[0]["litellm_params"]["api_key"] == short_secret


@pytest.mark.parametrize(
    ("litellm_params", "expected_status"),
    [
        ({"search_provider": "firecrawl", "includeDomain": ["litellm.ai"]}, 400),
        ({"search_provider": "firecrawl", "includeDomain": ["litellm.ai"], "drop_params": True}, 200),
        ({"search_provider": "firecrawl", "includeDomains": ["litellm.ai"]}, 200),
        ({"search_provider": "tavily", "includeDomain": ["litellm.ai"]}, 200),
    ],
    ids=["firecrawl-unknown-param", "firecrawl-drop-params", "firecrawl-native-param", "tavily-takes-any-param"],
)
def test_create_and_update_refuse_params_the_provider_rejects(
    litellm_params: dict[str, object], expected_status: int
) -> None:
    with _live_router_and_db([_search_tool_row("web")]) as router:
        client: Final = TestClient(app)
        created: Final = client.post(
            "/search_tools", json={"search_tool": {"search_tool_name": "new", "litellm_params": litellm_params}}
        )
        edited: Final = client.put(
            "/search_tools/web-id", json={"search_tool": {"search_tool_name": "web", "litellm_params": litellm_params}}
        )

    assert (created.status_code, edited.status_code) == (expected_status, expected_status), created.text
    refusals: Final = [str(response.json().get("detail", "")) for response in (created, edited)]
    assert ["does not accept these params: includeDomain." in refusal for refusal in refusals] == [
        expected_status == 400
    ] * 2
    assert len(router.settings().search_tools) == {400: 1, 200: 2}[expected_status]


@pytest.mark.parametrize(
    "endpoint_change",
    [{"search_provider": "exa_ai"}, {"api_base": "https://search.other-host.example"}],
    ids=["provider-switched", "api-base-changed"],
)
def test_update_search_tool_never_sends_the_stored_key_to_a_new_endpoint(endpoint_change: dict[str, str]) -> None:
    stored_row: Final = {
        **_search_tool_row("web"),
        "litellm_params": {"search_provider": "tavily", "api_key": "tvly-stored-secret"},
    }
    with _live_router_and_db([stored_row]) as router:
        client: Final = TestClient(app)
        shown_params: Final = client.get("/search_tools/web-id").json()["litellm_params"]
        response: Final = client.put(
            "/search_tools/web-id",
            json={"search_tool": {"search_tool_name": "web", "litellm_params": {**shown_params, **endpoint_change}}},
        )

    assert response.status_code == 400, response.text
    assert router.settings().search_tools[0]["litellm_params"] == stored_row["litellm_params"]


@pytest.mark.asyncio
async def test_delete_search_tool_removes_it_from_the_router():
    """Deleting the last tool must clear the router; the old empty-list guard left it live."""
    with _live_router_and_db([_search_tool_row("tavily-search")]) as router:
        response = TestClient(app).delete("/search_tools/tavily-search-id")

    assert response.status_code == 200
    assert list(router.settings().search_tools) == []


@pytest.mark.asyncio
async def test_create_search_tool_survives_a_failing_router_refresh():
    """The row is already committed, so a refresh failure must not turn into a 500."""
    with _live_router_and_db([]):
        with patch(  # test-quality-ok: forcing the refresh to fail needs the refresh itself replaced
            "litellm.proxy.proxy_server.ProxyConfig.reload_search_tools_from_db",
            AsyncMock(side_effect=RuntimeError("registry boom")),
        ):
            response = TestClient(app).post(
                "/search_tools",
                json={
                    "search_tool": {
                        "search_tool_name": "tavily-search",
                        "litellm_params": {"search_provider": "tavily"},
                    }
                },
            )

    assert response.status_code == 200
    assert response.json()["search_tool_name"] == "tavily-search"


def _search_caller(
    virtual_key: bool,
    key_search_tools: list[str] | None = None,
    team_id: str | None = None,
    user_role: LitellmUserRoles = LitellmUserRoles.INTERNAL_USER,
    api_key: str = "sk-caller",
) -> UserAPIKeyAuth:
    caller = UserAPIKeyAuth(
        api_key=api_key,
        user_role=user_role,
        user_id="internal_user",
        team_id=team_id,
        object_permission_id=None if key_search_tools is None else "op-key",
        object_permission=(
            None
            if key_search_tools is None
            else LiteLLM_ObjectPermissionTable(object_permission_id="op-key", search_tools=key_search_tools)
        ),
    )
    caller.via_virtual_key = virtual_key
    return caller


@pytest.fixture
def search_permission_cache(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[str] | None], None]:
    from litellm.proxy._types import LiteLLM_UserTable
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject

    cache = UserApiKeyCache()
    monkeypatch.setattr(ps, "user_api_key_cache", cache)
    monkeypatch.setattr(ps, "prisma_client", MagicMock())

    def grant_user(search_tools: list[str] | None) -> None:
        cache.set_cache(
            key=AuthObject.user("internal_user"),
            value=LiteLLM_UserTable(user_id="internal_user", object_permission_id="op-user"),
        )
        cache.set_cache(
            key=AuthObject.object_permission("op-user"),
            value=LiteLLM_ObjectPermissionTable(object_permission_id="op-user", search_tools=search_tools),
        )

    return grant_user


@pytest.mark.parametrize(
    "general_settings, user_search_tools, expected",
    [
        ({}, None, ["db-tool-1", "db-tool-2"]),
        ({"search_tool_deny_by_default": False}, [], ["db-tool-1", "db-tool-2"]),
        ({"search_tool_deny_by_default": True}, None, []),
        ({"search_tool_deny_by_default": True}, [], []),
        ({"search_tool_deny_by_default": True}, ["db-tool-2"], ["db-tool-2"]),
    ],
)
@pytest.mark.asyncio
async def test_filter_visible_search_tools_keyless_user_follows_search_tool_deny_by_default(
    search_permission_cache: Callable[[list[str] | None], None],
    general_settings: dict[str, bool],
    user_search_tools: list[str] | None,
    expected: list[str],
):
    from litellm.proxy.search_endpoints.search_tool_management import _filter_visible_search_tools

    search_permission_cache(user_search_tools)
    team_lookup = AsyncMock()

    visible = await _filter_visible_search_tools(
        _search_tool_responses("db-tool-1", "db-tool-2"),
        _search_caller(virtual_key=False),
        team_lookup,
        general_settings,
    )

    assert [t["search_tool_name"] for t in visible] == expected
    team_lookup.assert_not_awaited()


@pytest.mark.parametrize(
    "key_search_tools, expected",
    [(None, []), ([], []), (["db-tool-1"], ["db-tool-1"])],
)
@pytest.mark.asyncio
async def test_filter_visible_search_tools_standalone_key_needs_its_own_grant(
    search_permission_cache: Callable[[list[str] | None], None], key_search_tools: list[str] | None, expected: list[str]
):
    from litellm.proxy.search_endpoints.search_tool_management import _filter_visible_search_tools

    search_permission_cache(["db-tool-1", "db-tool-2"])

    visible = await _filter_visible_search_tools(
        _search_tool_responses("db-tool-1", "db-tool-2"),
        _search_caller(virtual_key=True, key_search_tools=key_search_tools),
        AsyncMock(),
        {"search_tool_deny_by_default": True},
    )

    assert [t["search_tool_name"] for t in visible] == expected


@pytest.mark.parametrize(
    "key_search_tools, team_search_tools, expected",
    [
        (["db-tool-1"], [], []),
        ([], ["db-tool-1"], []),
        (["db-tool-1", "db-tool-2"], ["db-tool-1"], ["db-tool-1"]),
    ],
)
@pytest.mark.asyncio
async def test_filter_visible_search_tools_team_key_needs_key_and_team_grants(
    search_permission_cache: Callable[[list[str] | None], None],
    key_search_tools: list[str],
    team_search_tools: list[str],
    expected: list[str],
):
    from litellm.proxy.search_endpoints.search_tool_management import _filter_visible_search_tools

    team_lookup = AsyncMock(
        return_value=LiteLLM_TeamTable(
            team_id="team-1",
            object_permission_id="op-team",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="op-team", search_tools=team_search_tools
            ),
        )
    )

    visible = await _filter_visible_search_tools(
        _search_tool_responses("db-tool-1", "db-tool-2"),
        _search_caller(virtual_key=True, key_search_tools=key_search_tools, team_id="team-1"),
        team_lookup,
        {"search_tool_deny_by_default": True},
    )

    assert [t["search_tool_name"] for t in visible] == expected


@pytest.mark.parametrize(
    "caller, expected",
    [
        (
            _search_caller(
                virtual_key=False, user_role=LitellmUserRoles.PROXY_ADMIN, api_key="litellm_proxy_master_key"
            ),
            ["db-tool-1", "db-tool-2"],
        ),
        (_search_caller(virtual_key=True, user_role=LitellmUserRoles.PROXY_ADMIN), []),
    ],
    ids=["master-key-sees-every-tool", "admin-virtual-key-is-filtered"],
)
@pytest.mark.asyncio
async def test_filter_visible_search_tools_admin_under_search_tool_deny_by_default(
    search_permission_cache: Callable[[list[str] | None], None], caller: UserAPIKeyAuth, expected: list[str]
):
    from litellm.proxy.search_endpoints.search_tool_management import _filter_visible_search_tools

    visible = await _filter_visible_search_tools(
        _search_tool_responses("db-tool-1", "db-tool-2"),
        caller,
        AsyncMock(),
        {"search_tool_deny_by_default": True},
    )

    assert [t["search_tool_name"] for t in visible] == expected


class _StoredSearchToolRow(SimpleNamespace):
    def __iter__(self):
        return iter(self.__dict__.items())


class _InMemorySearchToolsTable:
    """Stands in for prisma's litellm_searchtoolstable: JSON columns are stored parsed, as prisma returns them."""

    def __init__(self, rows=()):
        self.rows = {row.search_tool_id: row for row in rows}

    async def create(self, data):
        row = _StoredSearchToolRow(
            search_tool_id=f"id-{len(self.rows)}",
            search_tool_name=data["search_tool_name"],
            litellm_params=json.loads(data["litellm_params"]),
            search_tool_info=json.loads(data["search_tool_info"]),
            created_at=data["created_at"],
            updated_at=data["updated_at"],
        )
        self.rows[row.search_tool_id] = row
        return row

    async def find_unique(self, where):
        return self.rows.get(where.get("search_tool_id")) or next(
            (row for row in self.rows.values() if row.search_tool_name == where.get("search_tool_name")),
            None,
        )

    async def find_many(self, order=None):
        return list(self.rows.values())

    async def update(self, where, data):
        row = self.rows[where["search_tool_id"]]
        for column, value in data.items():
            setattr(row, column, json.loads(value) if column in ("litellm_params", "search_tool_info") else value)
        return row

    async def update_many(self, where, data):
        row = self.rows.get(where["search_tool_id"])
        if row is None or row.litellm_params != json.loads(where["litellm_params"]["equals"]):
            return 0
        await self.update(where={"search_tool_id": row.search_tool_id}, data=data)
        return 1


class _TableWithEditDuringRotation(_InMemorySearchToolsTable):
    """Applies an admin edit to a row right before the rotation's first conditional write to it."""

    def __init__(self, rows, edited_id, edited_params):
        super().__init__(rows)
        self.pending_edit = (edited_id, edited_params)

    async def update_many(self, where, data):
        if self.pending_edit and self.pending_edit[0] == where["search_tool_id"]:
            edited_id, edited_params = self.pending_edit
            self.pending_edit = None
            self.rows[edited_id].litellm_params = edited_params
        return await super().update_many(where, data)


def _stored_row(search_tool_id: str, name: str, litellm_params: dict) -> _StoredSearchToolRow:
    return _StoredSearchToolRow(
        search_tool_id=search_tool_id,
        search_tool_name=name,
        litellm_params=litellm_params,
        search_tool_info={},
        created_at=datetime(2026, 9, 1),
        updated_at=datetime(2026, 9, 1),
    )


def _prisma_client_over(table: _InMemorySearchToolsTable) -> MagicMock:
    prisma_client = MagicMock()
    prisma_client.db.litellm_searchtoolstable = table
    return prisma_client


SALT_KEY = "sk-search-tool-salt"
SECRET_PARAMS = {
    "search_provider": "bedrock_agentcore",
    "api_key": "tvly-secret-api-key-0001",
    "aws_secret_access_key": "aws-secret-0002",
    "timeout": 30,
}


@pytest.fixture
def salt_key(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", SALT_KEY)
    monkeypatch.setattr(ps, "general_settings", {})
    return SALT_KEY


@pytest.fixture
def master_key_only(monkeypatch):
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    monkeypatch.setattr(ps, "master_key", "sk-old-master-key")
    monkeypatch.setattr(ps, "general_settings", {})
    return "sk-old-master-key"




@pytest.mark.asyncio
async def test_search_tool_is_stored_as_written_when_no_encryption_key_is_configured(monkeypatch):
    from litellm.proxy.search_endpoints.search_tool_registry import SearchToolRegistry

    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    monkeypatch.setattr(ps, "master_key", None)
    monkeypatch.setattr(ps, "general_settings", {})
    table = _InMemorySearchToolsTable()

    created = await SearchToolRegistry().add_search_tool_to_db(
        search_tool={"search_tool_name": "agentcore-search", "litellm_params": SECRET_PARAMS},
        prisma_client=_prisma_client_over(table),
    )

    assert table.rows[created["search_tool_id"]].litellm_params == SECRET_PARAMS


@pytest.mark.asyncio
async def test_plaintext_search_tool_rows_written_before_encryption_still_load(salt_key):
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
    from litellm.proxy.search_endpoints.search_tool_registry import SearchToolRegistry

    encrypted_row = _stored_row(
        "encrypted-id",
        "encrypted",
        {"search_provider": encrypt_value_helper("tavily"), "api_key": encrypt_value_helper("tvly-new")},
    )
    legacy_row = _stored_row(
        "legacy-id", "legacy", {"search_provider": "perplexity", "api_key": "pplx-legacy", "max_results": 5}
    )
    prisma_client = _prisma_client_over(_InMemorySearchToolsTable([encrypted_row, legacy_row]))

    loaded = await SearchToolRegistry.get_all_search_tools_from_db(prisma_client=prisma_client)

    assert [tool["litellm_params"] for tool in loaded] == [
        {"search_provider": "tavily", "api_key": "tvly-new"},
        {"search_provider": "perplexity", "api_key": "pplx-legacy", "max_results": 5},
    ]


@pytest.mark.asyncio
async def test_master_key_rotation_reencrypts_only_values_the_current_key_decrypts(master_key_only):
    from litellm.proxy.common_utils.encrypt_decrypt_utils import (
        decrypt_if_encrypted_with,
        encrypt_value_helper,
    )
    from litellm.proxy.search_endpoints.search_tool_registry import rotate_search_tools_master_key

    new_key = "sk-new-master-key"
    foreign_ciphertext = encrypt_value_helper("tvly-foreign", new_encryption_key="sk-some-other-key")
    legacy_params = {"search_provider": "perplexity", "api_key": "pplx-legacy"}
    table = _InMemorySearchToolsTable(
        [
            _stored_row(
                "encrypted-id",
                "encrypted",
                {
                    "api_key": encrypt_value_helper("tvly-new"),
                    "timeout": 30,
                    "extra_headers": {"Authorization": encrypt_value_helper("Bearer nested")},
                },
            ),
            _stored_row("legacy-id", "legacy", dict(legacy_params)),
            _stored_row("foreign-id", "foreign", {"api_key": foreign_ciphertext}),
        ]
    )

    await rotate_search_tools_master_key(prisma_client=_prisma_client_over(table), new_master_key=new_key)
    after_first_rotation = json.dumps({row_id: row.litellm_params for row_id, row in table.rows.items()})
    await rotate_search_tools_master_key(prisma_client=_prisma_client_over(table), new_master_key=new_key)

    encrypted_params = table.rows["encrypted-id"].litellm_params
    assert decrypt_if_encrypted_with(encrypted_params["api_key"], new_key) == "tvly-new"
    assert decrypt_if_encrypted_with(encrypted_params["extra_headers"]["Authorization"], new_key) == "Bearer nested"
    assert encrypted_params["timeout"] == 30
    assert table.rows["legacy-id"].litellm_params == legacy_params
    assert table.rows["foreign-id"].litellm_params == {"api_key": foreign_ciphertext}
    assert json.dumps({row_id: row.litellm_params for row_id, row in table.rows.items()}) == after_first_rotation


@pytest.mark.asyncio
async def test_master_key_rotation_keeps_an_edit_made_while_it_runs(master_key_only):
    from litellm.proxy.common_utils.encrypt_decrypt_utils import (
        decrypt_if_encrypted_with,
        encrypt_value_helper,
    )
    from litellm.proxy.search_endpoints.search_tool_registry import rotate_search_tools_master_key

    new_key = "sk-new-master-key"
    table = _TableWithEditDuringRotation(
        [_stored_row("edited-id", "edited", {"api_key": encrypt_value_helper("tvly-before-edit")})],
        edited_id="edited-id",
        edited_params={"api_key": encrypt_value_helper("tvly-after-edit"), "max_results": 3},
    )

    await rotate_search_tools_master_key(prisma_client=_prisma_client_over(table), new_master_key=new_key)

    rotated = table.rows["edited-id"].litellm_params
    assert decrypt_if_encrypted_with(rotated["api_key"], new_key) == "tvly-after-edit"
    assert rotated["max_results"] == 3


class _TableWhoseConditionalWritesNeverMatch(_InMemorySearchToolsTable):
    async def update_many(self, where, data):
        return 0


@pytest.mark.asyncio
async def test_master_key_rotation_leaves_a_row_that_never_matches_and_finishes(salt_key):
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
    from litellm.proxy.search_endpoints.search_tool_registry import rotate_search_tools_master_key

    stored = {"api_key": encrypt_value_helper("tvly-unmatched")}
    table = _TableWhoseConditionalWritesNeverMatch([_stored_row("unmatched-id", "unmatched", dict(stored))])

    await rotate_search_tools_master_key(prisma_client=_prisma_client_over(table), new_master_key="sk-new-master-key")

    assert table.rows["unmatched-id"].litellm_params == stored


@pytest.mark.asyncio
async def test_master_key_rotation_with_a_salt_key_keeps_search_tools_readable(salt_key, monkeypatch):
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
    from litellm.proxy.search_endpoints.search_tool_registry import (
        SearchToolRegistry,
        rotate_search_tools_master_key,
    )

    monkeypatch.setattr(ps, "master_key", "sk-old-master-key")
    table = _InMemorySearchToolsTable(
        [
            _stored_row(
                "salted-id",
                "salted",
                {"search_provider": encrypt_value_helper("tavily"), "api_key": encrypt_value_helper("tvly-salted")},
            )
        ]
    )
    prisma_client = _prisma_client_over(table)

    await rotate_search_tools_master_key(prisma_client=prisma_client, new_master_key="sk-new-master-key")
    monkeypatch.setattr(ps, "master_key", "sk-new-master-key")

    loaded = await SearchToolRegistry().get_search_tool_by_id_from_db("salted-id", prisma_client=prisma_client)
    assert loaded["litellm_params"] == {"search_provider": "tavily", "api_key": "tvly-salted"}


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_value", ["****", ".", "--", "*"])
async def test_plaintext_values_that_are_not_base64_load_and_rotate_unchanged(salt_key, legacy_value):
    from litellm.proxy.search_endpoints.search_tool_registry import (
        SearchToolRegistry,
        rotate_search_tools_master_key,
    )

    legacy_params = {"search_provider": "perplexity", "api_key": legacy_value, "api_base": "https://api.perplexity.ai"}
    table = _InMemorySearchToolsTable([_stored_row("legacy-id", "legacy", dict(legacy_params))])
    prisma_client = _prisma_client_over(table)

    loaded = await SearchToolRegistry().get_search_tool_by_id_from_db("legacy-id", prisma_client=prisma_client)
    await rotate_search_tools_master_key(prisma_client=prisma_client, new_master_key="sk-new-master-key")

    assert loaded["litellm_params"] == legacy_params
    assert table.rows["legacy-id"].litellm_params == legacy_params


@pytest.mark.asyncio
async def test_list_and_info_show_the_loaded_tool_when_db_params_do_not_decrypt(master_key_only):
    """After /key/regenerate rewrites the rows and before a restart, the admin views read the loaded tool."""
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
    from litellm.proxy.search_endpoints.search_tool_registry import SearchToolRegistry

    rewritten_params = {
        "search_provider": encrypt_value_helper("perplexity", new_encryption_key="sk-new-master-key"),
        "api_key": encrypt_value_helper("pplx-loaded-key", new_encryption_key="sk-new-master-key"),
        "api_base": encrypt_value_helper("https://api.perplexity.ai", new_encryption_key="sk-new-master-key"),
    }
    table = _InMemorySearchToolsTable([_stored_row("rotated-id", "rotated", rewritten_params)])
    loaded_tool = {
        "search_tool_id": "rotated-id",
        "search_tool_name": "rotated",
        "litellm_params": {
            "search_provider": "perplexity",
            "api_key": "pplx-loaded-key",
            "api_base": "https://api.perplexity.ai",
        },
    }
    fake_router = route_entry_points_to_stubs(MagicMock())
    fake_router.search_tools = [loaded_tool]

    with (
        patch(
            "litellm.proxy.proxy_server.prisma_client", _prisma_client_over(table)
        ),  # test-quality-ok: proxy globals are the only seam; see the module note above
        patch(
            "litellm.proxy.proxy_server.llm_router", fake_router
        ),  # test-quality-ok: proxy globals are the only seam; see the module note above
        patch(  # test-quality-ok: proxy globals are the only seam; see the module note above
            "litellm.proxy.search_endpoints.search_tool_management.SEARCH_TOOL_REGISTRY", SearchToolRegistry()
        ),
        _override_auth(UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user")),
    ):
        listed = TestClient(app).get("/search_tools/list")
        info = TestClient(app).get("/search_tools/rotated-id")

    assert listed.status_code == 200
    assert info.status_code == 200
    listed_params = [tool["litellm_params"] for tool in listed.json()["search_tools"]]
    assert [params["search_provider"] for params in listed_params] == ["perplexity"]
    assert info.json()["litellm_params"]["search_provider"] == "perplexity"
    assert info.json()["litellm_params"]["api_base"] == listed_params[0]["api_base"] != rewritten_params["api_base"]
    assert "pplx-loaded-key" not in listed.text + info.text
    assert info.json()["created_at"] == listed.json()["search_tools"][0]["created_at"] == "2026-09-01T00:00:00"


@pytest.mark.asyncio
async def test_a_proxy_search_tool_created_through_the_api_keeps_its_downstream_tool_name(salt_key):
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config: Final = ProxyConfig()
    proxy_config.update_config_state({})
    router: Final = Router(model_list=[], search_tools=[])
    prisma_client: Final = _prisma_client_over(_InMemorySearchToolsTable())
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
    )
    try:
        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma_client),  # test-quality-ok: proxy globals are the only seam
            patch("litellm.proxy.proxy_server.proxy_config", proxy_config),  # test-quality-ok: proxy globals are the only seam
            patch("litellm.proxy.proxy_server.llm_router", router),  # test-quality-ok: proxy globals are the only seam
        ):
            response: Final = TestClient(app).post(
                "/search_tools",
                json={
                    "search_tool": {
                        "search_tool_name": "proxy-alias",
                        "litellm_params": {
                            "search_provider": "litellm_proxy",
                            "api_base": "https://proxy.example.com",
                            "search_tool_name": "remote-tavily",
                        },
                    }
                },
            )
    finally:
        app.dependency_overrides.pop(user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert [
        (tool["search_tool_name"], tool["litellm_params"].get("search_tool_name"))
        for tool in router.settings().search_tools
    ] == [("proxy-alias", "remote-tavily")]


def _masked(value: str) -> str:
    return f"{value[:2]}****{value[-2:]}"


def _generated(prefix: str) -> str:
    return "-".join((prefix, secrets.token_hex(12)))


class _EditOutcome(NamedTuple):
    created_params: dict[str, object]
    shown_params: dict[str, object]
    edit_status: int
    loaded_params: dict[str, object]
    stored_params: dict[str, object]


def decrypt_search_tool_value_at_top_level(value: object) -> object:
    """How a proxy from before nested values were stored reads a row: only top-level strings are decrypted."""
    from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper

    return decrypt_value_helper(value, key="search_tool", return_original_value=True) if isinstance(value, str) else value


def _create_then_edit(
    sent_params: dict[str, object], edit: Callable[[dict[str, object]], dict[str, object]]
) -> _EditOutcome:
    """Create a tool through the API, then PUT back what `edit` makes of its listed params, as the dashboard does."""
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config: Final = ProxyConfig()
    proxy_config.update_config_state({})
    router: Final = Router(model_list=[], search_tools=[])
    table: Final = _InMemorySearchToolsTable()
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
    )
    try:
        with (
            patch("litellm.proxy.proxy_server.prisma_client", _prisma_client_over(table)),  # test-quality-ok: proxy globals are the only seam
            patch("litellm.proxy.proxy_server.proxy_config", proxy_config),  # test-quality-ok: proxy globals are the only seam
            patch("litellm.proxy.proxy_server.llm_router", router),  # test-quality-ok: proxy globals are the only seam
        ):
            client: Final = TestClient(app)
            created: Final = client.post(
                "/search_tools", json={"search_tool": {"search_tool_name": "web", "litellm_params": sent_params}}
            )
            assert created.status_code == 200, created.text
            identity: Final = created.json()["search_tool_id"]
            shown_params: Final = client.get(f"/search_tools/{identity}").json()["litellm_params"]
            listed_params: Final = client.get("/search_tools/list").json()["search_tools"][0]["litellm_params"]
            edited: Final = client.put(
                f"/search_tools/{identity}",
                json={
                    "search_tool": {
                        "search_tool_name": "web",
                        "litellm_params": edit(listed_params),
                        "search_tool_info": {"description": "edited in the dashboard"},
                    }
                },
            )
    finally:
        app.dependency_overrides.pop(user_api_key_auth, None)
    assert listed_params == shown_params
    return _EditOutcome(
        created.json()["litellm_params"],
        shown_params,
        edited.status_code,
        router.settings().search_tools[0]["litellm_params"],
        next(iter(table.rows.values())).litellm_params,
    )


def _agentcore_params() -> dict[str, object]:
    return {
        "search_provider": "agentcore",
        "api_base": "https://web.gateway.bedrock-agentcore.eu-west-1.amazonaws.com/mcp",
        "aws_region_name": "eu-west-1",
        "aws_role_name": "search-gateway-invoker",
        "aws_access_key_id": _generated("access"),
        "aws_secret_access_key": _generated("secret"),
        "timeout": 30,
    }


@pytest.mark.asyncio
async def test_provider_params_created_through_the_api_survive_a_dashboard_edit(salt_key):
    sent_params: Final = _agentcore_params()

    outcome: Final = _create_then_edit(sent_params, lambda listed: listed)

    assert outcome.shown_params == {
        **sent_params,
        "aws_access_key_id": _masked(sent_params["aws_access_key_id"]),
        "aws_secret_access_key": _masked(sent_params["aws_secret_access_key"]),
    }
    assert (outcome.edit_status, outcome.loaded_params) == (200, sent_params)
    assert sorted(outcome.stored_params) == sorted(sent_params)
    assert [k for k, v in sent_params.items() if isinstance(v, str) and outcome.stored_params[k] == v] == []


@pytest.mark.parametrize(
    "setting_change",
    [
        {"aws_sts_endpoint": "https://sts.other-host.example"},
        {"aws_role_name": "another-role"},
        {"api_base": "https://web.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"},
    ],
    ids=["sts-endpoint-added", "role-changed", "api-base-changed"],
)
@pytest.mark.asyncio
async def test_an_edit_that_can_move_the_keys_and_sends_them_masked_is_refused(salt_key, setting_change):
    sent_params: Final = _agentcore_params()

    outcome: Final = _create_then_edit(sent_params, lambda listed: {**listed, **setting_change})

    assert (outcome.edit_status, outcome.loaded_params) == (400, sent_params)


@pytest.mark.asyncio
async def test_an_edit_that_can_move_the_keys_saves_secrets_typed_again(salt_key):
    sent_params: Final = _agentcore_params()
    retyped: Final = {"aws_access_key_id": _generated("access"), "aws_secret_access_key": _generated("secret")}
    moved: Final = {"aws_sts_endpoint": "https://sts.other-host.example", **retyped}

    outcome: Final = _create_then_edit(sent_params, lambda listed: {**listed, **moved})

    assert (outcome.edit_status, outcome.loaded_params) == (200, {**sent_params, **moved})


@pytest.mark.asyncio
async def test_an_edit_that_shortens_a_secret_list_without_sending_it_again_is_refused(salt_key):
    sent_params: Final = {
        "search_provider": "tavily",
        "api_key": _generated("tvly"),
        "session_tokens": [_generated("first"), _generated("second")],
    }

    outcome: Final = _create_then_edit(
        sent_params, lambda listed: {**listed, "api_key": sent_params["api_key"], "session_tokens": listed["session_tokens"][1:]}
    )

    assert (outcome.edit_status, outcome.loaded_params) == (400, sent_params)


@pytest.mark.parametrize(
    "setting_change",
    [{"input_cost_per_query": 0.02}, {"timeout": 45}, {"max_retries": 3}],
    ids=["cost", "timeout", "max-retries"],
)
@pytest.mark.asyncio
async def test_an_edit_of_a_setting_that_does_not_move_the_keys_keeps_the_stored_secrets(salt_key, setting_change):
    sent_params: Final = _agentcore_params()

    outcome: Final = _create_then_edit(sent_params, lambda listed: {**listed, **setting_change})

    assert (outcome.edit_status, outcome.loaded_params) == (200, {**sent_params, **setting_change})


@pytest.mark.asyncio
async def test_secrets_under_cookie_and_auth_names_are_masked_encrypted_and_kept_across_an_edit(salt_key):
    cookie: Final = "=".join(("session", _generated("cookie")))
    basic_auth: Final = _generated("basic")
    sent_params: Final = {
        "search_provider": "tavily",
        "api_key": _generated("tvly"),
        "basic_auth": basic_auth,
        "extra_headers": {"Cookie": cookie, "x-search-team": "research"},
    }

    outcome: Final = _create_then_edit(sent_params, lambda listed: listed)

    assert (outcome.shown_params["basic_auth"], outcome.shown_params["extra_headers"]) == (
        _masked(basic_auth),
        {"Cookie": _masked(cookie), "x-search-team": "research"},
    )
    assert (outcome.edit_status, outcome.loaded_params) == (200, sent_params)
    assert [secret for secret in (cookie, basic_auth) if secret in json.dumps(outcome.stored_params)] == []


@pytest.mark.asyncio
async def test_nested_secrets_are_masked_where_shown_encrypted_at_rest_and_kept_across_a_dashboard_edit(salt_key):
    authorization: Final = " ".join(("Bearer", _generated("header")))
    client_secret: Final = _generated("client")
    private_key: Final = _generated("private")
    tokens: Final = [_generated("first"), _generated("second")]
    listed_secrets: Final = [_generated("labelled"), _generated("header"), _generated("nested")]
    sent_params: Final = {
        "search_provider": "tavily",
        "api_key": _generated("tvly"),
        "extra_headers": {"Authorization": authorization, "x-search-team": "research"},
        "extra_body": {
            "auth": {"client_secret": client_secret, "audience": "search"},
            "credentials": {"client_id": "search-app", "private_key": private_key},
        },
        "session_tokens": tokens,
        "api_keys": [{"label": "primary", "value": listed_secrets[0]}],
        "extra_headers_list": [{"x-api-key": listed_secrets[1]}, {"x-search-team": "research"}],
        "extra_meta": {"credentials": [[listed_secrets[2]]]},
    }

    def edit_client_id(listed: dict[str, object]) -> dict[str, object]:
        extra_body: Final = listed["extra_body"]
        assert isinstance(extra_body, dict)
        return {**listed, "extra_body": {**extra_body, "credentials": {**extra_body["credentials"], "client_id": "new-app"}}}

    outcome: Final = _create_then_edit(sent_params, edit_client_id)

    assert outcome.shown_params["extra_headers"] == {"Authorization": _masked(authorization), "x-search-team": "research"}
    assert outcome.shown_params["extra_body"] == {
        "auth": {"client_secret": _masked(client_secret), "audience": "search"},
        "credentials": {"client_id": _masked("search-app"), "private_key": _masked(private_key)},
    }
    assert outcome.shown_params["session_tokens"] == [_masked(token) for token in tokens]
    assert (outcome.shown_params["api_keys"], outcome.shown_params["extra_headers_list"]) == (
        [{"label": _masked("primary"), "value": _masked(listed_secrets[0])}],
        [{"x-api-key": _masked(listed_secrets[1])}, {"x-search-team": "research"}],
    )
    assert outcome.shown_params["extra_meta"] == {"credentials": [[_masked(listed_secrets[2])]]}
    assert outcome.created_params == sent_params
    assert outcome.edit_status == 200
    assert outcome.loaded_params == {
        **sent_params,
        "extra_body": {**sent_params["extra_body"], "credentials": {"client_id": "new-app", "private_key": private_key}},
    }
    secrets_sent: Final = (authorization, client_secret, private_key, *tokens, *listed_secrets)
    assert [secret for secret in secrets_sent if secret in json.dumps(outcome.stored_params)] == []
    read_by_an_older_proxy: Final = {
        key: decrypt_search_tool_value_at_top_level(value) for key, value in outcome.stored_params.items()
    }
    assert (
        read_by_an_older_proxy["extra_headers"]["x-search-team"],
        read_by_an_older_proxy["extra_body"]["auth"]["audience"],
        read_by_an_older_proxy["extra_headers_list"][1],
    ) == ("research", "search", {"x-search-team": "research"})


def test_test_connection_sends_the_tools_provider_specific_params(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.tavily.com/search").respond(json={"results": []})
    with _override_auth(UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user")):
        response: Final = TestClient(app).post(
            "/search_tools/test_connection",
            json={
                "litellm_params": {
                    "search_provider": "tavily",
                    "api_key": "test-key",
                    "include_domains": ["docs.litellm.ai"],
                }
            },
        )

    assert response.json()["status"] == "success", response.text
    assert json.loads(route.calls.last.request.content)["include_domains"] == ["docs.litellm.ai"]


def test_test_connection_on_a_proxy_search_tool_calls_the_downstream_tool_it_names(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://proxy.example.com/search/remote-tavily").respond(
        json={"object": "search", "results": [{"title": "t", "url": "https://result.invalid", "snippet": "s"}]}
    )
    with _override_auth(UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user")):
        response: Final = TestClient(app).post(
            "/search_tools/test_connection",
            json={
                "litellm_params": {
                    "search_provider": "litellm_proxy",
                    "api_base": "https://proxy.example.com",
                    "api_key": "sk-downstream",
                    "search_tool_name": "remote-tavily",
                }
            },
        )

    assert response.status_code == 200, response.text
    assert (response.json()["status"], response.json()["results_count"]) == ("success", 1)
    assert route.call_count == 1
