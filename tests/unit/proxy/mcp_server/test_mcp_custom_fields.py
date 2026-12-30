"""
Test suite for MCP server custom fields functionality.

Tests that mcp_info can accept arbitrary custom fields in addition to predefined ones.
"""

import datetime
from collections.abc import Callable
from typing import Any, Dict, Final
from unittest.mock import Mock, patch

import pytest

from litellm.proxy._types import LiteLLM_MCPServerTable

# Add the path to find the modules
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.types.mcp import MCPAuth


class TestMCPCustomFields:
    """Test custom fields functionality in MCP server configuration."""

    async def test_custom_fields_preserved_from_config(self, config_only_mcp_manager_factory):
        """Test that custom fields in mcp_info are preserved when loading from config."""
        manager = config_only_mcp_manager_factory()

        # Mock config with custom fields
        mock_config = {
            "test_server": {
                "url": "http://localhost:3000",
                "transport": "http",
                "auth_type": "bearer_token",
                "authentication_token": "test-token",
                "mcp_info": {
                    "server_name": "Test Server",
                    "description": "A test server",
                    "custom_field_1": "custom_value_1",
                    "custom_field_2": {"nested": "value"},
                    "custom_field_3": ["list", "values"],
                    "priority": 10,
                    "tags": ["production", "api"],
                },
            }
        }

        # Load servers from config
        await manager.load_servers_from_config(mock_config)

        # Get the loaded server
        servers = list(manager.config_mcp_servers.values())
        assert len(servers) == 1

        server = servers[0]
        mcp_info = server.mcp_info

        # Verify standard fields are preserved
        assert mcp_info["server_name"] == "Test Server"
        assert mcp_info["description"] == "A test server"

        # Verify custom fields are preserved
        assert mcp_info["custom_field_1"] == "custom_value_1"
        assert mcp_info["custom_field_2"] == {"nested": "value"}
        assert mcp_info["custom_field_3"] == ["list", "values"]
        assert mcp_info["priority"] == 10
        assert mcp_info["tags"] == ["production", "api"]

    async def test_custom_fields_preserved_from_database(self, config_only_mcp_manager_factory):
        """Test that custom fields in mcp_info are preserved when adding from database."""
        manager = config_only_mcp_manager_factory()

        # Mock database record with custom fields
        mock_server = LiteLLM_MCPServerTable(
            server_id="test-server-id",
            server_name="Test Server",
            alias=None,
            description="A test server",
            url="http://localhost:3000",
            transport="http",
            auth_type=MCPAuth.bearer_token,
            mcp_info={
                "server_name": "Test Server",
                "description": "A test server",
                "custom_db_field": "database_value",
                "metadata": {"source": "database"},
                "version": "1.0.0",
            },
            command=None,
            args=[],
            env={},
            mcp_access_groups=[],
        )

        # Add server to manager
        await manager.add_server(mock_server)

        # Get the added server
        server = manager.get_mcp_server_by_id("test-server-id")
        assert server is not None

        mcp_info = server.mcp_info

        # Verify standard fields are preserved
        assert mcp_info["server_name"] == "Test Server"
        assert mcp_info["description"] == "A test server"

        # Verify custom fields are preserved
        assert mcp_info["custom_db_field"] == "database_value"
        assert mcp_info["metadata"] == {"source": "database"}
        assert mcp_info["version"] == "1.0.0"

    @pytest.mark.parametrize("unset_description", [None, ""])
    async def test_updated_description_is_listed_when_mcp_info_description_is_unset(
        self, config_only_mcp_manager_factory, unset_description
    ):
        manager = config_only_mcp_manager_factory()
        server = LiteLLM_MCPServerTable(
            server_id="test-server-id",
            server_name="Test Server",
            description=None,
            url="http://localhost:3000",
            transport="http",
            auth_type=MCPAuth.none,
            mcp_info={"server_name": "Test Server", "description": unset_description},
        )

        await manager.add_server(server)
        await manager.update_server(server.model_copy(update={"description": "Updated description"}))

        listed_servers = await manager.get_all_mcp_servers_unfiltered()
        assert [listed.description for listed in listed_servers] == ["Updated description"]
        assert [listed.mcp_info["description"] for listed in listed_servers] == [unset_description]

    async def test_empty_mcp_info_handled_gracefully(self, config_only_mcp_manager_factory):
        """Test that empty or missing mcp_info is handled gracefully."""
        manager = config_only_mcp_manager_factory()

        # Config with empty mcp_info
        mock_config = {
            "test_server": {
                "url": "http://localhost:3000",
                "transport": "http",
                "mcp_info": {},
            }
        }

        await manager.load_servers_from_config(mock_config)

        servers = list(manager.config_mcp_servers.values())
        assert len(servers) == 1

        server = servers[0]
        mcp_info = server.mcp_info

        # Should have default server_name
        assert mcp_info["server_name"] == "test_server"

    async def test_missing_mcp_info_creates_defaults(self, config_only_mcp_manager_factory):
        """Test that missing mcp_info creates appropriate defaults."""
        manager = config_only_mcp_manager_factory()

        # Config without mcp_info
        mock_config = {
            "test_server": {
                "url": "http://localhost:3000",
                "transport": "http",
                "description": "Server description",
            }
        }

        await manager.load_servers_from_config(mock_config)

        servers = list(manager.config_mcp_servers.values())
        assert len(servers) == 1

        server = servers[0]
        mcp_info = server.mcp_info

        # Should have default server_name and description from config
        assert mcp_info["server_name"] == "test_server"
        assert mcp_info["description"] == "Server description"

    async def test_config_description_fallback(self, config_only_mcp_manager_factory):
        """Test that description from config level is used as fallback."""
        manager = config_only_mcp_manager_factory()

        # Config with description at server level but not in mcp_info
        mock_config = {
            "test_server": {
                "url": "http://localhost:3000",
                "transport": "http",
                "description": "Config level description",
                "mcp_info": {"custom_field": "custom_value"},
            }
        }

        await manager.load_servers_from_config(mock_config)

        servers = list(manager.config_mcp_servers.values())
        server = servers[0]
        mcp_info = server.mcp_info

        # Should use config level description as fallback
        assert mcp_info["description"] == "Config level description"
        assert mcp_info["custom_field"] == "custom_value"

    @pytest.mark.parametrize("unset_description", [None, ""])
    async def test_config_description_fallback_when_mcp_info_description_is_unset(
        self, config_only_mcp_manager_factory, unset_description
    ):
        manager = config_only_mcp_manager_factory()

        await manager.load_servers_from_config(
            {
                "test_server": {
                    "url": "http://localhost:3000",
                    "transport": "http",
                    "description": "Config level description",
                    "mcp_info": {"description": unset_description},
                }
            }
        )

        listed_servers = await manager.get_all_mcp_servers_unfiltered()
        assert [listed.description for listed in listed_servers] == ["Config level description"]
        assert [listed.mcp_info["description"] for listed in listed_servers] == [unset_description]

    @pytest.mark.parametrize(
        ("raw_description", "listed_description"),
        [
            (2024, "2024"),
            (True, "True"),
            (1.5, "1.5"),
            (datetime.date(2024, 1, 2), "2024-01-02"),
            (["a"], "['a']"),
            (b"hello", "hello"),
            (b"caf\xff", "caf\ufffd"),
        ],
    )
    @pytest.mark.parametrize("mcp_info", [None, {"description": "Nested description"}])
    async def test_non_text_config_description_loads_and_lists_as_text(
        self,
        config_only_mcp_manager_factory: Callable[[], MCPServerManager],
        raw_description: object,
        listed_description: str,
        mcp_info: dict[str, str] | None,
    ) -> None:
        manager: Final = config_only_mcp_manager_factory()

        await manager.load_servers_from_config(
            {
                "test_server": {
                    "url": "http://localhost:3000",
                    "transport": "http",
                    "description": raw_description,
                    **({"mcp_info": mcp_info} if mcp_info else {}),
                }
            }
        )

        listed_servers: Final = await manager.get_all_mcp_servers_unfiltered()
        expected: Final = mcp_info["description"] if mcp_info else listed_description
        assert [listed.description for listed in listed_servers] == [expected]

    async def test_mcp_info_description_takes_precedence(self, config_only_mcp_manager_factory):
        """Test that description in mcp_info takes precedence over config level."""
        manager = config_only_mcp_manager_factory()

        # Config with description at both levels
        mock_config = {
            "test_server": {
                "url": "http://localhost:3000",
                "transport": "http",
                "description": "Config level description",
                "mcp_info": {
                    "description": "MCP info description",
                    "custom_field": "custom_value",
                },
            }
        }

        await manager.load_servers_from_config(mock_config)

        servers = list(manager.config_mcp_servers.values())
        server = servers[0]
        mcp_info = server.mcp_info

        # Should use mcp_info description, not config level
        assert mcp_info["description"] == "MCP info description"
        assert mcp_info["custom_field"] == "custom_value"
