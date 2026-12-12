import json
import os
from typing import Final

import pytest


class TestMCPRegistryFile:
    """Tests for the curated MCP registry JSON file."""

    @pytest.fixture
    def registry_path(self):
        return os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "..",
            "..",
            "litellm",
            "proxy",
            "mcp_registry.json",
        )

    def test_registry_file_exists(self, registry_path):
        assert os.path.exists(
            registry_path
        ), f"Registry file not found at {registry_path}"

    def test_registry_file_is_valid_json(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        assert isinstance(data, dict)
        assert "servers" in data

    def test_registry_servers_have_required_fields(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        servers = data["servers"]
        assert len(servers) > 0, "Registry should have at least one server"

        required_fields = ["name", "title", "description", "category", "transport"]
        for server in servers:
            for field in required_fields:
                assert (
                    field in server
                ), f"Server {server.get('name', '?')} missing field '{field}'"

    def test_registry_server_names_are_unique(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        names = [s["name"] for s in data["servers"]]
        assert len(names) == len(
            set(names)
        ), f"Duplicate server names found: {[n for n in names if names.count(n) > 1]}"

    def test_registry_transport_values_are_valid(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        valid_transports = {"stdio", "http", "sse"}
        for server in data["servers"]:
            assert (
                server["transport"] in valid_transports
            ), f"Server {server['name']} has invalid transport '{server['transport']}'"

    def test_stdio_servers_have_command(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        for server in data["servers"]:
            if server["transport"] == "stdio":
                assert (
                    "command" in server and server["command"]
                ), f"stdio server {server['name']} missing 'command'"

    def test_http_servers_have_url(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        for server in data["servers"]:
            if server["transport"] in ("http", "sse"):
                assert (
                    "url" in server and server["url"]
                ), f"HTTP/SSE server {server['name']} missing 'url'"

    def test_linear_uses_streamable_http(self, registry_path):
        """Linear's MCP server should default to streamable HTTP at /mcp, not SSE at /sse."""
        with open(registry_path, "r") as f:
            data = json.load(f)
        linear = next(s for s in data["servers"] if s["name"] == "linear")
        assert linear["transport"] == "http"
        assert linear["url"] == "https://mcp.linear.app/mcp"
        assert "/sse" not in linear["url"]

    def test_auth_type_defaults_are_supported_remote_auth_types(self, registry_path: str) -> None:
        from litellm.types.mcp import MCPAuth

        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        with_auth: Final = tuple(server for server in data["servers"] if "auth_type" in server)
        assert with_auth, "expected at least one catalog entry to carry a default auth_type"
        for server in with_auth:
            assert server["transport"] != "stdio", f"{server['name']} is stdio and takes no auth_type"
            assert server["auth_type"] in {auth.value for auth in MCPAuth}, server["name"]

    @pytest.mark.parametrize(
        "name",
        [
            "atlassian",
            "linear",
            "sentry",
            "slack",
            "notion",
            "granola",
            "attio",
            "pylon",
            "tavily",
            "cloudflare",
            "stripe",
            "supabase",
        ],
    )
    def test_hosted_oauth_servers_prefill_streamable_http_and_oauth(self, registry_path: str, name: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        entry: Final = next(server for server in data["servers"] if server["name"] == name)
        assert entry["transport"] == "http"
        assert entry["auth_type"] == "oauth2"

    def test_parallel_search_uses_anonymous_streamable_http(self, registry_path: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)

        parallel_search: Final = next(
            server for server in data["servers"] if server["name"] == "parallel_search"
        )
        assert parallel_search == {
            "name": "parallel_search",
            "title": "Parallel Search",
            "description": "AI-optimized web search and extraction for agents",
            "icon_url": "https://assets.parallel.ai/dark-parallel-avatar-270.png",
            "category": "Search",
            "registry_url": None,
            "transport": "http",
            # Parallel's MCP quickstart (checked 2026-11-16) names this URL for new installs and says
            # web_search and web_fetch need no API key https://docs.parallel.ai/integrations/mcp/quickstart
            "url": "https://mcp.parallel.ai/mcp",
            "env_vars": [],
        }

    def test_well_known_servers_present(self, registry_path):
        """Ensure key well-known MCPs are in the registry."""
        with open(registry_path, "r") as f:
            data = json.load(f)
        names = {s["name"] for s in data["servers"]}
        expected = {"github", "slack", "sentry", "supabase", "cloudflare", "snowflake", "atlassian", "microsoft_365"}
        missing = expected - names
        assert not missing, f"Missing well-known servers: {missing}"

    def test_registry_has_no_sse_transport(self, registry_path: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        sse_servers: Final = [s["name"] for s in data["servers"] if s["transport"] == "sse"]
        assert sse_servers == [], f"Registry should use streamable HTTP instead of SSE: {sse_servers}"

    def test_microsoft_365_is_a_self_hosted_streamable_http_server(self, registry_path):
        """The Graph server runs next to the proxy in org mode, so the entry must be streamable HTTP at /mcp."""
        with open(registry_path, "r") as f:
            data = json.load(f)
        entry: Final = next(s for s in data["servers"] if s["name"] == "microsoft_365")
        assert entry["transport"] == "http"
        assert entry["url"].endswith("/mcp")
        assert entry["category"] == "Productivity"
        assert "ms-365-mcp-server" in entry["registry_url"]

    def test_bundled_icons_exist(self, registry_path):
        """Icons served from the proxy's own assets must exist in the dashboard source."""
        with open(registry_path, "r") as f:
            data = json.load(f)
        proxy_dir: Final = os.path.dirname(registry_path)
        source_logos_dir: Final = os.path.join(
            proxy_dir, "..", "ui", "litellm-dashboard", "public", "assets", "logos"
        )
        bundled: Final = [s for s in data["servers"] if s.get("icon_url", "").startswith("/ui/assets/logos/")]
        assert bundled, "at least one registry entry ships its own icon"
        for server in bundled:
            file_name: Final = os.path.basename(server["icon_url"])
            source: Final = os.path.join(source_logos_dir, file_name)
            assert os.path.isfile(source), f"{server['name']}: {server['icon_url']} missing from the dashboard source"

    def test_env_vars_structure(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        for server in data["servers"]:
            if "env_vars" in server:
                assert isinstance(server["env_vars"], list)
                for var in server["env_vars"]:
                    assert "name" in var, f"env_var in {server['name']} missing 'name'"


class TestDiscoverEndpointFiltering:
    """Tests for the discover endpoint filtering logic (unit-level)."""

    @pytest.fixture
    def sample_servers(self):
        return [
            {
                "name": "github",
                "title": "GitHub",
                "description": "Repository management",
                "category": "Developer Tools",
                "transport": "http",
                "url": "https://mcp.github.com/sse",
            },
            {
                "name": "slack",
                "title": "Slack",
                "description": "Channel management and messaging",
                "category": "Communication",
                "transport": "stdio",
                "command": "npx",
            },
            {
                "name": "postgresql",
                "title": "PostgreSQL",
                "description": "Query and manage databases",
                "category": "Databases",
                "transport": "stdio",
                "command": "npx",
            },
        ]

    def test_query_filter_by_name(self, sample_servers):
        query = "github"
        q = query.lower()
        result = [
            s
            for s in sample_servers
            if q in s.get("name", "").lower()
            or q in s.get("title", "").lower()
            or q in s.get("description", "").lower()
        ]
        assert len(result) == 1
        assert result[0]["name"] == "github"

    def test_query_filter_by_description(self, sample_servers):
        query = "messaging"
        q = query.lower()
        result = [
            s
            for s in sample_servers
            if q in s.get("name", "").lower()
            or q in s.get("title", "").lower()
            or q in s.get("description", "").lower()
        ]
        assert len(result) == 1
        assert result[0]["name"] == "slack"

    def test_category_filter(self, sample_servers):
        category = "Databases"
        result = [s for s in sample_servers if s.get("category") == category]
        assert len(result) == 1
        assert result[0]["name"] == "postgresql"

    def test_no_filter_returns_all(self, sample_servers):
        assert len(sample_servers) == 3

    def test_query_filter_no_match(self, sample_servers):
        query = "nonexistent"
        q = query.lower()
        result = [
            s
            for s in sample_servers
            if q in s.get("name", "").lower()
            or q in s.get("title", "").lower()
            or q in s.get("description", "").lower()
        ]
        assert len(result) == 0

    def test_categories_extraction(self, sample_servers):
        categories = sorted(set(s.get("category", "Other") for s in sample_servers))
        assert categories == ["Communication", "Databases", "Developer Tools"]


class TestDiscoverEndpointStdioGate:
    @pytest.mark.asyncio
    async def test_hides_stdio_servers_and_stdio_only_categories_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
        from litellm.proxy.management_endpoints.mcp_management_endpoints import (
            discover_mcp_servers,
        )

        monkeypatch.delenv("LITELLM_ENABLE_MCP_STDIO", raising=False)
        admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

        result: Final = await discover_mcp_servers(query=None, category=None, user_api_key_dict=admin)
        servers: Final = result["servers"]
        categories: Final = result["categories"]

        assert len(servers) > 0
        assert all(s["transport"] != "stdio" for s in servers), (
            f"stdio servers leaked when LITELLM_ENABLE_MCP_STDIO is unset: "
            f"{[s['name'] for s in servers if s['transport'] == 'stdio']}"
        )
        server_categories: Final = {s["category"] for s in servers}
        assert set(categories) == server_categories

    @pytest.mark.asyncio
    async def test_includes_stdio_servers_when_enabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
        from litellm.proxy.management_endpoints.mcp_management_endpoints import (
            discover_mcp_servers,
        )

        monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
        admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

        result: Final = await discover_mcp_servers(query=None, category=None, user_api_key_dict=admin)
        servers: Final = result["servers"]

        stdio_servers: Final = [s["name"] for s in servers if s["transport"] == "stdio"]
        assert len(stdio_servers) > 0, "Expected stdio presets to appear when LITELLM_ENABLE_MCP_STDIO=true"
        assert set(result["categories"]) == {s["category"] for s in servers}
