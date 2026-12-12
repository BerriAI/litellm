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
        assert os.path.exists(registry_path), f"Registry file not found at {registry_path}"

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
                assert field in server, f"Server {server.get('name', '?')} missing field '{field}'"

    def test_registry_server_names_are_unique(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        names = [s["name"] for s in data["servers"]]
        assert len(names) == len(set(names)), (
            f"Duplicate server names found: {[n for n in names if names.count(n) > 1]}"
        )

    def test_registry_transport_values_are_valid(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        valid_transports = {"stdio", "http", "sse"}
        for server in data["servers"]:
            assert server["transport"] in valid_transports, (
                f"Server {server['name']} has invalid transport '{server['transport']}'"
            )

    def test_local_launchers_belong_to_catalog_presets(self, registry_path: str) -> None:
        with open(registry_path) as f:
            registry: Final = json.load(f)
        names: Final = {server["name"] for server in registry["servers"]}
        for launcher in registry["stdio_launchers"]:
            assert launcher["name"] in names
            if launcher["args"]:
                assert launcher["command"]

    def test_http_servers_provide_an_endpoint_or_deployment_instructions(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        for server in data["servers"]:
            if server["transport"] in ("http", "sse"):
                assert server.get("url") or (server.get("self_hosted") and server.get("http_setup_url")), server["name"]

    def test_github_preset_requests_repository_access(self, registry_path: str) -> None:
        with open(registry_path) as f:
            registry: Final = json.load(f)
        github: Final = next(server for server in registry["servers"] if server["name"] == "github")
        assert "repo" in github["oauth_client"]["scopes"]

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
        supported: Final = {auth.value for auth in MCPAuth}
        for server in data["servers"]:
            if server["transport"] == "stdio":
                assert "auth_type" not in server, server["name"]
            elif not server.get("self_hosted") or server.get("auth_type") is not None:
                assert server["auth_type"] in supported, server["name"]

    @pytest.mark.parametrize("name", ["notion", "linear", "granola", "attio", "pylon"])
    def test_hosted_oauth_servers_prefill_streamable_http_and_oauth(self, registry_path: str, name: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        entry: Final = next(server for server in data["servers"] if server["name"] == name)
        assert entry["transport"] == "http"
        assert entry["auth_type"] == "oauth2"

    def test_parallel_search_uses_anonymous_streamable_http(self, registry_path: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)

        parallel_search: Final = next(server for server in data["servers"] if server["name"] == "parallel_search")
        # Parallel Search documents anonymous access at this endpoint, checked 2026-12-10.
        # https://docs.parallel.ai/integrations/mcp/search-mcp
        assert parallel_search["url"] == "https://search.parallel.ai/mcp"
        assert parallel_search["transport"] == "http"
        assert parallel_search["auth_type"] == "none"

    def test_well_known_servers_present(self, registry_path):
        """Ensure key well-known MCPs are in the registry."""
        with open(registry_path, "r") as f:
            data = json.load(f)
        names = {s["name"] for s in data["servers"]}
        expected = {"github", "slack", "postgresql", "snowflake", "atlassian", "microsoft_365"}
        missing = expected - names
        assert not missing, f"Missing well-known servers: {missing}"

    def test_microsoft_365_is_a_self_hosted_streamable_http_server(self, registry_path):
        """The Graph server runs next to the proxy in org mode, so the entry must be streamable HTTP at /mcp."""
        with open(registry_path, "r") as f:
            data = json.load(f)
        entry: Final = next(s for s in data["servers"] if s["name"] == "microsoft_365")
        assert entry["transport"] == "http"
        assert entry["self_hosted"] and entry["http_setup_url"]
        assert entry["category"] == "Productivity"
        assert "ms-365-mcp-server" in entry["registry_url"]

    def test_bundled_icons_exist(self, registry_path):
        """Icons served from the proxy's own assets must exist in the dashboard source."""
        with open(registry_path, "r") as f:
            data = json.load(f)
        proxy_dir: Final = os.path.dirname(registry_path)
        source_logos_dir: Final = os.path.join(proxy_dir, "..", "ui", "litellm-dashboard", "public", "assets", "logos")
        logo_prefix: Final = "/ui/assets/logos/"
        bundled: Final = [s for s in data["servers"] if s.get("icon_url", "").startswith(logo_prefix)]
        assert bundled, "at least one registry entry ships its own icon"
        for server in bundled:
            relative_path: Final = server["icon_url"].removeprefix(logo_prefix)
            source: Final = os.path.join(source_logos_dir, relative_path)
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
