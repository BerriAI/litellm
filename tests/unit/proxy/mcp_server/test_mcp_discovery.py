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

    @pytest.mark.parametrize("name", ["notion", "linear", "granola", "attio", "pylon"])
    def test_hosted_oauth_servers_prefill_streamable_http_and_oauth(self, registry_path: str, name: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        entry: Final = next(server for server in data["servers"] if server["name"] == name)
        assert entry["transport"] == "http"
        assert entry["auth_type"] == "oauth2"

    def test_parallel_search_uses_streamable_http_with_oauth2(self, registry_path: str) -> None:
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
            "category": "Search & Web",
            "deployment_mode": "remote",
            "registry_url": None,
            "transport": "http",
            "url": "https://mcp.parallel.ai/mcp",
            "auth_type": "oauth2",
            "oauth_mode": "dcr",
            "env_vars": [],
        }

    def test_well_known_servers_present(self, registry_path):
        """Ensure key well-known MCPs are in the registry."""
        with open(registry_path, "r") as f:
            data = json.load(f)
        names = {s["name"] for s in data["servers"]}
        expected = {
            "github",
            "slack",
            "postgresql",
            "snowflake",
            "atlassian",
            "microsoft_365",
            "google_docs",
            "google_drive",
            "google_sheets",
            "google_slides",
            "gmail",
            "google_calendar",
        }
        missing = expected - names
        assert not missing, f"Missing well-known servers: {missing}"

    def test_microsoft_365_is_a_streamable_http_server(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        entry: Final = next(s for s in data["servers"] if s["name"] == "microsoft_365")
        assert entry["transport"] == "http"
        assert entry["url"].endswith("/mcp")
        assert entry["category"] == "Communication & Meetings"
        assert entry["deployment_mode"] == "remote"
        assert "ms-365-mcp-server" in entry["registry_url"]

    def test_no_nonexistent_anthropic_stdio_packages(self, registry_path: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        broken: Final = [
            server["name"]
            for server in data["servers"]
            if any("@anthropic/mcp-server-" in str(arg) for arg in server.get("args", []))
        ]
        assert broken == [], f"Registry contains non-existent @anthropic/mcp-server-* packages: {broken}"

    def test_deployment_mode_and_oauth_mode_metadata(self, registry_path: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        servers: Final = data["servers"]
        valid_deployment_modes: Final = {"remote", "self_hosted"}
        valid_oauth_modes: Final = {"dcr", "pre_registered", "byok", "none"}

        for server in servers:
            mode: Final = server.get("deployment_mode")
            assert mode in valid_deployment_modes, f"{server['name']} has invalid deployment_mode {mode!r}"
            if server["transport"] == "stdio":
                assert mode == "self_hosted", f"stdio server {server['name']} must be self_hosted"
            else:
                assert mode == "remote", f"HTTP/SSE server {server['name']} must be remote"
                assert server.get("oauth_mode") in valid_oauth_modes, (
                    f"{server['name']} has invalid oauth_mode {server.get('oauth_mode')!r}"
                )

        remote_count: Final = sum(1 for s in servers if s["deployment_mode"] == "remote")
        self_hosted_count: Final = sum(1 for s in servers if s["deployment_mode"] == "self_hosted")
        assert len(servers) == 62
        assert remote_count == 55
        assert self_hosted_count == 7

    def test_stdio_servers_pin_package_versions_and_have_registry_url(self, registry_path: str) -> None:
        import re

        with open(registry_path, "r") as f:
            data: Final = json.load(f)

        npx_pin: Final = re.compile(r"@\d+\.\d+\.\d+")
        uvx_pin: Final = re.compile(r"==\d+\.\d+\.\d+")

        for server in data["servers"]:
            if server["transport"] != "stdio":
                continue
            assert server.get("registry_url"), f"stdio server {server['name']} missing registry_url"
            args: Final = [str(a) for a in server.get("args", [])]
            assert not any("@latest" in a for a in args), f"stdio server {server['name']} uses unpinned @latest"
            if server["command"] == "npx":
                assert any(npx_pin.search(a) for a in args), f"npx server {server['name']} must pin an exact version"
            elif server["command"] == "uvx":
                assert any(uvx_pin.search(a) for a in args), f"uvx server {server['name']} must pin an exact version"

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
