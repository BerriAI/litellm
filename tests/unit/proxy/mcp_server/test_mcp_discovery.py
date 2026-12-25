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

    def test_registry_servers_have_required_fields(self, registry_path: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        servers: Final = data["servers"]
        assert len(servers) > 0, "Registry should have at least one server"

        required_fields: Final = ("name", "title", "description", "category", "transport")
        for server in servers:
            assert isinstance(server, dict), server
            for field in required_fields:
                value = server.get(field)
                assert isinstance(value, str) and value.strip(), f"Server {server.get('name', '?')} invalid {field}"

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
        ["notion", "linear", "granola", "attio", "pylon", "figma", "vercel", "pagerduty", "canva", "neon", "thine"],
    )
    def test_hosted_oauth_servers_prefill_streamable_http_and_oauth(self, registry_path: str, name: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        entry: Final = next(server for server in data["servers"] if server["name"] == name)
        assert entry["transport"] == "http"
        assert entry["auth_type"] == "oauth2"

    def test_thine_catalog_entry(self, registry_path: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        entry: Final = next(server for server in data["servers"] if server["name"] == "thine")
        assert entry["title"] == "Thine"
        assert entry["description"] == "Search recorded conversations, meeting notes and transcripts in Thine."
        assert entry["icon_url"] == "/ui/assets/logos/mcp/thine.png"
        assert entry["category"] == "Productivity"
        assert entry["registry_url"] == "https://registry.modelcontextprotocol.io/servers/io.github.foyer-work%2Fthine"
        assert entry["transport"] == "http"
        assert entry["url"] == "https://mcp.thine.com/mcp"
        assert entry["auth_type"] == "oauth2"
        assert entry["env_vars"] == []
        assert "oauth2_flow" not in entry

    def test_stdio_servers_do_not_launch_unpublished_anthropic_packages(self, registry_path: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        unpublished: Final = {
            server["name"]
            for server in data["servers"]
            if any(arg.startswith("@anthropic/mcp-server-") for arg in server.get("args", []))
        }
        # The @anthropic/mcp-server-* names were never published to npm. Source, checked 2026-12-27:
        # https://registry.npmjs.org/@anthropic%2fmcp-server-mongodb returns 404, as does every other name it replaced.
        assert not unpublished

    def test_hosted_servers_use_https(self, registry_path: str) -> None:
        with open(registry_path, "r") as f:
            data: Final = json.load(f)
        hosted: Final = tuple(
            server for server in data["servers"] if server["transport"] != "stdio" and not server.get("self_hosted")
        )
        assert hosted
        for server in hosted:
            assert server["url"].startswith("https://"), server["name"]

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
            source: Final = os.path.join(source_logos_dir, server["icon_url"].removeprefix("/ui/assets/logos/"))
            assert os.path.isfile(source), f"{server['name']}: {server['icon_url']} missing from the dashboard source"

    def test_env_vars_structure(self, registry_path):
        with open(registry_path, "r") as f:
            data = json.load(f)
        for server in data["servers"]:
            if "env_vars" in server:
                assert isinstance(server["env_vars"], list)
                for var in server["env_vars"]:
                    assert "name" in var, f"env_var in {server['name']} missing 'name'"


_SAMPLE_REGISTRY: Final = {
    "servers": [
        {
            "name": "slack",
            "title": "Slack",
            "description": "Send messages and read channels",
            "category": "Communication",
            "deployment_mode": "remote",
            "transport": "http",
            "url": "https://mcp.slack.com/mcp",
        },
        {
            "name": "linear",
            "title": "Linear",
            "description": "Manage issues and projects",
            "category": "Productivity",
            "deployment_mode": "remote",
            "transport": "http",
            "url": "https://mcp.linear.app/mcp",
        },
        {
            "name": "postgres_local",
            "title": "PostgreSQL Local",
            "description": "Query a local Postgres database",
            "category": "Databases",
            "deployment_mode": "self_hosted",
            "transport": "stdio",
            "command": "npx",
        },
    ]
}


class TestMCPDiscoverEndpoint:
    """Tests for GET /v1/mcp/discover auth and deployment_mode filtering."""

    @staticmethod
    def _build_client(monkeypatch: pytest.MonkeyPatch, user_role: str | None = "internal_user"):
        from fastapi import FastAPI, HTTPException
        from fastapi.testclient import TestClient

        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
        from litellm.proxy.management_endpoints import mcp_management_endpoints

        monkeypatch.setattr(mcp_management_endpoints, "load_mcp_catalog", lambda: _SAMPLE_REGISTRY)

        app: Final = FastAPI()
        app.include_router(mcp_management_endpoints.router)

        if user_role is None:

            async def _reject_auth() -> UserAPIKeyAuth:
                raise HTTPException(status_code=401, detail="Authentication required")

            app.dependency_overrides[user_api_key_auth] = _reject_auth
        else:

            async def _allow_auth() -> UserAPIKeyAuth:
                return UserAPIKeyAuth(user_id="user-1", user_role=user_role)

            app.dependency_overrides[user_api_key_auth] = _allow_auth

        return TestClient(app)

    @pytest.mark.parametrize("role", ["internal_user", "internal_user_viewer", "customer", "proxy_admin"])
    def test_any_authenticated_role_can_access_discover(self, monkeypatch: pytest.MonkeyPatch, role: str) -> None:
        client: Final = self._build_client(monkeypatch, user_role=role)
        response: Final = client.get("/v1/mcp/discover")
        assert response.status_code == 200, response.text
        body: Final = response.json()
        assert [s["name"] for s in body["servers"]] == ["slack", "linear", "postgres_local"]
        assert body["categories"] == ["Communication", "Databases", "Productivity"]

    def test_unauthenticated_request_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client: Final = self._build_client(monkeypatch, user_role=None)
        response: Final = client.get("/v1/mcp/discover")
        assert response.status_code == 401, response.text

    def test_deployment_mode_remote_filters_servers_and_categories(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client: Final = self._build_client(monkeypatch)
        response: Final = client.get("/v1/mcp/discover", params={"deployment_mode": "remote"})
        assert response.status_code == 200, response.text
        body: Final = response.json()
        assert [s["name"] for s in body["servers"]] == ["slack", "linear"]
        assert body["categories"] == ["Communication", "Productivity"]

    def test_deployment_mode_self_hosted_filters_servers_and_categories(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client: Final = self._build_client(monkeypatch)
        response: Final = client.get("/v1/mcp/discover", params={"deployment_mode": "self_hosted"})
        assert response.status_code == 200, response.text
        body: Final = response.json()
        assert [s["name"] for s in body["servers"]] == ["postgres_local"]
        assert body["categories"] == ["Databases"]

    def test_deployment_mode_combines_with_query_and_category(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client: Final = self._build_client(monkeypatch)
        response: Final = client.get(
            "/v1/mcp/discover",
            params={"deployment_mode": "remote", "query": "slack", "category": "Communication"},
        )
        assert response.status_code == 200, response.text
        body: Final = response.json()
        assert [s["name"] for s in body["servers"]] == ["slack"]
        assert body["categories"] == ["Communication", "Productivity"]

    def test_invalid_deployment_mode_returns_422(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client: Final = self._build_client(monkeypatch)
        response: Final = client.get("/v1/mcp/discover", params={"deployment_mode": "invalid"})
        assert response.status_code == 422, response.text

    def test_shipped_registry_partitions_cleanly_by_deployment_mode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from litellm.proxy.management_endpoints import mcp_management_endpoints
        from litellm.proxy.mcp_server.mcp_catalog import load_mcp_catalog

        client: Final = self._build_client(monkeypatch)
        monkeypatch.setattr(mcp_management_endpoints, "load_mcp_catalog", load_mcp_catalog)

        all_resp: Final = client.get("/v1/mcp/discover")
        remote_resp: Final = client.get("/v1/mcp/discover", params={"deployment_mode": "remote"})
        self_hosted_resp: Final = client.get("/v1/mcp/discover", params={"deployment_mode": "self_hosted"})

        assert all_resp.status_code == 200, all_resp.text
        assert remote_resp.status_code == 200, remote_resp.text
        assert self_hosted_resp.status_code == 200, self_hosted_resp.text

        all_names: Final = {s["name"] for s in all_resp.json()["servers"]}
        remote_names: Final = {s["name"] for s in remote_resp.json()["servers"]}
        self_hosted_names: Final = {s["name"] for s in self_hosted_resp.json()["servers"]}

        assert remote_names, "expected non-empty remote catalog from shipped registry"
        assert self_hosted_names, "expected non-empty self_hosted catalog from shipped registry"
        assert remote_names.isdisjoint(self_hosted_names)
        assert remote_names | self_hosted_names == all_names

    def test_shipped_registry_discovers_thine_as_remote_productivity(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from litellm.proxy.management_endpoints import mcp_management_endpoints
        from litellm.proxy.mcp_server.mcp_catalog import load_mcp_catalog

        client: Final = self._build_client(monkeypatch)
        monkeypatch.setattr(mcp_management_endpoints, "load_mcp_catalog", load_mcp_catalog)

        response: Final = client.get("/v1/mcp/discover", params={"query": "thine"})
        assert response.status_code == 200, response.text
        body: Final = response.json()
        assert [s["name"] for s in body["servers"]] == ["thine"]
        entry: Final = body["servers"][0]
        assert entry["url"] == "https://mcp.thine.com/mcp"
        assert entry["transport"] == "http"
        assert entry["auth_type"] == "oauth2"
        assert entry["category"] == "Productivity"
        assert entry["icon_url"] == "/ui/assets/logos/mcp/thine.png"
        assert entry["one_click"] is True

        remote: Final = client.get(
            "/v1/mcp/discover", params={"category": "Productivity", "deployment_mode": "remote"}
        )
        assert remote.status_code == 200, remote.text
        assert "thine" in {s["name"] for s in remote.json()["servers"]}

    def test_fallback_classifies_loopback_http_as_self_hosted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from litellm.proxy.management_endpoints import mcp_management_endpoints

        client: Final = self._build_client(monkeypatch)
        monkeypatch.setattr(
            mcp_management_endpoints,
            "load_mcp_catalog",
            lambda: {
                "servers": [
                    {
                        "name": "local_http",
                        "title": "Local HTTP",
                        "description": "Self-hosted HTTP server",
                        "category": "Communication",
                        "transport": "http",
                        "url": "http://localhost:3000/mcp",
                    },
                    {
                        "name": "hosted_http",
                        "title": "Hosted HTTP",
                        "description": "Vendor-hosted HTTP server",
                        "category": "Communication",
                        "transport": "http",
                        "url": "https://mcp.example.com/mcp",
                    },
                ]
            },
        )

        remote_resp: Final = client.get("/v1/mcp/discover", params={"deployment_mode": "remote"})
        self_hosted_resp: Final = client.get("/v1/mcp/discover", params={"deployment_mode": "self_hosted"})

        assert [s["name"] for s in remote_resp.json()["servers"]] == ["hosted_http"]
        assert [s["name"] for s in self_hosted_resp.json()["servers"]] == ["local_http"]

    def test_route_checks_allow_get_discover_for_llm_api_routes_and_non_admins(self) -> None:
        from fastapi import HTTPException
        from starlette.requests import Request

        from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
        from litellm.proxy.auth.route_checks import RouteChecks

        get_request: Final = Request({"type": "http", "method": "GET", "path": "/v1/mcp/discover", "headers": []})
        post_request: Final = Request({"type": "http", "method": "POST", "path": "/v1/mcp/discover", "headers": []})
        key: Final = UserAPIKeyAuth(user_id="user-1", allowed_routes=["llm_api_routes"])

        assert RouteChecks.assert_key_allowed_routes_grant(
            route="/v1/mcp/discover", valid_token=key, request=get_request
        )
        with pytest.raises(HTTPException) as exc_info:
            RouteChecks.assert_key_allowed_routes_grant(
                route="/v1/mcp/discover", valid_token=key, request=post_request
            )
        assert exc_info.value.status_code == 403

        for role in (
            LitellmUserRoles.INTERNAL_USER,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
            LitellmUserRoles.CUSTOMER,
        ):
            RouteChecks.non_proxy_admin_allowed_routes_check(
                user_obj=None,
                _user_role=role.value,
                route="/v1/mcp/discover",
                request=get_request,
                valid_token=key,
                request_data={},
            )
