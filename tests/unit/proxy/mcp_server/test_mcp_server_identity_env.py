"""Regression tests for the configurable MCP gateway identity.

``LITELLM_MCP_SERVER_NAME`` and ``LITELLM_MCP_SERVER_DESCRIPTION`` are read from
the environment at import time in
``litellm.proxy.mcp_server.utils`` and must flow through to every
consumer, including the well-known registry entry built in
``mcp_management_endpoints``. The env values are reloaded into the modules and
restored afterwards so the override does not leak into other tests.
"""

import contextlib
import importlib
import os

import pytest

pytest.importorskip("mcp")

UTILS_MODULE = "litellm.proxy.mcp_server.utils"
MGMT_MODULE = "litellm.proxy.management_endpoints.mcp_management_endpoints"


@contextlib.contextmanager
def _env_and_reload(**env):
    saved = {key: os.environ.get(key) for key in env}
    utils_module = importlib.import_module(UTILS_MODULE)
    mgmt_module = importlib.import_module(MGMT_MODULE)
    # Restore pre-reload module attributes afterwards instead of reloading again:
    # a reload re-creates the module's classes, breaking exception identity for
    # modules that imported them earlier
    snapshots = {module: dict(vars(module)) for module in (utils_module, mgmt_module)}

    def _apply_env(values):
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _reload():
        utils = importlib.reload(utils_module)
        mgmt = importlib.reload(mgmt_module)
        return utils, mgmt

    try:
        _apply_env(env)
        yield _reload()
    finally:
        _apply_env(saved)
        for module, snapshot in snapshots.items():
            for key in [key for key in vars(module) if key not in snapshot]:
                delattr(module, key)
            vars(module).update(snapshot)


def test_defaults_used_when_env_unset():
    with _env_and_reload(
        LITELLM_MCP_SERVER_NAME=None, LITELLM_MCP_SERVER_DESCRIPTION=None
    ) as (utils, _mgmt):
        assert utils.LITELLM_MCP_SERVER_NAME == "litellm-mcp-server"
        assert utils.LITELLM_MCP_SERVER_DESCRIPTION == "MCP Server for LiteLLM"


def test_env_overrides_server_identity():
    with _env_and_reload(
        LITELLM_MCP_SERVER_NAME="acme-gateway",
        LITELLM_MCP_SERVER_DESCRIPTION="Acme internal MCP gateway",
    ) as (utils, _mgmt):
        assert utils.LITELLM_MCP_SERVER_NAME == "acme-gateway"
        assert utils.LITELLM_MCP_SERVER_DESCRIPTION == "Acme internal MCP gateway"


def test_env_override_propagates_to_registry_entry():
    with _env_and_reload(
        LITELLM_MCP_SERVER_NAME="acme-gateway",
        LITELLM_MCP_SERVER_DESCRIPTION="Acme internal MCP gateway",
    ) as (_utils, mgmt):
        entry = mgmt._build_builtin_registry_entry("http://localhost:4000")

    assert entry["name"] == "acme-gateway"
    assert entry["title"] == "acme-gateway"
    assert entry["description"] == "Acme internal MCP gateway"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scoped,logo,expected",
    [
        (True, "https://example.org/icon.png", ["https://example.org/icon.png"]),
        (False, "https://example.org/icon.png", []),
        (True, "http://example.org/icon.png", []),
        (True, "https://user@example.org/icon.png", []),
        (True, "https://[", []),
        (True, None, []),
    ],
)
async def test_only_named_server_advertises_its_https_logo(monkeypatch, scoped, logo, expected):
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.mcp_server import server as gateway

    upstream = Mock(alias="demo", mcp_info={"logo_url": logo}, instructions="Demo")
    monkeypatch.setattr(gateway.operations, "get_usable_mcp_servers", AsyncMock(return_value=[upstream]))
    monkeypatch.setattr(
        gateway.operations.global_mcp_server_manager, "ensure_upstream_initialize_instructions_cached", AsyncMock()
    )
    original = gateway.server.create_initialization_options().icons
    async with gateway._gateway_initialize_instructions_request_scope(None, ["demo"], None, scoped):
        options = gateway.server.create_initialization_options()
        assert [str(icon.src) for icon in options.icons or []] == expected
    assert gateway.server.create_initialization_options().icons == original
