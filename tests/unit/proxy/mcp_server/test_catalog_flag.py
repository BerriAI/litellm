from __future__ import annotations

from typing import Final

import pytest

from litellm.proxy.mcp_server.catalog_flag import mcp_catalog_enabled
from litellm.proxy.mcp_server.mcp_catalog import load_mcp_catalog

_VARIABLE: Final = "LITELLM_ENABLE_MCP_CATALOG"


@pytest.mark.parametrize("value", [None, "", "false", "1", "yes"])
def test_the_shipped_catalog_is_served_unless_the_variable_says_true(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(_VARIABLE, value)

    servers: Final = load_mcp_catalog()["servers"]

    assert mcp_catalog_enabled() is False
    assert len(servers) == 36
    assert not any(server.get("preview") or server.get("oauth_client") for server in servers)


def test_the_switch_serves_the_preview_entries_once_each(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_VARIABLE, "true")

    names: Final = [server["name"] for server in load_mcp_catalog()["servers"]]

    assert len(names) == len(set(names)) > 36
