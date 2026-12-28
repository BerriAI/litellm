from __future__ import annotations

import pytest

from litellm.proxy import proxy_server


def switch_discovery(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    """Sets the `enable_resource_discovery` general setting for one test."""
    monkeypatch.setitem(proxy_server.general_settings, "enable_resource_discovery", on)
