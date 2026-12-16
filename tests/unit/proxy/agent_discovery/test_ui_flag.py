from collections.abc import Mapping
from typing import Final

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy.discovery_endpoints.ui_discovery_endpoints import router


@pytest.mark.parametrize("path", ["/.well-known/litellm-ui-config", "/litellm/.well-known/litellm-ui-config"])
@pytest.mark.parametrize(
    ("settings", "available", "disabled", "expected"),
    [
        ({}, True, False, False),
        ({"show_discovery_tab": False}, True, False, False),
        ({"show_discovery_tab": "true"}, True, False, False),
        ({"show_discovery_tab": True}, False, False, False),
        ({"show_discovery_tab": True}, True, True, False),
        ({"show_discovery_tab": True}, True, False, True),
    ],
)
def test_agent_discovery_tab_requires_opt_in_and_a_running_store(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    settings: Mapping[str, object],
    available: bool,
    disabled: bool,
    expected: bool,
) -> None:
    import litellm.proxy.proxy_server

    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", settings)
    monkeypatch.setenv("DISABLE_ADMIN_UI", str(disabled))
    app: Final = FastAPI()
    app.include_router(router)
    if available:
        app.state.discovery = object()
    response: Final = TestClient(app).get(path)
    assert response.status_code == 200
    assert response.json()["agent_discovery_enabled"] is expected
