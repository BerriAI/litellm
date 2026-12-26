import json
from collections.abc import Mapping
from pathlib import Path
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
    body: Final = response.json()
    assert ("agent_discovery_enabled" in body, body.get("agent_discovery_enabled")) == (
        expected,
        True if expected else None,
    )


@pytest.mark.parametrize("enabled", [True, False])
async def test_startup_tries_discovery_only_when_enabled_even_without_a_database(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture, enabled: bool
) -> None:
    from litellm._logging import verbose_proxy_logger
    from litellm.proxy import proxy_server

    config: Final = tmp_path / "config.yaml"
    config.write_text(json.dumps({"model_list": [], "general_settings": {"enable_resource_discovery": enabled}}))
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("LITELLM_DANGEROUSLY_PERMIT_WEAK_OR_UNSET_MASTER_KEY", "true")
    monkeypatch.setenv("WORKER_CONFIG", str(config))
    async with proxy_server.proxy_startup_event(FastAPI()):
        assert ("Discovery is off. Check DATABASE_URL" in caplog.text) is enabled
