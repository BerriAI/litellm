import json
from pathlib import Path
from typing import Final

import pytest
from fastapi import FastAPI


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
