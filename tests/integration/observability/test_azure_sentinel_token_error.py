import json
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, wire_server

pytestmark: Final = pytest.mark.shares_worker_state

_TENANT: Final = "lit5295-tenant"
_AADSTS: Final = (
    f"AADSTS90038: Tenant '{_TENANT}' request is being redirected to the National Cloud 'MicrosoftOnline.COM'."
)
_TOKEN_FAILURE: Final = "Azure Sentinel OAuth token API error"


def _entra(request: Request) -> Reply:
    if request.target == f"/{_TENANT}/oauth2/v2.0/token":
        return Reply(
            status=400,
            body=json.dumps(
                {"error": "invalid_request", "error_description": _AADSTS, "error_codes": [90038]}
            ).encode(),
        )
    return Reply(status=204, body=b"")


def test_entra_token_rejection_logs_the_aadsts_body(gateway: Gateway, tmp_path: Path) -> None:
    with wire_server(_entra) as entra:
        base: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        settings: Final = {
            **base["litellm_settings"],
            "callbacks": ["azure_sentinel"],
            "DEFAULT_FLUSH_INTERVAL_SECONDS": 1,
        }
        path: Final = tmp_path / "azure-sentinel.yaml"
        path.write_text(yaml.safe_dump({**base, "litellm_settings": settings}))
        with (
            owned_proxy_process(
                gateway,
                tmp_path,
                {
                    "AZURE_SENTINEL_AUTHORITY_HOST": entra.url,
                    "AZURE_SENTINEL_ENDPOINT": entra.url,
                    "AZURE_SENTINEL_DCR_IMMUTABLE_ID": "dcr-lit5295",
                    "AZURE_SENTINEL_TENANT_ID": _TENANT,
                    "AZURE_SENTINEL_CLIENT_ID": "lit5295-client",
                    "AZURE_SENTINEL_CLIENT_SECRET": "lit5295-secret",
                },
                config=path,
            ) as owned,
            owned.gateway.scenario() as scenario,
        ):
            model: Final = scenario.model()
            response: Final = owned.gateway.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": "hi"}]},
                key=scenario.key(models=[model]),
            )
            assert response.status_code == 200, response.text
            log: Final = eventually(lambda: owned.log.read_text(), lambda text: _TOKEN_FAILURE in text, seconds=30)

    failure: Final = next(line for line in log.splitlines() if _TOKEN_FAILURE in line)
    assert "status_code=400" in failure, failure
    assert _AADSTS in failure, failure
