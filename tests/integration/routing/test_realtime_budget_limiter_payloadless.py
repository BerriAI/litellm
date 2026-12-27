import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
import yaml
from integration._support.client import (
    Gateway,
    JsonValue,
    eventually,
    gateway_from_environment,
    object_value,
)
from integration._support.process import OwnedProxy, graceful_stop_seconds, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server

_REALTIME_MODEL: Final = "gpt-realtime"
_CONTROL_MODEL: Final = "gpt-4o-mini"
_API_KEY: Final = "synthetic-openai-key"
_UPSTREAM_URL_PLACEHOLDER: Final = "upstream-url"

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)


def _respond(request: Request) -> Reply:
    target: Final = request.target.split("?", 1)[0]
    if target.endswith("/realtime/client_secrets"):
        payload: Final = json.dumps(
            {
                "value": "synthetic-client-secret-value",
                "expires_at": 1893456000,
                "session": {"id": "sess_synthetic", "type": "realtime", "model": _REALTIME_MODEL},
            }
        ).encode()
        return Reply(status=200, body=payload, headers={"content-type": "application/json"})
    if target.endswith("/realtime/transcription_sessions"):
        payload = json.dumps(
            {
                "id": "tsess_synthetic",
                "client_secret": {"value": "synthetic-transcription-secret", "expires_at": 1893456000},
                "input_audio_transcription": {"model": _REALTIME_MODEL},
            }
        ).encode()
        return Reply(status=200, body=payload, headers={"content-type": "application/json"})
    if target.endswith("/chat/completions"):
        payload = json.dumps(
            {
                "id": "chatcmpl-control",
                "object": "chat.completion",
                "created": 1700000000,
                "model": _CONTROL_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            }
        ).encode()
        return Reply(status=200, body=payload, headers={"content-type": "application/json"})
    return Reply(status=404, body=json.dumps({"error": f"unexpected target {target}"}).encode())


def _config(wire: Wire, directory: Path) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["model_list"] = [
        {
            "model_name": _REALTIME_MODEL,
            "litellm_params": {
                "model": f"openai/{_REALTIME_MODEL}",
                "api_base": f"{_UPSTREAM_URL_PLACEHOLDER}/v1",
                "api_key": _API_KEY,
            },
        },
        {
            "model_name": _CONTROL_MODEL,
            "litellm_params": {
                "model": f"openai/{_CONTROL_MODEL}",
                "api_base": f"{_UPSTREAM_URL_PLACEHOLDER}/v1",
                "api_key": _API_KEY,
            },
        },
    ]
    config["router_settings"] = {
        "num_retries": 0,
        "redis_host": os.environ["REDIS_HOST"],
        "redis_port": int(os.environ["REDIS_PORT"]),
        "provider_budget_config": {
            "openai": {
                "budget_limit": 100.0,
                "time_period": "1d",
            }
        },
    }
    config["litellm_settings"]["disable_token_counter"] = True
    path: Final = directory / "realtime-budget-limiter.yaml"
    path.write_text(yaml.safe_dump(config).replace(_UPSTREAM_URL_PLACEHOLDER, wire.url))
    return path


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    wire: Wire

    @property
    def proxy(self) -> Gateway:
        return self.owned.gateway


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("realtime-budget-limiter")
    with (
        wire_server(_respond) as wire,
        gateway_from_environment() as template,
        owned_proxy_process(template, directory, {}, config=_config(wire, directory), workers=2) as owned,
    ):
        yield _Rig(owned=owned, wire=wire)


def _openai_provider_spend(proxy: Gateway) -> float:
    response: Final = proxy.request("GET", "/provider/budgets", None)
    assert response.status_code == 200, response.text
    body: Final = object_value(response.json())
    providers: Final = object_value(body["providers"])
    openai_budget: Final = object_value(providers["openai"])
    spend: Final[JsonValue] = openai_budget["spend"]
    assert isinstance(spend, int | float), openai_budget
    return float(spend)


def test_realtime_http_control_calls_do_not_raise_in_router_budget_limiter(rig: _Rig) -> None:
    secret_response: Final[httpx.Response] = rig.proxy.request(
        "POST",
        "/v1/realtime/client_secrets",
        {"session": {"type": "realtime", "model": _REALTIME_MODEL}},
    )
    assert secret_response.status_code == 200, secret_response.text
    assert "value" in object_value(secret_response.json()), secret_response.text

    transcription_response: Final[httpx.Response] = rig.proxy.request(
        "POST",
        "/v1/realtime/transcription_sessions",
        {"model": _REALTIME_MODEL},
    )
    assert transcription_response.status_code == 200, transcription_response.text

    control_response: Final[httpx.Response] = rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {"model": _CONTROL_MODEL, "messages": [{"role": "user", "content": "ping"}]},
    )
    assert control_response.status_code == 200, control_response.text

    recorded_spend: Final = eventually(
        lambda: _openai_provider_spend(rig.proxy),
        lambda value: value > 0,
        seconds=30,
    )
    assert recorded_spend > 0

    targets: Final = [req.target.split("?", 1)[0] for req in rig.wire.drain()]
    assert any(target.endswith("/realtime/client_secrets") for target in targets), targets
    assert any(target.endswith("/realtime/transcription_sessions") for target in targets), targets

    log_text: Final = rig.owned.log.read_text(errors="replace")
    assert "standard_logging_payload is required" not in log_text, log_text
