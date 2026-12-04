"""With litellm_settings.price_subscriptions_at_api_rates on, subscription traffic is billed at the API
rates of the model it used: a Claude subscription allowance request through a forwarded OAuth credential,
and a chatgpt/ deployment whose own cost-map row has no rates (#56051)"""

import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support import codex_vendor as cv
from integration._support import responses_vendor as rv
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.process import OwnedProxy, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = [pytest.mark.timeout(240), pytest.mark.shares_worker_state]

_CODEX_MODEL: Final = "cc-subscription-terra"
_CLAUDE_MODEL: Final = "claude-subscription-terra"
_INPUT_TOKENS: Final = 1000
_OUTPUT_TOKENS: Final = 100
_CODEX_INPUT_RATE: Final = 1e-6
_CODEX_OUTPUT_RATE: Final = 8e-6
_CLAUDE_INPUT_RATE: Final = 5e-6
_CLAUDE_OUTPUT_RATE: Final = 25e-6
_COST_MAP: Final[Mapping[str, Mapping[str, JsonValue]]] = {
    f"chatgpt/{_CODEX_MODEL}": {"litellm_provider": "chatgpt", "mode": "responses"},
    _CODEX_MODEL: {
        "litellm_provider": "openai",
        "mode": "responses",
        "input_cost_per_token": _CODEX_INPUT_RATE,
        "output_cost_per_token": _CODEX_OUTPUT_RATE,
    },
    _CLAUDE_MODEL: {
        "litellm_provider": "anthropic",
        "mode": "chat",
        "input_cost_per_token": _CLAUDE_INPUT_RATE,
        "output_cost_per_token": _CLAUDE_OUTPUT_RATE,
    },
}
_ALLOWANCE_HEADERS: Final = {
    "anthropic-ratelimit-unified-status": "allowed",
    "anthropic-ratelimit-unified-overage-status": "rejected",
}


@dataclass(frozen=True, slots=True)
class _Rig:
    wire: Wire
    proxy: OwnedProxy

    @property
    def gateway(self) -> Gateway:
        return self.proxy.gateway


def _forwarded_oauth_token() -> str:
    return "-".join(("sk", "ant", "oat01", "integration", "subscription"))


def _codex_reply(request: Request) -> Reply:
    assert request.headers.get("authorization") == f"Bearer {cv.TOKEN}", request.headers
    tag: Final = uuid.uuid4().hex
    response: Final[Mapping[str, JsonValue]] = {
        "id": f"resp_{tag}",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": _CODEX_MODEL,
        "output": [
            {
                "id": f"msg_{tag}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "priced", "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": _INPUT_TOKENS,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": _OUTPUT_TOKENS,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
        },
    }
    events: Final[tuple[Mapping[str, JsonValue], ...]] = (
        {"type": "response.created", "sequence_number": 0, "response": {**response, "status": "in_progress"}},
        {"type": "response.completed", "sequence_number": 1, "response": response},
    )
    return Reply(content_type="text/event-stream", chunks=tuple(rv.sse(event) for event in events))


def _claude_allowance_reply(request: Request) -> Reply:
    assert request.headers.get("authorization") == f"Bearer {_forwarded_oauth_token()}", request.headers
    return Reply(
        headers=_ALLOWANCE_HEADERS,
        body=json.dumps(
            {
                "id": f"msg_{uuid.uuid4().hex}",
                "type": "message",
                "role": "assistant",
                "model": _CLAUDE_MODEL,
                "content": [{"type": "text", "text": "priced"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": _OUTPUT_TOKENS},
            }
        ).encode(),
    )


def _respond(request: Request) -> Reply:
    if request.method == "GET":
        assert request.target.endswith("/_cost_map"), request.target
        return Reply(body=json.dumps(_COST_MAP).encode())
    if request.target.endswith("/responses"):
        return _codex_reply(request)
    assert request.target.endswith("/v1/messages"), request.target
    return _claude_allowance_reply(request)


def _api_rate_pricing_config(directory: Path) -> Path:
    stock: Final = rv.JSON_OBJECT.validate_python(yaml.safe_load(cv.proxy_config(directory, probe=False).read_text()))
    path: Final = directory / "subscription-api-rates.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **stock,
                "litellm_settings": {
                    **rv.JSON_OBJECT.validate_python(stock["litellm_settings"]),
                    "price_subscriptions_at_api_rates": True,
                },
                "general_settings": {
                    **rv.JSON_OBJECT.validate_python(stock["general_settings"]),
                    "forward_client_headers_to_llm_api": True,
                },
            }
        )
    )
    return path


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("subscription-api-rate-pricing")
    with gateway_from_environment() as gateway, wire_server(_respond) as wire:
        overrides: Final = {
            "CHATGPT_TOKEN_DIR": str(cv.login(directory)),
            "CHATGPT_API_BASE": wire.url,
            "LITELLM_MODEL_COST_MAP_URL": f"{wire.url}/_cost_map",
            "MODEL_COST_MAP_MIN_MODEL_COUNT": "1",
            "MODEL_COST_MAP_MAX_SHRINK_RATIO": "0",
        }
        with owned_proxy_process(
            gateway,
            directory,
            overrides,
            config=_api_rate_pricing_config(directory),
            remove_environment=("LITELLM_LOCAL_MODEL_COST_MAP",),
        ) as owned:
            yield _Rig(wire, owned)


def _logged_spend(rig: _Rig, key: str) -> float:
    rows: Final = eventually(
        lambda: rig.gateway.rows(
            'SELECT spend, status FROM "LiteLLM_SpendLogs" WHERE api_key = %s', (sha256(key.encode()).hexdigest(),)
        ),
        lambda values: len(values) == 1,
        seconds=70,
    )
    assert rows[0]["status"] == "success", rows
    return float(str(rows[0]["spend"]))


def test_claude_subscription_allowance_request_is_billed_at_api_rates(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"anthropic/{_CLAUDE_MODEL}", api_base=rig.wire.url, api_key="integration-anthropic-key"
        )
        key: Final = scenario.key(models=[model])
        response: Final = rig.gateway.request(
            "POST",
            "/v1/messages",
            {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": "subscription allowance"}]},
            headers={
                "x-litellm-api-key": f"Bearer {key}",
                "Authorization": f"Bearer {_forwarded_oauth_token()}",
                "anthropic-version": "2023-06-01",
            },
        )
        assert response.status_code == 200, response.text
        expected: Final = _INPUT_TOKENS * _CLAUDE_INPUT_RATE + _OUTPUT_TOKENS * _CLAUDE_OUTPUT_RATE
        assert float(response.headers.get("x-litellm-response-cost", "0")) == pytest.approx(expected), dict(
            response.headers
        )
        assert _logged_spend(rig, key) == pytest.approx(expected)


def test_chatgpt_subscription_deployment_is_billed_at_the_api_rates_of_its_model(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        model: Final = scenario.model(model=f"chatgpt/{_CODEX_MODEL}", api_base=rig.wire.url, api_key=None)
        key: Final = scenario.key(models=[model])
        response: Final = rig.gateway.request(
            "POST",
            "/v1/responses",
            {"model": model, "input": [{"role": "user", "content": "subscription allowance"}]},
            key=key,
        )
        assert response.status_code == 200, response.text
        expected: Final = _INPUT_TOKENS * _CODEX_INPUT_RATE + _OUTPUT_TOKENS * _CODEX_OUTPUT_RATE
        assert float(response.headers.get("x-litellm-response-cost", "0")) == pytest.approx(expected), dict(
            response.headers
        )
        assert _logged_spend(rig, key) == pytest.approx(expected)
