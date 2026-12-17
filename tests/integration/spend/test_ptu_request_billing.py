import json
import re
import uuid
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment, string_value
from integration._support.database import read_rows
from integration._support.process import graceful_stop_seconds, owned_proxy_process
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = [pytest.mark.timeout(4 * graceful_stop_seconds() + 240), pytest.mark.shares_worker_state]

_COVERED: Final = "ptu-billing-covered"
_SPILLED: Final = "ptu-billing-spilled"
_PRICED_COVERED: Final = "ptu-billing-priced-covered"
_PRICED_SPILLED: Final = "ptu-billing-priced-spilled"
_OPEN: Final = "ptu-billing-open"
_PRICED_OPEN: Final = "ptu-billing-priced-open"
_UPSTREAM_URL_PLACEHOLDER: Final = "upstream-url-placeholder"
_ATTRIBUTION_ON: Final = MappingProxyType({"LITELLM_ENABLE_PTU_COST_ATTRIBUTION": "True"})
_PROMPT_TOKENS: Final = 1000
_COMPLETION_TOKENS: Final = 10
_INPUT_RATE: Final = 0.001
_OUTPUT_RATE: Final = 0.002
_STORED_PRICE: Final = MappingProxyType({"input_cost_per_token": _INPUT_RATE, "output_cost_per_token": _OUTPUT_RATE})
_STORED_PRICE_COST: Final = _PROMPT_TOKENS * _INPUT_RATE + _COMPLETION_TOKENS * _OUTPUT_RATE
_USAGE: Final = MappingProxyType(
    {
        "prompt_tokens": _PROMPT_TOKENS,
        "completion_tokens": _COMPLETION_TOKENS,
        "total_tokens": _PROMPT_TOKENS + _COMPLETION_TOKENS,
    }
)
_CONFIG: Final = TypeAdapter(dict[str, JsonValue])
_DEPLOYMENT_PATH: Final = re.compile(r"/openai/deployments/([^/]+)/")
_STREAM_ID: Final = re.compile(r'"id": ?"([^"]+)"')


def _data_frame(frame: Mapping[str, JsonValue]) -> bytes:
    return b"data: " + json.dumps(frame).encode() + b"\n\n"


def _stream(identity: str) -> tuple[bytes, ...]:
    chunk: Final = {"id": identity, "object": "chat.completion.chunk", "created": 1, "model": "gpt-4.1"}
    return (
        _data_frame({**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "served"}}]}),
        _data_frame({**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        _data_frame({**chunk, "choices": [], "usage": dict(_USAGE)}) + b"data: [DONE]\n\n",
    )


def _reply(request: Request) -> Reply:
    matched: Final = _DEPLOYMENT_PATH.search(request.target)
    deployment: Final = matched.group(1) if matched else "unknown"
    identity: Final = f"chatcmpl-{deployment}-{uuid.uuid4().hex}"
    headers: Final = (
        {"x-ms-is-spilled-over": "true", "x-ms-spillover-from-deployment": deployment}
        if deployment in (_SPILLED, _PRICED_SPILLED)
        else {}
    )
    if json.loads(request.body).get("stream"):
        return Reply(content_type="text/event-stream", chunks=_stream(identity), headers=headers)
    return Reply(
        body=json.dumps(
            {
                "id": identity,
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4.1",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "served"}, "finish_reason": "stop"}
                ],
                "usage": dict(_USAGE),
            }
        ).encode(),
        headers=headers,
    )


def _ptu_terms(holder: str) -> dict[str, JsonValue]:
    return {
        "ptu_count": 1,
        "cost_per_ptu_per_hour": 2.0,
        "ptu_effective_from": "2026-01-01T00:00:00Z",
        "ptu_shares": {holder: 1},
    }


def _azure(name: str, price: Mapping[str, JsonValue], ptu: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        "model_name": name,
        "litellm_params": {
            "model": f"azure/{name}",
            "api_base": _UPSTREAM_URL_PLACEHOLDER,
            "api_key": "synthetic-azure-key",
            "api_version": "2025-03-01-preview",
            **price,
        },
        "model_info": {"id": f"{name}-{uuid.uuid4().hex}", "base_model": "azure/gpt-4.1", **ptu},
    }


def _config(directory: Path, wire_url: str, holder: str) -> Path:
    ptu: Final = _ptu_terms(holder)
    config: Final = {
        **_CONFIG.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())),
        "model_list": [
            _azure(_COVERED, {}, ptu),
            _azure(_SPILLED, {}, ptu),
            _azure(_PRICED_COVERED, _STORED_PRICE, ptu),
            _azure(_PRICED_SPILLED, _STORED_PRICE, ptu),
            _azure(_OPEN, {}, {}),
            _azure(_PRICED_OPEN, _STORED_PRICE, {}),
        ],
        "router_settings": {"disable_cooldowns": True, "num_retries": 0, "ignore_invalid_deployments": True},
    }
    path: Final = directory / "ptu-billing.yaml"
    path.write_text(yaml.safe_dump(config).replace(_UPSTREAM_URL_PLACEHOLDER, wire_url))
    return path


def _delete_team_once_unheld(proxy: Gateway, team_id: str) -> None:
    if read_rows('SELECT team_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,)):
        eventually(
            lambda: proxy.request("POST", "/team/delete", {"team_ids": [team_id]}).status_code,
            lambda status: status == 200,
            seconds=60,
        )


@dataclass(frozen=True, slots=True)
class _Billing:
    proxy: Gateway
    holder_key: str


@pytest.fixture(scope="module")
def billing(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Billing]:
    directory: Final = tmp_path_factory.mktemp("ptu-billing")
    holder: Final = f"ptu-billing-holder-{uuid.uuid4().hex}"
    with ExitStack() as stack:
        gateway: Final = stack.enter_context(gateway_from_environment())
        wire: Final = stack.enter_context(wire_server(_reply))
        stack.callback(_delete_team_once_unheld, gateway, holder)
        owned: Final = stack.enter_context(
            owned_proxy_process(
                gateway, directory, _ATTRIBUTION_ON, config=_config(directory, wire.url, holder), workers=2
            )
        )
        owned.gateway.post("/team/new", {"team_id": holder, "team_alias": holder})
        yield _Billing(owned.gateway, string_value(owned.gateway.post("/key/generate", {"team_id": holder})["key"]))


def _charged(billing: _Billing, model: str, *, stream: bool) -> float:
    response: Final = billing.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "stream": stream,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": uuid.uuid4().hex}],
        },
        key=billing.holder_key,
    )
    assert response.status_code == 200, response.text
    matched: Final = _STREAM_ID.search(response.text)
    assert matched is not None, response.text
    rows: Final = eventually(
        lambda: read_rows(
            'SELECT spend, prompt_tokens, completion_tokens FROM "LiteLLM_SpendLogs" WHERE request_id=%s',
            (matched.group(1),),
        ),
        lambda values: len(values) == 1,
        seconds=70,
    )
    assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"]) == (_PROMPT_TOKENS, _COMPLETION_TOKENS), rows
    spend: Final = float(str(rows[0]["spend"]))
    if not stream:
        assert float(response.headers.get("x-litellm-response-cost", "0")) == pytest.approx(spend), (
            f"{model} reported a cost in its response header that differs from the spend row"
        )
    return spend


_STREAMING: Final = pytest.mark.parametrize("stream", [False, True], ids=["unary", "stream"])


@_STREAMING
def test_a_request_the_reservation_serves_is_not_billed_per_token(billing: _Billing, stream: bool) -> None:
    assert _charged(billing, _OPEN, stream=stream) > 0, "the same deployment without PTU must bill per token"

    assert _charged(billing, _COVERED, stream=stream) == 0


@_STREAMING
def test_a_price_stored_on_a_ptu_deployment_does_not_bill_a_request_the_reservation_serves(
    billing: _Billing, stream: bool
) -> None:
    assert _charged(billing, _PRICED_OPEN, stream=stream) == pytest.approx(_STORED_PRICE_COST)

    assert _charged(billing, _PRICED_COVERED, stream=stream) == 0


@_STREAMING
def test_a_request_azure_spilled_over_is_billed_per_token_like_the_same_model_without_ptu(
    billing: _Billing, stream: bool
) -> None:
    open_cost: Final = _charged(billing, _OPEN, stream=stream)
    assert open_cost > 0

    assert _charged(billing, _SPILLED, stream=stream) == pytest.approx(open_cost)


@_STREAMING
def test_a_spilled_over_request_is_billed_at_the_model_rate_over_the_price_stored_on_its_ptu_deployment(
    billing: _Billing, stream: bool
) -> None:
    open_cost: Final = _charged(billing, _OPEN, stream=stream)
    assert open_cost != pytest.approx(_STORED_PRICE_COST), "the stored price must differ from the model rate"

    assert _charged(billing, _PRICED_SPILLED, stream=stream) == pytest.approx(open_cost)
