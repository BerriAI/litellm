import json
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Final
from uuid import uuid4

import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, Scenario, eventually, string_value
from integration._support.process import gateway_from_environment, owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

_BASE_CONFIG: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"

_INPUT_COST: Final = 0.001
_OUTPUT_COST: Final = 0.002
_PROMPT_TOKENS: Final = 10
_COMPLETION_TOKENS: Final = 5
_REQUESTS: Final = 4


def _completion(completion_id: str) -> Reply:
    return Reply(
        body=json.dumps(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": 1,
                "model": "local-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": _PROMPT_TOKENS,
                    "completion_tokens": _COMPLETION_TOKENS,
                    "total_tokens": _PROMPT_TOKENS + _COMPLETION_TOKENS,
                },
            }
        ).encode()
    )


@pytest.fixture(scope="module")
def ledger_off_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("reused-id-ledger-off")
    base: Final = yaml.safe_load(_BASE_CONFIG.read_text())
    config: Final = directory / "ledger-off.yaml"
    config.write_text(
        yaml.safe_dump({**base, "general_settings": {**base["general_settings"], "use_spend_logs_ledger": False}})
    )
    with gateway_from_environment() as shared, owned_proxy(shared, directory, {}, config=config) as proxy:
        yield proxy


def _model_answering_with(scenario: Scenario, wire_url: str) -> str:
    return scenario.model(
        model="openai/local-model",
        api_base=f"{wire_url}/v1",
        api_key="synthetic-key",
        input_cost_per_token=_INPUT_COST,
        output_cost_per_token=_OUTPUT_COST,
    )


def _logs_of_requests_answered_with_one_id(gateway: Gateway, reused_id: str) -> list[dict[str, JsonValue]]:
    def respond(request: Request) -> Reply:
        assert request.target == "/v1/chat/completions", request.target
        return _completion(reused_id)

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _model_answering_with(scenario, wire.url)
        key: Final = scenario.key(models=[model])
        responses: Final = tuple(
            gateway.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": f"turn {turn} {uuid4().hex}"}]},
                key=key,
            )
            for turn in range(_REQUESTS)
        )
        assert [response.status_code for response in responses] == [200] * _REQUESTS, [r.text for r in responses]
        assert {string_value(JSON_OBJECT.validate_json(r.content)["id"]) for r in responses} == {reused_id}
        call_ids: Final = frozenset(response.headers["x-litellm-call-id"] for response in responses)
        assert len(call_ids) == _REQUESTS, call_ids

        rows: Final = eventually(
            lambda: gateway.rows(
                "SELECT request_id, provider_response_id, litellm_call_id, spend, api_key"
                ' FROM "LiteLLM_SpendLogs" WHERE api_key=%s',
                (sha256(key.encode()).hexdigest(),),
            ),
            lambda found: len(found) >= _REQUESTS,
            seconds=70,
            return_last_on_timeout=True,
        )

        assert {string_value(row["litellm_call_id"]) for row in rows} == call_ids, rows
        assert [row["provider_response_id"] for row in rows] == [reused_id] * _REQUESTS, rows
        request_ids: Final = {string_value(row["request_id"]) for row in rows}
        assert len(request_ids) == _REQUESTS and reused_id not in request_ids, rows
        request_cost: Final = _PROMPT_TOKENS * _INPUT_COST + _COMPLETION_TOKENS * _OUTPUT_COST
        assert sum(float(str(row["spend"])) for row in rows) == pytest.approx(_REQUESTS * request_cost), rows

        key_spend: Final = eventually(
            lambda: gateway.rows(
                'SELECT spend FROM "LiteLLM_VerificationToken" WHERE token=%s', (sha256(key.encode()).hexdigest(),)
            ),
            lambda found: len(found) == 1 and float(str(found[0]["spend"])) >= _REQUESTS * request_cost * 0.999,
            seconds=70,
            return_last_on_timeout=True,
        )
        assert [float(str(row["spend"])) for row in key_spend] == [pytest.approx(_REQUESTS * request_cost)], key_spend

        found_by_provider_id: Final = gateway.request("GET", "/spend/logs", params={"request_id": reused_id})
        assert found_by_provider_id.status_code == 200, found_by_provider_id.text
        assert _request_ids_in(json.loads(found_by_provider_id.content)) == request_ids, found_by_provider_id.text
        return rows


def _request_ids_in(spend_logs: JsonValue) -> set[str]:
    assert isinstance(spend_logs, list), spend_logs
    return {string_value(log["request_id"]) for log in spend_logs if isinstance(log, dict)}


def test_every_request_is_logged_when_the_provider_reuses_one_completion_id(gateway: Gateway) -> None:
    _logs_of_requests_answered_with_one_id(gateway, f"chatcmpl-reused-{uuid4().hex}")


def test_every_request_is_logged_with_the_ledger_off_when_the_provider_reuses_one_completion_id(
    ledger_off_gateway: Gateway,
) -> None:
    _logs_of_requests_answered_with_one_id(ledger_off_gateway, f"chatcmpl-reused-{uuid4().hex}")


def _logs_of_requests_sent_with_one_call_id(target: Gateway) -> list[dict[str, JsonValue]]:
    reused_id: Final = f"chatcmpl-reused-{uuid4().hex}"
    call_id: Final = f"client-call-{uuid4().hex}"
    with wire_server(lambda _request: _completion(reused_id)) as wire, target.scenario() as scenario:
        model: Final = _model_answering_with(scenario, wire.url)
        key: Final = scenario.key(models=[model])
        statuses: Final = [
            target.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": f"turn {uuid4().hex}"}]},
                key=key,
                headers={"x-litellm-call-id": call_id},
            ).status_code
            for _ in range(_REQUESTS)
        ]
        assert statuses == [200] * _REQUESTS
        return eventually(
            lambda: target.rows(
                'SELECT request_id, provider_response_id, spend FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s',
                (call_id,),
            ),
            lambda found: len(found) >= _REQUESTS,
            seconds=70,
            return_last_on_timeout=True,
        )


def _assert_each_request_has_its_own_log(logs: list[dict[str, JsonValue]]) -> None:
    assert len({log["request_id"] for log in logs}) == _REQUESTS, logs
    assert len({log["provider_response_id"] for log in logs}) == 1, logs
    request_cost: Final = _PROMPT_TOKENS * _INPUT_COST + _COMPLETION_TOKENS * _OUTPUT_COST
    assert sum(float(str(log["spend"])) for log in logs) == pytest.approx(_REQUESTS * request_cost), logs


def test_every_request_is_logged_when_a_client_reuses_one_call_id_on_a_reused_completion_id(gateway: Gateway) -> None:
    _assert_each_request_has_its_own_log(_logs_of_requests_sent_with_one_call_id(gateway))


def test_every_request_is_logged_with_the_ledger_off_when_a_client_reuses_one_call_id_on_a_reused_completion_id(
    ledger_off_gateway: Gateway,
) -> None:
    _assert_each_request_has_its_own_log(_logs_of_requests_sent_with_one_call_id(ledger_off_gateway))
