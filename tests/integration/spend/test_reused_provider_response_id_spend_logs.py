import json
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Final
from uuid import uuid4

import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, eventually, object_value, string_value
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


def _logs_of_requests_answered_with_one_id(gateway: Gateway, reused_id: str) -> list[dict[str, JsonValue]]:
    def respond(request: Request) -> Reply:
        assert request.target == "/v1/chat/completions", request.target
        return _completion(reused_id)

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="openai/local-model",
            api_base=f"{wire.url}/v1",
            api_key="synthetic-key",
            input_cost_per_token=_INPUT_COST,
            output_cost_per_token=_OUTPUT_COST,
        )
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
                'SELECT request_id, litellm_call_id, spend, metadata, api_key FROM "LiteLLM_SpendLogs" WHERE api_key=%s',
                (sha256(key.encode()).hexdigest(),),
            ),
            lambda found: len(found) >= _REQUESTS,
            seconds=70,
            return_last_on_timeout=True,
        )

        assert {string_value(row["litellm_call_id"]) for row in rows} == call_ids, rows
        under_the_provider_id: Final = [row for row in rows if row["request_id"] == reused_id]
        under_their_call_id: Final = [row for row in rows if row["request_id"] == row["litellm_call_id"]]
        assert (len(under_the_provider_id), len(under_their_call_id)) == (1, _REQUESTS - 1), rows
        assert {str(object_value(row["metadata"]).get("response_id")) for row in under_their_call_id} == {reused_id}, (
            rows
        )
        request_cost: Final = _PROMPT_TOKENS * _INPUT_COST + _COMPLETION_TOKENS * _OUTPUT_COST
        assert sum(float(str(row["spend"])) for row in rows) == pytest.approx(_REQUESTS * request_cost), rows
        return rows


def test_every_request_is_logged_when_the_provider_reuses_one_completion_id(gateway: Gateway) -> None:
    rows: Final = _logs_of_requests_answered_with_one_id(gateway, f"chatcmpl-reused-{uuid4().hex}")

    deliveries: Final = gateway.rows(
        'SELECT delivery.request_id FROM "LiteLLM_SpendLogDelivery" delivery JOIN "LiteLLM_SpendLogs" log '
        "ON log.request_id = delivery.request_id WHERE log.api_key=%s",
        (string_value(rows[0]["api_key"]),),
    )
    assert sorted(string_value(row["request_id"]) for row in deliveries) == sorted(
        string_value(row["request_id"]) for row in rows
    ), deliveries


def test_every_request_is_logged_with_the_ledger_off_when_the_provider_reuses_one_completion_id(
    ledger_off_gateway: Gateway,
) -> None:
    _logs_of_requests_answered_with_one_id(ledger_off_gateway, f"chatcmpl-reused-{uuid4().hex}")


_COST_ROW_SUFFIXES: Final = ("_batch_cost", "_video_cost", "_video_status", "_background_cost", "_guardrail_cost")


def _rows_stored_under_a_caller_call_id_shaped_like_a_job_cost_row(
    target: Gateway, suffix: str
) -> list[dict[str, JsonValue]]:
    reused_id: Final = f"chatcmpl-reused-{uuid4().hex}"
    job_cost_row: Final = f"batch_{uuid4().hex}{suffix}"
    with wire_server(lambda _request: _completion(reused_id)) as wire, target.scenario() as scenario:
        model: Final = scenario.model(
            model="openai/local-model",
            api_base=f"{wire.url}/v1",
            api_key="synthetic-key",
            input_cost_per_token=_INPUT_COST,
            output_cost_per_token=_OUTPUT_COST,
        )
        key: Final = scenario.key(models=[model])

        def body() -> dict[str, JsonValue]:
            return {"model": model, "messages": [{"role": "user", "content": f"turn {uuid4().hex}"}]}

        first: Final = target.request("POST", "/v1/chat/completions", body(), key=key)
        assert first.status_code == 200, first.text
        eventually(
            lambda: target.rows('SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id=%s', (reused_id,)),
            lambda found: len(found) == 1,
            seconds=70,
        )
        second: Final = target.request(
            "POST", "/v1/chat/completions", body(), key=key, headers={"x-litellm-call-id": job_cost_row}
        )
        assert second.status_code == 200, second.text
        assert second.headers["x-litellm-call-id"] == job_cost_row, dict(second.headers)
        follow_up: Final = target.request("POST", "/v1/chat/completions", body(), key=key)
        assert follow_up.status_code == 200, follow_up.text
        eventually(
            lambda: target.rows(
                'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id=%s',
                (follow_up.headers["x-litellm-call-id"],),
            ),
            lambda found: len(found) == 1,
            seconds=70,
        )

        return target.rows('SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id=%s', (job_cost_row,))


@pytest.mark.parametrize("suffix", _COST_ROW_SUFFIXES)
def test_caller_call_id_shaped_like_a_job_cost_row_never_becomes_a_request_id(gateway: Gateway, suffix: str) -> None:
    assert _rows_stored_under_a_caller_call_id_shaped_like_a_job_cost_row(gateway, suffix) == []


@pytest.mark.parametrize("suffix", _COST_ROW_SUFFIXES)
def test_caller_call_id_shaped_like_a_job_cost_row_never_becomes_a_request_id_with_the_ledger_off(
    ledger_off_gateway: Gateway, suffix: str
) -> None:
    assert _rows_stored_under_a_caller_call_id_shaped_like_a_job_cost_row(ledger_off_gateway, suffix) == []


def _logs_of_requests_sent_with_one_call_id(target: Gateway) -> list[dict[str, JsonValue]]:
    reused_id: Final = f"chatcmpl-reused-{uuid4().hex}"
    call_id: Final = f"client-call-{uuid4().hex}"
    with wire_server(lambda _request: _completion(reused_id)) as wire, target.scenario() as scenario:
        model: Final = scenario.model(
            model="openai/local-model",
            api_base=f"{wire.url}/v1",
            api_key="synthetic-key",
            input_cost_per_token=_INPUT_COST,
            output_cost_per_token=_OUTPUT_COST,
        )
        key: Final = scenario.key(models=[model])
        statuses: Final = [
            target.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": f"turn {uuid4().hex}"}]},
                key=key,
                headers={"x-litellm-call-id": call_id},
            ).status_code
            for _ in range(4)
        ]
        assert statuses == [200, 200, 200, 200]
        return eventually(
            lambda: target.rows(
                "SELECT request_id, spend, metadata->>'response_id' AS response_id FROM \"LiteLLM_SpendLogs\""
                ' WHERE litellm_call_id=%s ORDER BY "startTime"',
                (call_id,),
            ),
            lambda found: len(found) >= 4,
            seconds=70,
        )


def _assert_each_request_has_its_own_log(logs: list[dict[str, JsonValue]]) -> None:
    assert len(logs) == 4, logs
    assert len({log["request_id"] for log in logs}) == 4, logs
    assert sum(float(str(log["spend"])) for log in logs) == pytest.approx(4 * (10 * _INPUT_COST + 5 * _OUTPUT_COST))
    assert sorted(log["request_id"] == log["response_id"] for log in logs) == [False] * 4, logs
    assert sorted(str(log["response_id"]).startswith("chatcmpl-reused-") for log in logs) == [
        False,
        True,
        True,
        True,
    ], logs


def test_every_request_is_logged_when_a_client_reuses_one_call_id_on_a_reused_completion_id(gateway: Gateway) -> None:
    _assert_each_request_has_its_own_log(_logs_of_requests_sent_with_one_call_id(gateway))


def test_every_request_is_logged_with_the_ledger_off_when_a_client_reuses_one_call_id_on_a_reused_completion_id(
    ledger_off_gateway: Gateway,
) -> None:
    _assert_each_request_has_its_own_log(_logs_of_requests_sent_with_one_call_id(ledger_off_gateway))
