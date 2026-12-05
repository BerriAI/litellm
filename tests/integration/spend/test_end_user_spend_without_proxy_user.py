import json
import os
import subprocess
import sys
import threading
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from typing import Final, Literal

import httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually, object_value
from integration._support.database import read_rows, scratch_database
from integration._support.process import OwnedState, owned_proxy, owned_proxy_process
from integration._support.redis_process import owned_redis
from integration._support.redis_reply_cut import cut_redis_eval_reply
from integration._support.upstream import JsonResponse, SseResponse, delete_scenario, register_scenario
from integration._support.wire import wire_server
from integration.spend._partial_stream import DELIVERED_PIECES, PIECE, failure_spend, peer, priced_model, stream
from pydantic import BaseModel, JsonValue, TypeAdapter
from redis import Redis, RedisCluster
from redis.cluster import key_slot
from redis.exceptions import ResponseError

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def test_collector_replay_preserves_cold_end_user_spend(gateway: Gateway, tmp_path: Path) -> None:
    with (
        scratch_database() as database,
        owned_redis(tmp_path) as server,
        Redis(host=server.host, port=server.port) as counters,
    ):
        config: Final = _config_with_general_settings(
            tmp_path,
            {
                "disable_budget_reservation": True,
                "coordination_redis": {"host": server.host, "port": server.port},
            },
        )
        config_values: Final = _JSON_OBJECT.validate_python(yaml.safe_load(config.read_text()))
        config.write_text(
            yaml.safe_dump(
                {
                    **config_values,
                    "litellm_settings": {
                        **object_value(config_values["litellm_settings"]),
                        "enable_redis_auth_cache": False,
                    },
                }
            )
        )
        address_path: Final = Path("/tmp") / f"collector-test-{uuid.uuid4().hex}.sock"
        overrides: Final = {
            "DATABASE_URL": database,
            "LITELLM_COLLECTOR_ENABLED": "true",
            "LITELLM_COLLECTOR_ADDRESS": f"unix://{address_path}",
            "LITELLM_COLLECTOR_ON_UNAVAILABLE": "drop",
        }
        root: Final = Path(os.environ.get("INTEGRATION_PROXY_ROOT", str(Path.cwd())))
        with owned_proxy(gateway, tmp_path, overrides, config=config, workers=2) as candidate:
            with (tmp_path / "collector.log").open("wb") as log:
                collector: Final = subprocess.Popen(
                    [sys.executable, "-m", "litellm.proxy.collector"],
                    cwd=root,
                    env={
                        **os.environ,
                        **overrides,
                        "PYTHONPATH": str(root),
                        "CONFIG_FILE_PATH": str(config),
                        "LITELLM_MASTER_KEY": gateway.key,
                        "LITELLM_LOG": "INFO",
                        "LITELLM_JOB_ROLE": "collector",
                    },
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                try:
                    eventually(address_path.exists, bool, seconds=45)
                    with candidate.scenario() as scenario:
                        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
                        key: Final = scenario.key(models=[model])
                        customer: Final = f"collector-end-user-{uuid.uuid4().hex}"
                        _new_customer(candidate, customer, spend=6.0, models=[model])
                        counter: Final = f"spend:end_user:{customer}"
                        assert counters.get(counter) is None
                        response: Final = candidate.request(
                            "POST",
                            "/v1/chat/completions",
                            {"model": model, "messages": [{"role": "user", "content": "Say OK"}], "user": customer},
                            key=key,
                        )
                        assert response.status_code == 200, response.text
                        rows: Final = eventually(
                            lambda: read_rows(
                                'SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id = %s',
                                (response.json()["id"],),
                                database_url=database,
                            ),
                            lambda rows: len(rows) == 1,
                            seconds=70,
                        )
                        assert rows == [{"spend": 0.06}]
                        assert eventually(lambda: counters.get(counter), bool) == b"6.06"
                finally:
                    collector.terminate()
                    try:
                        collector.wait(timeout=25)
                    except subprocess.TimeoutExpired:
                        collector.kill()
                        collector.wait(timeout=5)
                    address_path.unlink(missing_ok=True)
            assert "received=1 handled=1 failed=0" in (tmp_path / "collector.log").read_text()


class _AnthropicTextBlock(BaseModel):
    type: Literal["text"]
    text: str


class _AnthropicMessageUsage(BaseModel):
    input_tokens: int
    output_tokens: int


class _AnthropicMessageResponse(BaseModel):
    id: str
    type: Literal["message"]
    role: Literal["assistant"]
    model: str
    content: list[_AnthropicTextBlock]
    stop_reason: str | None
    stop_sequence: str | None
    usage: _AnthropicMessageUsage


@pytest.mark.covers("spend.end_user.charged_when_key_has_no_user_id_and_auth_cache_is_redis")
def test_end_user_spend_lands_for_key_without_user_id_when_auth_cache_is_redis(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        key: Final = scenario.key(models=[model])
        end_user: Final = f"integration-end-user-{uuid.uuid4().hex}"
        scenario.cleanups.callback(gateway.request, "POST", "/customer/delete", {"user_ids": [end_user]})
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"end user spend {end_user}"}], "user": end_user},
            key=key,
        )
        assert response.status_code == 200, response.text
        assert response.json()["usage"]["total_tokens"] == 40, response.text
        charged: Final = eventually(
            lambda: read_rows('SELECT spend FROM "LiteLLM_EndUserTable" WHERE user_id=%s', (end_user,)),
            lambda values: len(values) == 1 and float(values[0]["spend"]) >= 0.06,
            seconds=70,
        )
        assert float(charged[0]["spend"]) == pytest.approx(20 * 0.001 + 20 * 0.002)


def _observed(upstream: httpx.Client) -> list[dict[str, JsonValue]]:
    response: Final = upstream.get("/__observations")
    response.raise_for_status()
    requests: Final = response.json()["requests"]
    assert isinstance(requests, list)
    return requests


def _observation(path: str, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        "path": path,
        "authorization": "Bearer integration-provider-key",
        "body": dict(body),
        "method": "POST",
        "api_key": "",
    }


def _new_customer(gateway: Gateway, user_id: str, **fields: JsonValue) -> None:
    response: Final = gateway.request("POST", "/customer/new", {"user_id": user_id, **fields})
    assert response.status_code == 200, response.text


def _charged_spend(user_id: str) -> float:
    charged: Final = eventually(
        lambda: read_rows('SELECT spend FROM "LiteLLM_EndUserTable" WHERE user_id=%s', (user_id,)),
        lambda values: len(values) == 1 and float(str(values[0]["spend"])) >= 0.05,
        seconds=70,
    )
    return float(str(charged[0]["spend"]))


def _assert_daily_row(user_id: str, model: str, upstream_model: str = "openai/gpt-4o-mini") -> None:
    daily: Final = eventually(
        lambda: read_rows(
            'SELECT model, model_group, spend, api_requests FROM "LiteLLM_DailyEndUserSpend" WHERE end_user_id=%s',
            (user_id,),
        ),
        lambda rows: len(rows) == 1,
        seconds=70,
    )
    assert daily[0]["model"] == upstream_model
    assert daily[0]["model_group"] == model
    assert float(str(daily[0]["spend"])) == pytest.approx(0.06)
    assert int(str(daily[0]["api_requests"])) == 1


def _assert_budget_refusal(response: httpx.Response, end_user: str) -> None:
    assert response.status_code == 422, response.text
    error: Final = object_value(response.json()["error"])
    assert error["type"] == "budget_exceeded"
    assert error["param"] is None
    assert error["code"] == "422"
    assert str(error["message"]).startswith(f"ExceededBudget: End User={end_user} over budget. Spend="), error[
        "message"
    ]


def _json_object(raw: bytes) -> dict[str, JsonValue]:
    return _JSON_OBJECT.validate_json(raw)


_CHAT_SPELLINGS: Final = (
    pytest.param("x-litellm-end-user-id", id="header-x-litellm-end-user-id"),
    pytest.param("x-litellm-customer-id", id="header-x-litellm-customer-id"),
    pytest.param("litellm_metadata.user", id="body-litellm_metadata-user"),
    pytest.param("metadata.user_id", id="body-metadata-user_id"),
    pytest.param("litellm_metadata.user:json-string", id="body-litellm_metadata-json-string-user"),
    pytest.param("metadata.user_id:json-string", id="body-metadata-json-string-user_id"),
)


def _chat_request(
    gateway: Gateway,
    model: str,
    key: str,
    spelling: str,
    end_user: str,
    text: str,
    stream: bool = False,
) -> httpx.Response:
    headers: Final[dict[str, str]] = {}
    body: Final[dict[str, JsonValue]] = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
    }
    if spelling.startswith("x-"):
        headers[spelling] = end_user
    elif spelling == "litellm_metadata.user":
        body["litellm_metadata"] = {"user": end_user}
    elif spelling == "litellm_metadata.user:json-string":
        body["litellm_metadata"] = json.dumps({"user": end_user})
    elif spelling == "metadata.user_id:json-string":
        body["metadata"] = json.dumps({"user_id": end_user})
    else:
        body["metadata"] = {"user_id": end_user}
    if stream:
        body["stream"] = True
    return gateway.request("POST", "/v1/chat/completions", body, key=key, headers=headers)


@pytest.mark.parametrize(
    "spelling",
    (
        pytest.param("x-litellm-end-user-id", id="header"),
        pytest.param("metadata.user_id", id="metadata"),
    ),
)
def test_streamed_end_user_spelling_is_charged_and_budget_enforced(gateway: Gateway, spelling: str) -> None:
    with (
        gateway.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        _observed(upstream)
        end_user: Final = f"integration-end-user-{uuid.uuid4().hex}"
        _new_customer(gateway, end_user, max_budget=0.05)
        scenario.cleanups.callback(gateway.request, "POST", "/customer/delete", {"user_ids": [end_user]})
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        key: Final = scenario.key(models=[model])

        text: Final = f"streamed end user spelling {uuid.uuid4().hex}"
        served: Final = _chat_request(gateway, model, key, spelling, end_user, text, stream=True)
        assert served.status_code == 200, served.text
        assert served.headers["content-type"].startswith("text/event-stream"), served.headers
        chunks: Final = tuple(
            _json_object(line.removeprefix("data: ").strip().encode())
            for line in served.text.splitlines()
            if line.startswith("data: ") and line.removeprefix("data: ").strip() != "[DONE]"
        )
        assert chunks
        assert object_value(chunks[-1]["choices"][0])["finish_reason"] == "stop"
        assert "data: [DONE]" in served.text
        observed: Final = _observed(upstream)
        assert observed == [
            _observation(
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": text}],
                    "model": "gpt-4o-mini",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
        ]
        spend: Final = _charged_spend(end_user)
        assert spend == pytest.approx(20 * 0.001 + 20 * 0.002)
        _assert_daily_row(end_user, model)

        denied: Final = _chat_request(
            gateway,
            model,
            key,
            spelling,
            end_user,
            f"again {uuid.uuid4().hex}",
            stream=True,
        )
        assert denied.headers["content-type"].startswith("application/json"), denied.headers
        assert "data:" not in denied.text
        _assert_budget_refusal(denied, end_user)
        assert _observed(upstream) == []


@pytest.mark.parametrize("stream", (False, True), ids=("non-streaming", "streaming"))
def test_anthropic_messages_metadata_user_id_is_charged_and_budget_enforced(gateway: Gateway, stream: bool) -> None:
    with (
        gateway.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        _observed(upstream)
        end_user: Final = f"integration-end-user-{uuid.uuid4().hex}"
        _new_customer(gateway, end_user, max_budget=0.05)
        scenario.cleanups.callback(gateway.request, "POST", "/customer/delete", {"user_ids": [end_user]})
        scenario_id: Final = f"sc-{uuid.uuid4().hex}"
        response: Final = (
            SseResponse(
                content_type="text/event-stream",
                frames=(
                    "event: message_start\ndata: "
                    '{"type":"message_start","message":{"id":"msg_$REQUEST_ID","type":"message",'
                    '"role":"assistant","model":"claude-sonnet-5-5","content":[],"stop_reason":null,'
                    '"stop_sequence":null,"usage":{"input_tokens":20,"output_tokens":0}}}',
                    "event: content_block_start\ndata: "
                    '{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
                    "event: content_block_delta\ndata: "
                    '{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"scripted answer"}}',
                    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
                    "event: message_delta\ndata: "
                    '{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},'
                    '"usage":{"output_tokens":20}}',
                    'event: message_stop\ndata: {"type":"message_stop"}',
                ),
            )
            if stream
            else JsonResponse(
                content_type="application/json",
                body={
                    "id": "msg_$REQUEST_ID",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-5",
                    "content": [{"type": "text", "text": "scripted answer"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 20, "output_tokens": 20},
                },
            )
        )
        handle: Final = register_scenario(scenario_id, response)
        scenario.cleanups.callback(delete_scenario, handle)
        model: Final = scenario.model(
            model="anthropic/claude-sonnet-5-5",
            api_base=handle.api_base(),
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
        )
        key: Final = scenario.key(models=[model])
        text: Final = f"anthropic end user {uuid.uuid4().hex}"
        body: Final[dict[str, JsonValue]] = {
            "model": model,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": text}],
            "metadata": {"user_id": end_user},
            "stream": stream,
        }
        served: Final = gateway.client.request(
            "POST",
            "/v1/messages",
            json=body,
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        assert served.status_code == 200, served.text
        if stream:
            assert served.headers["content-type"].startswith("text/event-stream"), served.headers
            message_events: Final = tuple(
                _json_object(line.removeprefix("data: ").strip().encode())
                for line in served.text.splitlines()
                if line.startswith("data: ")
            )
            assert tuple(str(event["type"]) for event in message_events) == (
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            )
        else:
            message: Final = _AnthropicMessageResponse.model_validate_json(served.content)
            assert message.type == "message"
            assert message.role == "assistant"
            assert message.content == [_AnthropicTextBlock(type="text", text="scripted answer")]
            assert message.stop_reason == "end_turn"
            assert message.stop_sequence is None
            assert message.usage == _AnthropicMessageUsage(input_tokens=20, output_tokens=20)
        observed: Final = _observed(upstream)
        assert observed == [
            {
                "path": f"/{scenario_id}/v1/messages",
                "authorization": "",
                "body": {
                    "model": "claude-sonnet-5-5",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": text}],
                    "metadata": {"user_id": end_user},
                    "stream": stream,
                },
                "method": "POST",
                "api_key": "",
            }
        ]
        spend: Final = _charged_spend(end_user)
        assert spend == pytest.approx(20 * 0.001 + 20 * 0.002)
        _assert_daily_row(end_user, model, "anthropic/claude-sonnet-5-5")

        denied: Final = gateway.client.request(
            "POST",
            "/v1/messages",
            json={**body, "messages": [{"role": "user", "content": f"again {uuid.uuid4().hex}"}]},
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        _assert_budget_refusal(denied, end_user)
        assert _observed(upstream) == []


@pytest.mark.parametrize("spelling", _CHAT_SPELLINGS)
def test_end_user_id_spelling_is_charged_and_budget_enforced(gateway: Gateway, spelling: str) -> None:
    with (
        gateway.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        _observed(upstream)
        end_user: Final = f"integration-end-user-{uuid.uuid4().hex}"
        _new_customer(gateway, end_user, max_budget=0.05)
        scenario.cleanups.callback(gateway.request, "POST", "/customer/delete", {"user_ids": [end_user]})
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        key: Final = scenario.key(models=[model])

        text: Final = f"end user spelling {uuid.uuid4().hex}"
        served: Final = _chat_request(gateway, model, key, spelling, end_user, text)
        assert served.status_code == 200, served.text
        assert _observed(upstream) == [
            _observation(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": text}], "model": "gpt-4o-mini"},
            )
        ]
        spend: Final = _charged_spend(end_user)
        assert spend == pytest.approx(20 * 0.001 + 20 * 0.002)
        _assert_daily_row(end_user, model)

        denied: Final = _chat_request(gateway, model, key, spelling, end_user, f"again {uuid.uuid4().hex}")
        _assert_budget_refusal(denied, end_user)
        assert _observed(upstream) == []


def test_safety_identifier_on_responses_is_charged_and_budget_enforced(gateway: Gateway) -> None:
    with (
        gateway.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        _observed(upstream)
        scenario_id: Final = f"sc-{uuid.uuid4().hex}"
        handle: Final = register_scenario(
            scenario_id,
            JsonResponse(
                content_type="application/json",
                body={
                    "id": f"resp_{scenario_id}",
                    "object": "response",
                    "created_at": 1759700000,
                    "status": "completed",
                    "model": "gpt-4o-mini",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_1",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "scripted answer", "annotations": []}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 20,
                        "output_tokens": 20,
                        "total_tokens": 40,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            ),
        )
        scenario.cleanups.callback(
            lambda: httpx.delete(f"{handle.control_url}/__scenarios/{handle.scenario_id}", trust_env=False)
        )
        end_user: Final = f"integration-end-user-{uuid.uuid4().hex}"
        _new_customer(gateway, end_user, max_budget=0.05)
        scenario.cleanups.callback(gateway.request, "POST", "/customer/delete", {"user_ids": [end_user]})
        model: Final = scenario.model(
            api_base=f"{gateway.upstream_url}/{handle.scenario_id}/v1",
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
        )
        key: Final = scenario.key(models=[model])

        input_message: Final[dict[str, JsonValue]] = {
            "role": "user",
            "content": [{"type": "input_text", "text": f"responses spelling {uuid.uuid4().hex}"}],
        }

        def call() -> httpx.Response:
            return gateway.request(
                "POST",
                "/v1/responses",
                {"model": model, "input": [input_message], "safety_identifier": end_user},
                key=key,
            )

        served: Final = call()
        assert served.status_code == 200, served.text
        assert _observed(upstream) == [
            _observation(
                f"/{handle.scenario_id}/v1/responses",
                {"model": "gpt-4o-mini", "input": [input_message], "safety_identifier": end_user},
            )
        ]
        spend: Final = _charged_spend(end_user)
        assert spend == pytest.approx(0.06)
        _assert_daily_row(end_user, model)

        denied: Final = call()
        _assert_budget_refusal(denied, end_user)
        assert _observed(upstream) == []


def test_end_user_header_wins_over_body_user(gateway: Gateway) -> None:
    with (
        gateway.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        _observed(upstream)
        header_user: Final = f"integration-end-user-a-{uuid.uuid4().hex}"
        body_user: Final = f"integration-end-user-b-{uuid.uuid4().hex}"
        _new_customer(gateway, header_user, max_budget=0.05)
        _new_customer(gateway, body_user, max_budget=1.0)
        for end_user in (header_user, body_user):
            scenario.cleanups.callback(gateway.request, "POST", "/customer/delete", {"user_ids": [end_user]})
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        key: Final = scenario.key(models=[model])

        text: Final = f"header precedence {uuid.uuid4().hex}"
        served: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": text}], "user": body_user},
            key=key,
            headers={"x-litellm-end-user-id": header_user},
        )
        assert served.status_code == 200, served.text
        assert _observed(upstream) == [
            _observation(
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": text}],
                    "model": "gpt-4o-mini",
                    "user": body_user,
                },
            )
        ]
        assert _charged_spend(header_user) == pytest.approx(0.06)
        _assert_daily_row(header_user, model)
        body_rows: Final = read_rows('SELECT spend FROM "LiteLLM_EndUserTable" WHERE user_id=%s', (body_user,))
        assert all(float(str(row["spend"])) == 0.0 for row in body_rows), body_rows
        assert (
            read_rows(
                'SELECT id FROM "LiteLLM_DailyEndUserSpend" WHERE end_user_id=%s',
                (body_user,),
            )
            == []
        )

        denied: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"again {uuid.uuid4().hex}"}], "user": body_user},
            key=key,
            headers={"x-litellm-end-user-id": header_user},
        )
        _assert_budget_refusal(denied, header_user)
        assert _observed(upstream) == []


def _config_with_general_settings(tmp_path: Path, general_settings: Mapping[str, JsonValue]) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["general_settings"] = {**object_value(config["general_settings"]), **dict(general_settings)}
    path: Final = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_partial_stream_failure_charges_a_cold_end_user_counter(gateway: Gateway, tmp_path: Path) -> None:
    with (
        owned_redis(tmp_path) as counters,
        Redis(host=counters.host, port=counters.port) as redis,
        wire_server(peer(DELIVERED_PIECES)) as upstream,
    ):
        config: Final = _config_with_general_settings(
            tmp_path,
            {
                "disable_budget_reservation": True,
                "coordination_redis": {"host": counters.host, "port": counters.port},
            },
        )
        with (
            owned_proxy(gateway, tmp_path, {}, config=config, workers=2, state=OwnedState.PRIVATE) as candidate,
            candidate.scenario() as scenario,
        ):
            end_user: Final = f"integration-end-user-{uuid.uuid4().hex}"
            counter_key: Final = f"spend:end_user:{end_user}"
            model: Final = priced_model(scenario, upstream)
            _new_customer(candidate, end_user, spend=6.0, models=[model])
            key: Final = scenario.key(models=[model])
            assert redis.mget([counter_key]) == [None]
            assert redis.acl_setuser("default", enabled=True, commands=["-get"])

            response: Final = stream(candidate, model, key, user=end_user)
            assert response.status_code == 200, response.text
            assert PIECE in response.text and 'data: {"error":' in response.text, response.text
            (charge,) = failure_spend(candidate, key)

            assert charge > 0
            landed: Final = eventually(lambda: redis.mget([counter_key])[0], lambda value: value is not None)
            assert float(landed) == pytest.approx(6.0 + charge)


def test_cold_end_user_spend_is_charged_when_redis_denies_get(gateway: Gateway, tmp_path: Path) -> None:
    with owned_redis(tmp_path) as counters, Redis(host=counters.host, port=counters.port) as redis:
        config: Final = _config_with_general_settings(
            tmp_path,
            {
                "disable_budget_reservation": True,
                "coordination_redis": {"host": counters.host, "port": counters.port},
            },
        )
        with (
            owned_proxy(gateway, tmp_path, {}, config=config, workers=2, state=OwnedState.PRIVATE) as candidate,
            candidate.scenario() as scenario,
        ):
            end_user: Final = f"integration-end-user-{uuid.uuid4().hex}"
            counter_key: Final = f"spend:end_user:{end_user}"
            model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
            _new_customer(candidate, end_user, spend=6.0, models=[model])
            scenario.cleanups.callback(candidate.request, "POST", "/customer/delete", {"user_ids": [end_user]})
            key: Final = scenario.key(models=[model])
            assert redis.mget([counter_key]) == [None]
            assert redis.acl_setuser("default", enabled=True, commands=["-get"])

            response: Final = candidate.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": end_user}], "user": end_user},
                key=key,
            )

            assert response.status_code == 200, response.text
            assert response.json()["usage"]["total_tokens"] == 40, response.text
            expected: Final = 6.0 + 20 * 0.001 + 20 * 0.002
            assert eventually(lambda: redis.mget([counter_key]), lambda values: values[0] is not None, seconds=15) == [
                str(expected).encode()
            ]


def test_stale_end_user_budget_counter_keeps_its_expiry_when_redis_denies_expire(
    gateway: Gateway, tmp_path: Path
) -> None:
    with owned_redis(tmp_path) as counters, Redis(host=counters.host, port=counters.port) as redis:
        config: Final = _config_with_general_settings(
            tmp_path,
            {
                "disable_budget_reservation": True,
                "coordination_redis": {"host": counters.host, "port": counters.port},
            },
        )
        with (
            owned_proxy(gateway, tmp_path, {}, config=config, workers=2, state=OwnedState.PRIVATE) as candidate,
            candidate.scenario() as scenario,
        ):
            end_user: Final = f"integration-end-user-{uuid.uuid4().hex}"
            counter_key: Final = f"spend:end_user:{end_user}"
            model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
            _new_customer(candidate, end_user, spend=6.0, max_budget=5.0, models=[model])
            scenario.cleanups.callback(candidate.request, "POST", "/customer/delete", {"user_ids": [end_user]})
            key: Final = scenario.key(models=[model])
            assert redis.set(counter_key, "1.0", ex=300)
            assert redis.acl_setuser("default", enabled=True, commands=["-expire"])

            response: Final = candidate.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": end_user}], "user": end_user},
                key=key,
            )

            assert response.status_code == 422 and response.json()["error"]["type"] == "budget_exceeded", response.text
            assert redis.get(counter_key) == b"6.0"
            assert redis.ttl(counter_key) > 0


def test_reservation_keeps_existing_expiry_when_redis_denies_lease_refresh(gateway: Gateway, tmp_path: Path) -> None:
    release: Final = threading.Event()
    with (
        owned_redis(tmp_path) as counters,
        Redis(host=counters.host, port=counters.port) as redis,
        wire_server(peer(None, gate=release)) as upstream,
    ):
        config: Final = _config_with_general_settings(
            tmp_path,
            {"disable_budget_reservation": False, "coordination_redis": {"host": counters.host, "port": counters.port}},
        )
        with (
            owned_proxy_process(
                gateway, tmp_path, {}, config=config, workers=2, client_timeout=55, state=OwnedState.PRIVATE
            ) as owned,
            owned.gateway.scenario() as scenario,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            model: Final = priced_model(scenario, upstream)
            key: Final = scenario.key(models=[model], max_budget=10)
            counter: Final = f"spend:key:{sha256(key.encode()).hexdigest()}"
            request: Final = pool.submit(stream, owned.gateway, model, key)
            try:
                eventually(upstream.received.qsize, lambda count: count > 0)
                reserved: Final = redis.get(counter)
                expiry: Final = redis.pexpiretime(counter)
                assert reserved is not None and float(reserved) > 0
                assert expiry > 0
                assert redis.acl_log_reset()
                assert redis.acl_setuser("default", enabled=True, commands=["-expire"])
                eventually(
                    lambda: redis.acl_log(),
                    lambda events: any(
                        event["object"] == "expire" and event["reason"] == "command" for event in events
                    ),
                    seconds=40,
                )
                assert (redis.get(counter), redis.pexpiretime(counter)) == (reserved, expiry)
            finally:
                try:
                    assert redis.acl_setuser("default", enabled=True, commands=["+expire"])
                finally:
                    release.set()
            response: Final = request.result()
            assert response.status_code == 200, response.text


def test_cold_end_user_counter_is_invalidated_after_redis_seed_reply_is_lost(gateway: Gateway, tmp_path: Path) -> None:
    end_user: Final = f"integration-end-user-{uuid.uuid4().hex}"
    counter_key: Final = f"spend:end_user:{end_user}"
    with (
        owned_redis(tmp_path) as counters,
        Redis(host=counters.host, port=counters.port) as redis,
        cut_redis_eval_reply(counters.host, counters.port, counter_key) as (port, committed),
    ):
        config: Final = _config_with_general_settings(
            tmp_path,
            {"disable_budget_reservation": True, "coordination_redis": {"host": counters.host, "port": port}},
        )
        with (
            owned_proxy(gateway, tmp_path, {}, config=config, workers=2, state=OwnedState.PRIVATE) as candidate,
            candidate.scenario() as scenario,
        ):
            model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
            _new_customer(candidate, end_user, spend=6.0, models=[model])
            scenario.cleanups.callback(candidate.request, "POST", "/customer/delete", {"user_ids": [end_user]})
            key: Final = scenario.key(models=[model])
            assert redis.get(counter_key) is None

            response: Final = candidate.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": end_user}], "user": end_user},
                key=key,
            )

            assert response.status_code == 200, response.text
            assert committed.get(timeout=15) == b"6.0"
            assert eventually(lambda: redis.get(counter_key), lambda value: value is None, seconds=15) is None


_SLOT_BOUNDS: Final = (0, 5461, 10923, 16384)


@pytest.mark.parametrize("redirect", ("ASK", "MOVED"))
def test_cold_end_user_charges_survive_redis_slot_migration(gateway: Gateway, tmp_path: Path, redirect: str) -> None:
    if redirect == "ASK":
        pytest.skip("Existing LTS bug: the cluster client can exhaust ASK redirects during slot migration")
    with ExitStack() as stack:
        nodes: Final = tuple(stack.enter_context(owned_redis(tmp_path, cluster=True)) for _ in range(3))
        clients: Final = tuple(stack.enter_context(Redis(host=node.host, port=node.port)) for node in nodes)
        for index, client in enumerate(clients):
            client.execute_command("CLUSTER", "ADDSLOTSRANGE", _SLOT_BOUNDS[index], _SLOT_BOUNDS[index + 1] - 1)
            client.execute_command("CLUSTER", "SET-CONFIG-EPOCH", index + 1)
        for node, client in zip(nodes[1:], clients[1:], strict=True):
            bus_port = int(client.config_get("cluster-port")["cluster-port"]) or node.port + 10000
            clients[0].execute_command("CLUSTER", "MEET", node.host, node.port, bus_port)
        eventually(
            lambda: tuple(client.cluster("INFO")["cluster_state"] for client in clients),
            lambda states: states == ("ok",) * 3,
        )
        source, target, third = clients
        source_id: Final = source.execute_command("CLUSTER MYID")
        target_id: Final = target.execute_command("CLUSTER MYID")
        tag: Final = next(str(i) for i in range(100) if key_slot(str(i).encode()) < 5461)
        slot: Final = key_slot(tag.encode())
        config: Final = _config_with_general_settings(
            tmp_path,
            {
                "disable_budget_reservation": True,
                "coordination_redis": {"startup_nodes": [{"host": node.host, "port": node.port} for node in nodes]},
            },
        )
        candidate: Final = stack.enter_context(
            owned_proxy(gateway, tmp_path, {}, config=config, workers=2, state=OwnedState.PRIVATE)
        )
        observer: Final = stack.enter_context(RedisCluster(host=nodes[0].host, port=nodes[0].port))
        scenario: Final = stack.enter_context(candidate.scenario())
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        key: Final = scenario.key(models=[model])
        target.execute_command("CLUSTER SETSLOT", slot, "IMPORTING", source_id)
        source.execute_command("CLUSTER SETSLOT", slot, "MIGRATING", target_id)
        if redirect == "MOVED":
            for node in (target, source, third):
                node.execute_command("CLUSTER SETSLOT", slot, "NODE", target_id)
        end_user: Final = f"integration-{uuid.uuid4().hex}-{{{tag}}}"
        counter_key: Final = f"spend:end_user:{end_user}"
        _new_customer(candidate, end_user, spend=6.0, models=[model])
        scenario.cleanups.callback(candidate.request, "POST", "/customer/delete", {"user_ids": [end_user]})
        with pytest.raises(ResponseError, match=rf"^{redirect} {slot} "):
            source.eval("return redis.call('GET', KEYS[1])", 1, counter_key)
        assert observer.get(counter_key) is None

        response: Final = candidate.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": end_user}], "user": end_user},
            key=key,
        )

        assert response.status_code == 200, response.text
        assert eventually(lambda: observer.get(counter_key), lambda value: value is not None) == b"6.06"


@pytest.mark.parametrize(
    ("general_settings", "injects_user_body_field"),
    (
        pytest.param(
            {"user_header_mappings": [{"header_name": "x-integration-end-user", "litellm_user_role": "customer"}]},
            False,
            id="config-user_header_mappings",
        ),
        pytest.param({"user_header_name": "x-integration-end-user"}, True, id="config-user_header_name"),
    ),
)
def test_configured_end_user_header_is_charged_and_budget_enforced(
    gateway: Gateway, tmp_path: Path, general_settings: Mapping[str, JsonValue], injects_user_body_field: bool
) -> None:
    config: Final = _config_with_general_settings(tmp_path, general_settings)
    with (
        owned_proxy(gateway, tmp_path, {}, config=config) as candidate,
        candidate.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        _observed(upstream)
        end_user: Final = f"integration-end-user-{uuid.uuid4().hex}"
        _new_customer(candidate, end_user, max_budget=0.05)
        scenario.cleanups.callback(candidate.request, "POST", "/customer/delete", {"user_ids": [end_user]})
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        key: Final = scenario.key(models=[model])
        headers: Final = {"x-integration-end-user": end_user}

        text: Final = f"configured header {uuid.uuid4().hex}"
        served: Final = candidate.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": text}]},
            key=key,
            headers=headers,
        )
        assert served.status_code == 200, served.text
        expected_body: Final[dict[str, JsonValue]] = {
            "messages": [{"role": "user", "content": text}],
            "model": "gpt-4o-mini",
        }
        if injects_user_body_field:
            expected_body["user"] = end_user
        assert _observed(upstream) == [_observation("/v1/chat/completions", expected_body)]
        assert _charged_spend(end_user) == pytest.approx(0.06)
        _assert_daily_row(end_user, model)

        denied: Final = candidate.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"again {uuid.uuid4().hex}"}]},
            key=key,
            headers=headers,
        )
        _assert_budget_refusal(denied, end_user)
        assert _observed(upstream) == []
