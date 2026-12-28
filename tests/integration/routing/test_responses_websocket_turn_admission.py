import asyncio
import hashlib
import json
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import partial
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import websockets
import yaml
from integration._support.client import (
    JSON_OBJECT,
    Gateway,
    Scenario,
    eventually,
    gateway_from_environment,
    held,
    list_value,
    object_value,
    string_value,
    until_asserted,
)
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.responses_ws_peer import (
    PROVIDER_MODEL,
    USAGE,
    Peer,
    Script,
    completed,
    create,
    drain,
    events,
    responses_peer,
    turn,
    until_terminal,
)
from integration._support.tls import write_self_signed_cert
from pydantic import JsonValue
from redis import Redis

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 240)

PROXY_CONFIG: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
INPUT_RATE: Final = 0.001
OUTPUT_RATE: Final = 0.002
TURN_SPEND: Final = USAGE["input_tokens"] * INPUT_RATE + USAGE["output_tokens"] * OUTPUT_RATE
TURN_TOKENS: Final = USAGE["total_tokens"]
KEY_TPM_LIMIT: Final = 120
SOCKET_RESERVATION: Final = 60
MANAGED_PROVIDER: Final = "mistral"
SPEND_ROWS_FOR_KEY: Final = (
    "SELECT request_id, spend, status, model_group, call_type, metadata, request_tags, proxy_server_request,"
    ' extract(epoch from "startTime")::float8 AS started_at FROM "LiteLLM_SpendLogs" WHERE api_key = %s'
)
STORED_TIME_RESOLUTION_SECONDS: Final = 0.001
TURN_CHECK_FAULT: Final = "turn_check_fault"
PASSTHROUGH_WORD: Final = "rutabaga"
CRASH_WORD: Final = "parsnip"
FAULTING_TURN_CHECK: Final = f"""
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger


class PassthroughTurnGuardrail(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if "{PASSTHROUGH_WORD}" in str(data.get("input")):
            self.raise_passthrough_exception(violation_message="passthrough blocked {PASSTHROUGH_WORD}", request_data=data)
        return data


class CrashingTurnGuardrail(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if "{CRASH_WORD}" in str(data.get("input")):
            raise RuntimeError("guardrail crashed on {CRASH_WORD}")
        return data


class FaultingTurnCheck(CustomLogger):
    async def async_pre_call_check(self, deployment, parent_otel_span):
        fault = (deployment.get("model_info") or {{}}).get("{TURN_CHECK_FAULT}")
        if fault:
            raise RuntimeError(fault)
        return None


instance = FaultingTurnCheck()
"""
HEAVY_TURN_TOKENS: Final = 600
HEAVY_TURN_USAGE: Final[dict[str, JsonValue]] = {
    "input_tokens": 400,
    "output_tokens": 200,
    "total_tokens": HEAVY_TURN_TOKENS,
}
SOCKET_TPM_LIMIT: Final = 1000
BLOCKED_WORD: Final = "kumquat"
TURN_GUARDRAIL: Final = "ws-turn-content-filter"
PASSTHROUGH_GUARDRAIL: Final = "ws-turn-passthrough"
CRASHING_GUARDRAIL: Final = "ws-turn-crashing"
TURN_GUARDRAIL_CONFIGS: Final[tuple[dict[str, JsonValue], ...]] = (
    {
        "guardrail_name": TURN_GUARDRAIL,
        "litellm_params": {
            "guardrail": "litellm_content_filter",
            "mode": "pre_call",
            "default_on": False,
            "blocked_words": [{"keyword": BLOCKED_WORD, "action": "BLOCK"}],
        },
    },
    {
        "guardrail_name": PASSTHROUGH_GUARDRAIL,
        "litellm_params": {
            "guardrail": "faulting_turn_check.PassthroughTurnGuardrail",
            "mode": "pre_call",
            "default_on": False,
        },
    },
    {
        "guardrail_name": CRASHING_GUARDRAIL,
        "litellm_params": {
            "guardrail": "faulting_turn_check.CrashingTurnGuardrail",
            "mode": "pre_call",
            "default_on": False,
        },
    },
)
FrameReader = Callable[[], int]


@dataclass(frozen=True, slots=True)
class Deployment:
    name: str
    identity: str
    forwarded_turns: FrameReader


def _key_hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _redis() -> Redis:
    return Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]), decode_responses=True)


def _config(
    directory: Path,
    router_settings: Mapping[str, JsonValue],
    callbacks: tuple[str, ...],
    guardrails: tuple[Mapping[str, JsonValue], ...],
) -> Path:
    base: Final = JSON_OBJECT.validate_python(yaml.safe_load(PROXY_CONFIG.read_text()))
    path: Final = directory / "turn-admission.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **base,
                **({"guardrails": [dict(guardrail) for guardrail in guardrails]} if guardrails else {}),
                "general_settings": {**object_value(base["general_settings"]), "store_prompts_in_spend_logs": True},
                "litellm_settings": {
                    **object_value(base["litellm_settings"]),
                    **({"callbacks": list(callbacks)} if callbacks else {}),
                },
                "router_settings": {
                    **object_value(base["router_settings"]),
                    "redis_host": os.environ["REDIS_HOST"],
                    "redis_port": int(os.environ["REDIS_PORT"]),
                    **router_settings,
                },
            }
        )
    )
    return path


@contextmanager
def _admitting_proxy(
    tmp_path_factory: pytest.TempPathFactory,
    cert: tuple[Path, Path],
    router_settings: Mapping[str, JsonValue],
    callback_sources: Mapping[str, str] = MappingProxyType({}),
    guardrails: tuple[Mapping[str, JsonValue], ...] = (),
) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("responses-ws-turn-admission")
    for module, source in callback_sources.items():
        (directory / f"{module}.py").write_text(source)
    config: Final = _config(
        directory, router_settings, tuple(f"{module}.instance" for module in callback_sources), guardrails
    )
    with gateway_from_environment() as base:
        with owned_proxy(
            base,
            directory,
            {
                "SSL_CERT_FILE": str(cert[0]),
                "REDIS_HOST": os.environ["REDIS_HOST"],
                "REDIS_PORT": os.environ["REDIS_PORT"],
            },
            config=config,
        ) as proxy:
            yield proxy


@pytest.fixture(scope="module")
def cert(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return write_self_signed_cert(tmp_path_factory.mktemp("responses-ws-turn-admission-cert"))


@pytest.fixture(scope="module")
def limited(tmp_path_factory: pytest.TempPathFactory, cert: tuple[Path, Path]) -> Iterator[Gateway]:
    with _admitting_proxy(tmp_path_factory, cert, {"optional_pre_call_checks": ["enforce_model_rate_limits"]}) as proxy:
        yield proxy


@pytest.fixture(scope="module")
def faulting(tmp_path_factory: pytest.TempPathFactory, cert: tuple[Path, Path]) -> Iterator[Gateway]:
    with _admitting_proxy(
        tmp_path_factory, cert, {}, {"faulting_turn_check": FAULTING_TURN_CHECK}, TURN_GUARDRAIL_CONFIGS
    ) as proxy:
        yield proxy


@pytest.fixture(scope="module")
def usage_routed(tmp_path_factory: pytest.TempPathFactory, cert: tuple[Path, Path]) -> Iterator[Gateway]:
    with _admitting_proxy(tmp_path_factory, cert, {"routing_strategy": "usage-based-routing-v2"}) as proxy:
        yield proxy


def _native(scenario: Scenario, peer: Peer, **limits: JsonValue) -> Deployment:
    identity: Final = f"ws-admission-{uuid.uuid4().hex}"
    name: Final = scenario.model(
        model_info={"id": identity},
        model=f"openai/{PROVIDER_MODEL}",
        api_base=peer.url,
        input_cost_per_token=INPUT_RATE,
        output_cost_per_token=OUTPUT_RATE,
        **limits,
    )
    return Deployment(
        name, identity, lambda: sum(frame.get("type") == "response.create" for frame in drain(peer.frames))
    )


def _upstream_chats(gateway: Gateway, provider_model: str) -> int:
    with httpx.Client(base_url=gateway.upstream_url, timeout=15, trust_env=False) as upstream:
        observed: Final = JSON_OBJECT.validate_json(upstream.get("/__observations").content)["requests"]
    assert isinstance(observed, list)
    return sum(object_value(object_value(entry)["body"]).get("model") == provider_model for entry in observed)


def _managed(scenario: Scenario, provider_model: str = "", **limits: JsonValue) -> Deployment:
    identity: Final = f"ws-admission-{uuid.uuid4().hex}"
    upstream_model: Final = provider_model or f"ws-managed-{uuid.uuid4().hex}"
    name: Final = scenario.model(
        model_info={"id": identity},
        model=f"{MANAGED_PROVIDER}/{upstream_model}",
        input_cost_per_token=INPUT_RATE,
        output_cost_per_token=OUTPUT_RATE,
        **limits,
    )
    return Deployment(name, identity, lambda: _upstream_chats(scenario.gateway, upstream_model))


def _socket_url(gateway: Gateway, model: str) -> str:
    return f"{str(gateway.client.base_url).rstrip('/').replace('http://', 'ws://')}/v1/responses?model={model}"


@asynccontextmanager
async def _socket(
    gateway: Gateway, key: str, model: str, headers: Mapping[str, str] | None = None
) -> AsyncIterator[websockets.ClientConnection]:
    async with websockets.connect(
        _socket_url(gateway, model),
        additional_headers={"Authorization": f"Bearer {key}", **(headers or {})},
        open_timeout=10,
    ) as connection:
        yield connection


async def _say(connection: websockets.ClientConnection, model: str, text: str = "") -> tuple[dict[str, JsonValue], ...]:
    return await turn(connection, create(model, text or f"turn {uuid.uuid4().hex}"))


def _assert_refused(received: tuple[dict[str, JsonValue], ...]) -> None:
    assert [event.get("type") for event in received] == ["error"], received
    assert received[0]["status"] == 429, received
    assert received[0]["litellm_error_source"] == "proxy_pre_call", received
    assert object_value(received[0]["error"])["type"] == "rate_limit_exceeded", received


def _fresh_minute() -> str:
    eventually(lambda: datetime.now(UTC), lambda now: now.second < 30, seconds=65)
    return datetime.now(UTC).strftime("%H-%M")


def _deployment_spend(deployment: Deployment) -> float:
    with _redis() as redis:
        return float(redis.get(f"deployment_spend:{deployment.identity}:1d") or 0)


def _configured(gateway: Gateway, deployment: Deployment, section: str) -> dict[str, JsonValue]:
    entries: Final = list_value(gateway.get("/model/info", {"litellm_model_id": deployment.identity})["data"])
    return object_value(object_value(entries[0])[section])


def _configured_tpm(gateway: Gateway, deployment: Deployment) -> JsonValue:
    return _configured(gateway, deployment, "litellm_params").get("tpm")


def _tokens_counted(identity: str, minute: str) -> int:
    with _redis() as redis:
        return sum(int(redis.get(key) or 0) for key in redis.scan_iter(f"{identity}:*:tpm:{minute}"))


def _settled_count(read: Callable[[], int]) -> int:
    reached: Final = eventually(read, lambda tokens: tokens > 0, seconds=15)
    return held(read, lambda tokens: tokens == reached, holding=3, seconds=20)


async def _turns_against_tpm(
    gateway: Gateway, key: str, deployment: Deployment
) -> tuple[tuple[dict[str, JsonValue], ...], tuple[dict[str, JsonValue], ...], tuple[dict[str, JsonValue], ...], int]:
    minute: Final = await asyncio.to_thread(_fresh_minute)
    tokens: Final = partial(_tokens_counted, deployment.identity, minute)
    async with _socket(gateway, key, deployment.name) as connection:
        first: Final = await _say(connection, deployment.name)
        counted_after_first: Final = await asyncio.to_thread(_settled_count, tokens)
        second: Final = await _say(connection, deployment.name)
        if second[-1].get("type") == "response.completed":
            await _until(tokens, lambda counted: counted > counted_after_first)
        return first, second, await _say(connection, deployment.name), counted_after_first


async def _until(read: Callable[[], float], satisfied: Callable[[float], bool]) -> float:
    return await asyncio.to_thread(eventually, read, satisfied, 15)


def _failures_now(gateway: Gateway, key: str) -> list[dict[str, JsonValue]]:
    return [row for row in gateway.rows(SPEND_ROWS_FOR_KEY, (_key_hash(key),)) if row["status"] == "failure"]


def _failure_rows(gateway: Gateway, key: str, count: int = 1) -> list[dict[str, JsonValue]]:
    return eventually(lambda: _failures_now(gateway, key), lambda found: len(found) >= count, seconds=70)


def _settled_failure_rows(gateway: Gateway, key: str, count: int) -> list[dict[str, JsonValue]]:
    return held(lambda: _failures_now(gateway, key), lambda found: len(found) == count, holding=5, seconds=70)


@dataclass(frozen=True, slots=True)
class AnsweredTurn:
    text: str
    sent_at: float
    answered_at: float
    received: tuple[dict[str, JsonValue], ...]


async def _timed_turn(connection: websockets.ClientConnection, model: str, label: str) -> AnsweredTurn:
    text: Final = f"{label} {uuid.uuid4().hex}"
    sent_at: Final = time.time()
    received: Final = await _say(connection, model, text)
    return AnsweredTurn(text, sent_at, time.time(), received)


def _stored_text(row: Mapping[str, JsonValue]) -> str:
    message: Final = object_value(list_value(object_value(row["proxy_server_request"])["input"])[0])
    return string_value(object_value(list_value(message["content"])[0])["text"])


def _assert_logged_as_its_own_failure(
    row: Mapping[str, JsonValue], turn: AnsweredTurn, deployment: Deployment
) -> dict[str, JsonValue]:
    assert _stored_text(row) == turn.text, row
    started_at: Final = row["started_at"]
    assert isinstance(started_at, float), row
    assert turn.sent_at - STORED_TIME_RESOLUTION_SECONDS <= started_at, (turn, row)
    assert started_at <= turn.answered_at + STORED_TIME_RESOLUTION_SECONDS, (turn, row)
    assert row["model_group"] == deployment.name, row
    assert row["call_type"] == "_aresponses_websocket", row
    assert float(row["spend"]) == 0.0, row
    return object_value(object_value(row["metadata"])["error_information"])


@pytest.mark.parametrize("relay", ("native", "managed"))
def test_each_turn_past_the_deployment_budget_is_refused_on_the_open_socket_and_logged_as_its_own_failure(
    limited: Gateway, cert: tuple[Path, Path], relay: str
) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        budget: Final = {"max_budget": TURN_SPEND / 2, "budget_duration": "1d"}
        deployment: Final = _native(scenario, peer, **budget) if relay == "native" else _managed(scenario, **budget)
        key: Final = scenario.key(models=[deployment.name])
        tag: Final = f"ws-turn-{uuid.uuid4().hex}"

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], tuple[AnsweredTurn, ...], list[str]]:
            async with _socket(limited, key, deployment.name, {"x-litellm-tags": tag}) as connection:
                first: Final = await _say(connection, deployment.name)
                await _until(lambda: _deployment_spend(deployment), lambda spent: spent > TURN_SPEND / 2)
                refused: Final = (
                    await _timed_turn(connection, deployment.name, "second"),
                    await _timed_turn(connection, deployment.name, "third"),
                )
                logged_while_open: Final = await asyncio.to_thread(_failure_rows, limited, key, len(refused))
                return first, refused, [string_value(row["request_id"]) for row in logged_while_open]

        first, refused, logged_while_open = asyncio.run(session())

        completed(first)
        for answered in refused:
            _assert_refused(answered.received)
        assert deployment.forwarded_turns() == 1
        failures: Final = _settled_failure_rows(limited, key, len(refused))
        assert sorted(string_value(row["request_id"]) for row in failures) == sorted(logged_while_open), failures
        assert len(set(logged_while_open)) == len(refused), failures
        by_text: Final = {_stored_text(row): row for row in failures}
        for answered in refused:
            row = by_text[answered.text]
            error = _assert_logged_as_its_own_failure(row, answered, deployment)
            assert str(error["error_code"]) == "429", error
            assert tag in list_value(row["request_tags"]), row


def test_a_refused_turn_s_failure_row_leaves_the_socket_s_parallel_slot_held_until_the_socket_closes(
    limited: Gateway, cert: tuple[Path, Path]
) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        deployment: Final = _native(scenario, peer, max_budget=TURN_SPEND / 2, budget_duration="1d")
        key: Final = scenario.key(models=[deployment.name], max_parallel_requests=1)

        async def opened_once() -> tuple[tuple[dict[str, JsonValue], ...], int | None]:
            async with _socket(limited, key, deployment.name) as connection:
                received: Final = await _say(connection, deployment.name)
                await asyncio.wait_for(connection.wait_closed(), timeout=20)
                return received, connection.close_code

        async def second_socket_while_the_first_is_open() -> None:
            async with _socket(limited, key, deployment.name) as holding:
                completed(await _say(holding, deployment.name))
                await _until(lambda: _deployment_spend(deployment), lambda spent: spent > TURN_SPEND / 2)
                _assert_refused(await _say(holding, deployment.name))
                await asyncio.to_thread(_failure_rows, limited, key)
                second, second_close_code = await opened_once()
                _assert_refused(second)
                assert "max_parallel_requests" in string_value(object_value(second[0]["error"])["message"]), second
                assert second_close_code == 1008, second

        def reopened_once_the_slot_frees() -> tuple[tuple[dict[str, JsonValue], ...], int | None]:
            try:
                received, close_code = asyncio.run(opened_once())
            except websockets.exceptions.InvalidStatus as refused:
                raise AssertionError(refused) from refused
            assert close_code != 1008, received
            return received, close_code

        asyncio.run(second_socket_while_the_first_is_open())
        reopened, _ = until_asserted(reopened_once_the_slot_frees, seconds=15)

        _assert_refused(reopened)
        assert deployment.forwarded_turns() == 1


def _set_turn_check_fault(gateway: Gateway, deployment: Deployment, fault: str) -> None:
    gateway.request(
        "PATCH",
        f"/model/{deployment.identity}/update",
        {"model_info": {"id": deployment.identity, TURN_CHECK_FAULT: fault}},
    ).raise_for_status()
    eventually(
        lambda: _configured(gateway, deployment, "model_info").get(TURN_CHECK_FAULT) or "",
        lambda configured: configured == fault,
        seconds=15,
    )


def _assert_turn_check_failed(received: tuple[dict[str, JsonValue], ...], fault: str) -> None:
    assert [event.get("type") for event in received] == ["error"], received
    assert received[0]["status"] == 500, received
    error: Final = object_value(received[0]["error"])
    assert error["type"] == "server_error", received
    assert fault in string_value(error["message"]), received


def _first_turn_held_until(release: threading.Event) -> Script:
    def script(response_id: str) -> tuple[dict[str, JsonValue], ...]:
        if response_id == "resp_peer_1":
            release.wait(timeout=60)
        return events(f"resp_{uuid.uuid4().hex}", "seven")

    return script


@pytest.mark.parametrize("relay", ("native", "managed"))
def test_a_turn_whose_admission_check_fails_gets_a_500_frame_and_the_socket_serves_the_next_turn(
    faulting: Gateway, cert: tuple[Path, Path], relay: str
) -> None:
    with responses_peer(cert) as peer, faulting.scenario() as scenario:
        deployment: Final = _native(scenario, peer) if relay == "native" else _managed(scenario)
        key: Final = scenario.key(models=[deployment.name])
        fault: Final = f"turn check unavailable {uuid.uuid4().hex}"

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], tuple[AnsweredTurn, ...], AnsweredTurn]:
            async with _socket(faulting, key, deployment.name) as connection:
                first: Final = await _say(connection, deployment.name)
                await asyncio.to_thread(_set_turn_check_fault, faulting, deployment, fault)
                failed: Final = (
                    await _timed_turn(connection, deployment.name, "second"),
                    await _timed_turn(connection, deployment.name, "third"),
                )
                await asyncio.to_thread(_set_turn_check_fault, faulting, deployment, "")
                return first, failed, await _timed_turn(connection, deployment.name, "fourth")

        first, failed, fourth = asyncio.run(session())

        completed(first)
        for answered in failed:
            _assert_turn_check_failed(answered.received, fault)
        completed(fourth.received)
        assert deployment.forwarded_turns() == 2
        failures: Final = _settled_failure_rows(faulting, key, len(failed))
        assert len({row["request_id"] for row in failures}) == len(failed), failures
        by_text: Final = {_stored_text(row): row for row in failures}
        for answered in failed:
            recorded = _assert_logged_as_its_own_failure(by_text[answered.text], answered, deployment)
            assert fault in string_value(recorded["error_message"]), recorded


UPSTREAM_FAILURES_SCRIPTED: Final = 30


def _script_upstream_failures(gateway: Gateway, provider_model: str, status: int) -> None:
    with httpx.Client(base_url=gateway.upstream_url, timeout=15, trust_env=False) as upstream:
        upstream.post(
            f"/__scripts/{provider_model}", json={"statuses": [status] * UPSTREAM_FAILURES_SCRIPTED}
        ).raise_for_status()


def _clear_upstream_script(gateway: Gateway, provider_model: str) -> None:
    with httpx.Client(base_url=gateway.upstream_url, timeout=15, trust_env=False) as upstream:
        upstream.delete(f"/__scripts/{provider_model}").raise_for_status()


def _assert_turn_ended_by_one_error_frame(
    received: tuple[dict[str, JsonValue], ...], status: int, *, error_source: str
) -> None:
    assert [event.get("type") for event in received].count("error") == 1, received
    assert received[-1].get("type") == "error", received
    assert received[-1].get("status") == status, received
    assert received[-1].get("litellm_error_source") == error_source, received


def _assert_completed_without_error(received: tuple[dict[str, JsonValue], ...]) -> None:
    assert "error" not in [event.get("type") for event in received], received
    completed(received)


@pytest.mark.parametrize("status", (503, 429, 400))
def test_a_managed_turn_whose_provider_call_fails_gets_an_error_frame_with_the_provider_status(
    faulting: Gateway, status: int
) -> None:
    """Regression: Codex ignores an error frame without a numeric status and hangs on the open socket."""
    with faulting.scenario() as scenario:
        provider_model: Final = f"ws-managed-{uuid.uuid4().hex}"
        deployment: Final = _managed(scenario, provider_model)
        key: Final = scenario.key(models=[deployment.name])

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(faulting, key, deployment.name) as connection:
                first: Final = await _say(connection, deployment.name)
                await asyncio.to_thread(_script_upstream_failures, faulting, provider_model, status)
                failed: Final = await _say(connection, deployment.name)
                await asyncio.to_thread(_clear_upstream_script, faulting, provider_model)
                return first, failed, await _say(connection, deployment.name)

        first, failed, after = asyncio.run(session())

        _assert_completed_without_error(first)
        _assert_turn_ended_by_one_error_frame(failed, status, error_source="managed_exception")
        _assert_completed_without_error(after)


def test_a_managed_socket_frame_that_is_not_json_gets_a_400_error_frame_and_the_next_turn_completes(
    faulting: Gateway,
) -> None:
    """Regression: the malformed-frame error must carry status 400 so the client stops waiting on it."""
    with faulting.scenario() as scenario:
        deployment: Final = _managed(scenario)
        key: Final = scenario.key(models=[deployment.name])

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(faulting, key, deployment.name) as connection:
                first: Final = await _say(connection, deployment.name)
                rejected: Final = await turn(connection, f"not json {uuid.uuid4().hex}")
                return first, rejected, await _say(connection, deployment.name)

        first, rejected, after = asyncio.run(session())

        _assert_completed_without_error(first)
        _assert_turn_ended_by_one_error_frame(rejected, 400, error_source="proxy_pre_call")
        _assert_completed_without_error(after)
        assert deployment.forwarded_turns() == 2


def test_managed_turns_that_succeed_stream_from_created_to_completed_with_no_error_frame(faulting: Gateway) -> None:
    """Guard: successful managed turns keep their frames."""
    with faulting.scenario() as scenario:
        deployment: Final = _managed(scenario)
        key: Final = scenario.key(models=[deployment.name])

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(faulting, key, deployment.name) as connection:
                return (await _say(connection, deployment.name), await _say(connection, deployment.name))

        turns: Final = asyncio.run(session())

        for received in turns:
            _assert_completed_without_error(received)
            assert "response.created" in [event.get("type") for event in received], received
        assert deployment.forwarded_turns() == 2


def _provider_error_on_second_turn(error: Mapping[str, JsonValue]) -> Script:
    def script(response_id: str) -> tuple[dict[str, JsonValue], ...]:
        if response_id == "resp_peer_2":
            return (dict(error),)
        return events(f"resp_{uuid.uuid4().hex}", "seven")

    return script


def test_a_native_turn_the_provider_fails_relays_the_provider_error_frame_unchanged(
    faulting: Gateway, cert: tuple[Path, Path]
) -> None:
    """Guard: the native relay forwards the provider's own error frame as is."""
    error: Final = MappingProxyType(
        {
            "type": "error",
            "status": 503,
            "error": {"type": "server_error", "code": "server_is_overloaded", "message": f"busy {uuid.uuid4().hex}"},
        }
    )
    with responses_peer(cert, _provider_error_on_second_turn(error)) as peer, faulting.scenario() as scenario:
        deployment: Final = _native(scenario, peer)
        key: Final = scenario.key(models=[deployment.name])

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(faulting, key, deployment.name) as connection:
                return (
                    await _say(connection, deployment.name),
                    await _say(connection, deployment.name),
                    await _say(connection, deployment.name),
                )

        first, failed, after = asyncio.run(session())

        _assert_completed_without_error(first)
        assert failed == (dict(error),), failed
        _assert_completed_without_error(after)
        assert deployment.forwarded_turns() == 3


@contextmanager
def _relay_deployment(relay: str, scenario: Scenario, cert: tuple[Path, Path]) -> Iterator[Deployment]:
    if relay == "managed":
        yield _managed(scenario)
        return
    with responses_peer(cert) as peer:
        yield _native(scenario, peer)


@pytest.mark.parametrize("relay", ("managed", "native"))
@pytest.mark.parametrize(
    ("guardrail", "blocked_word", "status", "error_type"),
    (
        (TURN_GUARDRAIL, BLOCKED_WORD, 400, "invalid_request_error"),
        (PASSTHROUGH_GUARDRAIL, PASSTHROUGH_WORD, 400, "invalid_request_error"),
        (CRASHING_GUARDRAIL, CRASH_WORD, 500, "server_error"),
    ),
    ids=("raising", "passthrough", "crashing"),
)
def test_a_turn_a_guardrail_stops_gets_an_error_frame_with_its_status_and_the_socket_serves_the_next_turn(
    faulting: Gateway,
    cert: tuple[Path, Path],
    relay: str,
    guardrail: str,
    blocked_word: str,
    status: int,
    error_type: str,
) -> None:
    """Regression: Codex ignores the guardrail's error frame without a numeric status and hangs on the open socket,
    retries a passthrough block sent as a 5xx, and should not read a crashed guardrail as a bad request."""
    with faulting.scenario() as scenario, _relay_deployment(relay, scenario, cert) as deployment:
        key: Final = scenario.key(models=[deployment.name], guardrails=[guardrail])

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(faulting, key, deployment.name) as connection:
                return (
                    await _say(connection, deployment.name),
                    await _say(connection, deployment.name, f"{blocked_word} {uuid.uuid4().hex}"),
                    await _say(connection, deployment.name),
                )

        first, blocked, after = asyncio.run(session())

        _assert_completed_without_error(first)
        _assert_turn_ended_by_one_error_frame(blocked, status, error_source="proxy_pre_call")
        error: Final = object_value(blocked[-1]["error"])
        assert error["type"] == error_type, blocked
        assert blocked_word in string_value(error["message"]), blocked
        _assert_completed_without_error(after)
        assert deployment.forwarded_turns() == 2


@pytest.mark.parametrize(
    ("model_in_url", "first_frame"),
    (
        pytest.param(True, "not json", id="not-json"),
        pytest.param(True, json.dumps({"type": "response.cancel"}), id="not-response-create"),
        pytest.param(False, json.dumps({"type": "response.create", "input": "hi"}), id="no-model"),
    ),
)
def test_a_first_frame_the_socket_cannot_start_from_gets_a_400_error_frame_before_the_1008_close(
    faulting: Gateway, model_in_url: bool, first_frame: str
) -> None:
    """Regression: every error frame on the socket carries the HTTP status a client like Codex reads."""
    with faulting.scenario() as scenario:
        deployment: Final = _managed(scenario)
        key: Final = scenario.key(models=[deployment.name])
        with_model: Final = _socket_url(faulting, deployment.name)
        url: Final = with_model if model_in_url else with_model.split("?", 1)[0]

        async def rejected() -> tuple[dict[str, JsonValue], int | None]:
            async with websockets.connect(
                url, additional_headers={"Authorization": f"Bearer {key}"}, open_timeout=10
            ) as connection:
                await connection.send(first_frame)
                received: Final = JSON_OBJECT.validate_json(await asyncio.wait_for(connection.recv(), timeout=20))
                await asyncio.wait_for(connection.wait_closed(), timeout=20)
                return received, connection.close_code

        received, close_code = asyncio.run(rejected())

        assert received["type"] == "error", received
        assert received["status"] == 400, received
        assert received["litellm_error_source"] == "proxy_pre_call", received
        assert object_value(received["error"])["type"] == "invalid_request_error", received
        assert close_code == 1008, close_code
        assert deployment.forwarded_turns() == 0


def test_a_turn_still_streaming_when_the_next_turns_check_fails_completes_and_is_billed(
    faulting: Gateway, cert: tuple[Path, Path]
) -> None:
    release: Final = threading.Event()
    with responses_peer(cert, _first_turn_held_until(release)) as peer, faulting.scenario() as scenario:
        deployment: Final = _native(scenario, peer)
        key: Final = scenario.key(models=[deployment.name])
        fault: Final = f"turn check unavailable {uuid.uuid4().hex}"

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(faulting, key, deployment.name) as connection:
                try:
                    await connection.send(create(deployment.name, f"streaming {uuid.uuid4().hex}"))
                    await asyncio.to_thread(_set_turn_check_fault, faulting, deployment, fault)
                    rejected: Final = await _say(connection, deployment.name)
                finally:
                    release.set()
                return rejected, await until_terminal(connection, ())

        rejected, streamed = asyncio.run(session())

        _assert_turn_check_failed(rejected, fault)
        billed: Final = completed(streamed)
        assert deployment.forwarded_turns() == 1
        rows: Final = eventually(
            lambda: faulting.rows(SPEND_ROWS_FOR_KEY, (_key_hash(key),)),
            lambda found: any(row["request_id"] == billed["id"] for row in found),
            seconds=70,
        )
        row: Final = next(row for row in rows if row["request_id"] == billed["id"])
        assert row["status"] == "success", row
        assert float(row["spend"]) == pytest.approx(TURN_SPEND), row


def test_a_socket_opened_after_websocket_turns_spent_the_budget_is_refused_and_so_is_http(
    limited: Gateway, cert: tuple[Path, Path]
) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        deployment: Final = _native(scenario, peer, max_budget=TURN_SPEND / 2, budget_duration="1d")
        key: Final = scenario.key(models=[deployment.name])

        async def spend_then_reopen() -> tuple[tuple[dict[str, JsonValue], ...], int | None]:
            async with _socket(limited, key, deployment.name) as spending:
                completed(await _say(spending, deployment.name))
            await _until(lambda: _deployment_spend(deployment), lambda spent: spent > TURN_SPEND / 2)
            async with _socket(limited, key, deployment.name) as refused:
                received: Final = await _say(refused, deployment.name)
                await asyncio.wait_for(refused.wait_closed(), timeout=20)
                return received, refused.close_code

        received, close_code = asyncio.run(spend_then_reopen())

        _assert_refused(received)
        assert close_code == 1011, close_code
        assert peer.paths.qsize() == 1
        assert deployment.forwarded_turns() == 1
        http: Final = limited.request(
            "POST", "/v1/responses", {"model": deployment.name, "input": f"after {uuid.uuid4().hex}"}, key=key
        )
        assert http.status_code == 429, http.text
        assert peer.paths.qsize() == 1


def test_a_socket_the_router_refuses_to_open_gets_the_status_and_message_http_returns(
    limited: Gateway, cert: tuple[Path, Path]
) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        name: Final = scenario.model(
            model=f"openai/{PROVIDER_MODEL}",
            api_base=peer.url,
            tags=[f"granted-{uuid.uuid4().hex}"],
            model_info={"enable_tag_filtering": True},
        )
        key: Final = scenario.key(models=[name])
        foreign: Final = {"x-litellm-tags": f"foreign-{uuid.uuid4().hex}"}
        http: Final = limited.request(
            "POST", "/v1/responses", {"model": name, "input": "tag routing"}, key=key, headers=foreign
        )
        assert http.status_code != 200, http.text
        http_error: Final = object_value(JSON_OBJECT.validate_json(http.content)["error"])

        async def refused_open() -> tuple[dict[str, JsonValue], ...]:
            async with _socket(limited, key, name, foreign) as connection:
                return await _say(connection, name)

        received: Final = asyncio.run(refused_open())

        assert [event.get("type") for event in received] == ["error"], received
        assert received[0]["status"] == http.status_code, (received, http.text)
        assert object_value(received[0]["error"])["message"] == string_value(http_error["message"]), (
            received,
            http.text,
        )
        assert peer.paths.qsize() == 0


def test_each_turn_counts_as_one_request_toward_the_deployment_rpm(limited: Gateway, cert: tuple[Path, Path]) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        deployment: Final = _native(scenario, peer, rpm=1)
        key: Final = scenario.key(models=[deployment.name])
        _fresh_minute()

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(limited, key, deployment.name) as connection:
                return (await _say(connection, deployment.name), await _say(connection, deployment.name))

        first, second = asyncio.run(session())

        completed(first)
        _assert_refused(second)
        assert deployment.forwarded_turns() == 1


def test_a_deployment_tpm_refuses_a_turn_only_once_earlier_turns_used_it_up(
    limited: Gateway, cert: tuple[Path, Path]
) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        deployment: Final = _native(scenario, peer, tpm=TURN_TOKENS + 2)
        key: Final = scenario.key(models=[deployment.name])

        first, second, third, counted_after_first = asyncio.run(_turns_against_tpm(limited, key, deployment))

        completed(first)
        completed(second)
        _assert_refused(third)
        assert counted_after_first == TURN_TOKENS
        assert deployment.forwarded_turns() == 2


def test_a_tpm_limit_lowered_while_the_socket_is_open_applies_to_its_next_turn(
    limited: Gateway, cert: tuple[Path, Path]
) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        deployment: Final = _native(scenario, peer, tpm=100 * TURN_TOKENS)
        key: Final = scenario.key(models=[deployment.name])
        minute: Final = _fresh_minute()

        def lower_tpm() -> None:
            limited.request(
                "PATCH", f"/model/{deployment.identity}/update", {"litellm_params": {"tpm": TURN_TOKENS - 2}}
            ).raise_for_status()
            eventually(lambda: _configured_tpm(limited, deployment), lambda tpm: tpm == TURN_TOKENS - 2, seconds=15)

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(limited, key, deployment.name) as connection:
                first: Final = await _say(connection, deployment.name)
                await _until(partial(_tokens_counted, deployment.identity, minute), lambda tokens: tokens > 0)
                await asyncio.to_thread(lower_tpm)
                return (first, await _say(connection, deployment.name))

        first, second = asyncio.run(session())

        completed(first)
        _assert_refused(second)
        assert deployment.forwarded_turns() == 1


def test_a_socket_on_an_otpm_limited_deployment_serves_every_turn(limited: Gateway, cert: tuple[Path, Path]) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        deployment: Final = _native(scenario, peer, otpm=10_000)
        key: Final = scenario.key(models=[deployment.name])
        _fresh_minute()

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(limited, key, deployment.name) as connection:
                return tuple([await _say(connection, deployment.name) for _ in range(5)])

        turns: Final = asyncio.run(session())

        assert [completed(received)["status"] for received in turns] == ["completed"] * 5
        assert deployment.forwarded_turns() == 5


async def _one_turn_socket(gateway: Gateway, key: str, model: str) -> tuple[dict[str, JsonValue], ...]:
    async with _socket(gateway, key, model) as connection:
        return await _say(connection, model)


def test_a_closed_socket_gives_back_its_key_tpm_reservation_so_the_next_socket_is_served(
    limited: Gateway, cert: tuple[Path, Path]
) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        deployment: Final = _native(scenario, peer)
        key: Final = scenario.key(
            models=[deployment.name],
            tpm_limit=KEY_TPM_LIMIT,
            metadata={"default_estimated_output_tokens": SOCKET_RESERVATION},
        )

        def served_and_closed() -> tuple[tuple[dict[str, JsonValue], ...], str]:
            received: Final = asyncio.run(_one_turn_socket(limited, key, deployment.name))
            closed_in: Final = datetime.now(UTC).strftime("%H-%M")
            if received[-1].get("type") != "response.completed":
                return received, closed_in
            billed: Final = completed(received)["id"]
            eventually(
                lambda: limited.rows(SPEND_ROWS_FOR_KEY, (_key_hash(key),)),
                lambda found: any(row["request_id"] == billed for row in found),
                seconds=70,
            )
            eventually(
                partial(_key_tokens, key),
                lambda tokens: tokens <= KEY_TPM_LIMIT - SOCKET_RESERVATION,
                seconds=15,
            )
            return received, closed_in

        minute: Final = _fresh_minute()
        sockets: Final = tuple(served_and_closed() for _ in range(3))

        assert [received[-1].get("type") for received, _ in sockets] == ["response.completed"] * 3, sockets
        assert {closed_in for _, closed_in in sockets} == {minute}, sockets
        assert deployment.forwarded_turns() == 3


IO_TOKEN_LIMIT: Final = 10_000
TOKENS_PER_TURN: Final = MappingProxyType({"itpm": USAGE["input_tokens"], "otpm": USAGE["output_tokens"]})


def _io_tokens_counted(identity: str, kind: str, minute: str) -> int:
    with _redis() as redis:
        return sum(int(redis.get(key) or 0) for key in redis.scan_iter(f"global_router:{identity}:*:{kind}:{minute}"))


def _add_io_tokens(deployment: Deployment, kind: str, minute: str, tokens: int) -> None:
    with _redis() as redis:
        redis.incrby(f"global_router:{deployment.identity}:openai/{PROVIDER_MODEL}:{kind}:{minute}", tokens)


async def _say_until_counted(
    connection: websockets.ClientConnection, deployment: Deployment, counted: Callable[[], float], expected: int
) -> tuple[dict[str, JsonValue], ...]:
    received: Final = await _say(connection, deployment.name)
    await _until(counted, lambda tokens: tokens == expected)
    return received


@pytest.mark.parametrize("kind", ("otpm", "itpm"))
def test_a_turn_is_refused_once_earlier_turns_fill_the_deployment_io_token_limit(
    limited: Gateway, cert: tuple[Path, Path], kind: str
) -> None:
    per_turn: Final = TOKENS_PER_TURN[kind]
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        deployment: Final = _native(scenario, peer, **{kind: IO_TOKEN_LIMIT})
        key: Final = scenario.key(models=[deployment.name])
        minute: Final = _fresh_minute()
        counted: Final = partial(_io_tokens_counted, deployment.identity, kind, minute)

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(limited, key, deployment.name) as connection:
                first: Final = await _say_until_counted(connection, deployment, counted, per_turn)
                await asyncio.to_thread(_add_io_tokens, deployment, kind, minute, IO_TOKEN_LIMIT - 5 * per_turn)
                answered: Final = tuple(
                    [
                        await _say_until_counted(
                            connection, deployment, counted, IO_TOKEN_LIMIT - (5 - number) * per_turn
                        )
                        for number in range(2, 6)
                    ]
                )
                return (first, *answered, await _say(connection, deployment.name))

        turns: Final = asyncio.run(session())

        assert [completed(received)["status"] for received in turns[:5]] == ["completed"] * 5
        _assert_refused(turns[5])
        assert deployment.forwarded_turns() == 5
        assert held(counted, lambda tokens: tokens == IO_TOKEN_LIMIT, holding=3, seconds=20) == IO_TOKEN_LIMIT


def test_a_socket_at_half_its_deployment_otpm_serves_ten_turns(limited: Gateway, cert: tuple[Path, Path]) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        deployment: Final = _native(scenario, peer, otpm=IO_TOKEN_LIMIT)
        key: Final = scenario.key(models=[deployment.name])
        minute: Final = _fresh_minute()
        _add_io_tokens(deployment, "otpm", minute, IO_TOKEN_LIMIT // 2)

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(limited, key, deployment.name) as connection:
                return tuple([await _say(connection, deployment.name) for _ in range(10)])

        turns: Final = asyncio.run(session())

        assert [completed(received)["status"] for received in turns] == ["completed"] * 10
        assert deployment.forwarded_turns() == 10
        expected: Final = IO_TOKEN_LIMIT // 2 + 10 * USAGE["output_tokens"]
        counted: Final = partial(_io_tokens_counted, deployment.identity, "otpm", minute)
        assert held(counted, lambda tokens: tokens == expected, holding=3, seconds=20) == expected


@pytest.mark.parametrize("relay", ("native", "managed"))
def test_every_turn_counts_its_actual_tokens_toward_the_deployment_itpm_and_otpm(
    limited: Gateway, cert: tuple[Path, Path], relay: str
) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        limits: Final = {"itpm": 1_000_000, "otpm": 1_000_000}
        deployment: Final = _native(scenario, peer, **limits) if relay == "native" else _managed(scenario, **limits)
        key: Final = scenario.key(models=[deployment.name])
        minute: Final = _fresh_minute()

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(limited, key, deployment.name) as connection:
                return tuple([await _say(connection, deployment.name) for _ in range(3)])

        turns: Final = asyncio.run(session())

        usages: Final = tuple(object_value(completed(received)["usage"]) for received in turns)
        expected: Final = {
            "itpm": sum(int(str(usage["input_tokens"])) for usage in usages),
            "otpm": sum(int(str(usage["output_tokens"])) for usage in usages),
        }
        assert any(tokens > 0 for tokens in expected.values()), usages
        counted: Final = {
            kind: held(
                partial(_io_tokens_counted, deployment.identity, kind, minute),
                lambda tokens, kind=kind: tokens == expected[kind],
                holding=3,
                seconds=20,
            )
            for kind in expected
        }
        assert counted == expected


def test_usage_based_routing_refuses_a_turn_only_once_earlier_turns_used_up_the_deployment_tpm(
    usage_routed: Gateway, cert: tuple[Path, Path]
) -> None:
    with responses_peer(cert) as peer, usage_routed.scenario() as scenario:
        deployment: Final = _native(scenario, peer, tpm=TURN_TOKENS + 2)
        key: Final = scenario.key(models=[deployment.name])

        first, second, third, counted_after_first = asyncio.run(_turns_against_tpm(usage_routed, key, deployment))

        completed(first)
        completed(second)
        _assert_refused(third)
        assert counted_after_first == TURN_TOKENS
        assert deployment.forwarded_turns() == 2


def _heavy_turn(response_id: str) -> tuple[dict[str, JsonValue], ...]:
    *started, done = events(response_id, "heavy")
    return (*started, {**done, "response": {**object_value(done["response"]), "usage": HEAVY_TURN_USAGE}})


def _counted_tokens(counter: str) -> int:
    with _redis() as redis:
        return int(redis.get(counter) or 0)


def _chat(gateway: Gateway, key: str, model: str, headers: Mapping[str, str] | None = None) -> httpx.Response:
    return gateway.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": f"after the socket {uuid.uuid4().hex}"}]},
        key=key,
        headers=headers,
    )


def _two_heavy_turns_then_chat(
    gateway: Gateway,
    cert: tuple[Path, Path],
    counter: Callable[[str], str],
    headers: Mapping[str, str],
    **limits: JsonValue,
) -> httpx.Response:
    with responses_peer(cert, _heavy_turn) as peer, gateway.scenario() as scenario:
        deployment: Final = _native(scenario, peer)
        chat: Final = scenario.model()
        key: Final = scenario.key(models=[deployment.name, chat], **limits)
        _fresh_minute()

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(gateway, key, deployment.name, headers) as connection:
                return (await _say(connection, deployment.name), await _say(connection, deployment.name))

        turns: Final = asyncio.run(session())

        assert [completed(received)["status"] for received in turns] == ["completed"] * 2
        eventually(
            partial(_counted_tokens, counter(key)),
            lambda tokens: tokens >= 2 * HEAVY_TURN_TOKENS,
            seconds=15,
        )
        return _chat(gateway, key, chat, headers)


def test_websocket_turn_tokens_count_toward_the_key_tpm_so_its_next_http_call_is_refused(
    limited: Gateway, cert: tuple[Path, Path]
) -> None:
    refused: Final = _two_heavy_turns_then_chat(
        limited, cert, lambda key: f"{{api_key:{_key_hash(key)}}}:tokens", {}, tpm_limit=SOCKET_TPM_LIMIT
    )

    assert refused.status_code == 429, refused.text
    assert "token" in refused.text.lower(), refused.text


def test_websocket_turn_tokens_count_toward_the_tag_tpm_so_its_next_http_call_is_refused(
    limited: Gateway, cert: tuple[Path, Path]
) -> None:
    tag: Final = f"ws-tag-tpm-{uuid.uuid4().hex}"
    limited.post("/tag/new", {"name": tag, "tpm_limit": SOCKET_TPM_LIMIT})
    try:
        refused: Final = _two_heavy_turns_then_chat(
            limited, cert, lambda _: f"{{tag:{tag}}}:tokens", {"x-litellm-tags": tag}
        )
    finally:
        limited.post("/tag/delete", {"name": tag})

    assert refused.status_code == 429, refused.text
    assert "tag" in refused.text.lower(), refused.text


def _key_tokens(key: str) -> int:
    return _counted_tokens(f"{{api_key:{_key_hash(key)}}}:tokens")


def test_a_turn_is_refused_on_the_open_socket_once_earlier_turns_used_up_the_key_tpm(
    limited: Gateway, cert: tuple[Path, Path]
) -> None:
    with responses_peer(cert, _heavy_turn) as peer, limited.scenario() as scenario:
        deployment: Final = _native(scenario, peer)
        key: Final = scenario.key(models=[deployment.name], tpm_limit=SOCKET_TPM_LIMIT)

        async def session() -> tuple[tuple[tuple[dict[str, JsonValue], ...], ...], int | None]:
            async with _socket(limited, key, deployment.name) as connection:
                answered: Final = (await _say(connection, deployment.name), await _say(connection, deployment.name))
                await _until(partial(_key_tokens, key), lambda tokens: tokens >= 2 * HEAVY_TURN_TOKENS)
                refused: Final = (await _say(connection, deployment.name), await _say(connection, deployment.name))
                return (*answered, *refused), connection.close_code

        (first, second, third, fourth), close_code = asyncio.run(session())

        assert [completed(received)["status"] for received in (first, second)] == ["completed"] * 2
        _assert_refused(third)
        _assert_refused(fourth)
        assert close_code is None
        assert deployment.forwarded_turns() == 2


def test_managed_socket_turns_count_toward_the_sockets_tag_tpm_like_the_key_tpm(limited: Gateway) -> None:
    tag: Final = f"ws-managed-tag-tpm-{uuid.uuid4().hex}"
    limited.post("/tag/new", {"name": tag, "tpm_limit": 1_000_000})
    try:
        with limited.scenario() as scenario:
            deployment: Final = _managed(scenario)
            key: Final = scenario.key(models=[deployment.name], tpm_limit=1_000_000)

            async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
                async with _socket(limited, key, deployment.name, {"x-litellm-tags": tag}) as connection:
                    return (await _say(connection, deployment.name), await _say(connection, deployment.name))

            turns: Final = asyncio.run(session())
            turn_tokens: Final = sum(
                int(str(object_value(completed(received)["usage"])["total_tokens"])) for received in turns
            )
            assert turn_tokens > 0, turns

            eventually(
                lambda: (_key_tokens(key), _counted_tokens(f"{{tag:{tag}}}:tokens")),
                lambda counters: counters[0] >= turn_tokens and counters[0] == counters[1],
                seconds=20,
            )
    finally:
        limited.post("/tag/delete", {"name": tag})


def test_a_socket_opened_after_turns_used_up_the_key_tpm_gets_the_turn_refusal_frame_and_closes_1008(
    limited: Gateway, cert: tuple[Path, Path]
) -> None:
    with responses_peer(cert, _heavy_turn) as peer, limited.scenario() as scenario:
        deployment: Final = _native(scenario, peer)
        key: Final = scenario.key(models=[deployment.name], tpm_limit=SOCKET_TPM_LIMIT)

        async def spend_then_reopen() -> tuple[tuple[dict[str, JsonValue], ...], int | None]:
            async with _socket(limited, key, deployment.name) as spending:
                completed(await _say(spending, deployment.name))
                completed(await _say(spending, deployment.name))
            await _until(partial(_key_tokens, key), lambda tokens: tokens >= 2 * HEAVY_TURN_TOKENS)
            async with _socket(limited, key, deployment.name) as refused:
                received: Final = await _say(refused, deployment.name)
                await asyncio.wait_for(refused.wait_closed(), timeout=20)
                return received, refused.close_code

        received, close_code = asyncio.run(spend_then_reopen())

        _assert_refused(received)
        assert close_code == 1008, close_code
        assert deployment.forwarded_turns() == 2


def _assert_http_chat_counted_once(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        identity: Final = f"ws-admission-{uuid.uuid4().hex}"
        name: Final = scenario.model(model_info={"id": identity}, tpm=1_000_000)
        key: Final = scenario.key(models=[name])
        minute: Final = _fresh_minute()
        answered: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": name, "messages": [{"role": "user", "content": f"http turn {uuid.uuid4().hex}"}]},
            key=key,
        )
        assert answered.status_code == 200, answered.text
        tokens: Final = object_value(JSON_OBJECT.validate_json(answered.content)["usage"])["total_tokens"]
        assert isinstance(tokens, int) and tokens > 0, answered.text

        assert _settled_count(partial(_tokens_counted, identity, minute)) == tokens


def test_an_http_call_counts_its_tokens_once_toward_the_deployment_tpm_under_model_rate_limits(
    limited: Gateway,
) -> None:
    _assert_http_chat_counted_once(limited)


def test_an_http_call_counts_its_tokens_once_toward_the_deployment_tpm_under_usage_based_routing(
    usage_routed: Gateway,
) -> None:
    _assert_http_chat_counted_once(usage_routed)


def test_usage_based_routing_serves_every_turn_while_the_deployment_has_headroom(
    usage_routed: Gateway, cert: tuple[Path, Path]
) -> None:
    with responses_peer(cert) as peer, usage_routed.scenario() as scenario:
        deployment: Final = _native(scenario, peer, tpm=1_000_000, rpm=1_000)
        key: Final = scenario.key(models=[deployment.name])

        async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
            async with _socket(usage_routed, key, deployment.name) as connection:
                return tuple([await _say(connection, deployment.name) for _ in range(3)])

        turns: Final = asyncio.run(session())

        assert [completed(received)["status"] for received in turns] == ["completed"] * 3
        assert deployment.forwarded_turns() == 3


def _assert_frames_over_the_project_input_quota_are_refused(
    gateway: Gateway, scenario: Scenario, deployment: Deployment
) -> None:
    team: Final = scenario.team()
    key: Final = scenario.key(
        models=[deployment.name],
        team_id=team,
        project_id=scenario.project(team, model_itpm_limit={deployment.name: 100}),
    )

    async def session() -> tuple[tuple[dict[str, JsonValue], ...], ...]:
        async with _socket(gateway, key, deployment.name) as connection:
            return (
                await _say(connection, deployment.name, "short"),
                await _say(connection, deployment.name, "long " * 400),
                await _say(connection, deployment.name, "long " * 400),
            )

    first, second, third = asyncio.run(session())

    completed(first)
    _assert_refused(third)
    answered: Final = sum(received[-1].get("type") == "response.completed" for received in (first, second, third))
    assert deployment.forwarded_turns() == answered


def test_a_frame_over_the_project_input_quota_gets_a_429_error_frame_and_never_reaches_the_provider(
    limited: Gateway,
) -> None:
    with limited.scenario() as scenario:
        _assert_frames_over_the_project_input_quota_are_refused(limited, scenario, _managed(scenario))


def test_a_native_frame_over_the_project_input_quota_of_its_model_group_gets_a_429_error_frame(
    limited: Gateway, cert: tuple[Path, Path]
) -> None:
    with responses_peer(cert) as peer, limited.scenario() as scenario:
        _assert_frames_over_the_project_input_quota_are_refused(limited, scenario, _native(scenario, peer))
