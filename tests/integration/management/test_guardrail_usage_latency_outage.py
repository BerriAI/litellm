"""The latency a guardrail added survives Postgres stalling or going away while traffic flows (LIT-12014). A paused
rollup write and a spend log outage mid-burst both end with every run counted once and the average taken over every
timed run, the same as when the database never faltered."""

import json
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, object_value
from integration._support.database import read_rows, scratch_database
from integration._support.database_relay import database_relay, held_statement_relay, plaintext_database_url
from integration._support.guardrail_run_probe import MARKER
from integration._support.openai_wire import answering_model_discovery, chat_reply
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 360)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "guardrail-latency-model"
_PROBE: Final = "integration._support.guardrail_run_probe.ScriptedRunGuardrail"
_METRICS_UPSERT: Final = b'"LiteLLM_DailyGuardrailMetrics"'
_SPEND_LOG_INSERT: Final = b'"LiteLLM_SpendLogs" ('


def _provider(request: Request) -> Reply:
    stream: Final = bool(request.body) and _JSON_OBJECT.validate_json(request.body).get("stream") is True
    return chat_reply(f"chatcmpl-{uuid.uuid4().hex}", "gpt-4o-mini", "ok", stream=stream)


def _config(path: Path, provider_url: str, name: str) -> Path:
    stock: Final = _JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final[Mapping[str, JsonValue]] = {
        **stock,
        "model_list": [
            {
                "model_name": _MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"{provider_url}/v1",
                    "api_key": "synthetic-openai-key",
                },
            }
        ],
        "guardrails": [
            {"guardrail_name": name, "litellm_params": {"guardrail": _PROBE, "mode": "pre_call", "default_on": True}}
        ],
    }
    path.write_text(yaml.safe_dump(config))
    return path


def _window() -> Mapping[str, str]:
    today: Final = datetime.now(timezone.utc).date()
    return {"start_date": (today - timedelta(days=1)).isoformat(), "end_date": (today + timedelta(days=1)).isoformat()}


def _burst(gateway: Gateway, durations: Sequence[float]) -> tuple[int, ...]:
    def send(seconds: float) -> int:
        text: Final = f"{uuid.uuid4().hex} {MARKER}{json.dumps({'request': {'duration': seconds}})}"
        return gateway.request(
            "POST", "/v1/chat/completions", {"model": _MODEL, "messages": [{"role": "user", "content": text}]}
        ).status_code

    with ThreadPoolExecutor(max_workers=len(durations)) as pool:
        return tuple(pool.map(send, durations))


def _spend_rows_carrying(database_url: str, name: str) -> int:
    return len(
        read_rows(
            'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE metadata::text LIKE %s',
            (f"%{name}%",),
            database_url=database_url,
        )
    )


def _settled(gateway: Gateway, name: str, runs: int) -> dict[str, JsonValue]:
    return eventually(
        lambda: object_value(gateway.get(f"/guardrails/usage/detail/{name}", _window())),
        lambda body: body["requestsEvaluated"] == runs,
        seconds=120,
    )


def test_paused_rollup_write_still_counts_every_run_and_its_latency_once(gateway: Gateway, tmp_path: Path) -> None:
    name: Final = f"paused-{uuid.uuid4().hex[:12]}"
    with (
        wire_server(answering_model_discovery(_provider)) as provider,
        scratch_database("guardrail_latency_paused") as database_url,
        held_statement_relay(database_url, _METRICS_UPSERT, armed=False) as (relay, relayed_url),
        owned_proxy(
            gateway,
            tmp_path,
            {"DATABASE_URL": plaintext_database_url(relayed_url)},
            config=_config(tmp_path / "config.yaml", provider.url, name),
            workers=2,
        ) as proxy,
    ):
        relay.arm()
        before: Final = _burst(proxy, (0.125,) * 4)
        assert relay.held.wait(90), "no guardrail rollup reached the database"
        while_paused: Final = _burst(proxy, (0.375,) * 4)
        relay.release()
        detail: Final = _settled(proxy, name, 8)
        written: Final = _spend_rows_carrying(database_url, name)
    assert before + while_paused == (200,) * 8, (before, while_paused)
    assert written == 8, written
    assert detail["avgLatency"] == 250.0, detail


def test_postgres_outage_mid_burst_still_counts_every_run_and_its_latency_once(
    gateway: Gateway, tmp_path: Path
) -> None:
    name: Final = f"outage-{uuid.uuid4().hex[:12]}"
    with (
        wire_server(answering_model_discovery(_provider)) as provider,
        scratch_database("guardrail_latency_outage") as database_url,
        database_relay(database_url, _SPEND_LOG_INSERT) as (relay, relayed_url),
        owned_proxy(
            gateway,
            tmp_path,
            {"DATABASE_URL": plaintext_database_url(relayed_url)},
            config=_config(tmp_path / "config.yaml", provider.url, name),
            workers=2,
        ) as proxy,
    ):
        relay.arm()
        before: Final = _burst(proxy, (0.125,) * 6)
        assert relay.tripped.wait(90), "no spend log write reached the database"
        down: Final = not relay.reconnected.is_set()
        during: Final = _burst(proxy, (0.375,) * 6)
        assert relay.reconnected.wait(90), "the proxy never reconnected to the database after the outage"
        detail: Final = _settled(proxy, name, 12)
        written: Final = _spend_rows_carrying(database_url, name)
    assert down and relay.refused >= 1, relay.refused
    assert before + during == (200,) * 12, (before, during)
    assert written == 12, written
    assert detail["avgLatency"] == 250.0, detail
