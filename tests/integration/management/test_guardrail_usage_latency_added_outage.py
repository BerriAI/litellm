import json
import time
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from itertools import chain
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, list_value, object_value
from integration._support.database import read_rows, scratch_database
from integration._support.database_relay import database_relay, held_statement_relay, plaintext_database_url
from integration._support.openai_wire import answering_model_discovery, chat_reply
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 420)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "guardrail-latency-added-outage-model"
_CALL_SECONDS: Final = 1.0
_VENDOR_SECONDS: Final = 0.3
_METRICS_UPSERT: Final = b'"LiteLLM_DailyGuardrailMetrics"'
_SPEND_LOG_INSERT: Final = b'"LiteLLM_SpendLogs" ('
_ALLOW: Final = Reply(body=json.dumps({"action": "NONE"}).encode())


def _provider(request: Request) -> Reply:
    time.sleep(_CALL_SECONDS)
    stream: Final = bool(request.body) and _JSON_OBJECT.validate_json(request.body).get("stream") is True
    return chat_reply(f"chatcmpl-{uuid.uuid4().hex}", "gpt-4o-mini", "ok", stream=stream)


def _vendor(request: Request) -> Reply:
    time.sleep(_VENDOR_SECONDS)
    return _ALLOW


def _config(path: Path, urls: tuple[str, str], names: tuple[str, str]) -> Path:
    provider_url, vendor_url = urls
    shipped, code = names
    stock: Final = _JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    settings: Final = _JSON_OBJECT.validate_python(stock.get("litellm_settings") or {})
    source: Final = f"""
async def apply_guardrail(inputs, request_data, input_type):
    await http_post("{vendor_url}/code", body={{"texts": inputs.get("texts", [])}})
    return allow()
"""
    config: Final[Mapping[str, JsonValue]] = {
        **stock,
        "litellm_settings": {**settings, "user_url_allowed_hosts": ["127.0.0.1"]},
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
            {
                "guardrail_name": shipped,
                "litellm_params": {
                    "guardrail": "generic_guardrail_api",
                    "mode": "during_call",
                    "default_on": True,
                    "api_base": f"{vendor_url}/shipped",
                    "api_key": "synthetic-guardrail-key",
                },
            },
            {
                "guardrail_name": code,
                "litellm_params": {
                    "guardrail": "custom_code",
                    "mode": "during_call",
                    "default_on": True,
                    "custom_code": source,
                },
            },
        ],
    }
    path.write_text(yaml.safe_dump(config))
    return path


def _window() -> Mapping[str, str]:
    today: Final = datetime.now(timezone.utc).date()
    return {"start_date": (today - timedelta(days=1)).isoformat(), "end_date": (today + timedelta(days=1)).isoformat()}


def _burst(gateway: Gateway, requests: int) -> tuple[int, ...]:
    def send(stream: bool) -> int:
        body: Final[Mapping[str, JsonValue]] = {
            "model": _MODEL,
            "messages": [{"role": "user", "content": f"hello {uuid.uuid4().hex}"}],
            "stream": stream,
        }
        return gateway.request("POST", "/v1/chat/completions", body).status_code

    with ThreadPoolExecutor(max_workers=requests) as pool:
        return tuple(pool.map(send, (index % 2 == 1 for index in range(requests))))


def _stored_runs(database_url: str, name: str) -> tuple[dict[str, JsonValue], ...]:
    rows: Final = read_rows(
        'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE metadata::text LIKE %s',
        (f"%{name}%",),
        database_url=database_url,
    )
    entries: Final = chain.from_iterable(
        list_value(object_value(row["metadata"]).get("guardrail_information") or []) for row in rows
    )
    return tuple(object_value(entry) for entry in entries if object_value(entry)["guardrail_name"] == name)


def _settled(
    gateway: Gateway, database_url: str, name: str, runs: int
) -> tuple[dict[str, JsonValue], tuple[dict[str, JsonValue], ...]]:
    return eventually(
        lambda: (
            object_value(gateway.get(f"/guardrails/usage/detail/{name}", _window())),
            _stored_runs(database_url, name),
        ),
        lambda seen: seen[0]["requestsEvaluated"] == len(seen[1]) == runs,
        seconds=120,
    )


def _seconds(run: Mapping[str, JsonValue], field: str) -> float:
    value: Final = run.get(field)
    assert isinstance(value, float), (field, run)
    return value


def _mean_ms(runs: Sequence[Mapping[str, JsonValue]], field: str) -> float:
    return 1000 * sum(_seconds(run, field) for run in runs) / len(runs)


def _counted_ms(runs: Sequence[Mapping[str, JsonValue]]) -> float:
    """What the Monitor averages: a run's added wait when it carries one, else its whole run."""
    counted: Final = (
        _seconds(run, "latency_added" if run.get("latency_added") is not None else "duration") for run in runs
    )
    return 1000 * sum(counted) / len(runs)


def _timings(runs: Sequence[Mapping[str, JsonValue]]) -> tuple[tuple[JsonValue, JsonValue], ...]:
    return tuple((run.get("duration"), run.get("latency_added")) for run in runs)


def _assert_every_run_counted_once(gateway: Gateway, database_url: str, names: tuple[str, str], runs: int) -> None:
    """The Custom Code runs count their whole run and the shipped during runs only the wait they added, exactly once
    each, after the database write that carried them was held or refused and then retried."""
    shipped, code = names
    code_detail, code_runs = _settled(gateway, database_url, code, runs)
    shipped_detail, shipped_runs = _settled(gateway, database_url, shipped, runs)
    assert code_detail["avgLatency"] == pytest.approx(_counted_ms(code_runs), abs=0.1), (code_detail, code_runs)
    assert shipped_detail["avgLatency"] == pytest.approx(_counted_ms(shipped_runs), abs=0.1), (
        shipped_detail,
        shipped_runs,
    )
    assert all(_seconds(run, "duration") >= _VENDOR_SECONDS for run in code_runs), _timings(code_runs)
    assert all(run.get("latency_added") is None for run in code_runs), _timings(code_runs)
    assert code_detail["avgLatency"] == pytest.approx(_mean_ms(code_runs, "duration"), abs=0.1), code_detail
    assert all(_seconds(run, "duration") >= _VENDOR_SECONDS for run in shipped_runs), _timings(shipped_runs)
    assert all(
        0 <= _seconds(run, "latency_added") < _seconds(run, "duration") - _VENDOR_SECONDS / 2 for run in shipped_runs
    ), _timings(shipped_runs)
    assert shipped_detail["avgLatency"] == pytest.approx(_mean_ms(shipped_runs, "latency_added"), abs=0.1), (
        shipped_detail
    )


def test_a_held_rollup_write_still_counts_each_during_run_once_with_what_it_added(
    gateway: Gateway, tmp_path: Path
) -> None:
    tag: Final = uuid.uuid4().hex[:12]
    names: Final = (f"held-shipped-{tag}", f"held-code-{tag}")
    with (
        wire_server(answering_model_discovery(_provider)) as provider,
        wire_server(_vendor) as vendor,
        scratch_database("guardrail_latency_added_held") as database_url,
        held_statement_relay(database_url, _METRICS_UPSERT, armed=False) as (relay, relayed_url),
        owned_proxy(
            gateway,
            tmp_path,
            {"DATABASE_URL": plaintext_database_url(relayed_url)},
            config=_config(tmp_path / "config.yaml", (provider.url, vendor.url), names),
            workers=2,
        ) as proxy,
    ):
        relay.arm()
        before: Final = _burst(proxy, 4)
        assert relay.held.wait(90), "no guardrail rollup reached the database"
        while_held: Final = _burst(proxy, 4)
        relay.release()
        assert before + while_held == (200,) * 8, (before, while_held)
        _assert_every_run_counted_once(proxy, database_url, names, 8)


def test_a_postgres_outage_mid_burst_still_counts_each_during_run_once_with_what_it_added(
    gateway: Gateway, tmp_path: Path
) -> None:
    tag: Final = uuid.uuid4().hex[:12]
    names: Final = (f"outage-shipped-{tag}", f"outage-code-{tag}")
    with (
        wire_server(answering_model_discovery(_provider)) as provider,
        wire_server(_vendor) as vendor,
        scratch_database("guardrail_latency_added_outage") as database_url,
        database_relay(database_url, _SPEND_LOG_INSERT) as (relay, relayed_url),
        owned_proxy(
            gateway,
            tmp_path,
            {"DATABASE_URL": plaintext_database_url(relayed_url)},
            config=_config(tmp_path / "config.yaml", (provider.url, vendor.url), names),
            workers=2,
        ) as proxy,
    ):
        relay.arm()
        before: Final = _burst(proxy, 6)
        assert relay.tripped.wait(90), "no spend log write reached the database"
        down: Final = not relay.reconnected.is_set()
        during: Final = _burst(proxy, 6)
        assert relay.reconnected.wait(90), "the proxy never reconnected to the database after the outage"
        assert down and relay.refused >= 1, relay.refused
        assert before + during == (200,) * 12, (before, during)
        _assert_every_run_counted_once(proxy, database_url, names, 12)
