import json
import math
import time
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
import yaml
from integration._support.client import (
    Gateway,
    eventually,
    gateway_from_environment,
    list_value,
    object_value,
    string_value,
)
from integration._support.database import read_rows, scratch_database, write_rows
from integration._support.guardrail_run_probe import MARKER
from integration._support.openai_wire import answering_model_discovery, chat_reply, responses_reply
from integration._support.process import (
    OwnedProxy,
    WorkerHealthcheck,
    graceful_stop_seconds,
    owned_proxy,
    owned_proxy_process,
)
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 420)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "guardrail-latency-model"
_PROBE: Final = "integration._support.guardrail_run_probe.ScriptedRunGuardrail"
_FRESH: Final = httpx.Limits(max_keepalive_connections=0)
_ALLOW: Final = Reply(body=json.dumps({"action": "NONE"}).encode())


@dataclass(frozen=True, slots=True)
class _Vendor:
    delays: Mapping[str, float]
    reply: Reply


_VENDOR: Final[Mapping[str, _Vendor]] = {
    "timed": _Vendor({"request": 0.25}, _ALLOW),
    "pre-post": _Vendor({"request": 0.3, "response": 0.1}, _ALLOW),
    "blocking": _Vendor(
        {"request": 0.2}, Reply(body=json.dumps({"action": "BLOCKED", "blocked_reason": "scripted block"}).encode())
    ),
    "failing": _Vendor({"request": 0.2}, Reply(status=500, body=json.dumps({"error": "scripted failure"}).encode())),
}
_GENERIC_MODES: Final[Mapping[str, JsonValue]] = {
    "timed": "pre_call",
    "pre-post": ["pre_call", "post_call"],
    "blocking": "pre_call",
    "failing": "pre_call",
}
_SCRIPTED_MODES: Final[Mapping[str, JsonValue]] = {
    "invalid": "pre_call",
    "only-invalid": "pre_call",
    "huge": "pre_call",
    "untimed": "pre_call",
    "not-run": ["pre_call", "post_call"],
    "split": "pre_call",
    "workers": "pre_call",
}


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    database_url: str
    names: Mapping[str, str]
    keys: Mapping[str, str]
    window: Mapping[str, str]


def _provider(request: Request) -> Reply:
    path: Final = request.target.partition("?")[0]
    stream: Final = bool(request.body) and _JSON_OBJECT.validate_json(request.body).get("stream") is True
    identity: Final = uuid.uuid4().hex
    if path.endswith("/responses"):
        return responses_reply(f"resp_{identity}", "gpt-4o-mini", "ok", stream=stream)
    if path.endswith("/chat/completions"):
        return chat_reply(f"chatcmpl-{identity}", "gpt-4o-mini", "ok", stream=stream)
    return Reply(status=404, body=json.dumps({"error": {"message": f"no route {path}"}}).encode())


def _vendor(request: Request) -> Reply:
    vendor: Final = _VENDOR[request.target.strip("/").split("/", 1)[0]]
    time.sleep(vendor.delays[string_value(_JSON_OBJECT.validate_json(request.body)["input_type"])])
    return vendor.reply


def _guardrails(names: Mapping[str, str], vendor_url: str) -> JsonValue:
    generic: Final[tuple[JsonValue, ...]] = tuple(
        {
            "guardrail_name": names[cell],
            "litellm_params": {
                "guardrail": "generic_guardrail_api",
                "mode": mode,
                "default_on": False,
                "api_base": f"{vendor_url}/{cell}",
                "api_key": "synthetic-guardrail-key",
            },
        }
        for cell, mode in _GENERIC_MODES.items()
    )
    scripted: Final[tuple[JsonValue, ...]] = tuple(
        {"guardrail_name": names[cell], "litellm_params": {"guardrail": _PROBE, "mode": mode, "default_on": False}}
        for cell, mode in _SCRIPTED_MODES.items()
    )
    return [*generic, *scripted]


def _config(path: Path, provider_url: str, guardrails: JsonValue) -> Path:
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
        "guardrails": guardrails,
    }
    path.write_text(yaml.safe_dump(config))
    return path


def _window() -> Mapping[str, str]:
    today: Final = datetime.now(timezone.utc).date()
    return {"start_date": (today - timedelta(days=1)).isoformat(), "end_date": (today + timedelta(days=1)).isoformat()}


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("guardrail-latency")
    tag: Final = uuid.uuid4().hex[:12]
    names: Final = {cell: f"{cell}-{tag}" for cell in (*_GENERIC_MODES, *_SCRIPTED_MODES)}
    with (
        wire_server(answering_model_discovery(_provider)) as provider,
        wire_server(_vendor) as vendor,
        gateway_from_environment() as shared,
        scratch_database("guardrail_latency") as database_url,
    ):
        config: Final = _config(directory / "config.yaml", provider.url, _guardrails(names, vendor.url))
        with (
            owned_proxy_process(
                shared,
                directory,
                {"DATABASE_URL": database_url},
                config=config,
                workers=2,
                healthcheck=WorkerHealthcheck.LENIENT,
            ) as owned,
            owned.gateway.scenario() as scenario,
        ):
            keys: Final = {cell: scenario.key(guardrails=[name]) for cell, name in names.items()}
            yield _Rig(owned, database_url, names, keys, _window())


def _body(path: str, text: JsonValue, stream: bool) -> Mapping[str, JsonValue]:
    if path == "/v1/responses":
        return {"model": _MODEL, "input": text, "stream": stream}
    if path == "/v1/messages":
        return {"model": _MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": text}], "stream": stream}
    return {"model": _MODEL, "messages": [{"role": "user", "content": text}], "stream": stream}


def _call(rig: _Rig, cell: str, text: JsonValue, *, path: str = "/v1/chat/completions", stream: bool = False) -> int:
    return rig.owned.gateway.request("POST", path, _body(path, text, stream), key=rig.keys[cell]).status_code


def _scripted(request: Mapping[str, JsonValue], response: Mapping[str, JsonValue] | None = None) -> str:
    runs: Final = {"request": request, **({"response": response} if response is not None else {})}
    return f"{uuid.uuid4().hex} {MARKER}{json.dumps(runs)}"


def _detail(gateway: Gateway, guardrail_id: str, window: Mapping[str, str]) -> dict[str, JsonValue]:
    return gateway.get(f"/guardrails/usage/detail/{guardrail_id}", window)


def _settled(rig: _Rig, cell: str, runs: int) -> dict[str, JsonValue]:
    return eventually(
        lambda: _detail(rig.owned.gateway, rig.names[cell], rig.window),
        lambda body: body["requestsEvaluated"] == runs,
        seconds=70,
    )


def _overview_row(gateway: Gateway, name: str, window: Mapping[str, str]) -> dict[str, JsonValue]:
    rows: Final = list_value(gateway.get("/guardrails/usage/overview", window)["rows"])
    matches: Final = tuple(object_value(row) for row in rows if object_value(row)["name"] == name)
    assert len(matches) == 1, rows
    return matches[0]


def _stored_rows(rig: _Rig, cell: str) -> tuple[tuple[dict[str, JsonValue], ...], ...]:
    name: Final = rig.names[cell]
    rows: Final = read_rows(
        'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE metadata::text LIKE %s',
        (f"%{name}%",),
        database_url=rig.database_url,
    )
    return tuple(
        tuple(
            object_value(entry)
            for entry in list_value(object_value(row["metadata"]).get("guardrail_information") or [])
            if object_value(entry)["guardrail_name"] == name
        )
        for row in rows
    )


def _stored_runs(rig: _Rig, cell: str) -> tuple[dict[str, JsonValue], ...]:
    return tuple(chain.from_iterable(_stored_rows(rig, cell)))


def _seconds(run: Mapping[str, JsonValue]) -> float:
    duration: Final = run["duration"]
    assert isinstance(duration, float), run
    return duration


def _stored_average_ms(runs: Sequence[Mapping[str, JsonValue]]) -> float:
    timed: Final = tuple(_seconds(run) * 1000 for run in runs if run["guardrail_status"] != "not_run")
    assert timed and all(math.isfinite(ms) and ms >= 0 for ms in timed), runs
    return sum(timed) / len(timed)


def _assert_overview_matches_detail(rig: _Rig, cell: str, detail: Mapping[str, JsonValue]) -> None:
    row: Final = _overview_row(rig.owned.gateway, rig.names[cell], rig.window)
    assert row["avgLatency"] == detail["avgLatency"], (row, detail)


_ENDPOINT_CALLS: Final = (
    ("/v1/chat/completions", False),
    ("/v1/chat/completions", True),
    ("/v1/responses", False),
    ("/v1/responses", True),
    ("/v1/messages", False),
    ("/v1/messages", True),
)


def test_average_latency_covers_every_endpoint_streamed_or_not(rig: _Rig) -> None:
    statuses: Final = tuple(
        _call(rig, "timed", f"hello {uuid.uuid4().hex}", path=path, stream=stream) for path, stream in _ENDPOINT_CALLS
    )
    assert statuses == (200,) * len(_ENDPOINT_CALLS), statuses
    detail: Final = _settled(rig, "timed", len(_ENDPOINT_CALLS))
    stored: Final = _stored_runs(rig, "timed")
    assert len(stored) == len(_ENDPOINT_CALLS), stored
    assert all(_seconds(run) >= _VENDOR["timed"].delays["request"] for run in stored), stored
    assert detail["avgLatency"] == pytest.approx(_stored_average_ms(stored), abs=0.1), (detail, stored)
    _assert_overview_matches_detail(rig, "timed", detail)


def test_a_guardrail_on_pre_and_post_call_averages_every_timed_run(rig: _Rig) -> None:
    statuses: Final = (
        _call(rig, "pre-post", f"hello {uuid.uuid4().hex}"),
        _call(rig, "pre-post", f"hello {uuid.uuid4().hex}", stream=True),
        _call(rig, "pre-post", []),
    )
    assert statuses == (200, 200, 200), statuses
    detail: Final = _settled(rig, "pre-post", 5)
    rows: Final = _stored_rows(rig, "pre-post")
    by_row: Final = Counter(tuple(run["guardrail_status"] for run in row) for row in rows)
    assert by_row == {("success", "success"): 2, ("not_run", "success"): 1}, rows
    delays: Final = _VENDOR["pre-post"].delays
    timed_as_sent: Final = tuple(
        _seconds(run) >= delays[input_type]
        for run, input_type in chain.from_iterable(zip(row, ("request", "response"), strict=True) for row in rows)
        if run["guardrail_status"] == "success"
    )
    assert timed_as_sent == (True,) * 5, rows
    stored: Final = tuple(chain.from_iterable(rows))
    assert [run.get("duration") for run in stored if run["guardrail_status"] == "not_run"] == [None]
    assert detail["avgLatency"] == pytest.approx(_stored_average_ms(stored), abs=0.1), (detail, stored)
    _assert_overview_matches_detail(rig, "pre-post", detail)


def test_blocked_requests_report_the_latency_their_block_took(rig: _Rig) -> None:
    statuses: Final = (
        _call(rig, "blocking", f"hello {uuid.uuid4().hex}"),
        _call(rig, "blocking", f"hello {uuid.uuid4().hex}"),
        _call(rig, "blocking", f"hello {uuid.uuid4().hex}", stream=True),
    )
    assert statuses == (400, 400, 400), statuses
    detail: Final = _settled(rig, "blocking", 3)
    stored: Final = _stored_runs(rig, "blocking")
    assert [run["guardrail_status"] for run in stored] == ["guardrail_intervened"] * 3, stored
    assert all(_seconds(run) >= _VENDOR["blocking"].delays["request"] for run in stored), stored
    assert detail["failRate"] == 100.0, detail
    assert detail["avgLatency"] == pytest.approx(_stored_average_ms(stored), abs=0.1), (detail, stored)
    _assert_overview_matches_detail(rig, "blocking", detail)


def test_vendor_failures_report_the_latency_spent_waiting_on_the_vendor(rig: _Rig) -> None:
    statuses: Final = tuple(_call(rig, "failing", f"hello {uuid.uuid4().hex}") for _ in range(2))
    assert statuses == (500, 500), statuses
    detail: Final = _settled(rig, "failing", 2)
    stored: Final = _stored_runs(rig, "failing")
    assert [run["guardrail_status"] for run in stored] == ["guardrail_failed_to_respond"] * 2, stored
    assert all(_seconds(run) >= _VENDOR["failing"].delays["request"] for run in stored), stored
    assert detail["avgLatency"] == pytest.approx(_stored_average_ms(stored), abs=0.1), (detail, stored)
    _assert_overview_matches_detail(rig, "failing", detail)


def test_negative_and_non_finite_durations_are_left_out_of_the_average(rig: _Rig) -> None:
    durations: Final = (0.25, -0.5, math.inf, math.nan, -math.inf, 0.0, 0.5)
    statuses: Final = tuple(_call(rig, "invalid", _scripted({"duration": seconds})) for seconds in durations)
    only_invalid: Final = tuple(
        _call(rig, "only-invalid", _scripted({"duration": seconds})) for seconds in (-0.125, math.nan, math.inf)
    )
    assert statuses + only_invalid == (200,) * 10, (statuses, only_invalid)
    detail: Final = _settled(rig, "invalid", len(durations))
    assert detail["avgLatency"] == 250.0, detail
    _assert_overview_matches_detail(rig, "invalid", detail)
    untimed: Final = _settled(rig, "only-invalid", 3)
    assert untimed["avgLatency"] is None, untimed
    _assert_overview_matches_detail(rig, "only-invalid", untimed)


def test_a_huge_finite_duration_is_left_out_of_the_average_and_later_runs_still_count(rig: _Rig) -> None:
    before: Final = tuple(_call(rig, "huge", _scripted({"duration": 0.25})) for _ in range(2))
    counted: Final = _settled(rig, "huge", 2)
    after: Final = tuple(_call(rig, "huge", _scripted({"duration": seconds})) for seconds in (1e306, 0.75))
    assert before + after == (200,) * 4, (before, after)
    detail: Final = _settled(rig, "huge", 4)
    assert (counted["avgLatency"], detail["avgLatency"]) == (250.0, pytest.approx(1250 / 3, abs=0.1)), (counted, detail)
    _assert_overview_matches_detail(rig, "huge", detail)


def test_untimed_runs_count_as_evaluated_but_never_as_zero_latency(rig: _Rig) -> None:
    untimed_statuses: Final = tuple(_call(rig, "untimed", _scripted({"status": "success"})) for _ in range(3))
    assert untimed_statuses == (200, 200, 200), untimed_statuses
    untimed: Final = _settled(rig, "untimed", 3)
    assert untimed["avgLatency"] is None, untimed
    _assert_overview_matches_detail(rig, "untimed", untimed)
    timed_statuses: Final = tuple(_call(rig, "untimed", _scripted({"duration": seconds})) for seconds in (0.125, 0.375))
    assert timed_statuses == (200, 200), timed_statuses
    mixed: Final = _settled(rig, "untimed", 5)
    assert mixed["avgLatency"] == 250.0, mixed
    _assert_overview_matches_detail(rig, "untimed", mixed)


def test_a_timed_not_run_entry_is_left_out_of_the_average(rig: _Rig) -> None:
    statuses: Final = tuple(
        _call(rig, "not-run", _scripted({"status": "not_run", "duration": 5.0}, {"duration": seconds}))
        for seconds in (0.125, 0.375)
    )
    assert statuses == (200, 200), statuses
    detail: Final = _settled(rig, "not-run", 2)
    assert detail["avgLatency"] == 250.0, detail
    _assert_overview_matches_detail(rig, "not-run", detail)


def test_a_guardrail_logged_under_its_name_and_its_id_averages_both_rows(rig: _Rig) -> None:
    name: Final = rig.names["split"]
    listed: Final = list_value(rig.owned.gateway.get("/v2/guardrails/list")["guardrails"])
    guardrail_id: Final = string_value(
        next(object_value(row) for row in listed if object_value(row)["guardrail_name"] == name)["guardrail_id"]
    )
    under_id: Final = tuple(
        _call(rig, "split", _scripted({"duration": seconds, "guardrail_id": guardrail_id})) for seconds in (0.125, 0.25)
    )
    under_name: Final = tuple(_call(rig, "split", _scripted({"duration": seconds})) for seconds in (0.5, 0.75, 1.0))
    assert under_id + under_name == (200,) * 5, (under_id, under_name)
    by_id: Final = _settled(rig, "split", 5)
    assert by_id == _detail(rig.owned.gateway, guardrail_id, rig.window), by_id
    assert by_id["avgLatency"] == 525.0, by_id
    row: Final = _overview_row(rig.owned.gateway, name, rig.window)
    assert (row["id"], row["avgLatency"]) == (guardrail_id, 525.0), row


def _on_one_worker(rig: _Rig, idle: int, seconds: float) -> int:
    with (
        rig.owned.suspended(idle),
        httpx.Client(base_url=rig.owned.gateway.client.base_url, timeout=60, trust_env=False, limits=_FRESH) as client,
    ):
        return client.post(
            "/v1/chat/completions",
            json={"model": _MODEL, "messages": [{"role": "user", "content": _scripted({"duration": seconds})}]},
            headers={"Authorization": f"Bearer {rig.keys['workers']}"},
        ).status_code


def test_both_workers_roll_up_the_latency_of_the_runs_they_served(rig: _Rig) -> None:
    first, second = sorted(eventually(rig.owned.worker_pids, lambda pids: len(pids) == 2))
    on_first: Final = tuple(_on_one_worker(rig, second, 0.125) for _ in range(3))
    on_second: Final = tuple(_on_one_worker(rig, first, 0.375) for _ in range(3))
    with ThreadPoolExecutor(max_workers=12) as pool:
        burst: Final = tuple(pool.map(lambda _: _call(rig, "workers", _scripted({"duration": 0.25})), range(12)))
    assert on_first + on_second + burst == (200,) * 18, (on_first, on_second, burst)
    detail: Final = _settled(rig, "workers", 18)
    assert detail["avgLatency"] == 250.0, detail
    _assert_overview_matches_detail(rig, "workers", detail)


def test_a_guardrail_removed_from_config_keeps_its_average_on_the_overview(gateway: Gateway, tmp_path: Path) -> None:
    name: Final = f"removed-{uuid.uuid4().hex[:12]}"
    window: Final = _window()
    declared: Final[JsonValue] = [
        {"guardrail_name": name, "litellm_params": {"guardrail": _PROBE, "mode": "pre_call", "default_on": True}}
    ]
    with wire_server(answering_model_discovery(_provider)) as provider, scratch_database("removed_latency") as url:
        (tmp_path / "declared").mkdir()
        (tmp_path / "removed").mkdir()
        with owned_proxy(
            gateway,
            tmp_path / "declared",
            {"DATABASE_URL": url},
            config=_config(tmp_path / "declared" / "config.yaml", provider.url, declared),
            workers=2,
        ) as before:
            statuses: Final = tuple(
                before.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": _MODEL, "messages": [{"role": "user", "content": _scripted({"duration": seconds})}]},
                ).status_code
                for seconds in (0.125, 0.375)
            )
            stored: Final = eventually(
                lambda: _detail(before, name, window), lambda body: body["requestsEvaluated"] == 2, seconds=70
            )
        with owned_proxy(
            gateway,
            tmp_path / "removed",
            {"DATABASE_URL": url},
            config=_config(tmp_path / "removed" / "config.yaml", provider.url, []),
            workers=2,
        ) as after:
            detail: Final = _detail(after, name, window)
            row: Final = _overview_row(after, name, window)
    assert statuses == (200, 200), statuses
    assert stored["avgLatency"] == 250.0, stored
    assert (detail["requestsEvaluated"], detail["avgLatency"]) == (2, 250.0), detail
    assert (row["id"], row["requestsEvaluated"], row["avgLatency"]) == (name, 2, 250.0), row


def test_a_database_without_the_latency_columns_still_counts_runs_and_reports_no_average(
    gateway: Gateway, tmp_path: Path
) -> None:
    name: Final = f"unmigrated-{uuid.uuid4().hex[:12]}"
    window: Final = _window()
    declared: Final[JsonValue] = [
        {"guardrail_name": name, "litellm_params": {"guardrail": _PROBE, "mode": "pre_call", "default_on": True}}
    ]
    with wire_server(answering_model_discovery(_provider)) as provider, scratch_database("unmigrated_latency") as url:
        config: Final = _config(tmp_path / "config.yaml", provider.url, declared)
        (tmp_path / "migrated").mkdir()
        (tmp_path / "unmigrated").mkdir()
        with owned_proxy(gateway, tmp_path / "migrated", {"DATABASE_URL": url}, config=config):
            pass
        write_rows(
            'ALTER TABLE "LiteLLM_DailyGuardrailMetrics" DROP COLUMN "total_latency_ms", DROP COLUMN "latency_count"',
            (),
            database_url=url,
        )
        with owned_proxy(
            gateway,
            tmp_path / "unmigrated",
            {"DATABASE_URL": url, "DISABLE_SCHEMA_UPDATE": "true"},
            config=config,
            database_setup=(),
        ) as unmigrated:
            statuses: Final = tuple(
                unmigrated.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": _MODEL, "messages": [{"role": "user", "content": _scripted({"duration": seconds})}]},
                ).status_code
                for seconds in (0.125, 0.375)
            )
            detail: Final = eventually(
                lambda: _detail(unmigrated, name, window), lambda body: body["requestsEvaluated"] == 2, seconds=70
            )
            row: Final = _overview_row(unmigrated, name, window)
    assert statuses == (200, 200), statuses
    assert (detail["requestsEvaluated"], detail["avgLatency"]) == (2, None), detail
    assert (row["requestsEvaluated"], row["avgLatency"]) == (2, None), row
