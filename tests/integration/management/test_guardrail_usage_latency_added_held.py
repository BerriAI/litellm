"""A shipped during_call guardrail whose own work holds the event loop before the model call's request goes out keeps
that request back, and when its vendor then answers after that call ended, the caller waits for both. The Guardrails
Monitor counts the two added together. The guardrail is generic_guardrail_api, whose request to its vendor grows with
the prompt. Loop time a run holds while the provider works, before the model call ends, counts too, and so does the
work it does after its record's end time, such as building that record. The guardrail there is Presidio, parsing a
long list of detections from its analyzer and logging them."""

import json
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import eventually, gateway_from_environment, list_value, object_value
from integration._support.database import read_rows, scratch_database
from integration._support.openai_wire import answering_model_discovery, chat_reply
from integration._support.process import OwnedProxy, WorkerHealthcheck, graceful_stop_seconds, owned_proxy_process
from integration._support.warm_workers import warm_each_worker
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 420)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "guardrail-held-latency-model"
_CALL_SECONDS: Final = 1.0
_HELD: Final = "held"
_WARM: Final = "warm"
_VENDOR_SECONDS: Final[Mapping[str, float]] = {_HELD: 0.6, _WARM: 0.0}
_ANSWER_WAIT_SECONDS: Final = 60.0
_MESSAGES: Final = 30_000
_PRESIDIO: Final = "presidio"
_ANALYZE_SECONDS: Final = 0.1
_ANONYMIZE_SECONDS: Final = 1.5
_WORDS: Final = 30_000
_PER_WORD: Final = 2
_REQUESTS: Final = 3
_CALLER_SLACK: Final = 0.25
_MARK: Final = b"held-mark-"
_MARK_LENGTH: Final = len(_MARK) + 32


@dataclass(slots=True)
class _Seen:
    """When the provider and the vendor first read each marked request, and when the provider answered it."""

    lock: threading.Condition
    at: dict[str, float]  # mutable-ok: the scripted upstreams note each marked request as it arrives

    def note(self, kind: str, body: bytes) -> None:
        now: Final = time.time()
        found: Final = body.find(_MARK)
        if found >= 0:
            with self.lock:
                _ = self.at.setdefault(f"{kind}:{body[found : found + _MARK_LENGTH].decode()}", now)
                self.lock.notify_all()

    def wait_for(self, kind: str, body: bytes) -> None:
        """Block until the marked request in ``body`` has been noted as ``kind``; an unmarked body does not wait."""
        found: Final = body.find(_MARK)
        if found >= 0:
            key: Final = f"{kind}:{body[found : found + _MARK_LENGTH].decode()}"
            with self.lock:
                _ = self.lock.wait_for(lambda: key in self.at, timeout=_ANSWER_WAIT_SECONDS)

    def get(self, kind: str, mark: str) -> float:
        with self.lock:
            return self.at[f"{kind}:{mark}"]


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    database_url: str
    names: Mapping[str, str]
    keys: Mapping[str, str]
    window: Mapping[str, str]
    seen: _Seen


def _config(path: Path, urls: tuple[str, str], names: Mapping[str, str]) -> Path:
    provider_url, vendor_url = urls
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
            },
        ],
        "guardrails": [
            *(
                {
                    "guardrail_name": names[cell],
                    "litellm_params": {
                        "guardrail": "generic_guardrail_api",
                        "mode": "during_call",
                        "default_on": False,
                        "api_base": f"{vendor_url}/{cell}",
                        "api_key": "synthetic-guardrail-key",
                    },
                }
                for cell in _VENDOR_SECONDS
            ),
            {
                "guardrail_name": names[_PRESIDIO],
                "litellm_params": {
                    "guardrail": "presidio",
                    "mode": "during_call",
                    "default_on": False,
                    "presidio_analyzer_api_base": vendor_url,
                    "presidio_anonymizer_api_base": vendor_url,
                    "pii_entities_config": {"EMAIL_ADDRESS": "MASK"},
                },
            },
        ],
    }
    path.write_text(yaml.safe_dump(config))
    return path


def _window() -> Mapping[str, str]:
    today: Final = datetime.now(timezone.utc).date()
    return {"start_date": (today - timedelta(days=1)).isoformat(), "end_date": (today + timedelta(days=1)).isoformat()}


def _body(mark: str) -> Mapping[str, JsonValue]:
    """A long conversation, so the guardrail's request to its vendor takes loop time to build."""
    history: Final[list[JsonValue]] = [
        {"role": "assistant" if index % 2 else "user", "content": f"word{index} {uuid.uuid4().hex}"}
        for index in range(_MESSAGES - 1)
    ]
    return {"model": _MODEL, "messages": [{"role": "user", "content": f"{mark} start"}, *history]}


def _scan_body(mark: str) -> Mapping[str, JsonValue]:
    """One long message of seven-character words, so the analyzer can report detections that Presidio takes loop time
    to read."""
    text: Final = " ".join(f"w{index:05d}" for index in range(_WORDS))
    return {"model": _MODEL, "messages": [{"role": "user", "content": f"{mark} {text}"}]}


def _detection(start: int) -> Mapping[str, JsonValue]:
    return {"entity_type": "EMAIL_ADDRESS", "start": start, "end": start + 6, "score": 0.9}


def _mark() -> str:
    return f"{_MARK.decode()}{uuid.uuid4().hex}"


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("guardrail-held-latency")
    tag: Final = uuid.uuid4().hex[:12]
    names: Final = {cell: f"{cell}-{tag}" for cell in (*_VENDOR_SECONDS, _PRESIDIO)}
    seen: Final = _Seen(threading.Condition(), {})

    def provider(request: Request) -> Reply:
        seen.note("provider", request.body)
        time.sleep(_CALL_SECONDS)
        seen.note("answered", request.body)
        return chat_reply(f"chatcmpl-{uuid.uuid4().hex}", "gpt-4o-mini", "ok", stream=False)

    def vendor(request: Request) -> Reply:
        cell: Final = request.target.strip("/").split("/", 1)[0]
        if cell in _VENDOR_SECONDS:
            seen.note("vendor", request.body)
            if _VENDOR_SECONDS[cell]:
                seen.wait_for("answered", request.body)
            time.sleep(_VENDOR_SECONDS[cell])
            return Reply(body=json.dumps({"action": "NONE"}).encode())
        body: Final = _JSON_OBJECT.validate_json(request.body) if request.body else {}
        text: Final = str(body.get("text", ""))
        if cell == "analyze":
            seen.note("analyze", request.body)
            time.sleep(_ANALYZE_SECONDS)
            found: Final = [_detection(7 * (index // _PER_WORD)) for index in range(_PER_WORD * (len(text) // 7))]
            return Reply(body=json.dumps(found).encode())
        seen.note("anonymize", request.body)
        time.sleep(_ANONYMIZE_SECONDS)
        return Reply(body=json.dumps({"text": text, "items": []}).encode())

    with (
        wire_server(answering_model_discovery(provider)) as provider_server,
        wire_server(vendor) as vendor_server,
        gateway_from_environment() as shared,
        scratch_database("guardrail_held_latency") as database_url,
    ):
        config: Final = _config(directory / "config.yaml", (provider_server.url, vendor_server.url), names)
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
            warm_each_worker(owned, keys[_WARM], (("/v1/chat/completions", _body(_mark())),) * 2)
            yield _Rig(owned, database_url, names, keys, _window(), seen)


def _detail(rig: _Rig, cell: str) -> dict[str, JsonValue]:
    return rig.owned.gateway.get(f"/guardrails/usage/detail/{rig.names[cell]}", rig.window)


def _overview_latency(rig: _Rig, cell: str) -> JsonValue:
    rows: Final = list_value(rig.owned.gateway.get("/guardrails/usage/overview", rig.window)["rows"])
    matches: Final = tuple(object_value(row) for row in rows if object_value(row)["name"] == rig.names[cell])
    assert len(matches) == 1, rows
    return matches[0]["avgLatency"]


def _stored_runs(rig: _Rig, cell: str) -> tuple[dict[str, JsonValue], ...]:
    name: Final = rig.names[cell]
    rows: Final = read_rows(
        'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE metadata::text LIKE %s',
        (f"%{name}%",),
        database_url=rig.database_url,
    )
    entries: Final = chain.from_iterable(
        list_value(object_value(row["metadata"]).get("guardrail_information") or []) for row in rows
    )
    during: Final = (object_value(entry) for entry in entries if object_value(entry)["guardrail_name"] == name)
    return tuple(entry for entry in during if entry["guardrail_mode"] == "during_call")


def _seconds(run: Mapping[str, JsonValue], field: str) -> float:
    value: Final = run.get(field)
    assert isinstance(value, float), (field, run)
    return value


def _mean_ms(runs: Sequence[Mapping[str, JsonValue]], field: str) -> float:
    return 1000 * sum(_seconds(run, field) for run in runs) / len(runs)


@dataclass(frozen=True, slots=True)
class _Timing:
    """One guarded request: how long after its record started the vendor read the request, which is mostly the loop
    time the run spent building it, how long the run went on after the provider answered the model call, and what the
    run stored."""

    before_vendor: float
    past_answer: float
    provider_after_vendor: float
    run: Mapping[str, JsonValue]


def _timing(rig: _Rig, mark: str, run: Mapping[str, JsonValue]) -> _Timing:
    start: Final = _seconds(run, "start_time")
    return _Timing(
        before_vendor=rig.seen.get("vendor", mark) - start,
        past_answer=_seconds(run, "end_time") - rig.seen.get("answered", mark),
        provider_after_vendor=rig.seen.get("provider", mark) - rig.seen.get("vendor", mark),
        run=run,
    )


def test_a_during_call_run_that_holds_the_loop_before_the_call_and_outlasts_it_counts_both(rig: _Rig) -> None:
    marks: Final = tuple(_mark() for _ in range(_REQUESTS))
    statuses: Final = tuple(
        rig.owned.gateway.request("POST", "/v1/chat/completions", _body(mark), key=rig.keys[_HELD]).status_code
        for mark in marks
    )
    assert statuses == (200,) * _REQUESTS, statuses
    detail, stored = eventually(
        lambda: (_detail(rig, _HELD), _stored_runs(rig, _HELD)),
        lambda observed: len(observed[1]) == _REQUESTS and observed[0]["requestsEvaluated"] == _REQUESTS,
        seconds=70,
    )
    in_order: Final = sorted(stored, key=lambda run: _seconds(run, "start_time"))
    timings: Final = tuple(_timing(rig, mark, run) for mark, run in zip(marks, in_order, strict=True))
    assert all(timing.before_vendor >= 0.15 and timing.provider_after_vendor > 0 for timing in timings), timings
    assert all(timing.past_answer > 0.2 for timing in timings), timings
    assert all(
        _seconds(timing.run, "latency_added") - timing.past_answer >= timing.before_vendor / 4 for timing in timings
    ), timings
    assert all(_seconds(run, "latency_added") <= _seconds(run, "duration") for run in stored), stored
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "latency_added"), abs=0.1), (detail, stored)
    assert _overview_latency(rig, _HELD) == detail["avgLatency"]


@dataclass(frozen=True, slots=True)
class _Parse:
    """One request Presidio scanned: when the model call's request reached the provider, when Presidio started and
    finished reading its analyzer's detections, when the provider answered, when the caller got the reply, and what the
    run stored."""

    request_out: float
    parse_began: float
    parse_ended: float
    answered: float
    received: float
    run: Mapping[str, JsonValue]

    @property
    def past_answer(self) -> float:
        return _seconds(self.run, "end_time") - self.answered

    @property
    def parse(self) -> float:
        return self.parse_ended - self.parse_began


def _parse(rig: _Rig, mark: str, received: float, run: Mapping[str, JsonValue]) -> _Parse:
    return _Parse(
        request_out=rig.seen.get("provider", mark),
        parse_began=rig.seen.get("analyze", mark) + _ANALYZE_SECONDS,
        parse_ended=rig.seen.get("anonymize", mark),
        answered=rig.seen.get("answered", mark),
        received=received,
        run=run,
    )


def _scanned(rig: _Rig, mark: str) -> tuple[int, float]:
    status: Final = rig.owned.gateway.request(
        "POST", "/v1/chat/completions", _scan_body(mark), key=rig.keys[_PRESIDIO]
    ).status_code
    return status, time.time()


def test_a_during_call_run_that_holds_the_loop_while_the_provider_works_counts_that_time(rig: _Rig) -> None:
    marks: Final = tuple(_mark() for _ in range(_REQUESTS))
    replies: Final = tuple(_scanned(rig, mark) for mark in marks)
    assert tuple(status for status, _ in replies) == (200,) * _REQUESTS, replies
    detail, stored = eventually(
        lambda: (_detail(rig, _PRESIDIO), _stored_runs(rig, _PRESIDIO)),
        lambda observed: len(observed[1]) == _REQUESTS and observed[0]["requestsEvaluated"] >= _REQUESTS,
        seconds=70,
    )
    in_order: Final = sorted(stored, key=lambda run: _seconds(run, "start_time"))
    parses: Final = tuple(
        _parse(rig, mark, received, run) for mark, (_, received), run in zip(marks, replies, in_order, strict=True)
    )
    assert all(parse.request_out < parse.parse_began for parse in parses), parses
    assert all(parse.parse_ended < parse.answered and parse.parse >= 0.15 for parse in parses), parses
    assert all(parse.past_answer > 0.5 for parse in parses), parses
    assert all(_seconds(parse.run, "latency_added") - parse.past_answer >= parse.parse / 2 for parse in parses), parses
    assert all(
        _seconds(parse.run, "latency_added")
        >= min(_seconds(parse.run, "duration"), parse.received - parse.answered) - _CALLER_SLACK
        for parse in parses
    ), parses
    assert all(_seconds(parse.run, "latency_added") <= _seconds(parse.run, "duration") for parse in parses), parses
