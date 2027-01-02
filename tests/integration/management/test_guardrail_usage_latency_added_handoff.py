"""Shipped during_call guardrails whose run hands its checks to other tasks count their whole run on the Guardrails
Monitor, since step timing cannot see that work: Presidio's chunked analysis and the content filter describing images.
The same guardrails on a run that keeps its work in the hook's own task keep the wait they added. A sync logger walking
a during record while the proxy stamps it never sees the record's keys change."""

import json
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import (
    eventually,
    gateway_from_environment,
    list_value,
    object_value,
)
from integration._support.database import read_rows, scratch_database
from integration._support.guardrail_record_walker import WALK_SECONDS, WALKED
from integration._support.openai_wire import answering_model_discovery, chat_reply, responses_reply
from integration._support.process import OwnedProxy, WorkerHealthcheck, graceful_stop_seconds, owned_proxy_process
from integration._support.warm_workers import warm_each_worker
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 420)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "guardrail-handoff-model"
_CALL_SECONDS: Final = 1.0
_ANALYZE_SECONDS: Final = 0.3
_CHUNK_BYTES: Final = 2000
_TINY_PNG: Final = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
_ALLOW: Final = Reply(body=json.dumps({"action": "NONE"}).encode())
_PRESIDIO: Final = "presidio"
_CHUNKED: Final = "presidio-chunked"
_IMAGES: Final = "images"
_WALKED_DURING: Final = "during"
_WALKED_GATE: Final = "gate"
_WARM: Final = "warm"
_VENDOR_SECONDS: Final[Mapping[str, float]] = {_WALKED_DURING: 0.6, _WALKED_GATE: 0.05, _WARM: 0.0}
_BURST: Final = 40


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    database_url: str
    names: Mapping[str, str]
    keys: Mapping[str, str]
    window: Mapping[str, str]
    walks: Path


def _provider(request: Request) -> Reply:
    path: Final = request.target.partition("?")[0]
    time.sleep(_CALL_SECONDS)
    body: Final = _JSON_OBJECT.validate_json(request.body) if request.body else {}
    stream: Final = body.get("stream") is True
    identity: Final = uuid.uuid4().hex
    if path.endswith("/responses"):
        return responses_reply(f"resp_{identity}", "gpt-4o-mini", "ok", stream=stream)
    return chat_reply(f"chatcmpl-{identity}", "gpt-4o-mini", "ok", stream=stream)


def _vendor(request: Request) -> Reply:
    time.sleep(_VENDOR_SECONDS[request.target.strip("/").split("/", 1)[0]])
    return _ALLOW


def _presidio(request: Request) -> Reply:
    body: Final = _JSON_OBJECT.validate_json(request.body) if request.body else {}
    if request.target == "/analyze":
        time.sleep(_ANALYZE_SECONDS)
        return Reply(body=b"[]")
    return Reply(body=json.dumps({"text": body.get("text", ""), "items": []}).encode())


def _config(path: Path, urls: tuple[str, str, str], names: Mapping[str, str]) -> Path:
    provider_url, vendor_url, presidio_url = urls
    stock: Final = _JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    settings: Final = object_value(stock.get("litellm_settings") or {})
    presidio: Final[Mapping[str, JsonValue]] = {
        "guardrail": "presidio",
        "mode": "during_call",
        "default_on": False,
        "presidio_analyzer_api_base": presidio_url,
        "presidio_anonymizer_api_base": presidio_url,
        "pii_entities_config": {"EMAIL_ADDRESS": "MASK"},
    }
    content_filter: Final[Mapping[str, JsonValue]] = {
        "guardrail": "litellm_content_filter",
        "mode": "during_call",
        "default_on": False,
        "image_model": _MODEL,
        "blocked_words": [{"keyword": f"forbidden{names[_IMAGES]}", "action": "BLOCK"}],
    }
    config: Final[Mapping[str, JsonValue]] = {
        **stock,
        "litellm_settings": {
            **settings,
            "cache": False,
            "callbacks": ["integration._support.guardrail_record_walker.walker"],
        },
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
            {"guardrail_name": names[_PRESIDIO], "litellm_params": presidio},
            {
                "guardrail_name": names[_CHUNKED],
                "litellm_params": {**presidio, "presidio_analyze_chunk_size_bytes": _CHUNK_BYTES},
            },
            {"guardrail_name": names[_IMAGES], "litellm_params": content_filter},
            *(
                {
                    "guardrail_name": names[cell],
                    "litellm_params": {
                        "guardrail": "generic_guardrail_api",
                        "mode": "pre_call" if cell == _WALKED_GATE else "during_call",
                        "default_on": False,
                        "api_base": f"{vendor_url}/{cell}",
                        "api_key": "synthetic-guardrail-key",
                    },
                }
                for cell in _VENDOR_SECONDS
            ),
        ],
    }
    path.write_text(yaml.safe_dump(config))
    return path


def _window() -> Mapping[str, str]:
    today: Final = datetime.now(timezone.utc).date()
    return {"start_date": (today - timedelta(days=1)).isoformat(), "end_date": (today + timedelta(days=1)).isoformat()}


def _named(tag: str) -> Mapping[str, str]:
    walked: Final = {cell: f"{WALKED}{cell}-{tag}" for cell in (_WALKED_DURING, _WALKED_GATE)}
    return {**{cell: f"{cell}-{tag}" for cell in (_PRESIDIO, _CHUNKED, _IMAGES, _WARM)}, **walked}


def _keyed_guardrails(names: Mapping[str, str]) -> Mapping[str, list[JsonValue]]:
    return {
        **{cell: [names[cell]] for cell in (_PRESIDIO, _CHUNKED, _IMAGES, _WARM)},
        _WALKED_DURING: [names[_WALKED_GATE], names[_WALKED_DURING]],
    }


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("guardrail-latency-handoff")
    walks: Final = directory / "walks.jsonl"
    names: Final = _named(uuid.uuid4().hex[:12])
    with (
        wire_server(answering_model_discovery(_provider)) as provider,
        wire_server(_vendor) as vendor,
        wire_server(_presidio) as presidio,
        gateway_from_environment() as shared,
        scratch_database("guardrail_latency_handoff") as database_url,
    ):
        config: Final = _config(directory / "config.yaml", (provider.url, vendor.url, presidio.url), names)
        with (
            owned_proxy_process(
                shared,
                directory,
                {"DATABASE_URL": database_url, "GUARDRAIL_RECORD_WALKS": str(walks)},
                config=config,
                workers=2,
                healthcheck=WorkerHealthcheck.LENIENT,
            ) as owned,
            owned.gateway.scenario() as scenario,
        ):
            keys: Final = {
                cell: scenario.key(guardrails=guardrails) for cell, guardrails in _keyed_guardrails(names).items()
            }
            warm_each_worker(owned, keys[_WARM], tuple((path, _body(path, stream)) for path, stream in _ENDPOINT_CALLS))
            yield _Rig(owned, database_url, names, keys, _window(), walks)


def _body(path: str, stream: bool, content: str | list[JsonValue] = "") -> Mapping[str, JsonValue]:
    prompt: Final = content or f"hello {uuid.uuid4().hex}"
    if path == "/v1/responses":
        return {"model": _MODEL, "input": prompt, "stream": stream}
    if path == "/v1/messages":
        return {"model": _MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": prompt}], "stream": stream}
    return {"model": _MODEL, "messages": [{"role": "user", "content": prompt}], "stream": stream}


_ENDPOINT_CALLS: Final = (
    ("/v1/chat/completions", False),
    ("/v1/chat/completions", True),
    ("/v1/responses", False),
    ("/v1/messages", False),
    ("/v1/messages", True),
)


def _call(rig: _Rig, cell: str, path: str, stream: bool, content: str | list[JsonValue] = "") -> int:
    return rig.owned.gateway.request("POST", path, _body(path, stream, content), key=rig.keys[cell]).status_code


def _detail(rig: _Rig, cell: str) -> dict[str, JsonValue]:
    return rig.owned.gateway.get(f"/guardrails/usage/detail/{rig.names[cell]}", rig.window)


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
    return tuple(object_value(entry) for entry in entries if object_value(entry)["guardrail_name"] == name)


def _seconds(run: Mapping[str, JsonValue], field: str) -> float:
    value: Final = run.get(field)
    assert isinstance(value, float), (field, run)
    return value


def _mean_ms(runs: Sequence[Mapping[str, JsonValue]], field: str) -> float:
    return 1000 * sum(_seconds(run, field) for run in runs) / len(runs)


def _is_during(run: Mapping[str, JsonValue]) -> bool:
    return run.get("guardrail_mode") == "during_call"


def _settled(
    rig: _Rig, cell: str, requests: int
) -> tuple[dict[str, JsonValue], tuple[dict[str, JsonValue], ...], tuple[dict[str, JsonValue], ...]]:
    """The Monitor detail once one during run per request is stored and the Monitor counts every stored run, the
    stored runs, and the during runs among them. Presidio also logs a post_call run for each request."""
    detail, stored = eventually(
        lambda: (_detail(rig, cell), _stored_runs(rig, cell)),
        lambda observed: (
            sum(map(_is_during, observed[1])) == requests and observed[0]["requestsEvaluated"] == len(observed[1])
        ),
        seconds=70,
    )
    return detail, stored, tuple(filter(_is_during, stored))


def _assert_whole_runs_counted(rig: _Rig, cell: str, requests: int, at_least: float) -> None:
    detail, stored, during = _settled(rig, cell, requests)
    assert all(_seconds(run, "duration") >= at_least for run in during), stored
    assert all("latency_added" in run and run["latency_added"] is None for run in during), stored
    assert detail["avgLatency"] == pytest.approx(_mean_ms(stored, "duration"), abs=0.1), (detail, stored)


def _assert_added_wait_counted(rig: _Rig, cell: str, requests: int, at_least: float) -> None:
    detail, stored, during = _settled(rig, cell, requests)
    others: Final = tuple(run for run in stored if not _is_during(run))
    assert all(_seconds(run, "duration") >= at_least for run in during), stored
    assert all(0 <= _seconds(run, "latency_added") < _seconds(run, "duration") - at_least / 2 for run in during), stored
    assert all("latency_added" not in run for run in others), stored
    counted: Final = sum(_seconds(run, "latency_added") for run in during) + sum(
        _seconds(run, "duration") for run in others
    )
    assert detail["avgLatency"] == pytest.approx(1000 * counted / len(stored), abs=0.1), (detail, stored)


def test_presidio_scanning_a_short_prompt_beside_the_model_call_counts_only_the_wait_it_added(rig: _Rig) -> None:
    statuses: Final = tuple(_call(rig, _PRESIDIO, path, stream) for path, stream in _ENDPOINT_CALLS)
    assert statuses == (200,) * len(_ENDPOINT_CALLS), statuses
    _assert_added_wait_counted(rig, _PRESIDIO, len(_ENDPOINT_CALLS), _ANALYZE_SECONDS)


def test_presidio_analyzing_a_long_prompt_in_gathered_chunks_counts_its_whole_run(rig: _Rig) -> None:
    long_prompt: Final = " ".join(f"word{index}" for index in range(1000))
    calls: Final = (("/v1/chat/completions", False), ("/v1/chat/completions", True), ("/v1/messages", False))
    statuses: Final = tuple(_call(rig, _CHUNKED, path, stream, long_prompt) for path, stream in calls)
    assert statuses == (200,) * len(calls), statuses
    _assert_whole_runs_counted(rig, _CHUNKED, len(calls), 2 * _ANALYZE_SECONDS)


def test_the_content_filter_describing_images_counts_its_whole_run_streamed_and_on_messages(rig: _Rig) -> None:
    text: Final[JsonValue] = {"type": "text", "text": f"describe {uuid.uuid4().hex}"}
    chat_image: Final[JsonValue] = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_TINY_PNG}"}}
    messages_image: Final[JsonValue] = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": _TINY_PNG},
    }
    statuses: Final = (
        _call(rig, _IMAGES, "/v1/chat/completions", True, [text, chat_image, chat_image]),
        _call(rig, _IMAGES, "/v1/messages", False, [text, messages_image]),
        _call(rig, _IMAGES, "/v1/messages", True, [text, messages_image]),
    )
    assert statuses == (200, 200, 200), statuses
    _assert_whole_runs_counted(rig, _IMAGES, len(statuses), _CALL_SECONDS)


def _walked_request(index: int) -> tuple[str, Mapping[str, JsonValue]]:
    """Every other request goes to generateContent, which reaches the model through an adapter whose own call logs,
    and so runs the walker's sync callback, while the proxy is still stamping the during run beside it."""
    prompt: Final = f"hello {uuid.uuid4().hex}"
    if index % 2:
        return f"/v1beta/models/{_MODEL}:generateContent", {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    return "/v1/chat/completions", {"model": _MODEL, "messages": [{"role": "user", "content": prompt}]}


def _walked_call(rig: _Rig, index: int) -> tuple[int, str]:
    path, body = _walked_request(index)
    response: Final = rig.owned.gateway.request("POST", path, body, key=rig.keys[_WALKED_DURING])
    return response.status_code, response.headers.get("x-litellm-call-id", "")


def _walks(rig: _Rig) -> tuple[dict[str, JsonValue], ...]:
    if not rig.walks.exists():
        return ()
    lines: Final = rig.walks.read_text(encoding="utf-8").splitlines()
    return tuple(_JSON_OBJECT.validate_json(line) for line in lines if line.strip())


def _during_key_sets(walk: Mapping[str, JsonValue], during: str) -> list[JsonValue] | None:
    sets: Final = object_value(walk["key_sets"]).get(during)
    return None if sets is None else list_value(sets)


def test_a_sync_logger_walking_a_during_record_never_sees_its_keys_change_while_it_is_stamped(rig: _Rig) -> None:
    with ThreadPoolExecutor(max_workers=20) as pool:
        answered: Final = tuple(pool.map(lambda index: _walked_call(rig, index), range(_BURST)))
    assert [status for status, _ in answered] == [200] * _BURST, answered
    walks: Final = eventually(lambda: _walks(rig), lambda found: len(found) >= _BURST, seconds=70 + WALK_SECONDS)
    during: Final = rig.names[_WALKED_DURING]
    chat_call_ids: Final = frozenset(call_id for index, (_, call_id) in enumerate(answered) if not index % 2)
    adapter_walks: Final = tuple(walk for walk in walks if walk["litellm_call_id"] not in chat_call_ids)
    assert len(walks) == _BURST, walks
    assert sum(_during_key_sets(walk, during) is not None for walk in adapter_walks) >= _BURST // 4, walks
    assert all(walk["failed_walks"] == 0 for walk in walks), walks
    seen: Final = tuple(sets for walk in walks if (sets := _during_key_sets(walk, during)) is not None)
    assert all(len(sets) == 1 and "latency_added" in list_value(sets[0]) for sets in seen), walks
    detail, stored, timed = _settled(rig, _WALKED_DURING, _BURST)
    assert all("latency_added" in run for run in timed), stored
    counted: Final = [
        _seconds(run, "duration") if run["latency_added"] is None else _seconds(run, "latency_added") for run in timed
    ]
    assert detail["avgLatency"] == pytest.approx(1000 * sum(counted) / len(counted), abs=0.1), (detail, stored)
