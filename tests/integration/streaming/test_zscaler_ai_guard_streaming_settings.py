import json
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Final, Literal, TypeAlias

import httpx
import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, eventually, list_value, object_value, string_value
from integration._support.process import OwnedProxy, WorkerHealthcheck, owned_proxy_process
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

Endpoint: TypeAlias = Literal["chat", "messages", "responses"]
Source: TypeAlias = Literal["yaml", "stored"]
Variant: TypeAlias = Literal[
    "unset", "buffered", "buffered_nested", "end_only", "dense", "dense_word", "release", "background", "invalid"
]
Action: TypeAlias = Literal["pass", "block", "late", "hold", "down"]

ENDPOINTS: Final[tuple[Endpoint, ...]] = ("chat", "messages", "responses")
SOURCES: Final[tuple[Source, ...]] = ("yaml", "stored")
PATHS: Final[Mapping[Endpoint, str]] = {
    "chat": "/v1/chat/completions",
    "messages": "/v1/messages",
    "responses": "/v1/responses",
}
MODELS: Final[Mapping[Endpoint, str]] = {
    "chat": "zscaler-chat",
    "messages": "zscaler-messages",
    "responses": "zscaler-responses",
}
GUARD_PATH: Final = "/v1/detection/execute-policy"
BEDROCK_PATH: Final = "/guardrail/"
BEDROCK_SCANS: Final = 0
SECRET: Final = "jane@example.com"
BLOCKED: Final = "Content blocked by Zscaler AI Guard"
UNREACHABLE: Final = "Zscaler AI Guard Error"
RATE: Final = 5
HOLD_SECONDS: Final = 8.0
BUFFERED_BLOCK_STATUS: Final[Mapping[Endpoint, int]] = {"chat": 400, "messages": 400, "responses": 200}
UNREACHABLE_STATUS: Final[Mapping[Endpoint, int]] = {"chat": 500, "messages": 500, "responses": 200}
PIECES: Final = (
    f" {SECRET}",
    " is",
    " my",
    " contact",
    " at",
    " work",
    " for",
    " the",
    " quarterly",
    " report",
    " and",
    " the",
    " budget",
    ".",
)
SETTINGS: Final[Mapping[Variant, Mapping[str, JsonValue]]] = {
    "unset": {},
    "buffered": {"streaming_buffer_until_moderated": True},
    "buffered_nested": {"optional_params": {"streaming_buffer_until_moderated": True}},
    "end_only": {"streaming_end_of_stream_only": True},
    "dense": {"streaming_sampling_rate": 1},
    "dense_word": {"streaming_sampling_rate": "1"},
    "release": {"streaming_buffer_until_moderated": True, "streaming_buffer_release_on_scan": True},
    "background": {"streaming_scan_in_background": True},
    "invalid": {
        "streaming_buffer_until_moderated": "maybe",
        "streaming_end_of_stream_only": "maybe",
        "streaming_sampling_rate": 0,
        "streaming_buffer_release_on_scan": "maybe",
        "streaming_scan_in_background": "maybe",
    },
}
POLICIES: Final[Mapping[tuple[Source, Variant], int]] = {
    (source, variant): 100 * (index + 1) + offset
    for index, source in enumerate(SOURCES)
    for offset, variant in enumerate(SETTINGS)
}


def _event(name: str | None, payload: Mapping[str, JsonValue]) -> bytes:
    prefix: Final = f"event: {name}\n" if name is not None else ""
    return f"{prefix}data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()


def _full_text(marker: str) -> str:
    return marker + "".join(PIECES)


def _chat_stream(marker: str) -> tuple[bytes, ...]:
    chunk: Final = {"id": f"chatcmpl-{marker}", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    deltas: Final = ({"role": "assistant", "content": marker}, *({"content": piece} for piece in PIECES))
    return (
        *(
            _event(None, {**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
            for delta in deltas
        ),
        _event(None, {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        b"data: [DONE]\n\n",
    )


def _messages_stream(marker: str) -> tuple[bytes, ...]:
    message: Final[dict[str, JsonValue]] = {
        "id": f"msg-{marker}",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [],
        "stop_reason": None,
        "usage": {"input_tokens": 2, "output_tokens": 0},
    }
    events: Final[tuple[dict[str, JsonValue], ...]] = (
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        *(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}
            for text in (marker, *PIECES)
        ),
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 15}},
        {"type": "message_stop"},
    )
    return tuple(_event(string_value(event["type"]), event) for event in events)


def _responses_stream(marker: str) -> tuple[bytes, ...]:
    item_id: Final = f"msg-{marker}"
    text: Final = _full_text(marker)
    part: Final[dict[str, JsonValue]] = {"type": "output_text", "text": text, "annotations": []}
    output: Final[dict[str, JsonValue]] = {
        "type": "message",
        "id": item_id,
        "status": "completed",
        "role": "assistant",
        "content": [part],
    }
    response: Final[dict[str, JsonValue]] = {
        "id": f"resp-{marker}",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [output],
        "usage": {"input_tokens": 2, "output_tokens": 15, "total_tokens": 17},
    }
    position: Final[dict[str, JsonValue]] = {"item_id": item_id, "output_index": 0, "content_index": 0}
    events: Final[tuple[dict[str, JsonValue], ...]] = (
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {"type": "response.in_progress", "response": {**response, "status": "in_progress", "output": []}},
        {
            "type": "response.output_item.added",
            "item": {**output, "status": "in_progress", "content": []},
            "output_index": 0,
        },
        {"type": "response.content_part.added", **position, "part": {**part, "text": ""}},
        *({"type": "response.output_text.delta", **position, "delta": delta} for delta in (marker, *PIECES)),
        {"type": "response.output_text.done", **position, "text": text},
        {"type": "response.content_part.done", **position, "part": part},
        {"type": "response.output_item.done", "item": output, "output_index": 0},
        {"type": "response.completed", "response": response},
    )
    return tuple(
        _event(string_value(event["type"]), {**event, "sequence_number": index}) for index, event in enumerate(events)
    )


STREAMS: Final[Mapping[str, Callable[[str], tuple[bytes, ...]]]] = {
    PATHS["chat"]: _chat_stream,
    PATHS["messages"]: _messages_stream,
    PATHS["responses"]: _responses_stream,
}


MARKER: Final = re.compile(r"zscaler-(?:pass|block|late|hold|down)-[0-9a-f]{32}")


def _marker_in(text: str) -> str | None:
    found: Final = MARKER.search(text)
    return found.group(0) if found else None


def _provider(request: Request) -> Reply:
    stream: Final = STREAMS.get(request.target)
    if stream is None:
        return Reply(status=404, body=json.dumps({"error": f"unexpected target {request.target}"}).encode())
    marker: Final = _marker_in(request.body.decode())
    assert marker is not None, request.body
    return Reply(content_type="text/event-stream", chunks=stream(marker), pause_between_chunks=0.05)


@dataclass(frozen=True, slots=True)
class Scan:
    policy: int
    direction: str
    text: str
    started_at: float
    replied_at: float


@dataclass(slots=True)
class AIGuardDouble:
    """Scripted AI Guard `execute-policy` endpoint. The action word in the stream's marker picks the verdict."""

    scans: list[Scan] = field(default_factory=list)
    holds: dict[str, threading.Event] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def _allow_as_bedrock(self, request: Request) -> Reply:
        now: Final = time.monotonic()
        body: Final = JSON_OBJECT.validate_json(request.body)
        text: Final = "".join(
            string_value(object_value(object_value(item)["text"])["text"]) for item in list_value(body["content"])
        )
        with self.lock:
            self.scans.append(Scan(BEDROCK_SCANS, "OUT" if body["source"] == "OUTPUT" else "IN", text, now, now))
        return Reply(body=json.dumps({"action": "NONE", "outputs": [], "assessments": []}).encode())

    def respond(self, request: Request) -> Reply:
        if request.target.startswith(BEDROCK_PATH):
            return self._allow_as_bedrock(request)
        started_at: Final = time.monotonic()
        assert request.target == GUARD_PATH, request.target
        body: Final = JSON_OBJECT.validate_json(request.body)
        text: Final = string_value(body["content"])
        marker: Final = _marker_in(text) or ""
        action: Final = marker.split("-")[1] if marker else "pass"
        with self.lock:
            earlier: Final = sum(1 for scan in self.scans if scan.text.startswith(marker))
            hold: Final = self.holds.get(marker)
        if action == "hold" and hold is not None:
            hold.wait(HOLD_SECONDS)
        blocked: Final = (action == "block" and SECRET in text) or (action == "late" and earlier > 0)
        policy: Final = body.get("policyId")
        assert isinstance(policy, int), body
        with self.lock:
            self.scans.append(Scan(policy, string_value(body["direction"]), text, started_at, time.monotonic()))
        if action == "down":
            return Reply(drop_connection=True)
        verdict: Final[dict[str, JsonValue]] = {
            "statusCode": 200,
            "action": "BLOCK" if blocked else "ALLOW",
            "transactionId": f"txn-{uuid.uuid4().hex[:12]}",
            "detectorResponses": {"dlp": {"action": "BLOCK"}} if blocked else {},
        }
        return Reply(body=json.dumps(verdict).encode())

    def for_marker(self, marker: str) -> tuple[Scan, ...]:
        with self.lock:
            return tuple(scan for scan in self.scans if scan.text.startswith(marker))


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: OwnedProxy
    guard: AIGuardDouble
    guard_url: str
    names: Mapping[tuple[Source, Variant], str]
    stored: Mapping[Variant, str]
    live_bedrock: str

    @property
    def gateway(self) -> Gateway:
        return self.proxy.gateway


def _guardrail_params(guard_url: str, policy: int, variant: Variant) -> dict[str, JsonValue]:
    return {
        "guardrail": "zscaler_ai_guard",
        "mode": "post_call",
        "default_on": False,
        "api_base": f"{guard_url}{GUARD_PATH}",
        "api_key": "synthetic-ai-guard-key",
        "policy_id": policy,
        **SETTINGS[variant],
    }


def _store(gateway: Gateway, guard_url: str, name: str, policy: int, variant: Variant) -> str:
    response: Final = gateway.request(
        "POST",
        "/guardrails",
        {"guardrail": {"guardrail_name": name, "litellm_params": _guardrail_params(guard_url, policy, variant)}},
    )
    assert response.status_code == 200, response.text
    return string_value(JSON_OBJECT.validate_json(response.content)["guardrail_id"])


def _delete(gateway: Gateway, identity: str) -> None:
    deleted: Final = gateway.request("DELETE", f"/guardrails/{identity}")
    assert deleted.status_code == 200, deleted.text


def _store_until(created: ExitStack, gateway: Gateway, guard_url: str, name: str, policy: int, variant: Variant) -> str:
    identity: Final = _store(gateway, guard_url, name, policy, variant)
    created.callback(_delete, gateway, identity)
    return identity


def _live_bedrock(guard_url: str, name: str) -> dict[str, JsonValue]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "bedrock",
            "mode": "post_call",
            "default_on": False,
            "guardrailIdentifier": name,
            "guardrailVersion": "1",
            "aws_region_name": "us-east-1",
            "aws_access_key_id": "AKIASYNTHETICGUARDRAIL",
            "aws_secret_access_key": "synthetic-guardrail-secret",
            "aws_bedrock_runtime_endpoint": guard_url,
            "streaming_buffer_until_moderated": False,
        },
    }


def _config(
    provider_url: str, guard_url: str, names: Mapping[tuple[Source, Variant], str], live_bedrock: str
) -> dict[str, JsonValue]:
    base: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    return {
        **base,
        "guardrails": [
            _live_bedrock(guard_url, live_bedrock),
            *(
                {"guardrail_name": name, "litellm_params": _guardrail_params(guard_url, POLICIES[key], key[1])}
                for key, name in names.items()
                if key[0] == "yaml"
            ),
        ],
        "model_list": [
            {
                "model_name": MODELS["chat"],
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"{provider_url}/v1",
                    "api_key": "synthetic-provider-key",
                },
            },
            {
                "model_name": MODELS["messages"],
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-4-5-20250929",
                    "api_base": provider_url,
                    "api_key": "synthetic-provider-key",
                },
            },
            {
                "model_name": MODELS["responses"],
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"{provider_url}/v1",
                    "api_key": "synthetic-provider-key",
                },
            },
        ],
    }


@pytest.fixture(scope="module")
def rig(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    guard: Final = AIGuardDouble()
    run: Final = uuid.uuid4().hex[:8]
    names: Final = {
        (source, variant): f"zscaler-{source}-{variant}-{run}".replace("_", "-")
        for source in SOURCES
        for variant in SETTINGS
    }
    live_bedrock: Final = f"bedrock-live-{run}"
    with (
        wire_server(_provider) as provider,
        wire_server(guard.respond) as guard_wire,
        ExitStack() as created,
    ):
        stored: Final = {
            variant: _store_until(created, session_gateway, guard_wire.url, name, POLICIES[(source, variant)], variant)
            for (source, variant), name in names.items()
            if source == "stored"
        }
        directory: Final = tmp_path_factory.mktemp("zscaler-streaming")
        config_path: Final = directory / "zscaler-streaming.yaml"
        config_path.write_text(yaml.safe_dump(_config(provider.url, guard_wire.url, names, live_bedrock)))
        with owned_proxy_process(
            session_gateway,
            directory,
            {},
            config=config_path,
            workers=2,
            healthcheck=WorkerHealthcheck.LENIENT,
        ) as proxy:
            yield Rig(proxy, guard, guard_wire.url, names, stored, live_bedrock)


@dataclass(frozen=True, slots=True)
class Streamed:
    marker: str
    response: httpx.Response
    content: str
    scans: tuple[Scan, ...]


def _event_text(event: Mapping[str, JsonValue], endpoint: Endpoint) -> str:
    if endpoint == "responses":
        return string_value(event.get("delta", "")) if event.get("type") == "response.output_text.delta" else ""
    if endpoint == "messages":
        return string_value(object_value(event.get("delta", {})).get("text", ""))
    return "".join(
        string_value(object_value(object_value(choice).get("delta", {})).get("content", "") or "")
        for choice in list_value(event.get("choices", []))
    )


def _line_text(line: str, endpoint: Endpoint) -> str:
    return (
        _event_text(JSON_OBJECT.validate_json(line.removeprefix("data: ")), endpoint)
        if line.startswith("data: {")
        else ""
    )


def _body(endpoint: Endpoint, marker: str, *guardrails: str) -> dict[str, JsonValue]:
    prompt: Final[dict[str, JsonValue]] = (
        {"input": marker} if endpoint == "responses" else {"messages": [{"role": "user", "content": marker}]}
    )
    return {
        "model": MODELS[endpoint],
        **prompt,
        **({"max_tokens": 64} if endpoint == "messages" else {}),
        "stream": True,
        "guardrails": [*guardrails],
    }


def _new_marker(action: Action) -> str:
    return f"zscaler-{action}-{uuid.uuid4().hex}"


def _send(rig: Rig, endpoint: Endpoint, action: Action, *guardrails: str, via: Gateway | None = None) -> Streamed:
    marker: Final = _new_marker(action)
    response: Final = (via or rig.gateway).request("POST", PATHS[endpoint], _body(endpoint, marker, *guardrails))
    scans: Final = rig.guard.for_marker(marker)
    assert all(scan.direction == "OUT" for scan in scans), scans
    content: Final = "".join(_line_text(line, endpoint) for line in response.text.splitlines())
    return Streamed(marker, response, content, scans)


def _stream(
    rig: Rig, endpoint: Endpoint, source: Source, variant: Variant, action: Action, status: int = 200
) -> Streamed:
    streamed: Final = _send(rig, endpoint, action, rig.names[(source, variant)])
    assert streamed.response.status_code == status, streamed.response.text
    assert {scan.policy for scan in streamed.scans} <= {POLICIES[(source, variant)]}, streamed.scans
    return streamed


@pytest.mark.parametrize("variant", ["buffered", "buffered_nested"])
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_buffer_until_moderated_keeps_flagged_text_from_the_client(
    rig: Rig, endpoint: Endpoint, source: Source, variant: Variant
) -> None:
    unbuffered: Final = _stream(rig, endpoint, source, "unset", "block")
    assert SECRET in unbuffered.content, unbuffered.response.text
    assert BLOCKED in unbuffered.response.text, unbuffered.response.text

    buffered: Final = _stream(rig, endpoint, source, variant, "block", BUFFERED_BLOCK_STATUS[endpoint])
    assert buffered.content == "", buffered.response.text
    assert SECRET not in buffered.response.text, buffered.response.text
    assert BLOCKED in buffered.response.text, buffered.response.text
    assert [scan.text for scan in buffered.scans] == [_full_text(buffered.marker)], buffered.scans


@pytest.mark.parametrize("variant", ["buffered", "buffered_nested"])
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_buffer_until_moderated_sends_no_text_when_ai_guard_is_unreachable(
    rig: Rig, endpoint: Endpoint, source: Source, variant: Variant
) -> None:
    unbuffered: Final = _stream(rig, endpoint, source, "unset", "down")
    assert UNREACHABLE in unbuffered.response.text, unbuffered.response.text

    buffered: Final = _stream(rig, endpoint, source, variant, "down", UNREACHABLE_STATUS[endpoint])
    assert buffered.content == "", buffered.response.text
    assert SECRET not in buffered.response.text, buffered.response.text
    assert UNREACHABLE in buffered.response.text, buffered.response.text
    assert [scan.text for scan in buffered.scans] == [_full_text(buffered.marker)], buffered.scans


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_end_of_stream_only_scans_the_finished_stream_once(rig: Rig, endpoint: Endpoint, source: Source) -> None:
    sampled: Final = _stream(rig, endpoint, source, "unset", "pass")
    assert sampled.content == _full_text(sampled.marker), sampled.response.text
    assert len(sampled.scans) > 1, sampled.scans

    configured: Final = _stream(rig, endpoint, source, "end_only", "pass")
    assert configured.content == _full_text(configured.marker), configured.response.text
    assert [scan.text for scan in configured.scans] == [_full_text(configured.marker)], configured.scans

    leaked: Final = _stream(rig, endpoint, source, "end_only", "block")
    assert leaked.content == _full_text(leaked.marker), leaked.response.text
    assert BLOCKED in leaked.response.text, leaked.response.text


@pytest.mark.parametrize("variant", ["dense", "dense_word"])
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_sampling_rate_one_stops_the_stream_before_the_flagged_piece(
    rig: Rig, endpoint: Endpoint, source: Source, variant: Variant
) -> None:
    sampled: Final = _stream(rig, endpoint, source, "unset", "pass")
    dense: Final = _stream(rig, endpoint, source, variant, "pass")
    assert dense.content == _full_text(dense.marker), dense.response.text
    assert len(dense.scans) > len(sampled.scans), (dense.scans, sampled.scans)

    blocked: Final = _stream(rig, endpoint, source, variant, "block")
    assert SECRET not in blocked.content, blocked.response.text
    assert BLOCKED in blocked.response.text, blocked.response.text


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_release_on_scan_releases_only_scanned_windows(rig: Rig, endpoint: Endpoint, source: Source) -> None:
    released: Final = _stream(rig, endpoint, source, "release", "late")
    assert len(released.scans) == 2, released.scans
    assert released.content == released.scans[0].text, (released.response.text, released.scans)
    assert released.content and _full_text(released.marker).startswith(released.content), released.response.text
    assert BLOCKED in released.response.text, released.response.text

    held: Final = _stream(rig, endpoint, source, "buffered", "late")
    assert held.content == _full_text(held.marker), held.response.text
    assert len(held.scans) == 1, held.scans


@pytest.mark.parametrize("live", ["zscaler", "bedrock"])
@pytest.mark.parametrize("variant", ["buffered", "release"])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_buffering_after_a_live_guardrail_delivers_the_reply_unchanged(
    rig: Rig, endpoint: Endpoint, variant: Variant, live: Literal["zscaler", "bedrock"]
) -> None:
    first, first_scans = (
        (rig.live_bedrock, BEDROCK_SCANS)
        if live == "bedrock"
        else (rig.names[("yaml", "unset")], POLICIES[("yaml", "unset")])
    )
    streamed: Final = _send(rig, endpoint, "pass", first, rig.names[("yaml", variant)])
    full_text: Final = _full_text(streamed.marker)
    assert streamed.response.status_code == 200, streamed.response.text
    assert streamed.content == full_text, streamed.response.text
    assert {scan.policy for scan in streamed.scans} == {first_scans, POLICIES[("yaml", variant)]}
    assert all(full_text.startswith(scan.text) for scan in streamed.scans), streamed.scans


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_buffering_after_a_live_guardrail_still_holds_flagged_text(rig: Rig, endpoint: Endpoint) -> None:
    streamed: Final = _send(rig, endpoint, "block", rig.names[("yaml", "unset")], rig.names[("yaml", "buffered")])
    assert streamed.content == "", streamed.response.text
    assert SECRET not in streamed.response.text, streamed.response.text
    assert BLOCKED in streamed.response.text, streamed.response.text


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("variant", ["unset", "invalid"])
def test_unset_and_invalid_settings_keep_the_sampled_live_stream(
    rig: Rig, endpoint: Endpoint, source: Source, variant: Variant
) -> None:
    configured: Final = _stream(rig, endpoint, source, variant, "pass")
    assert configured.content == _full_text(configured.marker), configured.response.text
    assert 1 < len(configured.scans) < len(PIECES), configured.scans
    assert configured.scans[-1].text == _full_text(configured.marker), configured.scans

    leaked: Final = _stream(rig, endpoint, source, variant, "block")
    assert SECRET in leaked.content, leaked.response.text
    assert BLOCKED in leaked.response.text, leaked.response.text


def test_invalid_settings_are_logged_with_the_guardrail_name(rig: Rig) -> None:
    log: Final = rig.proxy.log.read_text()
    missing: Final = tuple(
        f"Zscaler AI Guard guardrail {rig.names[(source, 'invalid')]}: ignoring {key}={value!r}"
        for source in SOURCES
        for key, value in SETTINGS["invalid"].items()
    )
    assert [line for line in missing if line not in log] == []


@dataclass(frozen=True, slots=True)
class Arrivals:
    marker: str
    pieces: tuple[str, ...]
    arrived_at: tuple[float, ...]


def _read_holding_scans(rig: Rig, endpoint: Endpoint, guardrail: str, release_after: int) -> Arrivals:
    """Stream while the AI Guard double holds every output scan, releasing them once `release_after` pieces arrived."""
    marker: Final = _new_marker("hold")
    release: Final = threading.Event()
    with rig.guard.lock:
        rig.guard.holds[marker] = release
    pieces: Final[list[str]] = []
    arrived_at: Final[list[float]] = []
    try:
        with rig.gateway.client.stream(
            "POST",
            PATHS[endpoint],
            json=_body(endpoint, marker, guardrail),
            headers={"Authorization": f"Bearer {rig.gateway.key}"},
        ) as response:
            assert response.status_code == 200, response.read()
            for line in response.iter_lines():
                text = _line_text(line, endpoint)
                if text:
                    pieces.append(text)
                    arrived_at.append(time.monotonic())
                if len(pieces) >= release_after:
                    release.set()
    finally:
        release.set()
    return Arrivals(marker, tuple(pieces), tuple(arrived_at))


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_background_scan_streams_every_piece_while_the_first_scan_is_pending(
    rig: Rig, endpoint: Endpoint, source: Source
) -> None:
    streamed: Final = _read_holding_scans(rig, endpoint, rig.names[(source, "background")], len(PIECES) + 1)
    assert "".join(streamed.pieces) == _full_text(streamed.marker), streamed.pieces
    first_reply: Final = rig.guard.for_marker(streamed.marker)[0].replied_at
    assert streamed.arrived_at[-1] < first_reply, "a piece waited for the pending scan"


def test_without_the_setting_the_sampled_chunk_waits_for_its_scan(rig: Rig) -> None:
    streamed: Final = _read_holding_scans(rig, "chat", rig.names[("yaml", "unset")], RATE - 1)
    assert "".join(streamed.pieces) == _full_text(streamed.marker), streamed.pieces
    assert rig.guard.for_marker(streamed.marker)[0].replied_at < streamed.arrived_at[RATE - 1]


def test_dashboard_lists_the_streaming_settings_for_zscaler(rig: Rig) -> None:
    params: Final = object_value(rig.gateway.get("/guardrails/ui/provider_specific_params")["zscaler_ai_guard"])
    optional: Final = object_value(object_value(params["optional_params"])["fields"])
    assert set(optional) == set(SETTINGS["invalid"]), optional


def _on_one_worker(rig: Rig, pid: int, guardrail: str) -> tuple[Streamed, ...]:
    """Two blocked-prompt streams answered by worker `pid` alone, every other worker suspended meanwhile."""
    with (
        ExitStack() as paused,
        httpx.Client(
            base_url=str(rig.gateway.client.base_url),
            timeout=15,
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=0),
        ) as client,
    ):
        for other in sorted(rig.proxy.worker_pids() - {pid}):
            paused.enter_context(rig.proxy.suspended(other))
        alone: Final = Gateway(client, rig.gateway.key, rig.gateway.upstream_url)
        return tuple(_send(rig, "chat", "block", guardrail, via=alone) for _ in range(2))


def _converged_on(rig: Rig, pid: int, guardrail: str, satisfied: Callable[[Streamed], bool]) -> tuple[Streamed, ...]:
    return eventually(
        lambda: _on_one_worker(rig, pid, guardrail),
        lambda attempts: all(satisfied(attempt) for attempt in attempts),
        seconds=120,
    )


def _streamed_live(attempt: Streamed) -> bool:
    return len(attempt.scans) > 0 and SECRET in attempt.content


def _held_back(attempt: Streamed) -> bool:
    return attempt.response.status_code == 400 and attempt.content == "" and SECRET not in attempt.response.text


@pytest.mark.parametrize(
    ("stored", "edit", "before_edit", "after_edit"),
    [
        ("unset", {"streaming_buffer_until_moderated": True}, _streamed_live, _held_back),
        ("buffered_nested", {"streaming_buffer_until_moderated": False}, _held_back, _streamed_live),
    ],
    ids=["turn_on", "dashboard_edit_over_nested"],
)
def test_patching_a_stored_guardrail_applies_the_setting_on_every_worker(
    rig: Rig,
    stored: Variant,
    edit: Mapping[str, JsonValue],
    before_edit: Callable[[Streamed], bool],
    after_edit: Callable[[Streamed], bool],
) -> None:
    name: Final = f"zscaler-patched-{uuid.uuid4().hex[:8]}"
    workers: Final = sorted(eventually(rig.proxy.worker_pids, lambda found: len(found) == 2, seconds=30))
    identity: Final = _store(rig.gateway, rig.guard_url, name, 999, stored)
    try:
        before: Final = tuple(chain.from_iterable(_converged_on(rig, pid, name, before_edit) for pid in workers))
        assert all(before_edit(attempt) for attempt in before), [attempt.response.text for attempt in before]

        patched: Final = rig.gateway.request("PATCH", f"/guardrails/{identity}", {"litellm_params": dict(edit)})
        assert patched.status_code == 200, patched.text
        after: Final = tuple(chain.from_iterable(_converged_on(rig, pid, name, after_edit) for pid in workers))
        assert all(after_edit(attempt) for attempt in after), [attempt.response.text for attempt in after]
    finally:
        _delete(rig.gateway, identity)
