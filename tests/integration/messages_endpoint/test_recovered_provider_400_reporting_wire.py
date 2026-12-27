from __future__ import annotations

import itertools
import json
import re
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from typing import Final, cast

import anthropic
import httpx2 as httpx
import openai
import pytest
import yaml
from anthropic.types import MessageParam, ToolUnionParam
from openai.types.responses import ResponseInputParam
from integration._support.anthropic_sse import delta_text, event_types, parse_sse, stream_reply
from integration._support.client import Gateway, eventually, gateway_from_environment, object_value
from integration._support.database import read_rows
from integration._support.openai_wire import answering_model_discovery, chat_stream, responses_stream
from integration._support.process import OwnedProxy, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = [pytest.mark.timeout(240), pytest.mark.shares_worker_state]

_RESPONSES_MODEL: Final = "gpt-5.4-mini"
_CHAT_MODEL: Final = "gpt-4o-mini"
_AZURE_CHAT_MODEL: Final = "gpt-5.6"
_PROVIDER_KEY: Final = "<API_KEY>"
_ENCRYPTED_PREFIX: Final = "litellm_encrypted_reasoning:"
_ENCRYPTED_BLOB: Final = "gAAAAABsynthetic-encrypted-reasoning-blob"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_JSON_OBJECTS: Final = TypeAdapter(tuple[dict[str, JsonValue], ...])

_WEB_SEARCH_REFUSAL_BODY: Final = json.dumps(
    {
        "error": {
            "message": "Parameter 'filters' not supported with model 'gpt-5.4-mini'.",
            "type": "invalid_request_error",
            "code": "unsupported_parameter",
        }
    }
).encode()

_REASONING_SUMMARY_REFUSAL_BODY: Final = json.dumps(
    {
        "error": {
            "message": "Your organization must be verified to generate reasoning summaries.",
            "type": "invalid_request_error",
            "code": "unsupported_value",
        }
    }
).encode()

_ENCRYPTED_REASONING_REFUSAL_BODY: Final = json.dumps(
    {
        "error": {
            "message": "The encrypted content for reasoning item could not be verified.",
            "type": "invalid_request_error",
            "code": "invalid_encrypted_content",
        }
    }
).encode()

_TOOL_USE_ID_REFUSAL_BODY: Final = json.dumps(
    {
        "error": {
            "message": "messages.1.content.0.tool_use.id: String should match pattern '^[a-zA-Z0-9_-]+$'",
            "type": "invalid_request_error",
        }
    }
).encode()


def _responses_ok(identity: str, text: str) -> bytes:
    return json.dumps(
        {
            "id": f"resp_{identity}",
            "object": "response",
            "created_at": 1789788253,
            "status": "completed",
            "model": _RESPONSES_MODEL,
            "output": [
                {
                    "type": "message",
                    "id": f"msg_{identity}",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16},
        }
    ).encode()


def _chat_ok(identity: str, text: str, model: str = _CHAT_MODEL) -> bytes:
    return json.dumps(
        {
            "id": f"chatcmpl-{identity}",
            "object": "chat.completion",
            "created": 1789788253,
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
        }
    ).encode()


def _has_web_search_filters(body: Mapping[str, JsonValue]) -> bool:
    tools: Final = body.get("tools")
    if not isinstance(tools, list):
        return False
    return any(isinstance(tool, dict) and tool.get("type") == "web_search" and "filters" in tool for tool in tools)


def _has_reasoning_summary(body: Mapping[str, JsonValue]) -> bool:
    reasoning: Final = body.get("reasoning")
    return isinstance(reasoning, dict) and "summary" in reasoning


def _has_responses_encrypted_reasoning(body: Mapping[str, JsonValue]) -> bool:
    items: Final = body.get("input")
    if not isinstance(items, list):
        return False
    return any(
        isinstance(item, dict) and item.get("type") == "reasoning" and bool(item.get("encrypted_content"))
        for item in items
    )


def _has_chat_encrypted_reasoning(body: Mapping[str, JsonValue]) -> bool:
    return _ENCRYPTED_BLOB in json.dumps(body)


def _has_invalid_tool_call_id(body: Mapping[str, JsonValue]) -> bool:
    messages: Final = body.get("messages")
    if not isinstance(messages, list):
        return False
    serialized: Final = json.dumps(messages)
    return "call.bad:" in serialized or "toolu/bad." in serialized


class _SinkCollector:
    def __init__(self, generic_sink: Wire, probe_sink: Wire) -> None:
        self._generic: Final = generic_sink
        self._probe: Final = probe_sink
        self._generic_events: tuple[dict[str, JsonValue], ...] = ()
        self._probe_events: tuple[dict[str, JsonValue], ...] = ()

    def generic_events(self) -> tuple[dict[str, JsonValue], ...]:
        batches: Final = tuple(_JSON_OBJECTS.validate_json(req.body) for req in self._generic.drain())
        arrived: Final = tuple(itertools.chain.from_iterable(batches))
        self._generic_events = (*self._generic_events, *arrived)
        return self._generic_events

    def probe_events(self) -> tuple[dict[str, JsonValue], ...]:
        arrived: Final = tuple(_JSON_OBJECT.validate_json(req.body) for req in self._probe.drain())
        self._probe_events = (*self._probe_events, *arrived)
        return self._probe_events

    def wait_generic(self, call_id: str) -> dict[str, JsonValue]:
        matched: Final = eventually(
            lambda: tuple(event for event in self.generic_events() if event.get("litellm_call_id") == call_id),
            lambda rows: len(rows) >= 1,
            seconds=20,
        )
        return matched[0]

    def wait_probe(self, call_id: str, *, event_type: str = "success") -> dict[str, JsonValue]:
        matched: Final = eventually(
            lambda: tuple(
                event
                for event in self.probe_events()
                if event.get("litellm_call_id") == call_id and event.get("event") == event_type
            ),
            lambda rows: len(rows) >= 1,
            seconds=20,
        )
        return matched[0]


@dataclass(frozen=True, slots=True)
class _AuditRig:
    owned: OwnedProxy
    collector: _SinkCollector
    generic_status: list[int]  # mutable-ok: sad-path test toggles sink HTTP status for one call
    generic_responses: SimpleQueue[tuple[int, tuple[str, ...]]]

    @property
    def gateway(self) -> Gateway:
        return self.owned.gateway

    @property
    def log_path(self) -> Path:
        return self.owned.log


@pytest.fixture(scope="module")
def reporting_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_AuditRig]:
    directory: Final = tmp_path_factory.mktemp("recovered-400-reporting")
    generic_status: Final[list[int]] = [200]  # mutable-ok: single-slot status toggle for sink 403/404 cell
    generic_responses: Final[SimpleQueue[tuple[int, tuple[str, ...]]]] = SimpleQueue()

    def handle_generic(request: Request) -> Reply:
        status: Final = generic_status[0]
        events: Final = _JSON_OBJECTS.validate_json(request.body)
        call_ids: Final = tuple(str(ev["litellm_call_id"]) for ev in events if ev.get("litellm_call_id") is not None)
        generic_responses.put((status, call_ids))
        return Reply(status=status)

    with (
        wire_server(handle_generic) as generic_sink,
        wire_server(lambda _req: Reply()) as probe_sink,
        gateway_from_environment() as shared,
    ):
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["litellm_settings"].update(
            {
                "callbacks": ["generic_api", "integration._support.recovered_errors_probe.probe"],
                "DEFAULT_FLUSH_INTERVAL_SECONDS": 1,
                "log_raw_request_response": True,
            }
        )
        config_path: Final = directory / "recovered-400.yaml"
        config_path.write_text(yaml.safe_dump(config))
        with owned_proxy_process(
            shared,
            directory,
            {
                "GENERIC_LOGGER_ENDPOINT": generic_sink.url,
                "RECOVERED_ERRORS_PROBE_URL": probe_sink.url,
                "LITELLM_DISABLE_NO_REDIS_WARNING": "true",
            },
            config=config_path,
            workers=2,
        ) as owned:
            yield _AuditRig(
                owned=owned,
                collector=_SinkCollector(generic_sink, probe_sink),
                generic_status=generic_status,
                generic_responses=generic_responses,
            )


def _spend_rows(call_id: str) -> list[dict[str, JsonValue]]:
    return eventually(
        lambda: read_rows('SELECT request_id, status FROM "LiteLLM_SpendLogs" WHERE request_id=%s', (call_id,)),
        lambda rows: len(rows) == 1,
        seconds=45,
    )


def _assert_warning_logged(log_path: Path, *, offset: int, trigger: str, attempt: int = 1) -> None:
    expected_status: Final = "status=400"
    expected_trigger: Final = f"trigger={trigger}"
    expected_attempt: Final = f"attempt={attempt}"

    def has_matching_line() -> bool:
        delta: Final = log_path.read_text(errors="replace")[offset:]
        return any(
            expected_status in line and expected_trigger in line and expected_attempt in line
            for line in delta.splitlines()
        )

    eventually(has_matching_line, lambda found: found, seconds=10)


def _assert_recovered_entries(
    raw: JsonValue, expected: tuple[tuple[int, int, str], ...]
) -> tuple[dict[str, JsonValue], ...]:
    assert isinstance(raw, list), f"expected recovered_provider_errors list, got {raw!r}"
    entries: Final = _JSON_OBJECTS.validate_python(raw)
    actual: Final[list[tuple[int, int, str]]] = []  # mutable-ok: validate entry field types before comparison
    for entry in entries:
        attempt: Final = entry["attempt"]
        status_code: Final = entry["status_code"]
        assert isinstance(attempt, int) and isinstance(status_code, int), entry
        actual.append((attempt, status_code, str(entry["trigger"])))
    assert tuple(actual) == expected, entries
    return entries


def _chat_thinking_history(marker: str) -> list[dict[str, JsonValue]]:
    return [
        {"role": "user", "content": f"Check {marker}"},
        {
            "role": "assistant",
            "content": [
                {"type": "redacted_thinking", "data": f"{_ENCRYPTED_PREFIX}{_ENCRYPTED_BLOB}"},
                {"type": "tool_use", "id": "toolu_check_1", "name": "lookup", "input": {"q": marker}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_check_1", "content": "done"}],
        },
    ]


def _thinking_history(marker: str) -> list[dict[str, JsonValue]]:
    return [
        {"role": "user", "content": f"Check {marker}"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Plan.", "signature": f"{_ENCRYPTED_PREFIX}{_ENCRYPTED_BLOB}"},
                {"type": "text", "text": "Inspecting."},
            ],
        },
        {"role": "user", "content": f"Continue {marker}"},
    ]


def _web_search_tools() -> list[dict[str, JsonValue]]:
    return [{"type": "web_search_20250305", "name": "web_search", "allowed_domains": ["example.com"]}]


def _invalid_tool_history(marker: str, tool_ids: tuple[str, ...] = ("call.bad:1",)) -> list[dict[str, JsonValue]]:
    return [
        {"role": "user", "content": f"Run tool {marker}"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": tool_id, "name": "lookup", "input": {"q": marker}} for tool_id in tool_ids
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": tool_id, "content": f"ok-{marker}"} for tool_id in tool_ids
            ],
        },
    ]


def test_h1_messages_responses_web_search_filters_drop_non_stream_httpx(reporting_rig: _AuditRig) -> None:
    marker: Final = f"h1-ws-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_web_search_filters(body):
            return Reply(status=400, body=_WEB_SEARCH_REFUSAL_BODY)
        return Reply(body=_responses_ok(marker, f"ok-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        log_offset: Final = len(reporting_rig.log_path.read_text(errors="replace"))
        response: Final = reporting_rig.gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 64,
                "tools": _web_search_tools(),
                "messages": [{"role": "user", "content": f"Search {marker}"}],
            },
        )
        assert response.status_code == 200, response.text
        assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
        call_id: Final = response.headers["x-litellm-call-id"]
        assert _JSON_OBJECT.validate_json(response.content)["content"] == [{"type": "text", "text": f"ok-{marker}"}]

        posted: Final = tuple(req for req in upstream.drain() if req.method == "POST")
        assert len(posted) == 2, posted
        first_body: Final = _JSON_OBJECT.validate_json(posted[0].body)
        second_body: Final = _JSON_OBJECT.validate_json(posted[1].body)
        assert _has_web_search_filters(first_body), first_body
        assert not _has_web_search_filters(second_body), second_body

        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(
            generic_event.get("recovered_provider_errors"), ((1, 400, "web_search_filters_drop"),)
        )

        probe_event: Final = reporting_rig.collector.wait_probe(call_id)
        _assert_recovered_entries(probe_event.get("recovered_provider_errors"), ((1, 400, "web_search_filters_drop"),))
        retried: Final = object_value(probe_event["retried_request_body"])
        assert not _has_web_search_filters(retried), retried
        preserved: Final = object_value(probe_event["raw_request_body"])
        assert _has_web_search_filters(preserved), preserved

        rows: Final = _spend_rows(str(generic_event["id"]))
        assert rows[0]["status"] == "success", rows
        _assert_warning_logged(reporting_rig.log_path, offset=log_offset, trigger="web_search_filters_drop", attempt=1)


def test_h2_messages_responses_web_search_filters_drop_stream_anthropic_sync_sdk(reporting_rig: _AuditRig) -> None:
    marker: Final = f"h2-ws-stream-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_web_search_filters(body):
            return Reply(status=400, body=_WEB_SEARCH_REFUSAL_BODY)
        return stream_reply(responses_stream(marker, _RESPONSES_MODEL, f"stream-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        client: Final = anthropic.Anthropic(
            base_url=str(reporting_rig.gateway.client.base_url), api_key=reporting_rig.gateway.key
        )
        with client.messages.with_streaming_response.create(
            model=model,
            max_tokens=64,
            stream=True,
            tools=cast(list[ToolUnionParam], _web_search_tools()),
            messages=[{"role": "user", "content": f"Search stream {marker}"}],
        ) as stream_response:
            assert stream_response.status_code == 200
            assert stream_response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(
                stream_response.headers
            )
            call_id: Final = stream_response.headers["x-litellm-call-id"]
            raw_sse: Final = stream_response.read().decode()

        events: Final = parse_sse(raw_sse)
        assert event_types(events)[-1] == "message_stop", events
        assert delta_text(events) == f"stream-{marker}", events
        posted: Final = tuple(req for req in upstream.drain() if req.method == "POST")
        assert len(posted) == 2
        assert _has_web_search_filters(_JSON_OBJECT.validate_json(posted[0].body))
        assert not _has_web_search_filters(_JSON_OBJECT.validate_json(posted[1].body))

        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(
            generic_event.get("recovered_provider_errors"), ((1, 400, "web_search_filters_drop"),)
        )
        assert _spend_rows(str(generic_event["id"]))[0]["status"] == "success"


@pytest.mark.asyncio
async def test_h3_messages_responses_reasoning_summary_drop_non_stream_anthropic_async_sdk(
    reporting_rig: _AuditRig,
) -> None:
    marker: Final = f"h3-rs-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_reasoning_summary(body):
            return Reply(status=400, body=_REASONING_SUMMARY_REFUSAL_BODY)
        return Reply(body=_responses_ok(marker, f"reason-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        log_offset: Final = len(reporting_rig.log_path.read_text(errors="replace"))
        async with anthropic.AsyncAnthropic(
            base_url=str(reporting_rig.gateway.client.base_url), api_key=reporting_rig.gateway.key
        ) as client:
            raw: Final = await client.messages.with_raw_response.create(
                model=model,
                max_tokens=2048,
                extra_body={"thinking": {"type": "enabled", "budget_tokens": 1024, "display": "summarized"}},
                messages=[{"role": "user", "content": f"Think {marker}"}],
            )
            assert raw.status_code == 200
            assert raw.headers.get("x-litellm-recovered-provider-errors") == "1", dict(raw.headers)
            call_id: Final = raw.headers["x-litellm-call-id"]
            parsed: Final = raw.parse()
            assert any(block.type == "text" and block.text == f"reason-{marker}" for block in parsed.content)

        posted: Final = tuple(req for req in upstream.drain() if req.method == "POST")
        assert len(posted) == 2
        assert _has_reasoning_summary(_JSON_OBJECT.validate_json(posted[0].body))
        assert not _has_reasoning_summary(_JSON_OBJECT.validate_json(posted[1].body))

        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(generic_event.get("recovered_provider_errors"), ((1, 400, "reasoning_summary_drop"),))
        probe_event: Final = reporting_rig.collector.wait_probe(call_id)
        assert not _has_reasoning_summary(object_value(probe_event["retried_request_body"]))
        assert _has_reasoning_summary(object_value(probe_event["raw_request_body"]))
        _assert_warning_logged(reporting_rig.log_path, offset=log_offset, trigger="reasoning_summary_drop", attempt=1)


def test_h4_messages_responses_reasoning_summary_drop_stream_httpx(reporting_rig: _AuditRig) -> None:
    marker: Final = f"h4-rs-stream-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_reasoning_summary(body):
            return Reply(status=400, body=_REASONING_SUMMARY_REFUSAL_BODY)
        return stream_reply(responses_stream(marker, _RESPONSES_MODEL, f"rs-stream-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        response: Final = reporting_rig.gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 2048,
                "stream": True,
                "thinking": {"type": "enabled", "budget_tokens": 1024, "display": "summarized"},
                "messages": [{"role": "user", "content": f"Think stream {marker}"}],
            },
        )
        assert response.status_code == 200, response.text
        assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
        call_id: Final = response.headers["x-litellm-call-id"]
        events: Final = parse_sse(response.text)
        assert event_types(events)[-1] == "message_stop", events
        assert delta_text(events) == f"rs-stream-{marker}", events

        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(generic_event.get("recovered_provider_errors"), ((1, 400, "reasoning_summary_drop"),))
        assert _spend_rows(str(generic_event["id"]))[0]["status"] == "success"


def test_h5_messages_responses_rejected_encrypted_reasoning_non_stream_anthropic_sync_sdk(
    reporting_rig: _AuditRig,
) -> None:
    marker: Final = f"h5-enc-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_responses_encrypted_reasoning(body):
            return Reply(status=400, body=_ENCRYPTED_REASONING_REFUSAL_BODY)
        return Reply(body=_responses_ok(marker, f"enc-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY)
        client: Final = anthropic.Anthropic(
            base_url=str(reporting_rig.gateway.client.base_url), api_key=reporting_rig.gateway.key
        )
        raw: Final = client.messages.with_raw_response.create(
            model=model,
            max_tokens=2048,
            thinking={"type": "enabled", "budget_tokens": 1024},
            messages=cast(list[MessageParam], _thinking_history(marker)),
        )
        assert raw.status_code == 200
        assert raw.headers.get("x-litellm-recovered-provider-errors") == "1", dict(raw.headers)
        call_id: Final = raw.headers["x-litellm-call-id"]
        assert any(block.type == "text" and block.text == f"enc-{marker}" for block in raw.parse().content)

        posted: Final = tuple(req for req in upstream.drain() if req.method == "POST")
        assert len(posted) == 2
        assert _has_responses_encrypted_reasoning(_JSON_OBJECT.validate_json(posted[0].body))
        assert not _has_responses_encrypted_reasoning(_JSON_OBJECT.validate_json(posted[1].body))

        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(
            generic_event.get("recovered_provider_errors"), ((1, 400, "rejected_encrypted_reasoning_strip"),)
        )
        probe_event: Final = reporting_rig.collector.wait_probe(call_id)
        assert _has_responses_encrypted_reasoning(object_value(probe_event["raw_request_body"]))
        assert not _has_responses_encrypted_reasoning(object_value(probe_event["retried_request_body"]))


@pytest.mark.asyncio
async def test_h6_messages_responses_rejected_encrypted_reasoning_stream_anthropic_async_sdk(
    reporting_rig: _AuditRig,
) -> None:
    marker: Final = f"h6-enc-stream-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_responses_encrypted_reasoning(body):
            return Reply(status=400, body=_ENCRYPTED_REASONING_REFUSAL_BODY)
        return stream_reply(responses_stream(marker, _RESPONSES_MODEL, f"enc-stream-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY)
        async with anthropic.AsyncAnthropic(
            base_url=str(reporting_rig.gateway.client.base_url), api_key=reporting_rig.gateway.key
        ) as client:
            async with client.messages.with_streaming_response.create(
                model=model,
                max_tokens=2048,
                stream=True,
                thinking={"type": "enabled", "budget_tokens": 1024},
                messages=cast(list[MessageParam], _thinking_history(marker)),
            ) as stream_response:
                assert stream_response.status_code == 200
                assert stream_response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(
                    stream_response.headers
                )
                call_id: Final = stream_response.headers["x-litellm-call-id"]
                raw_sse: Final = (await stream_response.read()).decode()

        events: Final = parse_sse(raw_sse)
        assert event_types(events)[-1] == "message_stop", events
        assert delta_text(events) == f"enc-stream-{marker}", events
        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(
            generic_event.get("recovered_provider_errors"), ((1, 400, "rejected_encrypted_reasoning_strip"),)
        )
        assert _spend_rows(str(generic_event["id"]))[0]["status"] == "success"


def test_h7_messages_chat_tool_use_id_rename_non_stream_httpx(reporting_rig: _AuditRig) -> None:
    marker: Final = f"h7-tool-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_invalid_tool_call_id(body):
            return Reply(status=400, body=_TOOL_USE_ID_REFUSAL_BODY)
        return Reply(body=_chat_ok(marker, f"tool-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(model=f"hosted_vllm/{_CHAT_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY)
        log_offset: Final = len(reporting_rig.log_path.read_text(errors="replace"))
        response: Final = reporting_rig.gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 64,
                "tools": [{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}],
                "messages": _invalid_tool_history(marker),
            },
        )
        assert response.status_code == 200, response.text
        assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
        call_id: Final = response.headers["x-litellm-call-id"]
        assert _JSON_OBJECT.validate_json(response.content)["content"] == [{"type": "text", "text": f"tool-{marker}"}]

        posted: Final = tuple(req for req in upstream.drain() if req.method == "POST")
        assert len(posted) == 2
        assert _has_invalid_tool_call_id(_JSON_OBJECT.validate_json(posted[0].body))
        assert not _has_invalid_tool_call_id(_JSON_OBJECT.validate_json(posted[1].body))

        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(generic_event.get("recovered_provider_errors"), ((1, 400, "tool_use_id_rename"),))
        probe_event: Final = reporting_rig.collector.wait_probe(call_id)
        assert not _has_invalid_tool_call_id(object_value(probe_event["retried_request_body"]))
        assert _has_invalid_tool_call_id(object_value(probe_event["raw_request_body"]))
        _assert_warning_logged(reporting_rig.log_path, offset=log_offset, trigger="tool_use_id_rename", attempt=1)
        assert _spend_rows(str(generic_event["id"]))[0]["status"] == "success"


def test_h8_messages_chat_tool_use_id_rename_stream_anthropic_sync_sdk(reporting_rig: _AuditRig) -> None:
    marker: Final = f"h8-tool-stream-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_invalid_tool_call_id(body):
            return Reply(status=400, body=_TOOL_USE_ID_REFUSAL_BODY)
        return stream_reply(chat_stream(marker, _CHAT_MODEL, f"tool-stream-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(model=f"hosted_vllm/{_CHAT_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY)
        client: Final = anthropic.Anthropic(
            base_url=str(reporting_rig.gateway.client.base_url), api_key=reporting_rig.gateway.key
        )
        with client.messages.with_streaming_response.create(
            model=model,
            max_tokens=64,
            stream=True,
            tools=[{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}],
            messages=cast(list[MessageParam], _invalid_tool_history(marker)),
        ) as stream_response:
            assert stream_response.status_code == 200
            assert stream_response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(
                stream_response.headers
            )
            call_id: Final = stream_response.headers["x-litellm-call-id"]
            raw_sse: Final = stream_response.read().decode()

        events: Final = parse_sse(raw_sse)
        assert event_types(events)[-1] == "message_stop", events
        assert delta_text(events) == f"tool-stream-{marker}", events
        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(generic_event.get("recovered_provider_errors"), ((1, 400, "tool_use_id_rename"),))
        assert _spend_rows(str(generic_event["id"]))[0]["status"] == "success"


@pytest.mark.asyncio
async def test_h9_messages_chat_rejected_encrypted_reasoning_non_stream_anthropic_async_sdk(
    reporting_rig: _AuditRig,
) -> None:
    marker: Final = f"h9-chat-enc-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_chat_encrypted_reasoning(body):
            return Reply(status=400, body=_ENCRYPTED_REASONING_REFUSAL_BODY)
        return Reply(body=_responses_ok(marker, f"chat-enc-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"azure/{_AZURE_CHAT_MODEL}",
            api_base=upstream.url,
            api_key=_PROVIDER_KEY,
            api_version="2025-04-01-preview",
        )
        async with anthropic.AsyncAnthropic(
            base_url=str(reporting_rig.gateway.client.base_url), api_key=reporting_rig.gateway.key
        ) as client:
            raw: Final = await client.messages.with_raw_response.create(
                model=model,
                max_tokens=64,
                tools=[{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}],
                messages=cast(list[MessageParam], _chat_thinking_history(marker)),
            )
            assert raw.status_code == 200
            assert raw.headers.get("x-litellm-recovered-provider-errors") == "1", dict(raw.headers)
            call_id: Final = raw.headers["x-litellm-call-id"]
            assert any(block.type == "text" and block.text == f"chat-enc-{marker}" for block in raw.parse().content)

        posted: Final = tuple(req for req in upstream.drain() if req.method == "POST")
        assert len(posted) == 2
        assert _has_chat_encrypted_reasoning(_JSON_OBJECT.validate_json(posted[0].body))
        assert not _has_chat_encrypted_reasoning(_JSON_OBJECT.validate_json(posted[1].body))

        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(
            generic_event.get("recovered_provider_errors"), ((1, 400, "rejected_encrypted_reasoning_strip"),)
        )
        probe_event: Final = reporting_rig.collector.wait_probe(call_id)
        assert _has_chat_encrypted_reasoning(object_value(probe_event["raw_request_body"]))
        assert not _has_chat_encrypted_reasoning(object_value(probe_event["retried_request_body"]))


def test_h10_messages_chat_rejected_encrypted_reasoning_stream_httpx(reporting_rig: _AuditRig) -> None:
    marker: Final = f"h10-chat-enc-stream-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_chat_encrypted_reasoning(body):
            return Reply(status=400, body=_ENCRYPTED_REASONING_REFUSAL_BODY)
        return stream_reply(responses_stream(marker, _AZURE_CHAT_MODEL, f"chat-enc-stream-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"azure/{_AZURE_CHAT_MODEL}",
            api_base=upstream.url,
            api_key=_PROVIDER_KEY,
            api_version="2025-04-01-preview",
        )
        response: Final = reporting_rig.gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 64,
                "stream": True,
                "tools": [{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}],
                "messages": _chat_thinking_history(marker),
            },
        )
        assert response.status_code == 200, response.text
        assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
        call_id: Final = response.headers["x-litellm-call-id"]
        events: Final = parse_sse(response.text)
        assert event_types(events)[-1] == "message_stop", events
        assert delta_text(events) == f"chat-enc-stream-{marker}", events
        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(
            generic_event.get("recovered_provider_errors"), ((1, 400, "rejected_encrypted_reasoning_strip"),)
        )
        assert _spend_rows(str(generic_event["id"]))[0]["status"] == "success"


def test_h11_responses_endpoint_rejected_encrypted_reasoning_non_stream_openai_sync_sdk(
    reporting_rig: _AuditRig,
) -> None:
    marker: Final = f"h11-resp-enc-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_responses_encrypted_reasoning(body):
            return Reply(status=400, body=_ENCRYPTED_REASONING_REFUSAL_BODY)
        return Reply(body=_responses_ok(marker, f"resp-enc-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY)
        client: Final = openai.OpenAI(
            base_url=f"{reporting_rig.gateway.client.base_url}/v1", api_key=reporting_rig.gateway.key
        )
        raw: Final = client.responses.with_raw_response.create(
            model=model,
            input=cast(
                ResponseInputParam,
                [
                    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": _ENCRYPTED_BLOB},
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": f"Hi {marker}"}]},
                ],
            ),
        )
        assert raw.status_code == 200
        assert raw.headers.get("x-litellm-recovered-provider-errors") == "1", dict(raw.headers)
        call_id: Final = raw.headers["x-litellm-call-id"]
        assert raw.parse().output_text == f"resp-enc-{marker}"

        posted: Final = tuple(req for req in upstream.drain() if req.method == "POST")
        assert len(posted) == 2
        assert _has_responses_encrypted_reasoning(_JSON_OBJECT.validate_json(posted[0].body))
        assert not _has_responses_encrypted_reasoning(_JSON_OBJECT.validate_json(posted[1].body))

        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(
            generic_event.get("recovered_provider_errors"), ((1, 400, "rejected_encrypted_reasoning_strip"),)
        )
        assert _spend_rows(str(generic_event["id"]))[0]["status"] == "success"


@pytest.mark.asyncio
async def test_h12_responses_endpoint_rejected_encrypted_reasoning_stream_openai_async_sdk(
    reporting_rig: _AuditRig,
) -> None:
    marker: Final = f"h12-resp-enc-stream-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_responses_encrypted_reasoning(body):
            return Reply(status=400, body=_ENCRYPTED_REASONING_REFUSAL_BODY)
        return stream_reply(responses_stream(marker, _RESPONSES_MODEL, f"resp-stream-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY)
        async with openai.AsyncOpenAI(
            base_url=f"{reporting_rig.gateway.client.base_url}/v1", api_key=reporting_rig.gateway.key
        ) as client:
            async with client.responses.with_streaming_response.create(
                model=model,
                stream=True,
                input=cast(
                    ResponseInputParam,
                    [
                        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": _ENCRYPTED_BLOB},
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": f"Hi {marker}"}],
                        },
                    ],
                ),
            ) as stream_response:
                assert stream_response.status_code == 200
                assert stream_response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(
                    stream_response.headers
                )
                call_id: Final = stream_response.headers["x-litellm-call-id"]
                body_text: Final = (await stream_response.read()).decode()

        assert f"resp-stream-{marker}" in body_text
        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(
            generic_event.get("recovered_provider_errors"), ((1, 400, "rejected_encrypted_reasoning_strip"),)
        )
        assert _spend_rows(str(generic_event["id"]))[0]["status"] == "success"


def test_h13_messages_responses_chained_two_step_recovery(reporting_rig: _AuditRig) -> None:
    marker: Final = f"h13-chain-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_reasoning_summary(body):
            return Reply(status=400, body=_REASONING_SUMMARY_REFUSAL_BODY)
        if _has_web_search_filters(body):
            return Reply(status=400, body=_WEB_SEARCH_REFUSAL_BODY)
        return Reply(body=_responses_ok(marker, f"chained-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        log_offset: Final = len(reporting_rig.log_path.read_text(errors="replace"))
        response: Final = reporting_rig.gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 2048,
                "thinking": {"type": "enabled", "budget_tokens": 1024, "display": "summarized"},
                "tools": _web_search_tools(),
                "messages": [{"role": "user", "content": f"Chain both drops {marker}"}],
            },
        )
        assert response.status_code == 200, response.text
        assert response.headers.get("x-litellm-recovered-provider-errors") == "2", dict(response.headers)
        call_id: Final = response.headers["x-litellm-call-id"]

        posted: Final = tuple(req for req in upstream.drain() if req.method == "POST")
        assert len(posted) == 3

        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(
            generic_event.get("recovered_provider_errors"),
            ((1, 400, "reasoning_summary_drop"), (2, 400, "web_search_filters_drop")),
        )
        probe_event: Final = reporting_rig.collector.wait_probe(call_id)
        preserved: Final = object_value(probe_event["raw_request_body"])
        assert _has_reasoning_summary(preserved) and _has_web_search_filters(preserved)
        retried: Final = object_value(probe_event["retried_request_body"])
        assert not _has_reasoning_summary(retried) and not _has_web_search_filters(retried)
        _assert_warning_logged(reporting_rig.log_path, offset=log_offset, trigger="web_search_filters_drop", attempt=2)


@pytest.mark.parametrize(
    ("endpoint", "provider_model", "reply_factory", "body_factory"),
    (
        (
            "/v1/messages",
            f"openai/{_RESPONSES_MODEL}",
            lambda m: _responses_ok(m, f"ctrl-{m}"),
            lambda model, m: {"model": model, "max_tokens": 32, "messages": [{"role": "user", "content": m}]},
        ),
        (
            "/v1/messages",
            f"hosted_vllm/{_CHAT_MODEL}",
            lambda m: _chat_ok(m, f"ctrl-{m}"),
            lambda model, m: {"model": model, "max_tokens": 32, "messages": [{"role": "user", "content": m}]},
        ),
        (
            "/v1/responses",
            f"openai/{_RESPONSES_MODEL}",
            lambda m: _responses_ok(m, f"ctrl-{m}"),
            lambda model, m: {"model": model, "input": m},
        ),
        (
            "/v1/chat/completions",
            f"hosted_vllm/{_CHAT_MODEL}",
            lambda m: _chat_ok(m, f"ctrl-{m}"),
            lambda model, m: {"model": model, "messages": [{"role": "user", "content": m}]},
        ),
    ),
    ids=("c1-messages-responses", "c2-messages-chat", "c3-responses", "c4-chat-completions"),
)
def test_control_clean_200_omits_recovered_error_header_and_callback_field(
    reporting_rig: _AuditRig,
    endpoint: str,
    provider_model: str,
    reply_factory: Callable[[str], bytes],
    body_factory: Callable[[str, str], dict[str, JsonValue]],
) -> None:
    marker: Final = f"ctrl-{uuid.uuid4().hex}"
    with (
        wire_server(answering_model_discovery(lambda _req: Reply(body=reply_factory(marker)))) as upstream,
        reporting_rig.gateway.scenario() as scenario,
    ):
        model: Final = scenario.model(model=provider_model, api_base=upstream.url, api_key=_PROVIDER_KEY)
        response: Final = reporting_rig.gateway.request("POST", endpoint, body_factory(model, marker))
        assert response.status_code == 200, response.text
        assert "x-litellm-recovered-provider-errors" not in response.headers, dict(response.headers)
        call_id: Final = response.headers["x-litellm-call-id"]
        assert len(tuple(req for req in upstream.drain() if req.method == "POST")) == 1
        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        assert generic_event.get("recovered_provider_errors") is None, generic_event


def test_s1_drop_params_false_does_not_recover_refused_web_search_filters(reporting_rig: _AuditRig) -> None:
    marker: Final = f"s1-nodrop-{uuid.uuid4().hex}"
    with (
        wire_server(
            answering_model_discovery(lambda _req: Reply(status=400, body=_WEB_SEARCH_REFUSAL_BODY))
        ) as upstream,
        reporting_rig.gateway.scenario() as scenario,
    ):
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=False
        )
        response: Final = reporting_rig.gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 64,
                "tools": _web_search_tools(),
                "messages": [{"role": "user", "content": f"No drop {marker}"}],
            },
        )
        assert response.status_code == 400, response.text
        assert "x-litellm-recovered-provider-errors" not in response.headers, dict(response.headers)
        assert "filters" in response.text, response.text
        assert len(tuple(req for req in upstream.drain() if req.method == "POST")) == 1


def test_s2_unrecoverable_400_returns_400_without_retry_or_recovery_header(reporting_rig: _AuditRig) -> None:
    marker: Final = f"s2-unrec-{uuid.uuid4().hex}"
    body: Final = json.dumps(
        {"error": {"message": f"Unknown model or bad input {marker}", "type": "invalid_request_error"}}
    ).encode()
    with (
        wire_server(answering_model_discovery(lambda _req: Reply(status=400, body=body))) as upstream,
        reporting_rig.gateway.scenario() as scenario,
    ):
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        response: Final = reporting_rig.gateway.request(
            "POST",
            "/v1/messages",
            {"model": model, "max_tokens": 64, "messages": [{"role": "user", "content": marker}]},
        )
        assert response.status_code == 400, response.text
        assert "x-litellm-recovered-provider-errors" not in response.headers, dict(response.headers)
        assert marker in response.text, response.text
        assert len(tuple(req for req in upstream.drain() if req.method == "POST")) == 1


def test_s3_recoverable_400_followed_by_provider_401_propagates_error_to_caller(reporting_rig: _AuditRig) -> None:
    marker: Final = f"s3-401-{uuid.uuid4().hex}"
    auth_error: Final = json.dumps(
        {"error": {"message": f"Invalid provider key {marker}", "type": "authentication_error"}}
    ).encode()

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_web_search_filters(body):
            return Reply(status=400, body=_WEB_SEARCH_REFUSAL_BODY)
        return Reply(status=401, body=auth_error)

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        response: Final = reporting_rig.gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 64,
                "tools": _web_search_tools(),
                "messages": [{"role": "user", "content": marker}],
            },
        )
        assert response.status_code == 401, response.text
        assert marker in response.text, response.text
        assert len(tuple(req for req in upstream.drain() if req.method == "POST")) == 2


def test_s4_unauthenticated_messages_request_rejected_with_401_and_zero_upstream_calls(
    reporting_rig: _AuditRig,
) -> None:
    marker: Final = f"s4-unauth-{uuid.uuid4().hex}"
    with (
        wire_server(answering_model_discovery(lambda _req: Reply(body=_chat_ok(marker, "nope")))) as upstream,
        reporting_rig.gateway.scenario() as scenario,
    ):
        model: Final = scenario.model(model=f"hosted_vllm/{_CHAT_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY)
        with httpx.Client(base_url=str(reporting_rig.gateway.client.base_url), trust_env=False, timeout=15) as raw:
            response: Final = raw.post(
                "/v1/messages",
                json={"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": marker}]},
                headers={"x-api-key": "invalid-unauthenticated-key"},
            )
        assert response.status_code == 401, response.text
        assert len(tuple(req for req in upstream.drain() if req.method == "POST")) == 0


def test_s5_long_provider_error_message_is_truncated_and_redacted(reporting_rig: _AuditRig) -> None:
    marker: Final = f"s5-trunc-{uuid.uuid4().hex}"
    synthetic_token: Final = "api_key=" + "".join(("tok", "en", "_secret_", "9876543210"))
    long_message: Final = (
        "Parameter 'filters' not supported with model 'gpt-5.4-mini'. " + f"{synthetic_token} " + ("x" * 1500)
    )
    refusal: Final = json.dumps({"error": {"message": long_message, "type": "invalid_request_error"}}).encode()

    def respond(request: Request) -> Reply:
        if _has_web_search_filters(_JSON_OBJECT.validate_json(request.body)):
            return Reply(status=400, body=refusal)
        return Reply(body=_responses_ok(marker, f"trunc-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        response: Final = reporting_rig.gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 64,
                "tools": _web_search_tools(),
                "messages": [{"role": "user", "content": marker}],
            },
        )
        assert response.status_code == 200, response.text
        call_id: Final = response.headers["x-litellm-call-id"]
        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        entries: Final = _assert_recovered_entries(
            generic_event.get("recovered_provider_errors"), ((1, 400, "web_search_filters_drop"),)
        )
        error_msg: Final = str(entries[0]["error_message"])
        assert len(error_msg) <= 1000, len(error_msg)
        assert "token_secret_9876543210" not in error_msg, error_msg


@pytest.mark.parametrize("sink_code", (403, 404))
def test_s6_sink_403_404_does_not_break_caller_or_unrelated_key(reporting_rig: _AuditRig, sink_code: int) -> None:
    marker: Final = f"s6-sink-{sink_code}-{uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        if _has_web_search_filters(_JSON_OBJECT.validate_json(request.body)):
            return Reply(status=400, body=_WEB_SEARCH_REFUSAL_BODY)
        return Reply(body=_responses_ok(marker, f"alive-{marker}"))

    reporting_rig.generic_status[0] = sink_code
    try:
        with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
            model: Final = scenario.model(
                model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
            )
            key_a: Final = scenario.key(models=[model])
            key_b: Final = scenario.key(models=[model])
            r1: Final = reporting_rig.gateway.request(
                "POST",
                "/v1/messages",
                {
                    "model": model,
                    "max_tokens": 64,
                    "tools": _web_search_tools(),
                    "messages": [{"role": "user", "content": marker}],
                },
                key=key_a,
            )
            assert r1.status_code == 200, r1.text
            assert r1.headers.get("x-litellm-recovered-provider-errors") == "1", dict(r1.headers)
            r1_call_id: Final = r1.headers["x-litellm-call-id"]

            seen_responses: Final[list[tuple[int, tuple[str, ...]]]] = []  # mutable-ok: accumulate sink response codes

            def r1_rejected() -> bool:
                while not reporting_rig.generic_responses.empty():
                    seen_responses.append(reporting_rig.generic_responses.get_nowait())
                return any(code == sink_code and r1_call_id in ids for code, ids in seen_responses)

            eventually(r1_rejected, lambda rejected: rejected, seconds=20)

            r2: Final = reporting_rig.gateway.request(
                "POST",
                "/v1/messages",
                {"model": model, "max_tokens": 32, "messages": [{"role": "user", "content": f"healthy-{marker}"}]},
                key=key_b,
            )
            assert r2.status_code == 200, r2.text
            assert "x-litellm-recovered-provider-errors" not in r2.headers, dict(r2.headers)
    finally:
        reporting_rig.generic_status[0] = 200


def test_e1_repeated_identical_requests_report_isolated_attempt_one_events(reporting_rig: _AuditRig) -> None:
    marker: Final = f"e1-repeat-{uuid.uuid4().hex}"
    call_counter: Final[list[int]] = [0]  # mutable-ok: distinguish two identical requests' reply ids

    def respond(request: Request) -> Reply:
        if _has_web_search_filters(_JSON_OBJECT.validate_json(request.body)):
            return Reply(status=400, body=_WEB_SEARCH_REFUSAL_BODY)
        call_counter[0] += 1
        return Reply(body=_responses_ok(f"{marker}-{call_counter[0]}", f"repeat-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        payload: Final[dict[str, JsonValue]] = {
            "model": model,
            "max_tokens": 64,
            "cache": {"no-cache": True},
            "tools": _web_search_tools(),
            "messages": [{"role": "user", "content": marker}],
        }
        first: Final = reporting_rig.gateway.request("POST", "/v1/messages", payload)
        second: Final = reporting_rig.gateway.request("POST", "/v1/messages", payload)
        assert first.status_code == 200 and second.status_code == 200, (first.text, second.text)
        assert first.headers.get("x-litellm-recovered-provider-errors") == "1"
        assert second.headers.get("x-litellm-recovered-provider-errors") == "1"
        id1: Final = first.headers["x-litellm-call-id"]
        id2: Final = second.headers["x-litellm-call-id"]
        assert id1 != id2
        _assert_recovered_entries(
            reporting_rig.collector.wait_generic(id1).get("recovered_provider_errors"),
            ((1, 400, "web_search_filters_drop"),),
        )
        _assert_recovered_entries(
            reporting_rig.collector.wait_generic(id2).get("recovered_provider_errors"),
            ((1, 400, "web_search_filters_drop"),),
        )


def test_e3_multi_tool_use_blocks_rename_all_invalid_ids_on_recovery(reporting_rig: _AuditRig) -> None:
    marker: Final = f"e3-multitool-{uuid.uuid4().hex}"
    bad_ids: Final = ("call.bad:1", "toolu/bad.2")

    def respond(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if _has_invalid_tool_call_id(body):
            return Reply(status=400, body=_TOOL_USE_ID_REFUSAL_BODY)
        return Reply(body=_chat_ok(marker, f"multi-{marker}"))

    with wire_server(answering_model_discovery(respond)) as upstream, reporting_rig.gateway.scenario() as scenario:
        model: Final = scenario.model(model=f"hosted_vllm/{_CHAT_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY)
        response: Final = reporting_rig.gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 64,
                "tools": [{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}],
                "messages": _invalid_tool_history(marker, bad_ids),
            },
        )
        assert response.status_code == 200, response.text
        assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
        call_id: Final = response.headers["x-litellm-call-id"]

        posted: Final = tuple(req for req in upstream.drain() if req.method == "POST")
        assert len(posted) == 2
        retry_wire: Final = _JSON_OBJECT.validate_json(posted[1].body)
        assert not _has_invalid_tool_call_id(retry_wire), retry_wire
        retry_messages: Final = _JSON_OBJECTS.validate_python(retry_wire["messages"])
        assistant_messages: Final = tuple(msg for msg in retry_messages if msg.get("role") == "assistant")
        assert len(assistant_messages) == 1, retry_messages
        tool_calls: Final = _JSON_OBJECTS.validate_python(assistant_messages[0]["tool_calls"])
        assert len(tool_calls) == len(bad_ids), tool_calls
        renamed_ids: Final = tuple(str(tc["id"]) for tc in tool_calls)
        assert len(set(renamed_ids)) == len(bad_ids), renamed_ids
        assert all(re.fullmatch(r"[A-Za-z0-9_-]+", rid) and rid not in bad_ids for rid in renamed_ids), renamed_ids
        tool_messages: Final = tuple(msg for msg in retry_messages if msg.get("role") == "tool")
        assert tuple(str(msg["tool_call_id"]) for msg in tool_messages) == renamed_ids, (
            renamed_ids,
            tool_messages,
        )

        generic_event: Final = reporting_rig.collector.wait_generic(call_id)
        _assert_recovered_entries(generic_event.get("recovered_provider_errors"), ((1, 400, "tool_use_id_rename"),))
        probe_event: Final = reporting_rig.collector.wait_probe(call_id)
        assert _has_invalid_tool_call_id(object_value(probe_event["raw_request_body"]))
        assert not _has_invalid_tool_call_id(object_value(probe_event["retried_request_body"]))
