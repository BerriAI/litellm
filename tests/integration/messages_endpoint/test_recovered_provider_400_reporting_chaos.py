from __future__ import annotations

import json
import threading
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from integration._support.anthropic_sse import event_types, parse_sse, stream_reply
from integration._support.client import eventually, gateway_from_environment
from integration._support.database import read_rows
from integration._support.openai_wire import answering_model_discovery, chat_stream, responses_stream
from integration._support.ports import allocate_port
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = [pytest.mark.timeout(300), pytest.mark.shares_worker_state]

_RESPONSES_MODEL: Final = "gpt-5.4-mini"
_CHAT_MODEL: Final = "gpt-4o-mini"
_PROVIDER_KEY: Final = "<API_KEY>"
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
            "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
        }
    ).encode()


def _chat_ok(identity: str, text: str) -> bytes:
    return json.dumps(
        {
            "id": f"chatcmpl-{identity}",
            "object": "chat.completion",
            "created": 1789788253,
            "model": _CHAT_MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        }
    ).encode()


def _has_web_search_filters(body: dict[str, JsonValue]) -> bool:
    tools: Final = body.get("tools")
    return isinstance(tools, list) and any(
        isinstance(tool, dict) and tool.get("type") == "web_search" and "filters" in tool for tool in tools
    )


def _has_encrypted_reasoning(body: dict[str, JsonValue]) -> bool:
    items: Final = body.get("input")
    return isinstance(items, list) and any(
        isinstance(item, dict) and item.get("type") == "reasoning" and bool(item.get("encrypted_content"))
        for item in items
    )


def _has_invalid_tool_id(body: dict[str, JsonValue]) -> bool:
    messages: Final = body.get("messages")
    return isinstance(messages, list) and "call.bad:" in json.dumps(messages)


def _proxy_config(tmp_path: Path, *, name: str, turn_off_message_logging: bool = False) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    settings: Final = {
        "callbacks": ["generic_api", "integration._support.recovered_errors_probe.probe"],
        "DEFAULT_FLUSH_INTERVAL_SECONDS": 1,
    }
    if turn_off_message_logging:
        settings["turn_off_message_logging"] = True
    config["litellm_settings"].update(settings)
    path: Final = tmp_path / name
    path.write_text(yaml.safe_dump(config))
    return path


def _mixed_upstream(request: Request) -> Reply:
    body: Final = _JSON_OBJECT.validate_json(request.body)
    is_stream: Final = body.get("stream") is True
    identity: Final = uuid.uuid4().hex
    if request.target.endswith("/chat/completions"):
        if _has_invalid_tool_id(body):
            return Reply(status=400, body=_TOOL_USE_ID_REFUSAL_BODY)
        if is_stream:
            return stream_reply(chat_stream(identity, _CHAT_MODEL, f"ok-{identity}"))
        return Reply(body=_chat_ok(identity, f"ok-{identity}"))
    if _has_web_search_filters(body):
        return Reply(status=400, body=_WEB_SEARCH_REFUSAL_BODY)
    if _has_encrypted_reasoning(body):
        return Reply(status=400, body=_ENCRYPTED_REASONING_REFUSAL_BODY)
    if is_stream:
        return stream_reply(responses_stream(identity, _RESPONSES_MODEL, f"ok-{identity}"))
    return Reply(body=_responses_ok(identity, f"ok-{identity}"))


def test_e2_redaction_mode_redacts_recovered_error_message_and_request_bodies(tmp_path: Path) -> None:
    marker: Final = f"secret-prompt-{uuid.uuid4().hex}"
    config_path: Final = _proxy_config(tmp_path, name="redacted.yaml", turn_off_message_logging=True)
    with (
        wire_server(answering_model_discovery(_mixed_upstream)) as upstream,
        wire_server(lambda _req: Reply()) as generic_sink,
        wire_server(lambda _req: Reply()) as probe_sink,
        gateway_from_environment() as shared,
        owned_proxy_process(
            shared,
            tmp_path,
            {
                "GENERIC_LOGGER_ENDPOINT": generic_sink.url,
                "RECOVERED_ERRORS_PROBE_URL": probe_sink.url,
                "LITELLM_DISABLE_NO_REDIS_WARNING": "true",
            },
            config=config_path,
            workers=2,
        ) as owned,
        owned.gateway.scenario() as scenario,
    ):
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        response: Final = owned.gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 64,
                "tools": [{"type": "web_search_20250305", "name": "web_search", "allowed_domains": ["example.com"]}],
                "messages": [{"role": "user", "content": marker}],
            },
        )
        assert response.status_code == 200, response.text
        assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
        call_id: Final = response.headers["x-litellm-call-id"]

        generic_batches: Final[list[dict[str, JsonValue]]] = []  # mutable-ok: accumulate drained batches

        def matched_generic() -> tuple[dict[str, JsonValue], ...]:
            for req in generic_sink.drain():
                generic_batches.extend(_JSON_OBJECTS.validate_json(req.body))
            return tuple(ev for ev in generic_batches if ev.get("litellm_call_id") == call_id)

        event: Final = eventually(matched_generic, lambda rows: len(rows) >= 1, seconds=20)[0]
        assert marker not in json.dumps(event), event
        recovered: Final = event.get("recovered_provider_errors")
        assert isinstance(recovered, list) and len(recovered) == 1, event
        entry: Final = _JSON_OBJECT.validate_python(recovered[0])
        assert entry["trigger"] == "web_search_filters_drop", entry
        assert entry["error_message"] == "redacted-by-litellm", entry


def test_k1_sink_outage_mid_mixed_burst_preserves_caller_200s_and_recovers_after_restart(tmp_path: Path) -> None:
    sink_port: Final = allocate_port()
    config_path: Final = _proxy_config(tmp_path, name="chaos-outage.yaml")

    with (
        wire_server(answering_model_discovery(_mixed_upstream)) as upstream,
        wire_server(lambda _req: Reply()) as probe_sink,
        gateway_from_environment() as shared,
        owned_proxy_process(
            shared,
            tmp_path,
            {
                "GENERIC_LOGGER_ENDPOINT": f"http://127.0.0.1:{sink_port}",
                "RECOVERED_ERRORS_PROBE_URL": probe_sink.url,
                "LITELLM_DISABLE_NO_REDIS_WARNING": "true",
            },
            config=config_path,
            workers=2,
        ) as owned,
        owned.gateway.scenario() as scenario,
    ):
        responses_model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        chat_model: Final = scenario.model(
            model=f"hosted_vllm/{_CHAT_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY
        )
        base_url: Final = str(owned.gateway.client.base_url)
        master_key: Final = owned.gateway.key

        def send_one(index: int) -> str:
            kind: Final = index % 4
            with httpx.Client(base_url=base_url, timeout=30, trust_env=False) as client:
                headers: Final = {"Authorization": f"Bearer {master_key}"}
                if kind == 0:
                    resp = client.post(
                        "/v1/messages",
                        headers=headers,
                        json={
                            "model": responses_model,
                            "max_tokens": 32,
                            "tools": [
                                {
                                    "type": "web_search_20250305",
                                    "name": "web_search",
                                    "allowed_domains": ["example.com"],
                                }
                            ],
                            "messages": [{"role": "user", "content": f"burst-{index}"}],
                        },
                    )
                elif kind == 1:
                    resp = client.post(
                        "/v1/messages",
                        headers=headers,
                        json={
                            "model": responses_model,
                            "max_tokens": 32,
                            "stream": True,
                            "tools": [
                                {
                                    "type": "web_search_20250305",
                                    "name": "web_search",
                                    "allowed_domains": ["example.com"],
                                }
                            ],
                            "messages": [{"role": "user", "content": f"burst-stream-{index}"}],
                        },
                    )
                    assert event_types(parse_sse(resp.text))[-1] == "message_stop", resp.text
                elif kind == 2:
                    resp = client.post(
                        "/v1/messages",
                        headers=headers,
                        json={
                            "model": chat_model,
                            "max_tokens": 32,
                            "tools": [{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}],
                            "messages": [
                                {"role": "user", "content": f"burst-chat-{index}"},
                                {
                                    "role": "assistant",
                                    "content": [
                                        {"type": "tool_use", "id": "call.bad:1", "name": "lookup", "input": {}}
                                    ],
                                },
                                {
                                    "role": "user",
                                    "content": [{"type": "tool_result", "tool_use_id": "call.bad:1", "content": "ok"}],
                                },
                            ],
                        },
                    )
                else:
                    resp = client.post(
                        "/v1/responses",
                        headers=headers,
                        json={
                            "model": responses_model,
                            "input": [
                                {
                                    "type": "reasoning",
                                    "id": "rs_1",
                                    "summary": [],
                                    "encrypted_content": _ENCRYPTED_BLOB,
                                },
                                {
                                    "type": "message",
                                    "role": "user",
                                    "content": [{"type": "input_text", "text": f"burst-resp-{index}"}],
                                },
                            ],
                        },
                    )
            assert resp.status_code == 200, (index, resp.text)
            assert resp.headers.get("x-litellm-recovered-provider-errors") == "1", (index, dict(resp.headers))
            return resp.headers["x-litellm-call-id"]

        with ThreadPoolExecutor(max_workers=6) as pool:
            burst_ids: Final = tuple(pool.map(send_one, range(24)))
        assert len(set(burst_ids)) == 24

        probe_events: Final[list[dict[str, JsonValue]]] = []  # mutable-ok: accumulate drained probe events

        def burst_response_ids() -> dict[str, str]:
            for req in probe_sink.drain():
                probe_events.append(_JSON_OBJECT.validate_json(req.body))
            return {
                str(ev["litellm_call_id"]): str(ev["standard_logging_id"])
                for ev in probe_events
                if ev.get("litellm_call_id") in burst_ids and ev.get("standard_logging_id")
            }

        id_map: Final = eventually(burst_response_ids, lambda seen: len(seen) == 24, seconds=25)
        response_ids: Final = tuple(id_map.values())

        def spend_counts() -> dict[str, int]:
            rows: Final = read_rows(
                'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id = ANY(%s)',
                (list(response_ids),),
            )
            return dict(Counter(str(row["request_id"]) for row in rows))

        counts: Final = eventually(
            spend_counts, lambda seen: len(seen) == 24 and all(v == 1 for v in seen.values()), seconds=45
        )
        assert len(counts) == 24

        with wire_server(lambda _req: Reply(), port=sink_port) as recovered_sink:
            post_id: Final = send_one(100)
            received: Final[list[dict[str, JsonValue]]] = []  # mutable-ok: accumulate drained batches

            def post_arrived() -> tuple[dict[str, JsonValue], ...]:
                for req in recovered_sink.drain():
                    received.extend(_JSON_OBJECTS.validate_json(req.body))
                return tuple(ev for ev in received if ev.get("litellm_call_id") == post_id)

            delivered: Final = eventually(post_arrived, lambda rows: len(rows) == 1, seconds=20)
            recovered_list: Final = delivered[0].get("recovered_provider_errors")
            assert isinstance(recovered_list, list) and len(recovered_list) == 1, delivered[0]


def test_k2_slow_sink_does_not_deadlock_or_duplicate_recovered_error_events(tmp_path: Path) -> None:
    gate: Final = threading.Event()
    first_hit: Final = threading.Event()
    config_path: Final = _proxy_config(tmp_path, name="chaos-slow-sink.yaml")

    def slow_sink(_request: Request) -> Reply:
        if not first_hit.is_set():
            first_hit.set()
            return Reply(gate_before_first=gate)
        return Reply()

    with (
        wire_server(answering_model_discovery(_mixed_upstream)) as upstream,
        wire_server(slow_sink) as generic_sink,
        wire_server(lambda _req: Reply()) as probe_sink,
        gateway_from_environment() as shared,
        owned_proxy_process(
            shared,
            tmp_path,
            {
                "GENERIC_LOGGER_ENDPOINT": generic_sink.url,
                "RECOVERED_ERRORS_PROBE_URL": probe_sink.url,
                "LITELLM_DISABLE_NO_REDIS_WARNING": "true",
            },
            config=config_path,
            workers=2,
        ) as owned,
        owned.gateway.scenario() as scenario,
    ):
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        base_url: Final = str(owned.gateway.client.base_url)
        master_key: Final = owned.gateway.key

        def call_one(index: int) -> str:
            with httpx.Client(base_url=base_url, timeout=30, trust_env=False) as client:
                resp: Final = client.post(
                    "/v1/messages",
                    headers={"Authorization": f"Bearer {master_key}"},
                    json={
                        "model": model,
                        "max_tokens": 32,
                        "tools": [
                            {"type": "web_search_20250305", "name": "web_search", "allowed_domains": ["example.com"]}
                        ],
                        "messages": [{"role": "user", "content": f"slow-sink-{index}"}],
                    },
                )
            assert resp.status_code == 200, resp.text
            assert resp.headers.get("x-litellm-recovered-provider-errors") == "1", dict(resp.headers)
            return resp.headers["x-litellm-call-id"]

        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                call_ids: Final = tuple(pool.map(call_one, range(12)))
            assert eventually(first_hit.is_set, lambda flag: flag, seconds=15)
        finally:
            gate.set()

        events: Final[list[dict[str, JsonValue]]] = []  # mutable-ok: accumulate drained batches

        def counts_by_id() -> dict[str, int]:
            for req in generic_sink.drain():
                events.extend(_JSON_OBJECTS.validate_json(req.body))
            return dict(Counter(str(ev["litellm_call_id"]) for ev in events if ev.get("litellm_call_id") in call_ids))

        landed: Final = eventually(counts_by_id, lambda seen: len(seen) == 12, seconds=25)
        assert all(count == 1 for count in landed.values()), landed


def test_k3_killing_one_of_two_workers_mid_burst_keeps_serving_recovered_400s(tmp_path: Path) -> None:
    config_path: Final = _proxy_config(tmp_path, name="chaos-worker-kill.yaml")
    with (
        wire_server(answering_model_discovery(_mixed_upstream)) as upstream,
        wire_server(lambda _req: Reply()) as generic_sink,
        wire_server(lambda _req: Reply()) as probe_sink,
        gateway_from_environment() as shared,
        owned_proxy_process(
            shared,
            tmp_path,
            {
                "GENERIC_LOGGER_ENDPOINT": generic_sink.url,
                "RECOVERED_ERRORS_PROBE_URL": probe_sink.url,
                "LITELLM_DISABLE_NO_REDIS_WARNING": "true",
            },
            config=config_path,
            workers=2,
        ) as owned,
        owned.gateway.scenario() as scenario,
    ):
        model: Final = scenario.model(
            model=f"openai/{_RESPONSES_MODEL}", api_base=upstream.url, api_key=_PROVIDER_KEY, drop_params=True
        )
        workers: Final = eventually(owned.worker_pids, lambda found: len(found) == 2, seconds=30)
        base_url: Final = str(owned.gateway.client.base_url)
        master_key: Final = owned.gateway.key

        def fresh_call(index: int) -> tuple[int, str | None, str | None]:
            with httpx.Client(base_url=base_url, timeout=30, trust_env=False) as client:
                try:
                    resp: Final = client.post(
                        "/v1/messages",
                        headers={"Authorization": f"Bearer {master_key}"},
                        json={
                            "model": model,
                            "max_tokens": 32,
                            "tools": [
                                {
                                    "type": "web_search_20250305",
                                    "name": "web_search",
                                    "allowed_domains": ["example.com"],
                                }
                            ],
                            "messages": [{"role": "user", "content": f"kill-burst-{index}"}],
                        },
                    )
                except httpx.HTTPError:
                    return 0, None, None
            return (
                resp.status_code,
                resp.headers.get("x-litellm-recovered-provider-errors"),
                resp.headers.get("x-litellm-call-id"),
            )

        with owned.replacing_worker(min(workers)) as kill:

            def one(index: int) -> tuple[int, str | None, str | None]:
                if index == 8:
                    kill()
                return fresh_call(index)

            with ThreadPoolExecutor(max_workers=6) as pool:
                results: Final = tuple(pool.map(one, range(24)))

        succeeded: Final = tuple(item for item in results if item[0] == 200)
        assert len(succeeded) >= 18, results
        assert all(header == "1" for _, header, _ in succeeded), succeeded

        status, header, call_id = fresh_call(999)
        assert status == 200 and header == "1" and call_id is not None

        collected: Final[list[dict[str, JsonValue]]] = []  # mutable-ok: accumulate drained batches

        def arrived() -> tuple[dict[str, JsonValue], ...]:
            for req in generic_sink.drain():
                collected.extend(_JSON_OBJECTS.validate_json(req.body))
            return tuple(ev for ev in collected if ev.get("litellm_call_id") == call_id)

        delivered: Final = eventually(arrived, lambda rows: len(rows) == 1, seconds=20)
        recovered: Final = delivered[0].get("recovered_provider_errors")
        assert isinstance(recovered, list) and len(recovered) == 1, delivered[0]
