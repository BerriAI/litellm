import base64
import json
import re
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypeAlias
from urllib.parse import urlsplit

import anthropic
import httpx2 as httpx
import openai
import psutil
import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import read_rows
from integration._support.process import OwnedProxy, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

from litellm.litellm_core_utils.prompt_templates.factory import get_dummy_thought_signature
from litellm.utils import get_prompt_cache_min_tokens

pytestmark: Final = pytest.mark.shares_worker_state

_BACKEND: Final = "gemini-2.5-flash"
_API_KEY: Final = "<API_KEY>"
_STARTED_WORKER: Final = re.compile(r"Started server process \[(\d+)\]")
_PROJECT: Final = "scripted-project"
_LOCATION: Final = "us-central1"
_MODEL_PATH: Final = f"/v1/projects/{_PROJECT}/locations/{_LOCATION}/publishers/google/models/{_BACKEND}"
_FOREIGN_SIGNATURE: Final = base64.b64encode(b"foreign-minted-thought-signature").decode()
_FOREIGN_TEXT_SIGNATURE: Final = base64.b64encode(b"foreign-minted-text-signature").decode()
_PLACEHOLDER: Final = get_dummy_thought_signature()
_USAGE: Final = {"promptTokenCount": 20, "candidatesTokenCount": 5, "totalTokenCount": 25}
_CACHE_BUST: Final[Mapping[str, JsonValue]] = {"cache": {"no-cache": True}}
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_JSON_LIST: Final = TypeAdapter(list[JsonValue])
_PROBE_CALLBACK: Final = "integration._support.recovered_error_probe.probe"
_CACHE_MIN_TOKENS: Final = max(
    get_prompt_cache_min_tokens(model=f"vertex_ai/{_BACKEND}"),
    1024,
)

Provider: TypeAlias = Literal["gemini", "vertex_ai"]
Endpoint: TypeAlias = Literal["chat", "messages", "responses"]
Client: TypeAlias = Literal["sdk_sync", "sdk_async", "httpx"]

_CHAT_TOOLS: Final = (
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    },
)


@dataclass(frozen=True, slots=True)
class _SinkCollector:
    wire: Wire
    batches: list[Request]  # mutable-ok: wire.drain() consumes the queue, so polls accumulate earlier batches

    def drain_events(self) -> tuple[dict[str, JsonValue], ...]:
        self.batches.extend(self.wire.drain())
        events: Final[list[dict[str, JsonValue]]] = []  # mutable-ok: local accumulator returned as tuple
        for batch in self.batches:
            parsed: Final = json.loads(batch.body)
            if isinstance(parsed, list):
                events.extend(parsed)
            elif isinstance(parsed, dict):
                events.append(parsed)
        return tuple(events)


@dataclass(frozen=True, slots=True)
class _AuditRig:
    owned: OwnedProxy
    generic_sink: _SinkCollector
    probe_sink: _SinkCollector


def _service_account_json(token_url: str) -> str:
    private_key: Final = (
        rsa.generate_private_key(public_exponent=65537, key_size=2048)
        .private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        .decode()
    )
    return json.dumps(
        {
            "type": "service_account",
            "project_id": _PROJECT,
            "private_key_id": "scripted",
            "private_key": private_key,
            "client_email": f"scripted@{_PROJECT}.iam.gserviceaccount.com",
            "client_id": "0",
            "auth_uri": f"{token_url}/_oauth/authorize",
            "token_uri": f"{token_url}/_oauth/token",
        }
    )


def _register_model(gateway: Gateway, scenario: Scenario, provider: Provider, wire: Wire) -> str:
    if provider == "gemini":
        return scenario.model(
            model=f"gemini/{_BACKEND}",
            api_base=wire.url,
            api_key=_API_KEY,
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
        )
    return scenario.model(
        model=f"vertex_ai/{_BACKEND}",
        api_base=f"{wire.url}{_MODEL_PATH}",
        api_key=None,
        vertex_project=_PROJECT,
        vertex_location=_LOCATION,
        vertex_credentials=_service_account_json(gateway.upstream_url.rstrip("/")),
        input_cost_per_token=0.001,
        output_cost_per_token=0.002,
    )


def _gemini_frame(response_id: str, text: str, finished: bool) -> Mapping[str, JsonValue]:
    return {
        "responseId": response_id,
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "index": 0,
                **({"finishReason": "STOP"} if finished else {}),
            }
        ],
        "usageMetadata": dict(_USAGE),
        "modelVersion": _BACKEND,
    }


def _gemini_reply(response_id: str, text: str, stream: bool) -> Reply:
    if not stream:
        return Reply(body=json.dumps(_gemini_frame(response_id, text, finished=True)).encode())
    frames: Final = (
        _gemini_frame(response_id, "Reply: ", finished=False),
        _gemini_frame(response_id, text, finished=True),
    )
    return Reply(
        content_type="text/event-stream",
        chunks=tuple(f"data: {json.dumps(frame)}\n\n".encode() for frame in frames),
    )


def _rejected_signature_reply(message: str = "Corrupted thought signature.") -> Reply:
    return Reply(
        status=400,
        body=json.dumps({"error": {"code": 400, "message": message, "status": "INVALID_ARGUMENT"}}).encode(),
    )


def _rejected_cache_reply(cache_name: str) -> Reply:
    return Reply(
        status=400,
        body=json.dumps(
            {
                "error": {
                    "code": 400,
                    "message": f"CachedContent {cache_name} not found or expired.",
                    "status": "NOT_FOUND",
                }
            }
        ).encode(),
    )


def _chat_history_with_foreign_signature(question: str) -> list[dict[str, JsonValue]]:
    return [
        {"role": "user", "content": question},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    "provider_specific_fields": {"thought_signature": _FOREIGN_SIGNATURE},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "18C and sunny"},
        {
            "role": "assistant",
            "content": "It is 18C in Paris.",
            "provider_specific_fields": {"thought_signatures": [_FOREIGN_TEXT_SIGNATURE]},
        },
        {"role": "user", "content": "And in Berlin?"},
    ]


_ANTHROPIC_TOOLS: Final = (
    {
        "name": "get_weather",
        "description": "Get weather for a city",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
)
_RESPONSES_TOOLS: Final = (
    {
        "type": "function",
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
)
_EMBEDDED_TOOL_CALL_ID: Final = f"call_1__thought__{_FOREIGN_SIGNATURE}"


def _messages_history_with_foreign_signature(question: str) -> list[dict[str, JsonValue]]:
    return [
        {"role": "user", "content": question},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": _EMBEDDED_TOOL_CALL_ID, "name": "get_weather", "input": {"city": "Paris"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": _EMBEDDED_TOOL_CALL_ID, "content": "18C and sunny"},
            ],
        },
    ]


def _responses_input_with_foreign_signature(question: str) -> list[dict[str, JsonValue]]:
    return [
        {"role": "user", "content": question},
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": _EMBEDDED_TOOL_CALL_ID,
            "name": "get_weather",
            "arguments": '{"city": "Paris"}',
        },
        {
            "type": "function_call_output",
            "call_id": _EMBEDDED_TOOL_CALL_ID,
            "output": "18C and sunny",
        },
    ]


def _native_contents_with_signature(question: str, key: str = "thoughtSignature", signature: str = _FOREIGN_SIGNATURE):
    return [
        {"role": "user", "parts": [{"text": question}]},
        {"role": "model", "parts": [{"text": "It is 18C in Paris.", key: signature}]},
        {"role": "user", "parts": [{"text": "And in Berlin?"}]},
    ]


def _cached_messages(label: str, *, include_foreign_signature: bool = False) -> list[dict[str, JsonValue]]:
    prefix: Final = f"{label} cacheable prefix " * _CACHE_MIN_TOKENS
    if not include_foreign_signature:
        return [
            {"role": "system", "content": [{"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": f"Question {label}"},
        ]
    return [
        {"role": "system", "content": [{"type": "text", "text": prefix}]},
        {"role": "user", "content": f"Question {label}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    "provider_specific_fields": {"thought_signature": _FOREIGN_SIGNATURE},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "18C and sunny"},
        {
            "role": "user",
            "content": [{"type": "text", "text": f"Cached checkpoint {label}", "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": f"Follow up {label}"},
    ]


def _part_signatures(body: Mapping[str, JsonValue]) -> tuple[str, ...]:
    contents: Final = body.get("contents")
    if not isinstance(contents, list):
        return ()
    found: Final[list[str]] = []  # mutable-ok: local accumulator returned as tuple
    for content in contents:
        if not isinstance(content, dict):
            continue
        parts: Final = content.get("parts")
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                continue
            for key in ("thoughtSignature", "thought_signature"):
                value: Final = part.get(key)
                if isinstance(value, str) and value:
                    found.append(value)
    return tuple(found)


def _body_as_dict(raw: object) -> dict[str, JsonValue]:
    if isinstance(raw, str):
        return _JSON_OBJECT.validate_json(raw)
    return _JSON_OBJECT.validate_python(raw)


def _wait_generic_event(collector: _SinkCollector, call_id: str) -> dict[str, JsonValue]:
    events: Final = eventually(
        lambda: tuple(e for e in collector.drain_events() if e.get("litellm_call_id") == call_id),
        lambda values: len(values) == 1,
        seconds=20,
    )
    return events[0]


def _wait_probe_event(collector: _SinkCollector, call_id: str) -> dict[str, JsonValue]:
    events: Final = eventually(
        lambda: tuple(e for e in collector.drain_events() if e.get("call_id") == call_id),
        lambda values: len(values) == 1,
        seconds=20,
    )
    return events[0]


def _wait_spend_row(*request_ids: str) -> Mapping[str, object]:
    rows: Final = eventually(
        lambda: read_rows(
            'SELECT request_id, status, spend FROM "LiteLLM_SpendLogs" WHERE request_id = ANY(%s)',
            (list(request_ids),),
        ),
        lambda values: len(values) == 1,
        seconds=70,
    )
    return rows[0]


@pytest.fixture(scope="module")
def audit_rig(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[_AuditRig]:
    directory: Final = tmp_path_factory.mktemp("vertex-gemini-recovered-4xx")
    with (
        wire_server(lambda _: Reply()) as generic_wire,
        wire_server(lambda _: Reply()) as probe_wire,
    ):
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["litellm_settings"].update(
            {
                "callbacks": ["generic_api", _PROBE_CALLBACK],
                "DEFAULT_FLUSH_INTERVAL_SECONDS": 1,
            }
        )
        config_path: Final = directory / "recovered-4xx.yaml"
        config_path.write_text(yaml.safe_dump(config))
        with owned_proxy_process(
            session_gateway,
            directory,
            {
                "GENERIC_LOGGER_ENDPOINT": generic_wire.url,
                "RECOVERED_ERROR_PROBE_URL": probe_wire.url,
            },
            config=config_path,
            workers=2,
            client_timeout=60,
        ) as owned:
            yield _AuditRig(
                owned=owned,
                generic_sink=_SinkCollector(generic_wire, []),
                probe_sink=_SinkCollector(probe_wire, []),
            )


def _send_via_client(
    gateway: Gateway,
    endpoint: Endpoint,
    client: Client,
    model: str,
    question: str,
    stream: bool,
) -> tuple[str, str, str, Mapping[str, str]]:
    if endpoint == "chat":
        payload: dict[str, JsonValue] = {
            "model": model,
            "messages": _chat_history_with_foreign_signature(question),
            "tools": list(_CHAT_TOOLS),
            "stream": stream,
            "num_retries": 0,
            **_CACHE_BUST,
        }
        if client == "httpx":
            with gateway.client.stream(
                "POST",
                "/v1/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {gateway.key}"},
            ) as response:
                raw: Final = response.read().decode()
                assert response.status_code == 200, raw
                headers: Final = dict(response.headers)
                if not stream:
                    parsed: Final = _JSON_OBJECT.validate_json(raw)
                    return str(parsed["id"]), headers["x-litellm-call-id"], raw, headers
                chunk_ids: Final = [
                    str(_JSON_OBJECT.validate_json(line.removeprefix("data: "))["id"])
                    for line in raw.splitlines()
                    if line.startswith("data: {")
                ]
                return chunk_ids[0], headers["x-litellm-call-id"], raw, headers
        if client == "sdk_sync":
            sdk: Final = openai.OpenAI(
                base_url=f"{gateway.client.base_url}/v1",
                api_key=gateway.key,
                max_retries=0,
                http_client=httpx.Client(trust_env=False, timeout=60),
            )
            raw_resp = sdk.chat.completions.with_raw_response.create(
                model=model,
                messages=_chat_history_with_foreign_signature(question),
                tools=list(_CHAT_TOOLS),
                stream=stream,
                extra_body={"num_retries": 0, **_CACHE_BUST},
            )
            headers = dict(raw_resp.headers)
            if not stream:
                completion: Final = raw_resp.parse()
                return (
                    completion.id,
                    headers["x-litellm-call-id"],
                    completion.choices[0].message.content or "",
                    headers,
                )
            parts: Final[list[str]] = []  # mutable-ok: stream collector
            first_id = ""
            for chunk in raw_resp.parse():
                if not first_id and chunk.id:
                    first_id = chunk.id
                if chunk.choices and chunk.choices[0].delta.content:
                    parts.append(chunk.choices[0].delta.content)
            return first_id, headers["x-litellm-call-id"], "".join(parts), headers
        import asyncio

        async def _run_async_openai_chat() -> tuple[str, str, str, Mapping[str, str]]:
            async_sdk: Final = openai.AsyncOpenAI(
                base_url=f"{gateway.client.base_url}/v1",
                api_key=gateway.key,
                max_retries=0,
                http_client=httpx.AsyncClient(trust_env=False, timeout=60),
            )
            raw_resp = await async_sdk.chat.completions.with_raw_response.create(
                model=model,
                messages=_chat_history_with_foreign_signature(question),
                tools=list(_CHAT_TOOLS),
                stream=stream,
                extra_body={"num_retries": 0, **_CACHE_BUST},
            )
            hdrs: Final = dict(raw_resp.headers)
            if not stream:
                completion = raw_resp.parse()
                return (
                    completion.id,
                    hdrs["x-litellm-call-id"],
                    completion.choices[0].message.content or "",
                    hdrs,
                )
            collected: Final[list[str]] = []  # mutable-ok: stream collector
            first_id = ""
            async for chunk in raw_resp.parse():
                if not first_id and chunk.id:
                    first_id = chunk.id
                if chunk.choices and chunk.choices[0].delta.content:
                    collected.append(chunk.choices[0].delta.content)
            return first_id, hdrs["x-litellm-call-id"], "".join(collected), hdrs

        return asyncio.run(_run_async_openai_chat())

    if endpoint == "messages":
        msg_payload: dict[str, JsonValue] = {
            "model": model,
            "max_tokens": 64,
            "messages": _messages_history_with_foreign_signature(question),
            "tools": list(_ANTHROPIC_TOOLS),
            "stream": stream,
            "num_retries": 0,
            **_CACHE_BUST,
        }
        if client == "httpx":
            with gateway.client.stream(
                "POST",
                "/v1/messages",
                json=msg_payload,
                headers={"Authorization": f"Bearer {gateway.key}", "anthropic-version": "2023-06-01"},
            ) as response:
                raw = response.read().decode()
                assert response.status_code == 200, raw
                headers = dict(response.headers)
                if not stream:
                    parsed = _JSON_OBJECT.validate_json(raw)
                    return str(parsed["id"]), headers["x-litellm-call-id"], raw, headers
                msg_id = headers["x-litellm-call-id"]
                for line in raw.splitlines():
                    if line.startswith("data: {"):
                        ev = _JSON_OBJECT.validate_json(line.removeprefix("data: "))
                        if ev.get("type") == "message_start" and isinstance(ev.get("message"), dict):
                            msg_id = str(ev["message"]["id"])
                return msg_id, headers["x-litellm-call-id"], raw, headers
        if client == "sdk_sync":
            anth_sdk: Final = anthropic.Anthropic(
                base_url=str(gateway.client.base_url),
                api_key=gateway.key,
                max_retries=0,
                http_client=httpx.Client(trust_env=False, timeout=60),
            )
            raw_resp = anth_sdk.messages.with_raw_response.create(
                model=model,
                max_tokens=64,
                messages=_messages_history_with_foreign_signature(question),
                tools=list(_ANTHROPIC_TOOLS),
                stream=stream,
                extra_body={"num_retries": 0, **_CACHE_BUST},
            )
            headers = dict(raw_resp.headers)
            if not stream:
                msg = raw_resp.parse()
                text = "".join(b.text for b in msg.content if b.type == "text")
                return msg.id, headers["x-litellm-call-id"], text, headers
            parts = []
            msg_id = headers["x-litellm-call-id"]
            for event in raw_resp.parse():
                if event.type == "message_start":
                    msg_id = event.message.id
                elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                    parts.append(event.delta.text)
            return msg_id, headers["x-litellm-call-id"], "".join(parts), headers
        import asyncio

        async def _run_async_anthropic() -> tuple[str, str, str, Mapping[str, str]]:
            async_anth: Final = anthropic.AsyncAnthropic(
                base_url=str(gateway.client.base_url),
                api_key=gateway.key,
                max_retries=0,
                http_client=httpx.AsyncClient(trust_env=False, timeout=60),
            )
            raw_resp = await async_anth.messages.with_raw_response.create(
                model=model,
                max_tokens=64,
                messages=_messages_history_with_foreign_signature(question),
                tools=list(_ANTHROPIC_TOOLS),
                stream=stream,
                extra_body={"num_retries": 0, **_CACHE_BUST},
            )
            hdrs: Final = dict(raw_resp.headers)
            if not stream:
                msg = raw_resp.parse()
                text = "".join(b.text for b in msg.content if b.type == "text")
                return msg.id, hdrs["x-litellm-call-id"], text, hdrs
            collected: Final[list[str]] = []  # mutable-ok: stream collector
            msg_id = hdrs["x-litellm-call-id"]
            async for event in raw_resp.parse():
                if event.type == "message_start":
                    msg_id = event.message.id
                elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                    collected.append(event.delta.text)
            return msg_id, hdrs["x-litellm-call-id"], "".join(collected), hdrs

        return asyncio.run(_run_async_anthropic())

    resp_payload: dict[str, JsonValue] = {
        "model": model,
        "input": _responses_input_with_foreign_signature(question),
        "tools": list(_RESPONSES_TOOLS),
        "stream": stream,
        "num_retries": 0,
        **_CACHE_BUST,
    }
    if client == "httpx":
        with gateway.client.stream(
            "POST",
            "/v1/responses",
            json=resp_payload,
            headers={"Authorization": f"Bearer {gateway.key}"},
        ) as response:
            raw = response.read().decode()
            assert response.status_code == 200, raw
            headers = dict(response.headers)
            if not stream:
                parsed = _JSON_OBJECT.validate_json(raw)
                return str(parsed["id"]), headers["x-litellm-call-id"], raw, headers
            resp_id = headers["x-litellm-call-id"]
            for line in raw.splitlines():
                if line.startswith("data: {"):
                    ev = _JSON_OBJECT.validate_json(line.removeprefix("data: "))
                    if ev.get("type") == "response.completed" and isinstance(ev.get("response"), dict):
                        resp_id = str(ev["response"]["id"])
            return resp_id, headers["x-litellm-call-id"], raw, headers
    if client == "sdk_sync":
        sdk = openai.OpenAI(
            base_url=f"{gateway.client.base_url}/v1",
            api_key=gateway.key,
            max_retries=0,
            http_client=httpx.Client(trust_env=False, timeout=60),
        )
        raw_resp = sdk.responses.with_raw_response.create(
            model=model,
            input=_responses_input_with_foreign_signature(question),
            tools=list(_RESPONSES_TOOLS),
            stream=stream,
            extra_body={"num_retries": 0, **_CACHE_BUST},
        )
        headers = dict(raw_resp.headers)
        if not stream:
            res = raw_resp.parse()
            return res.id, headers["x-litellm-call-id"], res.output_text, headers
        parts = []
        resp_id = headers["x-litellm-call-id"]
        for event in raw_resp.parse():
            if event.type == "response.output_text.delta":
                parts.append(event.delta)
            elif event.type == "response.completed":
                resp_id = event.response.id
        return resp_id, headers["x-litellm-call-id"], "".join(parts), headers
    import asyncio

    async def _run_async_openai_responses() -> tuple[str, str, str, Mapping[str, str]]:
        async_sdk: Final = openai.AsyncOpenAI(
            base_url=f"{gateway.client.base_url}/v1",
            api_key=gateway.key,
            max_retries=0,
            http_client=httpx.AsyncClient(trust_env=False, timeout=60),
        )
        raw_resp = await async_sdk.responses.with_raw_response.create(
            model=model,
            input=_responses_input_with_foreign_signature(question),
            tools=list(_RESPONSES_TOOLS),
            stream=stream,
            extra_body={"num_retries": 0, **_CACHE_BUST},
        )
        hdrs: Final = dict(raw_resp.headers)
        if not stream:
            res = raw_resp.parse()
            return res.id, hdrs["x-litellm-call-id"], res.output_text, hdrs
        collected: Final[list[str]] = []  # mutable-ok: stream collector
        resp_id = hdrs["x-litellm-call-id"]
        async for event in raw_resp.parse():
            if event.type == "response.output_text.delta":
                collected.append(event.delta)
            elif event.type == "response.completed":
                resp_id = event.response.id
        return resp_id, hdrs["x-litellm-call-id"], "".join(collected), hdrs

    return asyncio.run(_run_async_openai_responses())


@pytest.mark.parametrize(
    ("provider", "client"),
    [
        ("gemini", "sdk_sync"),
        ("gemini", "sdk_async"),
        ("gemini", "httpx"),
        ("vertex_ai", "httpx"),
    ],
)
@pytest.mark.parametrize("endpoint", ["chat", "messages", "responses"])
@pytest.mark.parametrize("stream", [False, True])
def test_thought_signature_placeholder_retry_reports_header_callback_and_preserves_original_body(
    audit_rig: _AuditRig,
    provider: Provider,
    client: Client,
    endpoint: Endpoint,
    stream: bool,
) -> None:
    marker: Final = f"sig-{uuid.uuid4().hex[:10]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Berlin is 15C {marker}"

    def upstream(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        sigs: Final = _part_signatures(body)
        if any(sig != _PLACEHOLDER for sig in sigs):
            return _rejected_signature_reply(
                "Invalid thought signature." if provider == "vertex_ai" else "Corrupted thought signature."
            )
        return _gemini_reply(response_id, answer, stream=stream)

    with wire_server(upstream) as wire, audit_rig.owned.gateway.scenario() as scenario:
        model: Final = _register_model(audit_rig.owned.gateway, scenario, provider, wire)
        returned_id, call_id, text, headers = _send_via_client(
            audit_rig.owned.gateway, endpoint, client, model, f"Weather {marker}", stream
        )
        assert answer in text, text
        if endpoint == "messages" and stream:
            assert headers.get("x-litellm-recovered-provider-errors") is None, headers
        else:
            assert headers.get("x-litellm-recovered-provider-errors") == "1", headers

        attempts: Final = wire.drain()
        assert len(attempts) == 2, [a.target for a in attempts]
        first_body: Final = _JSON_OBJECT.validate_json(attempts[0].body)
        second_body: Final = _JSON_OBJECT.validate_json(attempts[1].body)
        assert _FOREIGN_SIGNATURE in _part_signatures(first_body), first_body
        assert set(_part_signatures(second_body)) == {_PLACEHOLDER}, second_body

        generic_event: Final = _wait_generic_event(audit_rig.generic_sink, call_id)
        recovered: Final = generic_event.get("recovered_provider_errors")
        assert isinstance(recovered, list) and len(recovered) == 1, generic_event
        assert recovered[0]["attempt"] == 1
        assert recovered[0]["status_code"] == 400
        assert recovered[0]["trigger"] == "thought_signature_placeholder"
        assert recovered[0]["error_type"] == "INVALID_ARGUMENT"
        assert "thought signature" in str(recovered[0]["error_message"]).lower()

        probe_event: Final = _wait_probe_event(audit_rig.probe_sink, call_id)
        retried_body: Final = _body_as_dict(probe_event["retried_request_body"])
        original_body: Final = _body_as_dict(probe_event["complete_input_dict"])
        assert set(_part_signatures(retried_body)) == {_PLACEHOLDER}, retried_body
        assert _FOREIGN_SIGNATURE in _part_signatures(original_body), original_body

        if endpoint != "messages" or not stream:
            spend_row: Final = _wait_spend_row(returned_id, response_id)
            assert spend_row["status"] == "success"
            assert float(str(spend_row["spend"])) == pytest.approx(20 * 0.001 + 5 * 0.002)


@pytest.mark.parametrize("provider", ["gemini", "vertex_ai"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("sig_key", ["thoughtSignature", "thought_signature"])
def test_native_generate_content_thought_signature_retry_reports_recovered_error(
    audit_rig: _AuditRig,
    provider: Provider,
    stream: bool,
    sig_key: str,
) -> None:
    marker: Final = f"native-{uuid.uuid4().hex[:10]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Native answer {marker}"

    def upstream(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        sigs: Final = _part_signatures(body)
        if any(sig != _PLACEHOLDER for sig in sigs):
            return _rejected_signature_reply("Corrupted thought signature.")
        return _gemini_reply(response_id, answer, stream=stream)

    with wire_server(upstream) as wire, audit_rig.owned.gateway.scenario() as scenario:
        model: Final = _register_model(audit_rig.owned.gateway, scenario, provider, wire)
        suffix: Final = ":streamGenerateContent?alt=sse" if stream else ":generateContent"
        with audit_rig.owned.gateway.client.stream(
            "POST",
            f"/v1beta/models/{model}{suffix}",
            json={"contents": _native_contents_with_signature(f"Native {marker}", key=sig_key)},
            headers={"Authorization": f"Bearer {audit_rig.owned.gateway.key}"},
        ) as response:
            raw: Final = response.read().decode()
            assert response.status_code == 200, raw
            headers: Final = dict(response.headers)

        assert answer in raw, raw
        assert headers.get("x-litellm-recovered-provider-errors") == "1", headers
        call_id: Final = headers["x-litellm-call-id"]

        attempts: Final = wire.drain()
        assert len(attempts) == 2, [a.target for a in attempts]
        assert _FOREIGN_SIGNATURE in _part_signatures(_JSON_OBJECT.validate_json(attempts[0].body))
        assert set(_part_signatures(_JSON_OBJECT.validate_json(attempts[1].body))) == {_PLACEHOLDER}

        generic_event: Final = _wait_generic_event(audit_rig.generic_sink, call_id)
        recovered: Final = generic_event.get("recovered_provider_errors")
        assert isinstance(recovered, list) and len(recovered) == 1, generic_event
        assert recovered[0]["trigger"] == "thought_signature_placeholder"
        assert recovered[0]["status_code"] == 400
        assert recovered[0]["attempt"] == 1

        probe_event: Final = _wait_probe_event(audit_rig.probe_sink, call_id)
        retried_body: Final = _body_as_dict(probe_event["retried_request_body"])
        original_body: Final = _body_as_dict(probe_event["complete_input_dict"])
        assert set(_part_signatures(retried_body)) == {_PLACEHOLDER}, retried_body
        assert _FOREIGN_SIGNATURE in _part_signatures(original_body), original_body


@pytest.mark.parametrize("stream", [False, True])
def test_vertex_rejected_cache_rebuild_reports_recovered_error_and_preserves_pre_call_body(
    audit_rig: _AuditRig,
    stream: bool,
) -> None:
    marker: Final = f"cache-{uuid.uuid4().hex[:10]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Rebuilt cache answer {marker}"
    stale_name: Final = f"projects/{_PROJECT}/locations/{_LOCATION}/cachedContents/stale-{marker}"
    fresh_name: Final = f"projects/{_PROJECT}/locations/{_LOCATION}/cachedContents/fresh-{marker}"
    created_caches: Final[list[str]] = []  # mutable-ok: tracks sequential cache creations

    def upstream(request: Request) -> Reply:
        if "cachedContents" in request.target:
            if request.method == "GET":
                return Reply(body=json.dumps({"cachedContents": []}).encode())
            name: Final = stale_name if not created_caches else fresh_name
            created_caches.append(name)
            return Reply(
                body=json.dumps(
                    {
                        "name": name,
                        "expireTime": "2100-01-01T00:00:00.000000Z",
                        "usageMetadata": {"totalTokenCount": 2048},
                    }
                ).encode()
            )
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if body.get("cachedContent") == stale_name:
            return _rejected_cache_reply(stale_name)
        assert body.get("cachedContent") == fresh_name, body
        return _gemini_reply(response_id, answer, stream=stream)

    with wire_server(upstream) as wire, audit_rig.owned.gateway.scenario() as scenario:
        model: Final = _register_model(audit_rig.owned.gateway, scenario, "vertex_ai", wire)
        with audit_rig.owned.gateway.client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": _cached_messages(marker),
                "stream": stream,
                "num_retries": 0,
                **_CACHE_BUST,
            },
            headers={"Authorization": f"Bearer {audit_rig.owned.gateway.key}"},
        ) as response:
            raw: Final = response.read().decode()
            assert response.status_code == 200, raw
            headers: Final = dict(response.headers)

        assert answer in raw, raw
        assert headers.get("x-litellm-recovered-provider-errors") == "1", headers
        call_id: Final = headers["x-litellm-call-id"]
        assert created_caches == [stale_name, fresh_name]

        generic_event: Final = _wait_generic_event(audit_rig.generic_sink, call_id)
        recovered: Final = generic_event.get("recovered_provider_errors")
        assert isinstance(recovered, list) and len(recovered) == 1, generic_event
        assert recovered[0]["trigger"] == "rejected_cache_rebuild"
        assert recovered[0]["status_code"] == 400
        assert recovered[0]["attempt"] == 1

        probe_event: Final = _wait_probe_event(audit_rig.probe_sink, call_id)
        retried_body: Final = _body_as_dict(probe_event["retried_request_body"])
        original_body: Final = _body_as_dict(probe_event["complete_input_dict"])
        assert retried_body.get("cachedContent") == fresh_name, retried_body
        assert original_body.get("cachedContent") == stale_name, original_body

        spend_row: Final = _wait_spend_row(response_id)
        assert spend_row["status"] == "success"

        log_text: Final = audit_rig.owned.log.read_text(errors="replace")
        assert "trigger=rejected_cache_rebuild" in log_text


@pytest.mark.parametrize("stream", [False, True])
def test_vertex_thought_signature_inline_fallback_at_cache_creation_reports_recovered_error(
    audit_rig: _AuditRig,
    stream: bool,
) -> None:
    marker: Final = f"inline-build-{uuid.uuid4().hex[:10]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Inline build answer {marker}"

    def upstream(request: Request) -> Reply:
        if "cachedContents" in request.target:
            if request.method == "GET":
                return Reply(body=json.dumps({"cachedContents": []}).encode())
            return _rejected_signature_reply("Invalid thought signature.")
        body: Final = _JSON_OBJECT.validate_json(request.body)
        assert "cachedContent" not in body, body
        assert set(_part_signatures(body)) == {_PLACEHOLDER}, body
        return _gemini_reply(response_id, answer, stream=stream)

    with wire_server(upstream) as wire, audit_rig.owned.gateway.scenario() as scenario:
        model: Final = _register_model(audit_rig.owned.gateway, scenario, "vertex_ai", wire)
        with audit_rig.owned.gateway.client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": _cached_messages(marker, include_foreign_signature=True),
                "tools": list(_CHAT_TOOLS),
                "stream": stream,
                "num_retries": 0,
                **_CACHE_BUST,
            },
            headers={"Authorization": f"Bearer {audit_rig.owned.gateway.key}"},
        ) as response:
            raw: Final = response.read().decode()
            assert response.status_code == 200, raw
            headers: Final = dict(response.headers)

        assert answer in raw, raw
        assert headers.get("x-litellm-recovered-provider-errors") == "1", headers
        call_id: Final = headers["x-litellm-call-id"]

        generic_event: Final = _wait_generic_event(audit_rig.generic_sink, call_id)
        recovered: Final = generic_event.get("recovered_provider_errors")
        assert isinstance(recovered, list) and len(recovered) == 1, generic_event
        assert recovered[0]["trigger"] == "thought_signature_inline_fallback"
        assert recovered[0]["status_code"] == 400
        assert recovered[0]["attempt"] == 1

        probe_event: Final = _wait_probe_event(audit_rig.probe_sink, call_id)
        retried_body: Final = _body_as_dict(probe_event["retried_request_body"])
        original_body: Final = _body_as_dict(probe_event["complete_input_dict"])
        assert set(_part_signatures(retried_body)) == {_PLACEHOLDER}, retried_body
        assert _FOREIGN_SIGNATURE in _part_signatures(original_body), original_body


@pytest.mark.parametrize("stream", [False, True])
def test_vertex_thought_signature_inline_fallback_at_generate_content_reports_recovered_error(
    audit_rig: _AuditRig,
    stream: bool,
) -> None:
    marker: Final = f"inline-post-{uuid.uuid4().hex[:10]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Inline post answer {marker}"
    cache_name: Final = f"projects/{_PROJECT}/locations/{_LOCATION}/cachedContents/sig-{marker}"

    def upstream(request: Request) -> Reply:
        if "cachedContents" in request.target:
            if request.method == "GET":
                return Reply(body=json.dumps({"cachedContents": []}).encode())
            return Reply(
                body=json.dumps(
                    {
                        "name": cache_name,
                        "expireTime": "2100-01-01T00:00:00.000000Z",
                        "usageMetadata": {"totalTokenCount": 2048},
                    }
                ).encode()
            )
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if body.get("cachedContent") == cache_name:
            return _rejected_signature_reply("Invalid thought signature.")
        assert "cachedContent" not in body, body
        assert set(_part_signatures(body)) == {_PLACEHOLDER}, body
        return _gemini_reply(response_id, answer, stream=stream)

    with wire_server(upstream) as wire, audit_rig.owned.gateway.scenario() as scenario:
        model: Final = _register_model(audit_rig.owned.gateway, scenario, "vertex_ai", wire)
        with audit_rig.owned.gateway.client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": _cached_messages(marker, include_foreign_signature=True),
                "tools": list(_CHAT_TOOLS),
                "stream": stream,
                "num_retries": 0,
                **_CACHE_BUST,
            },
            headers={"Authorization": f"Bearer {audit_rig.owned.gateway.key}"},
        ) as response:
            raw: Final = response.read().decode()
            assert response.status_code == 200, raw
            headers: Final = dict(response.headers)

        assert answer in raw, raw
        assert headers.get("x-litellm-recovered-provider-errors") == "1", headers
        call_id: Final = headers["x-litellm-call-id"]

        generic_event: Final = _wait_generic_event(audit_rig.generic_sink, call_id)
        recovered: Final = generic_event.get("recovered_provider_errors")
        assert isinstance(recovered, list) and len(recovered) == 1, generic_event
        assert recovered[0]["trigger"] == "thought_signature_inline_fallback"
        assert recovered[0]["status_code"] == 400
        assert recovered[0]["attempt"] == 1


@pytest.mark.parametrize("provider", ["gemini", "vertex_ai"])
@pytest.mark.parametrize("stream", [False, True])
def test_clean_request_without_retry_omits_recovered_error_header_and_callback_field(
    audit_rig: _AuditRig,
    provider: Provider,
    stream: bool,
) -> None:
    marker: Final = f"clean-{uuid.uuid4().hex[:10]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Clean answer {marker}"

    with (
        wire_server(lambda _: _gemini_reply(response_id, answer, stream=stream)) as wire,
        audit_rig.owned.gateway.scenario() as scenario,
    ):
        model: Final = _register_model(audit_rig.owned.gateway, scenario, provider, wire)
        with audit_rig.owned.gateway.client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": f"Clean {marker}"}],
                "stream": stream,
                "num_retries": 0,
                **_CACHE_BUST,
            },
            headers={"Authorization": f"Bearer {audit_rig.owned.gateway.key}"},
        ) as response:
            raw: Final = response.read().decode()
            assert response.status_code == 200, raw
            headers: Final = dict(response.headers)

        assert answer in raw, raw
        assert "x-litellm-recovered-provider-errors" not in headers, headers
        call_id: Final = headers["x-litellm-call-id"]
        assert len(wire.drain()) == 1

        generic_event: Final = _wait_generic_event(audit_rig.generic_sink, call_id)
        assert not generic_event.get("recovered_provider_errors"), generic_event


@pytest.mark.parametrize(
    ("status", "error_body"),
    [
        (400, {"error": {"code": 400, "message": "Invalid argument: temperature out of range", "status": "INVALID_ARGUMENT"}}),
        (401, {"error": {"code": 401, "message": "API key not valid", "status": "UNAUTHENTICATED"}}),
        (500, {"error": {"code": 500, "message": "Internal backend failure", "status": "INTERNAL"}}),
    ],
)
def test_non_retryable_provider_errors_are_not_retried_or_reported_as_recovered(
    audit_rig: _AuditRig,
    status: int,
    error_body: Mapping[str, JsonValue],
) -> None:
    marker: Final = f"sad-{status}-{uuid.uuid4().hex[:8]}"

    with (
        wire_server(lambda _: Reply(status=status, body=json.dumps(error_body).encode())) as wire,
        audit_rig.owned.gateway.scenario() as scenario,
    ):
        model: Final = _register_model(audit_rig.owned.gateway, scenario, "gemini", wire)
        response: Final = audit_rig.owned.gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": _chat_history_with_foreign_signature(f"Fail {marker}"),
                "tools": list(_CHAT_TOOLS),
                "num_retries": 0,
                **_CACHE_BUST,
            },
        )
        assert response.status_code == status, response.text
        assert "x-litellm-recovered-provider-errors" not in response.headers, dict(response.headers)
        assert len(wire.drain()) == 1


def test_already_placeholder_thought_signature_rejection_is_not_retried(audit_rig: _AuditRig) -> None:
    marker: Final = f"already-placeholder-{uuid.uuid4().hex[:8]}"

    with (
        wire_server(lambda _: _rejected_signature_reply("Corrupted thought signature.")) as wire,
        audit_rig.owned.gateway.scenario() as scenario,
    ):
        model: Final = _register_model(audit_rig.owned.gateway, scenario, "gemini", wire)
        response: Final = audit_rig.owned.gateway.request(
            "POST",
            f"/v1beta/models/{model}:generateContent",
            {"contents": _native_contents_with_signature(f"Already {marker}", signature=_PLACEHOLDER)},
        )
        assert response.status_code == 400, response.text
        assert "x-litellm-recovered-provider-errors" not in response.headers, dict(response.headers)
        assert len(wire.drain()) == 1


def test_cache_rebuild_returning_same_cache_name_fails_without_second_generate_attempt(audit_rig: _AuditRig) -> None:
    marker: Final = f"same-cache-{uuid.uuid4().hex[:8]}"
    same_name: Final = f"projects/{_PROJECT}/locations/{_LOCATION}/cachedContents/same-{marker}"
    generate_calls: Final[list[Request]] = []  # mutable-ok: records generateContent calls

    def upstream(request: Request) -> Reply:
        if "cachedContents" in request.target:
            if request.method == "GET":
                return Reply(body=json.dumps({"cachedContents": []}).encode())
            return Reply(
                body=json.dumps(
                    {
                        "name": same_name,
                        "expireTime": "2100-01-01T00:00:00.000000Z",
                        "usageMetadata": {"totalTokenCount": 2048},
                    }
                ).encode()
            )
        generate_calls.append(request)
        return _rejected_cache_reply(same_name)

    with wire_server(upstream) as wire, audit_rig.owned.gateway.scenario() as scenario:
        model: Final = _register_model(audit_rig.owned.gateway, scenario, "vertex_ai", wire)
        response: Final = audit_rig.owned.gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": _cached_messages(marker), "num_retries": 0, **_CACHE_BUST},
        )
        assert response.status_code == 400, response.text
        assert "x-litellm-recovered-provider-errors" not in response.headers, dict(response.headers)
        assert len(generate_calls) == 1


def test_unauthenticated_and_malformed_requests_leave_upstream_untouched_and_proxy_healthy(
    audit_rig: _AuditRig,
) -> None:
    with (
        wire_server(lambda _: _gemini_reply("resp-never", "never", stream=False)) as wire,
        audit_rig.owned.gateway.scenario() as scenario,
    ):
        model: Final = _register_model(audit_rig.owned.gateway, scenario, "gemini", wire)
        unauth: Final = audit_rig.owned.gateway.client.post(
            "/v1/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer invalid-key-not-registered"},
        )
        assert unauth.status_code == 401, unauth.text

        malformed: Final = audit_rig.owned.gateway.client.post(
            "/v1/chat/completions",
            json={"model": model, "messages": 12345},
            headers={"Authorization": f"Bearer {audit_rig.owned.gateway.key}"},
        )
        assert malformed.status_code in (400, 422), malformed.text
        assert len(wire.drain()) == 0


def test_secret_shaped_provider_error_message_is_redacted_in_recovered_error_callback(audit_rig: _AuditRig) -> None:
    marker: Final = f"redact-secret-{uuid.uuid4().hex[:8]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Redacted answer {marker}"
    synthetic_secret: Final = "".join(("sk", "-", "ant", "-", "api03-", "syntheticsecretvalue1234567890"))

    def upstream(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if any(sig != _PLACEHOLDER for sig in _part_signatures(body)):
            return _rejected_signature_reply(f"Corrupted thought signature while using {synthetic_secret}")
        return _gemini_reply(response_id, answer, stream=False)

    with wire_server(upstream) as wire, audit_rig.owned.gateway.scenario() as scenario:
        model: Final = _register_model(audit_rig.owned.gateway, scenario, "gemini", wire)
        _, call_id, text, headers = _send_via_client(
            audit_rig.owned.gateway, "chat", "httpx", model, f"Secret {marker}", False
        )
        assert answer in text, text
        assert headers.get("x-litellm-recovered-provider-errors") == "1", headers

        generic_event: Final = _wait_generic_event(audit_rig.generic_sink, call_id)
        recovered: Final = generic_event.get("recovered_provider_errors")
        assert isinstance(recovered, list) and len(recovered) == 1, generic_event
        assert synthetic_secret not in str(recovered[0]["error_message"]), recovered[0]


def test_chained_cache_rebuild_and_thought_signature_placeholder_records_two_recovered_errors(
    audit_rig: _AuditRig,
) -> None:
    marker: Final = f"chain-cache-sig-{uuid.uuid4().hex[:8]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Chained cache+sig {marker}"
    stale_name: Final = f"projects/{_PROJECT}/locations/{_LOCATION}/cachedContents/stale-{marker}"
    fresh_name: Final = f"projects/{_PROJECT}/locations/{_LOCATION}/cachedContents/fresh-{marker}"
    created_caches: Final[list[str]] = []  # mutable-ok: tracks sequential cache creations

    def upstream(request: Request) -> Reply:
        if "cachedContents" in request.target:
            if request.method == "GET":
                return Reply(body=json.dumps({"cachedContents": []}).encode())
            name: Final = stale_name if not created_caches else fresh_name
            created_caches.append(name)
            return Reply(
                body=json.dumps(
                    {
                        "name": name,
                        "expireTime": "2100-01-01T00:00:00.000000Z",
                        "usageMetadata": {"totalTokenCount": 2048},
                    }
                ).encode()
            )
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if body.get("cachedContent") == stale_name:
            return _rejected_cache_reply(stale_name)
        if any(sig != _PLACEHOLDER for sig in _part_signatures(body)):
            return _rejected_signature_reply("Invalid thought signature.")
        return _gemini_reply(response_id, answer, stream=False)

    with wire_server(upstream) as wire, audit_rig.owned.gateway.scenario() as scenario:
        model: Final = _register_model(audit_rig.owned.gateway, scenario, "vertex_ai", wire)
        messages: Final = [
            *_cached_messages(marker),
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        "provider_specific_fields": {"thought_signature": _FOREIGN_SIGNATURE},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "18C"},
            {"role": "user", "content": "Now Berlin?"},
        ]
        response: Final = audit_rig.owned.gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": messages, "tools": list(_CHAT_TOOLS), "num_retries": 0, **_CACHE_BUST},
        )
        assert response.status_code == 200, response.text
        assert answer in response.text, response.text
        assert response.headers.get("x-litellm-recovered-provider-errors") == "2", dict(response.headers)
        call_id: Final = response.headers["x-litellm-call-id"]

        generic_event: Final = _wait_generic_event(audit_rig.generic_sink, call_id)
        recovered: Final = generic_event.get("recovered_provider_errors")
        assert isinstance(recovered, list) and len(recovered) == 2, generic_event
        assert [entry["attempt"] for entry in recovered] == [1, 2]
        assert [entry["trigger"] for entry in recovered] == [
            "rejected_cache_rebuild",
            "thought_signature_placeholder",
        ]


def test_chained_placeholder_then_inline_fallback_records_two_recovered_errors(audit_rig: _AuditRig) -> None:
    marker: Final = f"chain-inline-{uuid.uuid4().hex[:8]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Chained placeholder+inline {marker}"
    cache_name: Final = f"projects/{_PROJECT}/locations/{_LOCATION}/cachedContents/chain-{marker}"

    def upstream(request: Request) -> Reply:
        if "cachedContents" in request.target:
            if request.method == "GET":
                return Reply(body=json.dumps({"cachedContents": []}).encode())
            return Reply(
                body=json.dumps(
                    {
                        "name": cache_name,
                        "expireTime": "2100-01-01T00:00:00.000000Z",
                        "usageMetadata": {"totalTokenCount": 2048},
                    }
                ).encode()
            )
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if body.get("cachedContent") == cache_name:
            return _rejected_signature_reply("Invalid thought signature.")
        assert set(_part_signatures(body)) == {_PLACEHOLDER}, body
        return _gemini_reply(response_id, answer, stream=False)

    with wire_server(upstream) as wire, audit_rig.owned.gateway.scenario() as scenario:
        model: Final = _register_model(audit_rig.owned.gateway, scenario, "vertex_ai", wire)
        messages: Final = [
            *_cached_messages(marker, include_foreign_signature=True),
            {
                "role": "assistant",
                "content": "Paris is 18C.",
                "provider_specific_fields": {"thought_signatures": [_FOREIGN_TEXT_SIGNATURE]},
            },
            {"role": "user", "content": "What about Rome?"},
        ]
        response: Final = audit_rig.owned.gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": messages, "tools": list(_CHAT_TOOLS), "num_retries": 0, **_CACHE_BUST},
        )
        assert response.status_code == 200, response.text
        assert answer in response.text, response.text
        assert response.headers.get("x-litellm-recovered-provider-errors") == "2", dict(response.headers)
        call_id: Final = response.headers["x-litellm-call-id"]

        generic_event: Final = _wait_generic_event(audit_rig.generic_sink, call_id)
        recovered: Final = generic_event.get("recovered_provider_errors")
        assert isinstance(recovered, list) and len(recovered) == 2, generic_event
        assert [entry["attempt"] for entry in recovered] == [1, 2]
        assert [entry["trigger"] for entry in recovered] == [
            "thought_signature_placeholder",
            "thought_signature_inline_fallback",
        ]


def test_repeated_identical_requests_log_idempotently_with_distinct_call_ids(audit_rig: _AuditRig) -> None:
    marker: Final = f"repeat-{uuid.uuid4().hex[:8]}"
    counter: Final[list[int]] = []  # mutable-ok: distinguishes response ids across identical requests

    def upstream(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if any(sig != _PLACEHOLDER for sig in _part_signatures(body)):
            return _rejected_signature_reply("Corrupted thought signature.")
        counter.append(1)
        return _gemini_reply(f"resp-{marker}-{len(counter)}", f"Repeat {marker} #{len(counter)}", stream=False)

    with wire_server(upstream) as wire, audit_rig.owned.gateway.scenario() as scenario:
        model: Final = _register_model(audit_rig.owned.gateway, scenario, "gemini", wire)
        results: Final = tuple(
            _send_via_client(audit_rig.owned.gateway, "chat", "httpx", model, f"Same {marker}", False)
            for _ in range(2)
        )
        call_ids: Final = tuple(call_id for _, call_id, _, _ in results)
        assert len(set(call_ids)) == 2, call_ids
        for resp_id, call_id, _, headers in results:
            assert headers.get("x-litellm-recovered-provider-errors") == "1", headers
            event: Final = _wait_generic_event(audit_rig.generic_sink, call_id)
            recovered: Final = event.get("recovered_provider_errors")
            assert isinstance(recovered, list) and len(recovered) == 1, event
            spend_row: Final = _wait_spend_row(resp_id)
            assert spend_row["status"] == "success"


def test_turn_off_message_logging_redacts_recovered_error_message_but_keeps_trigger_and_status(
    gateway: Gateway, tmp_path: Path
) -> None:
    marker: Final = f"redact-mode-{uuid.uuid4().hex[:8]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Redacted mode {marker}"

    def upstream(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if any(sig != _PLACEHOLDER for sig in _part_signatures(body)):
            return _rejected_signature_reply("Corrupted thought signature sensitive detail.")
        return _gemini_reply(response_id, answer, stream=False)

    with wire_server(upstream) as provider, wire_server(lambda _: Reply()) as sink_wire:
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["litellm_settings"].update(
            {
                "callbacks": ["generic_api"],
                "turn_off_message_logging": True,
                "DEFAULT_FLUSH_INTERVAL_SECONDS": 1,
            }
        )
        config_path: Final = tmp_path / "redacted.yaml"
        config_path.write_text(yaml.safe_dump(config))
        with (
            owned_proxy_process(
                gateway,
                tmp_path,
                {"GENERIC_LOGGER_ENDPOINT": sink_wire.url},
                config=config_path,
                workers=2,
                client_timeout=60,
            ) as owned,
            owned.gateway.scenario() as scenario,
        ):
            model: Final = _register_model(owned.gateway, scenario, "gemini", provider)
            _, call_id, text, headers = _send_via_client(
                owned.gateway, "chat", "httpx", model, f"Redact {marker}", False
            )
            assert answer in text, text
            assert headers.get("x-litellm-recovered-provider-errors") == "1", headers
            collector: Final = _SinkCollector(sink_wire, [])
            event: Final = _wait_generic_event(collector, call_id)
            recovered: Final = event.get("recovered_provider_errors")
            assert isinstance(recovered, list) and len(recovered) == 1, event
            assert recovered[0]["attempt"] == 1
            assert recovered[0]["status_code"] == 400
            assert recovered[0]["trigger"] == "thought_signature_placeholder"
            assert recovered[0]["error_message"] == "redacted-by-litellm"


@pytest.mark.parametrize("mode", ["success_callback", "failure_callback"])
def test_callback_modes_deliver_recovered_4xx_only_to_success_callback(
    gateway: Gateway, tmp_path: Path, mode: Literal["success_callback", "failure_callback"]
) -> None:
    marker: Final = f"mode-{mode}-{uuid.uuid4().hex[:8]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Mode answer {marker}"
    release_sentinels: Final = threading.Event()
    sentinel_tag: Final = f"sentinel-fail-{marker}"

    def upstream(request: Request) -> Reply:
        if sentinel_tag.encode() in request.body:
            assert release_sentinels.wait(timeout=30), "Sentinel barrier was never released"
            return Reply(
                status=401,
                body=b'{"error":{"code":401,"message":"Sentinel failure.","status":"UNAUTHENTICATED"}}',
            )
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if any(sig != _PLACEHOLDER for sig in _part_signatures(body)):
            return _rejected_signature_reply("Corrupted thought signature.")
        return _gemini_reply(response_id, answer, stream=False)

    with wire_server(upstream) as provider, wire_server(lambda _: Reply()) as sink_wire:
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["litellm_settings"].update(
            {
                "callbacks": [],
                mode: ["generic_api"],
                "DEFAULT_FLUSH_INTERVAL_SECONDS": 1,
            }
        )
        config_path: Final = tmp_path / f"{mode}.yaml"
        config_path.write_text(yaml.safe_dump(config))
        with (
            owned_proxy_process(
                gateway,
                tmp_path,
                {"GENERIC_LOGGER_ENDPOINT": sink_wire.url},
                config=config_path,
                workers=2,
                client_timeout=60,
            ) as owned,
            owned.gateway.scenario() as scenario,
        ):
            model: Final = _register_model(owned.gateway, scenario, "gemini", provider)
            _, call_id, text, headers = _send_via_client(
                owned.gateway, "chat", "httpx", model, f"Mode {marker}", False
            )
            assert answer in text, text
            assert headers.get("x-litellm-recovered-provider-errors") == "1", headers
            collector: Final = _SinkCollector(sink_wire, [])
            if mode == "success_callback":
                event: Final = _wait_generic_event(collector, call_id)
                recovered: Final = event.get("recovered_provider_errors")
                assert isinstance(recovered, list) and len(recovered) == 1, event
                assert recovered[0]["trigger"] == "thought_signature_placeholder"
            else:
                workers: Final = eventually(
                    lambda: tuple(int(pid) for pid in _STARTED_WORKER.findall(owned.log.read_text())),
                    lambda pids: len(pids) == 2,
                    seconds=30,
                )
                upstream_port: Final = urlsplit(provider.url).port
                assert upstream_port is not None

                def open_to_provider(pid: int) -> int:
                    return sum(
                        1
                        for conn in psutil.Process(pid).net_connections(kind="inet")
                        if conn.raddr and conn.raddr.port == upstream_port
                    )

                def send_sentinel(idx: int) -> httpx.Response:
                    with httpx.Client(
                        base_url=str(owned.gateway.client.base_url),
                        headers={"Authorization": f"Bearer {owned.gateway.key}"},
                        timeout=60,
                        trust_env=False,
                    ) as client:
                        return client.post(
                            "/v1/chat/completions",
                            json={
                                "model": model,
                                "messages": [{"role": "user", "content": f"{sentinel_tag}-{idx}"}],
                                "cache": {"no-cache": True},
                            },
                        )

                with ThreadPoolExecutor(max_workers=12) as pool:
                    futures: Final = [pool.submit(send_sentinel, idx) for idx in range(12)]
                    try:
                        worker_counts: Final = eventually(
                            lambda: {pid: open_to_provider(pid) for pid in workers},
                            lambda counts: sum(counts.values()) == 12,
                            seconds=30,
                        )
                        assert all(count > 0 for count in worker_counts.values()), worker_counts
                    finally:
                        release_sentinels.set()
                    sentinel_responses: Final = [fut.result() for fut in futures]

                sentinel_call_ids: Final[list[str]] = []  # mutable-ok: collects sentinel call ids from both workers
                for fail_resp in sentinel_responses:
                    assert fail_resp.status_code == 401, fail_resp.text
                    sentinel_call_id: Final = fail_resp.headers.get("x-litellm-call-id")
                    assert sentinel_call_id, dict(fail_resp.headers)
                    sentinel_call_ids.append(sentinel_call_id)

                for sentinel_call_id in sentinel_call_ids:
                    _wait_generic_event(collector, sentinel_call_id)
                all_events: Final = collector.drain_events()
                assert all(e.get("litellm_call_id") != call_id for e in all_events), all_events


@pytest.mark.parametrize("sink_status", [403, 404])
def test_sink_403_and_404_errors_do_not_break_recovered_4xx_responses_or_unrelated_keys(
    gateway: Gateway, tmp_path: Path, sink_status: int
) -> None:
    marker: Final = f"sink-{sink_status}-{uuid.uuid4().hex[:8]}"
    response_id: Final = f"resp-{marker}"
    answer: Final = f"Sink error answer {marker}"

    def upstream(request: Request) -> Reply:
        body: Final = _JSON_OBJECT.validate_json(request.body)
        if any(sig != _PLACEHOLDER for sig in _part_signatures(body)):
            return _rejected_signature_reply("Corrupted thought signature.")
        return _gemini_reply(response_id, answer, stream=False)

    with (
        wire_server(upstream) as provider,
        wire_server(lambda _: Reply(status=sink_status, body=b'{"error":"denied"}')) as sink_wire,
    ):
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["litellm_settings"].update({"callbacks": ["generic_api"], "DEFAULT_FLUSH_INTERVAL_SECONDS": 1})
        config_path: Final = tmp_path / f"sink-{sink_status}.yaml"
        config_path.write_text(yaml.safe_dump(config))
        with (
            owned_proxy_process(
                gateway,
                tmp_path,
                {"GENERIC_LOGGER_ENDPOINT": sink_wire.url},
                config=config_path,
                workers=2,
                client_timeout=60,
            ) as owned,
            owned.gateway.scenario() as scenario,
        ):
            model: Final = _register_model(owned.gateway, scenario, "gemini", provider)
            key_a: Final = scenario.key(models=[model])
            key_b: Final = scenario.key(models=[model])

            resp_a: Final = owned.gateway.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": _chat_history_with_foreign_signature(f"KeyA {marker}"),
                    "tools": list(_CHAT_TOOLS),
                    "num_retries": 0,
                    **_CACHE_BUST,
                },
                key=key_a,
            )
            assert resp_a.status_code == 200, resp_a.text
            assert resp_a.headers.get("x-litellm-recovered-provider-errors") == "1", dict(resp_a.headers)

            eventually(lambda: len(sink_wire.drain()) > 0, lambda seen: seen, seconds=10)

            resp_b: Final = owned.gateway.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"KeyB {marker}"}],
                    "num_retries": 0,
                    **_CACHE_BUST,
                },
                key=key_b,
            )
            assert resp_b.status_code == 200, resp_b.text
            assert answer in resp_b.text, resp_b.text
            assert "x-litellm-recovered-provider-errors" not in resp_b.headers, dict(resp_b.headers)
