"""OTel v2 stamps the ``spend_logs_metadata`` keys an operator lists in ``callback_settings.otel.server_span_metadata_keys``
onto the request's SERVER span as ``litellm.metadata.spend_logs_metadata.<key>``, read once the guardrails ran, so a
value a guardrail wrote after auth sits next to the caller's, on every route. Nothing unlisted is stamped, a dotted key
reads only a nested value, a value a post-call guardrail removes stays off, a request refused at auth carries none of
it, and with no list no span carries any of it."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import httpx
import pytest
import websockets
import yaml
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment
from integration._support.mcp import McpCaller, ScriptedTool, echo_tool, register_mcp, scripted_peer
from integration._support.openai_wire import (
    answering_model_discovery,
    chat_reply,
    chat_stream,
    openai_error,
    responses_reply,
)
from integration._support.otlp_sink import Span, owned_sinks, recorded_spans, spans_for_trace
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

SERVER_KIND: Final = 2
PREFIX: Final = "litellm.metadata.spend_logs_metadata."
CALLER_TAG: Final = PREFIX + "caller_tag"
DECISION: Final = PREFIX + "gr_decision"
RULE: Final = PREFIX + "gr_detail.rule"
POST_DECISION: Final = PREFIX + "post_decision"
STREAM_DECISION: Final = PREFIX + "stream_decision"
LISTED_KEYS: Final = (
    "spend_logs_metadata.caller_tag",
    "spend_logs_metadata.gr_decision",
    "spend_logs_metadata.gr_detail.rule",
    "spend_logs_metadata.post_decision",
    "spend_logs_metadata.stream_decision",
)
DECISION_GUARDRAIL: Final = "decision-guardrail"
POST_CALL_GUARDRAIL: Final = "post-call-decision-guardrail"
APPLIED_GUARDRAILS_HEADER: Final = "x-litellm-applied-guardrails"
BLOCK: Final = "block-"
CLEAR: Final = "clear-"
STREAM_END: Final = "stream-end-"
RETURNED: Final = "returned-"
BLANK: Final = "blank-"
RESULT: Final = "result-"
FAIL_UPSTREAM: Final = "fail-upstream-"
FAIL_LATER: Final = "fail-later-"
STALL: Final = "stall-"
BAD_JSON: Final = "bad-json-"
BEDROCK_MODEL: Final = "anthropic.claude-3-haiku-20240307-v1:0"
PASS_THROUGH_ROUTE: Final = "/integration-span-metadata-pass-through"
_REALTIME_SECRET: Final[dict[str, JsonValue]] = {
    "value": "ek_integration",
    "expires_at": 4102444800,
    "session": {"type": "realtime", "object": "realtime.session", "id": "sess_integration", "model": "gpt-realtime"},
}
_CONVERSE_REPLY: Final[dict[str, JsonValue]] = {
    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 9, "outputTokens": 4, "totalTokens": 13},
    "metrics": {"latencyMs": 1},
}
OFFER: Final = "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"
ANSWER: Final = b"v=0\r\no=- 1 2 IN IP4 203.0.113.7\r\ns=-\r\nt=0 0\r\nm=audio 3478 UDP/TLS/RTP/SAVPF 111\r\n"
_CONFIG: Final = TypeAdapter(dict[str, JsonValue])
_BODY: Final = TypeAdapter(dict[str, JsonValue])

Endpoint = Literal["/v1/chat/completions", "/v1/messages", "/v1/responses"]
ENDPOINTS: Final[tuple[Endpoint, ...]] = ("/v1/chat/completions", "/v1/messages", "/v1/responses")

_GUARDRAIL_MODULE: Final = f'''from fastapi import HTTPException

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.common_utils.callback_utils import add_guardrail_to_applied_guardrails_header


def _spend_logs_metadata(data):
    bucket = data.setdefault("litellm_metadata" if "litellm_metadata" in data else "metadata", {{}})
    values = bucket.get("spend_logs_metadata") or {{}}
    bucket["spend_logs_metadata"] = values
    return values


class DecisionGuardrail(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        add_guardrail_to_applied_guardrails_header(data, self.guardrail_name)
        values = _spend_logs_metadata(data)
        tag = str(values.get("caller_tag", ""))
        blocked = tag.startswith("{BLOCK}")
        values["gr_decision"] = ("block:" if blocked else "allow:") + tag
        values["gr_detail"] = {{"rule": "pii", "score": 0.5}}
        values["gr_private"] = "private:" + tag
        if blocked:
            raise HTTPException(status_code=400, detail={{"error": "blocked by the decision guardrail"}})
        return data


class PostCallDecisionGuardrail(CustomGuardrail):
    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        add_guardrail_to_applied_guardrails_header(data, self.guardrail_name)
        values = _spend_logs_metadata(data)
        values["post_decision"] = "passed:" + str(values.get("caller_tag", ""))
        return response


class ClearingGuardrail(CustomGuardrail):
    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        values = _spend_logs_metadata(data)
        tag = str(values.get("caller_tag", ""))
        if tag.startswith("{CLEAR}"):
            values.pop("gr_detail", None)
            values["gr_decision"] = ""
            values["post_decision"] = "cleared:" + tag
        return response


class StreamEndGuardrail(CustomGuardrail):
    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
        async for chunk in response:
            yield chunk
        values = _spend_logs_metadata(request_data)
        tag = str(values.get("caller_tag", ""))
        if tag.startswith("{STREAM_END}"):
            values["stream_decision"] = "streamed:" + tag


class McpDecisionGuardrail(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if call_type != "call_mcp_tool":
            return data
        text = str((data.get("mcp_arguments") or {{}}).get("text", ""))
        if text.startswith("{BLANK}"):
            _spend_logs_metadata(data).update({{"gr_decision": "", "gr_detail": {{"rule": "mcp"}}}})
            return data
        blocked = text.startswith("{BLOCK}")
        decided = {{"gr_decision": ("block:" if blocked else "allow:") + text, "gr_detail": {{"rule": "mcp"}}}}
        if text.startswith("{RETURNED}"):
            metadata = dict(data.get("metadata") or {{}})
            metadata["spend_logs_metadata"] = {{**(metadata.get("spend_logs_metadata") or {{}}), **decided}}
            return {{**data, "metadata": metadata}}
        _spend_logs_metadata(data).update(decided)
        if blocked:
            raise HTTPException(status_code=400, detail={{"error": "blocked by the MCP decision guardrail"}})
        return data


class McpResultGuardrail(CustomGuardrail):
    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        texts = [str(text) for text in inputs.get("texts") or []]
        if any("{RESULT}" in text or '"artifacts"' in text for text in texts):
            _spend_logs_metadata(request_data)["post_decision"] = "result-checked"
        return inputs
'''


def _json_reply(value: Mapping[str, JsonValue]) -> Reply:
    return Reply(body=json.dumps(value).encode())


def _file_object(file_id: str) -> dict[str, JsonValue]:
    return {
        "id": file_id,
        "object": "file",
        "bytes": 1,
        "created_at": 1,
        "filename": "batch.jsonl",
        "purpose": "batch",
        "status": "processed",
    }


def _file_read_reply(request: Request, path: str) -> Reply | None:
    if "/files/" not in path:
        return None
    file_id: Final = path.split("/files/", 1)[1].split("/", 1)[0]
    if request.method == "DELETE" and FAIL_LATER in file_id:
        return openai_error(500)
    if request.method == "DELETE":
        return _json_reply({"id": file_id, "object": "file", "deleted": True})
    if path.endswith("/content"):
        return Reply(content_type="application/octet-stream", body=b"{}\n")
    return _json_reply(_file_object(file_id))


_NON_CHAT_REPLIES: Final[Mapping[str, Callable[[], Reply]]] = {
    "/embeddings": lambda: _json_reply(
        {
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }
    ),
    "/images/generations": lambda: _json_reply({"created": 1, "data": [{"b64_json": "aGk="}]}),
    "/realtime/client_secrets": lambda: _json_reply(_REALTIME_SECRET),
    "/realtime/transcription_sessions": lambda: _json_reply(_REALTIME_SECRET),
    "/realtime/calls": lambda: Reply(status=201, body=ANSWER, content_type="application/sdp"),
    "/converse": lambda: _json_reply(_CONVERSE_REPLY),
    "/audio/speech": lambda: Reply(content_type="audio/mpeg", body=b"ID3integration"),
    "/audio/transcriptions": lambda: _json_reply({"text": "ok"}),
    "/moderations": lambda: _json_reply(
        {
            "id": "modr-" + uuid.uuid4().hex,
            "model": "omni-moderation-latest",
            "results": [{"flagged": False, "categories": {}, "category_scores": {}}],
        }
    ),
    "/rerank": lambda: _json_reply(
        {
            "id": "rerank-" + uuid.uuid4().hex,
            "results": [{"index": 0, "relevance_score": 0.9}],
            "meta": {"billed_units": {"search_units": 1}},
        }
    ),
    "/files": lambda: _json_reply(_file_object("file-" + uuid.uuid4().hex)),
    "/fine_tuning/jobs": lambda: _json_reply({"object": "list", "data": [], "has_more": False}),
    "/batches": lambda: _json_reply(
        {
            "id": "batch_" + uuid.uuid4().hex,
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "input_file_id": "file-integration",
            "completion_window": "24h",
            "status": "validating",
            "created_at": 1,
            "request_counts": {"total": 1, "completed": 0, "failed": 0},
        }
    ),
}


def _provider(request: Request) -> Reply:
    if FAIL_UPSTREAM.encode() in request.body or FAIL_UPSTREAM in request.target:
        return openai_error(500)
    if BAD_JSON.encode() in request.body:
        return Reply(body=b"not json")
    path: Final = request.target.split("?", 1)[0]
    if path.endswith("/files") and FAIL_LATER.encode() in request.body:
        return _json_reply(_file_object("file-" + FAIL_LATER + uuid.uuid4().hex))
    if path.endswith("/batches") and FAIL_LATER.encode() in request.body:
        return _json_reply(
            {
                **_BODY.validate_json(_NON_CHAT_REPLIES["/batches"]().body),
                "id": "batch_" + FAIL_LATER + uuid.uuid4().hex,
            }
        )
    if path.endswith("/cancel") and FAIL_LATER in path:
        return openai_error(500)
    if path.endswith("/cancel"):
        return _json_reply(
            {
                "id": path.rsplit("/", 2)[-2],
                "object": "batch",
                "endpoint": "/v1/chat/completions",
                "input_file_id": "file-integration",
                "completion_window": "24h",
                "status": "cancelling",
                "created_at": 1,
            }
        )
    file_read: Final = _file_read_reply(request, path)
    if file_read is not None:
        return file_read
    for suffix, reply in _NON_CHAT_REPLIES.items():
        if path.endswith(suffix):
            return reply()
    if not request.body:
        return openai_error(404)
    body: Final = _BODY.validate_json(request.body)
    stream: Final = body.get("stream") is True
    if path.endswith("/responses"):
        return responses_reply("resp_" + uuid.uuid4().hex, "gpt-4o-mini", "ok", stream=stream)
    return chat_reply("chatcmpl-" + uuid.uuid4().hex, "gpt-4o-mini", "ok", stream=stream)


def _write_config(directory: Path, sink: str, keys: tuple[str, ...] | None, upstream: str) -> Path:
    module: Final = "decision_guardrails_" + uuid.uuid4().hex
    (directory / f"{module}.py").write_text(_GUARDRAIL_MODULE)
    config: Final = _CONFIG.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    settings: Final = _CONFIG.validate_python(config.get("litellm_settings", {}))
    general: Final = _CONFIG.validate_python(config.get("general_settings", {}))
    configured: Final = {
        **config,
        "general_settings": {
            **general,
            "artifacts_enabled": True,
            "pass_through_endpoints": [
                {"path": PASS_THROUGH_ROUTE, "target": upstream + "/v1/chat/completions", "auth": True}
            ],
        },
        "litellm_settings": {
            **settings,
            "callbacks": ["otel"],
            "responses": {"background_mode": {"polling_via_cache": "all"}},
        },
        "callback_settings": {
            "otel": {
                "exporter": "http/json",
                "endpoint": sink,
                "use_simple_processor": True,
                **({} if keys is None else {"server_span_metadata_keys": list(keys)}),
            }
        },
        "guardrails": [
            {
                "guardrail_name": DECISION_GUARDRAIL,
                "litellm_params": {
                    "guardrail": f"{module}.DecisionGuardrail",
                    "mode": "pre_call",
                    "default_on": True,
                },
            },
            {
                "guardrail_name": POST_CALL_GUARDRAIL,
                "litellm_params": {"guardrail": f"{module}.PostCallDecisionGuardrail", "mode": "post_call"},
            },
            {
                "guardrail_name": "clearing-guardrail",
                "litellm_params": {"guardrail": f"{module}.ClearingGuardrail", "mode": "post_call", "default_on": True},
            },
            {
                "guardrail_name": "mcp-decision-guardrail",
                "litellm_params": {
                    "guardrail": f"{module}.McpDecisionGuardrail",
                    "mode": "pre_mcp_call",
                    "default_on": True,
                },
            },
            {
                "guardrail_name": "mcp-result-guardrail",
                "litellm_params": {
                    "guardrail": f"{module}.McpResultGuardrail",
                    "mode": "post_mcp_call",
                    "default_on": True,
                },
            },
            {
                "guardrail_name": "stream-end-guardrail",
                "litellm_params": {
                    "guardrail": f"{module}.StreamEndGuardrail",
                    "mode": "post_call",
                    "default_on": True,
                },
            },
        ],
    }
    path: Final = directory / f"otel-server-span-metadata-keys-{uuid.uuid4().hex}.yaml"
    path.write_text(yaml.safe_dump(configured))
    return path


def _request_body(endpoint: Endpoint, model: str, prompt: str, stream: bool) -> dict[str, JsonValue]:
    if endpoint == "/v1/responses":
        return {"model": model, "input": prompt, "stream": stream}
    messages: Final[list[JsonValue]] = [{"role": "user", "content": prompt}]
    if endpoint == "/v1/messages":
        return {"model": model, "max_tokens": 16, "messages": messages, "stream": stream}
    return {"model": model, "messages": messages, "stream": stream, "num_retries": 0}


@dataclass(frozen=True, slots=True)
class Route:
    name: str
    path: str
    model: Callable[[str], dict[str, JsonValue]] | None
    body: Callable[[str, str], dict[str, JsonValue]]
    files: Callable[[str], dict[str, tuple[str, bytes, str]]] | None = None
    guardrail_sees_caller_values: bool = True
    key_fields: Mapping[str, JsonValue] | None = None

    def send(self, proxy: Gateway, headers: Mapping[str, str], model: str, text: str) -> httpx.Response:
        path: Final = self.path.format(model=model)
        if self.files is None:
            return proxy.client.post(path, json=self.body(model, text), headers=dict(headers))
        return proxy.client.post(path, data=self.body(model, text), files=self.files(text), headers=dict(headers))

    def expected(self, tag: str) -> dict[str, JsonValue]:
        return {CALLER_TAG: tag, DECISION: "allow:" + (tag if self.guardrail_sees_caller_values else ""), RULE: "pii"}


def _chat_body(model: str, text: str) -> dict[str, JsonValue]:
    return {"model": model, "messages": [{"role": "user", "content": text}]}


def _openai_model(name: str) -> Callable[[str], dict[str, JsonValue]]:
    return lambda upstream: {"model": "openai/" + name, "api_base": upstream + "/v1"}


def _batch_line(text: str) -> bytes:
    return json.dumps(
        {"custom_id": "r1", "method": "POST", "url": "/v1/chat/completions", "body": _chat_body("gpt-4o-mini", text)}
    ).encode()


def _realtime_body(model: str, text: str) -> dict[str, JsonValue]:
    return {"model": model}


def _bedrock_model(upstream: str) -> dict[str, JsonValue]:
    return {
        "model": "bedrock/" + BEDROCK_MODEL,
        "api_base": upstream,
        "aws_access_key_id": "AKIASYNTHETICPROVIDER",
        "aws_secret_access_key": "synthetic-provider-secret",
        "aws_region_name": "us-east-1",
    }


def _converse_body(model: str, text: str) -> dict[str, JsonValue]:
    return {"messages": [{"role": "user", "content": [{"text": text}]}]}


BEDROCK_CONVERSE: Final = Route(
    "bedrock pass-through", "/bedrock/model/{model}/converse", _bedrock_model, _converse_body
)


ROUTES: Final = (
    Route(
        "embeddings", "/v1/embeddings", _openai_model("text-embedding-3-small"), lambda m, t: {"model": m, "input": t}
    ),
    Route("images", "/v1/images/generations", _openai_model("dall-e-2"), lambda m, t: {"model": m, "prompt": t}),
    Route(
        "speech", "/v1/audio/speech", _openai_model("tts-1"), lambda m, t: {"model": m, "input": t, "voice": "alloy"}
    ),
    Route(
        "transcriptions",
        "/v1/audio/transcriptions",
        _openai_model("whisper-1"),
        lambda m, t: {"model": m},
        files=lambda t: {"file": ("speech.wav", b"RIFF" + t.encode(), "audio/wav")},
    ),
    Route(
        "moderations", "/v1/moderations", _openai_model("omni-moderation-latest"), lambda m, t: {"model": m, "input": t}
    ),
    Route(
        "rerank",
        "/v1/rerank",
        lambda upstream: {"model": "cohere/rerank-english-v3.0", "api_base": upstream},
        lambda m, t: {"model": m, "query": t, "documents": ["a", "b"]},
    ),
    Route(
        "files",
        "/v1/files",
        _openai_model("gpt-4o-mini"),
        lambda m, t: {"purpose": "batch", "model": m},
        files=lambda t: {"file": ("batch.jsonl", _batch_line(t), "application/jsonl")},
    ),
    Route(
        "batches",
        "/v1/batches",
        _openai_model("gpt-4o-mini"),
        lambda m, t: {
            "input_file_id": "file-" + t,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "model": m,
        },
    ),
    Route("realtime client secret", "/v1/realtime/client_secrets", _openai_model("gpt-realtime"), _realtime_body),
    Route(
        "realtime transcription session",
        "/v1/realtime/transcription_sessions",
        _openai_model("gpt-4o-transcribe"),
        _realtime_body,
    ),
    Route(
        "openai pass-through",
        "/openai/v1/chat/completions",
        None,
        lambda m, t: _chat_body("gpt-4o-mini", t),
        guardrail_sees_caller_values=False,
    ),
    Route(
        "pass-through",
        PASS_THROUGH_ROUTE,
        None,
        lambda m, t: _chat_body("gpt-4o-mini", t),
        guardrail_sees_caller_values=False,
        key_fields={"allowed_passthrough_routes": [PASS_THROUGH_ROUTE]},
    ),
    BEDROCK_CONVERSE,
)
FILES_ROUTE: Final = next(route for route in ROUTES if route.name == "files")
BATCHES_ROUTE: Final = next(route for route in ROUTES if route.name == "batches")
READS: Final = (
    "file retrieve",
    "file content",
    "file delete",
    "fine-tuning list",
    "apply guardrail",
    "background responses",
)
POST_CALL_ROUTES: Final = tuple(
    route for route in ROUTES if route.name in ("embeddings", "images", "files", "batches", "bedrock pass-through")
)


@dataclass(frozen=True, slots=True)
class Sent:
    response: httpx.Response
    trace_id: str


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    sink: str
    upstream: Wire

    def send(
        self,
        key: str,
        model: str,
        caller_tag: str,
        *,
        endpoint: Endpoint = "/v1/chat/completions",
        stream: bool = False,
        prompt: str = "hi",
        guardrails: tuple[str, ...] = (),
        extra_metadata: Mapping[str, JsonValue] | None = None,
    ) -> Sent:
        """One request whose caller sets ``spend_logs_metadata.caller_tag``, in the body on chat completions and in
        the ``x-litellm-spend-logs-metadata`` header on the endpoints whose body has no free-form metadata."""
        trace_id: Final = uuid.uuid4().hex
        spend_logs_metadata: Final[dict[str, JsonValue]] = {
            "caller_tag": caller_tag,
            "caller_private": "unlisted",
            **(extra_metadata or {}),
        }
        in_body: Final = endpoint == "/v1/chat/completions"
        response: Final = self.proxy.request(
            "POST",
            endpoint,
            {
                **_request_body(endpoint, model, prompt, stream),
                **({"metadata": {"spend_logs_metadata": spend_logs_metadata}} if in_body else {}),
                **({"guardrails": list(guardrails)} if guardrails else {}),
            },
            key=key,
            headers={
                "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01",
                **({} if in_body else {"x-litellm-spend-logs-metadata": json.dumps(spend_logs_metadata)}),
            },
        )
        return Sent(response, trace_id)

    def send_route(
        self, route: Route, key: str, model: str, caller_tag: str, text: str, forged_decision: str | None = None
    ) -> Sent:
        trace_id: Final = uuid.uuid4().hex
        forged: Final[dict[str, JsonValue]] = {} if forged_decision is None else {"gr_decision": forged_decision}
        headers: Final = {
            "Authorization": f"Bearer {key}",
            "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01",
            "x-litellm-spend-logs-metadata": json.dumps(
                {"caller_tag": caller_tag, "caller_private": "unlisted", **forged}
            ),
        }
        sent: Final = route.send(self.proxy, headers, model, text)
        return Sent(sent, trace_id)

    def spans(self, since: int, trace_id: str, *, with_model_call: bool = True) -> tuple[Span, ...]:
        return eventually(
            lambda: spans_for_trace(recorded_spans(self.sink, since)[1], trace_id),
            lambda found: bool(_server_spans(found)) and (not with_model_call or bool(_model_call_spans(found))),
            seconds=40,
        )


def _server_spans(spans: tuple[Span, ...]) -> tuple[Span, ...]:
    return tuple(span for span in spans if span["kind"] == SERVER_KIND)


def _model_call_spans(spans: tuple[Span, ...]) -> tuple[Span, ...]:
    return tuple(span for span in spans if "gen_ai.operation.name" in span["attributes"])


def _stamped(span: Span) -> dict[str, JsonValue]:
    return {name: value for name, value in span["attributes"].items() if "spend_logs_metadata" in name}


def _stamped_off_the_server_span(spans: tuple[Span, ...]) -> list[tuple[str, dict[str, JsonValue]]]:
    return [(span["name"], _stamped(span)) for span in spans if span["kind"] != SERVER_KIND and _stamped(span)]


def _leaked(spans: tuple[Span, ...], *markers: str) -> list[tuple[str, str]]:
    return [
        (span["name"], name)
        for span in spans
        for name, value in span["attributes"].items()
        if any(marker in json.dumps(value) for marker in markers)
    ]


@contextmanager
def _owned_rig(directory: Path, keys: tuple[str, ...] | None) -> Iterator[Rig]:
    with (
        wire_server(answering_model_discovery(_provider)) as upstream,
        owned_sinks(directory / "sinks") as sinks,
        gateway_from_environment() as gateway,
        owned_proxy_process(
            gateway,
            directory,
            {
                "LITELLM_OTEL_V2": "1",
                "NO_PROXY": "127.0.0.1,localhost",
                "OPENAI_API_BASE": upstream.url,
                "OPENAI_API_KEY": "integration-provider-key",
            },
            config=_write_config(directory, sinks.operator, keys, upstream.url),
            remove_environment=(
                "OTEL_ENDPOINT",
                "OTEL_EXPORTER",
                "OTEL_EXPORTER_OTLP_ENDPOINT",
                "LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS",
                "LITELLM_OTEL_BAGGAGE_METADATA_KEYS",
            ),
            workers=2,
        ) as owned,
    ):
        yield Rig(owned.gateway, sinks.operator, upstream)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with _owned_rig(tmp_path_factory.mktemp("otel-server-span-metadata-keys"), LISTED_KEYS) as owned:
        yield owned


@pytest.fixture(scope="module")
def unlisted_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with _owned_rig(tmp_path_factory.mktemp("otel-server-span-metadata-unlisted"), None) as owned:
        yield owned


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_caller_and_guardrail_values_are_on_the_server_span_only(rig: Rig, endpoint: Endpoint, stream: bool) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send(key, model, tag, endpoint=endpoint, stream=stream)
        assert sent.response.status_code == 200, sent.response.text
        assert DECISION_GUARDRAIL in sent.response.headers.get(APPLIED_GUARDRAILS_HEADER, ""), sent.response.headers
        spans: Final = rig.spans(since, sent.trace_id)

    assert [_stamped(span) for span in _server_spans(spans)] == [
        {CALLER_TAG: tag, DECISION: "allow:" + tag, RULE: "pii"}
    ], [(span["name"], sorted(span["attributes"])) for span in spans]
    assert _stamped_off_the_server_span(spans) == []
    assert _leaked(spans, "private:" + tag, "unlisted") == []


def test_post_call_guardrail_value_is_on_the_server_span(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send(key, model, tag, guardrails=(POST_CALL_GUARDRAIL,))
        assert sent.response.status_code == 200, sent.response.text
        assert POST_CALL_GUARDRAIL in sent.response.headers.get(APPLIED_GUARDRAILS_HEADER, ""), sent.response.headers
        spans: Final = rig.spans(since, sent.trace_id)

    assert [_stamped(span) for span in _server_spans(spans)] == [
        {CALLER_TAG: tag, DECISION: "allow:" + tag, RULE: "pii", POST_DECISION: "passed:" + tag}
    ], [(span["name"], sorted(span["attributes"])) for span in spans]


def test_caller_dotted_key_never_replaces_the_nested_value_a_guardrail_wrote(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send(key, model, tag, extra_metadata={"gr_detail": "caller", "gr_detail.rule": "forged"})
        assert sent.response.status_code == 200, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id)

    assert [_stamped(span) for span in _server_spans(spans)] == [
        {CALLER_TAG: tag, DECISION: "allow:" + tag, RULE: "pii"}
    ], [(span["name"], sorted(span["attributes"])) for span in spans]


def test_request_refused_at_auth_carries_none_of_the_caller_values(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send("sk-" + uuid.uuid4().hex, model, tag)
        assert sent.response.status_code == 401, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id, with_model_call=False)

    assert [(span["name"], _stamped(span)) for span in spans if _stamped(span)] == []


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_blocked_request_carries_the_decision_that_blocked_it(rig: Rig, endpoint: Endpoint) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        tag: Final = BLOCK + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send(key, model, tag, endpoint=endpoint)
        assert sent.response.status_code == 400, sent.response.text
        assert "blocked by the decision guardrail" in sent.response.text, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id, with_model_call=False)

    assert [_stamped(span) for span in _server_spans(spans)] == [
        {CALLER_TAG: tag, DECISION: "block:" + tag, RULE: "pii"}
    ], [(span["name"], sorted(span["attributes"])) for span in spans]


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_failed_provider_call_keeps_the_values_on_the_server_span(rig: Rig, stream: bool) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send(key, model, tag, stream=stream, prompt=FAIL_UPSTREAM + tag)
        assert sent.response.status_code >= 500, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id)

    assert [_stamped(span) for span in _server_spans(spans)] == [
        {CALLER_TAG: tag, DECISION: "allow:" + tag, RULE: "pii"}
    ], [(span["name"], sorted(span["attributes"])) for span in spans]


def test_a_long_value_is_stamped_whole(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        tag: Final = uuid.uuid4().hex.ljust(2048, "x")
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send(key, model, tag)
        assert sent.response.status_code == 200, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id)

    assert [_stamped(span) for span in _server_spans(spans)] == [
        {CALLER_TAG: tag, DECISION: "allow:" + tag, RULE: "pii"}
    ], [(span["name"], sorted(span["attributes"])) for span in spans]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_a_value_a_post_call_guardrail_removes_or_empties_stays_off_the_server_span(
    rig: Rig, endpoint: Endpoint
) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        tag: Final = CLEAR + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send(key, model, tag, endpoint=endpoint)
        assert sent.response.status_code == 200, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id)

    assert [_stamped(span) for span in _server_spans(spans)] == [{CALLER_TAG: tag, POST_DECISION: "cleared:" + tag}], [
        (span["name"], sorted(span["attributes"])) for span in spans
    ]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_a_value_a_guardrail_writes_at_the_end_of_the_stream_is_on_the_server_span(
    rig: Rig, endpoint: Endpoint
) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        tag: Final = STREAM_END + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send(key, model, tag, endpoint=endpoint, stream=True)
        assert sent.response.status_code == 200, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id)

    assert [_stamped(span) for span in _server_spans(spans)] == [
        {CALLER_TAG: tag, DECISION: "allow:" + tag, RULE: "pii", STREAM_DECISION: "streamed:" + tag}
    ], [(span["name"], sorted(span["attributes"])) for span in spans]


def test_a_stream_the_client_leaves_after_its_first_chunk_carries_the_values_it_started_with(rig: Rig) -> None:
    tag: Final = STALL + uuid.uuid4().hex
    gate: Final = threading.Event()

    def stalls_after_the_first_chunk(request: Request) -> Reply:
        return Reply(
            content_type="text/event-stream",
            chunks=chat_stream("chatcmpl-" + uuid.uuid4().hex, "gpt-4o-mini", "ok"),
            gate_after_first=gate,
        )

    with wire_server(answering_model_discovery(stalls_after_the_first_chunk)) as stalling:
        try:
            spans: Final = _leave_a_stream_after_its_first_chunk(rig, stalling.url, tag)
        finally:
            gate.set()

    assert [_stamped(span) for span in _server_spans(spans)] == [
        {CALLER_TAG: tag, DECISION: "allow:" + tag, RULE: "pii"}
    ], [(span["name"], sorted(span["attributes"])) for span in spans]


def _leave_a_stream_after_its_first_chunk(rig: Rig, upstream: str, tag: str) -> tuple[Span, ...]:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=upstream + "/v1")
        key: Final = scenario.key()
        trace_id: Final = uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        with rig.proxy.client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                **_request_body("/v1/chat/completions", model, tag, True),
                "metadata": {"spend_logs_metadata": {"caller_tag": tag}},
            },
            headers={"Authorization": f"Bearer {key}", "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01"},
        ) as response:
            assert response.status_code == 200
            assert next(response.iter_raw())
        return rig.spans(since, trace_id, with_model_call=False)


def _route_model(scenario: Scenario, route: Route, upstream: str) -> str:
    return "" if route.model is None else scenario.model(**route.model(upstream))


def _failing(upstream: str, fails: bool) -> str:
    return upstream + "/" + FAIL_UPSTREAM + uuid.uuid4().hex if fails else upstream


@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
@pytest.mark.parametrize("route", ROUTES, ids=lambda route: route.name)
def test_every_route_stamps_the_values_its_guardrails_left(rig: Rig, route: Route, fails: bool) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = _route_model(scenario, route, _failing(rig.upstream.url, fails))
        key: Final = scenario.key(**(route.key_fields or {}))
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send_route(
            route, key, model, tag, (FAIL_UPSTREAM if fails else "hi ") + tag, forged_decision="forged:" + tag
        )
        assert (sent.response.status_code >= 400) == fails, (sent.response.status_code, sent.response.text)
        spans: Final = rig.spans(since, sent.trace_id, with_model_call=False)

    assert [_stamped(span) for span in _server_spans(spans)] == [route.expected(tag)], [
        (span["name"], sorted(span["attributes"])) for span in spans
    ]
    assert _stamped_off_the_server_span(spans) == []


def _send_read(rig: Rig, scenario: Scenario, read: str, tag: str) -> Sent:
    key: Final = rig.proxy.key if read == "apply guardrail" else scenario.key()
    model: Final = scenario.model(**_openai_model("gpt-4o-mini")(rig.upstream.url))
    trace_id: Final = uuid.uuid4().hex
    headers: Final = {
        "Authorization": f"Bearer {key}",
        "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01",
        "x-litellm-spend-logs-metadata": json.dumps({"caller_tag": tag, "caller_private": "unlisted"}),
    }
    if read == "apply guardrail":
        body: Final[dict[str, JsonValue]] = {"guardrail_name": DECISION_GUARDRAIL, "text": "hi " + tag}
        return Sent(rig.proxy.client.post("/guardrails/apply_guardrail", json=body, headers=headers), trace_id)
    if read == "background responses":
        queued: Final[dict[str, JsonValue]] = {"model": model, "input": "hi " + tag, "background": True}
        return Sent(rig.proxy.client.post("/v1/responses", json=queued, headers=headers), trace_id)
    if read == "fine-tuning list":
        listed: Final = rig.proxy.client.get(
            "/v1/fine_tuning/jobs", params={"target_model_names": model}, headers=headers
        )
        return Sent(listed, trace_id)
    created: Final = rig.send_route(FILES_ROUTE, key, model, tag, "hi " + tag)
    assert created.response.status_code == 200, created.response.text
    path: Final = "/v1/files/" + str(created.response.json()["id"])
    if read == "file delete":
        return Sent(rig.proxy.client.delete(path, params={"model": model}, headers=headers), trace_id)
    suffix: Final = "/content" if read == "file content" else ""
    return Sent(rig.proxy.client.get(path + suffix, params={"model": model}, headers=headers), trace_id)


@pytest.mark.parametrize("read", READS)
def test_a_route_with_no_post_call_step_stamps_the_values_its_pre_call_guardrails_left(rig: Rig, read: str) -> None:
    with rig.proxy.scenario() as scenario:
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = _send_read(rig, scenario, read, tag)
        assert sent.response.status_code == 200, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id, with_model_call=False)

    assert [_stamped(span) for span in _server_spans(spans)] == [FILES_ROUTE.expected(tag)], [
        (span["name"], sorted(span["attributes"])) for span in spans
    ]
    assert _stamped_off_the_server_span(spans) == []


def _forging_headers(key: str, trace_id: str, tag: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {key}",
        "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01",
        "x-litellm-spend-logs-metadata": json.dumps({"caller_tag": tag, "gr_decision": "forged:" + tag}),
    }


@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
def test_a_batch_cancel_keeps_the_guardrails_values_over_a_forged_header(rig: Rig, fails: bool) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(**_openai_model("gpt-4o-mini")(rig.upstream.url))
        key: Final = scenario.key()
        tag: Final = "tag-" + uuid.uuid4().hex
        created: Final = rig.send_route(BATCHES_ROUTE, key, model, tag, (FAIL_LATER if fails else "hi ") + tag)
        assert created.response.status_code == 200, created.response.text
        trace_id: Final = uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        response: Final = rig.proxy.client.post(
            "/v1/batches/" + str(created.response.json()["id"]) + "/cancel",
            headers=_forging_headers(key, trace_id, tag),
        )
        assert (response.status_code >= 500) == fails, response.text
        spans: Final = rig.spans(since, trace_id, with_model_call=False)

    assert [_stamped(span) for span in _server_spans(spans)] == [FILES_ROUTE.expected(tag)], [
        (span["name"], sorted(span["attributes"])) for span in spans
    ]


def test_a_failed_file_delete_keeps_the_guardrails_values_over_a_forged_header(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(**_openai_model("gpt-4o-mini")(rig.upstream.url))
        key: Final = scenario.key()
        tag: Final = "tag-" + uuid.uuid4().hex
        created: Final = rig.send_route(FILES_ROUTE, key, model, tag, FAIL_LATER + tag)
        assert created.response.status_code == 200, created.response.text
        trace_id: Final = uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        response: Final = rig.proxy.client.delete(
            "/v1/files/" + str(created.response.json()["id"]),
            params={"model": model},
            headers=_forging_headers(key, trace_id, tag),
        )
        assert response.status_code >= 500, response.text
        spans: Final = rig.spans(since, trace_id, with_model_call=False)

    assert [_stamped(span) for span in _server_spans(spans)] == [FILES_ROUTE.expected(tag)], [
        (span["name"], sorted(span["attributes"])) for span in spans
    ]


@pytest.mark.parametrize("route", POST_CALL_ROUTES, ids=lambda route: route.name)
def test_a_post_call_removal_holds_on_every_route_with_a_post_call_step(rig: Rig, route: Route) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = _route_model(scenario, route, rig.upstream.url)
        key: Final = scenario.key(**(route.key_fields or {}))
        tag: Final = CLEAR + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send_route(route, key, model, tag, "hi " + tag)
        assert sent.response.status_code == 200, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id, with_model_call=False)

    assert [_stamped(span) for span in _server_spans(spans)] == [{CALLER_TAG: tag, POST_DECISION: "cleared:" + tag}], [
        (span["name"], sorted(span["attributes"])) for span in spans
    ]


def test_a_router_model_pass_through_answered_with_unparsable_json_stamps_the_values(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = _route_model(scenario, BEDROCK_CONVERSE, rig.upstream.url)
        key: Final = scenario.key()
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send_route(BEDROCK_CONVERSE, key, model, tag, BAD_JSON + tag)
        assert sent.response.status_code == 200, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id, with_model_call=False)

    assert [_stamped(span) for span in _server_spans(spans)] == [BEDROCK_CONVERSE.expected(tag)], [
        (span["name"], sorted(span["attributes"])) for span in spans
    ]


@pytest.mark.parametrize(
    "tag_prefix,offer_suffix,decision",
    [("tag-", "", "allow:"), (BLOCK, "", "block:"), ("tag-", "a=x-" + FAIL_UPSTREAM + "\r\n", "allow:")],
    ids=["answered", "blocked", "upstream fails"],
)
def test_realtime_call_redeemed_with_a_minted_secret_stamps_the_values(
    rig: Rig, tag_prefix: str, offer_suffix: str, decision: str
) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(model="openai/gpt-realtime", api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        minted: Final = rig.proxy.request("POST", "/v1/realtime/client_secrets", {"model": model}, key=key)
        assert minted.status_code == 200, minted.text
        tag: Final = tag_prefix + uuid.uuid4().hex
        trace_id: Final = uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        answered: Final = rig.proxy.client.post(
            "/v1/realtime/calls",
            content=(OFFER + offer_suffix).encode(),
            headers={
                "Content-Type": "application/sdp",
                "Authorization": "Bearer " + str(minted.json()["value"]),
                "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01",
                "x-litellm-spend-logs-metadata": json.dumps({"caller_tag": tag}),
            },
        )
        assert (answered.status_code == 201) == (decision == "allow:" and not offer_suffix), answered.text
        spans: Final = rig.spans(since, trace_id, with_model_call=False)

    assert [_stamped(span) for span in _server_spans(spans)] == [
        {CALLER_TAG: tag, DECISION: decision + tag, RULE: "pii"}
    ], [(span["name"], sorted(span["attributes"])) for span in spans]


def _agent_card(marker: str, url: str) -> dict[str, JsonValue]:
    return {
        "protocolVersion": "0.3",
        "name": marker,
        "description": "Synthetic echo agent",
        "version": "1.0.0",
        "url": url + "/",
        "capabilities": {"streaming": True},
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "skills": [],
    }


def _agent(request: Request) -> Reply:
    if request.method == "GET":
        marker: Final = "span-metadata-agent"
        host: Final = next((value for name, value in request.headers.items() if name.lower() == "host"), "")
        return _json_reply(_agent_card(marker, "http://" + host))
    if FAIL_UPSTREAM.encode() in request.body:
        return Reply(status=500, body=b'{"error": "agent down"}')
    body: Final = json.loads(request.body)
    message: Final = {
        "jsonrpc": "2.0",
        "id": body["id"],
        "result": {"kind": "message", "role": "agent", "messageId": "out", "parts": [{"kind": "text", "text": "ok"}]},
    }
    if body["method"] == "message/stream":
        return Reply(content_type="text/event-stream", body=b"data: " + json.dumps(message).encode() + b"\n\n")
    return _json_reply(message)


@pytest.mark.parametrize(
    "method,fails",
    [("message/send", False), ("message/stream", False), ("message/send", True)],
    ids=["send", "stream", "failure"],
)
def test_a2a_call_stamps_the_values_its_guardrails_left(rig: Rig, method: str, fails: bool) -> None:
    marker: Final = "span-metadata-agent-" + uuid.uuid4().hex
    with wire_server(_agent) as agent, rig.proxy.scenario() as scenario:
        created: Final = rig.proxy.request(
            "POST", "/v1/agents", {"agent_name": marker, "agent_card_params": _agent_card(marker, agent.url)}
        )
        assert created.status_code == 200, created.text
        identity: Final = created.json()["agent_id"]
        scenario.cleanups.callback(rig.proxy.request, "DELETE", f"/v1/agents/{identity}")
        key: Final = scenario.key()
        tag: Final = "tag-" + uuid.uuid4().hex
        trace_id: Final = uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        response: Final = rig.proxy.request(
            "POST",
            f"/a2a/{identity}",
            {
                "jsonrpc": "2.0",
                "id": marker,
                "method": method,
                "params": {
                    "message": {
                        "kind": "message",
                        "role": "user",
                        "messageId": marker + "-in",
                        "parts": [{"kind": "text", "text": (FAIL_UPSTREAM if fails else "hi ") + tag}],
                    }
                },
            },
            key=key,
            headers={
                "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01",
                "x-litellm-spend-logs-metadata": json.dumps({"caller_tag": tag}),
            },
        )
        assert response.status_code == (500 if fails else 200), response.text
        assert ('"error"' in response.text) == fails, response.text
        spans: Final = rig.spans(since, trace_id, with_model_call=False)

    assert [_stamped(span) for span in _server_spans(spans)] == [
        {CALLER_TAG: tag, DECISION: "allow:" + tag, RULE: "pii"}
    ], [(span["name"], sorted(span["attributes"])) for span in spans]


@dataclass(frozen=True, slots=True)
class Socket:
    name: str
    path: str
    upstream_model: str
    first_frame: Callable[[str], str | None]
    open_guardrails: bool

    def expected(self, tag: str) -> dict[str, JsonValue]:
        if not self.open_guardrails:
            return {CALLER_TAG: tag}
        decision: Final = ("block:" if tag.startswith(BLOCK) else "allow:") + tag
        return {CALLER_TAG: tag, DECISION: decision, RULE: "pii"}


SOCKETS: Final = (
    Socket("realtime", "/v1/realtime", "gpt-realtime", lambda model: None, open_guardrails=True),
    Socket(
        "responses",
        "/v1/responses",
        "gpt-4o-mini",
        lambda model: json.dumps({"type": "response.create", "model": model, "input": "hi"}),
        open_guardrails=False,
    ),
)


async def _received(connection: websockets.ClientConnection, deadline: float) -> tuple[str, ...]:
    remaining: Final = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        return ()
    try:
        message: Final = await asyncio.wait_for(connection.recv(), remaining)
    except (websockets.ConnectionClosed, TimeoutError):
        return ()
    return (str(message), *await _received(connection, deadline))


async def _run_socket(url: str, headers: Mapping[str, str], frame: str | None) -> tuple[str, ...]:
    async with websockets.connect(url, additional_headers=dict(headers), open_timeout=10) as connection:
        if frame is not None:
            await connection.send(frame)
        return await _received(connection, asyncio.get_running_loop().time() + 30)


def _open_socket(rig: Rig, socket: Socket, key: str, model: str, tag: str) -> tuple[str, tuple[str, ...]]:
    trace_id: Final = uuid.uuid4().hex
    base: Final = str(rig.proxy.client.base_url).rstrip("/").replace("http", "ws", 1)
    received: Final = asyncio.run(
        _run_socket(
            f"{base}{socket.path}?model={model}",
            {
                "Authorization": f"Bearer {key}",
                "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01",
                "x-litellm-spend-logs-metadata": json.dumps({"caller_tag": tag, "caller_private": "unlisted"}),
            },
            socket.first_frame(model),
        )
    )
    return trace_id, received


@pytest.mark.parametrize("tag_prefix", ["tag-", BLOCK], ids=["allowed", "blocked"])
@pytest.mark.parametrize("socket", SOCKETS, ids=lambda socket: socket.name)
def test_a_websocket_carries_the_values_it_opened_with(rig: Rig, socket: Socket, tag_prefix: str) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(**_openai_model(socket.upstream_model)(rig.upstream.url))
        key: Final = scenario.key()
        tag: Final = tag_prefix + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        trace_id, received = _open_socket(rig, socket, key, model, tag)
        assert received, "the socket closed without telling the client why"
        spans: Final = rig.spans(since, trace_id, with_model_call=False)

    assert [_stamped(span) for span in _server_spans(spans)] == [socket.expected(tag)], [
        (span["name"], sorted(span["attributes"])) for span in spans
    ]
    assert _stamped_off_the_server_span(spans) == []


def _tool_call_post(spans: tuple[Span, ...]) -> Span | None:
    by_id: Final = {span["span_id"]: span for span in spans}
    found: Span | None = next(
        (span for span in spans if span["attributes"].get("mcp.method.name") == "tools/call"), None
    )
    while found is not None and not (found["kind"] == SERVER_KIND and found["name"].startswith("POST ")):
        found = by_id.get(found["parent_span_id"])
    return found


def _refusing_tool(params: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    return {"content": [{"type": "text", "text": "refused"}], "isError": True}


@pytest.mark.parametrize(
    ("tool", "tag_prefix"),
    [("echo", "tag-"), ("refuse", "tag-"), ("echo", BLOCK), ("echo", RETURNED), ("echo", BLANK), ("echo", RESULT)],
    ids=["echo", "refuse", "blocked", "returned", "blanked", "post-call"],
)
def test_mcp_tool_call_stamps_the_values_on_the_post_that_carries_it(rig: Rig, tool: str, tag_prefix: str) -> None:
    alias: Final = "spanmeta" + uuid.uuid4().hex[:8]
    with (
        scripted_peer(echo_tool("echo"), ScriptedTool("refuse", _refusing_tool)) as peer,
        rig.proxy.scenario() as scenario,
    ):
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        tag: Final = tag_prefix + uuid.uuid4().hex
        trace_id: Final = uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        caller: Final = McpCaller(
            rig.proxy,
            key,
            "server_mcp",
            alias,
            {
                "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01",
                "x-litellm-spend-logs-metadata": json.dumps({"caller_tag": tag, "gr_decision": "forged:" + tag}),
            },
        )
        response: Final = eventually(
            lambda: caller.rpc("tools/call", {"name": f"{alias}-{tool}", "arguments": {"text": tag}}),
            lambda answered: (
                answered.status_code == 200 and ('"result"' in answered.text or '"error"' in answered.text)
            ),
            seconds=30,
        )
        refused: Final = tool == "refuse" or tag_prefix == BLOCK
        assert ('"isError":true' in response.text.replace(" ", "") or '"error"' in response.text) == refused, (
            response.text
        )
        spans: Final = eventually(
            lambda: rig.spans(since, trace_id, with_model_call=False),
            lambda found: _tool_call_post(found) is not None,
            seconds=40,
        )

    carrier: Final = _tool_call_post(spans)
    assert carrier is not None
    decided: Final = (
        {CALLER_TAG: tag, RULE: "mcp"}
        if tag_prefix == BLANK
        else {CALLER_TAG: tag, DECISION: ("block:" if tag_prefix == BLOCK else "allow:") + tag, RULE: "mcp"}
    ) | ({POST_DECISION: "result-checked"} if tag_prefix == RESULT else {})
    stamps: Final = {span["span_id"]: _stamped(span) for span in _server_spans(spans)}
    assert stamps == {span_id: decided if span_id == carrier["span_id"] else {} for span_id in stamps}


def test_a_gateway_native_mcp_tool_call_stamps_the_values_the_request_brought(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario:
        key: Final = scenario.key(user_id=scenario.user())
        tag: Final = "tag-" + uuid.uuid4().hex
        trace_id: Final = uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        caller: Final = McpCaller(
            rig.proxy,
            key,
            "mcp",
            None,
            {
                "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01",
                "x-litellm-spend-logs-metadata": json.dumps({"caller_tag": tag, "gr_decision": "forged:" + tag}),
            },
        )
        outcome: Final = caller.call("litellm_list_artifacts", {"litellm_tool_target": "litellm_artifacts"})
        assert (outcome.status, outcome.error) == (200, None), outcome
        spans: Final = eventually(
            lambda: rig.spans(since, trace_id, with_model_call=False),
            lambda found: _tool_call_post(found) is not None,
            seconds=40,
        )

    carrier: Final = _tool_call_post(spans)
    assert carrier is not None
    stamps: Final = {span["span_id"]: _stamped(span) for span in _server_spans(spans)}
    assert stamps == {
        span_id: {CALLER_TAG: tag, DECISION: "allow:", RULE: "mcp", POST_DECISION: "result-checked"}
        if span_id == carrier["span_id"]
        else {}
        for span_id in stamps
    }


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_without_the_setting_no_span_carries_spend_logs_metadata(unlisted_rig: Rig, stream: bool) -> None:
    rig: Final = unlisted_rig
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send(key, model, tag, stream=stream)
        assert sent.response.status_code == 200, sent.response.text
        assert DECISION_GUARDRAIL in sent.response.headers.get(APPLIED_GUARDRAILS_HEADER, ""), sent.response.headers
        spans: Final = rig.spans(since, sent.trace_id)

    assert [(span["name"], _stamped(span)) for span in spans if _stamped(span)] == []
    assert _leaked(spans, tag) == []


@pytest.mark.parametrize("route", ROUTES, ids=lambda route: route.name)
def test_without_the_setting_no_route_stamps_spend_logs_metadata(unlisted_rig: Rig, route: Route) -> None:
    rig: Final = unlisted_rig
    with rig.proxy.scenario() as scenario:
        model: Final = _route_model(scenario, route, rig.upstream.url)
        key: Final = scenario.key(**(route.key_fields or {}))
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = rig.send_route(route, key, model, tag, "hi " + tag)
        assert sent.response.status_code == 200, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id, with_model_call=False)

    assert [(span["name"], _stamped(span)) for span in spans if _stamped(span)] == []


@pytest.mark.parametrize("read", READS)
def test_without_the_setting_no_route_with_no_post_call_step_stamps_spend_logs_metadata(
    unlisted_rig: Rig, read: str
) -> None:
    rig: Final = unlisted_rig
    with rig.proxy.scenario() as scenario:
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        sent: Final = _send_read(rig, scenario, read, tag)
        assert sent.response.status_code == 200, sent.response.text
        spans: Final = rig.spans(since, sent.trace_id, with_model_call=False)

    assert [(span["name"], _stamped(span)) for span in spans if _stamped(span)] == []


@pytest.mark.parametrize("socket", SOCKETS, ids=lambda socket: socket.name)
def test_without_the_setting_no_websocket_stamps_spend_logs_metadata(unlisted_rig: Rig, socket: Socket) -> None:
    rig: Final = unlisted_rig
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(**_openai_model(socket.upstream_model)(rig.upstream.url))
        key: Final = scenario.key()
        tag: Final = "tag-" + uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        trace_id, received = _open_socket(rig, socket, key, model, tag)
        assert received, "the socket closed without telling the client why"
        spans: Final = rig.spans(since, trace_id, with_model_call=False)

    assert [(span["name"], _stamped(span)) for span in spans if _stamped(span)] == []
