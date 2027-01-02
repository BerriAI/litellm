import asyncio
import json
import re
import socket
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final

import anthropic
import httpx2 as httpx
import openai
import pytest
import yaml
from integration._support.anthropic_sse import message_json, message_stream
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment
from integration._support.openai_wire import chat_reply, chat_stream, responses_reply, responses_stream
from integration._support.process import owned_proxy
from integration._support.ports import allocate_port
from integration._support.wire import Reply, Request, Wire, wire_server
from prometheus_client.parser import text_string_to_metric_families
from pydantic import JsonValue

from tests.integration._support.database import read_rows, scratch_database
from tests.integration._support.database_relay import database_relay, plaintext_database_url

pytestmark: Final = pytest.mark.shares_worker_state

_INPUT_COST: Final = 0.001
_OUTPUT_COST: Final = 0.002
_PROMPT_TOKENS: Final = 5
_COMPLETION_TOKENS: Final = 3
_COST: Final = _PROMPT_TOKENS * _INPUT_COST + _COMPLETION_TOKENS * _OUTPUT_COST
_EMBEDDING_COST: Final = _PROMPT_TOKENS * _INPUT_COST
_REQUESTS_METRIC: Final = "litellm_requests_metric_total"
_MARKER: Final = re.compile(r"(?:hang-|cut-|slow-)?prompt-marker-[0-9a-f]{32}")
_BLOCKED_PHRASE: Final = "audit-forbidden-phrase"
_HANG_SECONDS: Final = 3
_SLOW_PAUSE: Final = 0.5
_OUTAGE_SECONDS: Final = 10.0
_NO_LOG: Final[Mapping[str, JsonValue]] = MappingProxyType({"no-log": True})
_NOTHING: Final[Mapping[str, JsonValue]] = MappingProxyType({})
_ROWS: Final = (
    "SELECT s.spend AS spend, coalesce(s.litellm_call_id, s.metadata::jsonb ->> 'litellm_call_id') AS call_id, "
    "s.prompt_tokens AS prompt_tokens, "
    "row_to_json(s)::text AS stored, "
    "coalesce(s.proxy_server_request::jsonb = '{}'::jsonb AND s.messages::jsonb = '{}'::jsonb "
    "AND s.response::jsonb = '{}'::jsonb, false) AS content_free "
    'FROM "LiteLLM_SpendLogs" s JOIN "LiteLLM_VerificationToken" k ON k.token = s.api_key WHERE k.key_alias=%s'
)
_V2_OTEL: Final = MappingProxyType(
    {"LITELLM_OTEL_V2": "true", "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "span_only"}
)
_PRICED: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"input_cost_per_token": _INPUT_COST, "output_cost_per_token": _OUTPUT_COST}
)
_LOGGING_ONLY_PII: Final = "audit-logging-only-pii"
_EMAIL: Final = re.compile(r"[a-z0-9.-]+@example\.com")
_MASKED_EMAIL: Final = "<EMAIL_ADDRESS>"
_PROMPT_QUOTING_ROUTING_FIELDS: Final = ("signals", "matched_keyword", "escalation_keyword")
_TIERS: Final = ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")
_DISABLE_CALLBACKS: Final = "x-litellm-disable-callbacks"
_TENANT_HEADER: Final = "x-tenant-id"
_TENANT_GUARD: Final = "audit-tenant-guard"


def _scripted_error(status: int) -> Reply:
    return Reply(
        status=status,
        body=json.dumps({"error": {"message": f"scripted {status}", "type": "server_error", "code": None}}).encode(),
    )


def _streamed(chunks: tuple[bytes, ...], marker: str) -> Reply:
    return Reply(
        content_type="text/event-stream",
        chunks=chunks,
        abort_after=2 if marker.startswith("cut-") else None,
        pause_between_chunks=_SLOW_PAUSE if marker.startswith("slow-") else 0,
    )


def _embedding_reply() -> Reply:
    return Reply(
        body=json.dumps(
            {
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": _PROMPT_TOKENS, "total_tokens": _PROMPT_TOKENS},
            }
        ).encode()
    )


def _upstream(request: Request) -> Reply:
    if request.method != "POST":
        return Reply(body=json.dumps({"object": "list", "data": []}).encode())
    if request.target.startswith("/broken/"):
        return _scripted_error(500)
    found: Final = _MARKER.search(request.body.decode(errors="replace"))
    marker: Final = found.group(0) if found else "nothing"
    if marker.startswith("hang-"):
        time.sleep(_HANG_SECONDS)
    payload: Final = json.loads(request.body or b"{}")
    stream: Final = payload.get("stream") is True
    if marker.startswith("slow-") and not stream:
        time.sleep(_SLOW_PAUSE * 2)
    answer: Final = f"answer to {marker}"
    identity: Final = uuid.uuid4().hex
    if request.target.endswith("/embeddings"):
        return _embedding_reply()
    if request.target.endswith("/responses"):
        if stream:
            return _streamed(responses_stream("resp_" + identity, "gpt-4o-mini", answer), marker)
        return responses_reply("resp_" + identity, "gpt-4o-mini", answer, stream=False)
    if request.target.endswith("/v1/messages"):
        if stream:
            return _streamed(message_stream("msg_" + identity, "claude-haiku-4-5", answer), marker)
        return Reply(body=message_json("msg_" + identity, "claude-haiku-4-5", answer))
    if stream:
        return _streamed(chat_stream("chatcmpl-" + identity, "gpt-4o-mini", answer), marker)
    return chat_reply("chatcmpl-" + identity, "gpt-4o-mini", answer, stream=False)


def _presidio_analyze(request: Request) -> Reply:
    text: Final = str(json.loads(request.body).get("text") or "")
    return Reply(
        body=json.dumps(
            [
                {"entity_type": "EMAIL_ADDRESS", "start": found.start(), "end": found.end(), "score": 1.0}
                for found in _EMAIL.finditer(text)
            ]
        ).encode()
    )


def _presidio_anonymize(request: Request) -> Reply:
    text: Final = str(json.loads(request.body)["text"])
    return Reply(body=json.dumps({"text": _EMAIL.sub(_MASKED_EMAIL, text), "items": []}).encode())


def _chat(model: str, prompt: str, extra: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    return {"model": model, "messages": [{"role": "user", "content": prompt}], **extra}


def _messages(model: str, prompt: str, extra: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    return {"model": model, "max_tokens": 50, "messages": [{"role": "user", "content": prompt}], **extra}


def _responses(model: str, prompt: str, extra: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    return {"model": model, "input": prompt, **extra}


_BODIES: Final = MappingProxyType(
    {"/v1/chat/completions": _chat, "/v1/messages": _messages, "/v1/responses": _responses}
)


def _new_marker(prefix: str = "") -> str:
    return f"{prefix}prompt-marker-{uuid.uuid4().hex}"


@dataclass(frozen=True, slots=True)
class _Call:
    alias: str
    marker: str
    status: int
    text: str
    call_id: str | None


@dataclass(frozen=True, slots=True)
class _Rig:
    proxy: Gateway
    scenario: Scenario
    provider: Wire
    sink: Wire
    collector: Wire
    bucket: Wire
    model: str
    claude: str
    embedder: str
    broken: str
    hanging: str
    guardrail_service: Wire
    database_url: str | None
    batches: list[Request]  # mutable-ok: drain() consumes the sink queue, later polls must keep earlier batches
    exported: list[Request]  # mutable-ok: drain() consumes the collector queue, later polls must keep earlier spans
    uploads: list[Request]  # mutable-ok: drain() consumes the bucket queue, later polls must keep earlier objects
    received: list[Request]  # mutable-ok: drain() consumes the provider queue, later polls must keep earlier calls
    checked: list[Request]  # mutable-ok: drain() consumes the guardrail queue, later polls must keep earlier checks

    def new_key(self, **fields: JsonValue) -> tuple[str, str]:
        alias: Final = f"integration-no-log-audit-{uuid.uuid4().hex}"
        return alias, self.scenario.key(key_alias=alias, **fields)

    def origin(self) -> str:
        return str(self.proxy.client.base_url).rstrip("/")

    def send(
        self,
        key: str,
        path: str,
        body: Mapping[str, JsonValue],
        *,
        stream: bool = False,
        headers: Mapping[str, str] = MappingProxyType({}),
    ) -> _Call:
        if not stream:
            response: Final = self.proxy.request("POST", path, body, key=key, headers=headers)
            return _Call("", "", response.status_code, response.text, response.headers.get("x-litellm-call-id"))
        with self.proxy.client.stream(
            "POST", path, json=dict(body), headers={**headers, "Authorization": f"Bearer {key}"}
        ) as streamed:
            pieces: Final = []  # mutable-ok: a stream the provider cuts raises after the pieces already read
            try:
                for piece in streamed.iter_text():
                    pieces.append(piece)
            except httpx.RemoteProtocolError:
                pieces.append("<stream cut>")
            return _Call("", "", streamed.status_code, "".join(pieces), streamed.headers.get("x-litellm-call-id"))

    def call(
        self,
        *,
        extra: Mapping[str, JsonValue],
        path: str = "/v1/chat/completions",
        model: str | None = None,
        marker: str | None = None,
        prefix: str = "",
        stream: bool = False,
        key: tuple[str, str] | None = None,
        headers: Mapping[str, str] = MappingProxyType({}),
    ) -> _Call:
        alias, token = key if key is not None else self.new_key()
        chosen: Final = marker if marker is not None else _new_marker(prefix)
        body: Final = _BODIES[path](model or self.model, chosen, {**extra, **({"stream": True} if stream else {})})
        sent: Final = self.send(token, path, body, stream=stream, headers=headers)
        return _Call(alias, chosen, sent.status, sent.text, sent.call_id)

    def events(self, alias: str) -> tuple[Mapping[str, object], ...]:
        self.batches.extend(self.sink.drain())
        logged: Final = chain.from_iterable(json.loads(batch.body) for batch in self.batches)
        return tuple(event for event in logged if (event.get("metadata") or {}).get("user_api_key_alias") == alias)

    def counted(self, alias: str) -> float:
        scrape: Final = self.proxy.request("GET", "/metrics/")
        assert scrape.status_code == 200, scrape.text
        samples: Final = chain.from_iterable(family.samples for family in text_string_to_metric_families(scrape.text))
        return sum(
            sample.value
            for sample in samples
            if sample.name == _REQUESTS_METRIC and sample.labels.get("api_key_alias") == alias
        )

    def rows(self, alias: str) -> list[dict[str, JsonValue]]:
        return read_rows(_ROWS, (alias,), database_url=self.database_url or self.proxy.database_url)

    def spans(self) -> str:
        self.exported.extend(self.collector.drain())
        return "\n".join(request.body.decode(errors="replace") for request in self.exported)

    def uploaded(self) -> str:
        self.uploads.extend(self.bucket.drain())
        return "\n".join(request.body.decode(errors="replace") for request in self.uploads)

    def upstream_calls_carrying(self, marker: str) -> int:
        self.received.extend(self.provider.drain())
        return sum(1 for request in self.received if marker.encode() in request.body)

    def guardrail_checks(self, marker: str) -> tuple[Mapping[str, JsonValue], ...]:
        self.checked.extend(self.guardrail_service.drain())
        return tuple(json.loads(request.body) for request in self.checked if marker.encode() in request.body)

    def only_event(self, alias: str) -> Mapping[str, object]:
        return eventually(lambda: self.events(alias), lambda found: len(found) == 1, seconds=30)[0]

    def only_row(self, alias: str) -> Mapping[str, JsonValue]:
        return eventually(lambda: self.rows(alias), lambda found: len(found) == 1, seconds=70)[0]

    def assert_logged_with_content(self, call: _Call) -> None:
        assert call.marker in json.dumps(self.only_event(call.alias)), "an ordinary request must keep its content"
        assert call.marker in str(self.only_row(call.alias)["stored"]), "an ordinary request must keep its prompt"
        assert eventually(lambda: self.counted(call.alias), lambda count: count == 1, seconds=30) == 1

    def assert_redacted_everywhere(self, call: _Call, *, cost: float) -> None:
        event: Final = self.only_event(call.alias)
        assert event["status"] == "success", event
        assert event["response_cost"] == pytest.approx(cost), event
        assert call.marker not in json.dumps(event), event
        assert eventually(lambda: self.counted(call.alias), lambda count: count == 1, seconds=30) == 1
        row: Final = self.only_row(call.alias)
        assert float(str(row["spend"])) == pytest.approx(cost), row
        assert call.marker not in str(row["stored"]), row
        assert row["content_free"] is True, "a no-log request keeps the content-free spend row skip mode writes"


def _content_filter() -> Mapping[str, JsonValue]:
    return {
        "guardrail_name": "audit-content-filter",
        "litellm_params": {
            "guardrail": "litellm_content_filter",
            "mode": "pre_call",
            "default_on": True,
            "blocked_words": [{"keyword": _BLOCKED_PHRASE, "action": "BLOCK"}],
        },
    }


def _tenant_guard(service: Wire) -> Mapping[str, JsonValue]:
    return {
        "guardrail_name": _TENANT_GUARD,
        "litellm_params": {
            "guardrail": "generic_guardrail_api",
            "mode": "post_call",
            "default_on": False,
            "api_base": service.url,
            "api_key": "synthetic-guardrail-key",
            "extra_headers": [_TENANT_HEADER],
        },
    }


def _logging_only_pii(analyzer: Wire, anonymizer: Wire) -> Mapping[str, JsonValue]:
    return {
        "guardrail_name": _LOGGING_ONLY_PII,
        "litellm_params": {
            "guardrail": "presidio",
            "mode": "logging_only",
            "default_on": False,
            "presidio_analyzer_api_base": analyzer.url,
            "presidio_anonymizer_api_base": anonymizer.url,
            "presidio_filter_scope": "input",
            "pii_entities_config": {"EMAIL_ADDRESS": "MASK"},
        },
    }


@contextmanager
def _rig(
    directory: Path,
    litellm_settings: Mapping[str, object],
    *,
    general_settings: Mapping[str, object] = MappingProxyType({}),
    workers: int = 1,
    overrides: Mapping[str, str] = MappingProxyType({}),
    database_url: str | None = None,
) -> Iterator[_Rig]:
    samples: Final = directory / "prometheus-multiproc"
    samples.mkdir()
    with (
        wire_server(_upstream) as provider,
        wire_server(lambda _: Reply()) as sink,
        wire_server(lambda _: Reply()) as collector,
        wire_server(lambda _: Reply()) as bucket,
        wire_server(_presidio_analyze) as analyzer,
        wire_server(_presidio_anonymize) as anonymizer,
        wire_server(lambda _: Reply(body=json.dumps({"action": "NONE"}).encode())) as guardrail_service,
        gateway_from_environment() as gateway,
    ):
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["litellm_settings"].update(
            {
                "callbacks": ["generic_api", "prometheus", "s3_v2", "otel"],
                "DEFAULT_FLUSH_INTERVAL_SECONDS": 1,
                "s3_callback_params": {
                    "s3_bucket_name": "no-log-mode-audit",
                    "s3_region_name": "us-east-1",
                    "s3_endpoint_url": bucket.url,
                    "s3_aws_access_key_id": "integration-access-key-id",
                    "s3_aws_secret_access_key": "integration-secret-access-key",
                    "s3_flush_interval": 1,
                },
                **litellm_settings,
            }
        )
        config["general_settings"].update({"store_prompts_in_spend_logs": True, **general_settings})
        config["guardrails"] = [
            _content_filter(),
            _logging_only_pii(analyzer, anonymizer),
            _tenant_guard(guardrail_service),
        ]
        path: Final = directory / "no-log-mode-audit.yaml"
        path.write_text(yaml.safe_dump(config))
        environment: Final = {
            "GENERIC_LOGGER_ENDPOINT": sink.url,
            "OTEL_EXPORTER": "otlp_http",
            "OTEL_ENDPOINT": collector.url,
            "PROMETHEUS_MULTIPROC_DIR": str(samples),
            **_V2_OTEL,
            **overrides,
        }
        with (
            owned_proxy(gateway, directory, environment, config=path, workers=workers) as proxy,
            proxy.scenario() as scenario,
        ):
            priced: Final = dict(_PRICED)
            yield _Rig(
                proxy=proxy,
                scenario=scenario,
                provider=provider,
                sink=sink,
                collector=collector,
                bucket=bucket,
                model=scenario.model(api_base=provider.url + "/v1", **priced),
                claude=scenario.model(
                    model="anthropic/claude-haiku-4-5",
                    api_key="integration-anthropic-key",
                    api_base=provider.url,
                    **priced,
                ),
                embedder=scenario.model(model="openai/text-embedding-3-small", api_base=provider.url + "/v1", **priced),
                broken=scenario.model(api_base=provider.url + "/broken/v1", **priced),
                hanging=scenario.model(api_base=provider.url + "/v1", timeout=1, **priced),
                guardrail_service=guardrail_service,
                database_url=database_url,
                batches=[],
                exported=[],
                uploads=[],
                received=[],
                checked=[],
            )


@pytest.fixture(scope="module")
def redact_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("no-log-audit-redact"), {"no_log_mode": "redact"}, workers=2) as rig:
        yield rig


@pytest.fixture(scope="module")
def skipping_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("no-log-audit-skip"), {"no_log_mode": "skip"}) as rig:
        yield rig


@pytest.fixture(scope="module")
def global_disable_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("no-log-audit-global"), {"global_disable_no_log_param": True}) as rig:
        yield rig


def _collector_fallback() -> Mapping[str, str]:
    return {
        "LITELLM_COLLECTOR_ENABLED": "true",
        "LITELLM_COLLECTOR_ADDRESS": f"tcp://127.0.0.1:{allocate_port()}",
        "LITELLM_COLLECTOR_ON_UNAVAILABLE": "fallback",
        "LITELLM_COLLECTOR_CONNECT_TIMEOUT_SECONDS": "0.2",
    }


@pytest.fixture(scope="module", params=["in-process", "collector-fallback"])
def ledger_off_rig(tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest) -> Iterator[_Rig]:
    with _rig(
        tmp_path_factory.mktemp("no-log-audit-ledger-off"),
        {"no_log_mode": "redact"},
        general_settings={"use_spend_logs_ledger": False},
        overrides=_collector_fallback() if request.param == "collector-fallback" else {},
    ) as rig:
        yield rig


@contextmanager
def _openai(rig: _Rig, key: str) -> Iterator[openai.OpenAI]:
    with (
        httpx.Client(timeout=60, trust_env=False) as transport,
        openai.OpenAI(api_key=key, base_url=rig.origin() + "/v1", max_retries=0, http_client=transport) as client,
    ):
        yield client


@contextmanager
def _anthropic(rig: _Rig, key: str) -> Iterator[anthropic.Anthropic]:
    with (
        httpx.Client(timeout=60, trust_env=False) as transport,
        anthropic.Anthropic(api_key=key, base_url=rig.origin(), max_retries=0, http_client=transport) as client,
    ):
        yield client


def _openai_sync_chat(rig: _Rig, key: str, prompt: str, extra: Mapping[str, JsonValue]) -> str:
    with _openai(rig, key) as client:
        reply: Final = client.chat.completions.create(
            model=rig.model, messages=[{"role": "user", "content": prompt}], extra_body=dict(extra)
        )
    return reply.choices[0].message.content or ""


def _openai_async_chat_stream(rig: _Rig, key: str, prompt: str, extra: Mapping[str, JsonValue]) -> str:
    async def run() -> str:
        async with (
            httpx.AsyncClient(timeout=60, trust_env=False) as transport,
            openai.AsyncOpenAI(
                api_key=key, base_url=rig.origin() + "/v1", max_retries=0, http_client=transport
            ) as client,
        ):
            stream: Final = await client.chat.completions.create(
                model=rig.model,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
                stream_options={"include_usage": True},
                extra_body=dict(extra),
            )
            return "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices])

    return asyncio.run(run())


def _openai_sync_responses_stream(rig: _Rig, key: str, prompt: str, extra: Mapping[str, JsonValue]) -> str:
    with _openai(rig, key) as client:
        events: Final = tuple(
            client.responses.create(model=rig.model, input=prompt, stream=True, extra_body=dict(extra))
        )
    return "".join(event.delta for event in events if event.type == "response.output_text.delta")


def _openai_async_responses(rig: _Rig, key: str, prompt: str, extra: Mapping[str, JsonValue]) -> str:
    async def run() -> str:
        async with (
            httpx.AsyncClient(timeout=60, trust_env=False) as transport,
            openai.AsyncOpenAI(
                api_key=key, base_url=rig.origin() + "/v1", max_retries=0, http_client=transport
            ) as client,
        ):
            reply: Final = await client.responses.create(model=rig.model, input=prompt, extra_body=dict(extra))
            return reply.output_text

    return asyncio.run(run())


def _anthropic_sync_messages(model: Callable[[_Rig], str]) -> Callable[[_Rig, str, str, Mapping[str, JsonValue]], str]:
    def call(rig: _Rig, key: str, prompt: str, extra: Mapping[str, JsonValue]) -> str:
        with _anthropic(rig, key) as client:
            message: Final = client.messages.create(
                model=model(rig), max_tokens=50, messages=[{"role": "user", "content": prompt}], extra_body=dict(extra)
            )
        return "".join(block.text for block in message.content if block.type == "text")

    return call


def _anthropic_async_messages_stream(
    model: Callable[[_Rig], str],
) -> Callable[[_Rig, str, str, Mapping[str, JsonValue]], str]:
    def call(rig: _Rig, key: str, prompt: str, extra: Mapping[str, JsonValue]) -> str:
        async def run() -> str:
            async with (
                httpx.AsyncClient(timeout=60, trust_env=False) as transport,
                anthropic.AsyncAnthropic(
                    api_key=key, base_url=rig.origin(), max_retries=0, http_client=transport
                ) as client,
                client.messages.stream(
                    model=model(rig),
                    max_tokens=50,
                    messages=[{"role": "user", "content": prompt}],
                    extra_body=dict(extra),
                ) as stream,
            ):
                return "".join([text async for text in stream.text_stream])

        return asyncio.run(run())

    return call


def _openai_sync_embeddings(rig: _Rig, key: str, prompt: str, extra: Mapping[str, JsonValue]) -> str:
    with _openai(rig, key) as client:
        reply: Final = client.embeddings.create(
            model=rig.embedder, input=prompt, encoding_format="float", extra_body=dict(extra)
        )
    assert len(reply.data) == 1, reply
    return ""


def _openai_async_text_completion(rig: _Rig, key: str, prompt: str, extra: Mapping[str, JsonValue]) -> str:
    async def run() -> str:
        async with (
            httpx.AsyncClient(timeout=60, trust_env=False) as transport,
            openai.AsyncOpenAI(
                api_key=key, base_url=rig.origin() + "/v1", max_retries=0, http_client=transport
            ) as client,
        ):
            reply: Final = await client.completions.create(
                model=rig.model, prompt=prompt, max_tokens=20, extra_body=dict(extra)
            )
            return reply.choices[0].text

    return asyncio.run(run())


@dataclass(frozen=True, slots=True)
class _Client:
    send: Callable[[_Rig, str, str, Mapping[str, JsonValue]], str]
    cost: float
    answers: bool = True


_CLIENTS: Final = MappingProxyType(
    {
        "openai-sync-chat": _Client(_openai_sync_chat, _COST),
        "openai-async-chat-stream": _Client(_openai_async_chat_stream, _COST),
        "openai-sync-responses-stream": _Client(_openai_sync_responses_stream, _COST),
        "openai-async-responses": _Client(_openai_async_responses, _COST),
        "anthropic-sync-messages-openai-model": _Client(_anthropic_sync_messages(lambda rig: rig.model), _COST),
        "anthropic-async-messages-stream-openai-model": _Client(
            _anthropic_async_messages_stream(lambda rig: rig.model), _COST
        ),
        "anthropic-sync-messages-anthropic-model": _Client(_anthropic_sync_messages(lambda rig: rig.claude), _COST),
        "anthropic-async-messages-stream-anthropic-model": _Client(
            _anthropic_async_messages_stream(lambda rig: rig.claude), _COST
        ),
        "openai-sync-embeddings": _Client(_openai_sync_embeddings, _EMBEDDING_COST, answers=False),
        "openai-async-text-completion": _Client(_openai_async_text_completion, _COST),
    }
)


def _sdk_call(rig: _Rig, client: _Client, extra: Mapping[str, JsonValue]) -> _Call:
    alias, key = rig.new_key()
    marker: Final = _new_marker()
    answer: Final = client.send(rig, key, marker, extra)
    assert not client.answers or marker in answer, f"the caller must still receive the answer, got {answer!r}"
    return _Call(alias, marker, 200, answer, None)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("client_name", tuple(_CLIENTS))
def test_redact_mode_redacts_a_no_log_request_from_every_sdk_client_and_endpoint(
    redact_rig: _Rig, client_name: str
) -> None:
    client: Final = _CLIENTS[client_name]
    plain: Final = _sdk_call(redact_rig, client, _NOTHING)
    no_log: Final = _sdk_call(redact_rig, client, _NO_LOG)

    redact_rig.assert_logged_with_content(plain)
    redact_rig.assert_redacted_everywhere(no_log, cost=client.cost)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("value", ["true", 1, None, False, [True]], ids=["string", "integer", "null", "false", "list"])
def test_redact_mode_logs_a_request_whose_no_log_is_not_the_boolean_true_like_any_other(
    redact_rig: _Rig, value: JsonValue
) -> None:
    call: Final = redact_rig.call(extra={"no-log": value})
    assert call.status == 200, call.text

    redact_rig.assert_logged_with_content(call)


@pytest.mark.timeout(300)
def test_redact_mode_redacts_a_cache_hit_served_to_a_no_log_request(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    key: Final = rig.new_key()
    marker: Final = _new_marker()
    plain: Final = rig.call(extra=_NOTHING, marker=marker, key=key)
    assert plain.status == 200, plain.text
    assert marker in json.dumps(eventually(lambda: rig.events(key[0]), lambda found: len(found) == 1, seconds=30))

    cached: Final = rig.call(extra=_NO_LOG, marker=marker, key=key)
    assert cached.status == 200 and marker in cached.text, cached.text
    assert rig.upstream_calls_carrying(marker) == 1, "the second request must be served from the cache"
    events: Final = eventually(lambda: rig.events(key[0]), lambda found: len(found) == 2, seconds=30)
    hit: Final = next(event for event in events if event.get("litellm_call_id") == cached.call_id)
    assert hit["status"] == "success", hit
    assert marker not in json.dumps(hit), hit
    assert eventually(lambda: rig.counted(key[0]), lambda count: count == 2, seconds=30) == 2
    rows: Final = eventually(lambda: rig.rows(key[0]), lambda found: len(found) == 2, seconds=70)
    hit_row: Final = next(row for row in rows if row["call_id"] == cached.call_id)
    assert marker not in str(hit_row["stored"]), hit_row
    assert hit_row["content_free"] is True, hit_row


@pytest.mark.timeout(300)
def test_redact_mode_redacts_a_no_log_request_that_falls_back_to_another_model(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    plain: Final = rig.call(extra={"fallbacks": [rig.model]}, model=rig.broken)
    no_log: Final = rig.call(extra={**_NO_LOG, "fallbacks": [rig.model]}, model=rig.broken)
    assert (plain.status, no_log.status) == (200, 200), (plain.text, no_log.text)
    assert no_log.marker in no_log.text, "the fallback model must answer"

    assert plain.marker in json.dumps(
        eventually(lambda: rig.events(plain.alias), lambda found: any(e["status"] == "success" for e in found))
    )
    events: Final = eventually(
        lambda: rig.events(no_log.alias), lambda found: any(e["status"] == "success" for e in found), seconds=30
    )
    assert no_log.marker not in json.dumps(events), events
    rows: Final = eventually(lambda: rig.rows(no_log.alias), lambda found: len(found) >= 1, seconds=70)
    assert no_log.marker not in json.dumps(rows), rows
    assert eventually(lambda: rig.counted(no_log.alias), lambda count: count >= 1, seconds=30) >= 1


@pytest.mark.timeout(300)
def test_redact_mode_redacts_a_no_log_request_a_guardrail_blocks(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    plain_marker: Final = _new_marker()
    no_log_marker: Final = _new_marker()
    plain: Final = rig.call(extra=_NOTHING, marker=f"{_BLOCKED_PHRASE} {plain_marker}")
    no_log: Final = rig.call(extra=_NO_LOG, marker=f"{_BLOCKED_PHRASE} {no_log_marker}")
    assert (plain.status, no_log.status) == (400, 400), (plain.text, no_log.text)

    assert plain_marker in json.dumps(eventually(lambda: rig.events(plain.alias), bool, seconds=30))
    events: Final = eventually(lambda: rig.events(no_log.alias), bool, seconds=30)
    assert {event["status"] for event in events} == {"failure"}, events
    assert no_log_marker not in json.dumps(events), events
    rows: Final = eventually(lambda: rig.rows(no_log.alias), lambda found: len(found) == 1, seconds=70)
    assert no_log_marker not in str(rows[0]["stored"]), rows


def _billed(rows: list[dict[str, JsonValue]]) -> list[tuple[int, float]]:
    return sorted((int(str(row["prompt_tokens"])), float(str(row["spend"]))) for row in rows)


@pytest.mark.timeout(300)
def test_redact_mode_redacts_every_attempt_row_of_a_no_log_request_whose_retries_time_out(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    prompt: Final = f"{_new_marker('hang-')} " + " ".join(f"word{index}" for index in range(60))
    plain: Final = rig.call(extra={"num_retries": 1}, model=rig.hanging, marker=prompt)
    no_log: Final = rig.call(extra={**_NO_LOG, "num_retries": 1}, model=rig.hanging, marker=prompt)
    assert plain.status >= 400 and no_log.status == plain.status, (plain.text, no_log.text)

    plain_rows: Final = eventually(lambda: rig.rows(plain.alias), bool, seconds=70)
    no_log_rows: Final = eventually(
        lambda: rig.rows(no_log.alias), lambda found: len(found) == len(plain_rows), seconds=70
    )
    assert any(prompt in str(row["stored"]) for row in plain_rows), plain_rows
    assert prompt.split(" ", 1)[0] not in json.dumps(no_log_rows), no_log_rows
    assert [row["content_free"] for row in no_log_rows] == [True] * len(no_log_rows), no_log_rows
    assert all(tokens > 60 and spend > 0 for tokens, spend in _billed(plain_rows)), plain_rows
    assert _billed(no_log_rows) == _billed(plain_rows), (
        "a timed-out no-log request must be billed for the prompt it sent, not for the redaction placeholder"
    )
    events: Final = eventually(lambda: rig.events(no_log.alias), bool, seconds=30)
    assert {event["status"] for event in events} == {"failure"}, events
    assert prompt.split(" ", 1)[0] not in json.dumps(events), events


@pytest.mark.timeout(300)
def test_redact_mode_redacts_a_no_log_stream_the_provider_cuts_mid_answer(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    plain: Final = rig.call(extra=_NOTHING, prefix="cut-", stream=True)
    no_log: Final = rig.call(extra=_NO_LOG, prefix="cut-", stream=True)
    assert no_log.marker in no_log.text, "the caller must receive the part of the answer sent before the cut"

    assert plain.marker in json.dumps(eventually(lambda: rig.events(plain.alias), bool, seconds=30))
    events: Final = eventually(lambda: rig.events(no_log.alias), bool, seconds=30)
    assert no_log.marker not in json.dumps(events), events
    rows: Final = eventually(lambda: rig.rows(no_log.alias), bool, seconds=70)
    assert no_log.marker not in json.dumps(rows), rows


@pytest.mark.timeout(300)
def test_an_explicit_skip_mode_keeps_a_no_log_request_out_of_callbacks_and_metrics(
    skipping_rig: _Rig,
) -> None:
    rig: Final = skipping_rig
    no_log: Final = rig.call(extra=_NO_LOG)
    plain: Final = rig.call(extra=_NOTHING)
    assert (no_log.status, plain.status) == (200, 200), (no_log.text, plain.text)

    rig.assert_logged_with_content(plain)
    row: Final = rig.only_row(no_log.alias)
    assert float(str(row["spend"])) == pytest.approx(_COST), row
    assert rig.events(no_log.alias) == ()
    assert rig.counted(no_log.alias) == 0


@pytest.mark.timeout(300)
def test_global_disable_no_log_param_logs_a_no_log_request_in_full_when_no_log_mode_is_unset(
    global_disable_rig: _Rig,
) -> None:
    call: Final = global_disable_rig.call(extra=_NO_LOG)
    assert call.status == 200, call.text

    global_disable_rig.assert_logged_with_content(call)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
def test_redact_mode_redacts_a_no_log_request_when_the_spend_logs_ledger_is_off(
    ledger_off_rig: _Rig, stream: bool
) -> None:
    plain: Final = ledger_off_rig.call(extra=_NOTHING, stream=stream)
    no_log: Final = ledger_off_rig.call(extra=_NO_LOG, stream=stream)
    assert (plain.status, no_log.status) == (200, 200), (plain.text, no_log.text)
    assert no_log.marker in no_log.text, "the caller must still receive the answer"

    ledger_off_rig.assert_logged_with_content(plain)
    ledger_off_rig.assert_redacted_everywhere(no_log, cost=_COST)


@pytest.mark.timeout(300)
def test_redact_mode_redacts_a_failed_no_log_request_when_the_spend_logs_ledger_is_off(ledger_off_rig: _Rig) -> None:
    rig: Final = ledger_off_rig
    plain: Final = rig.call(extra=_NOTHING, model=rig.broken)
    no_log: Final = rig.call(extra=_NO_LOG, model=rig.broken)
    assert plain.status >= 400 and no_log.status == plain.status, (plain.text, no_log.text)

    plain_rows: Final = eventually(lambda: rig.rows(plain.alias), bool, seconds=70)
    assert plain.marker in json.dumps(plain_rows), "an ordinary failed request must keep its prompt"
    events: Final = eventually(lambda: rig.events(no_log.alias), bool, seconds=30)
    assert {event["status"] for event in events} == {"failure"}, events
    assert no_log.marker not in json.dumps(events), events
    no_log_rows: Final = eventually(
        lambda: rig.rows(no_log.alias), lambda found: len(found) == len(plain_rows), seconds=70
    )
    assert no_log.marker not in json.dumps(no_log_rows), no_log_rows


_BURST_SHAPES: Final = (
    ("/v1/chat/completions", False),
    ("/v1/chat/completions", True),
    ("/v1/messages", False),
    ("/v1/messages", True),
    ("/v1/responses", False),
    ("/v1/responses", True),
)


def _wave(rig: _Rig, key: tuple[str, str], size: int) -> tuple[_Call, ...]:
    shapes: Final = tuple(_BURST_SHAPES[index % len(_BURST_SHAPES)] for index in range(size))
    with ThreadPoolExecutor(max_workers=size) as pool:
        return tuple(
            pool.map(
                lambda shape: rig.call(extra=_NO_LOG, path=shape[0], stream=shape[1], prefix="slow-", key=key), shapes
            )
        )


@pytest.mark.timeout(480)
def test_redact_mode_counts_and_redacts_every_no_log_request_of_a_burst_through_a_database_outage(
    tmp_path: Path,
) -> None:
    with (
        scratch_database("no_log_audit") as database_url,
        database_relay(database_url, b"LiteLLM_SpendLogs", outage_seconds=_OUTAGE_SECONDS) as (relay, relayed_url),
        _rig(
            tmp_path,
            {"no_log_mode": "redact"},
            workers=2,
            overrides={"DATABASE_URL": plaintext_database_url(relayed_url)},
            database_url=database_url,
        ) as rig,
    ):
        key: Final = rig.new_key()
        cleanups_left_to_the_dropped_database: Final = rig.scenario.cleanups.pop_all()
        warm: Final = tuple(rig.call(extra=_NOTHING, key=key) for _ in range(4))
        assert {call.status for call in warm} == {200}, [call.text for call in warm]
        eventually(lambda: rig.rows(key[0]), lambda found: len(found) == len(warm), seconds=70)
        relay.arm()

        before_outage: Final = _wave(rig, key, 12)
        assert relay.tripped.wait(timeout=30), "the spend log write must take the database down"
        during_outage: Final = _wave(rig, key, 12)
        burst: Final = before_outage + during_outage
        assert [call.status for call in burst] == [200] * len(burst), [call.text for call in burst]
        assert all(call.marker in call.text for call in burst), "every caller must receive its answer"
        call_ids: Final = Counter(call.call_id for call in burst)
        assert None not in call_ids and len(call_ids) == len(burst), call_ids

        rows: Final = eventually(
            lambda: tuple(row for row in rig.rows(key[0]) if row["call_id"] in call_ids),
            lambda found: len(found) >= len(burst),
            seconds=180,
        )
        assert Counter(row["call_id"] for row in rows) == call_ids, "every burst request must land exactly once"
        assert not [call.marker for call in burst if call.marker in json.dumps(rows)], "no prompt may be stored"
        assert eventually(
            lambda: rig.counted(key[0]), lambda count: count == len(warm) + len(burst), seconds=60
        ) == len(warm) + len(burst)
        events: Final = eventually(
            lambda: tuple(event for event in rig.events(key[0]) if event.get("litellm_call_id") in call_ids),
            lambda found: len(found) >= len(burst),
            seconds=60,
        )
        assert Counter(event["litellm_call_id"] for event in events) == call_ids, "one event per request"
        assert {event["status"] for event in events} == {"success"}, events
        assert not [call.marker for call in burst if call.marker in json.dumps(events)], "no prompt may be logged"

        control: Final = rig.call(extra=_NOTHING, key=key)
        assert control.status == 200, control.text
        spans: Final = eventually(rig.spans, lambda text: control.marker in text, seconds=60)
        uploaded: Final = eventually(rig.uploaded, lambda text: str(control.call_id) in text, seconds=60)
        assert not [call.marker for call in burst if call.marker in spans], "no prompt may reach OTel"
        assert not [call.call_id for call in burst if str(call.call_id) in uploaded], "S3 must keep dropping no-log"


def _silent_pair(rig: _Rig) -> tuple[str, str]:
    shadow: Final = rig.scenario.model(api_base=rig.provider.url + "/v1", **_PRICED)
    return rig.scenario.model(api_base=rig.provider.url + "/v1", silent_model=shadow, **_PRICED), shadow


def _model_groups(events: tuple[Mapping[str, object], ...]) -> list[str]:
    return sorted(str(event.get("model_group")) for event in events)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("path", ["/v1/responses", "/v1/messages", "/v1/chat/completions"])
def test_redact_mode_logs_the_silent_model_shadow_of_a_no_log_request_without_its_prompt(
    redact_rig: _Rig, path: str
) -> None:
    rig: Final = redact_rig
    primary, shadow = _silent_pair(rig)
    plain: Final = rig.call(extra=_NOTHING, path=path, model=primary)
    no_log: Final = rig.call(extra=_NO_LOG, path=path, model=primary)
    assert (plain.status, no_log.status) == (200, 200), (plain.text, no_log.text)
    assert no_log.marker in no_log.text, "the caller must still receive the primary's answer"

    plain_events: Final = eventually(lambda: rig.events(plain.alias), lambda found: len(found) == 2, seconds=60)
    assert _model_groups(plain_events) == sorted((primary, shadow)), plain_events
    assert all(plain.marker in json.dumps(event) for event in plain_events), "an ordinary shadow keeps its prompt"
    plain_rows: Final = eventually(lambda: rig.rows(plain.alias), lambda found: len(found) == 2, seconds=70)
    assert [row["content_free"] for row in plain_rows] == [False, False], "an ordinary shadow stores its content"
    events: Final = eventually(lambda: rig.events(no_log.alias), lambda found: len(found) == 2, seconds=60)
    assert _model_groups(events) == sorted((primary, shadow)), events
    assert {event["status"] for event in events} == {"success"}, events
    assert no_log.marker not in json.dumps(events), events
    rows: Final = eventually(lambda: rig.rows(no_log.alias), lambda found: len(found) == 2, seconds=70)
    assert no_log.marker not in json.dumps(rows), rows
    assert [row["content_free"] for row in rows] == [True, True], "the shadow keeps the content-free row too"
    assert eventually(lambda: rig.counted(no_log.alias), lambda count: count == 2, seconds=30) == 2


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    ("path", "header", "key_fields"),
    [
        pytest.param("/v1/responses", "prometheus", {}, id="header"),
        pytest.param(
            "/v1/responses",
            "s3_v2",
            {"metadata": {"litellm_disabled_callbacks": ["prometheus", 123, None]}},
            id="header-and-mixed-key-list",
        ),
        pytest.param("/v1/chat/completions", "prometheus", {}, id="chat-header"),
    ],
)
def test_redact_mode_keeps_the_callbacks_a_no_log_request_turns_off_away_from_its_silent_model_shadow(
    redact_rig: _Rig, path: str, header: str, key_fields: Mapping[str, JsonValue]
) -> None:
    rig: Final = redact_rig
    primary, shadow = _silent_pair(rig)
    key: Final = rig.new_key(**key_fields)
    no_log: Final = rig.call(extra=_NO_LOG, path=path, model=primary, key=key, headers={_DISABLE_CALLBACKS: header})
    assert no_log.status == 200 and no_log.marker in no_log.text, no_log.text

    events: Final = eventually(lambda: rig.events(key[0]), lambda found: len(found) == 2, seconds=60)
    assert _model_groups(events) == sorted((primary, shadow)), events
    assert no_log.marker not in json.dumps(events), events
    assert rig.counted(key[0]) == 0, "Prometheus is turned off for this request, its shadow included"


@pytest.mark.timeout(300)
def test_redact_mode_keeps_the_routing_decision_of_a_no_log_request_from_quoting_its_prompt(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    keyword: Final = f"route-by-{uuid.uuid4().hex}"
    router: Final = rig.scenario.model(
        model="auto_router/complexity_router",
        complexity_router_config={
            "tiers": dict.fromkeys(_TIERS, rig.model),
            "session_affinity": False,
            "keyword_tier_rules": [{"keywords": [keyword], "tier": "REASONING"}],
        },
    )
    plain: Final = rig.call(extra=_NOTHING, model=router, marker=f"{_new_marker()} please {keyword}")
    no_log: Final = rig.call(extra=_NO_LOG, model=router, marker=f"{_new_marker()} please {keyword}")
    assert (plain.status, no_log.status) == (200, 200), (plain.text, no_log.text)

    plain_decision: Final = rig.only_event(plain.alias)["metadata"]["routing_decision"]
    assert (plain_decision["tier"], plain_decision["matched_keyword"]) == ("REASONING", keyword), plain_decision
    event: Final = rig.only_event(no_log.alias)
    decision: Final = event["metadata"]["routing_decision"]
    assert decision["tier"] == "REASONING", decision
    assert not [field for field in _PROMPT_QUOTING_ROUTING_FIELDS if field in decision], decision
    assert keyword not in json.dumps(event), event
    row: Final = rig.only_row(no_log.alias)
    assert keyword not in str(row["stored"]) and row["content_free"] is True, row


@pytest.mark.timeout(300)
def test_redact_mode_keeps_a_no_log_prompt_out_of_the_logs_a_logging_only_guardrail_masks(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    masked: Final = {"guardrails": [_LOGGING_ONLY_PII]}
    email: Final = f"audit-{uuid.uuid4().hex[:12]}@example.com"
    plain_marker: Final = _new_marker()
    no_log_marker: Final = _new_marker()
    plain: Final = rig.call(extra=masked, marker=f"{plain_marker} my email is {email}")
    no_log: Final = rig.call(extra={**_NO_LOG, **masked}, marker=f"{no_log_marker} my email is {email}")
    assert (plain.status, no_log.status) == (200, 200), (plain.text, no_log.text)

    plain_event: Final = json.dumps(rig.only_event(plain.alias))
    assert plain_marker in plain_event and _MASKED_EMAIL in plain_event and email not in plain_event, (
        "the logging_only guardrail must mask the ordinary request's email and keep the rest of its prompt"
    )
    event: Final = rig.only_event(no_log.alias)
    assert event["status"] == "success", event
    assert no_log_marker not in json.dumps(event) and email not in json.dumps(event), event
    row: Final = rig.only_row(no_log.alias)
    assert no_log_marker not in str(row["stored"]) and row["content_free"] is True, row
    assert eventually(lambda: rig.counted(no_log.alias), lambda count: count == 1, seconds=30) == 1


def _guardrail_headers_by_call(
    rig: _Rig, model: str, extra: Mapping[str, JsonValue]
) -> dict[str, tuple[bool, list[str]]]:
    tenant: Final = f"tenant-{uuid.uuid4().hex}"
    call: Final = rig.call(
        extra=extra,
        path="/v1/responses",
        model=model,
        headers={_TENANT_HEADER: tenant, _DISABLE_CALLBACKS: "prometheus"},
    )
    assert call.status == 200 and call.marker in call.text, call.text
    checks: Final = eventually(lambda: rig.guardrail_checks(call.marker), lambda found: len(found) == 2, seconds=60)
    return {
        "primary" if check.get("litellm_call_id") == call.call_id else "shadow": (
            dict(check.get("request_headers") or {}).get(_TENANT_HEADER) == tenant,
            sorted(dict(check.get("request_headers") or {})),
        )
        for check in checks
    }


@pytest.mark.timeout(300)
def test_redact_mode_hands_the_guardrail_on_a_no_log_requests_silent_model_shadow_the_headers_a_plain_shadow_gets(
    redact_rig: _Rig,
) -> None:
    rig: Final = redact_rig
    shadow: Final = rig.scenario.model(api_base=rig.provider.url + "/v1", guardrails=[_TENANT_GUARD], **_PRICED)
    primary: Final = rig.scenario.model(
        api_base=rig.provider.url + "/v1", silent_model=shadow, guardrails=[_TENANT_GUARD], **_PRICED
    )
    plain: Final = _guardrail_headers_by_call(rig, primary, _NOTHING)
    no_log: Final = _guardrail_headers_by_call(rig, primary, _NO_LOG)

    assert set(plain) == set(no_log) == {"primary", "shadow"}, (plain, no_log)
    assert plain["primary"][0] and no_log["primary"][0], ("the primary's guardrail gets the client's headers", plain)
    assert no_log["shadow"] == plain["shadow"], (
        "the guardrail on a no-log request's shadow must see the headers a plain request's shadow sees",
        no_log,
        plain,
    )


def _request_tags_by_model_group(rows: list[dict[str, JsonValue]]) -> dict[str, list[str]]:
    stored: Final = tuple(json.loads(str(row["stored"])) for row in rows)
    return {str(row["model_group"]): sorted(row.get("request_tags") or []) for row in stored}


@pytest.mark.timeout(300)
@pytest.mark.parametrize("path", ["/v1/responses", "/v1/messages"])
def test_redact_mode_keeps_the_request_tags_on_the_spend_row_of_a_no_log_requests_silent_model_shadow(
    redact_rig: _Rig, path: str
) -> None:
    rig: Final = redact_rig
    primary, shadow = _silent_pair(rig)
    agent: Final = f"audit-client/{uuid.uuid4().hex[:12]}"
    plain: Final = rig.call(extra=_NOTHING, path=path, model=primary, headers={"user-agent": agent})
    no_log: Final = rig.call(extra=_NO_LOG, path=path, model=primary, headers={"user-agent": agent})
    assert (plain.status, no_log.status) == (200, 200), (plain.text, no_log.text)

    agent_tags: Final = {"User-Agent: audit-client", f"User-Agent: {agent}"}
    plain_tags: Final = _request_tags_by_model_group(
        eventually(lambda: rig.rows(plain.alias), lambda found: len(found) == 2, seconds=70)
    )
    assert set(plain_tags) == {primary, shadow} and agent_tags <= set(plain_tags[primary]), plain_tags
    assert plain_tags[shadow] == plain_tags[primary], "an ordinary shadow keeps its caller's request tags"
    tags: Final = _request_tags_by_model_group(
        eventually(lambda: rig.rows(no_log.alias), lambda found: len(found) == 2, seconds=70)
    )
    assert set(tags) == {primary, shadow} and agent_tags <= set(tags[primary]), tags
    assert tags[shadow] == tags[primary], (
        "the shadow of a no-log request must keep the request tags its primary and an ordinary shadow carry",
        tags,
    )
