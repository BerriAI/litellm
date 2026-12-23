import gzip
import json
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final

import brotli
import pytest
import yaml
from integration._support.anthropic_sse import error_body, message_json, message_stream, stream_reply
from integration._support.client import Gateway, eventually, gateway_from_environment, list_value, object_value
from integration._support.openai_wire import chat_reply, openai_error
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.trace.v1.trace_pb2 import Span
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(420)

_MODEL: Final = "raw-logger-model"
_CLAUDE: Final = "raw-logger-claude"
_SETTING: Final = "strip_base64_files_from_logs"
_REJECTED: Final = "mode=provider-400"
_RAW_PROVIDER_REQUEST: Final = "llm.openai."


_DECOMPRESS: Final[Mapping[str, Callable[[bytes], bytes]]] = MappingProxyType(
    {"gzip": gzip.decompress, "br": brotli.decompress}
)


def _decoded(request: Request) -> bytes:
    encoding: Final = request.headers.get("content-encoding")
    return _DECOMPRESS[encoding](request.body) if encoding else request.body


def _whole_body(request: Request) -> tuple[str, ...]:
    return (_decoded(request).decode(),)


def _span_text(span: Span) -> str:
    return "\n".join(
        attribute.value.string_value
        for attribute in chain(span.attributes, *(event.attributes for event in span.events))
    )


def _each_span(request: Request) -> tuple[str, ...]:
    export: Final = ExportTraceServiceRequest.FromString(_decoded(request))
    return tuple(
        _span_text(span) for resource in export.resource_spans for scope in resource.scope_spans for span in scope.spans
    )


def _raw_provider_requests(request: Request) -> tuple[str, ...]:
    export: Final = ExportTraceServiceRequest.FromString(_decoded(request))
    return tuple(
        attribute.value.string_value
        for resource in export.resource_spans
        for scope in resource.scope_spans
        for span in scope.spans
        for attribute in span.attributes
        if attribute.key.startswith(_RAW_PROVIDER_REQUEST)
    )


def _each_breadcrumb(request: Request) -> tuple[str, ...]:
    items: Final = tuple(object_value(json.loads(line)) for line in _decoded(request).splitlines() if line)
    breadcrumbs: Final = chain.from_iterable(
        list_value(object_value(item["breadcrumbs"])["values"]) for item in items if "breadcrumbs" in item
    )
    return tuple(str(object_value(breadcrumb).get("message")) for breadcrumb in breadcrumbs)


@dataclass(frozen=True, slots=True)
class _Logger:
    callback: str
    path: str
    environment: Mapping[str, str]
    records: Callable[[Request], tuple[str, ...]] = _whole_body
    settings: Mapping[str, JsonValue] = MappingProxyType({})
    logs_successes: bool = True
    logs_failures: bool = True


@dataclass(frozen=True, slots=True)
class _Group:
    name: str
    loggers: tuple[_Logger, ...]
    environment: Mapping[str, str] = MappingProxyType({})
    exports_raw_request: bool = False

    @property
    def success_loggers(self) -> tuple[_Logger, ...]:
        return tuple(logger for logger in self.loggers if logger.logs_successes)

    @property
    def failure_loggers(self) -> tuple[_Logger, ...]:
        return tuple(logger for logger in self.loggers if logger.logs_failures)


_OTEL: Final = _Logger(
    "otel", "/otel/", {"OTEL_EXPORTER": "otlp_http", "OTEL_ENDPOINT": "{sink}/otel/v1/traces"}, _each_span
)
_ARIZE: Final = _Logger(
    "arize",
    "/arize/",
    {"ARIZE_HTTP_ENDPOINT": "{sink}/arize/v1/traces", "ARIZE_SPACE_ID": "space", "ARIZE_API_KEY": "synthetic"},
    _each_span,
)
_PHOENIX: Final = _Logger(
    "arize_phoenix", "/phoenix/", {"PHOENIX_COLLECTOR_HTTP_ENDPOINT": "{sink}/phoenix/v1/traces"}, _each_span
)
_LANGFUSE_OTEL: Final = _Logger(
    "langfuse_otel",
    "/langfuse-otel/",
    {
        "LANGFUSE_OTEL_HOST": "{sink}/langfuse-otel",
        "LANGFUSE_PUBLIC_KEY": "pk-synthetic",
        "LANGFUSE_SECRET_KEY": "sk-synthetic",
    },
    _each_span,
)
_WEAVE: Final = _Logger(
    "weave_otel",
    "/weave/",
    {"WANDB_HOST": "{sink}/weave", "WANDB_API_KEY": "synthetic", "WANDB_PROJECT_ID": "entity/project"},
    _each_span,
)
_LANGTRACE: Final = _Logger(
    "langtrace",
    "/langtrace/",
    {"LANGTRACE_API_HOST": "{sink}/langtrace", "LANGTRACE_API_KEY": "synthetic"},
    _each_span,
)
_HTTP: Final = (
    _Logger(
        "langfuse",
        "/langfuse-sdk/api/public/otel/",
        {
            "LANGFUSE_HOST": "{sink}/langfuse-sdk",
            "LANGFUSE_PUBLIC_KEY": "pk-synthetic",
            "LANGFUSE_SECRET_KEY": "sk-synthetic",
            "LANGFUSE_FLUSH_INTERVAL": "1",
        },
        _each_span,
    ),
    _Logger(
        "braintrust",
        "/braintrust/project_logs/",
        {"BRAINTRUST_API_BASE": "{sink}/braintrust", "BRAINTRUST_API_KEY": "synthetic"},
        logs_failures=False,
    ),
    _Logger(
        "datadog",
        "/api/v2/logs",
        {"LITELLM_DD_AGENT_HOST": "{host}", "LITELLM_DD_AGENT_PORT": "{port}"},
        settings={"datadog_use_v1": True},
    ),
    _Logger(
        "generic_api",
        "/generic/",
        {"GENERIC_LOGGER_ENDPOINT": "{sink}/generic/"},
        settings={"generic_api_use_v1": True},
        logs_failures=False,
    ),
    _Logger(
        "galileo",
        "/galileo/",
        {"GALILEO_BASE_URL": "{sink}/galileo", "GALILEO_API_KEY": "synthetic", "GALILEO_PROJECT_ID": "project"},
        logs_failures=False,
    ),
    _Logger("lunary", "/lunary/", {"LUNARY_API_URL": "{sink}/lunary", "LUNARY_PUBLIC_KEY": "synthetic"}),
    _Logger(
        "athina",
        "/athina/",
        {"ATHINA_BASE_URL": "{sink}/athina", "ATHINA_API_KEY": "synthetic"},
        logs_failures=False,
    ),
    _Logger(
        "dynamodb",
        "/dynamodb/",
        {
            "AWS_ENDPOINT_URL_DYNAMODB": "{sink}/dynamodb/",
            "AWS_REGION_NAME": "us-east-1",
            "AWS_ACCESS_KEY_ID": "synthetic",
            "AWS_SECRET_ACCESS_KEY": "synthetic",
        },
        settings={"dynamodb_table_name": "strip-files"},
        logs_failures=False,
    ),
    _Logger(
        "sentry",
        "/api/1/envelope/",
        {"SENTRY_DSN": "http://public@{host}:{port}/1"},
        _each_breadcrumb,
        {"input_callback": ["sentry"]},
        logs_successes=False,
    ),
)
_GROUPS: Final = (
    _Group("http", _HTTP),
    _Group("otel-v1", (_OTEL, _ARIZE, _PHOENIX, _LANGFUSE_OTEL), exports_raw_request=True),
    _Group("weave-v1", (_WEAVE,)),
    _Group("langtrace-v1", (_LANGTRACE,), exports_raw_request=True),
    _Group(
        "otel-v2",
        (_OTEL, _ARIZE, _PHOENIX, _LANGFUSE_OTEL, _WEAVE),
        {"LITELLM_OTEL_V2": "true", "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "span_only"},
    ),
)


def _claude(request: Request, *, stream: bool) -> Reply:
    if _REJECTED in request.body.decode():
        return Reply(status=400, body=error_body(400, "synthetic failure"))
    identity: Final = "msg_" + uuid.uuid4().hex
    if stream:
        return stream_reply(message_stream(identity, "claude-sonnet-4-5", "ok"))
    return Reply(body=message_json(identity, "claude-sonnet-4-5", "ok"))


def _provider(request: Request) -> Reply:
    body: Final = object_value(json.loads(request.body))
    if request.target.endswith("/messages"):
        return _claude(request, stream=body.get("stream") is True)
    if _REJECTED in request.body.decode():
        return openai_error(400)
    return chat_reply("chatcmpl-" + uuid.uuid4().hex, "gpt-4o-mini", f"reply to {body['user']}", stream=False)


def _sink(_request: Request) -> Reply:
    return Reply(body=b'{"id": "project"}')


@dataclass(frozen=True, slots=True)
class _Rig:
    group: _Group
    proxy: Gateway
    provider: Wire
    sink: Wire
    sent: list[Request]  # mutable-ok: drain() consumes the queue, later reads must keep earlier requests
    delivered: list[Request]  # mutable-ok: drain() consumes the queue, later polls must keep earlier deliveries

    def send(self, caller: str, content: list[JsonValue], status: int = 200) -> None:
        messages: Final[list[JsonValue]] = [{"role": "user", "content": content}]
        response: Final = self.proxy.request(
            "POST", "/v1/chat/completions", {"model": _MODEL, "messages": messages, "user": caller, "num_retries": 0}
        )
        assert response.status_code == status, response.text
        self.sent.extend(self.provider.drain())
        received: Final = tuple(object_value(json.loads(sent.body)) for sent in self.sent)
        assert [body["messages"] for body in received if body.get("user") == caller] == [messages]

    def send_to_claude(self, content: list[JsonValue], *, stream: bool, status: int = 200) -> None:
        messages: Final[list[JsonValue]] = [{"role": "user", "content": content}]
        response: Final = self.proxy.request(
            "POST",
            "/v1/messages",
            {"model": _CLAUDE, "max_tokens": 16, "stream": stream, "messages": messages, "num_retries": 0},
        )
        assert response.status_code == status, response.text
        self.sent.extend(self.provider.drain())
        received: Final = tuple(object_value(json.loads(sent.body)) for sent in self.sent)
        assert [body["messages"] for body in received].count(messages) == 1

    def _records(self, logger: _Logger, awaited: str) -> tuple[str, ...]:
        self.delivered.extend(self.sink.drain())
        records: Final = chain.from_iterable(
            logger.records(request) for request in self.delivered if request.target.startswith(logger.path)
        )
        return tuple(record for record in records if awaited in record)

    def paths_holding(self, token: str) -> set[str]:
        """The destinations that were sent *token* in any field, span or header of anything delivered so far."""
        self.delivered.extend(self.sink.drain())
        return {request.target for request in self.delivered if token.encode() in _decoded(request)}

    def recorded_by(self, loggers: tuple[_Logger, ...], awaited: str) -> Mapping[str, str]:
        """What each logger delivered about the request that *awaited* identifies, once all of them delivered it."""
        found: Final = eventually(
            lambda: {logger.callback: self._records(logger, awaited) for logger in loggers},
            lambda records: all(records.values()),
            seconds=60,
        )
        return {callback: "\n".join(records) for callback, records in found.items()}


@contextmanager
def _rig(directory: Path, group: _Group, settings: Mapping[str, JsonValue]) -> Iterator[_Rig]:
    with wire_server(_provider) as provider, wire_server(_sink) as sink, gateway_from_environment() as shared:
        host, port = sink.url.removeprefix("http://").split(":")
        config: Final = directory / "raw-request-loggers.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        {
                            "model_name": _MODEL,
                            "litellm_params": {
                                "model": "openai/gpt-4o-mini",
                                "api_base": provider.url + "/v1",
                                "api_key": "synthetic-key",
                            },
                        },
                        {
                            "model_name": _CLAUDE,
                            "litellm_params": {
                                "model": "anthropic/claude-sonnet-4-5",
                                "api_base": provider.url,
                                "api_key": "synthetic-key",
                            },
                        },
                    ],
                    "litellm_settings": {
                        "log_raw_request_response": True,
                        "success_callback": [logger.callback for logger in group.success_loggers],
                        "failure_callback": [logger.callback for logger in group.failure_loggers],
                        **dict(chain.from_iterable(logger.settings.items() for logger in group.loggers)),
                        **settings,
                    },
                    "router_settings": {"disable_cooldowns": True},
                    "general_settings": {
                        "master_key": "os.environ/LITELLM_MASTER_KEY",
                        "database_url": "os.environ/DATABASE_URL",
                        "disable_model_info_refresh": True,
                    },
                }
            )
        )
        overrides: Final = {
            "DEFAULT_FLUSH_INTERVAL_SECONDS": "1",
            "OTEL_BSP_SCHEDULE_DELAY": "200",
            "STORE_MODEL_IN_DB": "False",
            **{
                name: value.format(sink=sink.url, host=host, port=port)
                for name, value in chain.from_iterable(logger.environment.items() for logger in group.loggers)
            },
            **group.environment,
        }
        with owned_proxy(shared, directory, overrides, config=config, remove_environment=("OPENAI_BASE_URL",)) as proxy:
            yield _Rig(group, proxy, provider, sink, [], [])


_EACH_GROUP: Final = tuple(pytest.param(group, id=group.name) for group in _GROUPS)


@pytest.fixture(scope="module", params=_EACH_GROUP)
def stripping(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("strip-on"), request.param, {_SETTING: True}) as running:
        yield running


@pytest.fixture(scope="module", params=_EACH_GROUP)
def unset(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("strip-unset"), request.param, {}) as running:
        yield running


def _unique(label: str) -> str:
    return label + uuid.uuid4().hex


def _text(text: str) -> dict[str, JsonValue]:
    return {"type": "text", "text": text}


def _image(token: str) -> dict[str, JsonValue]:
    return {"type": "image_url", "image_url": {"url": f"https://files.test/{token}.png"}}


def _attachments(token: str) -> list[JsonValue]:
    return [
        _image(token),
        {
            "type": "file",
            "file": {"filename": f"{token}.pdf", "file_data": "data:application/pdf;base64," + token * 40},
        },
        {"type": "input_audio", "input_audio": {"data": token * 40, "format": "wav"}},
    ]


def _claude_attachments(token: str) -> list[JsonValue]:
    return [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": token * 40}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": token * 40}},
    ]


def _holding(token: str, recorded: Mapping[str, str]) -> set[str]:
    return {callback for callback, record in recorded.items() if token in record}


def test_every_logger_records_the_text_without_the_attachments(stripping: _Rig) -> None:
    question, token = _unique("ask"), _unique("file")
    stripping.send(_unique("caller"), [_text(question), *_attachments(token)])

    recorded: Final = stripping.recorded_by(stripping.group.success_loggers, question)

    assert _holding(token, recorded) == set(), recorded


def test_no_logger_records_the_image_of_a_message_without_text(stripping: _Rig) -> None:
    caller, token = _unique("caller"), _unique("file")
    stripping.send(caller, [_image(token)])

    recorded: Final = stripping.recorded_by(stripping.group.success_loggers, f"reply to {caller}")

    assert _holding(token, recorded) == set(), recorded


def test_no_destination_is_sent_an_attachment_in_any_field(stripping: _Rig) -> None:
    question, token, later = _unique("ask"), _unique("file"), _unique("later")
    stripping.send(_unique("caller"), [_text(question), *_attachments(token)])
    stripping.recorded_by(stripping.group.success_loggers, question)
    stripping.send(_unique("caller"), [_text(later)])
    stripping.recorded_by(stripping.group.success_loggers, later)

    assert stripping.paths_holding(token) == set()


def test_raw_provider_request_span_holds_the_image_when_the_setting_is_absent(unset: _Rig) -> None:
    token: Final = _unique("file")
    otlp_paths: Final = tuple(logger.path for logger in unset.group.loggers if logger.records is _each_span)
    unset.send(_unique("caller"), [_text(_unique("ask")), _image(token)])

    def exported() -> bool:
        unset.paths_holding(token)
        return any(
            token in value
            for request in unset.delivered
            if request.target.startswith(otlp_paths)
            for value in _raw_provider_requests(request)
        )

    assert eventually(exported, bool, seconds=60) if unset.group.exports_raw_request else not exported()


def test_every_logger_records_a_provider_rejection_without_the_attachments(stripping: _Rig) -> None:
    question, token = f"{_REJECTED} {_unique('ask')}", _unique("file")
    stripping.send(_unique("caller"), [_text(question), *_attachments(token)], status=400)

    recorded: Final = stripping.recorded_by(stripping.group.failure_loggers, question)

    assert _holding(token, recorded) == set(), recorded


@pytest.mark.parametrize("stream", [False, True])
def test_every_logger_records_a_claude_messages_call_without_the_attachments(stripping: _Rig, stream: bool) -> None:
    question, token = _unique("ask"), _unique("file")
    stripping.send_to_claude([_text(question), *_claude_attachments(token)], stream=stream)

    stripping.recorded_by(stripping.group.success_loggers, question)

    assert stripping.paths_holding(token) == set()


def test_every_logger_records_a_rejected_claude_messages_call_without_the_attachments(stripping: _Rig) -> None:
    question, token = f"{_REJECTED} {_unique('ask')}", _unique("file")
    stripping.send_to_claude([_text(question), *_claude_attachments(token)], stream=False, status=400)

    stripping.recorded_by(stripping.group.failure_loggers, question)

    assert stripping.paths_holding(token) == set()


def test_every_logger_records_the_image_when_the_setting_is_absent(unset: _Rig) -> None:
    caller, token = _unique("caller"), _unique("file")
    unset.send(caller, [_image(token)])

    recorded: Final = unset.recorded_by(unset.group.success_loggers, f"reply to {caller}")

    assert _holding(token, recorded) == set(recorded), recorded


def test_every_logger_records_the_image_of_a_provider_rejection_when_the_setting_is_absent(unset: _Rig) -> None:
    question, token = f"{_REJECTED} {_unique('ask')}", _unique("file")
    unset.send(_unique("caller"), [_text(question), _image(token)], status=400)

    recorded: Final = unset.recorded_by(unset.group.failure_loggers, question)

    assert _holding(token, recorded) == set(recorded), recorded
