"""OTel v2 stamps the ``spend_logs_metadata`` keys an operator lists in ``callback_settings.otel.server_span_metadata_keys``
onto the request's SERVER span as ``litellm.spend_logs_metadata.<key>``, read once the guardrails ran, so a value a
guardrail wrote after auth sits next to the caller's. Nothing unlisted is stamped, a dotted key reads only a nested
value, a value a post-call guardrail removes stays off, a request refused at auth or sent with ``no-log`` carries none
of it, and with no list no span carries any of it."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import httpx2 as httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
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
PREFIX: Final = "litellm.spend_logs_metadata."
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
FAIL_UPSTREAM: Final = "fail-upstream-"
STALL: Final = "stall-"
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
'''


def _provider(request: Request) -> Reply:
    if FAIL_UPSTREAM.encode() in request.body:
        return openai_error(500)
    if not request.body:
        return openai_error(404)
    body: Final = _BODY.validate_json(request.body)
    stream: Final = body.get("stream") is True
    if request.target.split("?", 1)[0].endswith("/responses"):
        return responses_reply("resp_" + uuid.uuid4().hex, "gpt-4o-mini", "ok", stream=stream)
    return chat_reply("chatcmpl-" + uuid.uuid4().hex, "gpt-4o-mini", "ok", stream=stream)


def _write_config(directory: Path, sink: str, keys: tuple[str, ...] | None) -> Path:
    module: Final = "decision_guardrails_" + uuid.uuid4().hex
    (directory / f"{module}.py").write_text(_GUARDRAIL_MODULE)
    config: Final = _CONFIG.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    settings: Final = _CONFIG.validate_python(config.get("litellm_settings", {}))
    configured: Final = {
        **config,
        "litellm_settings": {**settings, "callbacks": ["otel"]},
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
            config=_write_config(directory, sinks.operator, keys),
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


@pytest.mark.parametrize(
    ("stream", "tag_prefix", "status"),
    [(False, "tag-", 200), (True, "tag-", 200), (False, BLOCK, 400)],
    ids=["sync", "stream", "blocked"],
)
def test_a_request_sent_with_no_log_carries_none_of_the_values(
    rig: Rig, stream: bool, tag_prefix: str, status: int
) -> None:
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.upstream.url + "/v1")
        key: Final = scenario.key()
        tag: Final = tag_prefix + uuid.uuid4().hex
        trace_id: Final = uuid.uuid4().hex
        since: Final = recorded_spans(rig.sink)[0]
        response: Final = rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {
                **_request_body("/v1/chat/completions", model, "hi", stream),
                "metadata": {"spend_logs_metadata": {"caller_tag": tag}},
                "no-log": True,
            },
            key=key,
            headers={"traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01"},
        )
        assert response.status_code == status, response.text
        spans: Final = rig.spans(since, trace_id, with_model_call=False)

    assert _server_spans(spans), [span["name"] for span in spans]
    assert [(span["name"], _stamped(span)) for span in spans if _stamped(span)] == []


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
