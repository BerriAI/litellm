import base64
import json
import re
import uuid
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx2 as httpx
import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment
from integration._support.openai_wire import chat_reply
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue
from prometheus_client.parser import text_string_to_metric_families
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

_INPUT_COST: Final = 0.001
_OUTPUT_COST: Final = 0.002
_PROMPT_TOKENS: Final = 11
_COMPLETION_TOKENS: Final = 4
_COST: Final = _PROMPT_TOKENS * _INPUT_COST + _COMPLETION_TOKENS * _OUTPUT_COST
_REQUESTS_METRIC: Final = "litellm_requests_metric_total"
_REJECTED_PREFIX: Final = "rejected-"
_MARKER: Final = re.compile(r"(?:rejected-)?prompt-marker-[0-9a-f]{32}")
_OPT_OUT_HEADER: Final = {"litellm-disable-message-redaction": "true"}
_STORED: Final = (
    "SELECT s.spend AS spend, row_to_json(s)::text AS stored, "
    "coalesce(s.proxy_server_request::jsonb = '{}'::jsonb AND s.messages::jsonb = '{}'::jsonb "
    "AND s.response::jsonb = '{}'::jsonb, false) AS content_free "
    'FROM "LiteLLM_SpendLogs" s '
    'JOIN "LiteLLM_VerificationToken" k ON k.token = s.api_key WHERE k.key_alias=%s'
)
_V2_OTEL: Final = MappingProxyType(
    {"LITELLM_OTEL_V2": "true", "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "span_only"}
)
_LEGACY_OTEL: Final = MappingProxyType({"LITELLM_OTEL_V2": "false"})
_KEPT_HIDDEN_PARAMS: Final = ("custom_llm_provider", "model_id", "api_base", "provider_response_model", "response_cost")
_RAW_CAPTURE_MODULE: Final = """
import json
from pathlib import Path

from litellm.integrations.custom_logger import CustomLogger

_CAPTURED = Path(__file__).with_name("raw_capture.jsonl")


def _record(kwargs, response_obj):
    record = {
        "call_id": kwargs.get("litellm_call_id"),
        "raw_request": (kwargs.get("additional_args") or {}).get("complete_input_dict"),
        "raw_response": kwargs.get("original_response"),
        "served_output": kwargs.get("served_output_texts"),
        "hidden_params": ((kwargs.get("litellm_params") or {}).get("metadata") or {}).get("hidden_params"),
        "response_hidden_params": getattr(response_obj, "_hidden_params", None),
        "request_body": ((kwargs.get("litellm_params") or {}).get("proxy_server_request") or {}).get("body"),
    }
    with _CAPTURED.open("a") as captured:
        captured.write(json.dumps(record, default=str) + "\\n")


class RawCapture(CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        _record(kwargs, response_obj)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        _record(kwargs, response_obj)


capture = RawCapture()
"""
_KEEPS_MESSAGES: Final[JsonValue] = {
    "logging": [
        {
            "callback_name": "langfuse",
            "callback_type": "success_and_failure",
            "callback_vars": {"turn_off_message_logging": False},
        }
    ]
}


def _sent_text(request: Request) -> str:
    if not request.target.endswith("/ocr"):
        return request.body.decode()
    document: Final = str(json.loads(request.body)["document"]["document_url"])
    return base64.b64decode(document.split(",", 1)[1]).decode()


def _sent_forms(marker: str) -> tuple[str, str]:
    return marker, base64.b64encode(marker.encode()).decode()


def _upstream(request: Request) -> Reply:
    found: Final = _MARKER.search(_sent_text(request))
    marker: Final = found.group(0) if found else "nothing"
    if marker.startswith(_REJECTED_PREFIX):
        return Reply(
            status=400,
            body=json.dumps(
                {"error": {"message": "scripted rejection", "type": "invalid_request_error", "code": "rejected"}}
            ).encode(),
        )
    if request.target.endswith("/responses"):
        return Reply(
            body=json.dumps(
                {
                    "id": "resp_" + uuid.uuid4().hex,
                    "object": "response",
                    "created_at": 1,
                    "status": "completed",
                    "model": "gpt-4o-mini",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_" + uuid.uuid4().hex,
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": f"answer to {marker}", "annotations": []}],
                        }
                    ],
                    "usage": {
                        "input_tokens": _PROMPT_TOKENS,
                        "output_tokens": _COMPLETION_TOKENS,
                        "total_tokens": _PROMPT_TOKENS + _COMPLETION_TOKENS,
                    },
                }
            ).encode()
        )
    if request.target.endswith("/summarization/abstractive"):
        return Reply(body=json.dumps({"summary": f"answer to {marker}", "input_tokens": _PROMPT_TOKENS}).encode())
    if ":generateContent" in request.target:
        return Reply(
            body=json.dumps(
                {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": f"answer to {marker}"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": _PROMPT_TOKENS,
                        "candidatesTokenCount": _COMPLETION_TOKENS,
                        "totalTokenCount": _PROMPT_TOKENS + _COMPLETION_TOKENS,
                    },
                }
            ).encode()
        )
    if request.target.endswith("/ocr"):
        return Reply(
            body=json.dumps(
                {
                    "pages": [{"index": 0, "markdown": f"answer to {marker}", "images": [], "dimensions": None}],
                    "model": "mistral-ocr-latest",
                    "usage_info": {"pages_processed": 1, "doc_size_bytes": 10},
                }
            ).encode()
        )
    if request.target.endswith("/completions") and "/chat/" not in request.target:
        return Reply(
            body=json.dumps(
                {
                    "id": "cmpl-" + uuid.uuid4().hex,
                    "object": "text_completion",
                    "created": 1,
                    "model": "gpt-3.5-turbo-instruct",
                    "choices": [{"text": f"answer to {marker}", "index": 0, "logprobs": None, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": _PROMPT_TOKENS,
                        "completion_tokens": _COMPLETION_TOKENS,
                        "total_tokens": _PROMPT_TOKENS + _COMPLETION_TOKENS,
                    },
                }
            ).encode()
        )
    if json.loads(request.body).get("stream") is True:
        return chat_reply("chatcmpl-" + uuid.uuid4().hex, "gpt-4o-mini", f"answer to {marker}", stream=True)
    return Reply(
        body=json.dumps(
            {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"answer to {marker}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": _PROMPT_TOKENS,
                    "completion_tokens": _COMPLETION_TOKENS,
                    "total_tokens": _PROMPT_TOKENS + _COMPLETION_TOKENS,
                },
            }
        ).encode()
    )


def _attribute_text(value: AnyValue) -> str:
    kind: Final = value.WhichOneof("value")
    return str(getattr(value, kind)) if kind else ""


def _otlp_spans(requests: Iterable[Request]) -> tuple[Mapping[str, str], ...]:
    batches: Final = (ExportTraceServiceRequest.FromString(request.body) for request in requests)
    resources: Final = chain.from_iterable(batch.resource_spans for batch in batches)
    scopes: Final = chain.from_iterable(resource.scope_spans for resource in resources)
    spans: Final = chain.from_iterable(scope.spans for scope in scopes)
    return tuple({attribute.key: _attribute_text(attribute.value) for attribute in span.attributes} for span in spans)


def _body(endpoint: str, model: str, marker: str) -> Mapping[str, JsonValue]:
    match endpoint:
        case "/v1/responses":
            return {"model": model, "input": marker}
        case "/v1/messages":
            return {"model": model, "max_tokens": 50, "messages": [{"role": "user", "content": marker}]}
        case "/v1/completions":
            return {"model": model, "prompt": marker}
        case "/v1/ocr":
            document: Final = "data:application/pdf;base64," + base64.b64encode(marker.encode()).decode()
            return {
                "model": model,
                "document": {"type": "document_url", "document_url": document},
                "req_format": "native",
            }
        case _ if endpoint.endswith(":generateContent"):
            return {
                "contents": [{"role": "user", "parts": [{"text": marker}]}],
                "systemInstruction": {"parts": [{"text": f"system {marker}"}]},
            }
        case _:
            return {"model": model, "messages": [{"role": "user", "content": marker}], "cache": {"no-cache": True}}


@dataclass(frozen=True, slots=True)
class _Call:
    alias: str
    marker: str
    response: httpx.Response


@dataclass(frozen=True, slots=True)
class _Rig:
    proxy: Gateway
    scenario: Scenario
    sink: Wire
    collector: Wire
    bucket: Wire
    model: str
    text_model: str
    scaledown_model: str
    ocr_model: str
    gemini_model: str
    batches: list[Request]  # mutable-ok: drain() consumes the sink queue, later polls must keep earlier batches
    exported: list[Request]  # mutable-ok: drain() consumes the collector queue, later polls must keep earlier spans
    uploads: list[Request]  # mutable-ok: drain() consumes the bucket queue, later polls must keep earlier objects
    captured: Path

    def call(
        self,
        *,
        no_log: bool,
        endpoint: str = "/v1/chat/completions",
        model: str | None = None,
        rejected: bool = False,
        stream: bool = False,
        headers: Mapping[str, str] = MappingProxyType({}),
        **key_fields: JsonValue,
    ) -> _Call:
        alias: Final = f"integration-no-log-mode-{uuid.uuid4().hex}"
        marker: Final = (_REJECTED_PREFIX if rejected else "") + f"prompt-marker-{uuid.uuid4().hex}"
        chosen: Final = model or (self.text_model if endpoint == "/v1/completions" else self.model)
        key: Final = self.scenario.key(key_alias=alias, models=[chosen], **key_fields)
        response: Final = self.proxy.request(
            "POST",
            endpoint,
            {
                **_body(endpoint, chosen, marker),
                **({"no-log": True} if no_log else {}),
                **({"stream": True} if stream else {}),
            },
            key=key,
            headers=headers,
        )
        assert response.status_code == (400 if rejected else 200), response.text
        assert rejected or marker in response.text, "the caller must still receive the answer"
        return _Call(alias=alias, marker=marker, response=response)

    def events(self, call: _Call) -> tuple[Mapping[str, object], ...]:
        self.batches.extend(self.sink.drain())
        logged: Final = chain.from_iterable(json.loads(batch.body) for batch in self.batches)
        return tuple(
            event for event in logged if event.get("litellm_call_id") == call.response.headers["x-litellm-call-id"]
        )

    def spans(self) -> str:
        self.exported.extend(self.collector.drain())
        return "\n".join(request.body.decode(errors="replace") for request in self.exported)

    def llm_spans(self, call: _Call) -> tuple[Mapping[str, str], ...]:
        self.exported.extend(self.collector.drain())
        response_id: Final = call.response.json()["id"]
        return tuple(span for span in _otlp_spans(self.exported) if span.get("gen_ai.response.id") == response_id)

    def uploaded(self) -> str:
        self.uploads.extend(self.bucket.drain())
        return "\n".join(request.body.decode(errors="replace") for request in self.uploads)

    def raw_records(self, call: _Call) -> tuple[str, ...]:
        lines: Final = self.captured.read_text().splitlines() if self.captured.exists() else []
        call_id: Final = call.response.headers["x-litellm-call-id"]
        return tuple(line for line in lines if json.loads(line)["call_id"] == call_id)

    def counted_requests(self, call: _Call) -> float:
        scrape: Final = self.proxy.request("GET", "/metrics/")
        assert scrape.status_code == 200, scrape.text
        samples: Final = chain.from_iterable(family.samples for family in text_string_to_metric_families(scrape.text))
        return sum(
            sample.value
            for sample in samples
            if sample.name == _REQUESTS_METRIC and sample.labels.get("api_key_alias") == call.alias
        )

    def spend_row(self, call: _Call) -> Mapping[str, object]:
        return eventually(lambda: self.proxy.rows(_STORED, (call.alias,)), lambda rows: len(rows) == 1, seconds=70)[0]

    def only_event(self, call: _Call) -> Mapping[str, object]:
        return eventually(lambda: self.events(call), lambda found: len(found) == 1, seconds=30)[0]

    def assert_redacted_everywhere(self, call: _Call) -> None:
        event: Final = self.only_event(call)
        assert event["status"] == "success", event
        assert (event["prompt_tokens"], event["completion_tokens"]) == (_PROMPT_TOKENS, _COMPLETION_TOKENS), event
        assert event["response_cost"] == pytest.approx(_COST)
        assert call.marker not in json.dumps(event), event
        assert eventually(lambda: self.counted_requests(call), lambda count: count == 1, seconds=30) == 1
        row: Final = self.spend_row(call)
        assert float(str(row["spend"])) == pytest.approx(_COST), row
        assert call.marker not in str(row["stored"]), row
        assert row["content_free"] is True, "a no-log request keeps the content-free spend row skip mode writes"

    def assert_logged_with_content(self, call: _Call) -> None:
        assert call.marker in json.dumps(self.only_event(call)), "an ordinary request must keep its content"
        assert call.marker in str(self.spend_row(call)["stored"])


@contextmanager
def _rig(
    directory: Path, litellm_settings: Mapping[str, object], *, otel: Mapping[str, str] = _V2_OTEL
) -> Iterator[_Rig]:
    with (
        wire_server(_upstream) as provider,
        wire_server(lambda _: Reply()) as sink,
        wire_server(lambda _: Reply()) as collector,
        wire_server(lambda _: Reply()) as bucket,
        gateway_from_environment() as gateway,
    ):
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["litellm_settings"].update(
            {
                "callbacks": ["generic_api", "prometheus", "s3_v2", "otel", "raw_capture.capture"],
                "DEFAULT_FLUSH_INTERVAL_SECONDS": 1,
                "s3_callback_params": {
                    "s3_bucket_name": "no-log-mode",
                    "s3_region_name": "us-east-1",
                    "s3_endpoint_url": bucket.url,
                    "s3_aws_access_key_id": "integration-access-key-id",
                    "s3_aws_secret_access_key": "integration-secret-access-key",
                    "s3_flush_interval": 1,
                },
                **litellm_settings,
            }
        )
        config["general_settings"]["store_prompts_in_spend_logs"] = True
        _ = (directory / "raw_capture.py").write_text(_RAW_CAPTURE_MODULE)
        path: Final = directory / "no-log-mode.yaml"
        path.write_text(yaml.safe_dump(config))
        otel_environment: Final = {"OTEL_EXPORTER": "otlp_http", "OTEL_ENDPOINT": collector.url, **otel}
        with (
            owned_proxy(
                gateway, directory, {"GENERIC_LOGGER_ENDPOINT": sink.url, **otel_environment}, config=path
            ) as proxy,
            proxy.scenario() as scenario,
        ):
            model: Final = scenario.model(
                api_base=provider.url + "/v1", input_cost_per_token=_INPUT_COST, output_cost_per_token=_OUTPUT_COST
            )
            text_model: Final = scenario.model(
                model="text-completion-openai/gpt-3.5-turbo-instruct",
                api_base=provider.url + "/v1",
                input_cost_per_token=_INPUT_COST,
                output_cost_per_token=_OUTPUT_COST,
            )
            scaledown_model: Final = scenario.model(
                model="scaledown/summarize",
                api_base=provider.url,
                input_cost_per_token=_INPUT_COST,
                output_cost_per_token=_OUTPUT_COST,
            )
            ocr_model: Final = scenario.model(
                model="mistral/mistral-ocr-latest",
                api_base=provider.url + "/v1",
                input_cost_per_token=_INPUT_COST,
                output_cost_per_token=_OUTPUT_COST,
            )
            gemini_model: Final = scenario.model(
                model="gemini/gemini-3.8-flash",
                api_key="integration-gemini-key",
                api_base=provider.url,
                input_cost_per_token=_INPUT_COST,
                output_cost_per_token=_OUTPUT_COST,
            )
            yield _Rig(
                proxy=proxy,
                scenario=scenario,
                sink=sink,
                collector=collector,
                bucket=bucket,
                model=model,
                text_model=text_model,
                scaledown_model=scaledown_model,
                ocr_model=ocr_model,
                gemini_model=gemini_model,
                batches=[],
                exported=[],
                uploads=[],
                captured=directory / "raw_capture.jsonl",
            )


@pytest.fixture(scope="module")
def redact_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("no-log-mode-redact"), {"no_log_mode": "redact"}) as rig:
        yield rig


@pytest.fixture(scope="module")
def default_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("no-log-mode-default"), {}) as rig:
        yield rig


@pytest.fixture(scope="module")
def legacy_otel_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("no-log-mode-legacy-otel"), {"no_log_mode": "redact"}, otel=_LEGACY_OTEL) as rig:
        yield rig


@pytest.fixture(scope="module")
def global_disable_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(
        tmp_path_factory.mktemp("no-log-mode-global-disable"),
        {"no_log_mode": "redact", "global_disable_no_log_param": True},
    ) as rig:
        yield rig


@pytest.mark.timeout(300)
@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/responses", "/v1/messages"])
def test_redact_mode_reports_a_no_log_request_everywhere_without_its_prompt_or_answer(
    redact_rig: _Rig, endpoint: str
) -> None:
    redact_rig.assert_logged_with_content(redact_rig.call(no_log=False, endpoint=endpoint))
    redact_rig.assert_redacted_everywhere(redact_rig.call(no_log=True, endpoint=endpoint))


@pytest.mark.timeout(300)
@pytest.mark.parametrize("request_shape", ["chat", "ocr", "gemini-format"])
def test_redact_mode_reports_a_failed_no_log_request_without_its_prompt(redact_rig: _Rig, request_shape: str) -> None:
    rig: Final = redact_rig
    endpoint, model = {
        "chat": ("/v1/chat/completions", rig.model),
        "ocr": ("/v1/ocr", rig.ocr_model),
        "gemini-format": (f"/v1beta/models/{rig.gemini_model}:generateContent", rig.gemini_model),
    }[request_shape]
    plain: Final = rig.call(no_log=False, rejected=True, endpoint=endpoint, model=model)
    no_log: Final = rig.call(no_log=True, rejected=True, endpoint=endpoint, model=model)

    assert any(form in str(rig.spend_row(plain)["stored"]) for form in _sent_forms(plain.marker)), (
        "an ordinary failed request must keep its prompt"
    )
    event: Final = rig.only_event(no_log)
    assert event["status"] == "failure", event
    stored: Final = str(rig.spend_row(no_log)["stored"])
    assert not [form for form in _sent_forms(no_log.marker) if form in json.dumps(event) or form in stored], (
        event,
        stored,
    )


@pytest.mark.timeout(300)
def test_redact_mode_redacts_a_no_log_request_from_a_key_allowed_to_opt_out_of_redaction(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    opt_out: Final = {"allow_client_message_redaction_opt_out": True}
    rig.assert_logged_with_content(rig.call(no_log=False, headers=_OPT_OUT_HEADER, metadata=opt_out))
    rig.assert_redacted_everywhere(rig.call(no_log=True, headers=_OPT_OUT_HEADER, metadata=opt_out))


@pytest.mark.timeout(300)
def test_redact_mode_redacts_a_no_log_request_from_a_key_that_keeps_message_logging_on(redact_rig: _Rig) -> None:
    redact_rig.assert_logged_with_content(redact_rig.call(no_log=False, metadata=_KEEPS_MESSAGES))
    redact_rig.assert_redacted_everywhere(redact_rig.call(no_log=True, metadata=_KEEPS_MESSAGES))


@pytest.mark.timeout(300)
def test_redact_mode_redacts_a_no_log_request_from_a_team_that_keeps_message_logging_on(redact_rig: _Rig) -> None:
    team: Final = redact_rig.scenario.team(metadata=_KEEPS_MESSAGES, models=[redact_rig.model])
    redact_rig.assert_logged_with_content(redact_rig.call(no_log=False, team_id=team))
    redact_rig.assert_redacted_everywhere(redact_rig.call(no_log=True, team_id=team))


@pytest.mark.timeout(300)
def test_redact_mode_traces_a_no_log_request_in_otel_v2_without_its_prompt(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    plain: Final = rig.call(no_log=False)
    no_log: Final = rig.call(no_log=True)

    plain_span: Final = eventually(lambda: rig.llm_spans(plain), lambda found: len(found) == 1, seconds=60)[0]
    no_log_span: Final = eventually(lambda: rig.llm_spans(no_log), lambda found: len(found) == 1, seconds=60)[0]
    assert plain.marker in json.dumps(plain_span), "an ordinary request must keep its prompt in its span"
    assert no_log_span.get("gen_ai.usage.input_tokens") == str(_PROMPT_TOKENS), no_log_span
    assert no_log.marker not in json.dumps(_otlp_spans(rig.exported))


@pytest.mark.timeout(300)
@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
def test_redact_mode_keeps_the_raw_prompt_and_answer_of_a_no_log_request_out_of_a_custom_callback(
    redact_rig: _Rig, stream: bool
) -> None:
    rig: Final = redact_rig
    plain: Final = rig.call(no_log=False, stream=stream)
    no_log: Final = rig.call(no_log=True, stream=stream)

    plain_record: Final = eventually(lambda: rig.raw_records(plain), lambda found: len(found) == 1, seconds=60)[0]
    no_log_record: Final = eventually(lambda: rig.raw_records(no_log), lambda found: len(found) == 1, seconds=60)[0]
    assert f"answer to {plain.marker}" in plain_record, (
        "an ordinary request must reach it with its raw request and answer"
    )
    assert no_log.marker not in no_log_record, no_log_record
    plain_fields: Final = json.loads(plain_record)
    no_log_fields: Final = json.loads(no_log_record)
    assert (plain_fields["request_body"].get("no-log"), no_log_fields["request_body"].get("no-log")) == (None, True), (
        "a callback must still see which request the client sent with no-log"
    )
    assert f"answer to {plain.marker}" in json.dumps(plain_fields["served_output"]), plain_fields["served_output"]
    assert no_log_fields["served_output"] is None, no_log_fields["served_output"]
    plain_hidden: Final = plain_fields["hidden_params"]
    no_log_hidden: Final = no_log_fields["hidden_params"]
    assert sorted(no_log_hidden) == sorted(plain_hidden), "redaction must keep every hidden_params field"
    kept: Final = {field: no_log_hidden[field] for field in _KEPT_HIDDEN_PARAMS}
    assert kept == {field: plain_hidden[field] for field in _KEPT_HIDDEN_PARAMS}, kept
    call_id: Final = no_log.response.headers["x-litellm-call-id"]
    assert no_log_hidden.get("litellm_call_id", call_id) == call_id, no_log_hidden


@pytest.mark.timeout(300)
def test_redact_mode_keeps_the_answer_of_a_no_log_text_completion_out_of_a_custom_callback_and_spend_logs(
    redact_rig: _Rig,
) -> None:
    rig: Final = redact_rig
    plain: Final = rig.call(no_log=False, endpoint="/v1/completions")
    no_log: Final = rig.call(no_log=True, endpoint="/v1/completions")

    plain_record: Final = eventually(lambda: rig.raw_records(plain), lambda found: len(found) == 1, seconds=60)[0]
    no_log_record: Final = eventually(lambda: rig.raw_records(no_log), lambda found: len(found) == 1, seconds=60)[0]
    assert f"answer to {plain.marker}" in json.dumps(json.loads(plain_record)["response_hidden_params"]), (
        "an ordinary text completion must reach it with the raw provider response kept on the response"
    )
    assert no_log.marker not in no_log_record, no_log_record
    rig.assert_redacted_everywhere(no_log)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/ocr"], ids=["scaledown", "native-ocr"])
def test_redact_mode_keeps_a_raw_provider_payload_of_a_no_log_request_out_of_a_custom_callback_and_spend_logs(
    redact_rig: _Rig, endpoint: str
) -> None:
    rig: Final = redact_rig
    model: Final = rig.ocr_model if endpoint == "/v1/ocr" else rig.scaledown_model
    plain: Final = rig.call(no_log=False, endpoint=endpoint, model=model)
    no_log: Final = rig.call(no_log=True, endpoint=endpoint, model=model)

    plain_record: Final = eventually(lambda: rig.raw_records(plain), lambda found: len(found) == 1, seconds=60)[0]
    no_log_record: Final = eventually(lambda: rig.raw_records(no_log), lambda found: len(found) == 1, seconds=60)[0]
    assert all(
        f"answer to {plain.marker}" in json.dumps(json.loads(plain_record)[field])
        for field in ("hidden_params", "response_hidden_params")
    ), "an ordinary request must reach it with the provider payload kept in both hidden_params copies"
    assert any(form in json.dumps(json.loads(plain_record)["request_body"]) for form in _sent_forms(plain.marker)), (
        "an ordinary request must reach it with the request body it sent"
    )
    stored: Final = str(rig.spend_row(no_log)["stored"])
    assert not [form for form in _sent_forms(no_log.marker) if form in no_log_record or form in stored], (
        no_log_record,
        stored,
    )


@pytest.mark.timeout(300)
def test_redact_mode_keeps_a_gemini_format_prompt_of_a_no_log_request_out_of_a_custom_callback_and_spend_logs(
    redact_rig: _Rig,
) -> None:
    rig: Final = redact_rig
    endpoint: Final = f"/v1beta/models/{rig.gemini_model}:generateContent"
    plain: Final = rig.call(no_log=False, endpoint=endpoint, model=rig.gemini_model)
    no_log: Final = rig.call(no_log=True, endpoint=endpoint, model=rig.gemini_model)

    plain_record: Final = eventually(lambda: rig.raw_records(plain), lambda found: len(found) == 1, seconds=60)[0]
    no_log_record: Final = eventually(lambda: rig.raw_records(no_log), lambda found: len(found) == 1, seconds=60)[0]
    assert f"system {plain.marker}" in json.dumps(json.loads(plain_record)["request_body"]), (
        "an ordinary request must reach it with the contents and system instruction it sent"
    )
    stored: Final = str(rig.spend_row(no_log)["stored"])
    assert no_log.marker not in no_log_record and no_log.marker not in stored, (no_log_record, stored)


@pytest.mark.timeout(300)
def test_redact_mode_keeps_a_no_log_prompt_out_of_legacy_otel_spans(legacy_otel_rig: _Rig) -> None:
    rig: Final = legacy_otel_rig
    no_log: Final = rig.call(no_log=True)
    plain: Final = rig.call(no_log=False)

    exported: Final = eventually(
        rig.spans, lambda spans: no_log.alias in spans and plain.alias in spans and plain.marker in spans, seconds=60
    )
    rig.assert_redacted_everywhere(no_log)
    assert no_log.marker not in exported + rig.spans()


@pytest.mark.timeout(300)
def test_redact_mode_still_keeps_a_no_log_request_out_of_s3_which_honors_no_log(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    no_log: Final = rig.call(no_log=True)
    plain: Final = rig.call(no_log=False)

    uploaded: Final = eventually(
        rig.uploaded, lambda objects: plain.response.headers["x-litellm-call-id"] in objects, seconds=60
    )
    rig.assert_redacted_everywhere(no_log)
    assert no_log.response.headers["x-litellm-call-id"] not in uploaded + rig.uploaded()


@pytest.mark.timeout(300)
def test_no_log_request_stays_out_of_callbacks_and_metrics_by_default(default_rig: _Rig) -> None:
    rig: Final = default_rig
    no_log: Final = rig.call(no_log=True)
    plain: Final = rig.call(no_log=False)

    rig.assert_logged_with_content(plain)
    assert eventually(lambda: rig.counted_requests(plain), lambda count: count == 1, seconds=30) == 1
    assert rig.events(no_log) == ()
    assert rig.counted_requests(no_log) == 0


@pytest.mark.timeout(300)
def test_global_disable_no_log_param_keeps_logging_a_no_log_request_in_full_under_redact_mode(
    global_disable_rig: _Rig,
) -> None:
    rig: Final = global_disable_rig
    no_log: Final = rig.call(no_log=True)

    rig.assert_logged_with_content(no_log)
    assert eventually(lambda: rig.counted_requests(no_log), lambda count: count == 1, seconds=30) == 1
