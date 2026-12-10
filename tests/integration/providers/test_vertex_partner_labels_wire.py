import base64
import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, Scenario
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.vertex import service_account_json
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

_BACKEND: Final = "claude-sonnet-5-5"
_PROJECT: Final = "scripted-project"
_LOCATION: Final = "us-east5"
_MODEL_PATH: Final = f"/v1/projects/{_PROJECT}/locations/{_LOCATION}/publishers/anthropic/models/{_BACKEND}"
_TARGET: Final = f"{_MODEL_PATH}:rawPredict"
_STREAM_TARGET: Final = f"{_MODEL_PATH}:streamRawPredict?alt=sse"
_LABELS_HEADER: Final = "x-vertex-ai-labels"
_REPLY_TEXT: Final = "labels control"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_LABELS: Final[dict[str, JsonValue]] = {"team": "triage", "env": "prod"}
_METADATA_LABEL_FIELDS: Final = (
    "team",
    "env",
    "Team",
    "trace",
    "session_id",
    "agent_id",
    "trace_id",
    "litellm_session_id",
    "litellm_trace_id",
    "user_ip",
    "requester_ip_address",
)

_REPLY: Final[dict[str, JsonValue]] = {
    "id": "msg_vertex_labels",
    "type": "message",
    "role": "assistant",
    "model": _BACKEND,
    "content": [{"type": "text", "text": _REPLY_TEXT}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 5, "output_tokens": 3},
}
_EVENTS: Final[tuple[dict[str, JsonValue], ...]] = (
    {"type": "message_start", "message": {**_REPLY, "content": [], "stop_reason": None}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": _REPLY_TEXT}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 3},
    },
    {"type": "message_stop"},
)
_SSE: Final = tuple(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in _EVENTS)


def _peer(request: Request) -> Reply:
    if request.target == "/_oauth/token":
        return Reply(
            body=json.dumps({"access_token": "scripted-token", "token_type": "Bearer", "expires_in": 3600}).encode()
        )
    if request.target == _STREAM_TARGET:
        return Reply(content_type="text/event-stream", chunks=_SSE)
    if request.target == _TARGET:
        return Reply(body=json.dumps(_REPLY).encode())
    return Reply(status=404, body=json.dumps({"error": f"unscripted target {request.target}"}).encode())


def _deployment(scenario: Scenario, api_base: str, **parameters: JsonValue) -> str:
    return scenario.model(
        model=f"vertex_ai/{_BACKEND}",
        api_base=api_base,
        api_key=None,
        vertex_project=_PROJECT,
        vertex_location=_LOCATION,
        vertex_credentials=service_account_json(_PROJECT, api_base),
        num_retries=0,
        **parameters,
    )


def _chat(
    gateway: Gateway,
    wire: Wire,
    scenario: Scenario,
    stream: bool,
    headers: Mapping[str, str] | None = None,
    **extra: JsonValue,
) -> Request:
    return _sent(gateway, wire, _deployment(scenario, wire.url), stream, headers, **extra)


def _sent(
    gateway: Gateway,
    wire: Wire,
    model: str,
    stream: bool,
    headers: Mapping[str, str] | None = None,
    **extra: JsonValue,
) -> Request:
    response: Final = gateway.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": f"Reply ok {uuid.uuid4().hex}"}],
            "max_tokens": 16,
            "stream": stream,
            **extra,
        },
        headers=headers,
    )
    assert response.status_code == 200, response.text
    assert _REPLY_TEXT in response.text, response.text
    (sent,) = tuple(request for request in wire.drain() if request.target in (_TARGET, _STREAM_TARGET))
    assert sent.target == (_STREAM_TARGET if stream else _TARGET), sent.target
    return sent


def _decoded_labels(sent: Request) -> JsonValue:
    return json.loads(base64.b64decode(sent.headers[_LABELS_HEADER]))


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_regression_vertex_claude_labels_move_from_body_to_header(gateway: Gateway, stream: bool) -> None:
    with gateway.scenario() as scenario, wire_server(_peer) as wire:
        sent: Final = _chat(gateway, wire, scenario, stream, labels=_LABELS)

    assert "labels" not in _JSON_OBJECT.validate_json(sent.body), sent.body
    assert _decoded_labels(sent) == _LABELS, sent.headers


def test_guard_vertex_claude_without_labels_sends_no_labels_header(gateway: Gateway) -> None:
    with gateway.scenario() as scenario, wire_server(_peer) as wire:
        sent: Final = _chat(gateway, wire, scenario, False)

    assert "labels" not in _JSON_OBJECT.validate_json(sent.body), sent.body
    assert _LABELS_HEADER not in sent.headers, sent.headers


def test_regression_vertex_claude_caller_labels_header_wins_over_labels_param(gateway: Gateway) -> None:
    own_header: Final = base64.b64encode(json.dumps({"team": "caller"}).encode()).decode()
    with gateway.scenario() as scenario, wire_server(_peer) as wire:
        sent: Final = _chat(
            gateway, wire, scenario, False, labels=_LABELS, extra_headers={"X-Vertex-AI-Labels": own_header}
        )

    assert "labels" not in _JSON_OBJECT.validate_json(sent.body), sent.body
    assert sent.headers[_LABELS_HEADER] == own_header, sent.headers


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_guard_vertex_claude_sends_no_metadata_labels_unless_the_operator_names_the_keys(
    gateway: Gateway, stream: bool
) -> None:
    with gateway.scenario() as scenario, wire_server(_peer) as wire:
        sent: Final = _chat(gateway, wire, scenario, stream, metadata={**_LABELS, "user_ip": "203.0.113.9"})

    assert "labels" not in _JSON_OBJECT.validate_json(sent.body), sent.body
    assert _LABELS_HEADER not in sent.headers, sent.headers


@dataclass(frozen=True, slots=True)
class OptInRig:
    proxy: Gateway
    wire: Wire
    model: str
    labels_dropped_model: str


@pytest.fixture(scope="module")
def opt_in(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[OptInRig]:
    directory: Final = tmp_path_factory.mktemp("vertex-claude-metadata-labels")
    base_config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config: Final = {
        **base_config,
        "litellm_settings": {
            **base_config.get("litellm_settings", {}),
            "vertex_request_label_fields": list(_METADATA_LABEL_FIELDS),
        },
    }
    config_path: Final = directory / "vertex-claude-metadata-labels.yaml"
    config_path.write_text(yaml.safe_dump(config))
    with (
        wire_server(_peer) as wire,
        owned_proxy(session_gateway, directory, {}, config=config_path) as proxy,
        proxy.scenario() as scenario,
    ):
        yield OptInRig(
            proxy=proxy,
            wire=wire,
            model=_deployment(scenario, wire.url),
            labels_dropped_model=_deployment(scenario, wire.url, additional_drop_params=["labels"]),
        )


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_regression_vertex_claude_caller_metadata_becomes_labels_header(opt_in: OptInRig, stream: bool) -> None:
    sent: Final = _sent(
        opt_in.proxy, opt_in.wire, opt_in.model, stream, metadata={**_LABELS, "customer_email": "jane@example.com"}
    )

    assert "labels" not in _JSON_OBJECT.validate_json(sent.body), sent.body
    assert _LABELS_HEADER in sent.headers, sent.headers
    assert _decoded_labels(sent) == _LABELS, sent.headers


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
def test_guard_vertex_claude_labels_param_wins_over_caller_metadata(opt_in: OptInRig) -> None:
    sent: Final = _sent(opt_in.proxy, opt_in.wire, opt_in.model, False, labels=_LABELS, metadata={"team": "metadata"})

    assert _decoded_labels(sent) == _LABELS, sent.headers


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
def test_regression_vertex_claude_caller_metadata_is_rewritten_to_labels_vertex_accepts(opt_in: OptInRig) -> None:
    """63-character value cap, 2026-10-28:
    https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/add-labels-to-api-calls"""
    sent: Final = _sent(
        opt_in.proxy, opt_in.wire, opt_in.model, False, metadata={"Team": "AI Platform", "trace": "t" * 80}
    )

    assert _decoded_labels(sent) == {"team": "ai_platform", "trace": "t" * 63}, sent.headers


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
def test_regression_vertex_claude_ids_and_end_user_ip_stay_out_of_named_metadata_labels(opt_in: OptInRig) -> None:
    headers: Final = {
        "x-litellm-session-id": "session-from-header",
        "x-litellm-agent-id": "agent-from-header",
        "traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
    }
    sent: Final = _sent(
        opt_in.proxy,
        opt_in.wire,
        opt_in.model,
        False,
        headers=headers,
        metadata={"team": "triage", "user_ip": "203.0.113.9"},
    )

    assert _decoded_labels(sent) == {"team": "triage"}, sent.headers


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
def test_regression_vertex_claude_deployment_that_drops_labels_sends_no_metadata_labels(opt_in: OptInRig) -> None:
    sent: Final = _sent(opt_in.proxy, opt_in.wire, opt_in.labels_dropped_model, False, metadata=_LABELS)

    assert "labels" not in _JSON_OBJECT.validate_json(sent.body), sent.body
    assert _LABELS_HEADER not in sent.headers, sent.headers
