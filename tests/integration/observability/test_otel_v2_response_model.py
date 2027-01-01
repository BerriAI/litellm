import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.otlp_sink import SpanSinks, recorded_spans
from integration._support.process import owned_proxy
from integration._support.renamed_reply_probe import BLOCKS_REPLY, RENAMES_REPLY
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(300)

SERVED: Final = "gpt-4o-mini-2024-07-18"
USAGE: Final = {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}

POST_CALL_GUARDRAIL: Final = {
    "guardrail_name": "output-filter",
    "litellm_params": {
        "guardrail": "litellm_content_filter",
        "mode": "post_call",
        "default_on": False,
        "blocked_words": [{"keyword": "never-said", "action": "BLOCK"}],
    },
}


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    sink: str
    group: str
    chat_only_group: str
    claude_group: str
    responses_only_group: str
    failing_group: str


def _sse(*events: Mapping[str, object]) -> Reply:
    return Reply(
        content_type="text/event-stream",
        chunks=(*(f"data: {json.dumps(event)}\n\n".encode() for event in events), b"data: [DONE]\n\n"),
    )


def _responses_reply(stream: bool) -> Reply:
    message: Final = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
    }
    response: Final = {
        "id": "resp_" + uuid.uuid4().hex,
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": SERVED,
        "output": [message],
        "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
    }
    if not stream:
        return Reply(body=json.dumps(response).encode())
    created: Final = {**response, "status": "in_progress", "output": [], "usage": None}
    return _sse(
        {"type": "response.created", "sequence_number": 0, "response": created},
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "ok",
        },
        {"type": "response.completed", "sequence_number": 2, "response": response},
    )


def _messages_reply(stream: bool) -> Reply:
    message: Final = {
        "id": "msg_" + uuid.uuid4().hex,
        "type": "message",
        "role": "assistant",
        "model": SERVED,
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 1},
    }
    if not stream:
        return Reply(body=json.dumps(message).encode())
    events: Final = (
        {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    )
    return Reply(
        content_type="text/event-stream",
        chunks=tuple(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events),
    )


def _upstream(request: Request) -> Reply:
    if request.method != "POST":
        return Reply(body=json.dumps({"object": "list", "data": []}).encode())
    body: Final = json.loads(request.body)
    if body["model"] == "always-fails":
        return Reply(status=500, body=json.dumps({"error": {"message": "down", "type": "server_error"}}).encode())
    stream: Final = body.get("stream") is True
    if request.target.endswith("/responses"):
        return _responses_reply(stream)
    if request.target.endswith("/messages"):
        return _messages_reply(stream)
    if request.target.endswith("/embeddings"):
        row: Final = {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}
        return Reply(body=json.dumps({"object": "list", "model": SERVED, "data": [row], "usage": USAGE}).encode())
    head: Final = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": 1, "model": SERVED}
    if stream:
        chunk: Final = {**head, "object": "chat.completion.chunk"}
        return _sse(
            {**chunk, "choices": [{"index": 0, "delta": {"content": "ok"}}]},
            {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {**chunk, "choices": [], "usage": USAGE},
        )
    choice: Final = {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    return Reply(body=json.dumps({**head, "object": "chat.completion", "choices": [choice], "usage": USAGE}).encode())


@pytest.fixture(scope="module", params=[False, True], ids=["no-guardrail", "post-call-guardrail"])
def rig(
    request: pytest.FixtureRequest, audit_sinks: SpanSinks, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Rig]:
    group: Final = "support-bot-" + uuid.uuid4().hex[:8]
    chat_only_group: Final = "chat-only-" + uuid.uuid4().hex[:8]
    claude_group: Final = "claude-" + uuid.uuid4().hex[:8]
    responses_only_group: Final = "responses-only-" + uuid.uuid4().hex[:8]
    failing_group: Final = "failing-" + uuid.uuid4().hex[:8]
    directory: Final = tmp_path_factory.mktemp("otel-v2-response-model")
    base_config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    with gateway_from_environment() as gateway, wire_server(_upstream) as provider:
        deployment: Final = {"api_base": provider.url, "api_key": "synthetic"}
        config: Final = {
            **base_config,
            **({"guardrails": [POST_CALL_GUARDRAIL]} if request.param else {}),
            "litellm_settings": {
                **base_config.get("litellm_settings", {}),
                "callbacks": ["otel", "integration._support.renamed_reply_probe.probe"],
            },
            "router_settings": {
                **base_config.get("router_settings", {}),
                "num_retries": 0,
                "fallbacks": [{failing_group: [group]}],
            },
            "callback_settings": {
                "otel": {"exporter": "http/json", "endpoint": audit_sinks.operator, "use_simple_processor": True}
            },
            "model_list": [
                {"model_name": group, "litellm_params": {"model": "openai/gpt-4o-mini", **deployment}},
                {"model_name": chat_only_group, "litellm_params": {"model": "databricks/gpt-4o-mini", **deployment}},
                {"model_name": claude_group, "litellm_params": {"model": "anthropic/claude-sonnet-4-5", **deployment}},
                {
                    "model_name": responses_only_group,
                    "litellm_params": {"model": "openai/responses/gpt-4o-mini", **deployment},
                },
                {"model_name": failing_group, "litellm_params": {"model": "openai/always-fails", **deployment}},
            ],
        }
        path: Final = directory / "otel_v2_response_model.yaml"
        path.write_text(yaml.safe_dump(config))
        overrides: Final = {
            "OTEL_EXPORTER": "http/json",
            "OTEL_ENDPOINT": audit_sinks.operator,
            "LITELLM_OTEL_V2": "1",
        }
        with owned_proxy(gateway, directory, overrides, config=path) as proxy:
            yield Rig(
                proxy=proxy,
                sink=audit_sinks.operator,
                group=group,
                chat_only_group=chat_only_group,
                claude_group=claude_group,
                responses_only_group=responses_only_group,
                failing_group=failing_group,
            )


@pytest.mark.parametrize(
    ("route", "requested", "served", "stream"),
    [
        pytest.param("/v1/chat/completions", "group", "group", False, id="chat"),
        pytest.param("/v1/chat/completions", "group", "group", True, id="chat-stream"),
        pytest.param("/v1/chat/completions", "chat_only_group", "chat_only_group", False, id="chat-prefixed"),
        pytest.param("/v1/chat/completions", "chat_only_group", "chat_only_group", True, id="chat-prefixed-stream"),
        pytest.param(
            "/v1/chat/completions", "responses_only_group", "responses_only_group", False, id="chat-over-responses"
        ),
        pytest.param(
            "/v1/chat/completions",
            "responses_only_group",
            "responses_only_group",
            True,
            id="chat-over-responses-stream",
        ),
        pytest.param("/v1/chat/completions", "failing_group", "group", False, id="chat-fallback"),
        pytest.param("/v1/chat/completions", "failing_group", "group", True, id="chat-fallback-stream"),
        pytest.param("/v1/responses", "group", "group", False, id="responses"),
        pytest.param("/v1/responses", "group", "group", True, id="responses-stream"),
        pytest.param("/v1/responses", "chat_only_group", "chat_only_group", False, id="responses-over-chat"),
        pytest.param("/v1/responses", "chat_only_group", "chat_only_group", True, id="responses-over-chat-stream"),
        pytest.param("/v1/messages", "group", "group", False, id="messages-over-responses"),
        pytest.param("/v1/messages", "group", "group", True, id="messages-over-responses-stream"),
        pytest.param("/v1/messages", "chat_only_group", "chat_only_group", False, id="messages-over-chat"),
        pytest.param("/v1/messages", "chat_only_group", "chat_only_group", True, id="messages-over-chat-stream"),
        pytest.param("/v1/messages", "claude_group", "claude_group", False, id="messages-native"),
        pytest.param("/v1/messages", "claude_group", "claude_group", True, id="messages-native-stream"),
        pytest.param("/v1/embeddings", "group", "group", False, id="embeddings"),
    ],
)
def test_llm_span_response_model_names_the_model_the_provider_returned(
    rig: Rig, route: str, requested: str, served: str, stream: bool
) -> None:
    prompt: Final = "hi " + uuid.uuid4().hex
    takes_input: Final = route in ("/v1/responses", "/v1/embeddings")
    served_group: Final = getattr(rig, served)
    body: Final[dict[str, JsonValue]] = {
        "model": getattr(rig, requested),
        **({"stream": True} if stream else {}),
        **({"input": prompt} if takes_input else {"messages": [{"role": "user", "content": prompt}]}),
        **({"max_tokens": 16} if route == "/v1/messages" else {}),
    }
    start, _ = recorded_spans(rig.sink)
    response: Final = rig.proxy.request("POST", route, body)
    assert response.status_code == 200, response.text

    def served_span() -> Mapping[str, JsonValue] | None:
        return next(
            (
                span["attributes"]
                for span in recorded_spans(rig.sink, start)[1]
                if span["attributes"].get("gen_ai.request.model") == served_group
                and "gen_ai.response.model" in span["attributes"]
            ),
            None,
        )

    attributes: Final = eventually(served_span, lambda found: found is not None, seconds=60)
    assert attributes is not None
    assert attributes["gen_ai.response.model"] == SERVED, json.dumps(attributes, sort_keys=True, default=str)


@pytest.mark.parametrize(
    ("requested", "stream"),
    [
        pytest.param("group", False, id="chat"),
        pytest.param("group", True, id="chat-stream"),
        pytest.param("chat_only_group", False, id="chat-prefixed"),
        pytest.param("chat_only_group", True, id="chat-prefixed-stream"),
        pytest.param("responses_only_group", False, id="chat-over-responses"),
    ],
)
def test_a_chat_reply_served_from_the_cache_names_the_model_the_provider_returned(
    rig: Rig, requested: str, stream: bool
) -> None:
    body: Final[dict[str, JsonValue]] = {
        "model": getattr(rig, requested),
        "messages": [{"role": "user", "content": "hi " + uuid.uuid4().hex}],
        **({"stream": True} if stream else {}),
    }
    start, _ = recorded_spans(rig.sink)

    def cache_hit_span() -> Mapping[str, JsonValue] | None:
        response: Final = rig.proxy.request("POST", "/v1/chat/completions", body)
        assert response.status_code == 200, response.text
        reply_id: Final = json.loads(response.text.splitlines()[0].removeprefix("data: "))["id"]
        return next(
            (
                span["attributes"]
                for span in recorded_spans(rig.sink, start)[1]
                if span["attributes"].get("gen_ai.response.id") == reply_id
                and span["attributes"].get("litellm.cache_hit") is True
                and "gen_ai.response.model" in span["attributes"]
            ),
            None,
        )

    attributes: Final = eventually(cache_hit_span, lambda found: found is not None, seconds=60)
    assert attributes is not None
    assert attributes["gen_ai.response.model"] == SERVED, json.dumps(attributes, sort_keys=True, default=str)


@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/responses"])
@pytest.mark.parametrize(
    ("user", "status"),
    [pytest.param(RENAMES_REPLY, 200, id="renamed"), pytest.param(BLOCKS_REPLY, 400, id="blocked")],
)
def test_a_hook_that_changes_the_reply_leaves_the_model_the_provider_returned_on_the_span(
    rig: Rig, route: str, user: str, status: int
) -> None:
    prompt: Final = "hi " + uuid.uuid4().hex
    body: Final[dict[str, JsonValue]] = {
        "model": rig.group,
        "user": user,
        **({"input": prompt} if route == "/v1/responses" else {"messages": [{"role": "user", "content": prompt}]}),
    }
    start, _ = recorded_spans(rig.sink)
    trace_id: Final = uuid.uuid4().hex
    response: Final = rig.proxy.request(
        "POST", route, body, headers={"traceparent": f"00-{trace_id}-{trace_id[:16]}-01"}
    )
    assert response.status_code == status, response.text

    def llm_span() -> Mapping[str, JsonValue] | None:
        return next(
            (
                span["attributes"]
                for span in recorded_spans(rig.sink, start)[1]
                if span["trace_id"] == trace_id and "gen_ai.response.model" in span["attributes"]
            ),
            None,
        )

    attributes: Final = eventually(llm_span, lambda found: found is not None, seconds=60)
    assert attributes is not None
    assert attributes["gen_ai.response.model"] == SERVED, json.dumps(attributes, sort_keys=True, default=str)
