import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Semaphore
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.database import read_rows
from integration._support.openai_wire import responses_reply
from integration._support.process import owned_proxy
from integration._support.responses_stream import spend_row
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

_LOGGERS: Final = """
import json
import os

import httpx

from litellm.integrations.custom_logger import CustomLogger


async def _post(path, body):
    async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
        (await client.post(os.environ["LOG_SINK_URL"] + path, content=json.dumps(body, default=str))).raise_for_status()


class WaitsForTheFallback(CustomLogger):
    async def async_logging_hook(self, kwargs, result, call_type):
        if kwargs.get("standard_logging_object"):
            await _post("/before-delivery", {})
        return kwargs, result

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        await _post("/wait-for-fallback", {})


class Records(CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        await _post(
            "/logged",
            {
                "messages": kwargs.get("messages"),
                "input": kwargs.get("input"),
                "request_body": ((kwargs.get("litellm_params") or {}).get("proxy_server_request") or {}).get("body"),
                "standard_logging_object": kwargs.get("standard_logging_object"),
                **({"provider_request": kwargs.get("additional_args")} if kwargs.get("no-log") else {}),
            },
        )

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        await _post("/failed", {})


waits = WaitsForTheFallback()
records = Records()
"""


def _event(payload: Mapping[str, JsonValue]) -> bytes:
    return f"event: {payload['type']}\ndata: {json.dumps(payload)}\n\n".encode()


def _refused_stream(model: str) -> Reply:
    message: Final[dict[str, JsonValue]] = {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 1},
    }
    delta: Final[dict[str, JsonValue]] = {
        "stop_reason": "refusal",
        "stop_sequence": None,
        "stop_details": {"type": "refusal", "category": None, "explanation": "declined"},
    }
    return Reply(
        content_type="text/event-stream",
        chunks=(
            _event({"type": "message_start", "message": message}),
            _event({"type": "message_delta", "delta": delta, "usage": {"output_tokens": 2}}),
            _event({"type": "message_stop"}),
        ),
    )


def _answer_whose_completed_event_has_no_output(model: str) -> Reply:
    answer: Final = responses_reply(uuid.uuid4().hex, model, "answered without output", stream=True)
    *streamed, closing = answer.chunks
    *before, completed, _ = closing.decode().split("\n\n")
    prefix, data = completed.split("data: ", 1)
    event: Final = json.loads(data)
    without_output: Final = {**event, "response": {**event["response"], "output": None}}
    closed: Final = "\n\n".join((*before, f"{prefix}data: {json.dumps(without_output)}", ""))
    return Reply(content_type=answer.content_type, chunks=(*streamed, closed.encode()))


@dataclass(frozen=True, slots=True)
class _Rig:
    proxy: Gateway
    provider: Wire
    sink: Wire
    deliverable: Event

    def logged(self) -> tuple[Mapping[str, JsonValue], ...]:
        return tuple(json.loads(request.body) for request in self.sink.drain() if request.target == "/logged")


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("fallback-message-redaction")
    fallback_started: Final = Semaphore(0)
    deliverable: Final = Event()
    deliverable.set()

    def answer(request: Request) -> Reply:
        body: Final = json.loads(request.body)
        if request.target == "/v1/messages":
            return _refused_stream(body["model"])
        fallback_started.release()
        if body["model"] == "gpt-5.4":
            return Reply(status=400, body=b'{"error": {"message": "made-up failure", "type": "invalid_request_error"}}')
        if body["model"] == "gpt-5.4-nano":
            return _answer_whose_completed_event_has_no_output(body["model"])
        return responses_reply(uuid.uuid4().hex, body["model"], "answered by the fallback", stream=body["stream"])

    def collect(request: Request) -> Reply:
        if request.target == "/wait-for-fallback":
            assert fallback_started.acquire(timeout=20)
        if request.target == "/failed":
            deliverable.set()
        if request.target == "/before-delivery":
            assert deliverable.wait(timeout=20)
        return Reply()

    with wire_server(answer) as provider, wire_server(collect) as sink, gateway_from_environment() as gateway:
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["model_list"] = [
            {
                "model_name": name,
                "litellm_params": {"model": model, "api_base": base, "api_key": "synthetic-provider-key"},
            }
            for name, model, base in (
                ("refuses", "anthropic/claude-haiku-5-5", provider.url),
                ("also-refuses", "anthropic/claude-haiku-5-5", provider.url),
                ("answers", "openai/gpt-5.4-mini", provider.url + "/v1"),
                ("fails", "openai/gpt-5.4", provider.url + "/v1"),
                ("answers-without-output", "openai/gpt-5.4-nano", provider.url + "/v1"),
            )
        ]
        config["litellm_settings"].update(
            {"callbacks": ["fallback_loggers.waits", "fallback_loggers.records"], "no_log_mode": "redact"}
        )
        _ = (directory / "fallback_loggers.py").write_text(_LOGGERS)
        path: Final = directory / "fallback-message-redaction.yaml"
        _ = path.write_text(yaml.safe_dump(config))
        with owned_proxy(gateway, directory, {"LOG_SINK_URL": sink.url}, config=path, workers=2) as proxy:
            yield _Rig(proxy=proxy, provider=provider, sink=sink, deliverable=deliverable)


@pytest.mark.parametrize("refusals", (("refuses",), ("refuses", "also-refuses")), ids=("one-hop", "two-hops"))
@pytest.mark.parametrize(
    ("headers", "extra", "redacted"),
    (
        pytest.param({"x-litellm-enable-message-redaction": "true"}, {}, True, id="message-redaction"),
        pytest.param({}, {"no-log": True}, True, id="no-log-redact-mode"),
        pytest.param({}, {}, False, id="unredacted"),
    ),
)
def test_a_stream_answered_by_a_content_policy_fallback_logs_the_request_as_configured(
    rig: _Rig, headers: Mapping[str, str], extra: Mapping[str, JsonValue], redacted: bool, refusals: tuple[str, ...]
) -> None:
    for _ in range(3):
        marker: Final = f"made-up-prompt-{uuid.uuid4().hex}"
        response: Final = rig.proxy.request(
            "POST",
            "/v1/messages",
            {
                "model": "refuses",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": marker}],
                "content_policy_fallbacks": [{"refuses": [*refusals[1:], "answers"]}],
                **extra,
            },
            headers=headers,
        )
        assert response.status_code == 200, response.text
        assert "answered by the fallback" in response.text
        sent: Final = tuple((request.target, marker in request.body.decode()) for request in rig.provider.drain())
        assert sent == (*(("/v1/messages", True) for _ in refusals), ("/v1/responses", True))

        events: Final = eventually(rig.logged, bool, seconds=30)
        assert len(events) == 1, events
        assert (marker not in json.dumps(events[0])) is redacted, events[0]


@pytest.mark.parametrize(
    "headers", ({}, {"x-litellm-enable-message-redaction": "true"}), ids=("unredacted", "redacted")
)
def test_a_bridged_stream_whose_completed_event_has_no_output_is_logged(rig: _Rig, headers: Mapping[str, str]) -> None:
    response: Final = rig.proxy.request(
        "POST",
        "/v1/messages",
        {
            "model": "answers-without-output",
            "max_tokens": 64,
            "stream": True,
            "messages": [{"role": "user", "content": f"made-up-prompt-{uuid.uuid4().hex}"}],
        },
        headers=headers,
    )
    assert response.status_code == 200, response.text
    assert "answered without output" in response.text
    assert tuple(request.target for request in rig.provider.drain()) == ("/v1/responses",)

    assert len(eventually(rig.logged, bool, seconds=30)) == 1
    _ = spend_row(response.headers["x-litellm-call-id"])


@pytest.mark.parametrize(
    "headers", ({}, {"x-litellm-enable-message-redaction": "true"}), ids=("unredacted", "redacted")
)
def test_a_refusal_whose_fallback_fails_first_has_the_same_spend_row_with_redaction_on(
    rig: _Rig, headers: Mapping[str, str]
) -> None:
    marker: Final = f"made-up-prompt-{uuid.uuid4().hex}"
    rig.deliverable.clear()
    response: Final = rig.proxy.request(
        "POST",
        "/v1/messages",
        {
            "model": "refuses",
            "max_tokens": 64,
            "stream": True,
            "messages": [{"role": "user", "content": marker}],
            "content_policy_fallbacks": [{"refuses": ["fails"]}],
        },
        headers=headers,
    )
    assert tuple(request.target for request in rig.provider.drain()) == ("/v1/messages", "/v1/responses")

    events: Final = eventually(rig.logged, bool, seconds=30)
    assert len(events) == 1, events
    assert (marker not in json.dumps(events[0])) is bool(headers), events[0]
    rows: Final = eventually(
        lambda: read_rows(
            "SELECT status, spend, model, model_group, custom_llm_provider, model_id, api_base "
            'FROM "LiteLLM_SpendLogs" WHERE litellm_call_id = %s ORDER BY status',
            (response.headers["x-litellm-call-id"],),
        ),
        lambda found: len(found) == 2,
        seconds=70,
    )
    failure, refusal = rows
    assert (failure["spend"], failure["status"]) == (0, "failure")
    assert refusal == {**failure, "status": "success", "model_group": "fails"}
