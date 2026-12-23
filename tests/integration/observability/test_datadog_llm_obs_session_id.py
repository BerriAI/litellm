import json
import uuid
from collections.abc import Iterator, Mapping
from itertools import chain
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.mcp import EntryPoint, McpCaller, mcp_peer, register_mcp, tool_names
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(180)

ANTHROPIC_MESSAGE: Final = {
    "id": "msg_session",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5-6",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 7, "output_tokens": 2},
}


def _anthropic(_request: Request) -> Reply:
    return Reply(body=json.dumps(ANTHROPIC_MESSAGE).encode())


def _llm_obs_intake(request: Request) -> Reply:
    assert request.target == "/api/intake/llm-obs/v1/trace/spans", request.target
    return Reply(status=202, body=b"{}")


@pytest.fixture(scope="module")
def intake() -> Iterator[Wire]:
    with wire_server(_llm_obs_intake) as wire:
        yield wire


@pytest.fixture(scope="module")
def proxy(tmp_path_factory: pytest.TempPathFactory, intake: Wire) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("datadog_llm_obs")
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    settings: Final = {**config.get("litellm_settings", {}), "callbacks": ["datadog_llm_observability"]}
    path: Final = directory / "config.yaml"
    path.write_text(yaml.safe_dump({**config, "litellm_settings": settings}))
    environment: Final = {"DD_API_KEY": "integration-dd-key", "DD_SITE": "datadog.invalid", "DD_BASE_URL": intake.url}
    with (
        gateway_from_environment() as base,
        owned_proxy(base, directory, environment, config=path) as owned,
    ):
        yield owned


def _spans(request: Request) -> tuple[Mapping[str, JsonValue], ...]:
    return tuple(json.loads(request.body)["data"]["attributes"]["spans"])


def _new_spans_mentioning(intake: Wire, marker: str) -> tuple[Mapping[str, JsonValue], ...]:
    spans: Final = chain.from_iterable(map(_spans, intake.drain()))
    return tuple(span for span in spans if marker in json.dumps(span["meta"]["input"]))


def _new_spans_in_trace(intake: Wire, trace_id: str) -> tuple[Mapping[str, JsonValue], ...]:
    spans: Final = chain.from_iterable(map(_spans, intake.drain()))
    return tuple(span for span in spans if span["trace_id"] == trace_id)


@pytest.mark.parametrize(
    ("path", "headers", "body", "expected"),
    [
        ("/v1/messages", {"x-claude-code-session-id": "{session}"}, {}, True),
        ("/v1/chat/completions", {"x-litellm-session-id": "{session}"}, {}, True),
        ("/v1/chat/completions", {}, {"metadata": {"session_id": "{session}"}}, True),
        (
            "/v1/chat/completions",
            {"x-litellm-trace-id": "{session}"},
            {"metadata": {"session_id": "{session}"}},
            True,
        ),
        ("/v1/messages", {}, {}, False),
        ("/v1/chat/completions", {"x-litellm-trace-id": "{session}"}, {}, False),
        ("/v1/chat/completions", {}, {"metadata": {"trace_id": "{session}"}}, False),
    ],
    ids=[
        "claude-code-header",
        "litellm-session-header",
        "body-metadata",
        "body-metadata-equal-to-the-trace-id-header",
        "no-session",
        "trace-id-header-is-not-a-session",
        "trace-id-metadata-is-not-a-session",
    ],
)
def test_llm_obs_spans_carry_the_callers_session_id_and_only_that(
    proxy: Gateway,
    intake: Wire,
    path: str,
    headers: Mapping[str, str],
    body: Mapping[str, JsonValue],
    expected: bool,
) -> None:
    session: Final = str(uuid.uuid4())
    marker: Final = f"marker-{uuid.uuid4().hex}"
    with wire_server(_anthropic) as provider, proxy.scenario() as scenario:
        model: Final = scenario.model(model="anthropic/claude-sonnet-5-6", api_base=provider.url)
        response: Final = proxy.request(
            "POST",
            path,
            {
                "model": model,
                "max_tokens": 20,
                "messages": [{"role": "user", "content": marker}],
                **json.loads(json.dumps(body).replace("{session}", session)),
            },
            headers={name: value.replace("{session}", session) for name, value in headers.items()},
        )
        assert response.status_code == 200, response.text
        spans: Final = eventually(lambda: _new_spans_mentioning(intake, marker), lambda found: len(found) == 1, 40)
    assert [span.get("session_id", "absent") for span in spans] == [session if expected else "absent"]


@pytest.mark.parametrize("entry", ["mcp", "rest"])
@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"x-claude-code-session-id": "{sent}"}, "{sent}"),
        ({"x-litellm-trace-id": "{sent}"}, "absent"),
        ({"x-litellm-trace-id": "{sent}", "x-session-id": "conversation-{sent}"}, "conversation-{sent}"),
        ({"baggage": "session.id={sent}"}, "{sent}"),
    ],
    ids=["session", "trace", "another-session-header-beside-a-trace", "baggage"],
)
def test_an_mcp_tool_call_span_carries_the_callers_session_id_and_never_a_trace_id(
    proxy: Gateway, intake: Wire, entry: EntryPoint, headers: Mapping[str, str], expected: str
) -> None:
    sent: Final = str(uuid.uuid4())
    with mcp_peer() as peer, proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, "dd" + uuid.uuid4().hex[:8])
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        add: Final = tool_names(proxy, key, server_id)["add"]
        caller: Final = McpCaller(
            proxy, key, entry, headers={name: value.format(sent=sent) for name, value in headers.items()}
        )
        assert caller.call(add, {"a": 2, "b": 3}, server_id).ok
        spans: Final = eventually(lambda: _new_spans_in_trace(intake, sent), lambda found: len(found) == 1, 40)
    assert [span.get("session_id", "absent") for span in spans] == [expected.format(sent=sent)]
