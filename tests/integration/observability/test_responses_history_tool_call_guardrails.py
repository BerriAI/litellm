"""LIT-11869: the function_call, custom_tool_call, tool_search_call and mcp_call items already in a /v1/responses
``input`` reach every request guardrail, as an earlier assistant tool call on /v1/chat/completions does.

One two-worker proxy carries every guardrail below. The provider, Presidio, PANW and Bedrock are wire
peers, so each test reads the exact bodies the proxy sent them."""

import json
import re
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Final

import httpx2 as httpx
import psutil
import pytest
import yaml
from integration._support.anthropic_sse import message_json, message_stream
from integration._support.client import Gateway, eventually, gateway_from_environment, list_value, object_value
from integration._support.openai_wire import answering_model_discovery, chat_reply, responses_reply
from integration._support.process import OwnedProxy, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

EMAIL: Final = "jane.doe@example.com"
PHONE: Final = "555-123-4567"
FRUIT: Final = "persimmon"
UNANALYZABLE: Final = "unanalyzable"
STREET: Final = "Elm Street"
SEALED: Final = "sealed"
RECOGNIZERS: Final = {"EMAIL_ADDRESS": r"[a-z0-9][a-z0-9.]*@example\.com", "PHONE_NUMBER": re.escape(PHONE)}
RESPONSES_MODEL: Final = "history-responses"
CHAT_MODEL: Final = "history-chat"
CLAUDE_MODEL: Final = "history-claude"
PRESIDIO: Final = "history-presidio-mask"
PRESIDIO_DEFAULT: Final = "history-presidio-default"
FILTER_BLOCK: Final = "history-filter-block"
FILTER_MASK: Final = "history-filter-mask"
FILTER_RESULTS_ONLY: Final = "history-filter-tool-results-only"
FILTER_OBSERVE: Final = "history-filter-observe"
FILTER_DURING: Final = "history-filter-during"
PANW_LATEST: Final = "history-panw-latest-role"
BEDROCK_TOOL_TEXT: Final = "history-bedrock-tool-text"
BEDROCK_LATEST: Final = "history-bedrock-latest-role"
CODE_REDACTS: Final = "history-code-redacts"
CODE_DROPS: Final = "history-code-drops"
CODE_RESHAPES: Final = "history-code-reshapes"
CODE_WITHHOLDS: Final = "history-code-withholds"
BEDROCK_ID: Final = "history-guard"
BEDROCK_APPLY: Final = f"/guardrail/{BEDROCK_ID}/version/DRAFT/apply"
_JSON: Final = TypeAdapter(dict[str, JsonValue])

_REDACTS: Final = """
def apply_guardrail(inputs, request_data, input_type):
    calls = inputs.get("tool_calls") or []
    if input_type != "request" or len(calls) == 0:
        return allow()
    redacted = []
    for call in calls:
        function = call["function"]
        redacted.append({
            "id": call.get("id"),
            "type": "function",
            "function": {"name": function["name"], "arguments": function["arguments"].replace("persimmon", "[FRUIT]")},
        })
    return modify(tool_calls=redacted)
"""
_DROPS: Final = """
def apply_guardrail(inputs, request_data, input_type):
    if input_type == "request" and inputs.get("tool_calls"):
        return modify(tool_calls=[])
    return allow()
"""
_WITHHOLDS: Final = """
def apply_guardrail(inputs, request_data, input_type):
    calls = inputs.get("tool_calls") or []
    if input_type != "request" or len(calls) == 0:
        return allow()
    withheld = []
    for call in calls:
        function = {"name": call["function"]["name"], "arguments": "withheld"}
        withheld.append({"id": call.get("id"), "type": "function", "function": function})
    return modify(tool_calls=withheld)
"""
_RESHAPES: Final = """
def apply_guardrail(inputs, request_data, input_type):
    calls = inputs.get("tool_calls") or []
    if input_type != "request" or len(calls) == 0:
        return allow()
    reshaped = []
    for call in calls:
        reshaped.append({"id": call.get("id"), "type": "function", "function": {"name": call["function"]["name"], "arguments": {"redacted": True}}})
    return modify(tool_calls=reshaped)
"""


def _detect(entity: str, text: str) -> tuple[dict[str, JsonValue], ...]:
    return tuple(
        {"entity_type": entity, "start": match.start(), "end": match.end(), "score": 0.95}
        for match in re.finditer(RECOGNIZERS[entity], text)
    )


def _analyzer(outage: threading.Event, released: threading.Event) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        assert request.target == "/analyze", request.target
        assert released.wait(timeout=60), "a held scan was never released"
        if outage.is_set():
            return Reply(status=503, body=b'{"error": "scripted analyzer outage"}')
        body: Final = json.loads(request.body)
        if UNANALYZABLE in body["text"]:
            return Reply(status=503, body=b'{"error": "scripted analyzer refusal"}')
        requested: Final = body.get("entities") or list(RECOGNIZERS)
        findings: Final = list(chain.from_iterable(_detect(entity, body["text"]) for entity in requested))
        return Reply(body=json.dumps(findings).encode())

    return respond


def _anonymize(request: Request) -> Reply:
    assert request.target == "/anonymize", request.target
    body: Final = json.loads(request.body)
    spans: Final = sorted(body["analyzer_results"], key=lambda item: item["start"])
    pieces: Final = [
        body["text"][(spans[index - 1]["end"] if index else 0) : span["start"]] + f"<{span['entity_type']}>"
        for index, span in enumerate(spans)
    ]
    tail: Final = body["text"][spans[-1]["end"] :] if spans else body["text"]
    return Reply(body=json.dumps({"text": "".join(pieces) + tail, "items": []}).encode())


def _panw(request: Request) -> Reply:
    assert request.target == "/v1/scan/sync/request", request.target
    prompt: Final = json.loads(request.body)["contents"][0].get("prompt", "")
    if FRUIT in prompt:
        return Reply(
            body=json.dumps(
                {
                    "action": "block",
                    "category": "malicious",
                    "prompt_detected": {"dlp": True},
                    "scan_id": uuid.uuid4().hex,
                    "report_id": "R" + uuid.uuid4().hex,
                    "profile_name": "synthetic-profile",
                }
            ).encode()
        )
    return Reply(body=json.dumps({"action": "allow", "category": "benign", "prompt_detected": {}}).encode())


def _bedrock(request: Request) -> Reply:
    assert request.target == BEDROCK_APPLY, request.target
    texts: Final = [item["text"]["text"] for item in json.loads(request.body)["content"] if "text" in item]
    if any(FRUIT in text for text in texts):
        return Reply(
            body=json.dumps(
                {
                    "action": "GUARDRAIL_INTERVENED",
                    "outputs": [{"text": "blocked by synthetic policy"}],
                    "assessments": [
                        {"topicPolicy": {"topics": [{"name": "fruit", "type": "DENY", "action": "BLOCKED"}]}}
                    ],
                }
            ).encode()
        )
    if any(STREET in text or SEALED in text for text in texts):
        pii: Final = {"match": STREET, "type": "ADDRESS", "action": "ANONYMIZED"}
        return Reply(
            body=json.dumps(
                {
                    "action": "GUARDRAIL_INTERVENED",
                    "outputs": [
                        {"text": "withheld" if SEALED in text else text.replace(STREET, "{ADDRESS}")} for text in texts
                    ],
                    "assessments": [{"sensitiveInformationPolicy": {"piiEntities": [pii]}}],
                }
            ).encode()
        )
    return Reply(body=json.dumps({"action": "NONE", "outputs": [], "assessments": []}).encode())


def _provider(request: Request) -> Reply:
    body: Final = json.loads(request.body) if request.body else {}
    stream: Final = body.get("stream") is True
    if request.target == "/v1/responses":
        return responses_reply(f"resp_{uuid.uuid4().hex}", "gpt-5.4-mini", "Sent.", stream=stream)
    if request.target == "/v1/chat/completions":
        return chat_reply(f"chatcmpl-{uuid.uuid4().hex}", "gpt-5.4-mini", "Sent.", stream=stream)
    assert request.target == "/v1/messages", request.target
    if stream:
        return Reply(
            content_type="text/event-stream", chunks=message_stream(f"msg_{uuid.uuid4().hex}", "claude", "Sent.")
        )
    return Reply(body=message_json(f"msg_{uuid.uuid4().hex}", "claude-haiku-5-5", "Sent."))


def _guardrail(name: str, **params: JsonValue) -> dict[str, JsonValue]:
    return {"guardrail_name": name, "litellm_params": {"mode": "pre_call", "default_on": False, **params}}


def _config(directory: Path, provider: Wire, analyzer: Wire, anonymizer: Wire, panw: Wire, bedrock: Wire) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["litellm_settings"]["cache"] = False
    config["model_list"] = [
        {
            "model_name": name,
            "litellm_params": {
                "model": "openai/gpt-5.4-mini",
                "api_base": f"{provider.url}/v1",
                "api_key": "synthetic-openai-key",
            },
        }
        for name in (RESPONSES_MODEL, CHAT_MODEL)
    ] + [
        {
            "model_name": CLAUDE_MODEL,
            "litellm_params": {
                "model": "anthropic/claude-haiku-5-5",
                "api_base": provider.url,
                "api_key": "synthetic-anthropic-key",
            },
        }
    ]
    presidio: Final[dict[str, JsonValue]] = {
        "guardrail": "presidio",
        "presidio_analyzer_api_base": analyzer.url,
        "presidio_anonymizer_api_base": anonymizer.url,
    }
    config["guardrails"] = [
        _guardrail(PRESIDIO, **presidio, pii_entities_config={"EMAIL_ADDRESS": "MASK", "PHONE_NUMBER": "MASK"}),
        _guardrail(PRESIDIO_DEFAULT, **presidio),
        _guardrail(
            FILTER_BLOCK, guardrail="litellm_content_filter", blocked_words=[{"keyword": FRUIT, "action": "BLOCK"}]
        ),
        _guardrail(
            FILTER_MASK, guardrail="litellm_content_filter", blocked_words=[{"keyword": FRUIT, "action": "MASK"}]
        ),
        _guardrail(
            FILTER_RESULTS_ONLY,
            guardrail="litellm_content_filter",
            scan_only_tool_results=True,
            blocked_words=[{"keyword": FRUIT, "action": "BLOCK"}],
        ),
        *(
            {
                "guardrail_name": name,
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": mode,
                    "default_on": False,
                    "blocked_words": [{"keyword": FRUIT, "action": "BLOCK"}],
                },
            }
            for name, mode in ((FILTER_OBSERVE, "logging_only"), (FILTER_DURING, "during_call"))
        ),
        _guardrail(
            PANW_LATEST,
            guardrail="panw_prisma_airs",
            api_base=panw.url,
            api_key="synthetic-panw-key",
            profile_name="synthetic-profile",
            experimental_use_latest_role_message_only=True,
        ),
        *(
            _guardrail(
                name,
                guardrail="bedrock",
                guardrailIdentifier=BEDROCK_ID,
                guardrailVersion="DRAFT",
                aws_region_name="us-east-1",
                aws_access_key_id="synthetic-guardrail-access-key",
                aws_secret_access_key="synthetic-guardrail-secret",
                aws_bedrock_runtime_endpoint=bedrock.url,
                **{setting: True},
            )
            for name, setting in (
                (BEDROCK_TOOL_TEXT, "scan_tool_calls_as_text"),
                (BEDROCK_LATEST, "experimental_use_latest_role_message_only"),
            )
        ),
        _guardrail(CODE_REDACTS, guardrail="custom_code", custom_code=_REDACTS),
        _guardrail(CODE_DROPS, guardrail="custom_code", custom_code=_DROPS),
        _guardrail(CODE_RESHAPES, guardrail="custom_code", custom_code=_RESHAPES),
        _guardrail(CODE_WITHHOLDS, guardrail="custom_code", custom_code=_WITHHOLDS),
    ]
    path: Final = directory / "responses-history-tool-calls.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@dataclass(frozen=True, slots=True)
class Rig:
    owned: OwnedProxy
    provider: Wire
    analyzer: Wire
    panw: Wire
    bedrock: Wire
    outage: threading.Event
    released: threading.Event

    @property
    def proxy(self) -> Gateway:
        return self.owned.gateway

    def post(self, path: str, body: Mapping[str, JsonValue]) -> tuple[int, str]:
        with self.proxy.client.stream(
            "POST", path, json=dict(body), headers={"Authorization": f"Bearer {self.proxy.key}"}
        ) as response:
            return response.status_code, response.read().decode()

    def responses(self, guardrail: str, items: Sequence[JsonValue], *, stream: bool = False) -> tuple[int, str]:
        return self.post(
            "/v1/responses",
            {"model": RESPONSES_MODEL, "guardrails": [guardrail], "input": list(items), "stream": stream},
        )

    def sent(self) -> tuple[dict[str, JsonValue], ...]:
        return tuple(_JSON.validate_json(request.body) for request in self.provider.drain())


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("responses-history-tool-calls")
    outage: Final = threading.Event()
    released: Final = threading.Event()
    released.set()
    with (
        gateway_from_environment() as shared,
        wire_server(answering_model_discovery(_provider)) as provider,
        wire_server(_analyzer(outage, released)) as analyzer,
        wire_server(_anonymize) as anonymizer,
        wire_server(_panw) as panw,
        wire_server(_bedrock) as bedrock,
        owned_proxy_process(
            shared, directory, {}, config=_config(directory, provider, analyzer, anonymizer, panw, bedrock), workers=2
        ) as owned,
    ):
        yield Rig(owned, provider, analyzer, panw, bedrock, outage, released)


@pytest.fixture(autouse=True)
def _drained(rig: Rig) -> None:
    rig.outage.clear()
    rig.released.set()
    for wire in (rig.provider, rig.analyzer, rig.panw, rig.bedrock):
        wire.drain()


def _user(text: str) -> dict[str, JsonValue]:
    return {"role": "user", "content": text}


def _function_call(call_id: str, arguments: JsonValue, name: str = "send_email") -> dict[str, JsonValue]:
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": arguments}


def _output(call_id: str, output: str = "done") -> dict[str, JsonValue]:
    return {"type": "function_call_output", "call_id": call_id, "output": output}


def _custom_call(call_id: str, payload: str) -> dict[str, JsonValue]:
    return {"type": "custom_tool_call", "call_id": call_id, "name": "shell", "input": payload}


def _custom_output(call_id: str) -> dict[str, JsonValue]:
    return {"type": "custom_tool_call_output", "call_id": call_id, "output": "done"}


def _tool_search(call_id: str, arguments: JsonValue) -> dict[str, JsonValue]:
    return {
        "type": "tool_search_call",
        "id": call_id,
        "call_id": call_id,
        "status": "completed",
        "arguments": arguments,
    }


def _mcp_call(arguments: str, output: str = "done") -> dict[str, JsonValue]:
    return {
        "type": "mcp_call",
        "id": "mcp_1",
        "server_label": "docs",
        "name": "lookup",
        "arguments": arguments,
        "output": output,
        "error": None,
    }


def _one_body(rig: Rig, marker: str) -> dict[str, JsonValue]:
    bodies: Final = [body for body in rig.sent() if marker in json.dumps(body)]
    assert len(bodies) == 1, bodies
    return bodies[0]


def _items(body: Mapping[str, JsonValue], kind: str) -> list[dict[str, JsonValue]]:
    items: Final = body["input"]
    assert isinstance(items, list), body
    return [object_value(item) for item in items if object_value(item).get("type") == kind]


def _pii_history(marker: str) -> list[JsonValue]:
    return [
        _user(f"Email {EMAIL} the agenda"),
        _function_call("call_1", json.dumps({"to": EMAIL, "body": f"Call me on {PHONE}"})),
        _output("call_1", f"Sent to {EMAIL}"),
        _custom_call("ctc_1", f"mail --to {EMAIL}"),
        _custom_output("ctc_1"),
        _tool_search("ts_1", {"query": f"contacts for {EMAIL}"}),
        _tool_search("ts_2", f"find {EMAIL}"),
        _mcp_call(json.dumps({"person": EMAIL}), f"{EMAIL} answers on {PHONE}"),
        _user(f"{marker} who did you send it to?"),
    ]


@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
def test_presidio_masks_every_earlier_tool_call_kind_before_the_provider_sees_it(rig: Rig, stream: bool) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = rig.responses(PRESIDIO, _pii_history(marker), stream=stream)
    assert status == 200, text
    if stream:
        assert "response.completed" in text, text
    sent: Final = _one_body(rig, marker)
    assert EMAIL not in json.dumps(sent) and PHONE not in json.dumps(sent), sent
    assert [json.loads(str(item["arguments"])) for item in _items(sent, "function_call")] == [
        {"to": "<EMAIL_ADDRESS>", "body": "Call me on <PHONE_NUMBER>"}
    ]
    assert [item["input"] for item in _items(sent, "custom_tool_call")] == ["mail --to <EMAIL_ADDRESS>"]
    assert [(item["call_id"], item["arguments"]) for item in _items(sent, "tool_search_call")] == [
        ("ts_1", {"query": "contacts for <EMAIL_ADDRESS>"}),
        ("ts_2", "find <EMAIL_ADDRESS>"),
    ]
    assert _items(sent, "mcp_call") == [
        _mcp_call(json.dumps({"person": "<EMAIL_ADDRESS>"}), "<EMAIL_ADDRESS> answers on <PHONE_NUMBER>")
    ]
    items: Final = sent["input"]
    assert isinstance(items, list)
    assert [object_value(item).get("type") or object_value(item).get("role") for item in items] == [
        "user",
        "function_call",
        "function_call_output",
        "custom_tool_call",
        "custom_tool_call_output",
        "tool_search_call",
        "tool_search_call",
        "mcp_call",
        "user",
    ]


def test_presidio_masks_each_of_many_earlier_calls_at_its_own_position(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    people: Final = [f"user.{index}@example.com" for index in range(6)]
    history: Final[list[JsonValue]] = list(
        chain.from_iterable(
            (_function_call(f"call_{index}", json.dumps({"seq": index, "to": person})), _output(f"call_{index}"))
            for index, person in enumerate(people)
        )
    )
    plain: Final = json.dumps({"seq": 99, "to": "nobody"})
    status, text = rig.responses(
        PRESIDIO, [_user("send them"), *history, _function_call("call_plain", plain), _user(marker)]
    )
    assert status == 200, text
    calls: Final = _items(_one_body(rig, marker), "function_call")
    assert [(call["call_id"], json.loads(str(call["arguments"]))) for call in calls[:-1]] == [
        (f"call_{index}", {"seq": index, "to": "<EMAIL_ADDRESS>"}) for index in range(6)
    ]
    assert calls[-1]["arguments"] == plain


def test_presidio_masks_an_earlier_call_on_a_responses_request_bridged_to_anthropic(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = rig.post(
        "/v1/responses",
        {
            "model": CLAUDE_MODEL,
            "guardrails": [PRESIDIO],
            "input": [
                _user("Email the agenda"),
                _function_call("call_1", json.dumps({"to": EMAIL})),
                _output("call_1"),
                _user(marker),
            ],
        },
    )
    assert status == 200, text
    sent: Final = _one_body(rig, marker)
    messages: Final = sent["messages"]
    assert isinstance(messages, list)
    tool_uses: Final = [
        block
        for message in messages
        for block in (object_value(message).get("content") or [])
        if isinstance(block, dict) and block.get("type") == "tool_use"
    ]
    assert [block["input"] for block in tool_uses] == [{"to": "<EMAIL_ADDRESS>"}], sent


@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/messages"])
def test_chat_and_messages_already_mask_earlier_tool_calls(rig: Rig, endpoint: str) -> None:
    marker: Final = uuid.uuid4().hex
    arguments: Final = json.dumps({"to": EMAIL})
    body: Final[dict[str, JsonValue]] = (
        {
            "model": CHAT_MODEL,
            "messages": [
                _user("Email the agenda"),
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "send_email", "arguments": arguments}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "done"},
                _user(marker),
            ],
        }
        if endpoint == "/v1/chat/completions"
        else {
            "model": CLAUDE_MODEL,
            "max_tokens": 16,
            "messages": [
                _user("Email the agenda"),
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "send_email", "input": {"to": EMAIL}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "done"}]},
                _user(marker),
            ],
        }
    )
    status, text = rig.post(endpoint, {**body, "guardrails": [PRESIDIO]})
    assert status == 200, text
    sent: Final = json.dumps(_one_body(rig, marker))
    assert EMAIL not in sent and "<EMAIL_ADDRESS>" in sent, sent


def test_presidio_without_an_entity_config_leaves_earlier_tool_calls_as_sent(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    arguments: Final = json.dumps({"to": EMAIL})
    status, text = rig.responses(
        PRESIDIO_DEFAULT,
        [_user(f"Email {EMAIL}"), _function_call("call_1", arguments), _output("call_1"), _user(marker)],
    )
    assert status == 200, text
    sent: Final = _one_body(rig, marker)
    assert [item["arguments"] for item in _items(sent, "function_call")] == [arguments]
    items: Final = sent["input"]
    assert isinstance(items, list)
    assert object_value(items[0])["content"] == "Email <EMAIL_ADDRESS>", sent


def _blocked_then_control(rig: Rig, guardrail: str, items: Sequence[JsonValue], marker: str) -> tuple[int, str]:
    """The blocked request, then a clean control request, so the absence below shares one provider read."""
    blocked: Final = rig.responses(guardrail, items)
    control_marker: Final = uuid.uuid4().hex
    control: Final = rig.responses(guardrail, [_user(control_marker)])
    assert control[0] == 200, control[1]
    bodies: Final = [json.dumps(body) for body in rig.sent()]
    assert [body for body in bodies if control_marker in body] != [], bodies
    assert [body for body in bodies if marker in body] == [], bodies
    return blocked


FRUIT_CALLS: Final[Mapping[str, JsonValue]] = {
    "function_call": _function_call("call_1", json.dumps({"note": f"buy {FRUIT}"})),
    "custom_tool_call": _custom_call("ctc_1", f"echo {FRUIT}"),
    "tool_search_call": _tool_search("ts_1", {"query": f"{FRUIT} shops"}),
    "mcp_call": _mcp_call(json.dumps({"note": f"buy {FRUIT}"})),
}
FRUIT_IN_MCP_RESULT: Final = _mcp_call("{}", f"{FRUIT} in stock")


def test_content_filter_blocks_an_input_that_holds_only_an_earlier_tool_call(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    only_call: Final = _function_call("call_1", json.dumps({"note": FRUIT, "marker": marker}))
    status, text = _blocked_then_control(rig, FILTER_BLOCK, [only_call], marker)
    assert status == 400, text


@pytest.mark.parametrize("item", [*FRUIT_CALLS.values(), FRUIT_IN_MCP_RESULT], ids=[*FRUIT_CALLS, "mcp_call result"])
def test_content_filter_blocks_a_word_inside_an_earlier_tool_call(rig: Rig, item: JsonValue) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = _blocked_then_control(rig, FILTER_BLOCK, [_user("go"), item, _user(marker)], marker)
    assert status == 400, text
    assert FRUIT in text, text


def test_content_filter_mask_rewrites_earlier_tool_calls_in_their_own_type(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = rig.responses(FILTER_MASK, [_user("go"), *FRUIT_CALLS.values(), _user(marker)])
    assert status == 200, text
    sent: Final = _one_body(rig, marker)
    assert FRUIT not in json.dumps(sent), sent
    assert [json.loads(str(item["arguments"])) for item in _items(sent, "function_call")] == [
        {"note": "buy [KEYWORD_REDACTED]"}
    ]
    assert [item["input"] for item in _items(sent, "custom_tool_call")] == ["echo [KEYWORD_REDACTED]"]
    assert [item["arguments"] for item in _items(sent, "tool_search_call")] == [{"query": "[KEYWORD_REDACTED] shops"}]
    assert _items(sent, "mcp_call") == [_mcp_call(json.dumps({"note": "buy [KEYWORD_REDACTED]"}))]


@pytest.mark.parametrize(
    "earlier",
    [[FRUIT_CALLS["function_call"], _output("call_1")], [FRUIT_IN_MCP_RESULT]],
    ids=["function_call", "mcp_call result"],
)
def test_a_during_call_filter_blocks_a_word_inside_an_earlier_tool_call(rig: Rig, earlier: list[JsonValue]) -> None:
    status, text = rig.responses(FILTER_DURING, [_user("go"), *earlier, _user("and now?")])
    assert status == 400, text


def test_two_guardrails_both_rewrite_the_same_earlier_tool_call(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    call: Final = _function_call("call_1", json.dumps({"to": EMAIL, "note": FRUIT}))
    status, text = rig.post(
        "/v1/responses",
        {
            "model": RESPONSES_MODEL,
            "guardrails": [PRESIDIO, FILTER_MASK],
            "input": [_user("go"), call, _output("call_1"), _user(marker)],
        },
    )
    assert status == 200, text
    assert [json.loads(str(item["arguments"])) for item in _items(_one_body(rig, marker), "function_call")] == [
        {"to": "<EMAIL_ADDRESS>", "note": "[KEYWORD_REDACTED]"}
    ]


def test_a_tool_results_only_guardrail_still_leaves_earlier_tool_calls_alone(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = rig.responses(
        FILTER_RESULTS_ONLY,
        [_user("go"), FRUIT_CALLS["function_call"], _output("call_1"), FRUIT_CALLS["mcp_call"], _user(marker)],
    )
    assert status == 200, text
    sent: Final = _one_body(rig, marker)
    assert [item["arguments"] for item in _items(sent, "function_call")] == [json.dumps({"note": f"buy {FRUIT}"})]
    assert _items(sent, "mcp_call") == [FRUIT_CALLS["mcp_call"]]
    for flagged in (
        [_function_call("call_1", "{}"), _output("call_1", f"{FRUIT} in stock")],
        [FRUIT_IN_MCP_RESULT],
    ):
        blocked = rig.responses(FILTER_RESULTS_ONLY, [_user("go"), *flagged, _user("x")])
        assert blocked[0] == 400, blocked[1]


def _panw_prompts(rig: Rig) -> list[str]:
    return [str(json.loads(request.body)["contents"][0].get("prompt")) for request in rig.panw.drain()]


@pytest.mark.parametrize("kind", ["function_call", "mcp_call"])
def test_panw_latest_role_only_also_scans_earlier_tool_calls(rig: Rig, kind: str) -> None:
    marker: Final = uuid.uuid4().hex
    arguments: Final = json.dumps({"city": "Paris"})
    latest: Final = f"{marker} and the weather?"
    earlier: Final = (
        [_mcp_call(arguments)]
        if kind == "mcp_call"
        else [_function_call("call_1", arguments, "lookup"), _output("call_1")]
    )
    status, text = rig.responses(PANW_LATEST, [_user("first turn"), *earlier, _user(latest)])
    assert status == 200, text
    assert _panw_prompts(rig) == [latest, f"lookup\n{arguments}"]
    assert len([body for body in rig.sent() if marker in json.dumps(body)]) == 1


def test_panw_latest_role_only_blocks_a_flagged_earlier_tool_call(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = _blocked_then_control(
        rig,
        PANW_LATEST,
        [_user("first turn"), FRUIT_CALLS["function_call"], _output("call_1"), _user(marker)],
        marker,
    )
    assert status == 400, text


@pytest.mark.parametrize("kind", ["function_call", "tool_search_call", "mcp_call"])
def test_bedrock_tool_text_scan_blocks_a_flagged_earlier_tool_call(rig: Rig, kind: str) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = _blocked_then_control(
        rig, BEDROCK_TOOL_TEXT, [_user("go"), FRUIT_CALLS[kind], _user(marker)], marker
    )
    assert status == 400, text


@pytest.mark.parametrize(
    ("item", "masked"),
    [
        (_function_call("call_1", json.dumps({"to": STREET})), json.dumps({"to": "{ADDRESS}"})),
        (_tool_search("ts_1", {"query": f"near {STREET}"}), {"query": "near {ADDRESS}"}),
        (_mcp_call(json.dumps({"to": STREET})), json.dumps({"to": "{ADDRESS}"})),
    ],
    ids=["function_call", "tool_search_call", "mcp_call"],
)
def test_bedrock_tool_text_mask_is_written_back_to_an_earlier_tool_call(
    rig: Rig, item: dict[str, JsonValue], masked: JsonValue
) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = rig.responses(BEDROCK_TOOL_TEXT, [_user("go"), item, _user(marker)])
    assert status == 200, text
    assert [sent["arguments"] for sent in _items(_one_body(rig, marker), str(item["type"]))] == [masked]


def test_bedrock_latest_role_only_still_masks_the_latest_message_after_an_earlier_mcp_call(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    earlier: Final = _mcp_call("{}", "three results")
    status, text = rig.responses(BEDROCK_LATEST, [_user("first turn"), earlier, _user(f"{marker} near {STREET}")])
    assert status == 200, text
    assert _one_body(rig, marker)["input"] == [_user("first turn"), earlier, _user(f"{marker} near {{ADDRESS}}")]


def test_a_custom_code_rewrite_of_earlier_tool_calls_reaches_the_provider(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = rig.responses(
        CODE_REDACTS, [_user("go"), FRUIT_CALLS["function_call"], _output("call_1"), _user(marker)]
    )
    assert status == 200, text
    assert [item["arguments"] for item in _items(_one_body(rig, marker), "function_call")] == [
        json.dumps({"note": "buy [FRUIT]"})
    ]


def _chat_tool_call_arguments(body: Mapping[str, JsonValue]) -> list[JsonValue]:
    return [
        object_value(object_value(call)["function"])["arguments"]
        for message in list_value(body["messages"])
        for call in list_value(object_value(message).get("tool_calls") or [])
    ]


@pytest.mark.parametrize(
    ("endpoint", "guardrail"),
    [
        ("/v1/responses", CODE_DROPS),
        ("/v1/chat/completions", CODE_DROPS),
    ],
    ids=["responses-fewer-calls", "chat-fewer-calls"],
)
def test_a_tool_call_answer_that_cannot_be_written_back_is_ignored(rig: Rig, endpoint: str, guardrail: str) -> None:
    marker: Final = uuid.uuid4().hex
    arguments: Final = json.dumps({"note": "keep me"})
    body: Final[dict[str, JsonValue]] = (
        {
            "model": RESPONSES_MODEL,
            "input": [_user("go"), _function_call("call_1", arguments), _output("call_1"), _user(marker)],
        }
        if endpoint == "/v1/responses"
        else {
            "model": CHAT_MODEL,
            "messages": [
                _user("go"),
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "send_email", "arguments": arguments}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "done"},
                _user(marker),
            ],
        }
    )
    status, text = rig.post(endpoint, {**body, "guardrails": [guardrail]})
    assert status == 200, text
    sent: Final = _one_body(rig, marker)
    calls: Final = (
        [item["arguments"] for item in _items(sent, "function_call")]
        if endpoint == "/v1/responses"
        else _chat_tool_call_arguments(sent)
    )
    assert calls == [arguments], sent


def test_a_tool_call_answer_with_object_arguments_reaches_the_provider_as_json_text(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = rig.responses(
        CODE_RESHAPES,
        [_user("go"), _function_call("call_1", json.dumps({"note": "keep me"})), _output("call_1"), _user(marker)],
    )
    assert status == 200, text
    assert [item["arguments"] for item in _items(_one_body(rig, marker), "function_call")] == [
        json.dumps({"redacted": True})
    ]


def test_a_tool_search_answer_that_cannot_be_written_back_fails_only_the_tool_text_guardrail(rig: Rig) -> None:
    query: Final[dict[str, JsonValue]] = {"query": f"{SEALED} files"}
    strict_marker: Final = uuid.uuid4().hex
    strict_status, strict_text = _blocked_then_control(
        rig, BEDROCK_TOOL_TEXT, [_user("go"), _tool_search("ts_1", query), _user(strict_marker)], strict_marker
    )
    assert strict_status == 400, strict_text
    marker: Final = uuid.uuid4().hex
    status, text = rig.responses(CODE_WITHHOLDS, [_user("go"), _tool_search("ts_1", query), _user(marker)])
    assert status == 200, text
    assert [item["arguments"] for item in _items(_one_body(rig, marker), "tool_search_call")] == [query]


def test_an_earlier_tool_call_presidio_cannot_analyze_fails_the_request_as_on_chat(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    arguments: Final = json.dumps({"note": UNANALYZABLE})
    status, text = _blocked_then_control(
        rig, PRESIDIO, [_user("go"), _function_call("call_1", arguments), _output("call_1"), _user(marker)], marker
    )
    chat_status, chat_text = rig.post(
        "/v1/chat/completions",
        {
            "model": CHAT_MODEL,
            "guardrails": [PRESIDIO],
            "messages": [
                _user("go"),
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "send_email", "arguments": arguments}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "done"},
                _user(marker),
            ],
        },
    )
    assert status == chat_status != 200, (text, chat_text)
    assert UNANALYZABLE not in text, text


MALFORMED: Final[Mapping[str, JsonValue]] = {
    "arguments-int": _function_call("call_1", 7),
    "arguments-list": _function_call("call_1", [EMAIL]),
    "arguments-null": _function_call("call_1", None),
    "arguments-empty": _function_call("call_1", ""),
    "arguments-missing": {"type": "function_call", "call_id": "call_1", "name": "send_email"},
    "name-missing": {"type": "function_call", "call_id": "call_1", "arguments": json.dumps({"to": EMAIL})},
    "arguments-5kb": _function_call("call_1", json.dumps({"pad": "x" * 5000, "to": EMAIL})),
    "custom-input-missing": {"type": "custom_tool_call", "call_id": "ctc_1", "name": "shell"},
    "tool-search-null": _tool_search("ts_1", None),
    "tool-search-list": _tool_search("ts_1", [EMAIL]),
    "tool-search-int": _tool_search("ts_1", 42),
    "mcp-arguments-int": {**_mcp_call("{}"), "arguments": 7},
    "mcp-arguments-dict": {**_mcp_call("{}"), "arguments": {"to": EMAIL}},
    "mcp-arguments-null": {**_mcp_call("{}"), "arguments": None},
    "mcp-arguments-missing": {key: value for key, value in _mcp_call("{}").items() if key != "arguments"},
    "mcp-arguments-5kb": _mcp_call(json.dumps({"pad": "x" * 5000, "to": EMAIL})),
    "mcp-output-null": {**_mcp_call(json.dumps({"to": EMAIL})), "output": None},
    "mcp-output-list": {**_mcp_call("{}"), "output": [{"type": "output_text", "text": "done"}]},
    "mcp-output-dict": {**_mcp_call("{}"), "output": {"status": "done"}},
    "mcp-output-int": {**_mcp_call("{}"), "output": 3},
    "mcp-id-missing": {key: value for key, value in _mcp_call(json.dumps({"to": EMAIL})).items() if key != "id"},
    "mcp-failed-call": {
        **_mcp_call(json.dumps({"to": EMAIL})),
        "output": None,
        "error": {"type": "mcp_tool_execution_error", "content": [{"type": "text", "text": "Repository not found."}]},
    },
}
MASKED_WHEN_MALFORMED: Final = frozenset(
    {"name-missing", "arguments-5kb", "mcp-arguments-5kb", "mcp-output-null", "mcp-id-missing", "mcp-failed-call"}
)


@pytest.mark.parametrize("case", list(MALFORMED))
def test_a_malformed_earlier_tool_call_still_reaches_the_provider(rig: Rig, case: str) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = rig.responses(PRESIDIO, [_user("go"), MALFORMED[case], MALFORMED[case], _user(marker)])
    assert status == 200, text
    sent: Final = _one_body(rig, marker)
    items: Final = sent["input"]
    assert isinstance(items, list) and len(items) == 4, sent
    if case in MASKED_WHEN_MALFORMED:
        assert EMAIL not in json.dumps(sent), sent


def _guardrail_entries(rig: Rig, response_id: str, name: str) -> list[dict[str, JsonValue]]:
    rows: Final = eventually(
        lambda: rig.proxy.rows('SELECT metadata FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (response_id,)),
        lambda values: len(values) == 1,
        seconds=70,
    )
    recorded: Final = object_value(rows[0]["metadata"]).get("guardrail_information")
    assert isinstance(recorded, list), rows
    return [entry for entry in (object_value(item) for item in recorded) if entry.get("guardrail_name") == name]


@pytest.mark.parametrize(
    ("item", "field"),
    [(FRUIT_CALLS["function_call"], "arguments"), (FRUIT_IN_MCP_RESULT, "output")],
    ids=["function_call", "mcp_call result"],
)
def test_a_logging_only_filter_records_a_word_inside_an_earlier_tool_call(
    rig: Rig, item: dict[str, JsonValue], field: str
) -> None:
    marker: Final = uuid.uuid4().hex
    status, text = rig.responses(FILTER_OBSERVE, [_user("go"), item, _user(marker)])
    assert status == 200, text
    assert [sent[field] for sent in _items(_one_body(rig, marker), str(item["type"]))] == [item[field]]
    entries: Final = _guardrail_entries(rig, str(json.loads(text)["id"]), FILTER_OBSERVE)
    flagged: Final = [entry for entry in entries if entry.get("guardrail_status") == "guardrail_flagged"]
    assert [entry.get("detection_method") for entry in flagged] == ["keyword"], entries


def _burst_request(rig: Rig, index: int, marker: str) -> tuple[str, Mapping[str, JsonValue]]:
    tag: Final = f"{marker}-{index}"
    shape: Final = index % 4
    if shape in (0, 1):
        return "/v1/responses", {
            "model": RESPONSES_MODEL,
            "guardrails": [PRESIDIO],
            "stream": shape == 1,
            "input": [
                _user("go"),
                _function_call("call_1", json.dumps({"to": EMAIL})),
                _output("call_1"),
                _mcp_call(json.dumps({"to": EMAIL}), f"{EMAIL} replied"),
                _user(tag),
            ],
        }
    if shape == 2:
        return "/v1/chat/completions", {
            "model": CHAT_MODEL,
            "guardrails": [PRESIDIO],
            "stream": True,
            "messages": [
                _user("go"),
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "send", "arguments": json.dumps({"to": EMAIL})},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "done"},
                _user(tag),
            ],
        }
    return "/v1/messages", {
        "model": CLAUDE_MODEL,
        "guardrails": [PRESIDIO],
        "max_tokens": 16,
        "messages": [
            _user("go"),
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t1", "name": "send", "input": {"to": EMAIL}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "done"}]},
            _user(tag),
        ],
    }


def _scanning_worker(rig: Rig) -> int | None:
    port: Final = httpx.URL(rig.analyzer.url).port
    return next(
        (
            pid
            for pid in rig.owned.worker_pids()
            if any(
                connection.raddr and connection.raddr.port == port and connection.status == psutil.CONN_ESTABLISHED
                for connection in psutil.Process(pid).net_connections(kind="tcp")
            )
        ),
        None,
    )


def _burst(rig: Rig, marker: str, size: int, while_scanning: Callable[[int], object] | None = None) -> list[int | None]:
    """Every request's status, with None for one whose connection died with its worker.

    ``while_scanning`` runs while every Presidio scan is held open, with the pid of a worker waiting on one."""

    def one(index: int) -> int | None:
        path, body = _burst_request(rig, index, marker)
        with httpx.Client(base_url=str(rig.proxy.client.base_url), timeout=120, trust_env=False) as client:
            try:
                response: Final = client.post(
                    path, json=dict(body), headers={"Authorization": f"Bearer {rig.proxy.key}"}
                )
            except httpx.TransportError:
                return None
            return response.status_code

    if while_scanning is not None:
        rig.released.clear()
    with ThreadPoolExecutor(max_workers=size) as pool:
        pending: Final = [pool.submit(one, index) for index in range(size)]
        if while_scanning is not None:
            try:
                scanning: Final = eventually(lambda: _scanning_worker(rig), lambda pid: pid is not None, seconds=30)
                assert scanning is not None
                while_scanning(scanning)
            finally:
                rig.released.set()
        return [future.result() for future in pending]


def _assert_each_reached_the_provider_once_and_masked(bodies: Sequence[str], marker: str, size: int) -> None:
    recovered: Final = [body for body in bodies if marker in body]
    assert sorted(re.findall(rf"{marker}-\d+", " ".join(recovered))) == sorted(
        f"{marker}-{index}" for index in range(size)
    )
    assert len(recovered) == size and not [body for body in recovered if EMAIL in body], recovered


def test_an_analyzer_outage_mid_scan_fails_closed_and_recovery_masks_every_request(rig: Rig) -> None:
    size: Final = 24
    cut_marker: Final = uuid.uuid4().hex
    down_marker: Final = uuid.uuid4().hex
    up_marker: Final = uuid.uuid4().hex
    cut: Final = _burst(rig, cut_marker, size, while_scanning=lambda _: rig.outage.set())
    down: Final = _burst(rig, down_marker, size)
    rig.outage.clear()
    up: Final = _burst(rig, up_marker, size)
    assert all(status is not None and status >= 400 for status in cut + down), (cut, down)
    assert up == [200] * size, up
    bodies: Final = [json.dumps(body) for body in rig.sent()]
    assert [body for body in bodies if cut_marker in body or down_marker in body] == [], bodies
    _assert_each_reached_the_provider_once_and_masked(bodies, up_marker, size)


def test_a_worker_killed_mid_scan_never_lets_an_unmasked_tool_call_through(rig: Rig) -> None:
    size: Final = 24
    marker: Final = uuid.uuid4().hex

    def kill_mid_scan(pid: int) -> None:
        with rig.owned.replacing_worker(pid) as kill:
            kill()
            rig.released.set()

    statuses: Final = _burst(rig, marker, size, while_scanning=kill_mid_scan)
    assert set(statuses) <= {200, None} and None in statuses, statuses
    after_marker: Final = uuid.uuid4().hex
    assert _burst(rig, after_marker, size) == [200] * size
    bodies: Final = [json.dumps(body) for body in rig.sent()]
    assert not [body for body in bodies if EMAIL in body], bodies
    assert len([body for body in bodies if marker in body and after_marker not in body]) == statuses.count(200), bodies
    _assert_each_reached_the_provider_once_and_masked(bodies, after_marker, size)
