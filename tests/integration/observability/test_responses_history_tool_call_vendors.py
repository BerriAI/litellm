"""LIT-11869: what each guardrail vendor receives for the tool calls already in a /v1/responses ``input``,
and what its answer does to the request the provider gets. One wire peer answers every vendor by path prefix."""

import json
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, gateway_from_environment, list_value, object_value
from integration._support.openai_wire import answering_model_discovery, chat_reply, responses_reply
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

FRUIT: Final = "persimmon"
MODEL: Final = "vendor-history"
DECISION_MODEL: Final = "vendor-history-decisions"
TOOL_CALL_FIELD_VENDORS: Final = ("generic", "airia", "akto", "deepkeep", "straiker")
MESSAGE_SCANNING_VENDORS: Final = ("decision", "ovalix")
REWRITING_VENDORS: Final = ("generic", "deepkeep")
NOTE: Final = json.dumps({"note": f"buy {FRUIT}"})
QUERY: Final[dict[str, JsonValue]] = {"query": f"{FRUIT} shops"}
_JSON: Final = TypeAdapter(dict[str, JsonValue])


def _rewritten(tool_calls: JsonValue) -> list[JsonValue]:
    return [
        json.loads(json.dumps(call).replace(FRUIT, "[FRUIT]"))
        for call in (list_value(tool_calls) if tool_calls else [])
    ]


def _as_text_parts(row: JsonValue) -> JsonValue:
    fields: Final = object_value(row)
    content: Final = fields.get("content")
    return (
        {**fields, "content": [{"type": "text", "text": content}]}
        if fields.get("role") == "tool" and isinstance(content, str)
        else row
    )


def _with_tool_content(row: JsonValue, content: JsonValue) -> JsonValue:
    fields: Final = object_value(row)
    return {**fields, "content": content} if fields.get("role") == "tool" else row


def _vendor(request: Request) -> Reply:
    vendor: Final = request.target.split("/")[1]
    body: Final = _JSON.validate_json(request.body)
    answers: Final[Mapping[str, dict[str, JsonValue]]] = {
        "generic": {"action": "NONE", "tool_calls": _rewritten(body.get("tool_calls"))},
        "generic-fewer": {"action": "NONE", "tool_calls": _rewritten(body.get("tool_calls"))[:1]},
        "generic-rows": {"action": "NONE", "structured_messages": _rewritten(body.get("structured_messages"))},
        "generic-rows-parts": {
            "action": "NONE",
            "structured_messages": [_as_text_parts(row) for row in _rewritten(body.get("structured_messages"))],
        },
        "generic-rows-null": {
            "action": "NONE",
            "structured_messages": [
                _with_tool_content(row, None) for row in _rewritten(body.get("structured_messages"))
            ],
        },
        "generic-rows-empty": {
            "action": "NONE",
            "structured_messages": [_with_tool_content(row, []) for row in _rewritten(body.get("structured_messages"))],
        },
        "generic-rows-added": {
            "action": "NONE",
            "structured_messages": [
                {"role": "system", "content": "be brief"},
                *_rewritten(body.get("structured_messages")),
            ],
        },
        "deepkeep": {"action": "NONE", "tool_calls": _rewritten(body.get("tool_calls"))},
        "deepkeep-empty": {"action": "NONE", "tool_calls": []},
        "airia": {"action": "NONE"},
        "akto": {"data": {"guardrailsResult": {"Allowed": True}}},
        "ovalix": {"action_type": "allow"},
        "straiker": {
            "hookSpecificOutput": {"permissionDecision": "allow"},
            "straiker": {"action": "allow", "turn_id": "turn-synthetic"},
        },
        "decision": {"model": "jev-latest", "answers": {"fruit": {"type": "noul", "noul": 0.01}}},
    }
    return Reply(body=json.dumps(answers[vendor]).encode())


def _provider(request: Request) -> Reply:
    if request.target == "/v1/responses":
        return responses_reply(f"resp_{uuid.uuid4().hex}", "gpt-5.4-mini", "Sent.", stream=False)
    assert request.target == "/v1/chat/completions", request.target
    return chat_reply(f"chatcmpl-{uuid.uuid4().hex}", "gpt-5.4-mini", "Sent.", stream=False)


def _guardrail(name: str, **params: JsonValue) -> dict[str, JsonValue]:
    return {"guardrail_name": name, "litellm_params": {"mode": "pre_call", "default_on": False, **params}}


def _config(directory: Path, provider: Wire, vendor: Wire) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["litellm_settings"]["cache"] = False
    config["model_list"] = [
        {
            "model_name": MODEL,
            "litellm_params": {
                "model": "openai/gpt-5.4-mini",
                "api_base": f"{provider.url}/v1",
                "api_key": "synthetic-openai-key",
            },
        },
        {
            "model_name": DECISION_MODEL,
            "litellm_params": {
                "model": "typesafe/jev-latest",
                "api_base": f"{vendor.url}/decision",
                "api_key": "synthetic-decision-key",
            },
        },
    ]
    config["guardrails"] = [
        *(
            _guardrail(
                name, guardrail="generic_guardrail_api", api_base=f"{vendor.url}/{name}", api_key="synthetic-generic"
            )
            for name in (
                "generic",
                "generic-fewer",
                "generic-rows",
                "generic-rows-parts",
                "generic-rows-null",
                "generic-rows-empty",
                "generic-rows-added",
            )
        ),
        *(
            _guardrail(
                name,
                guardrail="deepkeep",
                api_base=f"{vendor.url}/{name}",
                api_key="synthetic-deepkeep",
                deepkeep_firewall_id="synthetic-firewall",
            )
            for name in ("deepkeep", "deepkeep-empty")
        ),
        _guardrail("airia", guardrail="airia", api_base=f"{vendor.url}/airia", api_key="synthetic-airia"),
        _guardrail("akto", guardrail="akto", akto_base_url=f"{vendor.url}/akto", akto_api_key="synthetic-akto"),
        _guardrail("straiker", guardrail="straiker", api_base=f"{vendor.url}/straiker", api_key="synthetic-straiker"),
        _guardrail(
            "ovalix",
            guardrail="ovalix",
            tracker_api_base=f"{vendor.url}/ovalix",
            tracker_api_key="synthetic-ovalix",
            application_id="synthetic-app",
            pre_checkpoint_id="synthetic-pre",
            post_checkpoint_id="synthetic-post",
        ),
        _guardrail(
            "decision",
            guardrail="decision_model",
            decision_model=DECISION_MODEL,
            checks=[{"name": "fruit", "instructions": "Is this fruit?", "action": "block", "threshold": 0.5}],
        ),
    ]
    path: Final = directory / "responses-history-vendors.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    provider: Wire
    vendor: Wire

    def responses(self, guardrail: str, *history: JsonValue) -> tuple[int, str]:
        answer: Final = self.proxy.request(
            "POST",
            "/v1/responses",
            {"model": MODEL, "guardrails": [guardrail], "input": [_user("go"), *history, _user("and now?")]},
        )
        return answer.status_code, answer.text

    def chat(self, guardrail: str, *arguments: str) -> tuple[int, str]:
        calls: Final[list[JsonValue]] = [
            {"id": f"call_{index}", "type": "function", "function": {"name": "shop", "arguments": value}}
            for index, value in enumerate(arguments)
        ]
        results: Final[list[JsonValue]] = [
            {"role": "tool", "tool_call_id": f"call_{index}", "content": "done"} for index in range(len(arguments))
        ]
        answer: Final = self.proxy.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": MODEL,
                "guardrails": [guardrail],
                "messages": [
                    _user("go"),
                    {"role": "assistant", "content": None, "tool_calls": calls},
                    *results,
                    _user("and now?"),
                ],
            },
        )
        return answer.status_code, answer.text

    def vendor_bodies(self) -> tuple[dict[str, JsonValue], ...]:
        return tuple(_JSON.validate_json(request.body) for request in self.vendor.drain())

    def provider_input(self) -> list[JsonValue]:
        bodies: Final = [_JSON.validate_json(request.body) for request in self.provider.drain() if request.body]
        assert len(bodies) == 1, bodies
        return list_value(bodies[0]["input"])

    def provider_calls(self) -> list[JsonValue]:
        """The arguments of every earlier tool call in the one request the provider received."""
        bodies: Final = [_JSON.validate_json(request.body) for request in self.provider.drain() if request.body]
        assert len(bodies) == 1, bodies
        if "messages" in bodies[0]:
            return [
                object_value(object_value(call)["function"])["arguments"]
                for message in list_value(bodies[0]["messages"])
                for call in list_value(object_value(message).get("tool_calls") or [])
            ]
        return [
            object_value(item)["arguments"]
            for item in list_value(bodies[0]["input"])
            if object_value(item).get("type") in {"function_call", "tool_search_call", "mcp_call"}
        ]


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("responses-history-vendors")
    with (
        gateway_from_environment() as shared,
        wire_server(answering_model_discovery(_provider)) as provider,
        wire_server(_vendor) as vendor,
        owned_proxy_process(shared, directory, {}, config=_config(directory, provider, vendor), workers=2) as owned,
    ):
        yield Rig(owned.gateway, provider, vendor)


@pytest.fixture(autouse=True)
def _drained(rig: Rig) -> None:
    rig.provider.drain()
    rig.vendor.drain()


def _user(text: str) -> dict[str, JsonValue]:
    return {"role": "user", "content": text}


def _call(call_id: str = "call_0", arguments: str = NOTE) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    return (
        {"type": "function_call", "call_id": call_id, "name": "shop", "arguments": arguments},
        {"type": "function_call_output", "call_id": call_id, "output": "done"},
    )


SEARCH: Final[dict[str, JsonValue]] = {
    "type": "tool_search_call",
    "id": "ts_1",
    "call_id": "ts_1",
    "status": "completed",
    "arguments": QUERY,
}


MCP: Final[dict[str, JsonValue]] = {
    "type": "mcp_call",
    "id": "mcp_1",
    "server_label": "docs",
    "name": "shop",
    "arguments": NOTE,
    "output": "done",
}


def _offered_tool_calls(node: JsonValue) -> list[JsonValue]:
    """Arguments of every call in a ``tool_calls`` field of a vendor body, outside the conversation it carries."""
    if isinstance(node, str) and node.startswith("{"):
        return _offered_tool_calls(json.loads(node))
    if isinstance(node, list):
        return [found for item in node for found in _offered_tool_calls(item)]
    if not isinstance(node, dict):
        return []
    own: Final = [object_value(object_value(call)["function"])["arguments"] for call in node.get("tool_calls") or []]
    return own + [
        found
        for name, value in node.items()
        if name not in {"tool_calls", "messages", "structured_messages"}
        for found in _offered_tool_calls(value)
    ]


@pytest.mark.parametrize("vendor", TOOL_CALL_FIELD_VENDORS)
def test_vendor_receives_earlier_responses_tool_calls_in_its_tool_calls_field(rig: Rig, vendor: str) -> None:
    status, text = rig.responses(vendor, *_call(), SEARCH, MCP)
    assert status == 200, text
    offered: Final = [_offered_tool_calls(body) for body in rig.vendor_bodies()]
    assert offered == [[NOTE, json.dumps(QUERY), NOTE]], offered
    assert len(rig.provider_calls()) == 3


@pytest.mark.parametrize("vendor", TOOL_CALL_FIELD_VENDORS)
def test_vendor_already_receives_earlier_chat_tool_calls_in_its_tool_calls_field(rig: Rig, vendor: str) -> None:
    status, text = rig.chat(vendor, NOTE)
    assert status == 200, text
    offered: Final = [_offered_tool_calls(body) for body in rig.vendor_bodies()]
    assert offered == [[NOTE]], offered


@pytest.mark.parametrize("vendor", REWRITING_VENDORS)
def test_vendor_rewrite_of_an_earlier_tool_call_reaches_the_provider(rig: Rig, vendor: str) -> None:
    status, text = rig.responses(vendor, *_call(), SEARCH, MCP)
    assert status == 200, text
    rewritten: Final = json.dumps({"note": "buy [FRUIT]"})
    assert rig.provider_calls() == [rewritten, {"query": "[FRUIT] shops"}, rewritten]


def _times_seen(bodies: Sequence[Mapping[str, JsonValue]]) -> int:
    return sum(FRUIT in json.dumps(body) for body in bodies)


@pytest.mark.parametrize("history", [_call(), (MCP,)], ids=["function_call", "mcp_call"])
@pytest.mark.parametrize("vendor", MESSAGE_SCANNING_VENDORS)
def test_a_vendor_that_reads_calls_from_messages_scans_an_earlier_call_once(
    rig: Rig, vendor: str, history: Sequence[JsonValue]
) -> None:
    status, text = rig.responses(vendor, *history)
    assert status == 200, text
    assert _times_seen(rig.vendor_bodies()) == 1
    assert rig.provider_calls() == [NOTE]


@pytest.mark.parametrize("surface", ["responses", "chat"])
def test_a_vendor_answer_without_the_calls_it_was_sent_leaves_them_unchanged(rig: Rig, surface: str) -> None:
    status, text = (
        rig.responses("deepkeep-empty", *_call()) if surface == "responses" else rig.chat("deepkeep-empty", NOTE)
    )
    assert status == 200, text
    assert rig.provider_calls() == [NOTE]


def test_a_generic_api_answer_with_fewer_calls_fails_responses_as_it_fails_chat(rig: Rig) -> None:
    other: Final = json.dumps({"note": "plain"})
    chat_status, chat_text = rig.chat("generic-fewer", NOTE, other)
    status, text = rig.responses("generic-fewer", *_call(), *_call("call_1", other))
    assert status == chat_status != 200, (text, chat_text)
    assert rig.provider.drain() == ()


def test_a_vendor_row_rewrite_lands_on_the_earlier_mcp_call_it_came_from(rig: Rig) -> None:
    status, text = rig.responses("generic-rows", {**MCP, "output": f"{FRUIT} in stock"})
    assert status == 200, text
    assert rig.provider_input() == [
        _user("go"),
        {**MCP, "arguments": json.dumps({"note": "buy [FRUIT]"}), "output": "[FRUIT] in stock"},
        _user("and now?"),
    ]


def test_a_vendor_row_rewrite_of_an_mcp_result_as_text_parts_lands_on_its_mcp_call(rig: Rig) -> None:
    status, text = rig.responses("generic-rows-parts", {**MCP, "output": f"{FRUIT} in stock"})
    assert status == 200, text
    assert rig.provider_input() == [
        _user("go"),
        {**MCP, "arguments": json.dumps({"note": "buy [FRUIT]"}), "output": "[FRUIT] in stock"},
        _user("and now?"),
    ]


@pytest.mark.parametrize("answer", ["generic-rows-null", "generic-rows-empty"], ids=["content null", "content []"])
def test_a_vendor_row_rewrite_that_empties_an_mcp_result_empties_it_on_its_mcp_call(rig: Rig, answer: str) -> None:
    status, text = rig.responses(answer, {**MCP, "output": f"{FRUIT} in stock"})
    assert status == 200, text
    assert rig.provider_input() == [
        _user("go"),
        {**MCP, "arguments": json.dumps({"note": "buy [FRUIT]"}), "output": ""},
        _user("and now?"),
    ]


def test_a_vendor_tool_call_rewrite_lands_on_two_earlier_mcp_calls_without_ids(rig: Rig) -> None:
    unnamed: Final = {key: value for key, value in MCP.items() if key != "id"}
    status, text = rig.responses("generic", unnamed, {**unnamed, "output": "second"})
    assert status == 200, text
    rewritten: Final = json.dumps({"note": "buy [FRUIT]"})
    assert rig.provider_input() == [
        _user("go"),
        {**unnamed, "arguments": rewritten},
        {**unnamed, "arguments": rewritten, "output": "second"},
        _user("and now?"),
    ]


def test_a_vendor_row_rewrite_keeps_two_earlier_mcp_calls_without_ids_as_mcp_calls(rig: Rig) -> None:
    unnamed: Final = {key: value for key, value in MCP.items() if key != "id"}
    status, text = rig.responses("generic-rows", unnamed, {**unnamed, "output": f"{FRUIT} in stock"})
    assert status == 200, text
    rewritten: Final = json.dumps({"note": "buy [FRUIT]"})
    assert rig.provider_input() == [
        _user("go"),
        {**unnamed, "arguments": rewritten},
        {**unnamed, "arguments": rewritten, "output": "[FRUIT] in stock"},
        _user("and now?"),
    ]


def test_a_vendor_row_rewrite_that_rebuilds_the_input_gives_an_mcp_call_without_an_id_a_call_id(rig: Rig) -> None:
    unnamed: Final = {key: value for key, value in MCP.items() if key != "id"}
    status, text = rig.responses("generic-rows-added", {**unnamed, "output": f"{FRUIT} in stock"})
    assert status == 200, text
    pair: Final = [
        item
        for item in map(object_value, rig.provider_input())
        if item.get("type") in {"function_call", "function_call_output"}
    ]
    assert [(item["type"], item.get("arguments", item.get("output"))) for item in pair] == [
        ("function_call", json.dumps({"note": "buy [FRUIT]"})),
        ("function_call_output", "[FRUIT] in stock"),
    ]
    assert pair[0]["call_id"] == pair[1]["call_id"] != "", pair
