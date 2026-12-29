import asyncio
import copy
import dataclasses
import functools
import json
import operator
import re
import traceback
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import Final

import httpx
import pytest
from starlette.requests import Request

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.code_interpreter_interception.handler import CodeInterpreterInterceptionLogger
from litellm.integrations.websearch_interception.handler import WebSearchInterceptionLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.opami_protect.opami_protect import (
    SEPARATOR,
    OpamiProtectGuardrail,
)
from litellm.proxy.guardrails.init_guardrails import init_guardrails_v2
from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
from litellm.proxy.proxy_server import ProxyConfig
from litellm.proxy.utils import ProxyLogging
from litellm.types.litellm_params import PromptOptions
from litellm.types.llms.openai import (
    FunctionCallArgumentsDeltaEvent,
    FunctionCallArgumentsDoneEvent,
    OutputTextDeltaEvent,
    ResponsesAPIStreamEvents,
)
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageToolCall,
    Choices,
    Delta,
    Function,
    Message,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    TextChoices,
    TextCompletionResponse,
)

KEY_HASH: Final = "ab" * 32
NAMES: Final = MappingProxyType(
    {
        "Ana Silva": "PERSON",
        "Bruno Costa": "PERSON",
        'Rui "Ruca" Matos': "PERSON",
        "ana@example.com": "EMAIL",
    }
)


def _status_error(status: int, headers: Mapping[str, str]) -> httpx.HTTPStatusError:
    request: Final = httpx.Request("POST", "https://opami.test/v1/detect")
    response: Final = httpx.Response(status, headers=dict(headers), request=request)
    return httpx.HTTPStatusError("refused", request=request, response=response)


def _short_form(one: str, other: str) -> bool:
    words, others = set(one.split()), set(other.split())
    return words <= others or others <= words


class FakeOpami:
    """Answers `/v1/detect` like the Opami API: a label per person, so a short form shares the label of its full name."""

    def __init__(
        self,
        names: Mapping[str, str] = NAMES,
        statuses: Sequence[int] = (),
        retry_after: str | None = "0",
        eats_marker: bool = False,
    ) -> None:
        self.names = {**names, **{json.dumps(name)[1:-1]: kind for name, kind in names.items()}}
        self.statuses = list(statuses)
        self.retry_after = retry_after
        self.eats_marker = eats_marker
        self.requests: list[dict] = []

    async def post(
        self, url: str, headers: dict, json: dict, timeout: object, follow_redirects: bool | None = None
    ) -> httpx.Response:
        self.requests.append(
            {"url": url, "headers": headers, "json": json, "timeout": timeout, "follow_redirects": follow_redirects}
        )
        if self.statuses:
            raise _status_error(self.statuses.pop(0), {"Retry-After": self.retry_after} if self.retry_after else {})
        if len(json["text"]) > 20_000:
            raise _status_error(413, {})
        table = [dict(entry) for entry in json.get("labels", {}).get("entries", [])]
        known = {entry["text"]: entry["placeholder"] for entry in table}
        spellings = sorted({*self.names, *known}, key=len, reverse=True)
        found: dict[str, str] = {}

        def label(match: re.Match) -> str:
            spelling = match.group(0)
            if spelling not in known:
                kind = self.names[spelling]
                taken = [int(e["placeholder"][:-1].rsplit("_", 1)[1]) for e in table if f"[{kind}_" in e["placeholder"]]
                same = [e["placeholder"] for e in table if _short_form(spelling, e["text"])]
                known[spelling] = same[0] if same else f"[{kind}_{max(taken, default=0) + 1}]"
                table.append({"placeholder": known[spelling], "text": spelling, "type": kind.lower()})
            found[known[spelling]] = spelling
            return known[spelling]

        hidden = re.sub("|".join(map(re.escape, spellings)), label, json["text"])
        body = {
            "placeholder_text": hidden.replace(SEPARATOR, " ") if self.eats_marker else hidden,
            "placeholders": [{"placeholder": p, "text": t} for p, t in found.items()],
            "labels": {"language": None, "entries": table},
        }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    @property
    def texts(self) -> list[str]:
        return [request["json"]["text"] for request in self.requests]


def _guardrail(api: FakeOpami, **options: object) -> OpamiProtectGuardrail:
    return OpamiProtectGuardrail(
        **{
            "api_key": "<API_KEY>",
            "api_base": "https://opami.test",
            "async_handler": api,
            "guardrail_name": "opami-protect",
            "event_hook": ["pre_call", "post_call"],
            "default_on": True,
            **options,
        }
    )


class Proxy:
    """One request through LiteLLM's own proxy hooks, the way every route reaches a guardrail."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, guardrail: OpamiProtectGuardrail, route: str, key: str | None = None
    ) -> None:
        monkeypatch.setattr(litellm, "callbacks", [guardrail])
        self.logging = ProxyLogging(user_api_key_cache=DualCache())
        self.auth = UserAPIKeyAuth(request_route=route, api_key=key)

    async def hide(self, data: dict, call_type: str = "acompletion") -> dict:
        return await self.logging.pre_call_hook(user_api_key_dict=self.auth, data=data, call_type=call_type)

    async def restore(self, data: dict, response: object) -> object:
        return await self.logging.post_call_success_hook(data=data, response=response, user_api_key_dict=self.auth)

    async def stream(self, data: dict, chunks: Sequence[object]) -> list:
        async def upstream() -> AsyncIterator[object]:
            for chunk in chunks:
                yield chunk

        return [
            chunk
            async for chunk in self.logging.async_post_call_streaming_iterator_hook(
                response=upstream(), user_api_key_dict=self.auth, request_data=data
            )
        ]


def _chat(*contents: str) -> dict:
    return {"model": "m", "messages": [{"role": "user", "content": content} for content in contents]}


def _reply(content: str | None = None, tool_arguments: str | None = None) -> ModelResponse:
    calls = (
        [ChatCompletionMessageToolCall(id="call_1", function=Function(name="send", arguments=tool_arguments))]
        if tool_arguments is not None
        else None
    )
    message = Message(role="assistant", content=content, tool_calls=calls)
    return ModelResponse(choices=[Choices(index=0, message=message)])


def _sse(event: dict) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


def _sse_deltas(frames: Sequence[bytes], field: str) -> str:
    events = (
        json.loads(line[len("data:") :]) for line in b"".join(frames).decode().split("\n") if line.startswith("data:")
    )
    return "".join(event["delta"].get(field, "") for event in events if event["type"] == "content_block_delta")


@pytest.mark.asyncio
async def test_tool_call_arguments_are_hidden_and_restored(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    data = _chat("Write to them")
    data["messages"].append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "send", "arguments": '{"to": "Ana Silva"}'}}
            ],
        }
    )

    sent = await proxy.hide(data)
    answer = await proxy.restore(data, _reply(tool_arguments='{"to": "[PERSON_1]"}'))

    assert sent["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"to": "[PERSON_1]"}'
    assert json.loads(answer.choices[0].message.tool_calls[0].function.arguments) == {"to": "Ana Silva"}


@pytest.mark.asyncio
async def test_a_label_the_user_typed_stays_as_typed(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")
    data = _chat("Ana Silva asked what [PERSON_1] means")

    sent = await proxy.hide(data)
    answer = await proxy.restore(data, _reply("[PERSON_2] asked about [PERSON_1]"))

    assert sent["messages"][0]["content"] == "[PERSON_2] asked what [PERSON_1] means"
    assert answer.choices[0].message.content == "Ana Silva asked about [PERSON_1]"


def _register(monkeypatch: pytest.MonkeyPatch, **params: object) -> OpamiProtectGuardrail:
    monkeypatch.setattr(litellm, "callbacks", [])
    init_guardrails_v2(
        all_guardrails=[
            {
                "guardrail_name": "opami-protect",
                "litellm_params": {"guardrail": "opami_protect", "mode": ["pre_call", "post_call"], **params},
            }
        ],
        config_file_path="",
    )
    return next(callback for callback in litellm.callbacks if isinstance(callback, OpamiProtectGuardrail))


def test_settings_come_from_the_config(monkeypatch):
    guardrail = _register(
        monkeypatch, api_key="<API_KEY>", api_base="https://opami.test/", opami_model="protect-v2", timeout=7
    )

    assert (guardrail.api_base, guardrail.opami_model, guardrail.timeout) == ("https://opami.test", "protect-v2", 7)


def test_settings_fall_back_to_the_environment_and_the_hosted_api(monkeypatch):
    monkeypatch.setenv("OPAMI_API_KEY", "<API_KEY>")
    monkeypatch.delenv("OPAMI_BASE_URL", raising=False)
    hosted = _register(monkeypatch)
    monkeypatch.setenv("OPAMI_BASE_URL", "https://opami.internal.test")
    own = _register(monkeypatch)

    assert (hosted.api_base, hosted.opami_model) == ("https://api-protect.opami.ai", "protect-v1")
    assert own.api_base == "https://opami.internal.test"


@pytest.mark.parametrize(
    "params, reason",
    [
        ({"api_key": None}, "OPAMI_API_KEY"),
        ({"api_base": "http://opami.test"}, "https"),
        ({"api_base": "https://opami.test:PRIVATEVALUE"}, "`api_base`"),
        ({"unprotected_route_types": ["PRIVATEVALUE"]}, "unprotected_route_types"),
        ({"unprotected_route_types": "PRIVATEVALUE"}, "unprotected_route_types"),
        ({"unprotected_route_types": {"PRIVATEVALUE": 1}}, "unprotected_route_types"),
        ({"unprotected_route_types": [1]}, "unprotected_route_types"),
        ({"restore_system_values": "PRIVATEVALUE"}, "restore_system_values"),
        ({"opami_model": {"PRIVATEVALUE": 1}}, "opami_model"),
        ({"mode": "post_call"}, "`pre_call`"),
        ({"mode": "pre-call"}, "pre-call"),
        ({"mode": {"tags": {"eu": "pre_call"}, "default": "post_call"}}, "`pre_call`"),
        ({"mode": {"tags": {}}}, "`pre_call`"),
        ({"mode": {"tags": {"eu": "pre_call", "off": []}, "default": "pre_call"}}, "`pre_call`"),
        ({"default_on": "maybe"}, "default_on"),
        ({"timeout": "soon"}, "timeout"),
        ({"api_key": 5}, "api_key"),
        ({"api_base": 5}, "api_base"),
    ],
)
def test_a_setting_it_cannot_run_with_stops_the_proxy_instead_of_being_skipped(monkeypatch, params, reason):
    monkeypatch.delenv("OPAMI_API_KEY", raising=False)

    with pytest.raises(ValueError, match=reason) as stopped:
        _register(monkeypatch, **{"api_key": "<API_KEY>", **params})

    assert "PRIVATEVALUE" not in "".join(traceback.format_exception(stopped.value))


@pytest.mark.parametrize(
    "params",
    [
        {"guardrail": "llm_shield_proxy", "default_on": "maybe"},
        {"guardrail": ["llm_shield_proxy"]},
        {"guardrail": {"llm_shield_proxy": 1}},
    ],
    ids=["bad_setting", "name_as_list", "name_as_dict"],
)
def test_another_guardrail_with_a_bad_setting_is_still_skipped(monkeypatch, params):
    monkeypatch.setattr(litellm, "callbacks", [])
    broken = {"mode": "pre_call", **params}

    init_guardrails_v2(all_guardrails=[{"guardrail_name": "shield", "litellm_params": broken}], config_file_path="")

    assert litellm.callbacks == []


@pytest.mark.parametrize(
    "mode, warned",
    [
        ({"tags": {"eu": ["pre_call", "post_call"]}, "default": "pre_call"}, False),
        ({"tags": {"eu": "pre_call"}}, True),
    ],
    ids=["every_request", "no_default"],
)
def test_a_mode_by_tag_that_leaves_requests_unprotected_starts_with_a_warning(monkeypatch, mode, warned):
    warnings: list[str] = []
    monkeypatch.setattr(verbose_proxy_logger, "warning", lambda message, *args: warnings.append(message))

    _register(monkeypatch, api_key="<API_KEY>", mode=mode)

    assert any("not protected" in message for message in warnings) is warned


def test_a_mode_that_would_hide_nothing_is_refused_at_startup():
    with pytest.raises(ValueError, match="during_call"):
        _guardrail(FakeOpami(), event_hook="during_call")


def test_the_dashboard_reads_its_fields_from_the_config_model():
    model = OpamiProtectGuardrail.get_config_model()

    assert model.ui_friendly_name() == "Opami Protect"
    assert {"api_key", "api_base", "opami_model"} <= set(model.model_fields)


@pytest.mark.asyncio
async def test_a_request_that_did_not_ask_for_the_guardrail_is_left_alone(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api, default_on=False), "/v1/chat/completions")
    data = _chat("Call Ana Silva")

    sent = await proxy.hide(data)
    answer = await proxy.restore(data, _reply("[PERSON_1]"))

    assert sent["messages"][0]["content"] == "Call Ana Silva"
    assert answer.choices[0].message.content == "[PERSON_1]"
    assert api.requests == []


@pytest.mark.asyncio
async def test_only_the_texts_and_their_table_are_sent_to_the_api(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    data = {**_chat("Call Ana Silva", "now"), "metadata": {"user_api_key_alias": "team-alias"}}

    await proxy.hide(data)

    [request] = api.requests
    assert request["url"] == "https://opami.test/v1/detect"
    assert request["headers"] == {"Authorization": "Bearer <API_KEY>"}, "an idempotency key forbids a label table"
    assert request["json"] == {
        "model": "protect-v1",
        "text": f"Call Ana Silva{SEPARATOR}now",
        "output": "placeholders",
        "labels": {"entries": []},
    }


@pytest.mark.asyncio
async def test_the_marker_holds_no_word_the_detector_could_label(monkeypatch):
    """The real detector labels made-up words, so a marker with a word in it never came back whole."""
    api = FakeOpami(names={**NAMES, "OPAMI": "OTHER", "SPLIT": "OTHER"})
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    messages = [{"role": "system", "content": "Help Bruno Costa."}, {"role": "user", "content": "Ana Silva called."}]

    await proxy.hide({"model": "m", "messages": messages})

    assert len(api.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
async def test_the_request_headers_litellm_copies_into_metadata_are_not_checked(monkeypatch, route):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), route)
    sent = [(b"host", b"proxy.test"), (b"user-agent", b"Ana Silva app")]
    scope = {"type": "http", "method": "POST", "path": route, "query_string": b"", "headers": sent}
    data = await add_litellm_data_to_request(
        data={**_chat("Bruno Costa called"), "metadata": {"note": "Ana Silva"}},
        request=Request({**scope, "scheme": "https", "server": ("proxy.test", 443), "root_path": ""}),
        user_api_key_dict=proxy.auth,
        proxy_config=ProxyConfig(),
        general_settings={},
        version="1",
    )

    await proxy.hide(data)

    assert not any("app" in text or "proxy.test" in text for text in api.texts)
    assert any("Ana Silva" in text for text in api.texts)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/messages", "/v1/responses"])
async def test_the_callers_own_metadata_headers_are_checked(monkeypatch, route):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), route)
    scope = {
        "type": "http",
        "method": "POST",
        "path": route,
        "query_string": b"",
        "headers": [(b"host", b"proxy.test")],
    }
    data = await add_litellm_data_to_request(
        data={**_chat("Hello"), "metadata": {"headers": {"note": "Ana Silva"}}},
        request=Request({**scope, "scheme": "https", "server": ("proxy.test", 443), "root_path": ""}),
        user_api_key_dict=proxy.auth,
        proxy_config=ProxyConfig(),
        general_settings={},
        version="1",
    )

    await proxy.hide(data)

    logged = data["litellm_metadata"]["requester_metadata"]["headers"]["note"]
    assert (data["metadata"]["headers"]["note"], logged) == ("[PERSON_1]", "[PERSON_1]")


_NESTED_MCP: Final = {
    "type": "mcp",
    "server_label": "crm",
    "server_url": "https://made-up.example/mcp",
    "authorization": "made-up-credential",
    "headers": {"x-key": "made-up-header"},
    "server_description": "reads the CRM",
}


_NAMESPACE: Final = {"type": "namespace", "name": "crm_tools", "tools": [_NESTED_MCP]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "item, fields",
    [
        ({"type": "additional_tools", "role": "developer", "tools": [_NESTED_MCP]}, {}),
        ({"type": "configuration_update", "tools": {"add": [{"definition": _NESTED_MCP}]}}, {}),
        ({"type": "configuration_update", "tools": {"replace": [{"definition": _NESTED_MCP}]}}, {}),
        ({"type": "tool_search_output", "call_id": "c1", "tools": [_NESTED_MCP]}, {}),
        ({"type": "additional_tools", "role": "developer", "tools": [_NAMESPACE]}, {}),
        (None, {"tools": [_NAMESPACE]}),
        (None, {"tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [_NESTED_MCP]}}),
        (None, {"tool_choice": {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [_NESTED_MCP]}}}),
    ],
    ids=["additional", "add", "replace", "search_output", "namespace_nested", "namespace", "allowed", "allowed_chat"],
)
async def test_the_credential_of_a_nested_tool_never_reaches_the_api(monkeypatch, item, fields):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/responses")
    items = [*filter(None, (item,)), {"role": "user", "content": "Ana Silva"}]

    await proxy.hide({"model": "m", "input": items, **copy.deepcopy(fields)}, "aresponses")

    sent = json.dumps([request["json"] for request in api.requests])
    assert [word in sent for word in ("made-up", '"auto"', "reads the CRM")] == [False, False, True]


def _stamping_proxy(monkeypatch: pytest.MonkeyPatch, api: "FakeOpami") -> Proxy:
    """A proxy that overwrites `user` with the hash of the authenticated virtual key."""
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions", key=KEY_HASH)
    proxy.auth = proxy.auth.model_copy(update={"via_virtual_key": True})
    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", True)
    return proxy


@pytest.mark.asyncio
async def test_a_key_hash_that_litellm_puts_in_user_is_not_sent_to_the_api(monkeypatch):
    api = FakeOpami()

    sent = await _stamping_proxy(monkeypatch, api).hide({**_chat("hello"), "user": KEY_HASH})

    assert api.texts == ["hello"]
    assert sent["user"] == KEY_HASH


@pytest.mark.asyncio
async def test_a_callers_own_user_value_is_hidden_although_keys_are_stamped(monkeypatch):
    api = FakeOpami()

    sent = await _stamping_proxy(monkeypatch, api).hide({**_chat("hello"), "user": "ana@example.com"})

    assert "ana@example.com" in "".join(api.texts)
    assert "ana@example.com" not in sent["user"]


@pytest.mark.asyncio
@pytest.mark.parametrize("user, logged", [(KEY_HASH, KEY_HASH), ("ana@example.com", "[withheld by Opami Protect]")])
async def test_a_refused_request_keeps_only_a_stamped_user(monkeypatch, user, logged):
    data = {**_chat("hello"), "user": user}

    with pytest.raises(GuardrailRaisedException):
        await _stamping_proxy(monkeypatch, FakeOpami(statuses=[500])).hide(data)

    assert data["user"] == logged


@pytest.mark.asyncio
async def test_parts_of_a_long_request_carry_one_table(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    filler = "word " * 3500

    sent = await proxy.hide(_chat(f"Ana Silva {filler}", f"Bruno Costa {filler}", "Ana Silva and Bruno Costa"))

    assert [m["content"].replace(filler, "") for m in sent["messages"]] == [
        "[PERSON_1] ",
        "[PERSON_2] ",
        "[PERSON_1] and [PERSON_2]",
    ]
    assert len(api.requests) == 2
    assert [e["placeholder"] for e in api.requests[1]["json"]["labels"]["entries"]] == ["[PERSON_1]"]


@pytest.mark.asyncio
async def test_a_text_without_spaces_is_still_split(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")

    sent = await proxy.hide(_chat("x" * 40_000))

    assert sent["messages"][0]["content"] == "x" * 40_000
    assert list(map(len, api.texts)) == [400, 400, 18_000, 18_000, 4_000]


@pytest.mark.asyncio
async def test_a_blank_text_is_not_sent_on_its_own(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")

    await proxy.hide(_chat("   "))

    assert api.requests == []


@pytest.mark.asyncio
async def test_texts_are_sent_one_by_one_when_the_marker_line_is_lost(monkeypatch):
    api = FakeOpami(eats_marker=True)
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")

    sent = await proxy.hide(_chat("I am Ana Silva", "  ", "Bruno Costa too"))

    assert [m["content"] for m in sent["messages"]] == ["I am [PERSON_1]", "  ", "[PERSON_2] too"]
    assert api.texts[1:] == ["I am Ana Silva", "Bruno Costa too"]


@pytest.mark.asyncio
async def test_a_text_that_holds_the_marker_goes_alone(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    marked = f"Ana Silva{SEPARATOR}Bruno Costa"

    sent = await proxy.hide(_chat("first", "second", marked, "last"))

    assert api.texts == [f"first{SEPARATOR}second", marked, "last"]
    assert sent["messages"][2]["content"] == f"[PERSON_1]{SEPARATOR}[PERSON_2]"


@pytest.mark.asyncio
async def test_nothing_is_kept_between_requests(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")

    await proxy.hide(_chat("Ana Silva"))
    sent = await proxy.hide(_chat("Ana Silva", "Bruno Costa"))

    assert api.requests[1]["json"]["labels"] == {"entries": []}
    assert api.texts[1] == f"Ana Silva{SEPARATOR}Bruno Costa", "the visible history is sent, and billed, again"
    assert sent["messages"][1]["content"] == "[PERSON_2]"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options, restored",
    [
        ({}, "Bruno Costa, Ana Silva, [PERSON_9]"),
        ({"restore_system_values": False}, "[PERSON_1], Ana Silva, [PERSON_9]"),
    ],
)
async def test_a_value_only_the_system_prompt_holds_is_restored_unless_strict(monkeypatch, options, restored):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami(), **options), "/v1/chat/completions")
    data = {
        "messages": [
            {"role": "system", "content": "The owner is Bruno Costa. Ana Silva helps."},
            {"role": "developer", "content": "Never name Bruno Costa"},
            {"role": "user", "content": "Is Ana Silva there?"},
        ]
    }

    sent = await proxy.hide(data)
    answer = await proxy.restore(data, _reply("[PERSON_1], [PERSON_2], [PERSON_9]"))

    assert sent["messages"][0]["content"] == "The owner is [PERSON_1]. [PERSON_2] helps."
    assert answer.choices[0].message.content == restored


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{}, {"restore_system_values": False}])
@pytest.mark.parametrize(
    "system, user, own",
    [("Patient on file: Ana Silva.", "Who is Ana?", "Ana"), ("Ana is the patient.", "Write to Ana Silva", "Ana Silva")],
)
async def test_a_caller_gets_their_own_spelling_back(monkeypatch, options, system, user, own):
    api = FakeOpami({"Ana Silva": "PERSON", "Ana": "PERSON"})
    proxy = Proxy(monkeypatch, _guardrail(api, **options), "/v1/chat/completions")
    data = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}

    await proxy.hide(data)
    answer = await proxy.restore(data, _reply("The patient is [PERSON_1]."))

    assert answer.choices[0].message.content == f"The patient is {own}."


def test_the_strict_setting_comes_from_the_config(monkeypatch):
    assert _register(monkeypatch, api_key="<API_KEY>").restore_system_values is True
    assert _register(monkeypatch, api_key="<API_KEY>", restore_system_values=False).restore_system_values is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type, body",
    [
        ("agenerate_content", {"contents": [{"parts": [{"text": "Ana Silva"}]}], "systemInstruction": "Ana Silva"}),
        ("arerank", {"query": "Ana Silva", "documents": ["Ana Silva"]}),
        ("aembedding", {"input": "Ana Silva"}),
        ("allm_passthrough_route", {"messages": [{"role": "user", "content": "Ana Silva"}]}),
    ],
)
async def test_a_route_that_is_not_checked_is_refused(monkeypatch, call_type, body):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/other")
    data = {"model": "m", **body}

    with pytest.raises(GuardrailRaisedException, match="does not check this route"):
        await proxy.hide(data, call_type)

    assert api.requests == []
    assert "Ana Silva" not in repr(data)


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["aget_responses", "alist_batches", "adelete_responses", "afile_content"])
async def test_a_route_that_only_reads_is_left_alone(monkeypatch, call_type):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/other")

    sent = await proxy.hide({"response_id": "resp_1"}, call_type)

    assert sent["response_id"] == "resp_1"
    assert api.requests == []


BORDER_VALUES: Final = MappingProxyType(
    {"Ana Silva": "PERSON", "DE89 3704 0044 0532 0130 00": "IBAN", "+351 912 345 678": "PHONE"}
)


@pytest.mark.asyncio
@pytest.mark.parametrize("value, kind", BORDER_VALUES.items())
@pytest.mark.parametrize("lead", ["word ", "A sentence. "])
async def test_a_value_on_the_border_of_two_parts_is_hidden_whole(monkeypatch, value, kind, lead):
    api = FakeOpami(BORDER_VALUES)
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    text = (lead * 4000)[: 18_000 - value.index(" ") - 2] + f" {value} and more"

    sent = await proxy.hide(_chat(text))

    assert sent["messages"][0]["content"] == text.replace(value, f"[{kind}_1]")
    assert max(map(len, api.texts)) <= 18_000


@pytest.mark.asyncio
async def test_a_negative_retry_after_still_waits(monkeypatch):
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    api = FakeOpami(statuses=[429, 429], retry_after="-5")
    proxy = Proxy(monkeypatch, _guardrail(api, sleep=sleep), "/v1/chat/completions")

    await proxy.hide(_chat("hello"))

    assert waits == [0.1, 0.1]


def test_an_unencrypted_address_is_taken_on_this_machine():
    for address in ("http://localhost:8000", "http://127.0.0.1:8000", "http://[::1]:8000"):
        assert _guardrail(FakeOpami(), api_base=address).api_base == address


@pytest.mark.asyncio
async def test_a_redirect_is_never_followed(monkeypatch):
    api = FakeOpami()

    await Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions").hide(_chat("hello"))

    assert api.requests[0]["follow_redirects"] is False


@pytest.mark.asyncio
async def test_two_entries_on_one_request_still_restore_the_answer(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    monkeypatch.setattr(litellm, "callbacks", [_guardrail(api), _guardrail(api, guardrail_name="opami-again")])
    data = _chat("Call Ana Silva")

    await proxy.hide(data)
    answer = await proxy.restore(data, _reply("Calling [PERSON_1]"))

    assert answer.choices[0].message.content == "Calling Ana Silva"


@pytest.mark.asyncio
async def test_escapes_in_a_text_that_is_not_whole_json_are_read_before_detection(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")

    sent = await proxy.hide(_chat('log: {"who": "\\u0041na Silva", "q": "\\u0022'))

    assert sent["messages"][0]["content"] == 'log: {"who": "[PERSON_1]", "q": "\\u0022'


@pytest.mark.asyncio
async def test_json_arguments_stay_valid_when_a_name_holds_a_quote(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")
    name = 'Rui "Ruca" Matos'
    data = _chat("Write to them")
    call = {"id": "c1", "type": "function", "function": {"name": "send", "arguments": json.dumps({"to": name})}}
    data["messages"].append({"role": "assistant", "content": None, "function_call": None, "tool_calls": [call]})

    sent = await proxy.hide(data)
    reply = _reply("I wrote to [PERSON_1]", tool_arguments='{"to": "[PERSON_1]"}')
    answer = await proxy.restore(data, reply)

    assert json.loads(sent["messages"][1]["tool_calls"][0]["function"]["arguments"]) == {"to": "[PERSON_1]"}
    message = answer.choices[0].message
    assert message.content == f"I wrote to {name}"
    assert json.loads(message.tool_calls[0].function.arguments) == {"to": name}


@pytest.mark.asyncio
async def test_escaped_json_is_read_before_detection(monkeypatch):
    api = FakeOpami({"João Sá": "PERSON"})
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")

    sent = await proxy.hide(_chat(json.dumps({"to": "João Sá"}), '{"path": "C:\\\\users"}', "{not json \\u00e3"))

    assert [m["content"] for m in sent["messages"]] == [
        '{"to": "[PERSON_1]"}',
        '{"path": "C:\\\\users"}',
        "{not json \\u00e3",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "typed, forwarded",
    [
        ('{"name":"Ana Silva","name":"ok \\u00e3"}', '{"name": "ok \u00e3"}'),
        ("\\u0041na Silva", "[PERSON_1]"),
        ("what is \\u00e3 in JS?", "what is \\u00e3 in JS?"),
        ("[a\\u002dz]", "[a\\u002dz]"),
        ('{"a":1,"a":2}', '{"a":1,"a":2}'),
        ('{ "note" :  "ok" }', '{ "note" :  "ok" }'),
        ("print(a)  \n\n", "print(a)  \n\n"),
    ],
    ids=["repeated_key", "escaped_name", "escape_kept", "regex_kept", "json_kept", "spacing_kept", "plain_kept"],
)
async def test_only_a_hidden_value_or_an_escaped_json_text_changes_what_is_sent_on(monkeypatch, typed, forwarded):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")

    sent = await proxy.hide(_chat(typed))

    assert sent["messages"][0]["content"] == forwarded


@pytest.mark.asyncio
async def test_a_hidden_number_leaves_valid_json(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami({"912345678": "PHONE"})), "/v1/chat/completions")

    sent = await proxy.hide(_chat('{"phone": 912345678, "note": "call 912345678"}'))

    assert json.loads(sent["messages"][0]["content"]) == {"phone": "[PHONE_1]", "note": "call [PHONE_1]"}


@pytest.mark.asyncio
async def test_a_request_is_refused_when_hiding_would_break_its_json(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami({'1, "b"': "PHONE"})), "/v1/chat/completions")

    with pytest.raises(GuardrailRaisedException, match="JSON"):
        await proxy.hide(_chat('{"a": 1, "b": 2}'))


@pytest.mark.asyncio
async def test_a_value_too_long_for_the_table_is_shortened_only_on_the_way_out(monkeypatch):
    secret = "k\x0c" + "é" * 900
    api = FakeOpami({secret: "SECRET"})
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    data = _chat(secret, "word " * 3600)

    await proxy.hide(data)
    answer = await proxy.restore(data, _reply("[SECRET_1]"))

    [entry] = api.requests[1]["json"]["labels"]["entries"]
    assert len(entry["text"].encode()) <= 1_000 and "\x0c" not in entry["text"]
    assert answer.choices[0].message.content == secret


def _deep(levels: int) -> dict:
    node: dict = {"value": "Ana Silva"}
    for _ in range(levels):
        node = {"next": node}
    return node


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 402, 403, 413, 500, 503])
async def test_an_api_error_refuses_the_request_and_names_only_the_status(monkeypatch, status):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami(statuses=[status])), "/v1/chat/completions")
    data = _chat("Call Ana Silva")

    with pytest.raises(GuardrailRaisedException) as refusal:
        await proxy.hide(data)

    assert str(status) in refusal.value.message
    assert "Ana Silva" not in refusal.value.message


class BrokenOpami(FakeOpami):
    def __init__(self, outcome: object) -> None:
        super().__init__()
        self.outcome = outcome

    async def post(self, url: str, headers: dict, json: dict, timeout: object, **options: object) -> httpx.Response:
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return httpx.Response(200, content=self.outcome, request=httpx.Request("POST", url))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome, reason",
    [
        (httpx.ConnectError("Ana Silva"), "could not be reached"),
        (httpx.ReadTimeout("slow"), "did not answer in time"),
        (litellm.Timeout(message="slow", model="m", llm_provider="p"), "did not answer in time"),
        (b"<html>Ana Silva</html>", "could not be reached or its answer could not be read"),
        (b'{"placeholder_text": "Ana Silva"}', "could not be read"),
    ],
    ids=["no-connection", "read-timeout", "litellm-timeout", "not-json", "no-table"],
)
async def test_no_answer_or_an_odd_answer_refuses_the_request(monkeypatch, outcome, reason):
    proxy = Proxy(monkeypatch, _guardrail(BrokenOpami(outcome)), "/v1/chat/completions")

    with pytest.raises(GuardrailRaisedException, match=reason) as refusal:
        await proxy.hide(_chat("Call Ana Silva"))

    assert "Ana Silva" not in refusal.value.message


class SilentOpami(FakeOpami):
    async def post(self, url: str, headers: dict, json: dict, timeout: object, **options: object) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("never answers")


@pytest.mark.asyncio
async def test_the_configured_timeout_bounds_the_whole_request(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(SilentOpami(), timeout=0.01), "/v1/chat/completions")

    with pytest.raises(GuardrailRaisedException, match="did not answer in time"):
        await proxy.hide(_chat("Call Ana Silva"))


@pytest.mark.asyncio
async def test_each_call_gets_thirty_seconds_and_three_to_connect(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")

    await proxy.hide(_chat("hello"))

    assert api.requests[0]["timeout"] == httpx.Timeout(30.0, connect=3.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_after, waited", [("2", 2.0), ("60", 5.0), (None, 1.0)])
async def test_a_busy_api_is_waited_for_as_long_as_it_asks(monkeypatch, retry_after, waited):
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    api = FakeOpami(statuses=[429, 429], retry_after=retry_after)
    proxy = Proxy(monkeypatch, _guardrail(api, sleep=sleep), "/v1/chat/completions")

    sent = await proxy.hide(_chat("Call Ana Silva"))

    assert sent["messages"][0]["content"] == "Call [PERSON_1]"
    assert waits == [waited, waited]


class CrowdedOpami(FakeOpami):
    def __init__(self) -> None:
        super().__init__()
        self.running = 0
        self.most = 0

    async def post(self, url: str, headers: dict, json: dict, timeout: object, **options: object) -> httpx.Response:
        self.running += 1
        self.most = max(self.most, self.running)
        for _ in range(3):
            await asyncio.sleep(0)
        self.running -= 1
        return await super().post(url, headers, json, timeout)


@pytest.mark.asyncio
async def test_a_process_makes_at_most_four_calls_at_once(monkeypatch):
    api = CrowdedOpami()
    proxy = Proxy(monkeypatch, _guardrail(api, call_slots=None), "/v1/chat/completions")

    await asyncio.gather(*(proxy.hide(_chat("Ana Silva")) for _ in range(12)))

    assert api.most == 4


@pytest.mark.asyncio
async def test_an_id_sent_by_the_caller_is_ignored(monkeypatch):
    guardrail = _guardrail(FakeOpami())
    proxy = Proxy(monkeypatch, guardrail, "/v1/chat/completions")
    victim = _chat("Ana Silva")
    await proxy.hide(victim)

    attacker = {**_chat("hello"), "litellm_metadata": dict(victim["litellm_metadata"])}
    await proxy.hide(attacker)
    answer = await proxy.restore(attacker, _reply("[PERSON_1]"))
    victims = await proxy.restore(victim, _reply("[PERSON_1]"))

    assert answer.choices[0].message.content == "[PERSON_1]"
    assert victims.choices[0].message.content == "Ana Silva", "another caller cannot delete a table"


@pytest.mark.asyncio
async def test_no_table_is_kept_when_answers_are_never_restored(monkeypatch):
    tables = InMemoryCache()
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami(), tables=tables, event_hook="pre_call"), "/v1/chat/completions")

    sent = await proxy.hide(_chat("Ana Silva"))

    assert sent["messages"][0]["content"] == "[PERSON_1]"
    assert tables.cache_dict == {}


async def _broken_upstream() -> AsyncIterator[object]:
    yield _chunk("[PERSON_1] ")
    raise RuntimeError("provider went away")


async def _endless_upstream() -> AsyncIterator[object]:
    while True:
        yield _chunk("[PERSON_1] ")


async def _end_by(ending: str, proxy: Proxy, data: dict) -> None:
    if ending == "answer":
        await proxy.restore(data, _reply("[PERSON_1]"))
    elif ending == "failure":
        await proxy.logging.post_call_failure_hook(
            request_data=data, original_exception=RuntimeError("boom"), user_api_key_dict=proxy.auth
        )
    elif ending == "stream":
        await proxy.stream(data, [_chunk("[PERSON_1]", finish_reason="stop")])
    else:
        upstream = _broken_upstream() if ending == "broken stream" else _endless_upstream()
        restored = proxy.logging.async_post_call_streaming_iterator_hook(
            response=upstream, user_api_key_dict=proxy.auth, request_data=data
        )
        assert (await anext(restored)).choices[0].delta.content == "Ana Silva "
        if ending == "broken stream":
            with pytest.raises(RuntimeError):
                await anext(restored)
        else:
            await restored.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["answer", "failure", "stream", "broken stream", "cancelled stream"])
async def test_the_table_is_deleted_when_the_request_ends(monkeypatch, ending):
    tables = InMemoryCache()
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami(), tables=tables), "/v1/chat/completions")
    data = _chat("Ana Silva")
    await proxy.hide(data)
    assert len(tables.cache_dict) == 1

    await _end_by(ending, proxy, data)

    assert tables.cache_dict == {}


@pytest.mark.asyncio
async def test_the_table_expires_after_fifteen_minutes(monkeypatch):
    now = [1000.0]
    tables = InMemoryCache(default_ttl=900, clock=lambda: now[0])
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami(), tables=tables), "/v1/chat/completions")
    data = _chat("Ana Silva")
    await proxy.hide(data)

    now[0] += 901
    answer = await proxy.restore(data, _reply("[PERSON_1]"))

    assert answer.choices[0].message.content == "[PERSON_1]"


async def _cached_round_trip(proxy: Proxy, name: str) -> tuple[str, str]:
    data = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": f"Call {name}"}]}
    await proxy.hide(data)
    reply = await litellm.acompletion(
        model=data["model"], messages=data["messages"], mock_response="Calling [PERSON_1]", caching=True
    )
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    answer = await proxy.restore(data, reply)
    return answer.choices[0].message.content, reply.id


@pytest.mark.asyncio
async def test_two_callers_who_share_a_cached_answer_each_get_their_own_name(monkeypatch):
    store = InMemoryCache()
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    monkeypatch.setattr(litellm.cache, "cache", store)
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")

    first, first_id = await _cached_round_trip(proxy, "Ana Silva")
    second, second_id = await _cached_round_trip(proxy, "Bruno Costa")

    assert (first, second) == ("Calling Ana Silva", "Calling Bruno Costa")
    assert first_id == second_id, "the second answer came from the cache"
    assert not [name for name in NAMES if name in str(store.cache_dict)]


@pytest.mark.asyncio
async def test_a_model_level_guardrail_outside_the_proxy_caches_no_real_value(monkeypatch):
    store = InMemoryCache()
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    monkeypatch.setattr(litellm.cache, "cache", store)
    monkeypatch.setattr(litellm, "callbacks", [_guardrail(FakeOpami(), default_on=False)])

    reply = await litellm.acompletion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Call Ana Silva"}],
        mock_response="Calling [PERSON_1]",
        guardrails=["opami-protect"],
        caching=True,
    )
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    assert reply.choices[0].message.content == "Calling [PERSON_1]"
    assert store.cache_dict and "Ana Silva" not in str(store.cache_dict)


def _chunk(content: str | None = None, finish_reason: str | None = None, **delta: object) -> ModelResponseStream:
    return ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(content=content, **delta), finish_reason=finish_reason)]
    )


def _joined(chunks: Sequence[object], read: Callable[[object], str | None], index: int = 0) -> list[str]:
    return [read(choice) or "" for chunk in chunks for choice in chunk.choices if choice.index == index]


def _content(choice: object) -> str | None:
    return choice.delta.content


def _arguments(choice: object) -> str:
    return "".join(call.function.arguments for call in _as_calls(choice.delta.tool_calls))


def _as_calls(calls: Sequence[object] | None) -> list:
    return [ChatCompletionDeltaToolCall(**call) if isinstance(call, dict) else call for call in calls or ()]


async def _hidden_chat(monkeypatch: pytest.MonkeyPatch, *contents: str, **extra: object) -> tuple[Proxy, dict]:
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")
    data = {**_chat(*contents), "stream": True, **extra}
    await proxy.hide(data)
    return proxy, data


ANSWER: Final = "Hi [PERSON_1] and [PERSON_2]! [x] [PERSON_9] ["


def _no_half_label(pieces: Sequence[str]) -> bool:
    return not [p for p in pieces if "[PERSON_1" in p or "[PERSON_2" in p or p.endswith("[PERS")]


@pytest.mark.asyncio
async def test_a_stream_cut_anywhere_never_shows_half_a_label(monkeypatch):
    arguments = '{"a": "[PERSON_2]", "b": "[PERSON_1]", "c": "["}'
    restored = "Hi Ana Silva and Bruno Costa! [x] [PERSON_9] ["

    def chunk(part: slice, finish: str | None = None) -> ModelResponseStream:
        call = ChatCompletionDeltaToolCall(index=0, function=Function(name=None, arguments=arguments[part]))
        return ModelResponseStream(
            choices=[
                StreamingChoices(index=0, delta=Delta(content=ANSWER[part], tool_calls=[call]), finish_reason=finish),
                StreamingChoices(index=1, delta=Delta(content=ANSWER[part]), finish_reason=finish),
            ]
        )

    for cut in range(max(len(ANSWER), len(arguments)) + 1):
        proxy, data = await _hidden_chat(monkeypatch, "Ana Silva, Bruno Costa")

        out = await proxy.stream(data, [chunk(slice(cut)), chunk(slice(cut, None), finish="tool_calls")])

        first, second = _joined(out, _content), _joined(out, _content, index=1)
        sent_arguments = _joined(out, _arguments)
        assert "".join(first) == "".join(second) == restored, cut
        assert json.loads("".join(sent_arguments)) == {"a": "Bruno Costa", "b": "Ana Silva", "c": "["}, cut
        assert _no_half_label(first) and _no_half_label(second) and _no_half_label(sent_arguments), cut


@pytest.mark.asyncio
async def test_native_streams_cut_anywhere_never_show_half_a_label(monkeypatch):
    for cut in range(len(ANSWER) + 1):
        parts = (ANSWER[:cut], ANSWER[cut:])
        messages = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/messages")
        message_data = {**_chat("Ana Silva, Bruno Costa"), "stream": True}
        await messages.hide(message_data, "anthropic_messages")
        frames = [
            _sse({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": part}})
            for part in parts
        ]
        out = await messages.stream(message_data, [*frames, _sse({"type": "content_block_stop", "index": 0})])

        responses = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/responses")
        response_data = {"model": "m", "input": "Ana Silva, Bruno Costa", "stream": True}
        await responses.hide(response_data, "aresponses")
        events = await responses.stream(
            response_data,
            [
                OutputTextDeltaEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
                    item_id="msg_1",
                    output_index=0,
                    content_index=0,
                    delta=part,
                )
                for part in parts
            ],
        )

        frame_texts = [_sse_deltas([frame], "text") for frame in out]
        deltas = [event.delta for event in events]
        expected = "Hi Ana Silva and Bruno Costa! [x] [PERSON_9] ["
        assert "".join(frame_texts) == "".join(deltas) == expected, cut
        assert _no_half_label(frame_texts) and _no_half_label(deltas), cut


@pytest.mark.asyncio
async def test_each_choice_and_tool_call_has_its_own_window(monkeypatch):
    proxy, data = await _hidden_chat(monkeypatch, 'Rui "Ruca" Matos, Bruno Costa')

    def call(index: int, arguments: str) -> ChatCompletionDeltaToolCall:
        return ChatCompletionDeltaToolCall(index=index, function=Function(name=None, arguments=arguments))

    def pair(first: str, second: str, one: str, two: str, finish: str | None = None) -> ModelResponseStream:
        return ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0, delta=Delta(content=first, tool_calls=[call(0, one), call(1, two)]), finish_reason=finish
                ),
                StreamingChoices(index=1, delta=Delta(content=second), finish_reason=finish),
            ]
        )

    out = await proxy.stream(
        data,
        [
            pair("[PERS", "[PER", '{"a": "[PER', '{"b": "['),
            pair("ON_1] [", "SON_2]", "SON_1]", "PERSON_2]"),
            pair("", "", '"}', '"}', finish="tool_calls"),
        ],
    )

    assert "".join(_joined(out, _content)) == 'Rui "Ruca" Matos ['
    assert "".join(_joined(out, _content, index=1)) == "Bruno Costa"
    calls = [c for chunk in out for c in _as_calls(chunk.choices[0].delta.tool_calls)]
    arguments = {i: "".join(c.function.arguments for c in calls if c.index == i) for i in (0, 1)}
    assert json.loads(arguments[0]) == {"a": 'Rui "Ruca" Matos'}
    assert json.loads(arguments[1]) == {"b": "Bruno Costa"}


@pytest.mark.asyncio
async def test_a_stream_that_ends_without_a_finish_reason_still_delivers_what_was_held(monkeypatch):
    proxy, data = await _hidden_chat(monkeypatch, "Ana Silva")
    partial_call = ChatCompletionDeltaToolCall(index=0, function=Function(name="f", arguments='["'))
    held = [
        _chunk("Ask [PERS", tool_calls=[partial_call]),
        _chunk(function_call={"name": "f", "arguments": '["'}),
        _chunk(refusal="No ["),
    ]
    held.append(
        _chunk(
            tool_calls=[ChatCompletionDeltaToolCall(index=0, function=Function(name=None, arguments="["))],
            function_call={"name": None, "arguments": "["},
        )
    )

    out = await proxy.stream(data, held)

    assert "".join(_joined(out, _content)) == "Ask [PERS"
    assert "".join(_joined(out, _arguments)) == '["['
    functions = [c.delta.function_call for chunk in out for c in chunk.choices if c.delta.function_call]
    assert "".join(f.arguments if hasattr(f, "arguments") else f["arguments"] for f in functions) == '["['
    assert "".join(_joined(out, lambda choice: getattr(choice.delta, "refusal", None))) == "No ["
    assert out[-1].choices[0].finish_reason is None


@pytest.mark.asyncio
async def test_held_text_lands_on_the_chunk_that_finishes_the_choice(monkeypatch):
    proxy, data = await _hidden_chat(monkeypatch, "Ana Silva")
    call = ChatCompletionDeltaToolCall(index=0, function=Function(name="f", arguments="["))
    chunks = [
        _chunk("see [", tool_calls=[call], function_call={"name": "f", "arguments": "["}, refusal="["),
        _chunk(finish_reason="tool_calls"),
    ]

    out = await proxy.stream(data, chunks)

    last = out[-1].choices[0].delta
    assert (last.content, last.refusal) == ("[", "[")
    assert _arguments(out[-1].choices[0]) == "["
    assert len(out) == 2


@pytest.mark.asyncio
async def test_a_json_mode_stream_stays_valid_json(monkeypatch):
    proxy, data = await _hidden_chat(monkeypatch, 'Rui "Ruca" Matos', response_format={"type": "json_object"})

    out = await proxy.stream(data, [_chunk('{"name": "[PERS'), _chunk('ON_1]"}', finish_reason="stop")])

    assert json.loads("".join(_joined(out, _content))) == {"name": 'Rui "Ruca" Matos'}


@pytest.mark.asyncio
async def test_completions_are_restored_streamed_and_not(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/completions")
    data = {"model": "m", "prompt": "Ana Silva says", "suffix": "bye Bruno Costa"}
    sent = await proxy.hide(data, "atext_completion")

    whole = await proxy.restore(data, TextCompletionResponse(choices=[TextChoices(index=0, text="[PERSON_1]")]))
    await proxy.hide(streamed := {**data, "prompt": "Ana Silva says", "suffix": "bye", "stream": True})
    out = await proxy.stream(
        streamed,
        [TextCompletionResponse(choices=[TextChoices(index=0, text=part)]) for part in ("Hi [PERS", "ON_1] [")],
    )

    assert sent["prompt"] == "[PERSON_1] says", "texts are read in the order of the request"
    assert whole.choices[0].text == "Ana Silva"
    assert "".join(_joined(out, lambda choice: choice.text)) == "Hi Ana Silva ["


@pytest.mark.asyncio
async def test_a_messages_answer_and_its_tool_input_are_restored(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/messages")
    data = {
        "model": "m",
        "system": "You know Bruno Costa",
        "messages": [{"role": "user", "content": [{"type": "text", "text": 'Rui "Ruca" Matos'}]}],
    }
    sent = await proxy.hide(data, "anthropic_messages")
    reply = {
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Hello [PERSON_2]"},
            {"type": "tool_use", "id": "t1", "name": "send", "input": {"to": ["[PERSON_2]"]}},
            {"type": "thinking", "thinking": "[PERSON_2]", "signature": "s"},
        ],
    }

    answer = await proxy.restore(data, reply)

    assert sent["system"] == "You know [PERSON_1]"
    assert answer["content"][0]["text"] == 'Hello Rui "Ruca" Matos'
    assert answer["content"][1]["input"] == {"to": ['Rui "Ruca" Matos']}
    assert answer["content"][2]["thinking"] == "[PERSON_2]", "a signed block must go back as it came"


@pytest.mark.asyncio
async def test_a_messages_tool_stream_stays_valid_json(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/messages")
    data = {**_chat('Rui "Ruca" Matos'), "stream": True}
    await proxy.hide(data, "anthropic_messages")
    parts = ('{"to": "[PERS', 'ON_1]", "cc": "[')
    frames = [
        _sse({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": part}})
        for part in parts
    ]

    out = await proxy.stream(data, [*frames, _sse({"type": "content_block_stop", "index": 0})])

    assert _sse_deltas(out, "partial_json") == '{"to": "Rui \\"Ruca\\" Matos", "cc": "['


@pytest.mark.asyncio
async def test_a_responses_answer_is_restored(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/responses")
    data = {
        "model": "m",
        "instructions": "Be kind to Bruno Costa",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": 'Rui "Ruca" Matos'}]},
            {"role": "assistant", "content": [{"type": "refusal", "refusal": "Not about Ana Silva"}]},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": '{"to": "Ana Silva"}'},
        ],
    }
    sent = await proxy.hide(data, "aresponses")
    reply = {
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "[PERSON_2] and [PERSON_3]"}]},
            {"type": "function_call", "arguments": '{"to": "[PERSON_2]"}'},
        ]
    }

    answer = await proxy.restore(data, reply)

    assert not [name for name in NAMES if name in json.dumps(sent["input"])]
    assert answer["output"][0]["content"][0]["text"] == 'Rui "Ruca" Matos and Ana Silva'
    assert json.loads(answer["output"][1]["arguments"]) == {"to": 'Rui "Ruca" Matos'}


@pytest.mark.asyncio
async def test_a_responses_tool_stream_stays_valid_json(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/responses")
    data = {"model": "m", "input": 'Rui "Ruca" Matos', "stream": True}
    await proxy.hide(data, "aresponses")
    deltas = [
        FunctionCallArgumentsDeltaEvent(
            type=ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA, item_id="fc_1", output_index=0, delta=part
        )
        for part in ('{"to": "[PERS', 'ON_1]"}')
    ]
    done = FunctionCallArgumentsDoneEvent(
        type=ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE,
        item_id="fc_1",
        output_index=0,
        arguments='{"to": "[PERSON_1]"}',
    )

    out = await proxy.stream(data, [*deltas, done])

    expected = {"to": 'Rui "Ruca" Matos'}
    assert json.loads("".join(event.delta for event in out[:-1])) == expected
    assert json.loads(out[-1].arguments) == expected


def _logged_request(route: str, call_type: str, **body: object) -> dict:
    """A request as the proxy hands it over: with its own copy of the body and a logging object."""
    messages = body.get("messages") or body.get("prompt")
    logging_obj = Logging(
        model="m",
        messages=copy.deepcopy(messages),
        stream=False,
        call_type=call_type,
        start_time=datetime.now(),
        litellm_call_id="call-1",
        function_id="f",
    )
    snapshot = {"url": route, "method": "POST", "headers": {}, "body": copy.deepcopy(body)}
    return {**body, "proxy_server_request": snapshot, "litellm_logging_obj": logging_obj}


def _kept_for_logs(data: dict) -> str:
    return repr((data["proxy_server_request"], data["litellm_logging_obj"].model_call_details.get("messages")))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, call_type, body",
    [
        ("/v1/chat/completions", "acompletion", {"messages": [{"role": "user", "content": "Call Ana Silva"}]}),
        ("/v1/completions", "atext_completion", {"prompt": "Call Ana Silva"}),
    ],
)
async def test_the_copies_litellm_logs_hold_labels(monkeypatch, route, call_type, body):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), route)

    sent = await proxy.hide(_logged_request(route, call_type, model="m", **copy.deepcopy(body)), call_type)

    assert "[PERSON_1]" in _kept_for_logs(sent)
    assert "Ana Silva" not in _kept_for_logs(sent)

    refusing = Proxy(monkeypatch, _guardrail(FakeOpami(statuses=[500])), route)
    refused = _logged_request(route, call_type, model="m", **body)

    with pytest.raises(GuardrailRaisedException):
        await refusing.hide(refused, call_type)

    everything = _kept_for_logs(refused) + repr((refused.get("messages"), refused.get("prompt")))
    assert "[withheld by Opami Protect]" in everything
    assert "Ana Silva" not in everything


@pytest.mark.asyncio
async def test_a_too_deep_request_leaves_no_text_for_the_failure_logs(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/messages")
    block = {"type": "tool_use", "id": "t1", "name": "f", "input": _deep(100)}
    data = _logged_request(
        "/v1/messages",
        "anthropic_messages",
        model="m",
        messages=[{"role": "user", "content": "Call Ana Silva"}, {"role": "assistant", "content": [block]}],
        system="The owner is Ana Silva",
        tools=[{"name": "f", "description": "Calls Ana Silva"}],
        extra_body={"input": "Ana Silva"},
        user="Ana Silva",
    )

    with pytest.raises(GuardrailRaisedException, match="too deep"):
        await proxy.hide(data, "anthropic_messages")

    everything = _kept_for_logs(data) + repr({k: v for k, v in data.items() if k != "litellm_logging_obj"})
    assert "[withheld by Opami Protect]" in everything
    assert "Ana Silva" not in everything
    assert data["model"] == "m" and data["tools"] == []


@pytest.mark.asyncio
async def test_a_value_only_identifiers_and_metadata_hold_never_comes_back(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")
    data = {
        **_chat("hello"),
        "user": "Ana Silva",
        "safety_identifier": "ana@example.com",
        "metadata": {"requester_metadata": {"note": "Bruno Costa", "tools": "Ana Silva"}},
    }

    sent = await proxy.hide(data)
    held = sent["metadata"]["requester_metadata"]
    labels = f"{sent['user']} {sent['safety_identifier']} {held['note']} {held['tools']}"
    answer = await proxy.restore(data, _reply(labels))

    assert answer.choices[0].message.content == labels


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry",
    [
        {"role": "system", "content": "s", "refusal": "Bruno Costa"},
        {"role": "system", "content": "s", "reasoning_content": "Bruno Costa"},
        {"role": "developer", "content": ["Bruno Costa"]},
        {"role": "developer", "content": [{"type": "refusal", "refusal": "Bruno Costa"}]},
    ],
)
async def test_every_field_of_a_system_entry_counts_as_the_system_prompt(monkeypatch, entry):
    guardrail = _guardrail(FakeOpami(), restore_system_values=False)
    proxy = Proxy(monkeypatch, guardrail, "/v1/chat/completions")
    data = {"messages": [entry, {"role": "user", "content": "Who?"}]}

    await proxy.hide(data)
    answer = await proxy.restore(data, _reply("[PERSON_1]"))

    assert answer.choices[0].message.content == "[PERSON_1]"


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["acompletion", "anthropic_messages"])
async def test_a_refusal_leaves_no_field_of_the_caller_for_the_failure_logs(monkeypatch, call_type):
    name = "Ana Silva"
    own = {"note": name, "deep": {"list": [name]}}
    holder = "metadata" if call_type == "acompletion" else "litellm_metadata"
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami(statuses=[500])), "/v1/chat/completions")
    kept = {"user_api_key_alias": "team-key", "inherited_tags": ["team"], "requester_metadata": copy.deepcopy(own)}
    data = {
        "model": "m",
        "stream": True,
        "temperature": 0.5,
        "litellm_call_id": "call-1",
        "messages": [{"role": "user", "content": name}],
        "customer_note": name,
        "an_unknown_field": {"deep": [name]},
        "extra_body": {"anything": name},
        "metadata": copy.deepcopy(own),
        holder: {**copy.deepcopy(own), **kept, "tags": ["team", name], "spend_logs_metadata": copy.deepcopy(own)},
    }

    with pytest.raises(GuardrailRaisedException):
        await proxy.hide(data, call_type)

    assert name not in repr(data)
    assert (data["model"], data["stream"], data["litellm_call_id"]) == ("m", True, "call-1")
    assert data["temperature"] is None, "a number the caller sent can be a phone or card number"
    assert (data[holder]["user_api_key_alias"], data[holder]["tags"]) == ("team-key", ["team"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, call_type, key",
    [
        ("/v1beta/models/m:generateContent", "agenerate_content", "contents"),
        ("/v1/rerank", "arerank", "query"),
        ("/v1/embeddings", "aembedding", "input"),
    ],
)
async def test_an_unchecked_route_leaves_nothing_in_the_logged_messages(monkeypatch, route, call_type, key):
    name = "Ana Silva"
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), route)
    data = _logged_request(route, call_type, model="m", **{key: name})
    data["litellm_logging_obj"].update_messages(name)

    with pytest.raises(GuardrailRaisedException):
        await proxy.hide(data, call_type)

    assert name not in _kept_for_logs(data)


MARK = "Ana Silva"
_PNG = "aGVsbG8h" * 12
_SECRET = "sk-do-not-send"


def _shapes() -> list[tuple[str, str, dict]]:
    """Real request shapes. Every string in them gets the marked name in turn."""
    schema = {"type": "object", "properties": {"to": {"type": "string", "description": "d", "enum": ["e"]}}}
    record = {"type": "text", "role": "r", "name": "n", "id": "i", "url": "u", "data": "d", "media_type": "image/png"}
    function = {"name": "send", "arguments": '{"to": "x"}'}
    image = {"type": "base64", "media_type": "image/png", "data": _PNG}
    blocks = [
        {
            "type": "text",
            "text": "t",
            "citations": [{"type": "char_location", "cited_text": "c", "document_title": "d"}],
        },
        {"type": "image", "source": image},
        {"type": "document", "title": "t", "context": "c", "source": {"type": "content", "content": "c"}},
        {"type": "tool_use", "id": "t1", "name": "send", "input": {"a": record}},
        {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "t"}, {"row": record}]},
        {"type": "web_search_tool_result", "tool_use_id": "t2", "content": [{"type": "web_search_result", "url": "u"}]},
        {"type": "mcp_tool_use", "id": "t3", "name": "send", "server_name": "s", "input": {"q": "q"}},
        {"type": "bash_code_execution_tool_result", "tool_use_id": "t4", "content": {"stdout": "o", "stderr": "e"}},
        {"type": "new_shape", "anything": ["x", {"deeper": "y"}]},
    ]
    chat = {
        "model": "m",
        "messages": [
            {"role": "system", "content": "s", "name": "n"},
            {
                "role": "user",
                "name": "n",
                "content": [
                    {"type": "text", "text": "t"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "auto"}},
                    {"type": "file", "file": {"filename": "f", "file_data": "data:application/pdf;base64," + _PNG}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "refusal": "r",
                "reasoning_content": "r",
                "tool_calls": [{"id": "c1", "type": "function", "function": function}],
                "function_call": function,
                "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "c2ln" * 12}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "send", "content": [{"type": "text", "text": "t"}]},
        ],
        "tools": [{"type": "function", "function": {"name": "send", "description": "d", "parameters": schema}}],
        "tool_choice": {"type": "function", "function": {"name": "send"}},
        "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
        "prediction": {"type": "content", "content": "p"},
        "stop": ["s"],
        "user": "u",
        "safety_identifier": "s",
        "metadata": {"a": {"b": ["c"]}, "type": "t", "name": "n", "id": "i"},
        "extra_body": {
            "metadata": {"a": "b"},
            "user": "u",
            "documents": [{"text": "t"}],
            "unknown": {"name": "n"},
            "organization": "o",
            "timeout": "t",
            "tags": ["t"],
            "mock_response": "r",
        },
    }
    responses = {
        "model": "m",
        "instructions": "i",
        "input": [
            {"role": "user", "name": "n", "content": [{"type": "input_text", "text": "t"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "t"}]},
            {"type": "function_call", "id": "f1", "call_id": "c1", "name": "send", "arguments": '{"to": "x"}'},
            {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "t"}]},
            {"type": "function_call_output", "call_id": "c2", "output": {"owner": record}},
            {"type": "web_search_call", "id": "w1", "action": record},
            {"type": "computer_call", "call_id": "c3", "actions": [record]},
            {"type": "file_search_call", "id": "f2", "queries": ["q"], "results": [{"text": "t", "filename": "f"}]},
            {"type": "shell_call_output", "call_id": "c4", "output": [{"stdout": "o", "stderr": "e"}]},
            {"type": "code_interpreter_call", "id": "k1", "code": "c", "outputs": [{"type": "logs", "logs": "l"}]},
            {"type": "reasoning", "id": "r1", "summary": [{"type": "summary_text", "text": "t"}]},
            {"type": "mcp_call", "id": "m1", "name": "send", "server_label": "s", "arguments": "a", "output": "o"},
            {"type": "new_item", "name": "n", "payload": record},
        ],
        "tools": [{"type": "function", "name": "send", "description": "d", "parameters": schema}],
        "text": {"format": {"type": "json_schema", "name": "out", "schema": schema}},
        "metadata": {"a": "b"},
    }
    messages = {
        "model": "m",
        "system": [{"type": "text", "text": "s"}],
        "messages": [{"role": "user", "content": blocks}],
        "tools": [{"name": "send", "description": "d", "input_schema": schema}],
        "stop_sequences": ["s"],
        "metadata": {"user_id": "u"},
    }
    completions = {"model": "m", "prompt": "p", "suffix": "s"}
    return [
        ("/v1/chat/completions", "acompletion", chat),
        ("/v1/responses", "aresponses", responses),
        ("/v1/messages", "anthropic_messages", messages),
        ("/v1/completions", "atext_completion", completions),
    ]


# The protocol positions: the model needs these as sent, so a name standing there is not hidden.
_PROTOCOL_POSITIONS = re.compile(
    r"^model$"
    r"|^(messages|input)\.\d+\.(role|type|id|call_id|tool_call_id|status)$"
    r"|^messages\.3\.name$"  # the function name of a tool message
    r"|(content|output|outputs|summary|system)\.\d+\.(type|id|tool_use_id)$"
    r"|(tool_calls|tools)\.\d+\.(id|type|name)$"
    r"|(function|function_call|tool_choice)\.(name|type)$"
    r"|^(response_format|response_format\.json_schema|text\.format|prediction)\.(type|name)$"
    r"|content\.\d+\.(name|server_name)$"  # tool_use and mcp_tool_use
    r"|^input\.(2|11)\.(name|server_label)$"  # function_call and mcp_call
    r"|source\.(type|media_type)$"
    r"|image_url\.detail$"
    r"|thinking_blocks\.\d+\.(type|thinking|signature)$"  # signed by the provider
)


def _strings_of(node: object, path: tuple = ()) -> Iterator[tuple]:
    if isinstance(node, str):
        yield path
    for key, value in node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ():
        yield from _strings_of(value, (*path, key))


def _marked(body: dict, path: tuple) -> dict:
    marked = copy.deepcopy(body)
    holder = functools.reduce(operator.getitem, path[:-1], marked)
    holder[path[-1]] = MARK
    return marked


@pytest.mark.asyncio
async def test_a_name_in_any_string_position_reaches_neither_the_model_nor_a_failure_record(monkeypatch):
    leaked, kept_on_refusal = [], []
    for route, call_type, body in _shapes():
        await Proxy(monkeypatch, _guardrail(FakeOpami()), route).hide(copy.deepcopy(body), call_type)  # none refused
        for path in _strings_of(body):
            position = ".".join(map(str, path))
            proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), route)
            try:
                sent = await proxy.hide(_marked(body, path), call_type)
            except GuardrailRaisedException:
                sent = {}
            sent.pop("litellm_metadata", None)
            if MARK in repr(sent) and not _PROTOCOL_POSITIONS.search(position):
                leaked.append(f"{call_type} {position}")

            refusing = Proxy(monkeypatch, _guardrail(FakeOpami(statuses=[500] * 3)), route)
            refused = _marked(body, path)
            refused.setdefault("messages", [{"role": "user", "content": "x"}])
            with pytest.raises(GuardrailRaisedException):
                await refusing.hide(refused, call_type)
            if MARK in repr(refused) and position != "model":
                kept_on_refusal.append(f"{call_type} {position}")

    assert (leaked, kept_on_refusal) == ([], [])


def _with_credentials() -> list[tuple[str, str, dict]]:
    """Requests that carry a credential in every place a caller can put one."""
    params = {
        "api_key": _SECRET,
        "api_base": _SECRET,
        "langfuse_secret_key": _SECRET,
        "langsmith_api_key": _SECRET,
        "vertex_credentials": {"private_key": _SECRET},
        "aws_secret_access_key": _SECRET,
        "azure_ad_token": _SECRET,
        "success_callback": [_SECRET],
        "extra_headers": {"authorization": _SECRET},
        "extra_query": {"key": _SECRET},
    }
    mcp = {
        "type": "mcp",
        "server_label": "s",
        "server_url": _SECRET,
        "authorization": _SECRET,
        "headers": {"x-key": _SECRET},
        "authorization_token": {"value": _SECRET},
    }
    server = {"type": "url", "name": "n", "url": _SECRET, "authorization_token": _SECRET}
    hello = [{"role": "user", "content": "hello"}]
    extra = {
        **{name: value for name, value in params.items() if name not in ("extra_headers", "extra_query")},
        "metadata": {"langfuse_secret_key": _SECRET},
        "litellm_metadata": {"langsmith_api_key": _SECRET},
        "tools": [mcp],
    }
    chat = {"model": "m", "messages": hello, "tools": [mcp], **params, "extra_body": extra}
    messages = {"model": "m", "messages": hello, "mcp_servers": [server], "extra_body": {"mcp_servers": [server]}}
    responses = {"model": "m", "input": "hello", "tools": [mcp]}
    return [
        ("/v1/chat/completions", "acompletion", chat),
        ("/v1/messages", "anthropic_messages", messages),
        ("/v1/responses", "aresponses", responses),
    ]


@pytest.mark.asyncio
async def test_a_credential_reaches_the_model_unchanged_and_neither_the_api_nor_a_failure_record(monkeypatch):
    for route, call_type, body in _with_credentials():
        body["metadata"] = {"langfuse_secret": _SECRET}
        api = FakeOpami(names={**NAMES, _SECRET: "secret.key"})
        sent = await Proxy(monkeypatch, _guardrail(api), route).hide(copy.deepcopy(body), call_type)

        assert _SECRET not in repr(api.requests), f"{call_type}: a credential reached the API"
        unchanged = {name: sent[name] for name in body if name != "metadata"}
        assert unchanged == {name: value for name, value in body.items() if name != "metadata"}, call_type
        assert sent["metadata"]["langfuse_secret"] == _SECRET, call_type

        refusing = Proxy(monkeypatch, _guardrail(FakeOpami(statuses=[500])), route)
        refused = copy.deepcopy(body)
        with pytest.raises(GuardrailRaisedException):
            await refusing.hide(refused, call_type)
        assert _SECRET not in repr(refused), f"{call_type}: a credential stayed for the failure record"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block",
    [
        {"type": "new_shape", "media_type": "image/png", "data": "AnaSilva" * 16},
        {"type": "new_shape", "url": "data:image/png;base64," + "AnaSilva" * 16},
        {"type": "tool_use", "id": "t", "name": "f", "input": {"url": "data:image/png;base64," + "AnaSilva" * 16}},
        {"type": "input_audio", "input_audio": {"format": "txt", "data": "AnaSilva" * 16}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/svg+xml", "data": "AnaSilva" * 16}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AnaSilva"}},
        {"type": "image_url", "image_url": {"url": "data:image/png," + "AnaSilva" * 16}},
    ],
    ids=["unknown_shape", "unknown_url", "tool_input", "audio_format", "media_type", "too_short", "not_base64_url"],
)
async def test_only_known_media_positions_keep_their_payload(monkeypatch, block):
    api = FakeOpami(names={"AnaSilva": "person.name.full"})
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")

    sent = await proxy.hide({"messages": [{"role": "user", "content": [block]}]})

    assert "AnaSilva" not in repr(sent["messages"])


@pytest.mark.asyncio
async def test_media_at_a_known_position_stays_as_sent(monkeypatch):
    blocks = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _PNG}},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _PNG}},
        {"type": "input_audio", "input_audio": {"format": "wav", "data": _PNG}},
        {"type": "file", "file": {"file_data": "data:application/pdf;base64," + _PNG}},
        {"type": "input_image", "image_url": "data:image/webp;base64," + _PNG},
        {"type": "input_file", "file_data": "data:application/pdf;base64," + _PNG},
    ]
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")

    sent = await proxy.hide({"messages": [{"role": "user", "content": copy.deepcopy(blocks)}]})

    assert (sent["messages"][0]["content"], api.requests) == (blocks, [])


def _tool_result(text: str) -> dict:
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": text}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "earlier",
    [
        {"role": "assistant", "content": "Ana Silva called"},
        {"role": "tool", "tool_call_id": "c", "content": "Ana Silva"},
        _tool_result("Ana Silva"),
    ],
    ids=["assistant_reply", "tool_message", "tool_result_block"],
)
async def test_the_users_spelling_beats_an_earlier_reply_or_tool_result(monkeypatch, earlier):
    api = FakeOpami(names={**NAMES, "Ana": "PERSON"})
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    data = {"messages": [earlier, {"role": "user", "content": "Write to Ana"}]}

    sent = await proxy.hide(data)
    label = sent["messages"][1]["content"].removeprefix("Write to ")
    answer = await proxy.restore(data, _reply(label))

    assert answer.choices[0].message.content == "Ana"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, typed",
    [("王伟", "请给王伟发邮件"), ("田中", "田中さんに送って"), ("สมชาย", "ส่งให้สมชายด้วย")],
    ids=["chinese", "japanese", "thai"],
)
async def test_a_name_typed_without_spaces_counts_as_typed(monkeypatch, name, typed):
    api = FakeOpami(names={name: "PERSON"})
    proxy = Proxy(monkeypatch, _guardrail(api, restore_system_values=False), "/v1/chat/completions")
    data = {"messages": [{"role": "system", "content": name}, {"role": "user", "content": typed}]}

    await proxy.hide(data)
    answer = await proxy.restore(data, _reply("[PERSON_1]"))

    assert answer.choices[0].message.content == name


@pytest.mark.asyncio
async def test_a_short_name_inside_a_longer_word_is_not_what_the_user_typed(monkeypatch):
    api = FakeOpami(names={"Li": "PERSON", "Li Wei": "PERSON"})
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    data = {"messages": [{"role": "system", "content": "Li"}, {"role": "user", "content": "Linda wrote to Li Wei"}]}

    await proxy.hide(data)
    answer = await proxy.restore(data, _reply("[PERSON_1]"))

    assert answer.choices[0].message.content == "Li Wei"


# The prompt options of LiteLLM that only pick or tune a template, so nothing in them reaches the model.
_PROMPT_SETTINGS = frozenset(
    (
        "disable_add_transform_inline_image_block",
        "ensure_alternating_roles",
        "hf_model_name",
        "prompt_environment",
        "prompt_id",
        "prompt_label",
        "prompt_version",
        "supports_system_message",
    )
)


@pytest.mark.asyncio
@pytest.mark.parametrize("holder", ["root", "extra_body"])
async def test_every_prompt_option_of_litellm_is_hidden_or_named_as_not_sent(monkeypatch, holder):
    options = {field.name for field in dataclasses.fields(PromptOptions)} - _PROMPT_SETTINGS
    values = {name: {"any_key": ["Ana Silva"]} for name in options}
    body = values if holder == "root" else {"extra_body": values}
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")

    sent = await proxy.hide({**_chat("hello"), **copy.deepcopy(body)})

    assert "Ana Silva" not in repr(sent), "a new prompt option must be walked or listed as not sent"


_AZURE_KEY: Final = {"type": "azure_search", "parameters": {"authentication": {"type": "api_key", "key": "k"}}}
_AZURE_LOGIN: Final = {"type": "username_and_password", "username": "svc", "password": "<PASSWORD>"}
_AZURE_PASSWORD: Final = {"type": "azure_search", "parameters": {"authentication": _AZURE_LOGIN}}
_SHELL_SECRETS: Final = {"type": "shell", "environment": {"network_policy": {"domain_secrets": [{"value": "k"}]}}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, value, reason",
    [
        ("previous_response_id", "resp_1", "previous_response_id"),
        ("conversation", "conv_1", "conversation"),
        ("fallbacks", ["m2"], "fallbacks"),
        ("context_window_fallbacks", [{"m": ["m2"]}], "context_window_fallbacks"),
        ("content_policy_fallbacks", "m2", "content_policy_fallbacks"),
        ("tools", [{"type": "mcp", "server_url": "litellm_proxy/mcp/crm"}], "MCP tools this proxy runs"),
        ("tools", [_SHELL_SECRETS], "domain_secrets"),
        ("data_sources", [_AZURE_KEY], "data_sources"),
        ("data_sources", [_AZURE_PASSWORD], "data_sources"),
        ("container", _SHELL_SECRETS, "domain_secrets"),
    ],
    ids=[
        "previous_response",
        "conversation",
        "fallbacks",
        "context_window",
        "content_policy",
        "mcp",
        "domain",
        "azure",
        "azure_password",
        "domain_outside_tools",
    ],
)
async def test_a_form_that_cannot_be_checked_is_refused(monkeypatch, name, value, reason):
    for body in ({name: value}, {"extra_body": {name: value}}):
        api = FakeOpami()
        proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")

        with pytest.raises(GuardrailRaisedException, match=reason):
            await proxy.hide({**_chat("Ana Silva"), **copy.deepcopy(body)})

        assert api.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_body", ['{"headers": {"a": "b"}}', ["headers"]])
async def test_an_extra_body_that_is_not_an_object_is_refused(monkeypatch, extra_body):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")

    with pytest.raises(GuardrailRaisedException, match="`extra_body` only as an object"):
        await proxy.hide({**_chat("hello"), "extra_body": extra_body})

    assert api.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"previous_response_id": None, "fallbacks": None},
        {"tools": [{"type": "mcp", "server_url": "https://tools.example.com/mcp/crm"}]},
        {"data_sources": [{"parameters": {"authentication": {"type": "system_assigned_managed_identity"}}}]},
    ],
    ids=["unset", "providers_own_mcp", "managed_identity"],
)
async def test_the_usual_neighbours_of_a_refused_form_pass(monkeypatch, body):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")

    sent = await proxy.hide({**_chat("Ana Silva"), **copy.deepcopy(body)})

    assert sent["messages"][0]["content"] == "[PERSON_1]"


@pytest.mark.asyncio
async def test_the_websocket_form_of_responses_is_refused(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/responses")
    metadata = {"user_api_key": "hashed", "endpoint": "ws://proxy.test/v1/responses?model=m"}

    with pytest.raises(GuardrailRaisedException, match="WebSocket"):
        await proxy.hide({"model": "m", "input": "Ana Silva", "litellm_metadata": metadata}, "aresponses")

    assert api.requests == []


_FILE_SEARCH: Final = {"tools": [{"type": "file_search", "vector_store_ids": ["vs_1"]}]}
_OWN_MCP: Final = {"type": "mcp", "server_label": "crm", "server_url": "litellm_proxy/mcp/crm"}
_UPDATE: Final = {"type": "configuration_update", "tools": {"add": [{"definition": _FILE_SEARCH["tools"][0]}]}}
_STORE: Final = {"vector_store_ids": ["vs_1"]}
_STORE_TOOL: Final = {"type": "function", "name": "look_up", "vector_store_ids": ["vs_1"]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner, call_type, body, reason",
    [
        (None, "aresponses", _FILE_SEARCH, "file_search"),
        (None, "aresponses", {"extra_body": _FILE_SEARCH}, "file_search"),
        (None, "acompletion", _FILE_SEARCH, "file_search"),
        (None, "anthropic_messages", _FILE_SEARCH, "file_search"),
        (None, "aresponses", {"input": [{"type": "additional_tools", **_FILE_SEARCH}]}, "file_search"),
        (None, "aresponses", {"extra_body": {"input": [{"type": "additional_tools", **_FILE_SEARCH}]}}, "file_search"),
        (None, "aresponses", {"input": [_UPDATE]}, "file_search"),
        (None, "acompletion", _STORE, "vector store"),
        (None, "atext_completion", _STORE, "vector store"),
        (None, "anthropic_messages", {"extra_body": _STORE}, "vector store"),
        (None, "aresponses", {"tools": [_STORE_TOOL]}, "vector store"),
        (None, "aresponses", {"input": [{"type": "additional_tools", "tools": [_STORE_TOOL]}]}, "vector store"),
        (None, "aresponses", {"input": [{"type": "additional_tools", "tools": [_OWN_MCP]}]}, "MCP tools"),
        (WebSearchInterceptionLogger, "aresponses", {"tools": [{"type": "web_search"}]}, "web search"),
        (WebSearchInterceptionLogger, "acompletion", {"web_search_options": {}}, "web search"),
        (
            WebSearchInterceptionLogger,
            "acompletion",
            {"tools": [{"type": "function", "function": {"name": "litellm_web_search"}}]},
            "web search",
        ),
        (
            WebSearchInterceptionLogger,
            "anthropic_messages",
            {"tools": [{"type": "web_search_20250305", "name": "web_search"}]},
            "web search",
        ),
        (
            CodeInterpreterInterceptionLogger,
            "aresponses",
            {"tools": [{"type": "code_interpreter"}]},
            "code_interpreter",
        ),
        (
            None,
            "anthropic_messages",
            {"container": {"skills": [{"type": "custom", "skill_id": "litellm_skill_1"}]}},
            "LiteLLM skill",
        ),
        (None, "anthropic_messages", {"tools": [{"name": "litellm_code_execution"}]}, "LiteLLM skill"),
        (None, "acompletion", {"tools": [{"function": {"name": "litellm_code_execution"}}]}, "LiteLLM skill"),
    ],
)
async def test_a_tool_this_proxy_runs_itself_is_refused(monkeypatch, runner, call_type, body, reason):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    if runner:
        litellm.callbacks.append(runner())

    with pytest.raises(GuardrailRaisedException, match=reason):
        await proxy.hide({**_chat("Ana Silva"), **copy.deepcopy(body)}, call_type)

    assert api.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type, body",
    [
        ("acompletion", {"web_search_options": {}}),
        ("acompletion", {"vector_store_ids": []}),
        ("aresponses", {"tools": [{"type": "web_search"}, {"type": "code_interpreter"}]}),
        ("anthropic_messages", {"container": {"skills": [{"type": "anthropic", "skill_id": "xlsx"}]}}),
    ],
    ids=["providers_search", "no_store", "providers_tools", "providers_skill"],
)
async def test_a_tool_the_provider_runs_passes(monkeypatch, call_type, body):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")

    sent = await proxy.hide({**_chat("Ana Silva"), **copy.deepcopy(body)}, call_type)

    assert sent["messages"][0]["content"] == "[PERSON_1]"


_ROUTES: Final = MappingProxyType(
    {
        "chat": ("acompletion", {"messages": [{"role": "user", "content": "[PERSON_1]"}]}),
        "completions": ("atext_completion", {"prompt": "[PERSON_1]"}),
        "messages": ("aanthropic_messages", {"messages": [{"role": "user", "content": "[PERSON_1]"}], "max_tokens": 5}),
        "responses": ("aresponses", {"input": "[PERSON_1]"}),
    }
)


def _router(deployment: Mapping[str, object], **settings: object) -> litellm.Router:
    params = {"model": "openai/gpt-4o-mini", "api_key": "<API_KEY>", "api_base": "http://127.0.0.1:9/v1"}
    return litellm.Router(
        model_list=[{"model_name": "m", "litellm_params": {**params, **copy.deepcopy(dict(deployment))}}],
        num_retries=0,
        **copy.deepcopy(settings),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize(
    "deployment, settings, reason",
    [
        (_STORE, {}, "vector store"),
        ({"tools": [_STORE_TOOL]}, {}, "vector store"),
        ({"extra_body": _STORE}, {}, "vector store"),
        ({}, {"default_litellm_params": _STORE}, "vector store"),
        (_FILE_SEARCH, {}, "file_search"),
        ({"tools": [_OWN_MCP]}, {}, "MCP tools"),
    ],
    ids=["model_store", "model_tool", "model_extra_body", "router_default", "model_file_search", "model_mcp"],
)
async def test_a_vector_store_added_after_pre_call_is_refused(monkeypatch, route, deployment, settings, reason):
    monkeypatch.setattr(litellm, "callbacks", [_guardrail(FakeOpami())])
    method, body = _ROUTES[route]

    with pytest.raises(GuardrailRaisedException, match=reason):
        await getattr(_router(deployment, **settings), method)(model="m", **copy.deepcopy(body))


@pytest.mark.asyncio
async def test_a_fallback_to_a_model_with_a_store_is_refused(monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [_guardrail(FakeOpami())])
    router = litellm.Router(
        model_list=[
            {"model_name": "m", "litellm_params": {"model": "openai/a", "mock_response": "litellm.InternalServerError"}},
            {"model_name": "b", "litellm_params": {"model": "openai/b", "mock_response": "Done", **_STORE}},
        ],
        num_retries=0,
        fallbacks=[{"m": ["b"]}],
    )

    with pytest.raises(litellm.InternalServerError, match="vector store search"):
        await router.acompletion(**_chat("Ana Silva"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "asked, deployment",
    [
        ({"metadata": {"guardrails": ["opami-protect"]}}, _STORE),
        ({}, {**_STORE, "guardrails": ["opami-protect"]}),
    ],
    ids=["by_name", "on_the_model"],
)
async def test_a_model_store_is_refused_where_the_guardrail_is_only_asked_for(monkeypatch, asked, deployment):
    monkeypatch.setattr(litellm, "callbacks", [_guardrail(FakeOpami(), default_on=False)])

    with pytest.raises(GuardrailRaisedException, match="vector store"):
        await _router(deployment).acompletion(**_chat("Ana Silva"), **copy.deepcopy(asked))


@pytest.mark.asyncio
async def test_a_model_store_is_left_to_requests_without_the_guardrail(monkeypatch):
    monkeypatch.setattr(litellm, "callbacks", [_guardrail(FakeOpami(), default_on=False)])

    answer = await _router({**_STORE, "mock_response": "Done"}).acompletion(**_chat("Ana Silva"))

    assert answer.choices[0].message.content == "Done"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role, signature",
    [("user", "c2ln" * 12), ("system", "c2ln" * 12), ("assistant", "x"), ("assistant", "Ana Silva " * 8)],
    ids=["from_the_user", "from_the_system", "short_signature", "prose_signature"],
)
@pytest.mark.parametrize("holder", ["content", "thinking_blocks"])
async def test_only_a_signed_block_of_a_reply_is_sent_as_it_came(monkeypatch, holder, role, signature):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")
    block = {"type": "thinking", "thinking": "Ana Silva", "signature": signature}

    sent = await proxy.hide({"model": "m", "messages": [{"role": role, holder: [block]}]})

    assert sent["messages"][0][holder][0]["thinking"] == "[PERSON_1]"


@pytest.mark.asyncio
async def test_a_signed_thinking_block_goes_back_unchanged_and_the_tool_loop_goes_on(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/messages")
    first = await proxy.hide({**_chat("Write to Ana Silva")}, "anthropic_messages")
    thought = {"type": "thinking", "thinking": "[PERSON_1] reports to Bruno Costa in S\\u00e3o.", "signature": "c2ln" * 12}
    call = {"type": "tool_use", "id": "toolu_1", "name": "send", "input": {"to": "[PERSON_1]"}}
    answered = await proxy.restore(first, {"content": [dict(thought), call]})

    assert answered["content"][0] == thought
    assert answered["content"][1]["input"] == {"to": "Ana Silva"}
    second = await proxy.hide(
        {
            "model": "m",
            "messages": [
                {"role": "user", "content": "Write to Ana Silva"},
                {"role": "assistant", "content": copy.deepcopy(answered["content"])},
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Ana Silva"}],
                },
            ],
        },
        "anthropic_messages",
    )

    assert second["messages"][1]["content"] == [thought, {**call, "input": {"to": "[PERSON_1]"}}]
    assert second["messages"][2]["content"][0]["content"] == "[PERSON_1]"
    assert not any("Bruno Costa" in text for text in api.texts)


@pytest.mark.asyncio
async def test_named_route_types_pass_unprotected_and_the_others_stay_refused(monkeypatch):
    api = FakeOpami()
    guardrail = _register(monkeypatch, api_key="<API_KEY>", unprotected_route_types=["embeddings", "audio"])
    guardrail.async_handler = api
    proxy = Proxy(monkeypatch, guardrail, "/v1/embeddings")
    guardrail.default_on = True

    sent = await proxy.hide({"model": "m", "input": "Ana Silva"}, "aembedding")
    await proxy.hide({"model": "m", "input": "Ana Silva"}, "aspeech")

    assert sent["input"] == "Ana Silva"
    assert api.requests == []
    with pytest.raises(GuardrailRaisedException, match="does not check this route"):
        await proxy.hide({"model": "m", "query": "Ana Silva", "documents": ["Ana Silva"]}, "arerank")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    [
        "anthropic_identity_token",
        "default_headers",
        "extra_body",
        "extra_headers",
        "extra_query",
        "github_copilot_app_private_key",
        "headers",
        "oauth_client_secret",
        "openai_identity_token_file",
        "provider_specific_header",
        "proxy_server_request",
        "secret_fields",
    ],
)
async def test_a_header_secret_or_nested_extra_body_in_extra_body_is_refused(monkeypatch, name):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    data = {**_chat("hello"), "extra_body": {name: {"any": "Ana Silva"}}}

    with pytest.raises(GuardrailRaisedException, match=f"`extra_body.{name}`"):
        await proxy.hide(data)

    assert api.requests == []
    assert "Ana Silva" not in repr(data)
