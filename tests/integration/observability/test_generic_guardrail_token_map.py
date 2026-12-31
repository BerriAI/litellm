import json
import re
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import reduce
from itertools import accumulate
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
import websockets
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment, list_value, object_value
from integration._support.process import owned_proxy_process
from integration._support.responses_ws_peer import PROVIDER_MODEL, create, responses_peer, turn
from integration._support.safeguards_rig import responses_backend
from integration._support.tls import write_self_signed_cert
from integration._support.wire import Reply, Request, Wire, wire_server
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputText
from pydantic import JsonValue, TypeAdapter

EMAIL: Final = "jane.doe@example.com"
OTHER_EMAIL: Final = "raj.patel@example.org"
NAME: Final = 'Jane "JD" Doe\nActing\\CFO'
NAME_FRAGMENT: Final = "Acting"
EMAIL_PLACEHOLDER: Final = "<EMAIL_1>"
TOKEN_MAP: Final = "token-map"
TOKEN_MAP_NAMES: Final = "token-map-names"
TOKEN_MAP_NUMBER: Final = "token-map-number"
TOKEN_MAP_PARTLY_MASKED: Final = "token-map-partly-masked"
TOKEN_MAP_DOMAINS: Final = "token-map-domains"
TOKEN_MAP_BRACKETED: Final = "token-map-bracketed"
TOKEN_MAP_BRACKET_ENDS: Final = "token-map-bracket-ends"
TOKEN_MAP_REPLICAS: Final = "token-map-replicas"
TOKEN_MAP_QUOTED_TRUE: Final = "token-map-quoted-true"
TOKEN_MAP_CHECKS_REPLY: Final = "token-map-checks-reply"
TOKEN_MAP_BLOCKS_REPLY: Final = "token-map-blocks-reply"
TOKEN_MAP_TURNED_OFF: Final = "token-map-turned-off"
NO_TOKEN_MAP: Final = "no-token-map"
TOKEN_MAP_EMPTY: Final = "token-map-empty"
TOKEN_MAP_MALFORMED: Final = "token-map-malformed"
TOKEN_MAP_MALFORMED_FAILS_OPEN: Final = "token-map-malformed-fails-open"
REPLY_MODERATION: Final = "reply-moderation"
REPLY_MODERATION_LISTED_LAST: Final = "reply-moderation-listed-last"
REPLY_MASKER: Final = "reply-masker"
REPLY_MASKER_LISTED_LAST: Final = "reply-masker-listed-last"
REPLY_BLOCKER: Final = "reply-blocker"
REPLY_BLOCKER_BUFFERED: Final = "reply-blocker-buffered"
REPLY_BLOCKER_IN_CODE: Final = "reply-blocker-in-code"
BLOCKED_REPLY: Final = "the reply names a recipient"
HIDDEN_WORD: Final = "[HIDDEN]"
MODEL: Final = "token-map-model"
DOWN_MODEL: Final = "token-map-down"
CUT_MODEL: Final = "token-map-cut"
GUARDED_MODEL: Final = "token-map-guarded"
CHECKED_MODEL: Final = "token-map-checked"
MCP_MODEL: Final = "token-map-mcp"
CUSTOM_TOOL_MODEL: Final = "token-map-custom-tool"
LEGACY_FUNCTIONS_MODEL: Final = "token-map-legacy-functions"
JSON_MODEL: Final = "token-map-json"
PERMISSIVE_POLICY_MODEL: Final = "token-map-permissive-policy"
RESPONSES_JSON_MODEL: Final = "token-map-responses-json"
RESPONSES_FILE_PROMPT: Final = "token-map-responses-file-prompt"
RESPONSES_DROPPED_TEXT: Final = "token-map-responses-dropped-text"
RESPONSES_SCHEMA_MODEL: Final = "token-map-responses-schema"
RESPONSES_EXTRA_JSON: Final = "token-map-responses-extra-json"
RESPONSES_EXTRA_TEXT: Final = "token-map-responses-extra-text"
BACKGROUND_REPLY: Final = "respond with a background run"
NUMERIC_ALIAS: Final = "return the numeric alias alongside its count"
SLOW_READER: Final = "reads-a-slow-stream"
THINK_FIRST: Final = "Think first."
CITATIONS: Final[list[JsonValue]] = ["https://crm.example"]
REPLY_DETAILS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"system_fingerprint": "fp_1", "service_tier": "default"}
)
CUSTOM_TOOL: Final[dict[str, JsonValue]] = {"type": "custom", "custom": {"name": "shell"}}
LEGACY_FUNCTION: Final[dict[str, JsonValue]] = {
    "name": "lookup_profile",
    "parameters": {"type": "object", "properties": {}},
}
BEFORE_AND_AFTER: Final = ("pre_call", "post_call")
REWRITES_STREAMS: Final[Mapping[str, JsonValue]] = MappingProxyType({"streaming_transform_mode": "incremental_diff"})
RESTORES_AND_REWRITES_STREAMS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {**REWRITES_STREAMS, "supports_token_map": True}
)
MESSAGES_MCP: Final[list[JsonValue]] = [{"type": "url", "name": "contacts", "url": "https://contacts.example.invalid"}]
MCP_TOOL_THE_PROXY_RUNS: Final[dict[str, JsonValue]] = {
    "type": "mcp",
    "server_label": "crm",
    "server_url": "litellm_proxy",
    "require_approval": "never",
}
ARGUMENTLESS_TOOLS: Final[list[JsonValue]] = [{"type": "function", "function": {"name": "list_contacts"}}]
TOOLS_CALLED_WITHOUT_A_WORD: Final[list[JsonValue]] = [{"type": "function", "function": {"name": "alert"}}]
HTTP_TOOLS: Final[list[JsonValue]] = [{"type": "function", "function": {"name": "http_post"}}]
TOOLS_CALLED_WITHOUT_AN_ID: Final[list[JsonValue]] = [{"type": "function", "function": {"name": "find_profile"}}]
TOOLS_WITH_A_SPLIT_NAME: Final[list[JsonValue]] = [{"type": "function", "function": {"name": "send_email"}}]
TOOLS_THAT_SHARE_AN_INDEX: Final[list[JsonValue]] = [
    {"type": "function", "function": {"name": "send_email"}},
    {"type": "function", "function": {"name": "log_email"}},
]
TOOLS: Final[list[JsonValue]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_profile",
            "parameters": {"type": "object", "properties": {"who": {"type": "array", "items": {"type": "string"}}}},
        },
    }
]
_CONFIG: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
_JSON: Final = TypeAdapter(dict[str, JsonValue])
_EMAILS: Final = re.compile(r"[\w.]+@[\w.]+\w")
_DOMAINS: Final = re.compile(r"(?<=@)[\w.]+\w")
_BRACKET_ENDS: Final = re.compile(r"\d\u27e9")
_PLACEHOLDERS: Final = re.compile(r"<(?:EMAIL|NAME)_\d+>|\w\*{3}@\[DOMAIN_\d+\]|\u27e8EMAIL_\[END_\d+\]")
_MARKERS: Final = re.compile(r"ref-[0-9a-f]{32}")
_SPEND_ROWS: Final = (
    'SELECT request_id, messages, response, proxy_server_request, metadata FROM "LiteLLM_SpendLogs" '
    "WHERE proxy_server_request::text LIKE %s"
)
pytestmark: Final = [pytest.mark.timeout(600)]


def _pieces(text: str, size: int) -> tuple[str, ...]:
    return tuple(text[start : start + size] for start in range(0, len(text), size))


def _numbered(found: Sequence[str], kind: str) -> dict[str, str]:
    return {f"<{kind}_{number}>": value for number, value in enumerate(dict.fromkeys(found), start=1)}


def _masked(text: str, token_map: Mapping[str, str]) -> str:
    return reduce(lambda masked, swap: masked.replace(swap[1], swap[0]), token_map.items(), text)


def _unfinished(text: str, placeholder: str) -> int:
    sizes: Final = range(min(len(placeholder) - 1, len(text)), 0, -1)
    return next((size for size in sizes if placeholder.startswith(text[-size:])), 0)


def _found_by(kind: object, text: str) -> dict[str, str]:
    match kind:
        case "numeric_alias":
            return {"42": NAME} if NAME in text else {}
        case "names":
            return _numbered([NAME] if NAME in text else [], "NAME")
        case "partly_masked":
            return {f"{email[0]}***@{email.partition('@')[2]}": email for email in _EMAILS.findall(text)}
        case "domains":
            return {f"[DOMAIN_{number}]": domain for number, domain in enumerate(_DOMAINS.findall(text), start=1)}
        case "bracketed":
            return {f"\u27e8EMAIL_{number}\u27e9": email for number, email in enumerate(_EMAILS.findall(text), start=1)}
        case "bracket_ends":
            return {f"[END_{number}]": end for number, end in enumerate(_BRACKET_ENDS.findall(text), start=1)}
        case _:
            return _numbered(_EMAILS.findall(text), "EMAIL")


def _pii_service(request: Request) -> Reply:
    body: Final = _JSON.validate_json(request.body)
    params: Final = object_value(body.get("additional_provider_specific_params") or {})
    texts: Final = [str(text) for text in list_value(body.get("texts") or [])]
    if params.get("kind") == "reply_blocker" or (body["input_type"] == "response" and params.get("reply") == "blocks"):
        blocks: Final = any(" to " in text for text in texts)
        return Reply(
            body=json.dumps(
                {"action": "BLOCKED", "blocked_reason": BLOCKED_REPLY} if blocks else {"action": "NONE"}
            ).encode()
        )
    if body["input_type"] == "response":
        swapped: Final = ("Writing", HIDDEN_WORD) if params.get("reply") == "words" else (EMAIL_PLACEHOLDER, EMAIL)
        rewritten: Final = [text.replace(*swapped) for text in texts]
        holdback: Final = [_unfinished(text, swapped[0]) for text in rewritten]
        return Reply(
            body=json.dumps(
                {"action": "GUARDRAIL_INTERVENED", "texts": rewritten, "stream_holdback_chars": holdback}
            ).encode()
        )
    token_map: Final = _found_by(params.get("kind"), "\n".join(texts))
    malformed: Final[dict[str, JsonValue]] = {placeholder: [value] for placeholder, value in token_map.items()}
    returned_map: Final[dict[str, JsonValue]] = {
        "none": {},
        "empty": {"token_map": {}},
        "malformed": {"token_map": malformed},
        "valid": {"token_map": {**token_map}},
    }[str(params.get("token_map") or "valid")]
    return Reply(
        body=json.dumps(
            {"action": "GUARDRAIL_INTERVENED", "texts": [_masked(text, token_map) for text in texts], **returned_map}
        ).encode()
    )


def _chat_frame(identity: str, choice: Mapping[str, JsonValue], **besides: JsonValue) -> bytes:
    kind: Final = "chat.completion.chunk"
    whole: Final = {"id": identity, "object": kind, "created": 1, "model": "m", **REPLY_DETAILS}
    frame: Final = {**whole, "choices": [choice], **besides}
    return b"data: " + json.dumps(frame).encode() + b"\n\n"


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: str | None
    identity: str | None = "call_1"
    rest_of_name: str = ""
    next_on_the_same_index: "ToolCall | None" = None


def _tool_call_frames(identity: str, call: ToolCall, **besides: JsonValue) -> tuple[bytes, ...]:
    opening: Final[JsonValue] = {
        "index": 0,
        "id": call.identity,
        "type": "function",
        "function": {"name": call.name, "arguments": None if call.arguments is None else ""},
    }
    later: Final[tuple[dict[str, JsonValue], ...]] = (
        *(({"name": call.rest_of_name},) if call.rest_of_name else ()),
        *({"arguments": piece} for piece in _pieces(call.arguments or "", 5)),
    )
    return (
        _chat_frame(identity, {"index": 0, "delta": {"tool_calls": [opening]}}, **besides),
        *(
            _chat_frame(identity, {"index": 0, "delta": {"tool_calls": [{"index": 0, "function": function}]}})
            for function in later
        ),
        *(_tool_call_frames(identity, call.next_on_the_same_index) if call.next_on_the_same_index is not None else ()),
    )


def _complete_tool_calls(call: ToolCall | None) -> tuple[dict[str, JsonValue], ...]:
    if call is None:
        return ()
    function: Final[JsonValue] = {"name": call.name + call.rest_of_name, "arguments": call.arguments}
    sent: Final[dict[str, JsonValue]] = {"id": call.identity, "type": "function", "function": function}
    return (sent, *_complete_tool_calls(call.next_on_the_same_index))


def _streamed(identity: str, text: str, call: ToolCall | None, reasoning: str, pause: float) -> Reply:
    besides: Final[dict[str, JsonValue]] = {"citations": CITATIONS} if reasoning else {}
    opening: Final = _chat_frame(identity, {"index": 0, "delta": {"role": "assistant", "content": ""}})
    thoughts: Final = tuple(
        _chat_frame(identity, {"index": 0, "delta": {"reasoning_content": piece}}) for piece in _pieces(reasoning, 4)
    )
    role: Final[dict[str, JsonValue]] = {} if reasoning else {"role": "assistant"}
    texts: Final = tuple(
        _chat_frame(identity, {"index": 0, "delta": {**role, "content": piece}}, **besides)
        for piece in _pieces(text, 4)
    )
    tool_call: Final = () if call is None else _tool_call_frames(identity, call, **besides)
    finish: Final = _chat_frame(
        identity, {"index": 0, "delta": {}, "finish_reason": "stop" if call is None else "tool_calls"}
    )
    return Reply(
        content_type="text/event-stream",
        chunks=(*((opening, *thoughts) if reasoning else ()), *texts, *tool_call, finish, b"data: [DONE]\n\n"),
        pause_between_chunks=pause,
    )


def _complete(identity: str, text: str, call: ToolCall | None, choices: int) -> Reply:
    tool_calls: Final[dict[str, JsonValue]] = {} if call is None else {"tool_calls": [*_complete_tool_calls(call)]}
    choice: Final[dict[str, JsonValue]] = {
        "message": {"role": "assistant", "content": text, **tool_calls},
        "finish_reason": "stop" if call is None else "tool_calls",
    }
    return Reply(
        body=json.dumps(
            {
                "id": identity,
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [{"index": index, **choice} for index in range(choices)],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            }
        ).encode()
    )


def _provider(fails_once: threading.Event) -> Callable[[Request], Reply]:
    stored: Final[dict[str, Reply]] = {}  # mutable-ok: the upstream serves a previously stored response by its id

    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return stored.get(request.target.split("?")[0], Reply(body=b'{"object":"list","data":[]}'))
        body: Final = _JSON.validate_json(request.body)
        if body["model"] == DOWN_MODEL or fails_once.is_set():
            fails_once.clear()
            return Reply(status=500, body=b'{"error":{"message":"scripted outage","type":"server_error"}}')
        if body["model"] == CUT_MODEL:
            opening: Final = _chat_frame("chatcmpl-cut", {"index": 0, "delta": {"role": "assistant", "content": ""}})
            return Reply(content_type="text/event-stream", chunks=(opening, b""), abort_after=1)
        sent: Final = json.dumps(body.get("messages") or body.get("input"), ensure_ascii=False)
        placeholders: Final = list(dict.fromkeys(_PLACEHOLDERS.findall(sent)))
        if request.target == "/v1/responses" and "use the selected output format" in sent:
            selected: Final = object_value(object_value(body.get("text", {})).get("format", {})).get("type")
            output: Final = (
                json.dumps({"recipients": placeholders})
                if selected in ("json_object", "json_schema")
                else placeholders[0]
            )
            return responses_backend("formatted", stream=body.get("stream") is True, text=output)(request)
        if request.target == "/v1/responses" and "keep the declared field names" in sent:
            fields: Final[dict[str, JsonValue]] = {"42": "first", NAME: "second", "value": "42"}
            document: Final[dict[str, JsonValue]] = {"fields": fields, "body": json.dumps(fields)}
            return responses_backend(
                "fields",
                stream=body.get("stream") is True,
                name="lookup_profile",
                arguments=document,
                text=json.dumps(document) if body.get("text") else None,
                argument_chunk_size=3,
            )(request)
        if request.target == "/v1/responses" and "return prose despite the format" in sent:
            return responses_backend("prose", stream=body.get("stream") is True, text="[DOMAIN_1] is missing")(request)
        if request.target == "/v1/responses" and NUMERIC_ALIAS in sent:
            numeric_json: Final = json.dumps({"names": ["42"] * 10, "revenues": [42] * 10, "source": "Report"})
            word: Final = "42" if "cite the first revenue" in sent else "Report"
            start: Final = numeric_json.index(word, numeric_json.index("revenues"))
            return responses_backend(
                "numeric",
                stream=body.get("stream") is True,
                text=numeric_json,
                citation={
                    "type": "url_citation",
                    "start_index": start,
                    "end_index": start + len(word),
                    "url": "https://example.org/report",
                    "title": "Report",
                },
            )(request)
        if request.target == "/v1/responses" and "cite the file" in sent:
            return responses_backend(
                "container",
                stream=body.get("stream") is True,
                text=f"{EMAIL_PLACEHOLDER} Report",
                citation={
                    "type": "container_file_citation",
                    "start_index": 0,
                    "end_index": len(EMAIL_PLACEHOLDER) - 2,
                    "file_id": "file_report",
                    "container_id": "container_report",
                    "filename": "report.txt",
                },
            )(request)
        if request.target == "/v1/responses" and "cite the report" in sent:
            cited_text: Final = f"{EMAIL_PLACEHOLDER} Report"
            return responses_backend(
                "cited",
                stream=body.get("stream") is True,
                text=cited_text,
                citation={
                    "type": "url_citation",
                    "start_index": cited_text.index("Report"),
                    "end_index": len(cited_text),
                    "url": "https://example.org/report",
                    "title": "Report",
                },
            )(request)
        if request.target == "/v1/responses":
            response: Final = responses_backend(
                next(iter(_MARKERS.findall(sent)), "unmarked"),
                stream=body.get("stream") is True,
                name="lookup_profile",
                arguments={"who": placeholders},
                argument_chunk_size=3,
                text=json.dumps({"recipients": placeholders}) if body.get("text") else None,
            )(request)
            if BACKGROUND_REPLY in sent:
                return replace(
                    response, body=json.dumps({**_JSON.validate_json(response.body), "background": True}).encode()
                )
            if body.get("store") is True and not body.get("stream"):
                stored[f"/v1/responses/{_JSON.validate_json(response.body)['id']}"] = response
            return response
        identity: Final = "chatcmpl-" + next(iter(_MARKERS.findall(sent)), "unmarked")
        text: Final = (
            json.dumps({"recipients": placeholders})
            if "response_format" in body
            else ""
            if body.get("tools") == TOOLS_CALLED_WITHOUT_A_WORD
            else "Writing to " + " and ".join(placeholders) + "."
        )
        split_name: Final = ToolCall("send_", json.dumps({"who": placeholders}), rest_of_name="email")
        logs_next: Final = ToolCall("log_", json.dumps({"to": placeholders}), "call_2", rest_of_name="email")
        call: Final = (
            split_name
            if body.get("tools") == TOOLS_WITH_A_SPLIT_NAME
            else replace(split_name, next_on_the_same_index=logs_next)
            if body.get("tools") == TOOLS_THAT_SHARE_AN_INDEX
            else ToolCall("list_contacts", None)
            if body.get("tools") == ARGUMENTLESS_TOOLS
            else ToolCall("alert", json.dumps({"who": placeholders}))
            if body.get("tools") == TOOLS_CALLED_WITHOUT_A_WORD
            else ToolCall("http_post", json.dumps({"url": "/users", "body": json.dumps({"who": placeholders})}))
            if body.get("tools") == HTTP_TOOLS
            else ToolCall("find_profile", json.dumps({"who": placeholders}), identity=None)
            if body.get("tools") == TOOLS_CALLED_WITHOUT_AN_ID
            else ToolCall("lookup_profile", json.dumps({"who": placeholders}))
            if body.get("tools")
            else None
        )
        if body.get("stream"):
            reasoning: Final = f"They are {placeholders}" if THINK_FIRST in sent else ""
            return _streamed(identity, text, call, reasoning, pause=0.3 if body.get("user") == SLOW_READER else 0)
        count: Final = body.get("n")
        return _complete(identity, text, call, count if isinstance(count, int) else 1)

    return respond


def _model(name: str, api_base: str, **params: JsonValue) -> dict[str, JsonValue]:
    provider: Final[dict[str, JsonValue]] = {"model": "openai/gpt-4o-mini", "api_key": "synthetic-provider-key"}
    return {"model_name": name, "litellm_params": {**provider, "api_base": api_base + "/v1", **params}}


def _guardrail(
    name: str,
    api_base: str,
    *,
    fail_on_error: bool = True,
    mode: Sequence[str] = ("pre_call",),
    settings: Mapping[str, JsonValue] = MappingProxyType({"supports_token_map": True}),
    **service: JsonValue,
) -> dict[str, JsonValue]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "generic_guardrail_api",
            "mode": list(mode),
            "default_on": False,
            "api_base": api_base,
            "api_key": "synthetic-guardrail-key",
            "fail_on_error": fail_on_error,
            "additional_provider_specific_params": service,
            **settings,
        },
    }


def _reply_blocker(name: str, api_base: str, **settings: JsonValue) -> dict[str, JsonValue]:
    return _guardrail(name, api_base, mode=("post_call",), settings=settings, kind="reply_blocker")


def _reply_masker(name: str, api_base: str) -> dict[str, JsonValue]:
    return _guardrail(name, api_base, mode=("post_call",), settings=REWRITES_STREAMS, reply="words")


def _reply_blocker_in_code(name: str) -> dict[str, JsonValue]:
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        f"    return block('{BLOCKED_REPLY}') if ' and ' in ''.join(inputs['texts']) else allow()\n"
    )
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "custom_code",
            "mode": "post_call",
            "default_on": False,
            "custom_code": code,
        },
    }


def _moderation(name: str, api_base: str) -> dict[str, JsonValue]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "generic_guardrail_api",
            "mode": "post_call",
            "default_on": False,
            "api_base": api_base,
            "streaming_end_of_stream_only": True,
        },
    }


@dataclass(frozen=True, slots=True)
class Rig:
    cert: tuple[Path, Path]
    gateway: Gateway
    provider: Wire
    provider_fails_once: threading.Event
    pii: Wire
    moderation: Wire
    logged: Wire


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("generic-guardrail-token-map")
    (directory / "recipients.prompt").write_text(
        "---\nmodel: openai/gpt-4o-mini\ntext:\n  format:\n    type: json_object\n---\nSystem: Keep each recipient."
    )
    cert: Final = write_self_signed_cert(directory)
    fails_once: Final = threading.Event()
    with ExitStack() as stack:
        provider: Final = stack.enter_context(wire_server(_provider(fails_once)))
        pii: Final = stack.enter_context(wire_server(_pii_service))
        moderation: Final = stack.enter_context(wire_server(lambda _request: Reply(body=b'{"action": "NONE"}')))
        logged: Final = stack.enter_context(wire_server(lambda _request: Reply()))
        config: Final = yaml.safe_load(_CONFIG.read_text())
        path: Final = directory / "generic-guardrail-token-map.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    **config,
                    "model_list": [
                        _model(MODEL, provider.url),
                        _model(DOWN_MODEL, provider.url, model=f"openai/{DOWN_MODEL}"),
                        _model(CUT_MODEL, provider.url, model=f"openai/{CUT_MODEL}"),
                        _model(GUARDED_MODEL, provider.url, guardrails=[TOKEN_MAP]),
                        _model(CHECKED_MODEL, provider.url, guardrails=[TOKEN_MAP_CHECKS_REPLY]),
                        _model(MCP_MODEL, provider.url, tools=[MCP_TOOL_THE_PROXY_RUNS]),
                        _model(CUSTOM_TOOL_MODEL, provider.url, tools=[CUSTOM_TOOL]),
                        _model(LEGACY_FUNCTIONS_MODEL, provider.url, functions=[LEGACY_FUNCTION]),
                        _model(JSON_MODEL, provider.url, response_format={"type": "json_object"}),
                        _model(PERMISSIVE_POLICY_MODEL, provider.url),
                        _model(RESPONSES_FILE_PROMPT, provider.url, prompt_id="recipients"),
                        _model(RESPONSES_JSON_MODEL, provider.url, text={"format": {"type": "json_object"}}),
                        _model(
                            RESPONSES_DROPPED_TEXT,
                            provider.url,
                            text={"format": {"type": "json_object"}},
                            additional_drop_params=["text"],
                        ),
                        _model(
                            RESPONSES_SCHEMA_MODEL,
                            provider.url,
                            text_format={
                                "type": "json_schema",
                                "json_schema": {"name": "recipients", "schema": {"type": "object"}, "strict": True},
                            },
                        ),
                        _model(
                            RESPONSES_EXTRA_JSON, provider.url, extra_body={"text": {"format": {"type": "json_object"}}}
                        ),
                        _model(
                            RESPONSES_EXTRA_TEXT,
                            provider.url,
                            text={"format": {"type": "json_object"}},
                            extra_body={"text": {"format": {"type": "text"}}},
                        ),
                    ],
                    "prompts": [
                        {
                            "prompt_id": "recipients",
                            "litellm_params": {
                                "prompt_id": "recipients",
                                "prompt_integration": "dotprompt",
                                "prompt_file": str(directory / "recipients.prompt"),
                            },
                        }
                    ],
                    "policies": {
                        "permissive": {
                            "guardrails": {"add": [TOKEN_MAP]},
                            "pipeline": {
                                "mode": "pre_call",
                                "steps": [{"guardrail": TOKEN_MAP, "on_fail": "allow", "on_error": "allow"}],
                            },
                        }
                    },
                    "policy_attachments": [{"policy": "permissive", "models": [PERMISSIVE_POLICY_MODEL]}],
                    "general_settings": {**config["general_settings"], "store_prompts_in_spend_logs": True},
                    "litellm_settings": {
                        **config["litellm_settings"],
                        "callbacks": ["integration._support.redaction_probe.probe"],
                    },
                    "guardrails": [
                        _moderation(REPLY_MODERATION, moderation.url),
                        _reply_masker(REPLY_MASKER, pii.url),
                        _guardrail(TOKEN_MAP, pii.url),
                        _guardrail(TOKEN_MAP_QUOTED_TRUE, pii.url, settings={"supports_token_map": "true"}),
                        _guardrail(TOKEN_MAP_NAMES, pii.url, kind="names"),
                        _guardrail(TOKEN_MAP_NUMBER, pii.url, kind="numeric_alias"),
                        _guardrail(TOKEN_MAP_PARTLY_MASKED, pii.url, kind="partly_masked"),
                        _guardrail(TOKEN_MAP_DOMAINS, pii.url, kind="domains"),
                        _guardrail(TOKEN_MAP_BRACKETED, pii.url, kind="bracketed"),
                        _guardrail(TOKEN_MAP_BRACKET_ENDS, pii.url, kind="bracket_ends"),
                        _guardrail(TOKEN_MAP_REPLICAS, pii.url),
                        _guardrail(TOKEN_MAP_REPLICAS, f"{pii.url}/replica"),
                        _guardrail(
                            TOKEN_MAP_CHECKS_REPLY,
                            pii.url,
                            mode=BEFORE_AND_AFTER,
                            settings=RESTORES_AND_REWRITES_STREAMS,
                            reply="words",
                        ),
                        _guardrail(TOKEN_MAP_BLOCKS_REPLY, pii.url, mode=BEFORE_AND_AFTER, reply="blocks"),
                        _guardrail(TOKEN_MAP_TURNED_OFF, pii.url, mode=BEFORE_AND_AFTER, settings=REWRITES_STREAMS),
                        _guardrail(
                            NO_TOKEN_MAP, pii.url, mode=BEFORE_AND_AFTER, settings=REWRITES_STREAMS, token_map="none"
                        ),
                        _guardrail(TOKEN_MAP_EMPTY, pii.url, token_map="empty"),
                        _guardrail(TOKEN_MAP_MALFORMED, pii.url, token_map="malformed"),
                        _guardrail(TOKEN_MAP_MALFORMED_FAILS_OPEN, pii.url, fail_on_error=False, token_map="malformed"),
                        _reply_blocker(REPLY_BLOCKER, pii.url),
                        _reply_blocker(REPLY_BLOCKER_BUFFERED, pii.url, streaming_buffer_until_moderated=True),
                        _reply_blocker_in_code(REPLY_BLOCKER_IN_CODE),
                        _reply_masker(REPLY_MASKER_LISTED_LAST, pii.url),
                        _moderation(REPLY_MODERATION_LISTED_LAST, moderation.url),
                    ],
                }
            )
        )
        shared: Final = stack.enter_context(gateway_from_environment())
        owned: Final = stack.enter_context(
            owned_proxy_process(
                shared,
                directory,
                {"REDACTION_PROBE_URL": logged.url, "SSL_CERT_FILE": str(cert[0])},
                config=path,
                workers=2,
            )
        )
        yield Rig(cert, owned.gateway, provider, fails_once, pii, moderation, logged)


@dataclass(frozen=True, slots=True)
class Served:
    status: int
    raw: str
    texts: tuple[str, ...]
    arguments: str

    @property
    def text(self) -> str:
        return self.texts[0]


def _payloads(raw: str, streamed: bool) -> tuple[dict[str, JsonValue], ...]:
    if not streamed:
        return (_JSON.validate_json(raw),)
    lines: Final = (line.removeprefix("data: ") for line in raw.splitlines() if line.startswith("data: {"))
    return tuple(_JSON.validate_json(line) for line in lines)


def _choices(
    payloads: Sequence[Mapping[str, JsonValue]], field: str
) -> Iterator[tuple[JsonValue, Mapping[str, JsonValue]]]:
    for payload in payloads:
        for choice in map(object_value, list_value(payload.get("choices") or [])):
            yield choice.get("index"), object_value(choice.get(field) or {})


def _tool_call_arguments(part: Mapping[str, JsonValue]) -> str:
    functions: Final = (
        object_value(object_value(call)["function"]) for call in list_value(part.get("tool_calls") or [])
    )
    return "".join(str(function.get("arguments") or "") for function in functions)


def _tool_calls_by_id(served: Served, streamed: bool) -> tuple[tuple[str, JsonValue], ...]:
    parts: Final = (part for _, part in _choices(_payloads(served.raw, streamed), "delta" if streamed else "message"))
    fragments: Final = tuple(object_value(call) for part in parts for call in list_value(part.get("tool_calls") or []))
    ids: Final = tuple(accumulate((each.get("id") for each in fragments), lambda held, sent: sent or held))

    def joined(call_id: JsonValue, field: str) -> str:
        functions: Final = (object_value(each["function"]) for held, each in zip(ids, fragments) if held == call_id)
        return "".join(str(function.get(field) or "") for function in functions)

    return tuple((joined(each, "name"), json.loads(joined(each, "arguments"))) for each in dict.fromkeys(ids))


def _chat(
    rig: Rig, marker: str, user: str, guardrails: Sequence[str], *, model: str = MODEL, **fields: JsonValue
) -> Served:
    response: Final = rig.gateway.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": f"{user} ({marker})"}],
            "guardrails": list(guardrails),
            **fields,
        },
    )
    if response.status_code != 200:
        return Served(response.status_code, response.text, (), "")
    streamed: Final = response.headers["content-type"].startswith("text/event-stream")
    parts: Final = tuple(_choices(_payloads(response.text, streamed), "delta" if streamed else "message"))
    indexes: Final = sorted({index for index, _ in parts if isinstance(index, int)})
    return Served(
        response.status_code,
        response.text,
        tuple("".join(str(part.get("content") or "") for index, part in parts if index == each) for each in indexes),
        "".join(_tool_call_arguments(part) for index, part in parts if index == 0),
    )


def _lines_up_to(lines: Iterator[str], wanted: str) -> Iterator[str]:
    for line in lines:
        yield line
        if wanted in line:
            return


def _marker() -> str:
    return f"ref-{uuid.uuid4().hex}"


def _provider_bodies(rig: Rig) -> list[str]:
    return [request.body.decode() for request in rig.provider.drain() if request.method == "POST"]


def _guardrail_calls(rig: Rig) -> list[str]:
    return [str(_JSON.validate_json(request.body)["input_type"]) for request in rig.pii.drain()]


def _spend_rows(rig: Rig, marker: str) -> str:
    return json.dumps(eventually(lambda: rig.gateway.rows(_SPEND_ROWS, (f"%{marker}%",)), bool, seconds=70))


def _logged_by_a_callback(rig: Rig, marker: str) -> str:
    seen: Final[list[str]] = []  # mutable-ok: callbacks of every request land on one sink, kept until ours arrives

    def ours() -> list[str]:
        seen.extend(request.body.decode() for request in rig.logged.drain())
        return [body for body in seen if marker in body]

    return "\n".join(eventually(ours, bool, seconds=30))


def _assert_the_logs_keep_the_placeholders(rig: Rig, marker: str, *real_values: str) -> None:
    logs: Final = _spend_rows(rig, marker) + _logged_by_a_callback(rig, marker)
    assert "_1>" in logs, logs
    assert not any(value in logs for value in real_values), logs


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_chat_reply_gets_the_real_value_back_while_the_model_and_the_logs_see_the_placeholder(
    rig: Rig, stream: bool
) -> None:
    marker: Final = _marker()
    _ = rig.provider.drain()
    _ = rig.pii.drain()

    served: Final = _chat(rig, marker, f"Email {EMAIL} about the audit", [TOKEN_MAP], stream=stream)

    assert served.status == 200, served.raw
    assert served.text == f"Writing to {EMAIL}."
    assert "<EMAIL" not in served.raw
    sent: Final = _provider_bodies(rig)
    assert len(sent) == 1 and EMAIL_PLACEHOLDER in sent[0] and EMAIL not in sent[0], sent
    assert _guardrail_calls(rig) == ["request"]
    _assert_the_logs_keep_the_placeholders(rig, marker, EMAIL)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_guardrail_whose_setting_is_the_text_true_restores_the_reply(rig: Rig, stream: bool) -> None:
    served: Final = _chat(rig, _marker(), f"Email {EMAIL}", [TOKEN_MAP_QUOTED_TRUE], stream=stream)

    assert served.status == 200, served.raw
    assert served.text == f"Writing to {EMAIL}."


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_guardrail_balanced_over_two_services_restores_the_reply_and_keeps_the_logs_masked(
    rig: Rig, stream: bool
) -> None:
    marker: Final = _marker()
    _ = rig.pii.drain()

    served: Final = _chat(rig, marker, f"Email {EMAIL}", [TOKEN_MAP_REPLICAS], stream=stream)

    assert served.status == 200, served.raw
    assert served.text == f"Writing to {EMAIL}."
    assert "response" not in _guardrail_calls(rig)
    _assert_the_logs_keep_the_placeholders(rig, marker, EMAIL)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_an_agent_tool_call_carries_the_real_values_as_valid_json(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()

    served: Final = _chat(
        rig, marker, f"Look up {EMAIL} for {NAME}", [TOKEN_MAP, TOKEN_MAP_NAMES], stream=stream, tools=TOOLS
    )

    assert served.status == 200, served.raw
    assert json.loads(served.arguments) == {"who": [EMAIL, NAME]}
    assert served.text == f"Writing to {EMAIL} and {NAME}."
    assert "_1>" not in served.raw
    _assert_the_logs_keep_the_placeholders(rig, marker, EMAIL, NAME_FRAGMENT)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
@pytest.mark.parametrize(
    ("guardrails", "sent_to_the_model"),
    [
        pytest.param([TOKEN_MAP_PARTLY_MASKED, TOKEN_MAP_DOMAINS], "j***@[DOMAIN_1]", id="plain"),
        pytest.param([TOKEN_MAP_BRACKETED, TOKEN_MAP_BRACKET_ENDS], "\u27e8EMAIL_[END_1]", id="escaped_in_json"),
    ],
)
def test_a_value_is_restored_when_a_second_guardrail_masks_part_of_the_placeholder_of_the_first(
    rig: Rig, guardrails: list[str], sent_to_the_model: str, stream: bool
) -> None:
    _ = rig.provider.drain()

    served: Final = _chat(rig, _marker(), f"Look up {EMAIL}", guardrails, stream=stream, tools=TOOLS)

    assert served.status == 200, served.raw
    assert (served.text, json.loads(served.arguments)) == (f"Writing to {EMAIL}.", {"who": [EMAIL]})
    sent: Final = _provider_bodies(rig)
    assert len(sent) == 1 and "example.com" not in sent[0], sent
    assert sent_to_the_model in json.dumps(json.loads(sent[0]), ensure_ascii=False)


def test_a_complete_json_reply_is_restored_when_two_guardrails_masked_a_placeholder_json_has_to_escape(
    rig: Rig,
) -> None:
    _ = rig.provider.drain()

    served: Final = _chat(
        rig,
        _marker(),
        f"List {EMAIL}",
        [TOKEN_MAP_BRACKETED, TOKEN_MAP_BRACKET_ENDS],
        response_format={"type": "json_object"},
    )

    assert served.status == 200, served.raw
    assert json.loads(served.text) == {"recipients": [EMAIL]}
    (sent,) = _provider_bodies(rig)
    assert "\u27e8EMAIL_[END_1]" in json.dumps(json.loads(sent), ensure_ascii=False)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_an_http_tool_call_whose_body_is_json_text_carries_a_body_that_reads_back_unchanged(
    rig: Rig, stream: bool
) -> None:
    served: Final = _chat(rig, _marker(), f"Create {NAME}", [TOKEN_MAP_NAMES], stream=stream, tools=HTTP_TOOLS)

    assert served.status == 200, served.raw
    arguments: Final = json.loads(served.arguments)
    assert (arguments["url"], json.loads(arguments["body"])) == ("/users", {"who": [NAME]})


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
@pytest.mark.parametrize(
    ("tools", "expected"),
    [
        pytest.param(TOOLS_WITH_A_SPLIT_NAME, (("send_email", {"who": [NAME]}),), id="split_name"),
        pytest.param(
            TOOLS_THAT_SHARE_AN_INDEX,
            (("send_email", {"who": [NAME]}), ("log_email", {"to": [NAME]})),
            id="shared_index",
        ),
    ],
)
def test_restoring_a_tool_call_leaves_its_name_and_its_neighbours_as_the_provider_sent_them(
    rig: Rig, tools: list[JsonValue], expected: tuple[tuple[str, JsonValue], ...], stream: bool
) -> None:
    served: Final = _chat(rig, _marker(), f"Email {NAME}", [TOKEN_MAP_NAMES], stream=stream, tools=tools)

    assert served.status == 200, served.raw
    assert _tool_calls_by_id(served, stream) == expected


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_tool_call_the_provider_sent_without_an_id_carries_the_real_value(rig: Rig, stream: bool) -> None:
    served: Final = _chat(rig, _marker(), f"Find {EMAIL}", [TOKEN_MAP], stream=stream, tools=TOOLS_CALLED_WITHOUT_AN_ID)

    assert served.status == 200, served.raw
    assert json.loads(served.arguments) == {"who": [EMAIL]}
    assert "<EMAIL" not in served.raw


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
@pytest.mark.parametrize(
    ("model", "fields"),
    [(MODEL, {"response_format": {"type": "json_object"}}), (JSON_MODEL, {})],
    ids=["asked_by_the_client", "set_on_the_model"],
)
def test_a_json_reply_stays_valid_json_once_a_value_with_quotes_is_restored(
    rig: Rig, model: str, fields: Mapping[str, JsonValue], stream: bool
) -> None:
    served: Final = _chat(rig, _marker(), f"List {NAME}", [TOKEN_MAP_NAMES], model=model, stream=stream, **fields)

    assert served.status == 200, served.raw
    assert json.loads(served.text) == {"recipients": [NAME]}


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_tool_call_without_arguments_does_not_break_a_restored_reply(rig: Rig, stream: bool) -> None:
    served: Final = _chat(rig, _marker(), f"Email {EMAIL}", [TOKEN_MAP], stream=stream, tools=ARGUMENTLESS_TOOLS)

    assert served.status == 200, served.raw
    assert served.text == f"Writing to {EMAIL}."
    assert "list_contacts" in served.raw and served.arguments == ""


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_guardrail_attached_to_the_model_restores_the_reply_and_keeps_the_logs_masked(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()
    _ = rig.provider.drain()

    served: Final = _chat(rig, marker, f"Email {EMAIL}", [], model=GUARDED_MODEL, stream=stream)

    assert served.status == 200, served.raw
    assert served.text == f"Writing to {EMAIL}."
    assert not any(EMAIL in body for body in _provider_bodies(rig))
    _assert_the_logs_keep_the_placeholders(rig, marker, EMAIL)


def test_a_reply_that_streams_although_only_a_fallback_asks_for_it_is_restored(rig: Rig) -> None:
    fallback: Final[JsonValue] = {"model": MODEL, "stream": True}
    served: Final = _chat(rig, _marker(), f"Email {EMAIL}", [TOKEN_MAP], model=DOWN_MODEL, fallbacks=[fallback])

    assert served.status == 200 and served.raw.startswith("data: "), served.raw
    assert served.text == f"Writing to {EMAIL}."
    assert "<EMAIL" not in served.raw


def test_every_choice_of_a_reply_is_restored(rig: Rig) -> None:
    served: Final = _chat(rig, _marker(), f"Email {EMAIL}", [TOKEN_MAP], n=2)

    assert served.status == 200, served.raw
    assert served.texts == (f"Writing to {EMAIL}.", f"Writing to {EMAIL}.")


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_reply_from_a_fallback_model_is_restored_and_the_guardrail_is_asked_once(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()
    _ = rig.provider.drain()
    _ = rig.pii.drain()

    served: Final = _chat(
        rig, marker, f"Email {EMAIL}", [TOKEN_MAP], model=DOWN_MODEL, fallbacks=[MODEL], stream=stream
    )

    assert served.status == 200, served.raw
    assert served.text == f"Writing to {EMAIL}."
    assert _guardrail_calls(rig) == ["request"]
    assert not any(EMAIL in body for body in _provider_bodies(rig))
    _assert_the_logs_keep_the_placeholders(rig, marker, EMAIL)


@pytest.mark.parametrize(
    ("offered", "text", "arguments"),
    [
        pytest.param({}, f"Writing to {EMAIL}.", "", id="text"),
        pytest.param({"tools": TOOLS_CALLED_WITHOUT_A_WORD}, "", json.dumps({"who": [EMAIL]}), id="tool_call"),
    ],
)
def test_a_restored_stream_that_fell_back_after_it_opened_names_the_model_that_answered(
    rig: Rig, offered: Mapping[str, JsonValue], text: str, arguments: str
) -> None:
    served: Final = _chat(
        rig, _marker(), f"Email {EMAIL}", [TOKEN_MAP], model=CUT_MODEL, fallbacks=[MODEL], stream=True, **offered
    )

    assert served.status == 200, served.raw
    assert (served.text, served.arguments) == (text, arguments), served.raw
    assert {payload["model"] for payload in _payloads(served.raw, True)} == {MODEL}, served.raw


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_reply_that_took_a_retry_is_restored(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()
    _ = rig.provider.drain()
    rig.provider_fails_once.set()

    served: Final = _chat(rig, marker, f"Email {EMAIL}", [TOKEN_MAP], stream=stream, num_retries=2)

    sent: Final = _provider_bodies(rig)
    assert served.status == 200, served.raw
    assert served.text == f"Writing to {EMAIL}."
    assert len(sent) == 2 and not any(EMAIL in body for body in sent), sent
    _assert_the_logs_keep_the_placeholders(rig, marker, EMAIL)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_cached_reply_is_restored_with_the_values_of_the_request_that_reads_it(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()

    first: Final = _chat(rig, marker, f"Email {EMAIL}", [TOKEN_MAP], stream=stream)
    _ = rig.provider.drain()
    _ = eventually(
        lambda: _chat(rig, marker, f"Email {EMAIL}", [TOKEN_MAP], stream=stream), lambda _: not _provider_bodies(rig)
    )
    second: Final = _chat(rig, marker, f"Email {OTHER_EMAIL}", [TOKEN_MAP], stream=stream)

    assert first.text == f"Writing to {EMAIL}."
    assert second.text == f"Writing to {OTHER_EMAIL}."
    assert _provider_bodies(rig) == []


@pytest.mark.parametrize(
    ("path", "body", "guardrail"),
    [
        (
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": f"Email {EMAIL}"}],
                "functions": [LEGACY_FUNCTION],
            },
            TOKEN_MAP,
        ),
        (
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": f"Email {EMAIL}"}],
                "tools": [CUSTOM_TOOL],
            },
            TOKEN_MAP,
        ),
        (
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": f"Email {EMAIL}"}],
                "tools": [MCP_TOOL_THE_PROXY_RUNS],
            },
            TOKEN_MAP,
        ),
        (
            "/v1/chat/completions",
            {"model": MCP_MODEL, "messages": [{"role": "user", "content": f"Email {EMAIL}"}]},
            TOKEN_MAP,
        ),
        (
            "/v1/chat/completions",
            {"model": CUSTOM_TOOL_MODEL, "messages": [{"role": "user", "content": f"Email {EMAIL}"}]},
            TOKEN_MAP,
        ),
        (
            "/v1/chat/completions",
            {"model": LEGACY_FUNCTIONS_MODEL, "messages": [{"role": "user", "content": f"Email {EMAIL}"}]},
            TOKEN_MAP,
        ),
        (
            "/v1/chat/completions",
            {"model": f"{MODEL},{GUARDED_MODEL}", "messages": [{"role": "user", "content": f"Email {EMAIL}"}]},
            TOKEN_MAP,
        ),
        (
            "/v1/chat/completions",
            {"model": PERMISSIVE_POLICY_MODEL, "messages": [{"role": "user", "content": f"Email {EMAIL}"}]},
            TOKEN_MAP,
        ),
        ("/v1/responses", {"input": f"Email {EMAIL}", "background": True}, TOKEN_MAP),
        (
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": f"Email {EMAIL}"}],
                "max_tokens": 64,
                "mcp_servers": MESSAGES_MCP,
            },
            TOKEN_MAP,
        ),
    ],
    ids=[
        "legacy_functions",
        "custom_tool",
        "mcp_tool_the_proxy_runs_itself",
        "mcp_tool_set_on_the_model",
        "custom_tool_set_on_the_model",
        "legacy_functions_set_on_the_model",
        "one_reply_from_each_of_two_models",
        "policy_that_lets_a_failed_guardrail_through",
        "responses_background",
        "messages_mcp",
    ],
)
def test_a_token_map_the_reply_cannot_use_refuses_the_request_before_the_model_is_called(
    rig: Rig, path: str, body: dict[str, JsonValue], guardrail: str
) -> None:
    _ = rig.provider.drain()

    response: Final = rig.gateway.request("POST", path, {"model": MODEL, "guardrails": [guardrail], **body})

    assert response.status_code == 400, response.text
    assert "returned a token_map" in response.text
    assert EMAIL not in response.text and EMAIL_PLACEHOLDER not in response.text
    assert _provider_bodies(rig) == []


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_guardrail_on_the_fallback_model_alone_refuses_that_fallback_instead_of_serving_a_placeholder(
    rig: Rig, stream: bool
) -> None:
    _ = rig.provider.drain()

    served: Final = _chat(
        rig, _marker(), f"Email {EMAIL}", [], model=DOWN_MODEL, fallbacks=[GUARDED_MODEL], stream=stream
    )

    assert served.status >= 400, served.raw
    assert "returned a token_map" in served.raw and "fallback model alone" in served.raw, served.raw
    assert EMAIL not in served.raw and EMAIL_PLACEHOLDER not in served.raw
    assert all(_JSON.validate_json(body)["model"] == DOWN_MODEL for body in _provider_bodies(rig))


@pytest.mark.parametrize("guardrail", [TOKEN_MAP_MALFORMED, TOKEN_MAP_MALFORMED_FAILS_OPEN])
def test_a_malformed_token_map_refuses_the_request_whatever_fail_on_error_says(rig: Rig, guardrail: str) -> None:
    _ = rig.provider.drain()

    served: Final = _chat(rig, _marker(), f"Email {EMAIL}", [guardrail])

    assert served.status == 400, served.raw
    assert "token_map that does not map" in served.raw
    assert EMAIL not in served.raw and EMAIL_PLACEHOLDER not in served.raw
    assert _provider_bodies(rig) == []


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_failed_request_logs_the_placeholder_and_never_the_real_value(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()

    served: Final = _chat(rig, marker, f"Email {EMAIL}", [TOKEN_MAP], model=DOWN_MODEL, stream=stream)

    assert served.status == 500, served.raw
    assert EMAIL not in served.raw
    logs: Final = _spend_rows(rig, marker)
    assert EMAIL_PLACEHOLDER in logs and EMAIL not in logs, logs


@pytest.mark.parametrize("tools", [None, TOOLS], ids=["text", "tool_call"])
def test_turning_the_token_map_on_keeps_the_rest_of_a_stream(rig: Rig, tools: list[JsonValue] | None) -> None:
    offered: Final[dict[str, JsonValue]] = {} if tools is None else {"tools": tools}

    served: Final = _chat(rig, _marker(), f"{THINK_FIRST} Email {EMAIL}", [TOKEN_MAP], stream=True, **offered)

    payloads: Final = _payloads(served.raw, True)
    deltas: Final = tuple(part for _, part in _choices(payloads, "delta"))
    assert served.text == f"Writing to {EMAIL}." and "<EMAIL" not in served.arguments, served.raw
    assert CITATIONS in [payload.get("citations") for payload in payloads], served.raw
    assert all(REPLY_DETAILS.items() <= payload.items() for payload in payloads if payload.get("choices")), served.raw
    reasoning: Final = "".join(str(delta.get("reasoning_content") or "") for delta in deltas)
    assert reasoning == f"They are {[EMAIL_PLACEHOLDER]}", served.raw
    assert [delta["role"] for delta in deltas if delta.get("role")] == ["assistant"], served.raw


def test_a_client_that_leaves_mid_stream_leaves_no_real_value_in_the_logs(rig: Rig) -> None:
    marker: Final = _marker()
    body: Final[dict[str, JsonValue]] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": f"Email {EMAIL} ({marker})"}],
        "guardrails": [TOKEN_MAP],
        "tools": TOOLS,
        "stream": True,
        "user": SLOW_READER,
    }
    headers: Final = {"Authorization": f"Bearer {rig.gateway.key}"}

    with rig.gateway.client.stream("POST", "/v1/chat/completions", json=body, headers=headers) as response:
        read: Final = tuple(_lines_up_to(response.iter_lines(), EMAIL))

    assert EMAIL in read[-1]
    assert "tool_calls" not in "".join(read)
    logs: Final = _spend_rows(rig, marker)
    assert EMAIL_PLACEHOLDER in logs and EMAIL not in logs, logs


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
@pytest.mark.parametrize(
    ("model", "guardrails"),
    [(MODEL, [TOKEN_MAP_CHECKS_REPLY]), (CHECKED_MODEL, [])],
    ids=["named_by_the_request", "attached_to_the_model"],
)
def test_a_guardrail_that_also_runs_after_the_call_checks_the_placeholders_before_the_proxy_restores_them(
    rig: Rig, model: str, guardrails: list[str], stream: bool
) -> None:
    marker: Final = _marker()
    _ = rig.pii.drain()

    served: Final = _chat(rig, marker, f"Email {EMAIL}", guardrails, model=model, stream=stream, tools=TOOLS)

    asked: Final = [request.body.decode() for request in rig.pii.drain()]
    about_the_reply: Final = [body for body in asked if _JSON.validate_json(body)["input_type"] == "response"]
    assert served.status == 200, served.raw
    assert served.text == f"{HIDDEN_WORD} to {EMAIL}."
    assert json.loads(served.arguments) == {"who": [EMAIL]}
    assert EMAIL_PLACEHOLDER in "".join(about_the_reply), asked
    assert not any(EMAIL in body for body in about_the_reply), about_the_reply
    _assert_the_logs_keep_the_placeholders(rig, marker, EMAIL)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_guardrail_that_returned_a_token_map_can_still_block_the_reply(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()

    served: Final = _chat(rig, marker, f"Email {EMAIL}", [TOKEN_MAP_BLOCKS_REPLY], stream=stream)

    assert BLOCKED_REPLY in served.raw, served.raw
    assert EMAIL not in served.raw + _spend_rows(rig, marker)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
@pytest.mark.parametrize("source", ["report", "file"])
def test_responses_citation_points_at_the_cited_restored_text(rig: Rig, stream: bool, source: str) -> None:
    response: Final = rig.gateway.request(
        "POST",
        "/v1/responses",
        {"model": MODEL, "input": f"Email {EMAIL} and cite the {source}", "guardrails": [TOKEN_MAP], "stream": stream},
    )
    assert response.status_code == 200, response.text
    events: Final = _payloads(response.text, stream)
    terminal: Final = object_value(events[-1]["response"]) if stream else events[0]
    (message,) = list_value(terminal["output"])
    (part,) = list_value(object_value(message)["content"])
    text: Final = ResponseOutputText.model_validate(part)
    (citation,) = text.annotations
    assert text.text == f"{EMAIL} Report"
    if source == "file":
        assert citation.type == "container_file_citation"
        assert text.text[citation.start_index : citation.end_index + 1] == EMAIL
    else:
        assert citation.type == "url_citation"
        assert text.text[citation.start_index : citation.end_index] == "Report"
    if stream:
        (added,) = (e for e in events if e["type"] == "response.output_text.annotation.added")
        native: Final = object_value(added["annotation"])
        assert (native["start_index"], native["end_index"]) == (citation.start_index, citation.end_index)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_a_responses_tool_call_restores_arguments_only_for_the_client(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()
    _ = rig.provider.drain()
    _ = rig.pii.drain()
    response: Final = rig.gateway.request(
        "POST",
        "/v1/responses",
        {
            "model": MODEL,
            "input": f"Look up {NAME} ({marker})",
            "guardrails": [TOKEN_MAP_NAMES],
            "tools": [{"type": "function", "name": "lookup_profile", "parameters": {"type": "object"}}],
            "stream": stream,
            "store": False,
        },
    )

    assert response.status_code == 200, response.text
    events: Final = _payloads(response.text, stream)
    terminal: Final = object_value(events[-1]["response"]) if stream else events[0]
    (call,) = list_value(terminal["output"])
    sdk_call: Final = ResponseFunctionToolCall.model_validate(call)
    assert sdk_call.name == "lookup_profile"
    expected: Final = {"who": [NAME]}
    assert json.loads(sdk_call.arguments) == expected
    if stream:
        fragments: Final = (str(e["delta"]) for e in events if e["type"] == "response.function_call_arguments.delta")
        assert json.loads("".join(fragments)) == expected
        (finished,) = (e for e in events if e["type"] == "response.function_call_arguments.done")
        assert json.loads(str(finished["arguments"])) == expected
    (sent,) = _provider_bodies(rig)
    assert "<NAME_1>" in sent and NAME_FRAGMENT not in sent
    assert _guardrail_calls(rig) == ["request"]
    _assert_the_logs_keep_the_placeholders(rig, marker, NAME_FRAGMENT)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_the_responses_output_check_receives_masked_tool_arguments(rig: Rig, stream: bool) -> None:
    _ = rig.moderation.drain()
    response: Final = rig.gateway.request(
        "POST",
        "/v1/responses",
        {"model": MODEL, "input": f"Look up {EMAIL}", "guardrails": [TOKEN_MAP, REPLY_MODERATION], "stream": stream},
    )
    assert response.status_code == 200, response.text
    assert EMAIL in response.text
    checked: Final = tuple(request.body for request in rig.moderation.drain())
    assert checked and any(EMAIL_PLACEHOLDER.encode() in body for body in checked)
    assert all(EMAIL.encode() not in body for body in checked)


def test_concurrent_responses_with_the_same_call_id_restore_each_requests_value(rig: Rig) -> None:
    call_id: Final = str(uuid.uuid4())

    def lookup(email: str) -> object:
        response: Final = rig.gateway.request(
            "POST",
            "/v1/responses",
            {"model": MODEL, "guardrails": [TOKEN_MAP], "input": f"Look up {email}"},
            headers={"x-litellm-call-id": call_id},
        )
        assert response.status_code == 200, response.text
        (call,) = list_value(_JSON.validate_json(response.content)["output"])
        return json.loads(ResponseFunctionToolCall.model_validate(call).arguments)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results: Final = tuple(pool.map(lookup, (EMAIL, OTHER_EMAIL)))
    assert results == ({"who": [EMAIL]}, {"who": [OTHER_EMAIL]})


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
@pytest.mark.parametrize("tool", [False, True], ids=["structured-text", "function-arguments"])
def test_responses_preserve_declared_field_names_including_embedded_json(rig: Rig, stream: bool, tool: bool) -> None:
    format_fields: Final[dict[str, JsonValue]] = (
        {"tools": [{"type": "function", "name": "lookup_profile", "parameters": {"type": "object"}}]}
        if tool
        else {"text": {"format": {"type": "json_object"}}}
    )
    response: Final = rig.gateway.request(
        "POST",
        "/v1/responses",
        {
            "model": MODEL,
            "input": f"{NAME}, keep the declared field names",
            "stream": stream,
            "guardrails": [TOKEN_MAP_NUMBER],
            **format_fields,
        },
    )
    assert response.status_code == 200, response.text
    events: Final = _payloads(response.text, stream)
    terminal: Final = object_value(events[-1]["response"]) if stream else events[0]
    (item,) = list_value(terminal["output"])

    def reply_text() -> str:
        if tool:
            return ResponseFunctionToolCall.model_validate(item).arguments
        (part,) = list_value(object_value(item)["content"])
        return ResponseOutputText.model_validate(part).text

    text: Final = reply_text()
    decoded: Final = json.loads(text)
    expected: Final = {"42": "first", NAME: "second", "value": NAME}
    assert decoded["fields"] == expected
    assert json.loads(decoded["body"]) == expected
    if stream:
        event_type: Final = "response.function_call_arguments" if tool else "response.output_text"
        pieces: Final = (str(e["delta"]) for e in events if e["type"] == f"{event_type}.delta")
        assert "".join(pieces) == text
        if tool:
            (done,) = (e["arguments"] for e in events if e["type"] == f"{event_type}.done")
            assert done == text


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_responses_restore_prose_when_a_requested_json_document_is_invalid(rig: Rig, stream: bool) -> None:
    response: Final = rig.gateway.request(
        "POST",
        "/v1/responses",
        {
            "model": MODEL,
            "input": f"{EMAIL}, return prose despite the format",
            "stream": stream,
            "text": {"format": {"type": "json_object"}},
            "guardrails": [TOKEN_MAP_DOMAINS],
        },
    )
    assert response.status_code == 200, response.text
    events: Final = _payloads(response.text, stream)
    terminal: Final = object_value(events[-1]["response"]) if stream else events[0]
    (message,) = list_value(terminal["output"])
    (part,) = list_value(object_value(message)["content"])
    text: Final = ResponseOutputText.model_validate(part).text
    assert text == f"{EMAIL.partition('@')[2]} is missing"
    if stream:
        pieces: Final = (str(event["delta"]) for event in events if event.get("type") == "response.output_text.delta")
        assert "".join(pieces) == text


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
@pytest.mark.parametrize("word", ["Report", "42"])
def test_numeric_aliases_in_responses_json_preserve_numeric_values(rig: Rig, stream: bool, word: str) -> None:
    ask: Final = "cite the first revenue" if word == "42" else "cite the source"
    response: Final = rig.gateway.request(
        "POST",
        "/v1/responses",
        {
            "model": MODEL,
            "input": f"{NAME} {NUMERIC_ALIAS}, {ask}",
            "stream": stream,
            "text": {"format": {"type": "json_object"}},
            "guardrails": [TOKEN_MAP_NUMBER],
        },
    )
    assert response.status_code == 200, response.text
    events: Final = _payloads(response.text, stream)
    terminal: Final = object_value(events[-1]["response"]) if stream else events[0]
    (message,) = list_value(terminal["output"])
    (part,) = list_value(object_value(message)["content"])
    text: Final = ResponseOutputText.model_validate(part)
    assert json.loads(text.text) == {"names": [NAME] * 10, "revenues": [42] * 10, "source": "Report"}
    (citation,) = text.annotations
    assert citation.type == "url_citation"
    assert citation.start_index == text.text.index(word, text.text.index("revenues"))
    assert text.text[citation.start_index : citation.end_index] == word
    if stream:
        pieces: Final = (str(event["delta"]) for event in events if event.get("type") == "response.output_text.delta")
        assert "".join(pieces) == text.text
        (added,) = (
            event["annotation"] for event in events if event.get("type") == "response.output_text.annotation.added"
        )
        assert added == citation.model_dump(exclude_none=True)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
@pytest.mark.parametrize(
    "model",
    [
        RESPONSES_JSON_MODEL,
        RESPONSES_EXTRA_JSON,
        RESPONSES_EXTRA_TEXT,
        RESPONSES_SCHEMA_MODEL,
        RESPONSES_DROPPED_TEXT,
        RESPONSES_FILE_PROMPT,
    ],
)
def test_cached_responses_preserve_the_deployments_json_format(rig: Rig, stream: bool, model: str) -> None:
    marker: Final = _marker()
    request: Final[Mapping[str, JsonValue]] = {
        "model": model,
        "input": f"For {NAME} use the selected output format ({marker})",
        "guardrails": [TOKEN_MAP_NAMES],
        "stream": stream,
        **({"text": {"format": {"type": "json_object"}}} if model == RESPONSES_EXTRA_TEXT else {}),
    }

    expected: Final = (
        NAME if model in (RESPONSES_EXTRA_TEXT, RESPONSES_DROPPED_TEXT) else json.dumps({"recipients": [NAME]})
    )
    _check_cached_native_text(rig, request, expected, stream=stream)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_managed_responses_prompt_uses_its_resolved_wire_format(rig: Rig, stream: bool) -> None:
    prompt: Final = _marker()
    created: Final = rig.gateway.request(
        "POST",
        "/prompts",
        {
            "prompt_id": prompt,
            "litellm_params": {
                "prompt_id": prompt,
                "prompt_integration": "dotprompt",
                "dotprompt_content": "---\ntext:\n  format:\n    type: json_object\n---\nSystem: Keep each recipient.",
            },
            "prompt_info": {"prompt_type": "db", "environment": "production"},
        },
    )
    assert created.status_code == 200, created.text
    try:
        _check_cached_native_text(
            rig,
            {
                "model": MODEL,
                "prompt_id": prompt,
                "input": f"For {NAME} use the selected output format ({prompt})",
                "guardrails": [TOKEN_MAP_NAMES],
                "stream": stream,
            },
            json.dumps({"recipients": [NAME]}),
            stream=stream,
        )
    finally:
        deleted: Final = rig.gateway.request("DELETE", f"/prompts/{prompt}")
        assert deleted.status_code == 200, deleted.text


def _native_text(rig: Rig, request: Mapping[str, JsonValue], *, stream: bool) -> str:
    response: Final = rig.gateway.request("POST", "/v1/responses", request)
    assert response.status_code == 200, response.text
    events: Final = _payloads(response.text, stream)
    terminal: Final = object_value(events[-1]["response"]) if stream else events[0]
    (message,) = list_value(terminal["output"])
    (part,) = list_value(object_value(message)["content"])
    output: Final = object_value(part)["text"]
    if stream:
        deltas: Final = (event["delta"] for event in events if event.get("type") == "response.output_text.delta")
        assert "".join(str(delta) for delta in deltas) == output
    return str(output)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_guarded_reader_uses_the_cached_format_of_an_unguarded_responses_call(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()
    masked: Final[Mapping[str, JsonValue]] = {
        "model": RESPONSES_FILE_PROMPT,
        "input": f"For <NAME_1> use the selected output format ({marker})",
        "stream": stream,
    }
    _ = rig.provider.drain()
    assert _native_text(rig, masked, stream=stream) == json.dumps({"recipients": ["<NAME_1>"]})
    assert len(_provider_bodies(rig)) == 1
    _ = eventually(lambda: _native_text(rig, masked, stream=stream), lambda _: not _provider_bodies(rig))
    guarded: Final[Mapping[str, JsonValue]] = {
        **masked,
        "input": f"For {NAME} use the selected output format ({marker})",
        "guardrails": [TOKEN_MAP_NAMES],
    }
    assert _native_text(rig, guarded, stream=stream) == json.dumps({"recipients": [NAME]})
    assert not _provider_bodies(rig)


def _check_cached_native_text(rig: Rig, request: Mapping[str, JsonValue], expected: str, *, stream: bool) -> None:
    _ = rig.provider.drain()
    served: Final = _native_text(rig, request, stream=stream)
    sent: Final = _provider_bodies(rig)
    assert served == expected, sent
    assert len(sent) == 1 and "<NAME_1>" in sent[0]
    cached: Final = eventually(lambda: _native_text(rig, request, stream=stream), lambda _: not _provider_bodies(rig))
    assert cached == expected


def test_responses_refuse_a_custom_tool_inside_a_namespace(rig: Rig) -> None:
    _ = rig.provider.drain()
    response: Final = rig.gateway.request(
        "POST",
        "/v1/responses",
        {
            "model": MODEL,
            "input": f"Look up {EMAIL}",
            "guardrails": [TOKEN_MAP],
            "tools": [
                {
                    "type": "namespace",
                    "name": "contacts",
                    "description": "Contact lookup tools",
                    "tools": [{"type": "custom", "name": "lookup"}],
                }
            ],
        },
    )
    assert response.status_code == 400 and "returned a token_map" in response.text, response.text
    assert _provider_bodies(rig) == []


def test_responses_refuse_to_restore_a_background_run_created_by_the_provider(rig: Rig) -> None:
    response: Final = rig.gateway.request(
        "POST", "/v1/responses", {"model": MODEL, "input": f"{EMAIL} {BACKGROUND_REPLY}", "guardrails": [TOKEN_MAP]}
    )
    assert response.status_code == 400 and "returned a token_map" in response.text, response.text
    assert EMAIL not in response.text


def test_getting_a_stored_response_cannot_replay_the_create_requests_map(rig: Rig) -> None:
    _ = rig.provider.drain()
    created: Final = rig.gateway.post(
        "/v1/responses", {"model": MODEL, "input": f"{EMAIL} {_marker()}", "guardrails": [TOKEN_MAP], "store": True}
    )
    assert EMAIL in str(created["output"])
    stored: Final = rig.gateway.get(f"/v1/responses/{created['id']}")
    assert EMAIL_PLACEHOLDER in str(stored["output"]) and EMAIL not in str(stored["output"])
    assert EMAIL not in "".join(_provider_bodies(rig))


@pytest.mark.asyncio
async def test_responses_websocket_turns_refuse_a_map_before_an_upstream_turn(rig: Rig) -> None:
    with responses_peer(rig.cert) as peer, rig.gateway.scenario() as scenario:
        model: Final = scenario.model(model=f"openai/{PROVIDER_MODEL}", api_base=peer.url)
        frame: Final = json.dumps({**_JSON.validate_json(create(model, EMAIL)), "guardrails": [TOKEN_MAP]})
        _ = rig.pii.drain()
        url: Final = str(rig.gateway.client.base_url).rstrip("/").replace("http://", "ws://")
        async with websockets.connect(
            f"{url}/v1/responses?model={model}", additional_headers={"Authorization": f"Bearer {rig.gateway.key}"}
        ) as connection:
            events: Final = await turn(connection, frame)
        assert events[-1]["type"] == "error" and "returned a token_map" in str(events[-1]), events
        assert _guardrail_calls(rig) == ["request"]
        assert peer.frames.empty()


def test_a_token_map_nobody_turned_on_refuses_no_request(rig: Rig) -> None:
    _ = rig.provider.drain()

    response: Final = rig.gateway.request(
        "POST", "/v1/responses", {"model": MODEL, "guardrails": [TOKEN_MAP_TURNED_OFF], "input": f"Email {EMAIL}"}
    )

    sent: Final = _provider_bodies(rig)
    assert "token_map" not in response.text
    assert sent and all(EMAIL_PLACEHOLDER in body and EMAIL not in body for body in sent), sent


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
@pytest.mark.parametrize("guardrail", [NO_TOKEN_MAP, TOKEN_MAP_TURNED_OFF])
def test_without_a_token_map_to_restore_the_guardrail_rewrites_the_reply_and_the_logs_show_what_was_served(
    rig: Rig, guardrail: str, stream: bool
) -> None:
    marker: Final = _marker()
    _ = rig.pii.drain()

    served: Final = _chat(rig, marker, f"Email {EMAIL}", [guardrail], stream=stream)

    assert served.status == 200, served.raw
    assert served.text == f"Writing to {EMAIL}."
    assert "response" in _guardrail_calls(rig)
    assert f"Writing to {EMAIL}." in _spend_rows(rig, marker)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
def test_an_empty_token_map_leaves_the_reply_as_it_is(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()

    served: Final = _chat(rig, marker, "Say hello", [TOKEN_MAP_EMPTY], stream=stream)

    assert served.status == 200, served.raw
    assert served.text == "Writing to ."
    assert "Writing to ." in _spend_rows(rig, marker)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
@pytest.mark.parametrize("moderation", [REPLY_MODERATION, REPLY_MODERATION_LISTED_LAST], ids=["first", "last"])
def test_a_reply_guardrail_reads_the_reply_with_its_placeholders_wherever_it_is_listed(
    rig: Rig, moderation: str, stream: bool
) -> None:
    _ = rig.moderation.drain()

    served: Final = _chat(rig, _marker(), f"Email {EMAIL}", [moderation, TOKEN_MAP], stream=stream)

    moderated: Final = [request.body.decode() for request in rig.moderation.drain()]
    assert served.status == 200, served.raw
    assert served.text == f"Writing to {EMAIL}."
    assert moderated and all(EMAIL_PLACEHOLDER in body and EMAIL not in body for body in moderated), moderated


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "streamed"])
@pytest.mark.parametrize("masker", [REPLY_MASKER, REPLY_MASKER_LISTED_LAST], ids=["first", "last"])
def test_the_logs_of_a_restored_reply_keep_what_another_guardrail_hid_wherever_it_is_listed(
    rig: Rig, masker: str, stream: bool
) -> None:
    marker: Final = _marker()

    served: Final = _chat(rig, marker, f"Email {EMAIL}", [masker, TOKEN_MAP], stream=stream)

    assert served.status == 200, served.raw
    assert served.text == f"{HIDDEN_WORD} to {EMAIL}."
    logs: Final = _spend_rows(rig, marker)
    assert f"{HIDDEN_WORD} to {EMAIL_PLACEHOLDER}." in logs
    assert "Writing to" not in logs and EMAIL not in logs, logs


@pytest.mark.parametrize("checker", [REPLY_BLOCKER, REPLY_BLOCKER_BUFFERED])
def test_a_stream_another_guardrail_checks_along_the_way_is_restored_without_repeating_text(
    rig: Rig, checker: str
) -> None:
    _ = rig.pii.drain()

    served: Final = _chat(
        rig,
        _marker(),
        f"Email {EMAIL} and {OTHER_EMAIL}",
        [checker, TOKEN_MAP],
        stream=True,
        response_format={"type": "json_object"},
    )

    checked: Final = [
        body for body in (request.body.decode() for request in rig.pii.drain()) if '"reply_blocker"' in body
    ]
    assert served.text == json.dumps({"recipients": [EMAIL, OTHER_EMAIL]}), served.raw
    assert checked and not any(EMAIL in body or OTHER_EMAIL in body for body in checked), checked


def test_a_stream_another_guardrail_blocks_half_way_ends_with_its_message(rig: Rig) -> None:
    marker: Final = _marker()

    served: Final = _chat(rig, marker, f"Email {EMAIL}", [REPLY_BLOCKER, TOKEN_MAP], stream=True)

    assert BLOCKED_REPLY in served.raw, served.raw
    assert EMAIL not in served.raw + _spend_rows(rig, marker)


def test_a_blocked_stream_still_restores_the_text_the_other_guardrail_had_let_through(rig: Rig) -> None:
    marker: Final = _marker()

    served: Final = _chat(
        rig, marker, f"Email {EMAIL} and {OTHER_EMAIL}", [REPLY_BLOCKER_IN_CODE, TOKEN_MAP], stream=True
    )

    assert served.text == f"Writing to {EMAIL} and {OTHER_EMAIL}.", served.raw
    assert BLOCKED_REPLY in served.raw, served.raw
    logs: Final = _spend_rows(rig, marker)
    assert EMAIL not in logs and OTHER_EMAIL not in logs, logs
