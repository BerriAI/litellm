"""Which texts of a request reach the model, which forms are refused, and what a refusal leaves behind."""

import base64
import functools
import itertools
import re
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.llm_shield_proxy.payload import (
    MAX_JSON_DEPTH,
    MutableRequest,
    RequestTooDeep,
    as_array,
    as_object,
    read_list,
)
from litellm.proxy.guardrails.guardrail_hooks.llm_shield_proxy.request_walk import (
    MAX_CONTENT_DEPTH,
    PRIVILEGED_ROLES,
)

_WITHHELD: Final = "[withheld by Opami Protect]"
_KEPT_ON_REFUSAL: Final = frozenset(
    (
        "model",
        "stream",
        "metadata",
        "litellm_metadata",
        "litellm_call_id",
        "litellm_logging_obj",
        "proxy_server_request",
        "secret_fields",
    )
)
_LITELLM_IDS: Final = frozenset(("litellm_trace_id", "litellm_session_id"))
_SPEND_ROW_KEYS: Final = frozenset(
    ("endpoint", "inherited_tags", "litellm_api_version", "litellm_received_at", "requester_ip_address")
)
# Fields in LiteLLM's registries whose text does reach the model: in the prompt it builds, or from `extra_body`.
_SENT_ON_PARAMS: Final = frozenset(
    (
        "assistant_continue_message",
        "bos_token",
        "custom_prompt_dict",
        "eos_token",
        "final_prompt_value",
        "initial_prompt_value",
        "litellm_system_prompt",
        "metadata",
        "prompt_variables",
        "roles",
        "user_continue_message",
    )
)
# What a caller may not send, at the root or in `extra_body`, and what to do instead.
_REFUSED_FIELDS: Final = MappingProxyType(
    {
        "previous_response_id": "send the whole history instead",
        "conversation": "send the whole history instead",
        "fallbacks": "set fallbacks in the proxy config",
        "context_window_fallbacks": "set fallbacks in the proxy config",
        "content_policy_fallbacks": "set fallbacks in the proxy config",
    }
)
_DATA_SOURCE_KEYS: Final = ("access_token", "connection_string", "encoded_api_key", "key", "password")
_SEALED: Final = 0  # identifiers and metadata: never restored
PRIVILEGED: Final = 1  # what only the application wrote
VISIBLE: Final = 2  # what the caller sees: replies, tool calls and tool results
USER: Final = 3  # what the user typed
_USER_KEYS: Final = frozenset(("input", "prompt", "suffix"))  # typed by the user where no role says otherwise
_CALLER_KEYS: Final = frozenset(("contents", "documents", "input", "messages", "prediction", "query"))
_OPAQUE: Final = re.compile(r"[A-Za-z0-9+/_-]{32,}={0,2}")
_BINARY_MEDIA: Final = re.compile(
    r"image/(bmp|gif|heic|heif|jpeg|jpg|png|tiff|webp)|audio/(aac|flac|m4a|mp3|mp4|mpeg|ogg|opus|pcm16|wav|webm)"
    r"|application/pdf"
)
_MIN_BINARY_CHARS: Final = 64
_SIGNED: Final = frozenset(("thinking", "signature"))  # a provider signed them: sent back as they came


@dataclass(frozen=True, slots=True)
class _Shape:
    """A known object of a request: its protocol values, and the shape of what its other keys hold.

    A protocol key starting with `~` is skipped where its value is a long opaque blob, with `^` where
    it is binary media, and with `!` always, whatever it holds: it is a credential or a server address.
    A key with no shape holds free-form JSON, where every string is text.
    """

    protocol: frozenset[str]
    holds: Mapping[str, str]


def _shape(protocol: str, holds: Mapping[str, str] = MappingProxyType({})) -> _Shape:
    return _Shape(frozenset(protocol.split()), holds)


def _each(types: str, shape: _Shape) -> Mapping[str, _Shape]:
    return MappingProxyType(dict.fromkeys(types.split(), shape))


# The shapes a position names. In a "message" or "part" position the object's `type` decides, see `_TYPED`.
_SHAPES: Final[Mapping[str, _Shape]] = MappingProxyType(
    {
        "request": _shape(
            "conversation include modalities model previous_response_id reasoning_effort service_tier "
            "tool_choice truncation",
            {
                "mcp_servers": "mcp_server",
                "audio": "options",
                "cache_control": "options",
                "extra_body": "request",
                "litellm_metadata": "metadata",
                "metadata": "metadata",
                "functions": "function",
                "input": "message",
                "messages": "message",
                "prompt": "prompt_reference",
                "reasoning": "options",
                "response_format": "format",
                "stream_options": "options",
                "system": "part",
                "text": "text_options",
                "thinking": "options",
                "tool_choice": "tool",
                "tools": "tool",
            },
        ),
        "message": _shape(
            "id role status tool_call_id type",
            {
                "audio": "stored_audio",
                "content": "part",
                "function_call": "function",
                "provider_specific_fields": "provider",
                "thinking_blocks": "part",
                "tool_calls": "tool",
            },
        ),
        "tool": _shape(
            "id index mode name server_label type !authorization !authorization_token !headers !server_url",
            {
                "allowed_tools": "tool",
                "cache_control": "options",
                "custom": "function",
                "function": "function",
                "provider_specific_fields": "provider",
                "tools": "tool",
            },
        ),
        "mcp_server": _shape("name type !authorization_token !headers !url"),
        "function": _shape("name", {"provider_specific_fields": "provider"}),
        "tool_update": _shape("", {"add": "tool_update_entry", "replace": "tool_update_entry"}),
        "tool_update_entry": _shape("", {"definition": "tool", "reference": "tool"}),
        "options": _shape("effort format summary ttl type voice"),
        "text_options": _shape("verbosity", {"format": "format"}),
        "format": _shape("name type", {"json_schema": "format"}),
        "prompt_reference": _shape("id version"),
        "media": _shape("detail format ^data ^url"),
        "file_reference": _shape("file_id format ^file_data"),
        "stored_audio": _shape("id"),
        "provider": _shape("~thought_signature ~thought_signatures"),
    }
)
_TYPED: Final[Mapping[str, _Shape]] = MappingProxyType(
    {
        **_each(
            "input_text output_text reasoning_text refusal summary_text text",
            _shape("type", {"annotations": "part", "cache_control": "options", "citations": "part"}),
        ),
        **_each(
            "bash_code_execution_tool_result code_execution_tool_result mcp_tool_result search_result "
            "text_editor_code_execution_tool_result tool_result tool_search_tool_result web_fetch_tool_result "
            "web_search_tool_result",
            _shape("tool_use_id type", {"cache_control": "options", "citations": "options", "content": "part"}),
        ),
        **_each("server_tool_use tool_use", _shape("id name type", {"cache_control": "options"})),
        **_each("custom_tool_call function_call", _shape("call_id id name status type")),
        **_each(
            "apply_patch_call_output computer_call_output custom_tool_call_output function_call_output "
            "local_shell_call_output shell_call_output",
            _shape("call_id id status type", {"output": "part"}),
        ),
        **_each("apply_patch_call computer_call local_shell_call shell_call", _shape("call_id id status type")),
        **_each("file_search_call web_search_call", _shape("id status type")),
        **_each(
            "char_location container_file_citation content_block_location file_citation page_location "
            "search_result_location url_citation",
            _shape("container_id file_id type"),
        ),
        "additional_tools": _shape("id role type", {"tools": "tool"}),
        "base64": _shape("media_type type ^data"),
        "code_interpreter_call": _shape("container_id id status type", {"outputs": "part"}),
        "compaction": _shape("id type ~encrypted_content"),
        "computer_screenshot": _shape("file_id type ^image_url"),
        "configuration_update": _shape("id type", {"tools": "tool_update"}),
        "content": _shape("type", {"content": "part"}),
        "document": _shape("type", {"cache_control": "options", "citations": "options", "source": "part"}),
        "file": _shape("file_id type", {"file": "file_reference"}),
        "image": _shape("type", {"cache_control": "options", "source": "part"}),
        "image_generation_call": _shape("id status type ~result"),
        "image_url": _shape("type ^image_url", {"cache_control": "options", "image_url": "media"}),
        "input_audio": _shape("type", {"input_audio": "media"}),
        "input_file": _shape("file_id type ^file_data ^file_url"),
        "input_image": _shape("detail file_id type ^image_url"),
        "item_reference": _shape("id type"),
        "logs": _shape("type"),
        "mcp_approval_request": _shape("id name server_label type"),
        "mcp_approval_response": _shape("approval_request_id id type"),
        "mcp_call": _shape("approval_request_id id name server_label status type"),
        "mcp_list_tools": _shape("id server_label type", {"tools": "tool"}),
        "mcp_tool_use": _shape("id name server_name type"),
        "message": _SHAPES["message"],
        "reasoning": _shape("id status type ~encrypted_content", {"content": "part", "summary": "part"}),
        "redacted_thinking": _shape("type ~data"),
        "thinking": _shape("type ~signature"),
        "tool_search_output": _shape("call_id execution id status type", {"tools": "tool"}),
        "url": _shape("media_type type ^url"),
        "web_search_result": _shape("type ~encrypted_content"),
        "web_search_result_location": _shape("type ~encrypted_index"),
    }
)


_REPLY: Final = _Shape(  # an assistant message, the one place a provider's signed block comes back in
    _SHAPES["message"].protocol,
    MappingProxyType({**_SHAPES["message"].holds, "content": "reply_part", "thinking_blocks": "reply_part"}),
)


def update_logged_copies(data: MutableRequest, *, refused: bool = False) -> None:
    """LiteLLM keeps its own copy of the request body and of the prompt for spend records and logging tools."""
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    refresh_proxy_server_request_body_snapshot(data, guardrails_applied=True)
    logging_obj: Final = data.get("litellm_logging_obj")
    logged: Final = data.get("messages") or data.get("input") or data.get("prompt")
    messages: Final = logged if isinstance(logged, str) else as_array(logged)
    if isinstance(logging_obj, Logging) and (messages or refused):
        # a route with `contents` or `query` logs a prompt the body has no `messages` for
        logging_obj.update_messages(messages or _WITHHELD)


def _placeholders() -> Mapping[str, object]:
    """One harmless value of a valid shape for every request field that carries text."""
    return MappingProxyType(
        {
            "messages": [{"role": "user", "content": _WITHHELD}],
            "input": _WITHHELD,
            "prompt": _WITHHELD,
            "suffix": _WITHHELD,
            "system": _WITHHELD,
            "instructions": _WITHHELD,
            "tools": [],
            "functions": [],
            "prediction": {"type": "content", "content": _WITHHELD},
            "response_format": {"type": "text"},
            "text": {"format": {"type": "text"}},
            "web_search_options": {},
            "user": _WITHHELD,
            "safety_identifier": _WITHHELD,
            "extra_body": {},
            "stop": [],
            "stop_sequences": [],
            "contents": [],
            "systemInstruction": {},
            "system_instruction": {},
            "query": _WITHHELD,
            "documents": [],
        }
    )


def stamped_user(data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth) -> str | None:
    """The key hash LiteLLM wrote into `user` itself. Anything else there is the caller's own text."""
    from litellm.proxy.litellm_pre_call_utils import (
        _stampable_key_hash,  # pyright: ignore[reportPrivateUsage]  # the rule for what LiteLLM stamps
    )

    if litellm.overwrite_user_with_key_hash is not True:
        return None
    key_hash: Final = _stampable_key_hash(user_api_key_dict)
    return key_hash if key_hash == data.get("user") else None


def _emptied(value: object) -> object:
    """An empty value in place of one the caller sent, which takes everything nested in it along."""
    if isinstance(value, str):
        return _WITHHELD
    if isinstance(value, (list, tuple)):
        return []
    if isinstance(value, dict):
        return {}
    return None if isinstance(value, (int, float)) and not isinstance(value, bool) else value


def _stamped(holder: Mapping[str, object]) -> bool:
    """Whether this is the metadata LiteLLM wrote into. A caller cannot set these keys."""
    return any(key.startswith("user_api_key") for key in holder)


def _withhold_metadata(data: MutableRequest) -> None:
    """Leaves in metadata only what LiteLLM stamps itself, in the holder it stamped."""
    from litellm.proxy.litellm_pre_call_utils import (
        _is_proxy_owned_metadata_key,  # pyright: ignore[reportPrivateUsage]  # the keys no caller can set
    )

    for name in ("metadata", "litellm_metadata"):
        holder = as_object(data.get(name))
        if holder is None:
            continue
        if not _stamped(holder):
            holder.clear()
            continue
        inherited = read_list(holder, "inherited_tags")
        for key in tuple(holder):
            if key == "tags":
                holder[key] = [tag for tag in read_list(holder, key) if tag in inherited]
            elif not (key in _SPEND_ROW_KEYS or _is_proxy_owned_metadata_key(key)):
                holder[key] = _emptied(holder[key])


def withhold(data: MutableRequest, key_hash: str | None) -> None:
    """LiteLLM logs a refused request as it stands, so all the caller sent is taken out first."""
    kept: Final = _KEPT_ON_REFUSAL if key_hash is None else _KEPT_ON_REFUSAL | {"user"}
    shapes: Final = _placeholders()
    for name, value in tuple(data.items()):
        if name in kept or (name in _LITELLM_IDS and _is_uuid(value)):
            continue
        data[name] = shapes.get(name, _emptied(value))  # rebind-ok: LiteLLM logs this same object
    snapshot: Final = as_object(data.get("proxy_server_request"))
    if snapshot is not None and "headers" in snapshot:
        snapshot["headers"] = {}
    _withhold_metadata(data)
    update_logged_copies(data, refused=True)


def _is_uuid(value: object) -> bool:
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _declared_binary(fields: Mapping[str, object], name: str, value: str) -> tuple[str, str]:
    """The media type and payload of a value sent as a base64 data URL or beside its media type."""
    if value.startswith("data:"):
        url: Final = value.removeprefix("data:").partition(";base64,")
        return (url[0], url[2]) if url[1] else ("", "")
    if name == "data" and ("media_type" in fields or "format" in fields):
        return str(fields.get("media_type") or f"audio/{fields.get('format')}"), value
    return "", ""


def _is_binary(fields: Mapping[str, object], name: str, value: str) -> bool:
    """Strictly decodable base64 with a binary media type, too long to be a word someone typed."""
    media, payload = _declared_binary(fields, name, value)
    if len(payload) < _MIN_BINARY_CHARS or not _BINARY_MEDIA.fullmatch(media):
        return False
    try:
        base64.b64decode(payload, validate=True)
    except ValueError:
        return False
    return True


def _is_protocol(fields: Mapping[str, object], name: str, value: object, protocol: frozenset[str]) -> bool:
    """Whether this value stays as sent and is never read, at a position where `protocol` applies."""
    if f"!{name}" in protocol:
        return True
    if isinstance(value, str):
        opaque: Final = f"~{name}" in protocol and _OPAQUE.fullmatch(value) is not None
        media: Final = f"^{name}" in protocol and _is_binary(fields, name, value)
        return name in protocol or opaque or media
    entries: Final = as_array(value)
    return name in protocol and entries is not None and all(isinstance(entry, str) for entry in entries)


@functools.cache
def _secret_params() -> frozenset[str]:
    """The credential, endpoint and callback fields of a request, from LiteLLM's own registries."""
    from litellm.litellm_core_utils.clientside_credential_handler import clientside_credential_keys
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        _supported_callback_params,  # pyright: ignore[reportPrivateUsage]  # the one list of callback variables
    )
    from litellm.proxy.auth.auth_utils import (
        _BANNED_REQUEST_BODY_PARAMS,  # pyright: ignore[reportPrivateUsage]  # credentials and endpoints
    )
    from litellm.proxy.litellm_pre_call_utils import (
        _TEAM_CALLBACK_LIST_FIELDS,  # pyright: ignore[reportPrivateUsage]  # success_callback and its kin
    )
    from litellm.types.router import CredentialLiteLLMParams

    return frozenset(
        itertools.chain(
            clientside_credential_keys,
            CredentialLiteLLMParams.model_fields,
            _supported_callback_params,
            _BANNED_REQUEST_BODY_PARAMS,
            _TEAM_CALLBACK_LIST_FIELDS,
        )
    )


@functools.cache
def _control_params() -> frozenset[str]:
    """Headers, server credentials and the proxy's own copies of a request. Refused inside `extra_body`."""
    from litellm.types.utils import secret_bearing_wif_litellm_params, server_owned_wif_litellm_params

    return frozenset(
        itertools.chain(
            server_owned_wif_litellm_params,
            secret_bearing_wif_litellm_params,
            ("default_headers", "extra_headers", "extra_query", "headers", "provider_specific_header"),
            ("proxy_server_request", "secret_fields"),
        )
    )


@functools.cache
def _owned_params() -> frozenset[str]:
    """The fields LiteLLM keeps to itself at the root of a request and does not send on."""
    from litellm.proxy.litellm_pre_call_utils import (
        _UNTRUSTED_ROOT_CONTROL_FIELDS,  # pyright: ignore[reportPrivateUsage]  # control fields
    )
    from litellm.types.router import GenericLiteLLMParams
    from litellm.types.utils import all_litellm_params

    registries: Final = itertools.chain(
        all_litellm_params, GenericLiteLLMParams.model_fields, _UNTRUSTED_ROOT_CONTROL_FIELDS
    )
    return frozenset(registries) - _SENT_ON_PARAMS | _secret_params() | _control_params()


def _callback_params() -> frozenset[str]:
    """The callback variables, which LiteLLM also reads out of metadata."""
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        _supported_callback_params,  # pyright: ignore[reportPrivateUsage]  # the one list of callback variables
    )

    return frozenset(_supported_callback_params)


def _shape_of(fields: Mapping[str, object], position: str | None) -> _Shape | None:
    """The shape of an object standing in this position. None where it is free-form."""
    if position == "metadata":  # LiteLLM reads callback secrets out of metadata
        return _Shape(frozenset(f"!{name}" for name in _callback_params()), MappingProxyType({}))
    if position not in ("message", "part", "reply_part"):
        return None if position is None else _SHAPES[position]
    if position == "message" and fields.get("role") == "assistant" and fields.get("type") in (None, "message"):
        return _REPLY
    kind: Final = fields.get("type")
    if isinstance(kind, str) and kind in _TYPED:
        return _TYPED[kind]
    return _SHAPES["message"] if position == "message" and kind is None else None


def _sink_of(name: str, position: str | None, sink: int) -> int:
    """Who wrote the text under this key, which decides whether a value may be restored from it."""
    if position == "request":
        if name in ("litellm_metadata", "metadata", "safety_identifier", "user"):
            return _SEALED
        if name in _USER_KEYS:
            return USER
        return VISIBLE if name in _CALLER_KEYS else PRIVILEGED
    if name == "tools" and sink != _SEALED:
        return PRIVILEGED
    return VISIBLE if position is None and name in ("const", "enum") and sink == PRIVILEGED else sink


@dataclass(frozen=True, slots=True)
class _Node:
    value: object
    write: Callable[[object], None]
    position: str | None
    sink: int


def _written_by(fields: Mapping[str, object], position: str | None, sink: int) -> int:
    """Who wrote what this object holds, by its role or by the kind of part it is."""
    kind: Final = str(fields.get("type") or "")
    if position == "message":
        role: Final = fields.get("role")
        if role in PRIVILEGED_ROLES:
            return PRIVILEGED
        return USER if role == "user" or (role is None and kind in ("", "message")) else VISIBLE
    return VISIBLE if sink == USER and kind.endswith(("_output", "_result")) else sink


def _children(node: _Node, skipped: frozenset[str] = frozenset()) -> Iterator[_Node]:
    """What an object or a list holds, without the protocol values."""
    fields: Final = as_object(node.value)
    if fields is None:
        entries: Final = as_array(node.value)
        if entries is None:
            return
        for index, value in enumerate(entries):
            yield _Node(value, functools.partial(entries.__setitem__, index), node.position, node.sink)
        return
    shape: Final = _shape_of(fields, node.position)
    role: Final = fields.get("role") if node.position == "message" else None
    named: Final = frozenset(("name",)) if role in ("function", "tool") else frozenset[str]()
    signed: Final = (
        node.position == "reply_part"
        and fields.get("type") == "thinking"
        and _OPAQUE.fullmatch(str(fields.get("signature"))) is not None
    )
    protocol: Final = named if shape is None else shape.protocol | named | (_SIGNED if signed else frozenset[str]())
    holds: Final[Mapping[str, str]] = MappingProxyType({}) if shape is None else shape.holds
    sink: Final = _written_by(fields, node.position, node.sink)
    secret: Final = _secret_params() if node.position == "request" else skipped  # in `extra_body` and fallbacks too
    for name, value in fields.items():
        if name not in skipped and name not in secret and not _is_protocol(fields, name, value, protocol):
            write = functools.partial(fields.__setitem__, name)
            yield _Node(value, write, holds.get(name), _sink_of(name, node.position, sink))


def _strings(node: _Node, lists: int = 0, depth: int = 0) -> Iterator[_Node]:
    """Every string under this node, in the order of the request. Both bounds keep the recursion shallow."""
    if isinstance(node.value, str):
        if node.value:
            yield node
        return
    nested: Final = lists + (node.position is not None and as_array(node.value) is not None)
    if nested > MAX_CONTENT_DEPTH or depth > MAX_JSON_DEPTH:
        raise RequestTooDeep("content")
    for child in _children(node):
        yield from _strings(child, nested, depth + 1)


def _proxy_headers(node: Mapping[str, object], holder: Mapping[str, object]) -> frozenset[str]:
    """`headers` in this metadata, where it is LiteLLM's own copy of the request headers."""
    headers: Final = as_object(node.get("headers"))
    return frozenset(("headers",)) if headers is not None and headers == holder.get("headers") else frozenset()


def _metadata_nodes(data: MutableRequest) -> Iterator[_Node]:
    """The caller's own metadata, which reaches the provider. LiteLLM lists it in `requester_metadata`."""
    own: Final = as_object(data.get("metadata"))
    secret: Final = _callback_params()
    for name in ("metadata", "litellm_metadata"):
        holder = as_object(data.get(name))
        if holder is None:
            continue
        if not _stamped(holder):
            yield from _children(_Node(holder, _no_write, None, _SEALED), secret)
            continue
        requester = as_object(holder.get("requester_metadata"))
        if requester is None:
            continue
        yield from _children(_Node(requester, _no_write, None, _SEALED), secret | _proxy_headers(requester, holder))
        if own is not None and own is not requester and _stamped(own):
            unsent = frozenset(key for key in own if key not in requester or own[key] != requester[key])
            skipped = unsent | secret | _proxy_headers(own, holder)
            yield from _children(_Node(own, _no_write, None, _SEALED), skipped)


def _has_key(value: object, names: Sequence[str], depth: int = 0) -> bool:
    if depth > MAX_JSON_DEPTH:
        return False  # the walk refuses what nests this deep
    fields: Final = as_object(value)
    if fields is not None and not fields.keys().isdisjoint(names):
        return True
    nested: Final = fields.values() if fields is not None else as_array(value) or ()
    return any(_has_key(entry, names, depth + 1) for entry in nested)


async def _proxy_runs_a_tool(tools: Sequence[Mapping[str, object]]) -> bool:
    """Whether LiteLLM itself would call one of these MCP tools and send the model its result."""
    mcp: Final = tuple(tool for tool in tools if tool.get("type") == "mcp")
    if not mcp:
        return False
    from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler

    return any(await LiteLLM_Proxy_MCP_Handler.routes_through_gateway(mcp))


def _offered_tools(payload: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    """Every tool a request defines: in `tools`, and in the `input` items that add or replace tools."""
    from litellm.litellm_core_utils.prompt_templates.file_id_utils import configuration_update_tool_definitions
    from litellm.responses.additional_tools import additional_tools_in_input

    listed: Final = (
        *(as_array(payload.get("tools")) or ()),
        *additional_tools_in_input(payload.get("input")),
        *configuration_update_tool_definitions(payload.get("input")),
    )
    return tuple(filter(None, map(as_object, listed)))


def _run_by_this_proxy(payload: Mapping[str, object], tools: Sequence[Mapping[str, object]]) -> str | None:
    """A tool of this request that LiteLLM itself would run, sending the model its result unchecked."""
    from litellm.integrations.code_interpreter_interception.handler import CodeInterpreterInterceptionLogger
    from litellm.integrations.websearch_interception.handler import WebSearchInterceptionLogger
    from litellm.integrations.websearch_interception.tools import (
        is_web_search_tool,
        is_web_search_tool_chat_completion,
        is_web_search_tool_responses,
    )
    from litellm.llms.litellm_proxy.skills.constants import LITELLM_SKILL_ID_PREFIX

    configured: Final = litellm.logging_callback_manager.callback_is_active
    types: Final = tuple(tool.get("type") for tool in tools)
    if "file_search" in types:
        return "the `file_search` tool"
    if payload.get("vector_store_ids") or any(tool.get("vector_store_ids") for tool in tools):
        return "a vector store search"
    searches: Final = (is_web_search_tool, is_web_search_tool_chat_completion, is_web_search_tool_responses)
    if configured(WebSearchInterceptionLogger) and (
        payload.get("web_search_options") is not None or any(any(map(search, tools)) for search in searches)
    ):
        return "web search"
    if configured(CodeInterpreterInterceptionLogger) and "code_interpreter" in types:
        return "the `code_interpreter` tool"
    container: Final = as_object(payload.get("container"))
    skills: Final = tuple(map(as_object, as_array(container.get("skills")) or ())) if container else ()
    named: Final = tuple((as_object(tool.get("function")) or tool).get("name") for tool in tools)
    if "litellm_code_execution" in named or any(
        skill and str(skill.get("skill_id")).startswith(LITELLM_SKILL_ID_PREFIX) for skill in skills
    ):
        return "a LiteLLM skill"
    return None


async def refused_run(payload: Mapping[str, object]) -> str | None:
    """Why LiteLLM running something for this payload, and sending the model its result, refuses the request."""
    if ran := _run_by_this_proxy(payload, tools := _offered_tools(payload)):
        return f"this proxy would run {ran} itself and send the model a result it cannot check"
    if await _proxy_runs_a_tool(tools):
        return "it cannot check the results of MCP tools this proxy runs itself"
    return None


def _from_websocket(data: Mapping[str, object]) -> bool:
    """LiteLLM writes the URL into its own metadata. A socket forwards only some of what a guardrail rewrites."""
    holders: Final = (as_object(data.get(name)) for name in ("metadata", "litellm_metadata"))
    return any(holder and _stamped(holder) and str(holder.get("endpoint")).startswith("ws") for holder in holders)


async def refused_form(data: MutableRequest) -> str | None:
    """Why a request of a form that cannot be checked is refused, before anything reaches the API."""
    if _from_websocket(data):
        return "it does not check the WebSocket form of /v1/responses (use HTTP)"
    sent: Final = data.get("extra_body")
    extra: Final = as_object(sent)
    if sent is not None and extra is None:
        return "it takes `extra_body` only as an object"
    taken: Final = sorted((_control_params() | {"extra_body"}).intersection(extra or ()))
    if taken:
        return f"it does not take `extra_body.{taken[0]}`"
    for payload in filter(None, (data, extra)):
        for name, instead in _REFUSED_FIELDS.items():
            if payload.get(name) is not None:
                return f"it does not take `{name}` ({instead})"
        if _has_key(payload, ("domain_secrets",)):
            return "it does not take `domain_secrets`, which are credentials"
        if _has_key(payload.get("data_sources"), _DATA_SOURCE_KEYS):
            return "it does not take `data_sources` with keys"
        if reason := await refused_run(payload):
            return reason
    return None


def locate(data: MutableRequest, key_hash: str | None) -> Sequence[tuple[int, str, Callable[[str], None]]]:
    """Every text of a request and who wrote it: the application's first, the caller's in request order."""
    # `user` holding the key hash is LiteLLM's own stamp; metadata is read by `_metadata_nodes`
    stamped: Final = ("metadata",) if key_hash is None else ("metadata", "user")
    request: Final = _Node(data, _no_write, "request", PRIVILEGED)
    roots: Final = itertools.chain(_children(request, _owned_params().union(stamped)), _metadata_nodes(data))
    found: Final = tuple(itertools.chain.from_iterable(map(_strings, roots)))
    order: Final = (PRIVILEGED, _SEALED, VISIBLE)
    return tuple(
        (node.sink, str(node.value), node.write)
        for node in sorted(found, key=lambda node: order.index(min(node.sink, VISIBLE)))
    )


def _no_write(_: object) -> None:
    """The request itself is never replaced, only what it holds."""
