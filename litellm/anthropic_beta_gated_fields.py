"""Body fields that an ``anthropic-beta`` value gates.

``anthropic_beta_headers_config.json`` says which beta each provider leg
carries. When a leg drops a beta, the request fields that beta unlocks
would make the provider 400. Under ``drop_params`` the same request degrades on
that leg by dropping those fields too; without it the request goes out as sent
and the provider answers its own 400, like any unsupported param. Every helper
here is copy-on-write: the caller's containers are returned untouched when
nothing is stripped, and a shallow copy is returned otherwise, so a fallback
leg still sends the full request.
"""

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.types.llms.anthropic import (
    ANTHROPIC_BETA_HEADER_VALUES,
    ANTHROPIC_MID_CONVERSATION_OUTPUT_CONFIG_BETA_HEADER,
    ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER,
    ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
    ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER,
)

ANTHROPIC_MID_CONVERSATION_SYSTEM_CLEAR_AT_BETA_HEADER: Final = "mid-conversation-system-clear-at-2026-08-21"
ANTHROPIC_INLINE_TOOLS_BETA_HEADER: Final = "inline-tools-2026-09-15"
ANTHROPIC_SERVER_SIDE_FALLBACK_2026_06_01_BETA_HEADER: Final = "server-side-fallback-2026-06-01"
ANTHROPIC_SERVER_SIDE_FALLBACK_2026_07_01_BETA_HEADER: Final = "server-side-fallback-2026-07-01"

THINKING_BLOCK_BINDING: Final = "thinking.block_binding"
THINKING_DISPLAY_UPDATES: Final = "thinking.display=updates"
SYSTEM_CLEAR_AT: Final = "messages[].system.clear_at"
SYSTEM_OUTPUT_CONFIG: Final = "messages[].system.output_config"
SYSTEM_OUTPUT_CONFIG_WITHOUT_PER_TURN_EFFORT: Final = (
    "messages[].system.output_config (the model lacks supports_per_turn_effort)"
)
SYSTEM_TOOL_CHANGES: Final = "messages[].system.content[].tool_addition|tool_removal"
SYSTEM_MESSAGE_EMPTIED: Final = "messages[].system (emptied by the strip)"
FALLBACKS: Final = "fallbacks"

_TOOL_CHANGE_BLOCK_TYPES: Final = frozenset({"tool_addition", "tool_removal"})

BETA_GATED_FIELDS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER: (THINKING_BLOCK_BINDING,),
        ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER: (THINKING_DISPLAY_UPDATES,),
        ANTHROPIC_MID_CONVERSATION_SYSTEM_CLEAR_AT_BETA_HEADER: (SYSTEM_CLEAR_AT,),
        ANTHROPIC_MID_CONVERSATION_OUTPUT_CONFIG_BETA_HEADER: (SYSTEM_OUTPUT_CONFIG,),
        ANTHROPIC_BETA_HEADER_VALUES.PER_TURN_CONTROL_2026_07_01.value: (SYSTEM_OUTPUT_CONFIG,),
        ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER: (SYSTEM_TOOL_CHANGES,),
        ANTHROPIC_INLINE_TOOLS_BETA_HEADER: (SYSTEM_TOOL_CHANGES,),
        ANTHROPIC_SERVER_SIDE_FALLBACK_2026_06_01_BETA_HEADER: (FALLBACKS,),
        ANTHROPIC_SERVER_SIDE_FALLBACK_2026_07_01_BETA_HEADER: (FALLBACKS,),
    }
)


def _betas_unlocking(field: str) -> frozenset[str]:
    return frozenset(beta for beta, fields in BETA_GATED_FIELDS.items() if field in fields)


_FIELD_BETAS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        field: _betas_unlocking(field) for fields in BETA_GATED_FIELDS.values() for field in fields
    }  # comprehension-ok: flattening the beta-to-fields map into a field-to-betas index
)


def field_is_gated(field: str, active_betas: Set[str]) -> bool:
    """True when no active beta unlocks ``field``, so the field must be stripped."""
    return _FIELD_BETAS[field].isdisjoint(active_betas)


_MAPPING_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_SEQUENCE_ADAPTER: Final = TypeAdapter(tuple[object, ...])
_HEADERS_ADAPTER: Final = TypeAdapter(Mapping[str, str])


def _as_mapping(value: object) -> Mapping[str, object] | None:
    try:
        return _MAPPING_ADAPTER.validate_python(value, strict=True)
    except ValidationError:
        return None


def _as_sequence(value: object) -> tuple[object, ...] | None:
    try:
        return _SEQUENCE_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _is_tool_change_block(block: object) -> bool:
    mapping: Final = _as_mapping(block)
    block_type: Final = mapping.get("type") if mapping is not None else None
    return isinstance(block_type, str) and block_type in _TOOL_CHANGE_BLOCK_TYPES


def _header_beta_values(headers: Mapping[str, str]) -> frozenset[str]:
    joined: Final = ",".join(value for key, value in headers.items() if key.lower() == "anthropic-beta")
    return frozenset(piece.strip() for piece in joined.split(",") if piece.strip())


def _validated_headers(headers: object) -> Mapping[str, str]:
    try:
        return _HEADERS_ADAPTER.validate_python(headers)
    except ValidationError:
        return MappingProxyType({})


def active_beta_values(headers: object, body_betas: object = ()) -> frozenset[str]:
    """The ``anthropic-beta`` values a request will send: the comma-joined header (key matched
    case-insensitively) plus the body's ``anthropic_beta`` list on legs that carry betas in the body."""
    body_values: Final = _as_sequence(body_betas) or ()
    body_betas_as_strings: Final = frozenset(beta for beta in body_values if isinstance(beta, str))
    return _header_beta_values(_validated_headers(headers)) | body_betas_as_strings


def _scoped_extra_headers(provider_specific_header: object) -> tuple[object, ...]:
    entry: Final = _as_mapping(provider_specific_header)
    if entry is not None:
        return (entry.get("extra_headers"),)
    entries: Final = _as_sequence(provider_specific_header) or ()
    return tuple((_as_mapping(scoped) or {}).get("extra_headers") for scoped in entries)


def _beta_strings(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    return tuple(entry for entry in _as_sequence(value) or () if isinstance(entry, str))


def _caller_header_betas(headers: object) -> frozenset[str]:
    mapping: Final = _as_mapping(headers) or MappingProxyType({})
    joined: Final = ",".join(
        ",".join(_beta_strings(value)) for key, value in mapping.items() if key.lower() == "anthropic-beta"
    )
    return frozenset(piece.strip() for piece in joined.split(",") if piece.strip())


def request_beta_values(request: Mapping[str, object], client_headers: object = None) -> frozenset[str]:
    header_sources: Final = (
        request.get("extra_headers"),
        request.get("headers"),
        *_scoped_extra_headers(request.get("provider_specific_header")),
        client_headers,
    )
    return active_beta_values({}, request.get("anthropic_beta") or ()).union(
        *(_caller_header_betas(headers) for headers in header_sources)
    )


def fallbacks_unlocked(request: Mapping[str, object], client_headers: object = None) -> bool:
    return not field_is_gated(FALLBACKS, request_beta_values(request, client_headers))


SERVER_SIDE_FALLBACKS: Final = "_anthropic_server_side_fallbacks"


def split_server_side_fallbacks(request: Mapping[str, object], client_headers: object = None) -> Mapping[str, object]:
    """Decides once whose list ``fallbacks`` is. With a beta that unlocks it, the request's own list moves to
    ``SERVER_SIDE_FALLBACKS`` (None when the request has none), so a ``fallbacks`` added later, such as a key's
    router settings, stays LiteLLM's own. A request already decided is returned as it is."""
    if SERVER_SIDE_FALLBACKS in request or not fallbacks_unlocked(request, client_headers):
        return request
    return {
        **{key: value for key, value in request.items() if key != FALLBACKS},
        SERVER_SIDE_FALLBACKS: request.get(FALLBACKS),
    }


def decide_server_side_fallbacks(request: Mapping[str, object], client_headers: object) -> Mapping[str, object]:
    """The proxy's decision for a client's body, made before a pre-call hook can add a beta: with a beta that
    unlocks it, the client's ``fallbacks`` is Anthropic's list. Otherwise ``fallbacks`` stays LiteLLM's, and a
    ``SERVER_SIDE_FALLBACKS`` the client sent is checked as the Anthropic list it asks for."""
    if fallbacks_unlocked(request, client_headers) and FALLBACKS in request:
        return {
            **{key: value for key, value in request.items() if key not in (FALLBACKS, SERVER_SIDE_FALLBACKS)},
            SERVER_SIDE_FALLBACKS: request[FALLBACKS],
        }
    return {**request, SERVER_SIDE_FALLBACKS: request.get(SERVER_SIDE_FALLBACKS)}


def server_side_fallbacks(request: Mapping[str, object]) -> object:
    return request.get(SERVER_SIDE_FALLBACKS)


def without_server_side_fallbacks(request: Mapping[str, object]) -> Mapping[str, object]:
    if request.get(SERVER_SIDE_FALLBACKS) is None:
        return request
    return {**request, SERVER_SIDE_FALLBACKS: None}


@dataclass(frozen=True, slots=True)
class StrippedThinking:
    thinking: object
    stripped: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StrippedMessages:
    messages: Sequence[object]
    stripped: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StrippedRequest:
    request: Mapping[str, object]
    stripped: tuple[str, ...]


def strip_beta_gated_thinking(thinking: object, active_betas: Set[str], *, drop_params: object) -> StrippedThinking:
    """Drop ``thinking`` sub-fields whose beta is absent. Returns the same object when nothing is gated."""
    mapping: Final = _as_mapping(thinking)
    if mapping is None or not drops_unsupported_params(drop_params):
        return StrippedThinking(thinking=thinking, stripped=())
    binding_gated: Final = "block_binding" in mapping and field_is_gated(THINKING_BLOCK_BINDING, active_betas)
    display_gated: Final = mapping.get("display") == "updates" and field_is_gated(
        THINKING_DISPLAY_UPDATES, active_betas
    )
    if not binding_gated and not display_gated:
        return StrippedThinking(thinking=thinking, stripped=())
    gated_keys: Final = frozenset(
        {*(("block_binding",) if binding_gated else ()), *(("display",) if display_gated else ())}
    )
    stripped: Final = (
        *((THINKING_BLOCK_BINDING,) if binding_gated else ()),
        *((THINKING_DISPLAY_UPDATES,) if display_gated else ()),
    )
    return StrippedThinking(
        thinking={key: value for key, value in mapping.items() if key not in gated_keys},
        stripped=stripped,
    )


def _strip_beta_gated_system_message(
    message: Mapping[str, object], active_betas: Set[str], *, supports_per_turn_effort: bool
) -> StrippedMessages:
    """One mid-conversation ``role: system`` message. ``messages`` holds the rewritten message, or nothing
    when the strip left it with neither content nor ``output_config``, since such a system turn is itself a 400.
    A beta only says the provider takes its name, so ``output_config`` also goes when the model itself
    does not take per-turn effort."""
    clear_at_gated: Final = "clear_at" in message and field_is_gated(SYSTEM_CLEAR_AT, active_betas)
    output_config_beta_gated: Final = "output_config" in message and field_is_gated(SYSTEM_OUTPUT_CONFIG, active_betas)
    output_config_gated: Final = "output_config" in message and (
        output_config_beta_gated or not supports_per_turn_effort
    )
    content: Final = message.get("content")
    blocks: Final = _as_sequence(content) if not isinstance(content, str) else None
    tool_changes_gated: Final = (
        blocks is not None
        and any(_is_tool_change_block(block) for block in blocks)
        and field_is_gated(SYSTEM_TOOL_CHANGES, active_betas)
    )
    if not clear_at_gated and not output_config_gated and not tool_changes_gated:
        return StrippedMessages(messages=(message,), stripped=())
    kept_content: Final[object] = (
        [block for block in blocks if not _is_tool_change_block(block)]
        if tool_changes_gated and blocks is not None
        else content
    )
    gated_keys: Final = frozenset(
        {*(("clear_at",) if clear_at_gated else ()), *(("output_config",) if output_config_gated else ())}
    )
    rewritten: Final = {
        key: (kept_content if key == "content" else value) for key, value in message.items() if key not in gated_keys
    }
    stripped: Final = (
        *((SYSTEM_CLEAR_AT,) if clear_at_gated else ()),
        *((SYSTEM_OUTPUT_CONFIG,) if output_config_beta_gated else ()),
        *(
            (SYSTEM_OUTPUT_CONFIG_WITHOUT_PER_TURN_EFFORT,)
            if output_config_gated and not output_config_beta_gated
            else ()
        ),
        *((SYSTEM_TOOL_CHANGES,) if tool_changes_gated else ()),
    )
    if kept_content in (None, "", []) and "output_config" not in rewritten:
        return StrippedMessages(messages=(), stripped=(*stripped, SYSTEM_MESSAGE_EMPTIED))
    return StrippedMessages(messages=(rewritten,), stripped=stripped)


def _strip_beta_gated_message(
    message: object, active_betas: Set[str], *, supports_per_turn_effort: bool
) -> StrippedMessages:
    mapping: Final = _as_mapping(message)
    if mapping is None or mapping.get("role") != "system":
        return StrippedMessages(messages=(message,), stripped=())
    return _strip_beta_gated_system_message(mapping, active_betas, supports_per_turn_effort=supports_per_turn_effort)


def _ends_on_assistant(messages: Sequence[object]) -> bool:
    last: Final = _as_mapping(messages[-1]) if messages else None
    return last is not None and last.get("role") == "assistant"


def strip_beta_gated_system_messages(
    messages: Sequence[object], active_betas: Set[str], *, drop_params: object, supports_per_turn_effort: bool = True
) -> StrippedMessages:
    """Drop the gated fields of every mid-conversation ``role: system`` message. Returns the same
    sequence when nothing is gated, or when dropping an emptied system turn would leave the conversation
    ending on an assistant turn, which the model would read as a prefill to continue."""
    if not drops_unsupported_params(drop_params):
        return StrippedMessages(messages=messages, stripped=())
    per_message: Final = tuple(
        _strip_beta_gated_message(message, active_betas, supports_per_turn_effort=supports_per_turn_effort)
        for message in messages
    )
    stripped: Final = tuple(
        name for result in per_message for name in result.stripped
    )  # comprehension-ok: flattening per-message strip reports
    if not stripped:
        return StrippedMessages(messages=messages, stripped=())
    kept: Final = [
        message for result in per_message for message in result.messages
    ]  # comprehension-ok: flattening per-message results
    if _ends_on_assistant(kept) and not _ends_on_assistant(messages):
        return StrippedMessages(messages=messages, stripped=())
    return StrippedMessages(messages=kept, stripped=stripped)


def strip_beta_gated_request_fields(
    request: Mapping[str, object], active_betas: Set[str], *, drop_params: object, supports_per_turn_effort: bool = True
) -> StrippedRequest:
    """Apply every strip to an Anthropic ``/v1/messages`` shaped body. Returns the same mapping when
    nothing is gated, otherwise a shallow copy with ``thinking`` and ``messages`` replaced and ``fallbacks`` dropped."""
    thinking: Final = strip_beta_gated_thinking(request.get("thinking"), active_betas, drop_params=drop_params)
    messages: Final = request.get("messages")
    message_sequence: Final = _as_sequence(messages) if not isinstance(messages, str) else None
    system_messages: Final = (
        strip_beta_gated_system_messages(
            message_sequence, active_betas, drop_params=drop_params, supports_per_turn_effort=supports_per_turn_effort
        )
        if message_sequence is not None
        else StrippedMessages(messages=(), stripped=())
    )
    fallbacks_gated: Final = (
        FALLBACKS in request and drops_unsupported_params(drop_params) and field_is_gated(FALLBACKS, active_betas)
    )
    stripped: Final = (*thinking.stripped, *system_messages.stripped, *((FALLBACKS,) if fallbacks_gated else ()))
    if not stripped:
        return StrippedRequest(request=request, stripped=())
    rewritten: Final = {
        **{key: value for key, value in request.items() if not (fallbacks_gated and key == FALLBACKS)},
        **({"thinking": thinking.thinking} if thinking.stripped else {}),
        **({"messages": system_messages.messages} if system_messages.stripped else {}),
    }
    return StrippedRequest(request=rewritten, stripped=stripped)


@dataclass(frozen=True, slots=True)
class StrippedNativeRequest:
    thinking: object
    thinking_stripped: bool
    messages: Sequence[object]
    messages_stripped: bool
    fallbacks_stripped: bool
    stripped: tuple[str, ...]


def unstripped_native_request(optional_params: object, messages: object) -> StrippedNativeRequest:
    """The identity result for legs that strip later, once their final ``anthropic_beta`` list exists."""
    params: Final = _as_mapping(optional_params) or MappingProxyType({})
    message_sequence: Final = _as_sequence(messages) if not isinstance(messages, str) else None
    return StrippedNativeRequest(
        thinking=params.get("thinking"),
        thinking_stripped=False,
        messages=message_sequence if message_sequence is not None else (),
        messages_stripped=False,
        fallbacks_stripped=False,
        stripped=(),
    )


def strip_beta_gated_fallbacks(
    headers: object, optional_params: object, messages: object, *, drop_params: object
) -> StrippedNativeRequest:
    """The seam on legs with no row in ``anthropic_beta_headers_config.json``. Their filter drops every beta, so
    which thinking or system fields fail is unknown, but ``fallbacks``, which only its beta unlocks, does."""
    unstripped: Final = unstripped_native_request(optional_params, messages)
    params: Final = _as_mapping(optional_params) or MappingProxyType({})
    gated: Final = (
        drops_unsupported_params(drop_params)
        and FALLBACKS in params
        and field_is_gated(FALLBACKS, active_beta_values(headers))
    )
    return replace(unstripped, fallbacks_stripped=True, stripped=(FALLBACKS,)) if gated else unstripped


def strip_beta_gated_native_request(
    headers: object,
    optional_params: object,
    messages: object,
    *,
    body_betas: object = (),
    drop_params: object,
    supports_per_turn_effort: bool = True,
) -> StrippedNativeRequest:
    """The ``/v1/messages`` seam, fed the final (already filtered) headers, the final body ``anthropic_beta``
    list on legs that carry betas in the body, plus the body parts it may rewrite."""
    if not drops_unsupported_params(drop_params):
        return unstripped_native_request(optional_params, messages)
    active_betas: Final = active_beta_values(headers, body_betas)
    params: Final = _as_mapping(optional_params) or MappingProxyType({})
    thinking: Final = strip_beta_gated_thinking(params.get("thinking"), active_betas, drop_params=drop_params)
    message_sequence: Final = _as_sequence(messages) if not isinstance(messages, str) else None
    system_messages: Final = (
        strip_beta_gated_system_messages(
            message_sequence, active_betas, drop_params=drop_params, supports_per_turn_effort=supports_per_turn_effort
        )
        if message_sequence is not None
        else StrippedMessages(messages=(), stripped=())
    )
    fallbacks_gated: Final = FALLBACKS in params and field_is_gated(FALLBACKS, active_betas)
    return StrippedNativeRequest(
        thinking=thinking.thinking,
        thinking_stripped=bool(thinking.stripped),
        messages=system_messages.messages,
        messages_stripped=bool(system_messages.stripped),
        fallbacks_stripped=fallbacks_gated,
        stripped=(*thinking.stripped, *system_messages.stripped, *((FALLBACKS,) if fallbacks_gated else ())),
    )


def log_beta_gated_strips(stripped: Sequence[str], model: str | None, provider: str) -> None:
    if not stripped:
        return
    described: Final = ", ".join(
        f"{field} (unlocked by anthropic-beta {' or '.join(sorted(_FIELD_BETAS[field]))})"
        if field in _FIELD_BETAS
        else field
        for field in sorted(set(stripped))
    )
    verbose_logger.warning(
        "Dropped %s for model=%s provider=%s because drop_params is on and the provider would reject them on "
        "this request, since this provider leg does not send that anthropic-beta (see "
        "anthropic_beta_headers_config.json), since the model turns mid-conversation system messages into user "
        "messages, or since the model is not flagged supports_per_turn_effort (set it in the deployment's "
        "model_info if this model does take output_config on a message).",
        described,
        model,
        provider,
    )


def strip_beta_gated_request_body(
    request: Mapping[str, object],
    headers: object,
    *,
    drop_params: object,
    model: str | None,
    provider: str,
    supports_per_turn_effort: bool = True,
) -> Mapping[str, object]:
    gated: Final = strip_beta_gated_request_fields(
        request,
        active_beta_values(headers, request.get("anthropic_beta") or ()),
        drop_params=drop_params,
        supports_per_turn_effort=supports_per_turn_effort,
    )
    log_beta_gated_strips(gated.stripped, model=model, provider=provider)
    return gated.request
