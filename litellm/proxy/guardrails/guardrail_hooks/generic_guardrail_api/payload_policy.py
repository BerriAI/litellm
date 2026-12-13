"""What the Generic Guardrail API endpoint is sent, and what it may write back.

Shaping is lossy, so every shaped payload carries a ``PayloadLoss``. Caller content the
guardrail did not see in full is never replaced by the guardrail's response.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.constants import GENERIC_GUARDRAIL_MEDIA_OMITTED_PLACEHOLDER
from litellm.llms.base_llm.guardrail_translation.utils import unappliable_request_rewrite
from litellm.proxy.guardrails._content_utils import json_contained_in, map_messages_media_data, media_part_data
from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api.config_parsing import config_strings
from litellm.types.llms.openai import AllMessageValues
from litellm.types.proxy.guardrails.guardrail_hooks.generic_guardrail_api import (
    GenericGuardrailAPIRequest,
    GenericGuardrailAPIResponse,
    GuardrailToolParam,
    structured_messages_from_response,
)

PROTECTED_PAYLOAD_FIELDS: Final = frozenset({"input_type", "litellm_call_id"})

_BOOL: Final = TypeAdapter(bool)
_ANY: Final = TypeAdapter(object)
_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_PARTS: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])


@dataclass(frozen=True, slots=True)
class GenericGuardrailUnappliableRewrite:
    pass


GENERIC_GUARDRAIL_UNAPPLIABLE_REWRITE: Final = GenericGuardrailUnappliableRewrite()


@dataclass(frozen=True, slots=True)
class PayloadPolicy:
    send_images: bool = True
    exclude_fields: frozenset[str] = frozenset()

    @property
    def omitted_fields(self) -> frozenset[str]:
        return self.exclude_fields if self.send_images else self.exclude_fields | frozenset(("images",))

    @property
    def shapes_messages(self) -> bool:
        return not self.send_images

    @property
    def is_lossy(self) -> bool:
        return bool(self.omitted_fields)


@dataclass(frozen=True, slots=True)
class PayloadLoss:
    altered_message_indices: frozenset[int] = frozenset()
    texts_omitted: bool = False
    messages_omitted: bool = False
    images_omitted: bool = False
    tools_omitted: bool = False
    tool_calls_omitted: bool = False


@dataclass(frozen=True, slots=True)
class ShapedPayload:
    body: dict[str, JsonValue]  # mutable-ok: the HTTP client takes the POST body as a dict
    sent_messages: Sequence[AllMessageValues] | None
    loss: PayloadLoss


@dataclass(frozen=True, slots=True)
class AcceptedRewrites:
    texts: list[str] | None  # mutable-ok: guardrail inputs take a list
    images: list[str] | None  # mutable-ok: guardrail inputs take a list
    tools: list[GuardrailToolParam] | None  # mutable-ok: guardrail inputs take a list
    tool_calls: object
    rows: Sequence[AllMessageValues] | None
    refused_any: bool


def resolve_payload_policy(
    *,
    send_images: object,
    exclude_payload_fields: object,
    guardrail_name: str | None,
) -> PayloadPolicy:
    policy: Final = PayloadPolicy(
        send_images=_send_images(send_images),
        exclude_fields=_resolve_exclude_fields(
            config_strings(
                exclude_payload_fields, option_name="exclude_payload_fields", fallback="Every field is sent"
            ),
            guardrail_name=guardrail_name,
        ),
    )
    if policy.is_lossy:
        verbose_proxy_logger.warning(
            "Generic Guardrail API (%s): %s are not sent to the guardrail, so it can only enforce on what it is "
            "sent, and it cannot rewrite what it did not see.",
            guardrail_name,
            sorted(policy.omitted_fields),
        )
    return policy


def _send_images(value: object) -> bool:
    if value is None:
        return True
    try:
        return _BOOL.validate_python(value)
    except ValidationError:
        verbose_proxy_logger.warning("Ignoring send_images=%r, expected a bool. Images are sent", value)
        return True


def _resolve_exclude_fields(raw: Sequence[str], *, guardrail_name: str | None) -> frozenset[str]:
    known: Final = frozenset(GenericGuardrailAPIRequest.model_fields)
    unknown: Final = tuple(field for field in raw if field not in known)
    if unknown:
        verbose_proxy_logger.warning(
            "Generic Guardrail API (%s): ignoring unknown exclude_payload_fields %s. Known fields: %s",
            guardrail_name,
            unknown,
            sorted(known),
        )
    protected: Final = tuple(field for field in raw if field in PROTECTED_PAYLOAD_FIELDS)
    if protected:
        verbose_proxy_logger.warning(
            "Generic Guardrail API (%s): exclude_payload_fields cannot drop %s, the guardrail needs them to "
            "interpret the payload; they are still sent.",
            guardrail_name,
            protected,
        )
    excludable: Final = known - PROTECTED_PAYLOAD_FIELDS
    return frozenset(field for field in raw if field in excludable)


def _omit_image(_url: str) -> str:
    return GENERIC_GUARDRAIL_MEDIA_OMITTED_PLACEHOLDER


def _content(row: Mapping[str, object]) -> object:
    return row.get("content")


def _part_list(value: object) -> tuple[object, ...] | None:
    return _PARTS.validate_python(value) if isinstance(value, (list, tuple)) else None


def _holds_placeholder(part: object) -> bool:
    return media_part_data(part) == GENERIC_GUARDRAIL_MEDIA_OMITTED_PLACEHOLDER


def _altered_message_indices(unshaped: JsonValue, sent: JsonValue) -> frozenset[int]:
    if not isinstance(unshaped, list) or not isinstance(sent, list):
        return frozenset()
    return frozenset(index for index, (row, sent_row) in enumerate(zip(unshaped, sent, strict=True)) if row != sent_row)


def shape_payload(dumped: Mapping[str, JsonValue], policy: PayloadPolicy) -> ShapedPayload:
    omitted: Final = policy.omitted_fields
    dumped_messages: Final = dumped.get("structured_messages")
    sent_messages: Final = (
        map_messages_media_data(dumped_messages, _omit_image) if policy.shapes_messages else dumped_messages
    )
    shaped: Final = MappingProxyType({**dumped, "structured_messages": sent_messages})
    return ShapedPayload(
        body={key: value for key, value in shaped.items() if key not in omitted},
        sent_messages=structured_messages_from_response(sent_messages),
        loss=PayloadLoss(
            altered_message_indices=_altered_message_indices(dumped_messages, sent_messages),
            texts_omitted="texts" in omitted,
            messages_omitted="structured_messages" in omitted,
            images_omitted="images" in omitted,
            tools_omitted="tools" in omitted,
            tool_calls_omitted="tool_calls" in omitted,
        ),
    )


def _log_refused(field: str, detail: str, guardrail_name: str | None) -> None:
    verbose_proxy_logger.warning(
        "Generic Guardrail API (%s): ignoring the returned %s, %s.", guardrail_name, field, detail
    )


def _refused(returned: object, *, field: str, omitted: bool, guardrail_name: str | None) -> bool:
    if not returned or not omitted:
        return False
    _log_refused(field, "it was not sent to the guardrail", guardrail_name)
    return True


def accepted_rewrites(
    response: GenericGuardrailAPIResponse, loss: PayloadLoss, *, guardrail_name: str | None
) -> AcceptedRewrites:
    refused: Final = MappingProxyType(
        {
            field: _refused(returned, field=field, omitted=omitted, guardrail_name=guardrail_name)
            for field, returned, omitted in (
                ("texts", response.texts, loss.texts_omitted),
                ("images", response.images, loss.images_omitted),
                ("tools", response.tools, loss.tools_omitted),
                ("tool_calls", response.tool_calls, loss.tool_calls_omitted),
                ("structured_messages", response.structured_messages, loss.messages_omitted),
            )
        }
    )
    return AcceptedRewrites(
        texts=None if refused["texts"] else response.texts or None,
        images=None if refused["images"] else response.images or None,
        tools=None if refused["tools"] else response.tools or None,
        tool_calls=None if refused["tool_calls"] else response.tool_calls or None,
        rows=None if refused["structured_messages"] else response.structured_messages or None,
        refused_any=any(refused.values()),
    )


def _changes(accepted: object, posted: JsonValue) -> bool:
    if accepted is None:
        return False
    returned: Final = _as_json(accepted)
    return not (json_contained_in(returned, posted) and json_contained_in(posted, returned))


def _as_json(value: object) -> JsonValue:
    return _JSON.validate_json(_ANY.dump_json(value))


def _adds_to(accepted: object, posted: JsonValue) -> bool:
    return accepted is not None and posted is not None and not json_contained_in(_as_json(accepted), posted)


def _only_drops_metadata_of(returned: object, sent: object) -> bool:
    returned_json: Final = _as_json(returned)
    sent_json: Final = _as_json(sent)
    return json_contained_in(returned_json, sent_json) and json_contained_in(
        _without_droppable_metadata(sent_json), returned_json
    )


def _without_droppable_metadata(part: JsonValue) -> JsonValue:
    if not isinstance(part, dict):
        return part
    return {
        key: _without_detail(value) if key == "image_url" else value
        for key, value in part.items()
        if key != "cache_control"
    }


def _without_detail(image_url: JsonValue) -> JsonValue:
    if not isinstance(image_url, dict):
        return image_url
    return {key: value for key, value in image_url.items() if key != "detail"}


def raise_if_intervention_was_refused(
    *,
    action: str,
    accepted: AcceptedRewrites,
    posted: Mapping[str, JsonValue],
    rows_written_back: bool,
    input_type: Literal["request", "response"],
    guardrail_name: str | None,
) -> None:
    """A guardrail whose only real rewrite went to a field it was not sent would otherwise let the request
    through unchanged, so it is rejected instead. An echo of what the guardrail was sent changes nothing, and
    neither do returned images, since no endpoint writes them back. Tools, tool calls, and rows count only when the
    endpoint posted them, so a tool or row added to something the guardrail was never shown cannot stand in for the refused
    rewrite."""
    if action != "GUARDRAIL_INTERVENED" or not accepted.refused_any:
        return
    posted_tools: Final = posted.get("tools")
    posted_tool_calls: Final = posted.get("tool_calls")
    applied: Final = (
        _changes(accepted.texts, posted.get("texts"))
        or (rows_written_back and _adds_to(accepted.rows, posted.get("structured_messages")))
        or (posted_tools is not None and _changes(accepted.tools, posted_tools))
        or (posted_tool_calls is not None and _changes(accepted.tool_calls, posted_tool_calls))
    )
    if not applied:
        raise unappliable_request_rewrite(guardrail_name, input_type=input_type)


def _omitted_image_count(content: object) -> int:
    parts: Final = _part_list(content)
    return 0 if parts is None else sum(1 for part in parts if _holds_placeholder(part))


def _restored_part(returned: object, caller: object, sent: object) -> object:
    if _only_drops_metadata_of(returned, sent):
        return caller
    return (
        GENERIC_GUARDRAIL_UNAPPLIABLE_REWRITE if _holds_placeholder(sent) or _holds_placeholder(returned) else returned
    )


def _restored_content(returned: object, caller: object, sent: object) -> object:
    if returned == sent:
        return caller
    returned_parts: Final = _part_list(returned)
    caller_parts: Final = _part_list(caller)
    sent_parts: Final = _part_list(sent)
    if returned_parts is None or caller_parts is None or sent_parts is None:
        return GENERIC_GUARDRAIL_UNAPPLIABLE_REWRITE
    if not len(returned_parts) == len(caller_parts) == len(sent_parts):
        return GENERIC_GUARDRAIL_UNAPPLIABLE_REWRITE
    parts: Final = tuple(_restored_part(*aligned) for aligned in zip(returned_parts, caller_parts, sent_parts))
    restored: Final = [part for part in parts if not isinstance(part, GenericGuardrailUnappliableRewrite)]
    return restored if len(restored) == len(parts) else GENERIC_GUARDRAIL_UNAPPLIABLE_REWRITE


def _restored_row(
    returned: AllMessageValues,
    caller: AllMessageValues,
    sent: AllMessageValues,
    *,
    altered: bool,
) -> Mapping[str, object] | GenericGuardrailUnappliableRewrite:
    if returned is caller:
        return caller
    returned_content: Final = _content(returned)
    caller_content: Final = _content(caller)
    if not altered:
        adds_placeholder: Final = _omitted_image_count(returned_content) > _omitted_image_count(caller_content)
        return GENERIC_GUARDRAIL_UNAPPLIABLE_REWRITE if adds_placeholder else returned
    content: Final = _restored_content(returned_content, caller_content, _content(sent))
    if isinstance(content, GenericGuardrailUnappliableRewrite):
        return GENERIC_GUARDRAIL_UNAPPLIABLE_REWRITE
    return {**returned, "content": content}


def restore_unseen_rows(
    *,
    rows: tuple[AllMessageValues, ...] | None,
    caller: Sequence[AllMessageValues] | None,
    sent: Sequence[AllMessageValues] | None,
    loss: PayloadLoss,
    guardrail_name: str | None,
    input_type: Literal["request", "response"],
) -> tuple[AllMessageValues, ...] | None:
    """At a row the guardrail saw only in part, accept its rewrite only where the parts line up, and put the
    caller's image back into each part that still holds the placeholder. Anything else blocks the request,
    since keeping the caller's row would silently drop the guardrail's rewrite."""
    altered: Final = loss.altered_message_indices
    if rows is None or not altered:
        return rows
    if caller is None or sent is None or not len(rows) == len(caller) == len(sent):
        raise unappliable_request_rewrite(guardrail_name, input_type=input_type)
    restored: Final = tuple(
        _restored_row(row, caller_row, sent_row, altered=index in altered)
        for index, (row, caller_row, sent_row) in enumerate(zip(rows, caller, sent))
    )
    accepted: Final = structured_messages_from_response(
        [row for row in restored if not isinstance(row, GenericGuardrailUnappliableRewrite)]
    )
    if accepted is None or len(accepted) != len(restored):
        raise unappliable_request_rewrite(guardrail_name, input_type=input_type)
    return tuple(accepted)
