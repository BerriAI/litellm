"""
A2A Protocol Handler for Unified Guardrails

This module provides guardrail translation support for A2A (Agent-to-Agent) Protocol.
It handles both JSON-RPC 2.0 input requests and output responses, extracting text
from message parts and applying guardrails.

A2A Protocol Format:
- Input: JSON-RPC 2.0 with params.message.parts containing text parts
- Output: JSON-RPC 2.0 with result containing message/artifact parts
"""

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import accumulate, chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Optional, Protocol, runtime_checkable

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    clear_masked_entity_counts,
    fold_guardrail_log_entries,
    guardrail_log_entries,
    guardrail_log_entries_since,
)
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    has_attributes,
    loads_json_object,
    require_attributes,
    subscript,
)
from litellm.litellm_core_utils.prompt_templates.common_utils import convert_content_list_to_str
from litellm.llms.a2a.common_utils import is_a2a_text_part, unwrap_a2a_v1_envelope
from litellm.llms.base_llm.guardrail_translation.base_translation import (
    BaseTranslation,
    StreamingScanKey,
    StreamTransformSink,
)
from litellm.llms.base_llm.guardrail_translation.utils import unappliable_request_rewrite
from litellm.types.llms.openai import ChatCompletionUserMessage
from litellm.types.proxy.guardrails.guardrail_hooks.generic_guardrail_api import structured_messages_from_response
from litellm.types.utils import GenericGuardrailAPIInputs, StandardLoggingGuardrailInformation

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_UNSUPPORTED_RESPONSE: Final = object()


class _ModelDumpable(Protocol):
    def model_dump(self) -> object: ...


class _ResultLookup(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


@runtime_checkable
class _SupportsSetItem(Protocol):
    def __setitem__(self, key: str, value: object, /) -> None: ...


@runtime_checkable
class _SupportsPop(Protocol):
    def pop(self, index: int, /) -> object: ...


@runtime_checkable
class _SupportsResultAssign(Protocol):
    result: object


def _item_assignment_target(value: object) -> _SupportsSetItem:
    if isinstance(value, _SupportsSetItem):
        return value
    raise TypeError(f"'{type(value).__name__}' object does not support item assignment")


def _write_back_result(
    response: object,
    response_dict: _ResultLookup,
    result: Mapping[str, object],
) -> None:
    _item_assignment_target(response_dict)["result"] = result
    if not isinstance(response, dict) and isinstance(response, _SupportsResultAssign):
        response.result = result  # rebind-ok: mutates response.result for callers ignoring return value


def _response_payload(response: object) -> object:
    if has_attributes(response, _ModelDumpable, "model_dump"):
        return response.model_dump()
    if isinstance(response, dict):
        return response
    return _UNSUPPORTED_RESPONSE


def _path_step(current: object, key: str) -> object:
    return subscript(current, int(key) if key.isdigit() else key)


@dataclass(frozen=True, slots=True)
class _TextPart:
    text: str
    parts_path: tuple[str, ...]
    index: int
    stream_key: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _StreamedTextPart:
    result: Mapping[str, object]
    part: _TextPart
    rewritable: bool


def _part_text(part: object) -> str:
    fields: Final = as_str_mapping(part)
    if fields is None or not is_a2a_text_part(fields):
        return ""
    text: Final = fields.get("text")
    return text if isinstance(text, str) else ""


def _text_parts(container: object, parts_path: tuple[str, ...], stream_key: tuple[str, ...]) -> tuple[_TextPart, ...]:
    fields: Final = as_str_mapping(container)
    parts: Final = as_object_list(fields.get("parts")) if fields is not None else None
    texts: Final = tuple(_part_text(part) for part in parts or ())
    return tuple(
        _TextPart(text=text, parts_path=parts_path, index=index, stream_key=stream_key)
        for index, text in enumerate(texts)
        if text
    )


def _artifact_key(artifact: object, fallback: str) -> tuple[str, ...]:
    fields: Final = as_str_mapping(artifact)
    artifact_id: Final = None if fields is None else fields.get("artifactId", fields.get("artifact_id"))
    return ("artifact", artifact_id if isinstance(artifact_id, str) else fallback)


def _task_body_text_parts(body: Mapping[str, object], prefix: tuple[str, ...]) -> tuple[_TextPart, ...]:
    status: Final = as_str_mapping(body.get("status"))
    artifact: Final = body.get("artifact")
    artifacts: Final = as_object_list(body.get("artifacts")) or ()
    history: Final = as_object_list(body.get("history")) or ()
    return (
        *_text_parts(body, (*prefix, "parts"), ("message",)),
        *_text_parts(body.get("message"), (*prefix, "message", "parts"), ("message",)),
        *_text_parts(artifact, (*prefix, "artifact", "parts"), _artifact_key(artifact, "")),
        *_text_parts(
            None if status is None else status.get("message"), (*prefix, "status", "message", "parts"), ("status",)
        ),
        *chain.from_iterable(
            _text_parts(artifact, (*prefix, "artifacts", str(index), "parts"), _artifact_key(artifact, str(index)))
            for index, artifact in enumerate(artifacts)
        ),
        *chain.from_iterable(
            _text_parts(msg, (*prefix, "history", str(index), "parts"), ("history", str(index)))
            for index, msg in enumerate(history)
        ),
    )


def _result_text_parts(result: Mapping[str, object]) -> tuple[_TextPart, ...]:
    prefix, body = unwrap_a2a_v1_envelope(result)
    tasks: Final = as_object_list(body.get("tasks")) or ()
    return (
        *_task_body_text_parts(body, prefix),
        *chain.from_iterable(
            _task_body_text_parts(task_map, (*prefix, "tasks", str(index)))
            for index, task in enumerate(tasks)
            if (task_map := as_str_mapping(task)) is not None
        ),
    )


def _containers(text_parts: tuple[_TextPart, ...]) -> tuple[tuple[_TextPart, ...], ...]:
    paths: Final = tuple(dict.fromkeys(text_part.parts_path for text_part in text_parts))
    return tuple(tuple(text_part for text_part in text_parts if text_part.parts_path == path) for path in paths)


def _separator(text_parts: Sequence[_TextPart]) -> str:
    return "" if text_parts and text_parts[0].stream_key[0] == "artifact" else "\n"


def _joined_text(text_parts: Sequence[_TextPart]) -> str:
    return _separator(text_parts).join(text_part.text for text_part in text_parts)


def _first_part_takes_all(text: str, part_count: int) -> tuple[str, ...]:
    return (text, *("" for _ in range(part_count - 1)))


def _split_back(text_parts: Sequence[_TextPart], text: str) -> tuple[str, ...]:
    line_counts: Final = tuple(text_part.text.count("\n") + 1 for text_part in text_parts)
    lines: Final = text.split("\n")
    if _separator(text_parts) != "\n" or len(lines) != sum(line_counts):
        return _first_part_takes_all(text, len(text_parts))
    return tuple(
        "\n".join(lines[end - line_count : end]) for end, line_count in zip(accumulate(line_counts), line_counts)
    )


def _set_part_text(result: Mapping[str, object], text_part: _TextPart, text: str) -> None:
    parts: Final = reduce(_path_step, text_part.parts_path, result)
    _item_assignment_target(subscript(parts, text_part.index))["text"] = text


def _drop_part(result: Mapping[str, object], text_part: _TextPart) -> None:
    parts: Final = reduce(_path_step, text_part.parts_path, result)
    if isinstance(parts, _SupportsPop):
        parts.pop(text_part.index)


def _rewrite_parts(targets: Sequence[tuple[Mapping[str, object], _TextPart]], texts: Sequence[str]) -> None:
    for (result, text_part), text in zip(targets, texts):
        if text:
            _set_part_text(result, text_part, text)
    emptied: Final = (target for target, text in zip(targets, texts) if not text)
    for result, text_part in sorted(emptied, key=lambda target: target[1].index, reverse=True):
        _drop_part(result, text_part)


def _leaves_no_parts(message: object, text_parts: Sequence[_TextPart], texts: Sequence[str]) -> bool:
    fields: Final = as_str_mapping(message)
    parts: Final = as_object_list(fields.get("parts")) if fields is not None else None
    return not any(texts) and len(text_parts) == len(parts or ())


def _returned_message_text(answer: object, sent_text: str, guardrail: "CustomGuardrail") -> str | None:
    rows: Final = structured_messages_from_response(answer)
    if not rows:
        return None
    row_texts: Final = tuple(convert_content_list_to_str(row) for row in rows)
    if row_texts == (sent_text,):
        return None
    if len(row_texts) != 1:
        raise unappliable_request_rewrite(guardrail.guardrail_name)
    return row_texts[0]


def _streamed_result(item: object) -> Mapping[str, object] | None:
    event: Final = loads_json_object(item) if isinstance(item, str) else as_str_mapping(_response_payload(item))
    return None if event is None else as_str_mapping(event.get("result"))


def _streamed_text_parts(item: object) -> tuple[_StreamedTextPart, ...]:
    result: Final = _streamed_result(item)
    if result is None:
        return ()
    return tuple(
        _StreamedTextPart(result=result, part=part, rewritable=isinstance(item, dict))
        for part in _result_text_parts(result)
    )


@dataclass(frozen=True, slots=True)
class _StreamedGroup:
    parts: tuple[_StreamedTextPart, ...]
    text: str


_EMPTY_GROUP: Final = _StreamedGroup(parts=(), text="")


@dataclass(frozen=True, slots=True)
class _ParsedStream:
    items: tuple[object, ...]
    groups: Mapping[tuple[str, ...], _StreamedGroup]


_UNPARSED_STREAM: Final = _ParsedStream(items=(), groups=MappingProxyType({}))


def _event_text(event_parts: Sequence[_StreamedTextPart], key: tuple[str, ...]) -> str:
    keyed: Final = tuple(streamed_part.part for streamed_part in event_parts if streamed_part.part.stream_key == key)
    return "".join(_joined_text(container) for container in _containers(keyed))


def _extended_group(
    group: _StreamedGroup, new_parts_by_event: Sequence[Sequence[_StreamedTextPart]], key: tuple[str, ...]
) -> _StreamedGroup:
    new_parts: Final = chain.from_iterable(new_parts_by_event)
    return _StreamedGroup(
        parts=(*group.parts, *(streamed_part for streamed_part in new_parts if streamed_part.part.stream_key == key)),
        text=group.text + "".join(_event_text(event_parts, key) for event_parts in new_parts_by_event),
    )


def _extended_stream(parsed: _ParsedStream, responses_so_far: Sequence[object]) -> _ParsedStream:
    still_prefix: Final = len(responses_so_far) >= len(parsed.items) and all(
        map(operator.is_, parsed.items, responses_so_far)
    )
    known: Final = parsed if still_prefix else _UNPARSED_STREAM
    new_items: Final = tuple(responses_so_far[len(known.items) :])
    if not new_items:
        return known
    new_parts_by_event: Final = tuple(_streamed_text_parts(item) for item in new_items)
    new_keys: Final = (streamed_part.part.stream_key for streamed_part in chain.from_iterable(new_parts_by_event))
    keys: Final = tuple(dict.fromkeys((*known.groups, *new_keys)))
    return _ParsedStream(
        items=(*known.items, *new_items),
        groups=MappingProxyType(
            {key: _extended_group(known.groups.get(key, _EMPTY_GROUP), new_parts_by_event, key) for key in keys}
        ),
    )


class A2AGuardrailHandler(BaseTranslation):
    """
    Handler for processing A2A Protocol messages with guardrails.

    This class provides methods to:
    1. Process input messages (pre-call hook) - extracts text from A2A message parts
    2. Process output responses (post-call hook) - extracts text from A2A response parts

    A2A Message Format:
    - Input: params.message.parts[].text (kind == "text" in A2A 0.3, a kindless text part in 1.0)
    - Output: result.message.parts[].text or result.artifacts[].parts[].text
    """

    def __init__(self) -> None:
        self._parsed_stream: _ParsedStream = _UNPARSED_STREAM
        self._reported_unapplied_rewrite = False
        self._stream_log_entries: Mapping[str | None, StandardLoggingGuardrailInformation] = MappingProxyType({})

    def _fold_scan_log_entry(
        self,
        request_data: Mapping[str, object],
        logged_before: Sequence[StandardLoggingGuardrailInformation],
        guardrail_name: str | None,
    ) -> tuple[StandardLoggingGuardrailInformation, ...]:
        logged_by_scan: Final = guardrail_log_entries_since(request_data, logged_before, guardrail_name)
        other_guardrails: Final = {
            name: entry for name, entry in self._stream_log_entries.items() if name != guardrail_name
        }
        if len(logged_by_scan) != 1 or logged_by_scan[0].get("guardrail_status") != "success":
            self._stream_log_entries = MappingProxyType(other_guardrails)
            return logged_by_scan
        earlier: Final = self._stream_log_entries.get(guardrail_name)
        entry: Final = (
            logged_by_scan[0]
            if earlier is None
            else fold_guardrail_log_entries(request_data, earlier, logged_by_scan[0])
        )
        self._stream_log_entries = MappingProxyType({**other_guardrails, guardrail_name: entry})
        return (entry,)

    def _streamed_groups(self, responses_so_far: Sequence[object]) -> tuple[_StreamedGroup, ...]:
        self._parsed_stream = _extended_stream(self._parsed_stream, responses_so_far)
        return tuple(self._parsed_stream.groups.values())

    async def process_input_messages(
        self,
        data: dict,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> dict[str, object]:
        """
        Process A2A input messages by applying guardrails to text content.

        Extracts text from A2A message parts and applies guardrails.

        Args:
            data: The A2A JSON-RPC 2.0 request data
            guardrail_to_apply: The guardrail instance to apply
            litellm_logging_obj: Optional logging object

        Returns:
            Modified data with guardrails applied to text content
        """
        # A2A request format: { "params": { "message": { "parts": [...] } } }
        params: Final = data.get("params", {})
        message: Final = params.get("message", {})
        text_parts: Final = _text_parts(message, ("params", "message", "parts"), ("message",))

        if not text_parts:
            verbose_proxy_logger.debug("A2A: No text parts in message, skipping guardrail")
            return data

        message_text: Final = _joined_text(text_parts)
        inputs: Final = GenericGuardrailAPIInputs(texts=[message_text])
        inputs["structured_messages"] = [ChatCompletionUserMessage(role="user", content=message_text)]

        model: Final = data.get("model")
        if model:
            inputs["model"] = model

        guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
            inputs=inputs,
            request_data=data,
            input_type="request",
            logging_obj=litellm_logging_obj,
        )

        row_text: Final = _returned_message_text(
            guardrailed_inputs.get("structured_messages"), message_text, guardrail_to_apply
        )
        guardrailed_texts: Final = guardrailed_inputs.get("texts", []) if row_text is None else [row_text]
        if len(guardrailed_texts) == 1 and guardrailed_texts[0] != message_text:
            texts: Final = _split_back(text_parts, guardrailed_texts[0])
            if _leaves_no_parts(message, text_parts, texts):
                raise unappliable_request_rewrite(guardrail_to_apply.guardrail_name)
            _rewrite_parts(tuple((data, text_part) for text_part in text_parts), texts)

        verbose_proxy_logger.debug("A2A: Processed input message: %s", message)

        return data

    async def process_output_response(
        self,
        response: object,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: Optional["LiteLLMLoggingObj"] = None,
        user_api_key_dict: Optional["UserAPIKeyAuth"] = None,
        request_data: dict[str, object] | None = None,
    ) -> object:
        """
        Process A2A output response by applying guardrails to text content.

        Handles multiple A2A response formats:
        - Direct message: {"result": {"kind": "message", "parts": [...]}}
        - Nested message: {"result": {"message": {"parts": [...]}}}
        - Task with artifacts: {"result": {"kind": "task", "artifacts": [{"parts": [...]}]}}
        - Task with status message: {"result": {"kind": "task", "status": {"message": {"parts": [...]}}}}

        Args:
            response: A2A JSON-RPC 2.0 response dict or object
            guardrail_to_apply: The guardrail instance to apply
            litellm_logging_obj: Optional logging object
            user_api_key_dict: User API key metadata

        Returns:
            Modified response with guardrails applied to text content
        """
        payload: Final = _response_payload(response)
        if payload is _UNSUPPORTED_RESPONSE:
            verbose_proxy_logger.warning("A2A: Unknown response type %s, skipping guardrail", type(response))
            return response

        response_dict: Final = require_attributes(payload, _ResultLookup, "get")
        live_result: Final = attribute_or_none(response, "result")
        result: Final = live_result if isinstance(live_result, dict) else response_dict.get("result", {})
        if not result or not isinstance(result, dict):
            verbose_proxy_logger.debug("A2A: No result in response, skipping guardrail")
            return response

        text_parts: Final = _result_text_parts(result)

        if not text_parts:
            verbose_proxy_logger.debug("A2A: No text content in response")
            return response

        # Step 2: Apply guardrail to all texts in batch
        # Use the real request_data if provided (proxy path), otherwise
        # create a standalone dict (SDK / direct-call path).
        if request_data is None:
            request_data = {"response": response_dict}
        else:
            if "response" not in request_data:
                request_data["response"] = response_dict

        # Add user API key metadata with prefixed keys
        if "litellm_metadata" not in request_data:
            user_metadata: Final = self.transform_user_api_key_dict_to_metadata(user_api_key_dict)
            if user_metadata:
                request_data["litellm_metadata"] = user_metadata

        containers: Final = _containers(text_parts)
        container_texts: Final = tuple(_joined_text(container) for container in containers)

        guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=list(container_texts)),
            request_data=request_data,
            input_type="response",
            logging_obj=litellm_logging_obj,
        )

        guardrailed_texts: Final = guardrailed_inputs.get("texts", [])
        if len(guardrailed_texts) == len(containers):
            for container, container_text, guardrailed_text in zip(containers, container_texts, guardrailed_texts):
                if guardrailed_text != container_text:
                    _rewrite_parts(
                        tuple((result, text_part) for text_part in container), _split_back(container, guardrailed_text)
                    )

        verbose_proxy_logger.debug("A2A: Processed output response")

        _write_back_result(response, response_dict, result)
        return response

    async def process_output_streaming_response(
        self,
        responses_so_far: list[object],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: Optional["LiteLLMLoggingObj"] = None,
        user_api_key_dict: Optional["UserAPIKeyAuth"] = None,
        request_data: dict[str, object] | None = None,
        stream_transform_sink: StreamTransformSink | None = None,
    ) -> list[object]:
        groups: Final = self._streamed_groups(responses_so_far)
        if not groups:
            return responses_so_far
        group_texts: Final = tuple(group.text for group in groups)

        if request_data is None:
            request_data = {"responses_so_far": responses_so_far}
        else:
            if "responses_so_far" not in request_data:
                request_data["responses_so_far"] = responses_so_far

        if "litellm_metadata" not in request_data:
            user_metadata: Final = self.transform_user_api_key_dict_to_metadata(user_api_key_dict)
            if user_metadata:
                request_data["litellm_metadata"] = user_metadata

        logged_before: Final = guardrail_log_entries(request_data)
        guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=list(group_texts)),
            request_data=request_data,
            input_type="response",
            logging_obj=litellm_logging_obj,
        )
        scan_log_entries: Final = self._fold_scan_log_entry(
            request_data, logged_before, guardrail_to_apply.guardrail_name
        )
        guardrailed_texts: Final = guardrailed_inputs.get("texts", [])
        rewrites: Final = (
            tuple(
                (index, guardrailed_text)
                for index, (group_text, guardrailed_text) in enumerate(zip(group_texts, guardrailed_texts))
                if guardrailed_text != group_text
            )
            if len(guardrailed_texts) == len(groups)
            else ()
        )
        if stream_transform_sink is not None:
            stream_transform_sink.mutated_text_per_choice.update(rewrites)
            return responses_so_far
        applied: Final = tuple(
            (groups[index], text)
            for index, text in rewrites
            if all(streamed_part.rewritable for streamed_part in groups[index].parts)
        )
        for group, text in applied:
            _rewrite_parts(
                tuple((streamed_part.result, streamed_part.part) for streamed_part in group.parts),
                _first_part_takes_all(text, len(group.parts)),
            )
        if applied:
            self._parsed_stream = _UNPARSED_STREAM
        if len(applied) == len(rewrites):
            return responses_so_far
        clear_masked_entity_counts(scan_log_entries)
        if not self._reported_unapplied_rewrite:
            self._reported_unapplied_rewrite = True
            verbose_proxy_logger.warning(
                "A2A: guardrail %s changed the text of a streamed reply whose events cannot be rewritten, "
                "so the client gets the original text. Use a blocking guardrail action on A2A streams.",
                guardrail_to_apply.guardrail_name,
            )
        return responses_so_far

    def get_streaming_scan_key(self, responses_so_far: Sequence[object]) -> StreamingScanKey | None:
        return StreamingScanKey(texts=tuple(group.text for group in self._streamed_groups(responses_so_far)))
