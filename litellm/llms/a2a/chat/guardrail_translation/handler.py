"""
A2A Protocol Handler for Unified Guardrails

This module provides guardrail translation support for A2A (Agent-to-Agent) Protocol.
It handles both JSON-RPC 2.0 input requests and output responses, extracting text
from message parts and applying guardrails.

A2A Protocol Format:
- Input: JSON-RPC 2.0 with params.message.parts containing text parts
- Output: JSON-RPC 2.0 with result containing message/artifact parts
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import chain
from typing import TYPE_CHECKING, Final, Optional, Protocol, runtime_checkable

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    has_attributes,
    loads_json_object,
    require_attributes,
    subscript,
)
from litellm.llms.a2a.common_utils import is_a2a_text_part, unwrap_a2a_v1_envelope
from litellm.llms.base_llm.guardrail_translation.base_translation import (
    BaseTranslation,
    StreamingScanKey,
)
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_UNSUPPORTED_RESPONSE: Final = object()


class _ModelDumpable(Protocol):
    def model_dump(self) -> object: ...


class _JsonRpcResponseModel(Protocol):
    def model_copy(self, *, update: Mapping[str, object] | None = None) -> object: ...


class _ResultLookup(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


@runtime_checkable
class _SupportsSetItem(Protocol):
    def __setitem__(self, key: str, value: object, /) -> None: ...


def _item_assignment_target(value: object) -> _SupportsSetItem:
    if isinstance(value, _SupportsSetItem):
        return value
    raise TypeError(f"'{type(value).__name__}' object does not support item assignment")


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


def _result_text_parts(result: Mapping[str, object]) -> tuple[_TextPart, ...]:
    prefix, body = unwrap_a2a_v1_envelope(result)
    status: Final = as_str_mapping(body.get("status"))
    artifact: Final = body.get("artifact")
    artifacts: Final = as_object_list(body.get("artifacts")) or ()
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
    )


def _containers(text_parts: tuple[_TextPart, ...]) -> tuple[tuple[_TextPart, ...], ...]:
    paths: Final = tuple(dict.fromkeys(text_part.parts_path for text_part in text_parts))
    return tuple(tuple(text_part for text_part in text_parts if text_part.parts_path == path) for path in paths)


def _joined_text(text_parts: Sequence[_TextPart]) -> str:
    return "".join(text_part.text for text_part in text_parts)


def _set_part_text(result: Mapping[str, object], text_part: _TextPart, text: str) -> None:
    parts: Final = reduce(_path_step, text_part.parts_path, result)
    _item_assignment_target(subscript(parts, text_part.index))["text"] = text


def _collapse_into_first_part(targets: Sequence[tuple[Mapping[str, object], _TextPart]], text: str) -> None:
    for position, (result, text_part) in enumerate(targets):
        _set_part_text(result, text_part, text if position == 0 else "")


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


def _streamed_groups(responses_so_far: Sequence[object]) -> tuple[tuple[_StreamedTextPart, ...], ...]:
    streamed: Final = tuple(chain.from_iterable(_streamed_text_parts(item) for item in responses_so_far))
    keys: Final = tuple(dict.fromkeys(streamed_part.part.stream_key for streamed_part in streamed))
    return tuple(
        tuple(streamed_part for streamed_part in streamed if streamed_part.part.stream_key == key) for key in keys
    )


def _streamed_group_text(group: Sequence[_StreamedTextPart]) -> str:
    return _joined_text(tuple(streamed_part.part for streamed_part in group))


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
        inputs["structured_messages"] = [message]

        model: Final = data.get("model")
        if model:
            inputs["model"] = model

        guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
            inputs=inputs,
            request_data=data,
            input_type="request",
            logging_obj=litellm_logging_obj,
        )

        guardrailed_texts: Final = guardrailed_inputs.get("texts", [])
        if len(guardrailed_texts) == 1 and guardrailed_texts[0] != message_text:
            _collapse_into_first_part(tuple((data, text_part) for text_part in text_parts), guardrailed_texts[0])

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
        result: Final = response_dict.get("result", {})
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
                    _collapse_into_first_part(tuple((result, text_part) for text_part in container), guardrailed_text)

        verbose_proxy_logger.debug("A2A: Processed output response")

        if has_attributes(response, _JsonRpcResponseModel, "result", "model_copy"):
            return response.model_copy(update={"result": result})
        return response

    async def process_output_streaming_response(
        self,
        responses_so_far: list[object],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: Optional["LiteLLMLoggingObj"] = None,
        user_api_key_dict: Optional["UserAPIKeyAuth"] = None,
        request_data: dict[str, object] | None = None,
    ) -> list[object]:
        groups: Final = _streamed_groups(responses_so_far)
        if not groups:
            return responses_so_far
        group_texts: Final = tuple(_streamed_group_text(group) for group in groups)

        if request_data is None:
            request_data = {"responses_so_far": responses_so_far}
        else:
            if "responses_so_far" not in request_data:
                request_data["responses_so_far"] = responses_so_far

        if "litellm_metadata" not in request_data:
            user_metadata: Final = self.transform_user_api_key_dict_to_metadata(user_api_key_dict)
            if user_metadata:
                request_data["litellm_metadata"] = user_metadata

        guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=list(group_texts)),
            request_data=request_data,
            input_type="response",
            logging_obj=litellm_logging_obj,
        )
        guardrailed_texts: Final = guardrailed_inputs.get("texts", [])
        if len(guardrailed_texts) == len(groups):
            for group, group_text, guardrailed_text in zip(groups, group_texts, guardrailed_texts):
                if guardrailed_text != group_text and all(streamed_part.rewritable for streamed_part in group):
                    _collapse_into_first_part(
                        tuple((streamed_part.result, streamed_part.part) for streamed_part in group), guardrailed_text
                    )
        return responses_so_far

    def get_streaming_scan_key(self, responses_so_far: Sequence[object]) -> StreamingScanKey | None:
        return StreamingScanKey(
            texts=tuple(_streamed_group_text(group) for group in _streamed_groups(responses_so_far))
        )
