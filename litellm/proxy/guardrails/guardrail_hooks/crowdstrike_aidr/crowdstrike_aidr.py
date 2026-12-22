import json
import os
import time
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Literal, NamedTuple, Optional, cast

from fastapi import HTTPException
from pydantic import ConfigDict, Field, JsonValue, TypeAdapter, ValidationError
from typing_extensions import override

from litellm._logging import verbose_proxy_logger
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.prompt_templates.image_handling import remote_pdf_file_link
from litellm.llms.base_llm.guardrail_translation.utils import (
    effective_skip_system_message_for_guardrail,
    effective_skip_tool_message_for_guardrail,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.proxy.common_utils.callback_utils import (
    add_guardrail_to_applied_guardrails_header,
)
from litellm.types.guardrails import GuardrailEventHooks, LitellmParams
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import AllMessageValues, OpenAIChatCompletionToolParam
from litellm.types.proxy.guardrails.guardrail_hooks.crowdstrike_aidr import (
    CrowdStrikeAIDRGuardrailConfigModelOptionalParams,
)
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.guardrails.guardrail_hooks.crowdstrike_aidr import CrowdStrikeAIDRGuardrailConfigModel

_DECODED_JSON: Final = TypeAdapter(object)
_CONTENT_PARTS: Final = TypeAdapter(list[object])


class CrowdStrikeAIDRGuardrailMissingSecrets(Exception):
    """Custom exception for missing CrowdStrike AIDR secrets."""


class _TextContentPart(LiteLLMBaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["text"] = "text"
    text: str


class _ImageUrl(LiteLLMBaseModel):
    url: str


class _ImageUrlContentPart(LiteLLMBaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["image_url"] = "image_url"
    image_url: _ImageUrl


_ContentPart = Annotated[_TextContentPart | _ImageUrlContentPart, Field(discriminator="type")]


class _Message(LiteLLMBaseModel):
    role: str
    content: str | list[_ContentPart] | None = None


class _GuardInput(LiteLLMBaseModel):
    messages: list[_Message]
    tools: Sequence[OpenAIChatCompletionToolParam] | None = None


class _GuardChatCompletionsResult(LiteLLMBaseModel):
    guard_output: _GuardInput | None = None
    """Updated structured prompt."""
    blocked: bool | None = None
    """Whether or not the prompt triggered a block detection."""
    transformed: bool | None = None
    """Whether or not the original input was transformed."""
    detectors: dict[str, object] | None = None
    """Result of the policy analyzing and input prompt."""


class _GuardChatCompletionsResponse(LiteLLMBaseModel):
    result: _GuardChatCompletionsResult | None = None


class _FilteredMessages(NamedTuple):
    """Subset of a conversation selected for guardrail analysis."""

    messages: list[AllMessageValues]
    """Messages subset."""
    indices: tuple[int, ...]
    """Positions of the subset's messages in the original list."""


class _GuardInputWithIndices(NamedTuple):
    guard_input: _GuardInput
    """Guard API payload."""
    sent_indices: tuple[int, ...]
    """Positions of the guard input's messages in the original list."""


def _normalize_content(raw: object) -> str | list[_ContentPart] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, list):
        return json.dumps(raw)
    parts: Final[list[_ContentPart]] = []
    for block in raw:
        if not isinstance(block, dict):
            parts.append(_TextContentPart(text=json.dumps(block)))
            continue

        t = block.get("type")
        if t == "text" and isinstance(block.get("text"), str):
            parts.append(_TextContentPart(text=cast(str, block["text"])))
        elif t == "image_url":
            iu = block.get("image_url")
            url = iu if isinstance(iu, str) else str((iu or {}).get("url", ""))
            parts.append(_ImageUrlContentPart(image_url=_ImageUrl(url=url)))
        elif t == "file" and (pdf_link := remote_pdf_file_link(_DECODED_JSON.validate_python(block))) is not None:
            parts.append(_ImageUrlContentPart(image_url=_ImageUrl(url=pdf_link)))

        # Any other types are not recognized by the CrowdStrike AIDR API.

    return parts


def _without_nul(value: JsonValue, depth: int = 0) -> JsonValue:
    if isinstance(value, str):
        return value.replace("\x00", " ")
    if depth >= DEFAULT_MAX_RECURSE_DEPTH:
        return value
    if isinstance(value, list):
        return [_without_nul(item, depth + 1) for item in value]
    if isinstance(value, dict):
        return {key: _without_nul(item, depth + 1) for key, item in value.items()}
    return value


def _extract_text_from_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
        return "\n".join(parts)
    return ""


def _extract_text_from_message(message: _Message) -> str:
    content: Final = message.content
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return "\n".join(part.text for part in content if isinstance(part, _TextContentPart))


def _merge_metadata_bags(request_data: Mapping[str, object]) -> Mapping[str, object] | None:
    merged: Final[dict[str, object]] = {}
    present = False
    for bag in (request_data.get("metadata"), request_data.get("litellm_metadata")):
        if isinstance(bag, Mapping):
            present = True
            merged.update(bag)
    return merged if present else None


def streaming_params_from_litellm_params(
    litellm_params: LitellmParams,
) -> CrowdStrikeAIDRGuardrailConfigModelOptionalParams:
    extras: Final[Mapping[str, object]] = litellm_params.model_extra or {}
    nested: Final = litellm_params.optional_params
    optional_params: Final[Mapping[str, object]] = {} if nested is None else nested.model_dump()
    return CrowdStrikeAIDRGuardrailConfigModelOptionalParams.model_validate(
        {
            name: value
            for name in CrowdStrikeAIDRGuardrailConfigModelOptionalParams.model_fields
            if (value := optional_params.get(name, extras.get(name))) is not None
        }
    )


def _messages_since_last_assistant(
    messages: Sequence[AllMessageValues],
) -> _FilteredMessages:
    if not messages:
        return _FilteredMessages([], ())

    if messages[-1]["role"] == "assistant":
        indices = tuple(i for i, m in enumerate(messages) if m["role"] == "system") + (len(messages) - 1,)
        return _FilteredMessages([messages[i] for i in indices], indices)

    last_assistant_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "assistant":
            last_assistant_idx = i
            break

    system_indices: Final = tuple(i for i in range(last_assistant_idx + 1) if messages[i]["role"] == "system")
    tail_indices: Final = tuple(range(last_assistant_idx + 1, len(messages)))
    indices = system_indices + tail_indices
    return _FilteredMessages([messages[i] for i in indices], indices)


def _merge_request_transforms(
    guard_output: _GuardInput,
    structured_messages: list[AllMessageValues] | None,
    texts: list[str],
    sent_indices: tuple[int, ...],
) -> list[str]:
    returned_texts: Final = [_extract_text_from_message(msg) for msg in guard_output.messages]
    original_texts: Final = (
        [_extract_text_from_content(m.get("content")) for m in structured_messages] if structured_messages else texts
    )
    replacements: Final = {
        idx: returned_texts[pos]
        for pos, idx in enumerate(sent_indices)
        if pos < len(returned_texts) and idx < len(original_texts)
    }
    return [replacements.get(idx, original) for idx, original in enumerate(original_texts)]


def _pdf_link_parts(content: Sequence[object]) -> Mapping[str, tuple[object, ...]]:
    linked: Final = tuple((link, part) for part in content if (link := remote_pdf_file_link(part)) is not None)
    return MappingProxyType(
        {link: tuple(part for part_link, part in linked if part_link == link) for link, _ in linked}
    )


def _image_url(part: _ContentPart) -> str | None:
    return part.image_url.url if isinstance(part, _ImageUrlContentPart) else None


def _restored_part(part: _ContentPart, occurrence: int, pdf_link_parts: Mapping[str, tuple[object, ...]]) -> object:
    url: Final = _image_url(part)
    originals: Final = pdf_link_parts.get(url, ()) if url is not None else ()
    return originals[min(occurrence, len(originals) - 1)] if originals else part.model_dump()


def _restored_content(
    redacted_content: Sequence[_ContentPart], pdf_link_parts: Mapping[str, tuple[object, ...]]
) -> Sequence[object]:
    urls: Final = tuple(_image_url(part) for part in redacted_content)
    return [
        _restored_part(part, urls[:index].count(urls[index]), pdf_link_parts)
        for index, part in enumerate(redacted_content)
    ]


def _apply_message_redaction(original: AllMessageValues, redacted: _Message) -> AllMessageValues:
    content: Final = original.get("content")
    if isinstance(content, str):
        return cast(AllMessageValues, {**original, "content": _extract_text_from_message(redacted)})
    if isinstance(content, list) and _extract_text_from_content(content):
        redacted_content: Final = redacted.content
        pdf_link_parts: Final = _pdf_link_parts(_CONTENT_PARTS.validate_python(content))
        new_content: Final = (
            _restored_content(redacted_content, pdf_link_parts)
            if isinstance(redacted_content, list)
            else redacted_content
        )
        return cast(AllMessageValues, {**original, "content": new_content})
    return original


def _redacted_messages(
    processed_messages: list[AllMessageValues],
    guard_output: _GuardInput,
    sent_indices: tuple[int, ...],
    full_messages: list[AllMessageValues],
) -> list[AllMessageValues] | None:
    redactions: Final = {
        id(processed_messages[idx]): _apply_message_redaction(processed_messages[idx], guard_output.messages[pos])
        for pos, idx in enumerate(sent_indices)
        if pos < len(guard_output.messages) and idx < len(processed_messages)
    }
    if not redactions.keys() <= {id(message) for message in full_messages}:
        return None
    return [redactions.get(id(message), message) for message in full_messages]


class CrowdStrikeAIDRHandler(CustomGuardrail):
    """
    CrowdStrike AIDR AI Guardrail handler to interact with the CrowdStrike AIDR
    AI Guard service.
    """

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
        ]

    def __init__(
        self,
        guardrail_name: str,
        api_key: str | None = None,
        api_base: str | None = None,
        fail_on_error: bool | None = True,
        streaming_buffer_until_moderated: bool | None = None,
        streaming_buffer_release_on_scan: bool | None = None,
        streaming_end_of_stream_only: bool | None = None,
        streaming_sampling_rate: int | None = None,
        async_handler: AsyncHTTPHandler | None = None,
        **kwargs,
    ) -> None:
        """
        Initializes the CrowdStrikeAIDRHandler.

        Args:
            guardrail_name (str): The name of the guardrail instance.
            api_key (str | None): The CrowdStrike AIDR API key. Reads from CS_AIDR_TOKEN env var if None.
            api_base (str | None): The CrowdStrike AIDR API base URL. Reads from CS_AIDR_BASE_URL env var if None.
            streaming_end_of_stream_only (bool | None): Scan streamed output once at end of stream instead of
                every streaming_sampling_rate chunks. Defaults to False.
            streaming_sampling_rate (int | None): Scan the accumulated streamed output every Nth chunk. Defaults to 5.
            async_handler (AsyncHTTPHandler | None): HTTP client to call AI Guard with. Defaults to the shared
                guardrail-callback client.
            **kwargs: Additional arguments passed to the CustomGuardrail base class.
        """
        self.async_handler = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback
        )
        self.fail_on_error = True if fail_on_error is None else fail_on_error
        self._set_streaming_params(
            CrowdStrikeAIDRGuardrailConfigModelOptionalParams(
                streaming_end_of_stream_only=streaming_end_of_stream_only,
                streaming_sampling_rate=streaming_sampling_rate,
                streaming_buffer_until_moderated=streaming_buffer_until_moderated,
                streaming_buffer_release_on_scan=streaming_buffer_release_on_scan,
            )
        )

        self.api_key = api_key or os.environ.get("CS_AIDR_TOKEN")
        if not self.api_key:
            raise CrowdStrikeAIDRGuardrailMissingSecrets(
                "CrowdStrike AIDR API Key not found. Set CS_AIDR_TOKEN environment variable or pass it in litellm_params."
            )

        self.api_base = api_base or os.environ.get("CS_AIDR_BASE_URL")
        if not self.api_base:
            raise CrowdStrikeAIDRGuardrailMissingSecrets(
                "CrowdStrike AIDR API base URL is required. Set CS_AIDR_BASE_URL environment variable or pass it in litellm_params."
            )

        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))
        # Pass relevant kwargs to the parent class
        super().__init__(guardrail_name=guardrail_name, **kwargs)
        verbose_proxy_logger.debug(
            "Initialized CrowdStrike AIDR Guardrail: name=%s, api_base=%s", guardrail_name, self.api_base
        )

    def _set_streaming_params(self, streaming_params: CrowdStrikeAIDRGuardrailConfigModelOptionalParams) -> None:
        self.streaming_buffer_until_moderated: bool = streaming_params.streaming_buffer_until_moderated or False
        self.streaming_buffer_release_on_scan: bool = streaming_params.streaming_buffer_release_on_scan or False
        self.streaming_end_of_stream_only: bool = streaming_params.streaming_end_of_stream_only or False
        self.streaming_sampling_rate: int = streaming_params.streaming_sampling_rate or 5

    @override
    def update_in_memory_litellm_params(self, litellm_params: LitellmParams) -> None:
        super().update_in_memory_litellm_params(litellm_params)
        self._set_streaming_params(streaming_params_from_litellm_params(litellm_params))

    async def _call_crowdstrike_aidr_guard(
        self, payload: dict[str, object], hook_name: str
    ) -> _GuardChatCompletionsResult:
        """
        Makes the API call to the CrowdStrike AIDR AI Guard endpoint.
        The function itself will raise an error if a response should be blocked,
        but otherwise will return a list of redacted messages that the caller
        should act on.

        Args:
            payload (dict): The request payload.
            hook_name (str): Name of the hook calling this function (for logging).

        Raises:
            HTTPException: If the CrowdStrike AIDR API returns a 'blocked: true' response.
            Exception: For other API call failures.

        Returns:
            The parsed `result` body of the API response.
        """
        endpoint: Final = f"{self.api_base}/v1/guard_chat_completions"

        headers: Final = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        verbose_proxy_logger.debug(
            "CrowdStrike AIDR Guardrail (%s): Calling endpoint %s with payload: %s", hook_name, endpoint, payload
        )

        response: Final = await self.async_handler.post(
            url=endpoint, json=payload, headers=headers, timeout=self.timeout
        )
        assert response is not None
        response.raise_for_status()

        response_body: Final = _DECODED_JSON.validate_python(response.json())
        raw_result: Final[object] = response_body.get("result") if isinstance(response_body, dict) else None
        blocked_signal: Final[object] = raw_result.get("blocked") if isinstance(raw_result, dict) else None

        if blocked_signal:
            verbose_proxy_logger.warning(
                "CrowdStrike AIDR Guardrail (%s): Request blocked. Verdict: %s", hook_name, blocked_signal
            )
            raise HTTPException(
                status_code=400,  # Bad Request, indicating violation
                detail={
                    "error": "Violated CrowdStrike AIDR guardrail policy",
                    "guardrail_name": self.guardrail_name,
                },
            )

        try:
            result: Final = (
                _GuardChatCompletionsResponse.model_validate(response_body).result or _GuardChatCompletionsResult()
            )
        except ValidationError as validation_error:
            transformed_signal: Final[object] = raw_result.get("transformed") if isinstance(raw_result, dict) else None
            if transformed_signal:
                raise HTTPException(
                    status_code=500,
                    detail={
                        "error": "CrowdStrike AIDR returned a transformed response litellm could not parse; "
                        "failing closed instead of dropping the delivered redactions",
                        "guardrail_name": self.guardrail_name,
                    },
                ) from validation_error
            raise
        verbose_proxy_logger.debug(
            "CrowdStrike AIDR Guardrail (%s): Request passed. Response: %s", hook_name, result.detectors
        )

        return result

    def _build_guard_input_for_request(self, inputs: GenericGuardrailAPIInputs) -> _GuardInputWithIndices | None:
        guard_input: Final = _GuardInput(messages=[], tools=[])
        structured_messages: Final = inputs.get("structured_messages")
        texts: Final = inputs.get("texts", [])
        tools: Final = inputs.get("tools")

        if structured_messages:
            filtered: Final = _messages_since_last_assistant(structured_messages)
            for message in filtered.messages:
                content = _normalize_content(message.get("content"))
                if content is None or len(content) == 0:
                    content = ""
                guard_input.messages.append(_Message(role=message["role"], content=content))
            indices = filtered.indices
        elif texts:
            guard_input.messages = [_Message(role="user", content=text) for text in texts]
            indices = tuple(range(len(texts)))
        else:
            verbose_proxy_logger.warning("CrowdStrike AIDR Guardrail: No messages or texts provided for input request")
            return None

        if tools:
            guard_input.tools = tools

        return _GuardInputWithIndices(guard_input, indices)

    def _build_guard_input_for_response(self, inputs: GenericGuardrailAPIInputs) -> _GuardInput:
        output_texts: Final[list[str]] = inputs.get("texts", [])
        return _GuardInput(
            messages=[_Message(role="assistant", content=text) for text in output_texts],
            tools=inputs.get("tools", []),
        )

    def _extract_transformed_texts(self, guard_output: _GuardInput, num_assistant_messages: int) -> list[str]:
        tail: Final = guard_output.messages[-num_assistant_messages:] if num_assistant_messages > 0 else []
        return [_extract_text_from_message(msg) for msg in tail]

    async def _call_or_fail_open(
        self, payload: dict[str, object], hook_name: str, request_data: dict[str, object]
    ) -> _GuardChatCompletionsResult:
        start_time: Final = time.time()
        try:
            return await self._call_crowdstrike_aidr_guard(payload, hook_name)
        except HTTPException:
            raise
        except Exception as error:
            if self.fail_on_error:
                raise
            verbose_proxy_logger.error(
                "CrowdStrike AIDR Guardrail failed open | hook_name: %s error: %s",
                hook_name,
                error,
                exc_info=True,
            )
            end_time: Final = time.time()
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_json_response=error,
                request_data=request_data,
                guardrail_status="guardrail_failed_to_respond",
                start_time=start_time,
                end_time=end_time,
                duration=end_time - start_time,
            )
            return _GuardChatCompletionsResult()

    @override
    def structured_messages_cover_full_request(self) -> bool:
        return effective_skip_system_message_for_guardrail(self) or effective_skip_tool_message_for_guardrail(self)

    @override
    def supports_structured_messages(self) -> bool:
        return False

    def _writeback_messages(
        self,
        structured_messages: list[AllMessageValues],
        guard_output: _GuardInput,
        sent_indices: tuple[int, ...],
        request_data: dict[str, object],
    ) -> list[AllMessageValues] | None:
        if effective_skip_system_message_for_guardrail(self) or effective_skip_tool_message_for_guardrail(self):
            request_messages: Final = request_data.get("messages")
            full_messages = (
                cast("list[AllMessageValues]", request_messages)
                if isinstance(request_messages, list)
                else structured_messages
            )
        else:
            full_messages = structured_messages
        return _redacted_messages(structured_messages, guard_output, sent_indices, full_messages)

    @log_guardrail_information
    @override
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        verbose_proxy_logger.debug("CrowdStrike AIDR Guardrail: Applying guardrail to %s", input_type)

        # Extract inputs
        texts: Final = inputs.get("texts", [])
        structured_messages: Final = inputs.get("structured_messages")
        tools: Final = inputs.get("tools")
        tool_calls: Final = inputs.get("tool_calls")

        # Build guard_input based on input_type
        sent_indices: tuple[int, ...] = ()
        if input_type == "request":
            request_result: Final = self._build_guard_input_for_request(inputs)
            if request_result is None:
                return inputs
            guard_input = request_result.guard_input
            sent_indices = request_result.sent_indices
            event_type = "input"
            hook_name = "apply_guardrail (request)"
        else:
            guard_input = self._build_guard_input_for_response(inputs)
            if len(guard_input.messages) == 0:
                return inputs
            event_type = "output"
            hook_name = "apply_guardrail (response)"

        ai_guard_payload: Final[dict[str, object]] = {
            "guard_input": _without_nul(guard_input.model_dump(mode="json")),
            "event_type": event_type,
        }

        model: Final = inputs.get("model")
        if model:
            ai_guard_payload["model"] = model

        metadata: Final = _merge_metadata_bags(request_data)
        if metadata is not None:
            user_id: Final = metadata.get("user_api_key_user_id")
            if user_id:
                ai_guard_payload["user_id"] = user_id

            extra_info: Final[dict[str, object]] = {}
            user_email: Final = metadata.get("user_api_key_user_email")
            if user_email:
                extra_info["user_name"] = user_email
            ai_guard_payload["extra_info"] = extra_info

        result: Final = await self._call_or_fail_open(ai_guard_payload, hook_name, request_data)

        if "body" in request_data or "messages" in request_data:
            add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)

        if not result.transformed or result.guard_output is None:
            return inputs

        guard_output: Final = result.guard_output

        if input_type == "request":
            transformed_texts = _merge_request_transforms(guard_output, structured_messages, texts, sent_indices)
        else:
            transformed_texts = self._extract_transformed_texts(guard_output, len(texts))

        result_inputs: Final[GenericGuardrailAPIInputs] = {"texts": transformed_texts}
        if tools:
            result_inputs["tools"] = tools
        if tool_calls:
            result_inputs["tool_calls"] = tool_calls
        if structured_messages:
            rebuilt: Final = (
                self._writeback_messages(structured_messages, guard_output, sent_indices, request_data)
                if input_type == "request"
                else None
            )
            result_inputs["structured_messages"] = rebuilt if rebuilt is not None else structured_messages

        return result_inputs

    @override
    @staticmethod
    def get_config_model() -> type["CrowdStrikeAIDRGuardrailConfigModel"] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.crowdstrike_aidr import (
            CrowdStrikeAIDRGuardrailConfigModel,
        )

        return CrowdStrikeAIDRGuardrailConfigModel
