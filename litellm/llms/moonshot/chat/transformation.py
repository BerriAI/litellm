"""
Translates from OpenAI's `/v1/chat/completions` to Moonshot AI's `/v1/chat/completions`
"""

import re
from collections.abc import Coroutine, Mapping, Sequence
from typing import Final, Literal, cast, overload

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    handle_messages_with_content_list_to_str_conversion,
)
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.utils import supports_reasoning

from ...openai.chat.gpt_transformation import OpenAIGPTConfig


def _reasoning_effort_string(value: object) -> str | None:
    """The /v1/messages and /v1/responses bridges wrap the level as {"effort", "summary"} for
    providers with a reasoning-summary surface. Moonshot's API takes only the bare string and 400s
    on an object, so the level is unwrapped and the summary, which has no Moonshot equivalent, is
    dropped."""
    effort: Final = value.get("effort") if isinstance(value, Mapping) else value
    return effort if isinstance(effort, str) else None


_KIMI_K3: Final = re.compile(r"(?:^|[/.])kimi-k3")


def _is_kimi_k3(model: str) -> bool:
    return _KIMI_K3.search(model.lower()) is not None


_MAPPING: Final = TypeAdapter(Mapping[str, object])
_LIST: Final = TypeAdapter(list[object])


def _get(value: object, key: str) -> object:
    try:
        return _MAPPING.validate_python(value).get(key)
    except ValidationError:
        return None


def _thinking_is_off(optional_params: Mapping[str, object]) -> bool:
    return optional_params.get("reasoning_effort") == "none" or any(
        _get(thinking, "type") == "disabled"
        for thinking in (optional_params.get("thinking"), _get(optional_params.get("extra_body"), "thinking"))
    )


def _named_tool_as_required(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    """Kimi K3 answers a named tool_choice with 400 "tool_choice 'specified' is incompatible with
    thinking enabled", so the same call is forced by offering only that tool with "required"."""
    name: Final = _get(_get(optional_params.get("tool_choice"), "function"), "name")
    if not isinstance(name, str):
        return {}
    try:
        tools: Final = _LIST.validate_python(optional_params.get("tools"))
    except ValidationError:
        return {}
    named_tools: Final = [tool for tool in tools if _get(_get(tool, "function"), "name") == name]
    return {"tools": named_tools, "tool_choice": "required"} if named_tools else {}


def _is_empty_text_part(part: object) -> bool:
    return _get(part, "type") == "text" and not _get(part, "text")


def _may_be_empty(fields: Mapping[str, object]) -> bool:
    return fields.get("role") == "tool" or bool(fields.get("tool_calls")) or bool(fields.get("reasoning_content"))


def _with_content(fields: Mapping[str, object], content: object) -> AllMessageValues:
    return cast(AllMessageValues, {**fields, "content": content})  # cast-ok: the same message with new content


def _parts(content: object) -> Sequence[object] | None:
    try:
        return _LIST.validate_python(content)
    except ValidationError:
        return None


def _without_empty_text(message: AllMessageValues) -> AllMessageValues:
    """Moonshot answers 400 "text content is empty" to an empty text part and 400 "must not be
    empty" to an assistant message with no content, tool calls, or reasoning, and a single space is
    the least it accepts there. An empty user or system message is the caller's to fix and is sent
    as written."""
    fields: Final = _MAPPING.validate_python(message)
    content: Final = fields.get("content")
    parts: Final = _parts(content)
    kept: Final = [part for part in parts or [] if not _is_empty_text_part(part)]
    if kept:
        return message if parts is not None and len(kept) == len(parts) else _with_content(fields, kept)
    if parts is None and content:
        return message
    if _may_be_empty(fields):
        return message if parts is None else _with_content(fields, "")
    return _with_content(fields, " ") if fields.get("role") == "assistant" else message


class MoonshotChatConfig(OpenAIGPTConfig):
    _named_tool_choice_conflicts_with_thinking: bool = True
    _rejects_empty_text: bool = True

    @overload
    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: Literal[True]
    ) -> Coroutine[object, object, list[AllMessageValues]]: ...

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],
        model: str,
        is_async: Literal[False] = False,
    ) -> list[AllMessageValues]: ...

    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: bool = False
    ) -> list[AllMessageValues] | Coroutine[object, object, list[AllMessageValues]]:
        """
        Moonshot text-only models don't support content in list format.
        Multimodal models (kimi-k2.5, kimi-latest, etc.) accept the
        standard OpenAI content array with non-text blocks (image_url,
        input_audio, video_url, file, etc.).

        If any message contains a non-text content part, skip flattening
        so the multimodal payload is preserved.
        """
        has_non_text = False
        for m in messages:
            _content = m.get("content")
            if _content and isinstance(_content, list):
                if any(c.get("type") != "text" for c in _content):
                    has_non_text = True
                    break

        if not has_non_text:
            messages = handle_messages_with_content_list_to_str_conversion(messages)
        sendable: Final = (
            [_without_empty_text(message) for message in messages] if self._rejects_empty_text else messages
        )

        if is_async:
            return super()._transform_messages(messages=sendable, model=model, is_async=True)
        else:
            return super()._transform_messages(messages=sendable, model=model, is_async=False)

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        api_base = api_base or get_secret_str("MOONSHOT_API_BASE") or "https://api.moonshot.ai/v1"
        dynamic_api_key: Final = api_key or get_secret_str("MOONSHOT_API_KEY")
        return api_base, dynamic_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        If api_base is not provided, use the default Moonshot AI /chat/completions endpoint.
        """
        return ensure_api_route(api_base or "https://api.moonshot.ai/v1", "chat/completions")

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Get the supported OpenAI params for Moonshot AI models

        Moonshot AI limitations:
        - functions parameter is not supported (use tools instead)
        - tool_choice doesn't support "required" value before Kimi K3
        - kimi-thinking-preview doesn't support tool calls at all

        A reasoning model additionally takes `reasoning_effort`, which the OpenAI base list this
        subtracts from does not carry, so it has to be added back rather than merely kept.
        """
        excluded_params: Final = frozenset(
            ("functions", "tools", "tool_choice") if "kimi-thinking-preview" in model else ("functions",)
        )
        base_openai_params: Final = super().get_supported_openai_params(model=model)
        supported: Final = [param for param in base_openai_params if param not in excluded_params]
        if supports_reasoning(model=model, custom_llm_provider="moonshot"):
            return [*supported, "reasoning_effort"]
        return supported

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
    ) -> dict:
        """
        Map OpenAI parameters to Moonshot AI parameters

        Handles Moonshot AI specific limitations:
        - tool_choice doesn't support "required" value
        - Temperature <0.3 limitation for n>1
        """
        supported_openai_params: Final = self.get_supported_openai_params(model)
        for param, value in non_default_params.items():
            if param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            elif param not in supported_openai_params:
                continue
            elif param == "reasoning_effort":
                if (effort := _reasoning_effort_string(value)) is not None:
                    optional_params["reasoning_effort"] = effort
            else:
                optional_params[param] = value

        ##########################################
        # temperature limitations
        # 1. reasoning models (kimi-k2.5, kimi-k2.6, ...) reject every temperature
        #    except 1, so the param is dropped and the model's default is used
        # 2. `temperature` on KIMI API is [0, 1] but OpenAI is [0, 2]
        # 3. If temperature < 0.3 and n > 1, KIMI will raise an exception.
        #       If we enter this condition, we set the temperature to 0.3 as suggested by Moonshot AI
        ##########################################
        if supports_reasoning(model=model, custom_llm_provider="moonshot"):
            optional_params.pop("temperature", None)
        elif "temperature" in optional_params:
            optional_params["temperature"] = min(optional_params["temperature"], 1)
            if optional_params["temperature"] < 0.3 and optional_params.get("n", 1) > 1:
                optional_params["temperature"] = 0.3
        return optional_params

    def fill_reasoning_content(self, messages: list[AllMessageValues]) -> list[AllMessageValues]:
        """
        Moonshot reasoning models require `reasoning_content` on every assistant
        message that contains tool_calls (multi-turn tool-calling flows).

        For each such message that is missing the field:
          1. Check if reasoning_content exists at the top level (for Pydantic models
             that have the attribute but don't support 'in' operator)
          2. Promote provider_specific_fields["reasoning_content"] if present and non-empty
             (this is where LiteLLM stores it from a previous response)
          3. Otherwise inject a single space — the minimum value the API accepts
        Messages that already carry the field, or are not assistant/tool-call messages,
        are appended as-is (no copy made).
        """
        result: Final[list[AllMessageValues]] = []
        for msg in messages:
            if (
                msg.get("role") == "assistant"
                and msg.get("tool_calls")
                and not msg.get(
                    "reasoning_content"
                )  # Check using .get() which works for both dicts and Pydantic models
            ):
                patched = dict(cast(dict, msg))
                provider_fields = patched.get("provider_specific_fields") or {}
                stored = provider_fields.get("reasoning_content")
                if stored:
                    patched["reasoning_content"] = stored
                    # Remove the promoted key from provider_specific_fields to
                    # avoid sending the value twice in the serialised request body
                    cleaned_provider_fields = dict(provider_fields)
                    cleaned_provider_fields.pop("reasoning_content", None)
                    patched["provider_specific_fields"] = cleaned_provider_fields
                else:
                    litellm.verbose_logger.warning(
                        "Moonshot reasoning model: assistant tool-call message is missing "
                        "`reasoning_content`. Injecting a placeholder to satisfy API validation. "
                        "For best results, preserve `reasoning_content` from the original "
                        "assistant response when building multi-turn conversation history."
                    )
                    patched["reasoning_content"] = " "
                result.append(cast(AllMessageValues, patched))
            else:
                result.append(msg)
        return result

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict:
        """
        Transform the overall request to be sent to the API.
        Returns:
            dict: The transformed request. Sent as the body of the API call.
        """
        is_k3: Final = _is_kimi_k3(model)
        rewrites_named_tool_choice: Final = (
            is_k3 and self._named_tool_choice_conflicts_with_thinking and not _thinking_is_off(optional_params)
        )
        request_params: Final = (
            {**optional_params, **_named_tool_as_required(optional_params)}
            if rewrites_named_tool_choice
            else optional_params
        )
        if not is_k3 and optional_params.get("tool_choice", None) == "required":
            messages = self._add_tool_choice_required_message(
                messages=messages,
                optional_params=optional_params,
            )

        # Moonshot reasoning models: fill in reasoning_content before the API call
        if supports_reasoning(model=model, custom_llm_provider="moonshot"):
            messages = self.fill_reasoning_content(messages)

        # Call parent transform_request which handles _transform_messages
        return super().transform_request(
            model=model,
            messages=messages,
            optional_params=request_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    def _add_tool_choice_required_message(
        self, messages: list[AllMessageValues], optional_params: dict[str, object]
    ) -> list[AllMessageValues]:
        """
        Add a message to the messages list to indicate that the tool choice is required.

        https://platform.moonshot.ai/docs/guide/migrating-from-openai-to-kimi#about-tool_choice
        """
        optional_params.pop("tool_choice")
        return [
            *messages,
            {
                "role": "user",
                "content": "Please select a tool to handle the current issue.",  # Usually, the Kimi large language model understands the intention to invoke a tool and selects one for invocation
            },
        ]
