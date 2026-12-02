"""
Translates from OpenAI's `/v1/chat/completions` to Moonshot AI's `/v1/chat/completions`
"""

from collections.abc import Coroutine, Mapping
from typing import Final, Literal, cast, overload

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


def _field(value: object, key: str) -> object:
    """value[key] when value is a mapping, else None."""
    return cast(Mapping[str, object], value).get(key) if isinstance(value, Mapping) else None


def _accepts_tool_choice_required(model: str) -> bool:
    """The Kimi K3 series takes tool_choice="required". kimi-k2.6 and kimi-k2.7-code
    return an error for it, as did the older moonshot-v1 models.
    https://platform.kimi.ai/docs/api/models-overview"""
    return model.lower().removeprefix("moonshot/").startswith("kimi-k3")


class MoonshotChatConfig(OpenAIGPTConfig):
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

        if is_async:
            return super()._transform_messages(messages=messages, model=model, is_async=True)
        else:
            return super()._transform_messages(messages=messages, model=model, is_async=False)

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
        - tool_choice="required" is rejected by models before Kimi K3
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
        - tool_choice="required" is rejected by models before Kimi K3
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
        # Moonshot rejects a named tool_choice while thinking is on with
        # "tool_choice 'specified' is incompatible with thinking enabled", so the
        # request is narrowed to that one tool and forced with "required" instead
        if self._thinking_enabled(model, optional_params):
            self._force_named_tool_with_required(optional_params)

        # Kimi K3 accepts tool_choice="required" natively. Older models reject it,
        # so a message asking for a tool is appended in its place
        if optional_params.get("tool_choice", None) == "required" and not _accepts_tool_choice_required(model):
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
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    @staticmethod
    def _thinking_enabled(model: str, optional_params: dict[str, object]) -> bool:
        """Kimi reasoning models think unless the caller turned it off with
        thinking={"type": "disabled"} (only kimi-k2.6 accepts that)."""
        if not supports_reasoning(model=model, custom_llm_provider="moonshot"):
            return False
        for thinking in (
            optional_params.get("thinking"),
            _field(optional_params.get("extra_body"), "thinking"),
        ):
            if _field(thinking, "type") == "disabled":
                return False
        return True

    @staticmethod
    def _force_named_tool_with_required(optional_params: dict[str, object]) -> None:
        """Turn {"type": "function", "function": {"name": X}} into tool_choice="required"
        with only tool X offered, which forces the same call in a shape Moonshot accepts
        while thinking. Leaves the request alone when X is not among the tools."""
        name: Final = _field(_field(optional_params.get("tool_choice"), "function"), "name")
        tools: Final = optional_params.get("tools")
        if not isinstance(name, str) or not isinstance(tools, list):
            return
        named_tools: Final[list[object]] = [
            tool for tool in cast(list[object], tools) if _field(_field(tool, "function"), "name") == name
        ]
        if not named_tools:
            return
        optional_params["tools"] = named_tools
        optional_params["tool_choice"] = "required"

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
