"""
DeepSeek Anthropic-compatible messages transformation config.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.anthropic.messages.native.transformation import (
    AnthropicMessagesConfig,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams
from litellm.utils import is_known_non_reasoning_model

_OBJECT_LIST: Final = TypeAdapter(list[object])
_FIELDS: Final = TypeAdapter(dict[str, object])
_TOOL_FIELDS: Final = TypeAdapter(dict[object, object])
DEEPSEEK_EFFORT_LEVELS: Final = ("none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max")


@dataclass(frozen=True, slots=True)
class _InvalidEffort:
    field: str
    effort: object


def _without(params: Mapping[str, object], key: str) -> Mapping[str, object]:
    return {name: value for name, value in params.items() if name != key}


def _with_output_config_effort(
    params: Mapping[str, object], alias_effort: str | None, drop_params: bool
) -> Mapping[str, object] | _InvalidEffort:
    output_config: Final = params.get("output_config")
    if output_config is not None and not isinstance(output_config, dict):
        return params
    fields: Final = _FIELDS.validate_python(output_config or {})
    caller_effort: Final = fields.get("effort")
    if caller_effort is None and alias_effort is None:
        return params
    alias_decides: Final = caller_effort not in DEEPSEEK_EFFORT_LEVELS
    if alias_decides and caller_effort is not None and not drop_params:
        return _InvalidEffort(field="output_config.effort", effort=caller_effort)
    effort: Final = alias_effort if alias_decides else caller_effort
    remaining: Final = {**_without(fields, "effort"), **({} if effort is None else {"effort": effort})}
    alias_clears_thinking: Final = alias_decides and effort == "none"
    kept: Final = _without(params, "thinking") if alias_clears_thinking else params
    return {**_without(kept, "output_config"), **({"output_config": remaining} if remaining else {})}


def _deepseek_effort_params(params: Mapping[str, object], drop_params: bool) -> Mapping[str, object] | _InvalidEffort:
    alias: Final = params.get("reasoning_effort")
    if not isinstance(alias, str):
        return _with_output_config_effort(params, None, drop_params)
    if alias in DEEPSEEK_EFFORT_LEVELS:
        return _with_output_config_effort(_without(params, "reasoning_effort"), alias, drop_params)
    if not drop_params:
        return _InvalidEffort(field="reasoning_effort", effort=alias)
    return _with_output_config_effort(_without(params, "reasoning_effort"), None, drop_params)


def _deepseek_request_params(
    model: str, custom_llm_provider: str, params: Mapping[str, object], drop_params: bool
) -> Mapping[str, object] | _InvalidEffort:
    if is_known_non_reasoning_model(model, custom_llm_provider):
        return params
    return _deepseek_effort_params(params, drop_params)


def _custom_tool_without_type(tool: object) -> Mapping[object, object] | None:
    if not isinstance(tool, dict):
        return None
    fields: Final = _TOOL_FIELDS.validate_python(tool)
    if fields.get("type") == "custom":
        fields.pop("type", None)
        return fields
    return None


def _sanitized_tool(tool: object) -> object:
    stripped: Final = _custom_tool_without_type(tool)
    return tool if stripped is None else stripped


def sanitize_tools_for_deepseek(tools: Sequence[object]) -> Sequence[object]:
    return [_sanitized_tool(tool) for tool in tools]


def _block_type(block: object) -> object:
    return _FIELDS.validate_python(block).get("type") if isinstance(block, dict) else None


def _content_blocks(content: object) -> Sequence[object]:
    return _OBJECT_LIST.validate_python(content) if isinstance(content, list) else ()


def _fields(value: object) -> Mapping[str, object]:
    return _FIELDS.validate_python(value) if isinstance(value, dict) else {}


def _only_tool_results(message: object) -> bool:
    fields: Final = _fields(message)
    blocks: Final = _content_blocks(fields.get("content"))
    return (
        fields.get("role") == "user" and bool(blocks) and all(_block_type(block) == "tool_result" for block in blocks)
    )


def _continues_tool_loop(message: object) -> bool:
    return _fields(message).get("role") != "user" or _only_tool_results(message)


def _empty_thinking_block() -> Mapping[str, object]:
    return {"type": "thinking", "thinking": ""}


def _with_thinking_block(message: object) -> object:
    fields: Final = _fields(message)
    if fields.get("role") != "assistant":
        return message
    content: Final = fields.get("content")
    if isinstance(content, str):
        return {**fields, "content": [_empty_thinking_block(), {"type": "text", "text": content}]}
    if not isinstance(content, list):
        return message
    blocks: Final = _OBJECT_LIST.validate_python(content)
    if any(_block_type(block) == "thinking" for block in blocks):
        return message
    return {**fields, "content": [_empty_thinking_block(), *blocks]}


def _thinking_off(params: Mapping[str, object], thinks_by_default: bool) -> bool:
    thinking_type: Final = _fields(params.get("thinking")).get("type")
    if thinking_type is not None:
        return thinking_type == "disabled"
    return not thinks_by_default or _fields(params.get("output_config")).get("effort") == "none"


def _open_tool_loop_start(messages: Sequence[object]) -> int:
    real_turn_ends: Final = (
        len(messages) - offset for offset, message in enumerate(reversed(messages)) if not _continues_tool_loop(message)
    )
    return next(real_turn_ends, 0)


def with_open_tool_loop_thinking(
    messages: Sequence[object], params: Mapping[str, object], thinks_by_default: bool
) -> Sequence[object]:
    loop_start: Final = _open_tool_loop_start(messages)
    open_loop: Final = messages[loop_start:]
    if _thinking_off(params, thinks_by_default) or not any(map(_only_tool_results, open_loop)):
        return messages
    return [*messages[:loop_start], *map(_with_thinking_block, open_loop)]


def _with_open_tool_loop_thinking(request: Mapping[str, object], thinks_by_default: bool) -> Mapping[str, object]:
    messages: Final = request.get("messages")
    if not isinstance(messages, list):
        return request
    return {
        **request,
        "messages": with_open_tool_loop_thinking(_OBJECT_LIST.validate_python(messages), request, thinks_by_default),
    }


def deepseek_anthropic_base(api_base: str | None) -> str:
    configured: Final = DeepSeekAnthropicMessagesConfig.get_api_base(api_base=api_base).rstrip("/")
    if configured.endswith("/v1/messages") and "/anthropic/" in configured:
        return configured.removesuffix("/v1/messages")
    stripped: Final = configured.removesuffix("/v1/messages").removesuffix("/v1").removesuffix("/beta")
    if stripped.endswith("/anthropic") or "/anthropic/" in stripped:
        return stripped
    return join_api_base(stripped, "anthropic")


class DeepSeekAnthropicMessagesConfig(AnthropicMessagesConfig):
    """
    DeepSeek exposes an Anthropic-compatible Messages API at
    https://api.deepseek.com/anthropic.

    It accepts the native Anthropic Messages conversation shape, including
    thinking blocks in assistant history, but rejects Anthropic's explicit
    custom-tool discriminator (`{"type": "custom"}`).

    Its reasoning models read `output_config.effort` natively, ignore
    `budget_tokens`, and accept any `temperature`, so the Claude-specific
    effort and temperature reshaping only applies to models the cost map
    lists without reasoning.
    """

    @property
    def custom_llm_provider(self) -> str | None:
        return "deepseek"

    def takes_thinking_block_binding(self) -> bool:
        """It serves no Claude model, and ``thinking.block_binding`` is Claude's control for thinking bound to
        another prefix."""
        return False

    def should_strip_billing_metadata(self) -> bool:
        return True

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        return api_key or get_secret_str("DEEPSEEK_API_KEY") or litellm.api_key

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str:
        return (
            api_base
            or get_secret_str("DEEPSEEK_ANTHROPIC_API_BASE")
            or get_secret_str("DEEPSEEK_API_BASE")
            or "https://api.deepseek.com/anthropic"
        )

    def validate_anthropic_messages_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: Sequence[object],
        optional_params: dict[str, object],
        litellm_params: object,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict[str, str], str | None]:
        dynamic_api_key: Final = self.get_api_key(api_key=api_key)

        if "x-api-key" not in headers and "authorization" not in headers and dynamic_api_key is not None:
            headers["x-api-key"] = dynamic_api_key

        if "anthropic-version" not in headers:
            headers["anthropic-version"] = "2023-06-01"
        if "content-type" not in headers:
            headers["content-type"] = "application/json"

        headers = self._update_headers_with_anthropic_beta(
            headers=headers,
            optional_params=optional_params,
            custom_llm_provider=self.custom_llm_provider or "deepseek",
            messages=messages,
        )

        return headers, api_base

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: object,
        litellm_params: object,
        stream: bool | None = None,
    ) -> str:
        return join_api_base(deepseek_anthropic_base(api_base), "v1/messages")

    def _translate_adaptive_effort_for_non_adaptive_model(
        self,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: the base hook edits the request params in place
        max_tokens: int | None,
        custom_llm_provider: str,
    ) -> None:
        if not is_known_non_reasoning_model(model, custom_llm_provider):
            return None
        return super()._translate_adaptive_effort_for_non_adaptive_model(
            model=model,
            optional_params=optional_params,
            max_tokens=max_tokens,
            custom_llm_provider=custom_llm_provider,
        )

    @staticmethod
    def _drop_incompatible_temperature_for_thinking(
        model: str,
        optional_params: dict[str, object],  # mutable-ok: the base hook edits the request params in place
        custom_llm_provider: str,
    ) -> None:
        if not is_known_non_reasoning_model(model, custom_llm_provider):
            return None
        return AnthropicMessagesConfig._drop_incompatible_temperature_for_thinking(  # pyright: ignore[reportUnknownMemberType]  # the base hook takes a bare dict
            model=model,
            optional_params=optional_params,
            custom_llm_provider=custom_llm_provider,
        )

    def transform_anthropic_messages_request(
        self,
        model: str,
        messages: list[dict],
        anthropic_messages_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],
    ) -> dict[str, object]:
        effort_params: Final = _deepseek_request_params(
            model,
            self._resolved_provider,
            _FIELDS.validate_python(anthropic_messages_optional_request_params),
            drops_unsupported_params(litellm_params.drop_params),
        )
        if isinstance(effort_params, _InvalidEffort):
            raise AnthropicError(
                message=(
                    f"Invalid {effort_params.field}: {effort_params.effort!r}. DeepSeek accepts one of: "
                    f"{', '.join(repr(level) for level in DEEPSEEK_EFFORT_LEVELS)}"
                ),
                status_code=400,
            )
        anthropic_messages_request: Final = _FIELDS.validate_python(
            _with_open_tool_loop_thinking(
                super().transform_anthropic_messages_request(
                    model=model,
                    messages=messages,
                    anthropic_messages_optional_request_params=dict(effort_params),
                    litellm_params=litellm_params,
                    headers=headers,
                ),
                thinks_by_default=not is_known_non_reasoning_model(model, self._resolved_provider),
            )
        )
        tools: Final = anthropic_messages_request.get("tools")
        if not isinstance(tools, list):
            return anthropic_messages_request
        sanitized: Final = {
            **anthropic_messages_request,
            "tools": sanitize_tools_for_deepseek(_OBJECT_LIST.validate_python(tools)),
        }
        return sanitized
