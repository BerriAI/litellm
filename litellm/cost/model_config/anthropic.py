from typing_extensions import ReadOnly

from litellm.cost.model_config.base import BaseModelConfig


class AnthropicModelConfig(BaseModelConfig, total=False):
    """A cost map row's `anthropic_model_config`: what a Claude model does on every API that serves it."""

    supports_adaptive_thinking: ReadOnly[bool]
    supports_between_tools_thinking: ReadOnly[bool]
    supports_forced_tool_use: ReadOnly[bool]
    supports_legacy_thinking: ReadOnly[bool]
    supports_output_config: ReadOnly[bool]
    supports_per_turn_effort: ReadOnly[bool]
    thinking_always_on: ReadOnly[bool]
    thinking_on_by_default: ReadOnly[bool]
