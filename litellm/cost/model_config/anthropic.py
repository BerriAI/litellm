from pydantic import StrictBool

from litellm.cost.model_config.base import BaseModelConfig


class AnthropicModelConfig(BaseModelConfig):
    """A cost map row's `anthropic_model_config`: what a Claude model does on every API that serves it."""

    supports_adaptive_thinking: StrictBool | None = None
    supports_between_tools_thinking: StrictBool | None = None
    supports_forced_tool_use: StrictBool | None = None
    supports_legacy_thinking: StrictBool | None = None
    supports_output_config: StrictBool | None = None
    supports_per_turn_effort: StrictBool | None = None
    thinking_always_on: StrictBool | None = None
    thinking_on_by_default: StrictBool | None = None
