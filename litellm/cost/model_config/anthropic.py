from litellm.cost.model_config.base import BaseModelConfig


class AnthropicModelConfig(BaseModelConfig):
    """A cost map row's `anthropic_model_config`: what a Claude model does on every API that serves it."""

    supports_adaptive_thinking: bool | None = None
    supports_between_tools_thinking: bool | None = None
    supports_forced_tool_use: bool | None = None
    supports_legacy_thinking: bool | None = None
    supports_output_config: bool | None = None
    supports_per_turn_effort: bool | None = None
    thinking_always_on: bool | None = None
    thinking_on_by_default: bool | None = None
