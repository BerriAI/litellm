from litellm.cost.model_config.base import BaseModelConfig


class OpenAIModelConfig(BaseModelConfig):
    """A cost map row's `openai_model_config`: what an OpenAI model does on every API that serves it."""

    reasoning_contexts: tuple[str, ...] | None = None
    reasoning_modes: tuple[str, ...] | None = None
