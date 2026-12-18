from typing_extensions import ReadOnly

from litellm.cost.model_config.base import BaseModelConfig


class OpenAIModelConfig(BaseModelConfig, total=False):
    """A cost map row's `openai_model_config`: what an OpenAI model does on every API that serves it."""

    reasoning_contexts: ReadOnly[tuple[str, ...]]
    reasoning_modes: ReadOnly[tuple[str, ...]]
