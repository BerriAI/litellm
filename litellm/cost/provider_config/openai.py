from litellm.cost.provider_config.base import BaseProviderConfig


class OpenAIProviderConfig(BaseProviderConfig, total=False):
    """A cost map row's `openai_provider_config`: what depends on the OpenAI API serving the model."""
