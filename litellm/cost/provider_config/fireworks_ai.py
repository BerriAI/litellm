from litellm.cost.provider_config.base import BaseProviderConfig


class FireworksAIProviderConfig(BaseProviderConfig, total=False):
    """A cost map row's `fireworks_ai_provider_config`: what depends on Fireworks AI serving the model."""
