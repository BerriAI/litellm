from litellm.cost.provider_config.base import BaseProviderConfig


class GeminiProviderConfig(BaseProviderConfig):
    """A cost map row's `gemini_provider_config`: what depends on Google AI Studio serving the model."""

    supports_logprobs: bool | None = None
    supports_search_tools_with_functions: bool | None = None
    supports_speech_metadata: bool | None = None
    supports_url_context: bool | None = None
    uses_v1alpha_api: bool | None = None
