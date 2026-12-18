from pydantic import StrictBool

from litellm.cost.provider_config.base import BaseProviderConfig


class GeminiProviderConfig(BaseProviderConfig):
    """A cost map row's `gemini_provider_config`: what depends on Google AI Studio serving the model."""

    supports_logprobs: StrictBool | None = None
    supports_search_tools_with_functions: StrictBool | None = None
    supports_speech_metadata: StrictBool | None = None
    supports_url_context: StrictBool | None = None
    uses_v1alpha_api: StrictBool | None = None
