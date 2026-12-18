from typing_extensions import ReadOnly

from litellm.cost.provider_config.base import BaseProviderConfig


class GeminiProviderConfig(BaseProviderConfig, total=False):
    """A cost map row's `gemini_provider_config`: what depends on Google AI Studio serving the model."""

    supports_logprobs: ReadOnly[bool]
    supports_search_tools_with_functions: ReadOnly[bool]
    supports_speech_metadata: ReadOnly[bool]
    supports_url_context: ReadOnly[bool]
    uses_v1alpha_api: ReadOnly[bool]
