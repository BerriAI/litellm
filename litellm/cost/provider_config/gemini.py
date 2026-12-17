from typing_extensions import ReadOnly, TypedDict


class GeminiProviderConfig(TypedDict, total=False):
    """A cost map row's `gemini_provider_config`: what depends on Google AI Studio serving the model."""

    supports_logprobs: ReadOnly[bool]
    supports_search_tools_with_functions: ReadOnly[bool]
    supports_speech_metadata: ReadOnly[bool]
    supports_url_context: ReadOnly[bool]
    uses_v1alpha_api: ReadOnly[bool]
