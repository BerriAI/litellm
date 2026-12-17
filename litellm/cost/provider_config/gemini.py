from typing_extensions import ReadOnly, TypedDict


class GeminiProviderConfig(TypedDict, total=False):
    """A cost map row's `gemini_provider_config`: what depends on Google AI Studio serving the model."""

    uses_v1alpha_api: ReadOnly[bool]
