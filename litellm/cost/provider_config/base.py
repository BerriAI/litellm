from typing_extensions import ReadOnly, TypedDict


class BaseProviderConfig(TypedDict, total=False):
    """The keys every provider's `<provider>_provider_config` shares: what depends on the API serving the model."""

    supports_assistant_prefill: ReadOnly[bool]
    supports_mid_conversation_system: ReadOnly[bool]
    supports_native_streaming: ReadOnly[bool]
    supports_native_structured_output: ReadOnly[bool]
    supports_prompt_cache_breakpoint: ReadOnly[bool]
    supports_prompt_caching: ReadOnly[bool]
    supports_response_schema: ReadOnly[bool]
    supports_tool_choice: ReadOnly[bool]
    supports_tool_search: ReadOnly[bool]
    supports_web_search: ReadOnly[bool]
