from pydantic import BaseModel, ConfigDict


class BaseProviderConfig(BaseModel):
    """The keys every provider's `<provider>_provider_config` shares: what depends on the API serving the model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    supports_assistant_prefill: bool = False
    supports_mid_conversation_system: bool = False
    supports_native_streaming: bool = False
    supports_native_structured_output: bool = False
    supports_prompt_cache_breakpoint: bool = False
    supports_prompt_caching: bool = False
    supports_response_schema: bool = False
    supports_tool_choice: bool = False
    supports_tool_search: bool = False
    supports_web_search: bool = False
