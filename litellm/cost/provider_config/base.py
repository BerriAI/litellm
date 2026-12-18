from pydantic import BaseModel, ConfigDict, StrictBool


class BaseProviderCostMapConfig(BaseModel):
    """The keys every provider's `<provider>_provider_config` shares: what depends on the API serving the model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    supports_assistant_prefill: StrictBool | None = None
    supports_mid_conversation_system: StrictBool | None = None
    supports_native_streaming: StrictBool | None = None
    supports_native_structured_output: StrictBool | None = None
    supports_prompt_cache_breakpoint: StrictBool | None = None
    supports_prompt_caching: StrictBool | None = None
    supports_response_schema: StrictBool | None = None
    supports_tool_choice: StrictBool | None = None
    supports_tool_search: StrictBool | None = None
    supports_web_search: StrictBool | None = None
