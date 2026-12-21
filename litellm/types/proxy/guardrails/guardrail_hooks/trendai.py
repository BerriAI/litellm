from typing import Literal

from pydantic import ConfigDict, Field

from .base import GuardrailConfigModel


class TrendAIGuardrailConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
    model_config = ConfigDict(frozen=True)

    api_key: str | None = Field(
        default=None,
        description="Authentication token generated on the LiteLLM connector in TrendAI Vision One. "
        "If not provided, the `TMV1_API_KEY` environment variable is checked.",
    )
    api_base: str | None = Field(
        default=None,
        description="AI Guard endpoint URL for your TrendAI Vision One region, e.g. "
        "https://api.xdr.trendmicro.com/v3.0/aiSecurity. If not provided, the "
        "`TRENDAI_AI_GUARD_BASE_URL` environment variable is checked.",
    )
    app_name: str | None = Field(
        default=None,
        description="Application name TrendAI Vision One reports these scans under. If not provided, the "
        "`TMV1_APPLICATION_NAME` environment variable is checked, defaulting to 'litellm'.",
    )
    unreachable_fallback: Literal["fail_closed", "fail_open"] = Field(
        default="fail_closed",
        description="What to do when AI Guard cannot evaluate the content. 'fail_closed' = block (default), "
        "'fail_open' = allow.",
    )
    timeout: float = Field(
        default=5.0,
        description="HTTP request timeout in seconds for each AI Guard scan.",
    )
    stream_overlap_size: int = Field(
        default=256,
        description="Character overlap between consecutive scan windows when content exceeds the chunk size.",
    )
    response_content_chunk_size_bytes: int = Field(
        default=49_500,
        description="Maximum UTF-8 byte size of each response text window sent to AI Guard.",
    )
    request_content_chunk_size_bytes: int = Field(
        default=49_500,
        description="Maximum UTF-8 byte size of each request text window sent to AI Guard.",
    )
    streaming_buffer_until_moderated: bool = Field(
        default=True,
        description="Hold streamed response chunks until AI Guard finishes scanning.",
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "TrendAI"
