from typing import Literal

from pydantic import Field

from .base import GuardrailConfigModel


class TrendAIGuardrailConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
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
    experimental_use_latest_role_message_only: bool | None = Field(
        default=False,
        description="Scan only the latest user message of a request instead of every message, which costs one "
        "AI Guard call per request instead of one per message. Earlier turns, system prompts and tool results "
        "are not scanned, so enable it only where the history is trusted. Responses are always scanned in full.",
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "TrendAI"
