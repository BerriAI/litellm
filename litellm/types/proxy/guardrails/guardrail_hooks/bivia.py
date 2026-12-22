from typing import Literal

from pydantic import Field

from litellm.types.llms.base import LiteLLMBaseModel

from .base import GuardrailConfigModel


class BiviaGuardrailOptionalParams(LiteLLMBaseModel):
    """Optional tuning knobs for the Bivia (Articul8) relevance-based compaction guardrail."""

    relevance_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Relevance cutoff in [0, 1]. A completed tool exchange is dropped when Bivia "
            "scores the probability that it is still needed below this value. Defaults to 0.2."
        ),
    )
    min_chars_to_evaluate: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Skip tool exchanges whose combined tool-result text is shorter than this many characters. Defaults to 200."
        ),
    )
    max_result_chars_in_state: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Tool result text is truncated to this many characters when sent to Bivia, "
            "keeping the head and tail. Defaults to 4000."
        ),
    )


class BiviaGuardrailConfigModel(GuardrailConfigModel[BiviaGuardrailOptionalParams]):
    api_key: str | None = Field(
        default=None,
        description="Bivia API key, sent as a Bearer token. Falls back to the A8_API_KEY or BIVIA_API_KEY env var.",
    )
    api_base: str | None = Field(
        default=None,
        description=(
            "Base URL of the Bivia API. Falls back to the BIVIA_API_BASE env var, then https://api.articul8.ai/bivia."
        ),
    )
    model: str | None = Field(
        default=None,
        description="Bivia decision model. Defaults to 'dec-1'.",
    )
    unreachable_fallback: Literal["fail_closed", "fail_open"] = Field(
        default="fail_open",
        description=(
            "Behavior when the Bivia evaluation service is unreachable or errors. "
            "'fail_open' (default) forwards the request uncompacted. 'fail_closed' "
            "raises an error instead."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Bivia (Articul8) Compaction"
