from typing import Literal

from pydantic import Field

from .base import GuardrailConfigModel


class TensorustGuardrailConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
    """Configuration parameters for the Tensorust grounding guardrail."""

    api_key: str | None = Field(
        default=None,
        description="Tensorust API key. If not provided, the TENSORUST_API_KEY environment variable is checked.",
    )
    api_base: str | None = Field(
        default=None,
        description=(
            "Tensorust API base URL. LiteLLM appends /beta/litellm_basic_guardrail_api. "
            "Defaults to https://router.tensorust.com or TENSORUST_API_BASE when unset."
        ),
    )
    unreachable_fallback: Literal["fail_closed", "fail_open"] = Field(
        default="fail_closed",
        description=(
            "Behavior when the Tensorust service is unreachable. fail_closed blocks the response, "
            "fail_open lets it through."
        ),
    )
    fail_on_error: bool | None = Field(
        default=True,
        description="If False, allow responses when the guardrail returns an error other than an explicit block.",
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Tensorust"
