from typing import Literal

from pydantic import Field

from .base import GuardrailConfigModel


class MintSecurityGuardrailConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
    """Configuration parameters for the Mint Security guardrail."""

    api_key: str | None = Field(
        default=None,
        description=(
            "Mint gateway access key, generated in Mint under Integrations, LiteLLM. "
            "If not provided, the MINT_GATEWAY_KEY environment variable is checked."
        ),
    )
    api_base: str | None = Field(
        default=None,
        description=(
            "Full Mint guardrail URL, overriding mint_region and mint_gateway_name. "
            "If not provided, the MINT_GUARDRAIL_API_BASE environment variable is checked."
        ),
    )
    mint_region: Literal["us", "eu"] | None = Field(
        default=None,
        description="Region of your Mint tenant. Defaults to us.",
    )
    mint_gateway_name: str | None = Field(
        default=None,
        description="Gateway name you entered in Mint. Required unless api_base is set.",
    )
    unreachable_fallback: Literal["fail_closed", "fail_open"] = Field(
        default="fail_closed",
        description=(
            "Behavior when Mint is unreachable or too slow. fail_closed blocks the call (default). "
            "fail_open logs a critical error and lets the call through unchecked."
        ),
    )
    fail_on_error: bool | None = Field(
        default=True,
        description=(
            "If False, let calls through unchecked on any failed check, including a rejected access key "
            "and an answer LiteLLM cannot read."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Mint Security"
