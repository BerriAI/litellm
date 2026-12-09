from pydantic import ConfigDict, Field

from .base import GuardrailConfigModel


class RubrikGuardrailConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
    model_config = ConfigDict(frozen=True)

    api_key: str | None = Field(
        default=None,
        description="Rubrik API key. Reads from the RUBRIK_API_KEY environment variable when omitted.",
    )
    api_base: str | None = Field(
        default=None,
        description="Rubrik moderation webhook base URL. Reads from the RUBRIK_API_BASE environment variable when omitted.",
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Rubrik Guardrail"
