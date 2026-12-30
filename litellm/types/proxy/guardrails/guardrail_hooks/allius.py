from typing import Literal

from pydantic import Field

from .base import GuardrailConfigModel


class AlliusGuardrailConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
    """Configuration parameters for the Allius guardrail."""

    api_key: str | None = Field(
        default=None,
        description="Allius API key. If not provided, the ALLIUS_API_KEY environment variable is checked.",
    )
    api_base: str | None = Field(
        default=None,
        description=("Allius API base URL. Defaults to https://allius.app/v1, or ALLIUS_API_BASE when set."),
    )
    allius_mode: Literal["general", "medical", "legal", "finance"] | None = Field(
        default=None,
        description=(
            "Detection preset. medical adds medical details, legal also hides organisations and is strict, "
            "finance hides companies and is strict. Defaults to general."
        ),
    )
    allius_organisations: bool | None = Field(
        default=None,
        description="Also replace the names of private companies and organisations. Off by default.",
    )
    allius_strict: bool | None = Field(
        default=None,
        description=(
            "Refuse the request when Allius cannot decide whether a word is a person's name, instead of "
            "sending it. Off by default."
        ),
    )
    allius_restore_output: bool | None = Field(
        default=True,
        description=(
            "Put the real values back in the model's reply (post_call). The map from stand-in to real value "
            "is kept in this proxy's memory for the call only; the reply is not sent to Allius."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Allius"
