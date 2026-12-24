from pydantic import Field

from .base import GuardrailConfigModel


class AporiaGuardrailConfigModel(GuardrailConfigModel):
    api_key: str | None = Field(
        default=None,
        description=(
            "The API key for the Aporia guardrail. If not provided, the `APORIA_API_KEY` environment variable "
            "is read. The fields left out of the config are all read from their deprecated `APORIO_*` names "
            "instead, and the proxy logs a warning to rename them, when one of those `APORIO_*` names holds a "
            "value, or when one is set, even to an empty string, while an `APORIA_*` name of those fields is "
            "unset or empty."
        ),
    )
    api_base: str | None = Field(
        default=None,
        description=(
            "The API base for the Aporia guardrail. If not provided, the `APORIA_API_BASE` environment variable "
            "is read. The fields left out of the config are all read from their deprecated `APORIO_*` names "
            "instead, and the proxy logs a warning to rename them, when one of those `APORIO_*` names holds a "
            "value, or when one is set, even to an empty string, while an `APORIA_*` name of those fields is "
            "unset or empty."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Aporia AI"
