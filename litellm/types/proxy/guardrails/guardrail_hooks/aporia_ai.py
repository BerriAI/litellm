from pydantic import Field

from .base import GuardrailConfigModel


class AporiaGuardrailConfigModel(GuardrailConfigModel):
    api_key: str | None = Field(
        default=None,
        description=(
            "The API key for the Aporia guardrail. If not provided, the `APORIA_API_KEY` environment variable "
            "is read. While the deprecated `APORIO_*` name of any field left out of the config holds a value, "
            "all of those fields are read from their `APORIO_*` names instead and the proxy logs a warning to "
            "rename them."
        ),
    )
    api_base: str | None = Field(
        default=None,
        description=(
            "The API base for the Aporia guardrail. If not provided, the `APORIA_API_BASE` environment variable "
            "is read. While the deprecated `APORIO_*` name of any field left out of the config holds a value, "
            "all of those fields are read from their `APORIO_*` names instead and the proxy logs a warning to "
            "rename them."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Aporia AI"
