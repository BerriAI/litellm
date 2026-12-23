from pydantic import Field

from .base import GuardrailConfigModel


class AporiaGuardrailConfigModel(GuardrailConfigModel):
    api_key: str | None = Field(
        default=None,
        description=(
            "The API key for the Aporia guardrail. If not provided, the `APORIA_API_KEY` environment variable "
            "is checked. While the deprecated `APORIO_API_KEY`, or `APORIO_API_BASE` when `api_base` is also "
            "not provided, holds a value, `APORIO_API_KEY` is read instead."
        ),
    )
    api_base: str | None = Field(
        default=None,
        description=(
            "The API base for the Aporia guardrail. If not provided, the `APORIA_API_BASE` environment variable "
            "is checked. While the deprecated `APORIO_API_BASE`, or `APORIO_API_KEY` when `api_key` is also "
            "not provided, holds a value, `APORIO_API_BASE` is read instead."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Aporia AI"
