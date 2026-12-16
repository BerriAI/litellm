from collections.abc import Mapping

from pydantic import Field

from .base import GuardrailConfigModel


class CheckPointGuardrailConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
    api_key: str | None = Field(
        default=None, description="Optional screening bearer key. Defaults to CHECKPOINT_API_KEY."
    )
    api_base: str | None = Field(
        default=None, description="Gateway base URL. Defaults to CHECKPOINT_API_BASE, then https://api.lakera.ai."
    )
    project_id: str | None = Field(
        default=None,
        description="Policy project. Defaults to CHECKPOINT_PROJECT_ID, then the gateway's default project.",
    )
    metadata: Mapping[str, str] | None = Field(
        default=None,
        description="Labels added to the metadata of every screening, for filtering Check Point's request logs.",
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Check Point AI Guardrails"
