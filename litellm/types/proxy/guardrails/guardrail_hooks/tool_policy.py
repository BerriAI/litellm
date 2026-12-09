from pydantic import ConfigDict

from .base import GuardrailConfigModel


class ToolPolicyGuardrailConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
    model_config = ConfigDict(frozen=True)

    @staticmethod
    def ui_friendly_name() -> str:
        return "Tool Policy"
