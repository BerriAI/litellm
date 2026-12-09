from pydantic import ConfigDict

from .base import GuardrailConfigModel


class ToolPolicyGuardrailConfigModel(
    GuardrailConfigModel  # pyright: ignore[reportMissingTypeArgument]  # unparameterized UI model
):
    model_config = ConfigDict(frozen=True)

    @staticmethod
    def ui_friendly_name() -> str:
        return "Tool Policy"
