from typing import Literal

from pydantic import ConfigDict, Field

from .base import GuardrailConfigModel


class MCPSecurityGuardrailConfigModel(
    GuardrailConfigModel  # pyright: ignore[reportMissingTypeArgument]  # unparameterized UI model
):
    model_config = ConfigDict(frozen=True)

    on_violation: Literal["block", "alert"] | None = Field(
        default="block",
        description=(
            "Action when a request references an unregistered MCP server: "
            "'block' rejects the request and 'alert' logs a warning."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "MCP Security"
