from pydantic import ConfigDict, Field

from .base import GuardrailConfigModel


class MicrosoftPurviewGuardrailConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(
        description="Microsoft Entra ID tenant ID for Microsoft Purview DLP.",
    )
    client_id: str = Field(
        description="Microsoft Entra application (client) ID with Purview permissions.",
    )
    api_key: str = Field(
        description="Microsoft Entra application client secret for authenticating to Microsoft Purview.",
    )
    purview_app_name: str | None = Field(
        default="LiteLLM",
        description="Application name reported to Microsoft Purview audit and DLP logs.",
    )
    user_id_field: str | None = Field(
        default="user_id",
        description="Request metadata field used as the Entra user identifier for Purview evaluation.",
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Microsoft Purview DLP"
