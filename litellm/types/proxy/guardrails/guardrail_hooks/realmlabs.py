from typing import Literal

from pydantic import Field

from .base import GuardrailConfigModel


class RealmLabsGuardrailConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
    """Configuration parameters for the Realm Labs guardrail."""

    api_base: str = Field(
        description=(
            "Base URL of the Realm Labs LiteLLM integration, for example "
            "https://realmguard.realmlabs.ai/api/integrations/v1/litellm. LiteLLM appends "
            "/beta/litellm_basic_guardrail_api."
        ),
    )
    api_key: str | None = Field(
        default=None,
        description="API key sent to the Realm Labs service in the x-api-key header.",
    )
    additional_provider_specific_params: dict[str, object] | None = Field(  # mutable-ok: the UI derives "dict" from it
        default=None,
        description=(
            "Values sent to the Realm Labs service with every check, such as realm_app_id (the Realm Labs "
            "application whose policies apply) and patterns."
        ),
    )
    unreachable_fallback: Literal["fail_closed", "fail_open"] = Field(
        default="fail_closed",
        description=(
            "Behavior when the Realm Labs service is unreachable. "
            "fail_closed blocks traffic when the service is unavailable (default, matches generic_guardrail_api). "
            "fail_open logs a critical error and allows the request to proceed."
        ),
    )
    fail_on_error: bool | None = Field(
        default=True,
        description=("If False, allow requests when the guardrail returns an error other than an explicit block."),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Realm Labs"
