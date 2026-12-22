from typing import Final, Protocol

from pydantic import (
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.types.guardrails import GuardrailParamUITypes
from litellm.types.llms.base_model import LiteLLMBaseModel

from .base import GuardrailConfigModel

_VALIDATED_FIELD: Final = TypeAdapter(object)


class _ValidationContext(Protocol):
    def get(self, key: str, /) -> object: ...


class ZscalerAIGuardStreamingParams(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    streaming_buffer_until_moderated: bool | None = Field(
        default=None,
        description=(
            "Hold streamed text until Zscaler AI Guard allows it, so a blocked response never reaches the client. "
            "Off by default, which streams text live and scans it every streaming_sampling_rate chunks. A policy "
            "pipeline step holds the stream unless this is false. List this guardrail before any live guardrail, "
            "because a live one that blocks partway leaves only the cut-off text for this one to scan."
        ),
    )
    streaming_buffer_release_on_scan: bool | None = Field(
        default=None,
        description=(
            "With streaming_buffer_until_moderated, release held text after each passing scan instead of at "
            "end of stream. Zscaler AI Guard can allow partial text that it blocks once more has arrived, so "
            "flagged text can still reach the client. Off by default."
        ),
    )
    streaming_end_of_stream_only: bool | None = Field(
        default=None,
        description=(
            "Scan the finished response once at end of stream instead of every streaming_sampling_rate chunks. "
            "Text already streamed is not withheld. Off by default."
        ),
    )
    streaming_sampling_rate: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Scan the streamed text every Nth chunk. Defaults to 5. Set 1 to scan every chunk, which stops a "
            "blocked response sooner and costs one Zscaler AI Guard call per chunk."
        ),
    )
    streaming_scan_in_background: bool | None = Field(
        default=None,
        description=(
            "Keep streaming while a sampled scan runs instead of pausing for it. A block still ends the stream "
            "when the scan returns. Off by default, and ignored when buffering or scanning at end of stream only."
        ),
    )

    @field_validator("*", mode="wrap")
    @classmethod
    def _ignore_invalid_value(
        cls, value: object, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
    ) -> object:
        try:
            validated: Final = _VALIDATED_FIELD.validate_python(handler(value))
        except ValidationError:
            context: Final = _VALIDATED_FIELD.validate_python(info.context)
            verbose_proxy_logger.warning(
                "Zscaler AI Guard guardrail %s: ignoring %s=%.100r, which is not a valid value",
                require_attributes(context, _ValidationContext, "get").get("guardrail_name") if context else None,
                info.field_name,
                value,
            )
            return None
        return validated


class ZscalerAIGuardConfigModel(GuardrailConfigModel[ZscalerAIGuardStreamingParams]):
    api_key: str | None = Field(
        default=None,
        description=(
            "API key for Zscaler AI Guard authentication. "
            "If not provided, falls back to ZSCALER_AI_GUARD_API_KEY environment variable."
        ),
    )

    api_base: str | None = Field(
        default=None,
        description=(
            "Zscaler AI Guard API endpoint. Determines policy resolution behavior:\n"
            "• /execute-policy (default) - Requires explicit policy_id in configuration\n"
            "• /resolve-and-execute-policy - Infers policy from user-api-key-alias header\n"
            "Default: https://api.us1.zseclipse.net/v1/detection/execute-policy\n"
            "Falls back to ZSCALER_AI_GUARD_URL environment variable."
        ),
        json_schema_extra={
            "examples": [
                "https://api.us1.zseclipse.net/v1/detection/execute-policy",
                "https://api.us1.zseclipse.net/v1/detection/resolve-and-execute-policy",
            ]
        },
    )

    policy_id: int | None = Field(
        default=None,
        description=(
            "Global policy ID for Zscaler AI Guard. Required when using /execute-policy endpoint.\n\n"
            "Set to 0 or leave empty when using /resolve-and-execute-policy with dynamic policy resolution.\n"
            "Falls back to ZSCALER_AI_GUARD_POLICY_ID environment variable."
        ),
        json_schema_extra={
            "ui_hint": "conditional_required",
            "condition": "Required when api_base ends with /execute-policy",
        },
    )

    send_user_api_key_alias: bool | None = Field(
        default=False,
        description=(
            "Send user API key alias in request headers as 'user-api-key-alias'. "
            "CRITICAL when using /resolve-and-execute-policy endpoint - the policy is inferred from this value. "
            "Also useful for tracking/auditing with /execute-policy endpoint."
        ),
        json_schema_extra={
            "ui_type": GuardrailParamUITypes.BOOL,
            "ui_hint": "recommended_when",
            "condition": "Recommended when api_base ends with /resolve-and-execute-policy",
        },
    )

    send_user_api_key_user_id: bool | None = Field(
        default=False,
        description=(
            "Send user API key user_id in request headers as 'user-api-key-user-id'. "
            "Enables user-level tracking and analytics in Zscaler AI Guard."
        ),
        json_schema_extra={"ui_type": GuardrailParamUITypes.BOOL},
    )

    send_user_api_key_team_id: bool | None = Field(
        default=False,
        description=(
            "Send user API key team_id in request headers as 'user-api-key-team-id'. "
            "Enables team-level tracking and analytics in Zscaler AI Guard."
        ),
        json_schema_extra={"ui_type": GuardrailParamUITypes.BOOL},
    )

    timeout: float | None = Field(
        default=None,
        description=(
            "Timeout for each Zscaler AI Guard API call, in seconds. Must be positive. "
            "Raise it if scans fail under load with 'Connection timed out'. "
            "Defaults to 5 seconds."
        ),
    )

    @model_validator(mode="after")
    def validate_endpoint_configuration(self) -> "ZscalerAIGuardConfigModel":
        """
        Validate configuration consistency between api_base and other fields.
        Provides warnings but doesn't block (since env vars might provide values).
        """
        import os

        # Resolve actual api_base value (including env fallback)
        api_base: Final = self.api_base or os.getenv(
            "ZSCALER_AI_GUARD_URL",
            "https://api.us1.zseclipse.net/v1/detection/execute-policy",
        )

        # Resolve actual policy_id value
        policy_id = self.policy_id
        if policy_id is None:
            env_policy: Final = os.getenv("ZSCALER_AI_GUARD_POLICY_ID")
            if env_policy:
                try:
                    policy_id = int(env_policy)
                except ValueError:
                    verbose_proxy_logger.warning(
                        "ZSCALER_AI_GUARD_POLICY_ID env var is not a valid integer: %s", env_policy
                    )

        # Check for configuration issues
        assert api_base is not None  # always set via env default above
        is_resolve_policy: Final = api_base.endswith("/resolve-and-execute-policy")
        is_execute_policy: Final = api_base.endswith("/execute-policy") and not is_resolve_policy

        # Scenario A: execute-policy without policy_id
        if is_execute_policy and (policy_id is None or policy_id < 1):
            verbose_proxy_logger.warning(
                "Using /execute-policy endpoint without a valid policy_id. "
                "Ensure ZSCALER_AI_GUARD_POLICY_ID environment variable is set, "
                "or provide policy_id via request/key/team metadata."
            )

        # Scenario B: resolve-and-execute-policy without user_api_key_alias
        if is_resolve_policy and not self.send_user_api_key_alias:
            verbose_proxy_logger.warning(
                "Using /resolve-and-execute-policy endpoint without send_user_api_key_alias=true. "
                "The endpoint requires user-api-key-alias header to resolve the policy. "
                "Set send_user_api_key_alias to true or ensure the header is sent via other means."
            )

        return self

    @staticmethod
    def ui_friendly_name() -> str:
        return "Zscaler AI Guard"
