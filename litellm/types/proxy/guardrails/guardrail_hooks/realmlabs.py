from collections.abc import Mapping
from typing import Literal

from pydantic import ConfigDict, Field

from litellm.types.llms.base import LiteLLMBaseModel

from .base import GuardrailConfigModel


class RealmLabsGuardrailConfigModelOptionalParams(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    streaming_transform_mode: Literal["block_only", "incremental_diff"] | None = Field(
        default=None,
        description=(
            "How Realm Labs redactions reach a streamed reply. incremental_diff (default when unset) withholds the raw "
            "chunks and streams the redacted text instead, on /v1/chat/completions only. A streamed reply Realm Labs "
            "redacts on any other route, or under block_only, is blocked, since that stream cannot carry the "
            "redacted text. A streamed tool call is held until Realm Labs checks it, and blocked if Realm Labs "
            "redacts its arguments."
        ),
    )
    streaming_buffer_until_moderated: bool | None = Field(
        default=None,
        description=(
            "When True (default when unset), withhold the streamed reply until Realm Labs has checked all of it, so "
            "a reply that gets blocked shows the client nothing and the first token waits for the whole answer."
        ),
    )
    streaming_end_of_stream_only: bool | None = Field(
        default=None,
        description=(
            "If True, check the assembled reply once at end of stream instead of every streaming_sampling_rate chunks."
        ),
    )
    streaming_sampling_rate: int | None = Field(
        default=None,
        ge=1,
        description=(
            "When streaming_end_of_stream_only is False, check the streamed reply every Nth chunk. Defaults to 5 "
            "when unset."
        ),
    )


class RealmLabsGuardrailConfigModel(GuardrailConfigModel[RealmLabsGuardrailConfigModelOptionalParams]):
    """Configuration parameters for the Realm Labs guardrail."""

    model_config = ConfigDict(frozen=True)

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
    additional_provider_specific_params: Mapping[str, object] | None = Field(
        default=None,
        json_schema_extra={"ui_type": "object"},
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
        description=(
            "If False, allow requests when the guardrail returns an error other than an explicit block, including a "
            "request that names no Realm Labs app or names one RealmGuard runs no policy for."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Realm Labs"
