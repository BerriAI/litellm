from collections.abc import Sequence

from pydantic import ConfigDict, Field

from litellm.types.llms.base import LiteLLMBaseModel

from .base import GuardrailConfigModel


class NetziloAIDRGuardrailConfigModelOptionalParams(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    assert_team_as_group: bool | None = Field(
        default=None,
        description="Send the caller's LiteLLM team as a Netzilo group assertion, so a Netzilo filter that "
        "targets that group applies to the call. The Netzilo gateway only honors it when it was started with "
        "--ai-litellm-teams. Defaults to True when unset.",
    )
    groups: Sequence[str] | None = Field(
        default=None,
        description="Netzilo group names asserted for every call this guardrail checks, on top of the caller's "
        "own groups and their team. Use it when LiteLLM holds no identity that maps to a Netzilo user.",
    )
    detect_only: bool | None = Field(
        default=None,
        description="Report every verdict to Netzilo but never block or rewrite the call. Use it to measure what "
        "a policy would do before enforcing it. Defaults to False when unset.",
    )


class NetziloAIDRGuardrailConfigModel(GuardrailConfigModel[NetziloAIDRGuardrailConfigModelOptionalParams]):
    api_key: str | None = Field(
        default=None,
        description="A Netzilo access token for the service user the gateway serves this door to. Reads from "
        "the NETZILO_AIDR_TOKEN env var if None.",
    )
    api_base: str | None = Field(
        default=None,
        description="The Netzilo AI gateway base URL, for example https://gateway.example.com. Reads from the "
        "NETZILO_AIDR_BASE_URL env var if None.",
    )
    fail_on_error: bool | None = Field(
        default=True,
        description="When False, errors calling Netzilo AIDR (connection failures, timeouts, 4xx/5xx responses, "
        "malformed reply bodies) fail open and the call proceeds unchanged. A blocked verdict delivered on a "
        "success response still blocks.",
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Netzilo AIDR Guardrail"
