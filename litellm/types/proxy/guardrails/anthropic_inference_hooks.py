import base64
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

_SIGNING_SECRET_PREFIX: Final = "whsec_"
_FIPS_MIN_HMAC_KEY_BYTES: Final = 14


def signing_key(secret: str) -> bytes | None:
    try:
        key: Final = base64.b64decode(secret.removeprefix(_SIGNING_SECRET_PREFIX), validate=True)
    except ValueError:
        return None
    return key if len(key) >= _FIPS_MIN_HMAC_KEY_BYTES else None


def _usable_signing_secret(secret: str) -> str:
    if signing_key(secret) is None:
        raise ValueError("must be the whsec_ signing secret Anthropic shows: standard base64 of at least 112 bits")
    return secret


SigningSecret: TypeAlias = Annotated[str, AfterValidator(_usable_signing_secret)]


class AnthropicInferenceHooksSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    signing_secret: SigningSecret = Field(
        repr=False, description="Signing secret Anthropic shows for the Inference hooks endpoint, starting with whsec_"
    )
    previous_signing_secret: SigningSecret | None = Field(
        None,
        repr=False,
        description="Secret that signing_secret replaced, still accepted while requests signed with it arrive",
    )
    guardrails: tuple[str, ...] = Field(
        (),
        description="Names of config guardrails to run on every frame besides the default_on ones, whatever their mode",
    )
    block_on_redaction: bool = Field(
        True, description="Deny a frame a guardrail would redact. When false, allow it unredacted and log the guardrail"
    )
    max_request_size_mb: float = Field(16, gt=0, description="Largest frame to read, in MB. A larger one gets HTTP 413")

    @property
    def signing_secrets(self) -> tuple[str, ...]:
        return tuple(secret for secret in (self.signing_secret, self.previous_signing_secret) if secret is not None)


class InferenceHookVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    action: Literal["allow", "deny"]
    deny_reason: str | None = None
    reference_id: str | None = None
