from pydantic import ConfigDict, Field

from .base import GuardrailConfigModel


class MCPJWTSignerGuardrailConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
    model_config = ConfigDict(frozen=True)

    issuer: str | None = Field(
        default=None,
        description="JWT issuer (iss) claim for signed outbound MCP tokens.",
    )
    audience: str | None = Field(
        default=None,
        description="JWT audience (aud) claim for signed outbound MCP tokens.",
    )
    ttl_seconds: int | None = Field(
        default=None,
        ge=1,
        description="Lifetime in seconds for signed outbound MCP JWTs (defaults to MCP_JWT_TTL_SECONDS or 300).",
    )
    access_token_discovery_uri: str | None = Field(
        default=None,
        description="OpenID Connect discovery URL for verifying incoming Bearer tokens before re-signing.",
    )
    token_introspection_endpoint: str | None = Field(
        default=None,
        description="OAuth 2.0 token introspection endpoint for verifying opaque incoming tokens.",
    )
    verify_issuer: str | None = Field(
        default=None,
        description="Expected issuer (iss) claim when verifying incoming Bearer tokens.",
    )
    verify_audience: str | None = Field(
        default=None,
        description="Expected audience (aud) claim when verifying incoming Bearer tokens.",
    )
    debug_headers: bool | None = Field(
        default=False,
        description="When true, emit the x-litellm-mcp-debug header on outbound MCP requests.",
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "MCP JWT Signer"
