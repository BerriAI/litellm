import re
from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Final, Literal, TypeAlias
from uuid import UUID

from pydantic import BeforeValidator, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from litellm.types.llms.base import LiteLLMBaseModel

AgentExecutionMode: TypeAlias = Literal["autonomous", "delegated", "both"]


class EntraIdentityConfig(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Literal["microsoft_entra"]
    tenant_id: str
    client_id: str
    service_principal_id: str | None = None
    required_roles: tuple[str, ...] = ()
    required_scopes: tuple[str, ...] = Field(
        default=("user_impersonation",),
        description="Required delegated scopes. An empty list accepts any nonempty scope granted for this gateway.",
    )

    @field_validator("tenant_id", "client_id", "service_principal_id")
    @classmethod
    def normalize_identifier(cls, value: str | None) -> str | None:
        return str(UUID(value)) if value is not None else None

    @property
    def issuer(self) -> str:
        return f"https://login.microsoftonline.com/{self.tenant_id}/v2.0"


OKTA_CUSTOM_ISSUER_PATTERN: Final = r"^https://[^\s/?#]+/oauth2/[^\s/?#]+$"
OKTA_ISSUER_PATTERN: Final = r"^https://[^\s/?#]+(/oauth2/[^\s/?#]+)?$"


def is_okta_custom_issuer(issuer: str) -> bool:
    return re.fullmatch(OKTA_CUSTOM_ISSUER_PATTERN, issuer) is not None


class OktaIdentityConfig(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Literal["okta"]
    issuer: Annotated[str, Field(pattern=OKTA_ISSUER_PATTERN)]
    client_id: Annotated[str, Field(pattern=r"^\S+$")]
    workload_principal_id: Annotated[str, Field(pattern=r"^wlp\S+$")] | None = None
    required_scopes: tuple[Annotated[str, Field(pattern=r"^[\x21\x23-\x5B\x5D-\x7E]+$")], ...] = ()


def identity_config_model(value: object) -> type[EntraIdentityConfig] | type[OktaIdentityConfig]:
    match value:
        case {"provider": "okta"} | OktaIdentityConfig():
            return OktaIdentityConfig
        case _:
            return EntraIdentityConfig


_RAW_OBJECT: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _strip_null_workload_principal(value: object) -> object:
    try:
        mapping: Final = _RAW_OBJECT.validate_python(value)
    except ValidationError:
        return value
    if mapping.get("workload_principal_id") is not None or "workload_principal_id" not in mapping:
        return mapping
    return {k: v for k, v in mapping.items() if k != "workload_principal_id"}


def _parse_identity(value: object) -> EntraIdentityConfig | OktaIdentityConfig:
    model: Final = identity_config_model(value)
    payload: Final = _strip_null_workload_principal(value) if model is EntraIdentityConfig else value
    return model.model_validate(payload)


AgentIdentityConfig: TypeAlias = Annotated[EntraIdentityConfig | OktaIdentityConfig, BeforeValidator(_parse_identity)]
AGENT_IDENTITY_CONFIG: Final[TypeAdapter[EntraIdentityConfig | OktaIdentityConfig]] = TypeAdapter(AgentIdentityConfig)


class AgentIdentityBinding(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    active: bool = True
    provider: Literal["microsoft_entra", "okta"]
    tenant_id: str
    client_id: str
    service_principal_id: str | None = None
    workload_principal_id: str | None = None
    issuer: str
    required_roles: tuple[str, ...] = ()
    required_scopes: tuple[str, ...] = ("user_impersonation",)
    revision: str
    last_authenticated_at: datetime | None = None


class AgentSubject(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["application", "delegated_subject"]
    oid: str
    mode: Literal["autonomous", "delegated"]


class AgentIdentityFailure(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    code: Literal["identity_denied", "policy_unavailable"] = "identity_denied"
    message: str


class AgentStamp(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    binding_revision: str


NO_PERSON: Final = AgentIdentityFailure(message="The delegated person has no LiteLLM user")


class ManagedAgentContext(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    binding_revision: str | None = None
    mode: Literal["autonomous", "delegated"]
    user_id: str | None = None
    original_user_id: str | None = None
    subject_oid: str | None = None
    actor_chain: tuple[str, ...] = ()


class VerifiedHumanSubject(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    issuer: str
    tenant_id: str
    oid: str
    user_id: str


class MicrosoftInteractiveSubject(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    issuer: str
    tenant_id: str
    oid: str


class ManagedAgentIdentityStatus(LiteLLMBaseModel):
    identity: AgentIdentityBinding | None = None
    identity_managed: bool = False
    enabled: bool = True
    execution_mode: AgentExecutionMode = "autonomous"
    last_authenticated_at: datetime | None = None
