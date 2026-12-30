import re
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing_extensions import Self

_LABEL: Final = r"^[a-z0-9][a-z0-9-]{0,61}[a-z0-9]$"


VERTEX_PROJECT_ID: Final = r"[a-z][a-z0-9-]{4,28}[a-z0-9]"


VERTEX_ENGINE_ID: Final = r"[a-z0-9][a-z0-9-]{0,62}"


Label: TypeAlias = Annotated[str, Field(pattern=_LABEL)]


Project: TypeAlias = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")]


# Whatever LiteLLM accepts as a credential name, except a blank one or a NUL.
CredentialName: TypeAlias = Annotated[str, Field(pattern=r"^[^\x00]*[^\s\x00][^\x00]*$")]


Provider: TypeAlias = Literal["aws_agentcore", "azure_foundry", "vertex_ai"]


Failure: TypeAlias = Literal[
    "denied", "throttled", "timeout", "invalid", "scope", "limit", "crash", "internal", "transient"
]


UNKNOWN_WAIT: Final = 60


MAX_WAIT: Final = 24 * 60 * 60


class ScopeMismatch(ValueError):
    pass


class Failed(BaseModel):
    """Why a scan ended without an inventory, and how many seconds its cloud account must rest."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    failure: Failure
    wait: int = Field(default=UNKNOWN_WAIT, ge=0, le=MAX_WAIT)


class DiscoverySource(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    provider: Provider
    region: Label | None = None
    project: Project | None = None
    account: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9-]{0,61}[A-Za-z0-9]$")
    project_number: str | None = Field(default=None, pattern=r"^[1-9][0-9]{0,19}$")
    credential_name: CredentialName
    name: str = Field(min_length=1, max_length=128, pattern=r"^[^\x00]*[^\s\x00][^\x00]*$")
    interval_seconds: int = Field(default=300, ge=60, le=604800)

    @field_validator("account")
    @classmethod
    def canonical_subdomain(cls, value: str | None) -> str | None:
        return value.lower() if value else value

    @model_validator(mode="after")
    def valid_scope(self) -> Self:
        required: Final = {
            "aws_agentcore": {"region", "account"},
            "vertex_ai": {"region", "project", "project_number"},
            "azure_foundry": {"account", "project"},
        }
        supplied: Final = {
            field for field in ("region", "account", "project", "project_number") if getattr(self, field) is not None
        }
        if supplied != required[self.provider]:
            raise ValueError("invalid provider scope")
        if self.provider == "azure_foundry" and len(self.project or "") < 2:
            raise ValueError("invalid Foundry project")
        if self.provider == "aws_agentcore" and not re.fullmatch(r"[0-9]{12}", self.account or ""):
            raise ValueError("expected AWS account number")
        if (
            self.provider == "vertex_ai"
            and self.project != self.project_number
            and not re.fullmatch(VERTEX_PROJECT_ID, self.project or "")
        ):
            raise ValueError("invalid Vertex project")
        return self

    @property
    def quota(self) -> str:
        if self.provider == "azure_foundry":
            return f"{self.provider}/{self.account}/{self.project}".lower()
        return f"{self.provider}/{self.project_number or self.account}"

    @property
    def scope(self) -> str:
        if self.provider == "azure_foundry":
            return f"{self.provider}/{self.account}/{self.project}"
        return f"{self.quota}/{self.region}"

    @property
    def runtime_prefix(self) -> str:
        region: Final = self.region or ""
        partition: Final = (
            "aws-cn" if region.startswith("cn-") else "aws-us-gov" if region.startswith("us-gov-") else "aws"
        )
        return f"arn:{partition}:bedrock-agentcore:{region}:{self.account}:runtime/"


class Agent(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    external_id: str = Field(min_length=1, max_length=512, pattern=r"^[^\x00]*$")
    name: str = Field(min_length=1, max_length=512, pattern=r"^[^\x00]*[^\s\x00][^\x00]*$")
    version: str | None = Field(default=None, max_length=256, pattern=r"^[^\x00]*$")

    @field_validator("external_id", "version")
    @classmethod
    def valid_identity(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or value.strip() != value):
            raise ValueError("invalid provider identity")
        return value


class Page(BaseModel):
    model_config = ConfigDict(frozen=True)

    agents: tuple[Agent, ...] = Field(max_length=100)
    cursor: str | None = Field(default=None, strict=True, min_length=1, max_length=8192, pattern=r"^[^\x00]*$")

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        if self.cursor is not None and not self.cursor.strip():
            raise ValueError("blank continuation")
        if len({agent.external_id for agent in self.agents}) != len(self.agents):
            raise ValueError("duplicate agent id")
        return self
