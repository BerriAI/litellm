import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator
from typing_extensions import Self

_LABEL: Final = r"^[a-z0-9][a-z0-9-]{0,61}[a-z0-9]$"
Label: TypeAlias = Annotated[str, Field(pattern=_LABEL)]
Project: TypeAlias = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}$")]
Name: TypeAlias = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,62}$")]
Provider: TypeAlias = Literal["aws_agentcore", "azure_foundry", "vertex_ai"]


class Source(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    provider: Provider
    region: Label | None = None
    project: Project | None = None
    account: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9-]{0,61}[A-Za-z0-9]$")
    role_arn: str | None = Field(
        default=None,
        pattern=r"^arn:aws(-cn|-us-gov)?:iam::[0-9]{12}:role/(?:[!-~]{1,510}/)?[A-Za-z0-9+=,.@_-]{1,64}$",
    )
    enabled: bool = True
    interval_seconds: int = Field(default=3600, ge=60, le=604800)

    @field_validator("account")
    @classmethod
    def canonical_subdomain(cls, value: str | None) -> str | None:
        return value.lower() if value else value

    @model_validator(mode="after")
    def valid_scope(self) -> Self:
        required: Final = {
            "aws_agentcore": {"region"},
            "vertex_ai": {"region", "project"},
            "azure_foundry": {"account", "project"},
        }
        supplied: Final = {field for field in ("region", "account", "project") if getattr(self, field) is not None}
        if supplied != required[self.provider] or (self.role_arn and self.provider != "aws_agentcore"):
            raise ValueError("invalid provider scope")
        if self.role_arn and self.region:
            partition: Final = (
                "aws-cn"
                if self.region.startswith("cn-")
                else "aws-us-gov"
                if self.region.startswith("us-gov-")
                else "aws"
            )
            if not self.role_arn.startswith(f"arn:{partition}:"):
                raise ValueError("role partition must match region")
        if self.provider == "vertex_ai" and not re.fullmatch(_LABEL, self.project or ""):
            raise ValueError("invalid Vertex project")
        return self

    def scope(self) -> Mapping[str, object]:
        return self.model_dump(exclude={"enabled", "interval_seconds"})


class Agent(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    external_id: str = Field(min_length=1, max_length=512, pattern=r"^[^\x00]*$")
    name: str = Field(min_length=1, max_length=512, pattern=r"^[^\x00]*$")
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
    cursor: str | None = Field(default=None, min_length=1, max_length=8192, pattern=r"^[^\x00]*$")

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        if self.cursor is not None and not self.cursor.strip():
            raise ValueError("blank continuation")
        if len({agent.external_id for agent in self.agents}) != len(self.agents):
            raise ValueError("duplicate agent id")
        return self


_FIELDS: Final = {
    "aws_agentcore": (
        "agentRuntimes",
        "agentRuntimeId",
        "agentRuntimeName",
        "agentRuntimeVersion",
        "nextToken",
    ),
    "azure_foundry": ("data", "id", "name", "version", "last_id"),
    "vertex_ai": (
        "reasoningEngines",
        "name",
        "displayName",
        "version",
        "nextPageToken",
    ),
}


class _Latest(BaseModel):
    model_config = ConfigDict(frozen=True)
    version: str | None = None


class _Versions(BaseModel):
    model_config = ConfigDict(frozen=True)
    latest: _Latest = Field(default_factory=_Latest)


def _foundry_version(item: Mapping[str, object]) -> str | None:
    return _Versions.model_validate(item.get("versions", {})).latest.version


_BODY: Final = TypeAdapter(Mapping[str, object])
_ROWS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def _agent(provider: Provider, item: Mapping[str, object]) -> Agent:
    if "error" in item:
        raise ValueError("provider error in agent row")
    _, identifier, label, version, _ = _FIELDS[provider]
    if identifier not in item:
        raise ValueError("missing agent identity")
    return Agent.model_validate(
        {
            "external_id": item[identifier],
            "name": item[label] if item.get(label) is not None else item[identifier],
            "version": _foundry_version(item) if provider == "azure_foundry" else item.get(version),
        }
    )


def _continuation(provider: Provider, body: Mapping[str, object]) -> object:
    token: Final = body.get(_FIELDS[provider][4])
    if provider == "azure_foundry":
        more: Final = body.get("has_more")
        if not isinstance(more, bool) or (more and not token):
            raise ValueError("missing pagination data")
        return token if more else None
    return None if provider == "vertex_ai" and token == "" else token


def unique_fields(pairs: Sequence[tuple[str, object]]) -> Mapping[str, object]:
    result: Final = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field in discovery response")
    return result


def _check_vertex_name(source: Source, name: str) -> None:
    match: Final = re.fullmatch(r"projects/([^/]+)/locations/([^/]+)/reasoningEngines/([0-9]+)", name)
    if not match or match[2] != source.region:
        raise ValueError("invalid Vertex resource or region")
    # A project ID can be returned as its numeric project number.
    number: Final = match[1].isascii() and match[1].isdigit()
    if match[1] != source.project and (not number or str(source.project).isdigit()):
        raise ValueError("unexpected Vertex project")


def parse(source: Source, cursor: str | None, body: object) -> Page:
    listing: Final = _BODY.validate_python(body, strict=True)
    rows, _, _, _, token = _FIELDS[source.provider]
    # Vertex uses ProtoJSON, which omits empty repeated fields.
    omitted: Final = source.provider == "vertex_ai" and listing.keys() <= {token}
    raw: Final[object] = [] if omitted else listing.get(rows)
    if not isinstance(raw, list) or "error" in listing:
        raise ValueError(f"invalid listing for {rows}")
    entries: Final = _ROWS.validate_python(raw)
    if len(entries) > 100:
        raise ValueError("invalid listing")
    continuation: Final = _continuation(source.provider, listing)
    if continuation is not None and continuation == cursor:
        raise ValueError("repeated continuation")
    agents: Final = tuple(_agent(source.provider, item) for item in entries)
    page: Final = Page.model_validate({"agents": agents, "cursor": continuation})
    if source.provider == "vertex_ai":
        for agent in page.agents:
            _check_vertex_name(source, agent.external_id)
        if len({agent.external_id.split("/")[1] for agent in page.agents}) > 1:
            raise ValueError("mixed Vertex projects")
    return page
