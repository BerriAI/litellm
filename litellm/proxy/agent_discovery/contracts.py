import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator
from typing_extensions import Self

_LABEL: Final = r"^[a-z0-9][a-z0-9-]{0,61}[a-z0-9]$"
_VERTEX_PROJECT_ID: Final = r"[a-z][a-z0-9-]{4,28}[a-z0-9]"
Label: TypeAlias = Annotated[str, Field(pattern=_LABEL)]
Project: TypeAlias = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")]
Name: TypeAlias = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,62}$")]
Provider: TypeAlias = Literal["aws_agentcore", "azure_foundry", "vertex_ai"]


class ScopeMismatch(ValueError):
    pass


class Source(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    provider: Provider
    region: Label | None = None
    project: Project | None = None
    account: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9-]{0,61}[A-Za-z0-9]$")
    project_number: str | None = Field(default=None, pattern=r"^[1-9][0-9]{0,19}$")
    identity_ref: Name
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
            and not re.fullmatch(_VERTEX_PROJECT_ID, self.project or "")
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


class AgentCoreRuntime(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    # Every listed ID also has to fit the stricter 48-character ARN stem.
    agentRuntimeId: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,47}-[a-zA-Z0-9]{10}$")
    agentRuntimeVersion: str = Field(pattern=r"^[1-9][0-9]{0,4}$")
    agentRuntimeName: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,47}$")
    agentRuntimeArn: str

    def check_scope(self, source: Source) -> None:
        if source.provider != "aws_agentcore" or self.agentRuntimeArn != source.runtime_prefix + self.agentRuntimeId:
            raise ScopeMismatch


_FIELDS: Final = {
    "aws_agentcore": (
        "agentRuntimes",
        "agentRuntimeArn",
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


def _agent(source: Source, item: Mapping[str, object]) -> Agent:
    provider: Final = source.provider
    if "error" in item:
        raise ValueError("provider error in agent row")
    _, identifier, label, version, _ = _FIELDS[provider]
    if identifier not in item:
        raise ValueError("missing agent identity")
    identity: Final = item[identifier]
    if not isinstance(identity, str) or not identity.strip() or identity != identity.strip():
        raise ValueError("invalid provider id")
    name: Final = item.get("name")
    valid_name: Final = isinstance(name, str) and bool(name.strip()) and name == name.strip()
    if provider == "azure_foundry" and not valid_name:
        raise ValueError("missing Foundry name")
    if provider == "aws_agentcore":
        AgentCoreRuntime.model_validate(item).check_scope(source)
    return Agent.model_validate(
        {
            "external_id": f"{source.scope}/{item[label]}" if provider == "azure_foundry" else identity,
            "name": item[label] if item.get(label) is not None else item[identifier],
            "version": _foundry_version(item) if provider == "azure_foundry" else item.get(version),
        }
    )


def _continuation(provider: Provider, body: Mapping[str, object]) -> object:
    token: Final = body.get(_FIELDS[provider][4])
    if provider == "azure_foundry":
        more: Final = body.get("has_more")
        if token is not None and not isinstance(token, str):
            raise ValueError("invalid continuation")
        if not isinstance(more, bool) or (more and not token):
            raise ValueError("missing pagination data")
        return token if more else None
    return None if provider == "vertex_ai" and token == "" else token


def unique_fields(pairs: Sequence[tuple[str, object]]) -> Mapping[str, object]:
    result: Final = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field in discovery response")
    return result


def check_vertex_project(source: Source, project: Mapping[str, object]) -> None:
    if source.provider != "vertex_ai" or "error" in project:
        raise ScopeMismatch
    project_id: Final = project.get("projectId")
    if project.get("name") != f"projects/{source.project_number}" or not isinstance(project_id, str):
        raise ScopeMismatch
    if not re.fullmatch(_VERTEX_PROJECT_ID, project_id) or source.project not in (project_id, source.project_number):
        raise ScopeMismatch


def _check_vertex_name(source: Source, name: str) -> None:
    match: Final = re.fullmatch(r"projects/([^/]+)/locations/([^/]+)/reasoningEngines/([0-9]+)", name)
    if not match or match[2] != source.region:
        raise ScopeMismatch
    if match[1] != source.project_number:
        raise ScopeMismatch


class FoundryObjects:
    """Check opaque pagination IDs separately from named agent identities."""

    def __init__(self) -> None:
        self._seen = set[bytes]()

    def check(self, entries: tuple[Mapping[str, object], ...], continuation: object) -> None:
        if continuation and (not entries or entries[-1].get("id") != continuation):
            raise ValueError("incorrect last object")
        page_ids: Final = set[bytes]()
        for item in entries:
            identity = item.get("id")
            if not isinstance(identity, str) or identity.startswith("asst_") or item.get("object") == "assistant":
                raise ValueError("invalid provider id")
            digest = hashlib.sha256(identity.encode()).digest()
            if digest in self._seen or digest in page_ids:
                raise ValueError("duplicate agent object")
            page_ids.add(digest)
        self._seen.update(page_ids)


def parse(source: Source, cursor: str | None, body: object, objects: FoundryObjects | None = None) -> Page:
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
    agents: Final = tuple(_agent(source, item) for item in entries)
    page: Final = Page.model_validate({"agents": agents, "cursor": continuation})
    if source.provider == "azure_foundry":
        (objects or FoundryObjects()).check(entries, continuation)
    if source.provider == "vertex_ai":
        for agent in page.agents:
            _check_vertex_name(source, agent.external_id)
        if len({agent.external_id.split("/")[1] for agent in page.agents}) > 1:
            raise ValueError("mixed Vertex projects")
    return page
