import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .contracts import VERTEX_ENGINE_ID, VERTEX_PROJECT_ID, Agent, DiscoverySource, Page, Provider, ScopeMismatch


class AgentCoreRuntime(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    # Every listed ID also has to fit the stricter 48-character ARN stem.
    agentRuntimeId: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,47}-[a-zA-Z0-9]{10}$")
    agentRuntimeVersion: str = Field(pattern=r"^[1-9][0-9]{0,4}$")
    agentRuntimeName: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,47}$")
    agentRuntimeArn: str

    def check_scope(self, source: DiscoverySource) -> None:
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


def _agent(source: DiscoverySource, item: Mapping[str, object]) -> Agent:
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
    malformed: Final = isinstance(token, str) and (len(token) > 2048 or any(c.isspace() for c in token))
    if provider == "aws_agentcore" and malformed:
        raise ValueError("invalid continuation")
    return None if provider == "vertex_ai" and token == "" else token


def unique_fields(pairs: Sequence[tuple[str, object]]) -> Mapping[str, object]:
    result: Final = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field in discovery response")
    return result


def check_vertex_project(source: DiscoverySource, project: Mapping[str, object]) -> None:
    if source.provider != "vertex_ai" or "error" in project:
        raise ScopeMismatch
    project_id: Final = project.get("projectId")
    if project.get("name") != f"projects/{source.project_number}" or not isinstance(project_id, str):
        raise ScopeMismatch
    if not re.fullmatch(VERTEX_PROJECT_ID, project_id) or source.project not in (project_id, source.project_number):
        raise ScopeMismatch


def _check_vertex_name(source: DiscoverySource, name: str) -> None:
    match: Final = re.fullmatch(rf"projects/([^/]+)/locations/([^/]+)/reasoningEngines/({VERTEX_ENGINE_ID})", name)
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


def parse(source: DiscoverySource, cursor: str | None, body: object, objects: FoundryObjects | None = None) -> Page:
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
    return page
