"""Agent Skills (SEP-2640) served from a local folder or a link for OpenAPI-backed MCP servers."""

import asyncio
import base64
import hashlib
import json
import mimetypes
import os
import re
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path
from types import MappingProxyType
from typing import Final
from urllib.parse import quote

import yaml
from mcp.shared.exceptions import MCPError
from mcp.types import (
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    BlobResourceContents,
    PaginatedRequestParams,
    ReadResourceResult,
    RequestParams,
    TextResourceContents,
)
from mcp_types import CacheableResult, PaginatedResult, ResultType
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from litellm._logging import verbose_logger
from litellm.proxy.mcp_server.capabilities import REVISION_SUPPORT, SKILLS, disabled_capabilities
from litellm.proxy.mcp_server.contracts import OperationContext
from litellm.proxy.mcp_server.utils import get_server_prefix

MAX_SKILL_FILES: Final = 512
MAX_SKILL_BYTES: Final = 16 * 1024 * 1024
_MAX_NAME_LENGTH: Final = 64
_MAX_DESCRIPTION_LENGTH: Final = 1024
MANIFEST: Final = "SKILL.md"
_NAME: Final = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_FRONTMATTER: Final = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_FRONTMATTER_FIELDS: Final[TypeAdapter[Mapping[str, JsonValue]]] = TypeAdapter(Mapping[str, JsonValue])


class SkillResource(BaseModel):
    model_config = ConfigDict(frozen=True)

    uri: str
    digest: str
    size: int


class SkillEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    uri: str
    frontmatter: Mapping[str, JsonValue]
    resources: tuple[SkillResource, ...]


class ListSkillsResult(PaginatedResult, CacheableResult):
    model_config = ConfigDict(frozen=True)

    skills: tuple[SkillEntry, ...]
    result_type: ResultType = "complete"


class GetSkillResult(CacheableResult):
    model_config = ConfigDict(frozen=True)

    skill: SkillEntry
    result_type: ResultType = "complete"


class GetSkillRequestParams(RequestParams):
    model_config = ConfigDict(frozen=True)

    uri: str


@dataclass(frozen=True, slots=True)
class LoadedSkill:
    entry: SkillEntry
    files: Mapping[str, bytes]


@dataclass(frozen=True, slots=True)
class _SkillFile:
    path: tuple[str, ...]
    target: Path


@dataclass(frozen=True, slots=True)
class Rejected:
    reason: str


@dataclass(frozen=True, slots=True)
class _ServerSkills:
    uri_prefix: str
    skills: tuple[LoadedSkill, ...]


def _uri(*segments: str) -> str:
    return "skill://" + "/".join(quote(segment, safe="") for segment in segments)


def _walk(
    folder: Path, root: Path, path: tuple[str, ...] = (), parents: tuple[Path, ...] = ()
) -> Iterator[_SkillFile | Rejected]:
    resolved: Final = folder.resolve()
    if not resolved.is_relative_to(root):
        yield Rejected(f"{'/'.join(path) or folder.name!r} links outside skills_path")
        return
    if resolved in parents:
        yield Rejected(f"{'/'.join(path)!r} links back to a folder that contains it")
        return
    for entry in _visible_entries(folder):
        if entry.is_dir():
            yield from _walk(entry, root, (*path, entry.name), (*parents, resolved))
        else:
            yield _checked_file(entry, root, (*path, entry.name))


def _visible_entries(folder: Path) -> tuple[Path, ...]:
    return tuple(sorted(entry for entry in folder.iterdir() if not entry.name.startswith(".")))


def _checked_file(entry: Path, root: Path, path: tuple[str, ...]) -> _SkillFile | Rejected:
    target: Final = entry.resolve()
    if not target.is_relative_to(root):
        return Rejected(f"{'/'.join(path)!r} links outside skills_path")
    if not target.is_file():
        return Rejected(f"{'/'.join(path)!r} is not a regular file")
    return _SkillFile(path, target)


def _parse_frontmatter(manifest: bytes, folder_name: str) -> Mapping[str, JsonValue] | Rejected:
    header: Final = _FRONTMATTER.match(manifest.decode("utf-8"))
    if header is None:
        return Rejected(f"{MANIFEST} does not start with YAML frontmatter")
    frontmatter: Final = _FRONTMATTER_FIELDS.validate_python(yaml.safe_load(header.group(1)))
    json.dumps(frontmatter, allow_nan=False, ensure_ascii=False).encode("utf-8")
    name: Final = frontmatter.get("name")
    if not isinstance(name, str) or len(name) > _MAX_NAME_LENGTH or _NAME.fullmatch(name) is None:
        return Rejected("name must be lowercase letters, digits, and single hyphens, at most 64 characters")
    if name != folder_name:
        return Rejected(f"name {name!r} does not match the folder name")
    description: Final = frontmatter.get("description")
    if not isinstance(description, str) or not description.strip() or len(description) > _MAX_DESCRIPTION_LENGTH:
        return Rejected("description must be a non-empty string of at most 1024 characters")
    return frontmatter


def build_skill(name: str, files: Mapping[tuple[str, ...], bytes], server_prefix: str) -> LoadedSkill | Rejected:
    """One skill from its files, keyed by their path inside the skill folder ``name``."""
    contents: Final = MappingProxyType({_uri(server_prefix, name, *path): content for path, content in files.items()})
    manifest_uri: Final = _uri(server_prefix, name, MANIFEST)
    manifest: Final = contents.get(manifest_uri)
    if manifest is None:
        return Rejected(f"{MANIFEST} is not a file")
    frontmatter: Final = _parse_frontmatter(manifest, name)
    if isinstance(frontmatter, Rejected):
        return frontmatter
    return LoadedSkill(
        entry=SkillEntry(
            uri=manifest_uri,
            frontmatter=frontmatter,
            resources=tuple(
                SkillResource(uri=uri, digest=f"sha256:{hashlib.sha256(content).hexdigest()}", size=len(content))
                for uri, content in contents.items()
            ),
        ),
        files=contents,
    )


def over_limits(sizes: Collection[int]) -> Rejected | None:
    if len(sizes) > MAX_SKILL_FILES:
        return Rejected(f"more than {MAX_SKILL_FILES} files")
    if sum(sizes) > MAX_SKILL_BYTES:
        return Rejected(f"more than {MAX_SKILL_BYTES} bytes in total")
    return None


def _load_skill(folder: Path, root: Path, server_prefix: str) -> LoadedSkill | Rejected:
    found: Final = tuple(islice(_walk(folder, root), MAX_SKILL_FILES + 1))
    rejected: Final = next((item for item in found if isinstance(item, Rejected)), None)
    if rejected is not None:
        return rejected
    files: Final = tuple(item for item in found if isinstance(item, _SkillFile))
    too_large: Final = over_limits(tuple(file.target.stat().st_size for file in files))
    if too_large is not None:
        return too_large
    return build_skill(folder.name, {file.path: file.target.read_bytes() for file in files}, server_prefix)


def _try_load_skill(folder: Path, root: Path, server_prefix: str) -> LoadedSkill | None:
    try:
        if not folder.is_dir() or not os.path.lexists(folder / MANIFEST):
            return None
        loaded: Final = _load_skill(folder, root, server_prefix)
    except (OSError, ValueError, RecursionError, yaml.YAMLError) as error:
        warn_skipped(server_prefix, folder.name, f"{type(error).__name__}: {error}")
        return None
    if isinstance(loaded, Rejected):
        warn_skipped(server_prefix, folder.name, loaded.reason)
        return None
    return loaded


def warn_skipped(server_prefix: str, folder_name: str, reason: str) -> None:
    verbose_logger.warning("MCP server %s: skipping skill folder %r: %s", server_prefix, folder_name, reason)


def load_skills(folder: Path, server_prefix: str) -> tuple[LoadedSkill, ...]:
    """Read every skill under ``folder`` into memory. Raises ``OSError`` when the folder cannot be listed."""
    root: Final = folder.resolve()
    candidates: Final = (_try_load_skill(entry, root, server_prefix) for entry in _visible_entries(root))
    return tuple(skill for skill in candidates if skill is not None)


async def _visible_skills(context: OperationContext) -> tuple[_ServerSkills, ...]:
    from litellm.proxy.mcp_server import operations

    auth, _token, mcp_servers, _server_headers, _oauth_headers, _headers, client_ip = context.legacy_auth()
    servers: Final = await operations._get_allowed_mcp_servers(  # pyright: ignore[reportPrivateUsage]  # same admission as tools
        user_api_key_auth=auth, mcp_servers=mcp_servers, client_ip=client_ip
    )
    loaded: Final = await asyncio.gather(
        *(operations.global_mcp_server_manager.skills_for_server(server) for server in servers)
    )
    available: Final = (
        _ServerSkills(uri_prefix=f"{_uri(get_server_prefix(server))}/", skills=skills)
        for server, skills in zip(servers, loaded, strict=True)
    )
    return tuple(server_skills for server_skills in available if server_skills.skills)


def _skills_of(visible: tuple[_ServerSkills, ...]) -> Iterator[LoadedSkill]:
    return chain.from_iterable(server_skills.skills for server_skills in visible)


def _skills_supported(context: OperationContext) -> bool:
    support: Final = REVISION_SUPPORT.get(context.protocol_version or "")
    return (
        support is not None
        and SKILLS in support.extensions
        and not context.mcp_proxy_mode
        and "resources" not in disabled_capabilities()
    )


def _require_skills_support(context: OperationContext) -> None:
    if not _skills_supported(context):
        raise MCPError(code=METHOD_NOT_FOUND, message="Skills are unavailable on this connection")


async def caller_has_skills(context: OperationContext) -> bool:
    return _skills_supported(context) and bool(await _visible_skills(context))


async def list_skills(context: OperationContext, params: PaginatedRequestParams) -> ListSkillsResult:
    _require_skills_support(context)
    if params.cursor:
        raise MCPError(code=INVALID_PARAMS, message="Invalid cursor")
    visible: Final = await _visible_skills(context)
    return ListSkillsResult(
        skills=tuple(skill.entry for skill in _skills_of(visible)),
        cache_scope="private",
    )


async def get_skill(context: OperationContext, params: GetSkillRequestParams) -> GetSkillResult:
    _require_skills_support(context)
    visible: Final = await _visible_skills(context)
    entry: Final = next((skill.entry for skill in _skills_of(visible) if skill.entry.uri == params.uri), None)
    if entry is None:
        raise MCPError(code=INVALID_PARAMS, message="Unknown skill")
    return GetSkillResult(skill=entry, cache_scope="private")


def _mime_type(uri: str) -> str | None:
    return "text/markdown" if uri.lower().endswith(".md") else mimetypes.guess_type(uri)[0]


def _resource_contents(uri: str, content: bytes) -> TextResourceContents | BlobResourceContents:
    try:
        return TextResourceContents(uri=uri, mime_type=_mime_type(uri), text=content.decode("utf-8"))
    except UnicodeDecodeError:
        return BlobResourceContents(uri=uri, mime_type=_mime_type(uri), blob=base64.b64encode(content).decode("ascii"))


async def read_skill_file(context: OperationContext, uri: str) -> ReadResourceResult | None:
    """The file behind ``uri``, or None when no visible server with loaded skills owns that URI."""
    if not uri.startswith("skill://"):
        return None
    visible: Final = await _visible_skills(context)
    content: Final = next((skill.files[uri] for skill in _skills_of(visible) if uri in skill.files), None)
    if content is not None:
        return ReadResourceResult(contents=[_resource_contents(uri, content)], cache_scope="private")
    if any(uri.startswith(server_skills.uri_prefix) for server_skills in visible):
        raise MCPError(code=INVALID_PARAMS, message="Unknown skill file")
    return None
