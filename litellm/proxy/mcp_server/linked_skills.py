"""Agent Skills an OpenAPI-backed MCP server reads from its ``skills_url``, a GitHub folder or zip link."""

import asyncio
import io
import re
import stat
import time
import zipfile
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias
from urllib.parse import quote, unquote, urlsplit

import httpx
import yaml

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.url_utils import async_safe_get
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.proxy.discovery_endpoints.agent_skills_archive import SKILL_ARCHIVE_ERRORS, read_skill_archive_entry
from litellm.proxy.mcp_server.oauth_utils import redact_mcp_resource_url
from litellm.proxy.mcp_server.skills import MANIFEST, LoadedSkill, Rejected, build_skill, over_limits, warn_skipped
from litellm.types.llms.custom_http import httpxSpecialProvider

REFRESH_SECONDS: Final = 300.0
RETRY_SECONDS: Final = 60.0
MAX_DOWNLOAD_BYTES: Final = 32 * 1024 * 1024
MAX_LINKED_BYTES: Final = 64 * 1024 * 1024
_Files: TypeAlias = Mapping[tuple[str, ...], zipfile.ZipInfo]
_FETCH_TIMEOUT_SECONDS: Final = 20.0
_GITHUB_PATH: Final = re.compile(
    r"/(?P<owner>[^/]+)/(?P<repo>[^/]+?)(?:\.git)?(?:/(?:tree|blob)/(?P<ref>[^/]+)(?P<folder>/.*)?)?/?"
)


@dataclass(frozen=True, slots=True)
class SkillSource:
    """Where to download the zip, and for a repository the folder to read inside its single top-level folder."""

    archive_url: str
    repo_folder: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class _Loaded:
    link: str
    server_prefix: str
    skills: tuple[LoadedSkill, ...]
    fresh_until: float


def skill_source(link: str) -> SkillSource:
    parsed: Final = urlsplit(link)
    github: Final = _GITHUB_PATH.fullmatch(parsed.path) if parsed.hostname in ("github.com", "www.github.com") else None
    if github is None:
        return SkillSource(link)
    folder: Final = tuple(unquote(part) for part in (github["folder"] or "").split("/") if part)
    ref: Final = quote(unquote(github["ref"] or "HEAD"), safe="")
    return SkillSource(
        f"https://codeload.github.com/{github['owner']}/{github['repo']}/zip/{ref}",
        folder[:-1] if folder[-1:] == (MANIFEST,) else folder,
    )


async def download_archive(url: str) -> bytes:
    response: Final = await async_safe_get(
        get_async_httpx_client(llm_provider=httpxSpecialProvider.MCP), url, max_response_bytes=MAX_DOWNLOAD_BYTES
    )
    response.raise_for_status()
    return response.content


def _path_in(repo_folder: tuple[str, ...] | None, info: zipfile.ZipInfo) -> tuple[str, ...] | None:
    """Where the file sits in the zip or repository, or None when it is not part of what the link names."""
    parts: Final = tuple(info.filename.split("/"))
    path: Final = parts if repo_folder is None else parts[1:]
    if info.is_dir() or any(part in ("", "__MACOSX") or part.startswith(".") for part in path):
        return None
    return path if not repo_folder or path[: len(repo_folder)] == repo_folder else None


def _skill_folders(files: _Files) -> tuple[tuple[str, ...], ...]:
    """Every folder with a SKILL.md, apart from those inside another skill."""
    folders: Final = frozenset(path[:-1] for path in files if path[-1] == MANIFEST)
    return tuple(
        sorted(folder for folder in folders if not any(folder[:depth] in folders for depth in range(len(folder))))
    )


def _is_link(info: zipfile.ZipInfo) -> bool:
    return info.create_system == 3 and stat.S_ISLNK(info.external_attr >> 16)


def _read_skill(archive: zipfile.ZipFile, name: str, files: _Files, server_prefix: str) -> LoadedSkill | Rejected:
    link: Final = next((path for path, info in files.items() if _is_link(info)), None)
    if link is not None:
        return Rejected(f"{'/'.join(link)!r} is a link")
    too_large: Final = over_limits(tuple(info.file_size for info in files.values()))
    if too_large is not None:
        return too_large
    try:
        contents: Final = {path: read_skill_archive_entry(archive, info) for path, info in files.items()}
        return build_skill(name, contents, server_prefix)
    except (*SKILL_ARCHIVE_ERRORS, ValueError, RecursionError, yaml.YAMLError) as error:
        return Rejected(f"{type(error).__name__}: {error}")


def _inside(folder: tuple[str, ...], files: _Files) -> _Files:
    return {path[len(folder) :]: info for path, info in files.items() if path[: len(folder)] == folder}


def read_linked_skills(content: bytes, source: SkillSource, server_prefix: str) -> tuple[LoadedSkill, ...]:
    """Every valid skill in the zip. Raises when ``content`` is not a zip, holds no skill, or is too large."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        files: Final = {
            path: info for info in archive.infolist() if (path := _path_in(source.repo_folder, info)) is not None
        }
        members: Final = {folder: _inside(folder, files) for folder in _skill_folders(files)}
        if not members:
            raise ValueError(f"no {MANIFEST} found")
        if sum(info.file_size for info in chain.from_iterable(skill.values() for skill in members.values())) > (
            MAX_LINKED_BYTES
        ):
            raise ValueError(f"the skills are more than {MAX_LINKED_BYTES} bytes in total")
        by_name: Final = {(folder[-1] if folder else ""): folder for folder in reversed(members)}
        for folder in members.keys() - by_name.values():
            warn_skipped(server_prefix, "/".join(folder), "another skill has the same name")
        skills: Final = tuple(
            _try_read_skill(archive, name, members[folder], server_prefix) for name, folder in sorted(by_name.items())
        )
    return tuple(skill for skill in skills if skill is not None)


def _try_read_skill(archive: zipfile.ZipFile, name: str, files: _Files, server_prefix: str) -> LoadedSkill | None:
    loaded: Final = _read_skill(archive, name, files, server_prefix)
    if isinstance(loaded, Rejected):
        warn_skipped(server_prefix, name, loaded.reason)
        return None
    return loaded


def _failure(error: Exception) -> str:
    """What went wrong, without the link, which can carry a token."""
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    return str(error) if isinstance(error, ValueError) else type(error).__name__


class LinkedSkills:
    """Skills by server, downloaded on first use and refreshed in the background while the old copy is served."""

    def __init__(
        self,
        download: Callable[[str], Awaitable[bytes]] = download_archive,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._download: Final = download
        self._clock: Final = clock
        self._loaded: Mapping[str, _Loaded] = MappingProxyType({})
        self._refreshes: Mapping[tuple[str, str, str], asyncio.Task[tuple[LoadedSkill, ...]]] = MappingProxyType({})

    async def get(self, server_id: str, link: str, server_prefix: str) -> tuple[LoadedSkill, ...]:
        loaded: Final = self._current(server_id, link, server_prefix)
        if loaded is not None and loaded.fresh_until > self._clock():
            return loaded.skills
        refresh: Final = self._refresh_once(server_id, link, server_prefix)
        return loaded.skills if loaded is not None else await asyncio.shield(refresh)

    def _current(self, server_id: str, link: str, server_prefix: str) -> _Loaded | None:
        loaded: Final = self._loaded.get(server_id)
        return loaded if loaded and (loaded.link, loaded.server_prefix) == (link, server_prefix) else None

    def _refresh_once(self, server_id: str, link: str, server_prefix: str) -> asyncio.Task[tuple[LoadedSkill, ...]]:
        key: Final = (server_id, link, server_prefix)
        running: Final = self._refreshes.get(key)
        if running is not None:
            return running
        started: Final = asyncio.create_task(self._refresh(server_id, link, server_prefix))
        self._refreshes = MappingProxyType({**self._refreshes, key: started})
        started.add_done_callback(lambda _: self._forget(key))
        return started

    def _forget(self, key: tuple[str, str, str]) -> None:
        self._refreshes = MappingProxyType({other: task for other, task in self._refreshes.items() if other != key})

    async def _refresh(self, server_id: str, link: str, server_prefix: str) -> tuple[LoadedSkill, ...]:
        fetched: Final = await self._fetch(link, server_prefix)
        previous: Final = self._current(server_id, link, server_prefix)
        skills: Final = fetched if fetched is not None else previous.skills if previous is not None else ()
        fresh_until: Final = self._clock() + (RETRY_SECONDS if fetched is None else REFRESH_SECONDS)
        self._loaded = MappingProxyType({**self._loaded, server_id: _Loaded(link, server_prefix, skills, fresh_until)})
        return skills

    async def _fetch(self, link: str, server_prefix: str) -> tuple[LoadedSkill, ...] | None:
        source: Final = skill_source(link)
        try:
            content: Final = await asyncio.wait_for(self._download(source.archive_url), _FETCH_TIMEOUT_SECONDS)
            return await asyncio.to_thread(read_linked_skills, content, source, server_prefix)
        except Exception as error:  # noqa: BLE001  # a bad link must not break the server's tools
            verbose_logger.warning(
                "MCP server %s: could not load skills from skills_url on %s: %s",
                server_prefix,
                redact_mcp_resource_url(link),
                _failure(error),
            )
            return None
