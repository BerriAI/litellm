import asyncio
import io
import re
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import takewhile
from types import MappingProxyType
from typing import Final
from urllib.parse import quote, unquote, urlsplit

import httpx
from pydantic import SecretStr, TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.url_utils import SSRFError, validate_url
from litellm.proxy.discovery_endpoints.agent_skills_archive import (
    MAX_ARCHIVE_ENTRIES,
    MAX_ARCHIVE_UNPACKED_BYTES,
    MAX_SKILL_MANIFEST_BYTES,
    SKILL_ARCHIVE_ERRORS,
    SkillArchive,
    agent_skill_frontmatter,
    build_agent_skill_archive,
    read_skill_archive_entry,
    safe_skill_archive_entry,
    skill_archive_entries,
)
from litellm.types.proxy.skill_hub import SkillHostKind, SkillImportSource

MAX_IMPORT_BYTES: Final = 10 * 1024 * 1024
MAX_BROWSER_REF_SEGMENTS: Final = 8
_SEGMENT: Final = re.compile(r"[A-Za-z0-9_.-]+")
_HOST: Final = re.compile(r"[A-Za-z0-9.-]+")
_COMMIT_SHA: Final = re.compile(r"[0-9a-fA-F]{7,40}")
_FULL_COMMIT_SHA: Final = re.compile(r"[0-9a-fA-F]{40}")
_ACCESS_TOKEN: Final = re.compile(r"[A-Za-z0-9._~+/=-]{8,4096}")
_PUBLIC_HOSTS: Final = frozenset({"github.com", "gitlab.com", "skills.sh"})
_PUBLIC_FETCH_HOSTS: Final = frozenset({"codeload.github.com", "api.github.com", "gitlab.com"})
_REDIRECTS: Final = frozenset({301, 302, 303, 307, 308})
_USER_AGENT: Final = "litellm-skill-import"
_TOKEN_MESSAGE: Final = "Access token must be one line of 8 to 4096 token characters, with no spaces"
_AUTH_FAILED: Final = (
    "Authentication failed for this repository. Check the access token and that it can read the repository."
)
_NOT_FOUND: Final = "The repository was not found, or the access token cannot read it."
_DOWNLOAD_FAILED: Final = (
    "Unable to download the repository at the requested ref. If it is private, provide a read-only access token."
)
_REDIRECT_FAILED: Final = "The skill source returned an unexpected redirect"
_HOST_BLOCKED: Final = (
    "This host cannot be reached from the proxy. For an internal Git server, add its hostname to "
    "user_url_allowed_hosts in general_settings."
)
_UNREACHABLE: Final = "The skill source could not be reached"
_SELECT_ONE_SKILL: Final = "Select exactly one skill using its name or repository-relative path"


@dataclass(frozen=True, slots=True)
class SkillImportError:
    status: int
    message: str


@dataclass(frozen=True, slots=True)
class DiscoveredSkill:
    archive: SkillArchive
    relative_path: str


@dataclass(frozen=True, slots=True)
class ExtractedSkillRepository:
    commit_sha: str | None
    skills: tuple[DiscoveredSkill, ...]


@dataclass(frozen=True, slots=True)
class GitHubSkillSource:
    owner: str
    repository: str
    ref: str
    skill: str | None
    path: str | None
    host: str = "github.com"
    kind: SkillHostKind = "github"
    project_path: str = ""
    port: int | None = None

    @property
    def netloc(self) -> str:
        return self.host if self.port in (None, 443) else f"{self.host}:{self.port}"

    @property
    def archive_url(self) -> str:
        if self.kind == "gitlab":
            project: Final = quote(self.project_path or f"{self.owner}/{self.repository}", safe="")
            base: Final = f"https://{self.netloc}/api/v4/projects/{project}/repository/archive.zip"
            return base if self.ref == "HEAD" else f"{base}?sha={quote(self.ref, safe='')}"
        if self.host == "github.com":
            return f"https://codeload.github.com/{self.owner}/{self.repository}/zip/{quote(self.ref, safe='')}"
        return (
            f"https://{self.netloc}/api/v3/repos/{quote(self.owner, safe='')}/"
            f"{quote(self.repository, safe='')}/zipball/{quote(self.ref, safe='')}"
        )


@dataclass(frozen=True, slots=True)
class _SkillDownload:
    url: str
    headers: Mapping[str, str]
    follow_redirect: bool


def normalize_access_token(token: SecretStr | str | None) -> str | None | SkillImportError:
    if token is None:
        return None
    value: Final = token.get_secret_value() if isinstance(token, SecretStr) else token
    if _ACCESS_TOKEN.fullmatch(value) is None:
        return SkillImportError(400, _TOKEN_MESSAGE)
    return value


def _valid_ref(ref: str) -> bool:
    if not ref or len(ref) > 255 or any(char.isspace() or ord(char) < 32 or char in "?#\\" for char in ref):
        return False
    return all(part not in {"", ".", ".."} for part in ref.split("/"))


def _valid_segments(parts: tuple[str, ...]) -> bool:
    return all(_SEGMENT.fullmatch(part) is not None and part not in {".", ".."} for part in parts)


def _valid_host(host: str) -> bool:
    if not host or _HOST.fullmatch(host) is None:
        return False
    labels: Final = host.split(".")
    return not any(label == "" or label.startswith("-") or label.endswith("-") for label in labels)


def _is_gitlab_browser(parts: tuple[str, ...]) -> bool:
    separator: Final = parts.index("-") if "-" in parts else -1
    return separator >= 2 and separator + 1 < len(parts) and parts[separator + 1] in ("tree", "blob")


def _browser_sources(
    owner: str,
    repository: str,
    kind: str,
    rest: tuple[str, ...],
    ref: str,
    skill: str | None,
    path: str | None,
    host: str,
    source_kind: SkillHostKind,
    project_path: str,
    port: int | None,
) -> tuple[GitHubSkillSource, ...] | SkillImportError:
    if len(rest) < 2 or path is not None or ref != "HEAD":
        return SkillImportError(400, "Use a repository URL with ref and path, or a tree or SKILL.md blob URL")
    if kind == "blob" and rest[-1] != "SKILL.md":
        return SkillImportError(400, "Blob URLs must identify a SKILL.md file")
    if not _valid_ref(rest[0]):
        return SkillImportError(400, "The git ref must be a branch, tag, or commit")
    prefix: Final = rest[:-1] if kind == "blob" else rest
    splits: Final = takewhile(
        lambda split: _valid_ref("/".join(prefix[:split])),
        range(1, min(len(prefix), MAX_BROWSER_REF_SEGMENTS) + 1),
    )
    return tuple(
        GitHubSkillSource(
            owner,
            repository,
            "/".join(prefix[:split]),
            skill,
            "/".join(prefix[split:]),
            host,
            source_kind,
            project_path,
            port,
        )
        for split in splits
    )


def _parse_github_path(
    parts: tuple[str, ...],
    ref: str,
    skill: str | None,
    path: str | None,
    host: str,
    port: int | None,
) -> tuple[GitHubSkillSource, ...] | SkillImportError:
    if len(parts) < 2 or not _valid_segments(parts[:2]):
        return SkillImportError(400, "The source URL must identify an owner and repository")
    if len(parts) == 2:
        repository: Final = parts[1].removesuffix(".git")
        if not _valid_segments((repository,)) or not _valid_ref(ref):
            return SkillImportError(400, "The source URL must identify an owner and repository")
        return (GitHubSkillSource(parts[0], repository, ref, skill, path, host, "github", "", port),)
    if len(parts) < 5 or parts[2] not in ("tree", "blob"):
        return SkillImportError(400, "Use a repository URL with ref and path, or a GitHub tree or SKILL.md blob URL")
    return _browser_sources(parts[0], parts[1], parts[2], parts[3:], ref, skill, path, host, "github", "", port)


def _parse_gitlab_path(
    parts: tuple[str, ...],
    ref: str,
    skill: str | None,
    path: str | None,
    host: str,
    port: int | None,
) -> tuple[GitHubSkillSource, ...] | SkillImportError:
    separator: Final = parts.index("-") if "-" in parts else -1
    if separator >= 2 and separator + 1 < len(parts) and parts[separator + 1] in ("tree", "blob"):
        project: Final = parts[:separator]
        if not _valid_segments(project):
            return SkillImportError(400, "The source URL must identify a GitLab group and project")
        return _browser_sources(
            project[0],
            project[-1],
            parts[separator + 1],
            parts[separator + 2 :],
            ref,
            skill,
            path,
            host,
            "gitlab",
            "/".join(project),
            port,
        )
    if separator >= 0 or len(parts) < 2 or not _valid_segments(parts):
        return SkillImportError(400, "The source URL must identify a GitLab group and project")
    repository: Final = parts[-1].removesuffix(".git")
    if not _valid_segments((repository,)) or not _valid_ref(ref):
        return SkillImportError(400, "The source URL must identify a GitLab group and project")
    project_path: Final = "/".join((*parts[:-1], repository))
    return (GitHubSkillSource(parts[0], repository, ref, skill, path, host, "gitlab", project_path, port),)


def parse_skill_sources(
    url: str,
    *,
    skill: str | None,
    ref: str,
    path: str | None,
    git_host: SkillHostKind | None = None,
) -> tuple[GitHubSkillSource, ...] | SkillImportError:
    try:
        parsed: Final = urlsplit(url)
        port: Final = parsed.port
    except ValueError:
        return SkillImportError(400, "Invalid skill source URL")
    host: Final = (parsed.hostname or "").lower().rstrip(".")
    has_credentials: Final = bool(parsed.username or parsed.password)
    has_extra: Final = bool(parsed.query or parsed.fragment)
    if parsed.scheme != "https" or has_credentials or has_extra:
        return SkillImportError(400, "Use an HTTPS skills.sh, github.com, gitlab.com, or self-hosted Git URL")
    if not _valid_host(host):
        return SkillImportError(400, "Use an HTTPS skills.sh, github.com, gitlab.com, or self-hosted Git URL")
    if host in _PUBLIC_HOSTS and port not in (None, 443):
        return SkillImportError(400, "Public skill hosts do not use a custom port")
    parts: Final = tuple(unquote(part) for part in parsed.path.strip("/").split("/"))
    if host == "skills.sh":
        if git_host == "gitlab":
            return SkillImportError(400, "git_host gitlab does not apply to skills.sh")
        skill_mismatch: Final = skill is not None and skill != parts[2] if len(parts) == 3 else True
        if len(parts) != 3 or not _valid_segments(parts[:2]) or skill_mismatch:
            return SkillImportError(400, "Use skills.sh/<owner>/<repository>/<skill> with a matching skill selection")
        if not _valid_ref(ref):
            return SkillImportError(400, "The git ref must be a branch, tag, or commit")
        return (GitHubSkillSource(parts[0], parts[1], ref, parts[2], path),)
    if _is_gitlab_browser(parts) and git_host == "github":
        return SkillImportError(400, "git_host github does not apply to a GitLab browser URL")
    if host == "gitlab.com" and git_host == "github":
        return SkillImportError(400, "git_host github does not apply to gitlab.com")
    if host == "github.com" or git_host == "github":
        if git_host == "gitlab":
            return SkillImportError(400, "git_host gitlab does not apply to a GitHub repository")
        return _parse_github_path(parts, ref, skill, path, host, port)
    return _parse_gitlab_path(parts, ref, skill, path, host, port)


def parse_skill_source(
    url: str,
    *,
    skill: str | None,
    ref: str,
    path: str | None,
    git_host: SkillHostKind | None = None,
) -> GitHubSkillSource | SkillImportError:
    sources: Final = parse_skill_sources(url, skill=skill, ref=ref, path=path, git_host=git_host)
    return sources if isinstance(sources, SkillImportError) else sources[0]


_AGENT_SKILL_MAPPING: Final = TypeAdapter(Mapping[str, object])


def read_import_source(manifest: Mapping[str, object]) -> SkillImportSource | None:
    raw: Final = manifest.get("agent_skill")
    if not isinstance(raw, Mapping):
        return None
    try:
        agent_skill: Final = _AGENT_SKILL_MAPPING.validate_python(raw)
    except ValidationError:
        return None
    stored: Final = agent_skill.get("import_source")
    if isinstance(stored, Mapping):
        try:
            return SkillImportSource.model_validate(stored)
        except ValidationError:
            return None
    origin: Final = agent_skill.get("origin")
    if not isinstance(origin, str) or not origin:
        return None
    parsed: Final = parse_skill_source(origin, skill=None, ref="HEAD", path=None)
    if isinstance(parsed, SkillImportError):
        return None
    declared_name: Final = agent_skill.get("name")
    skill_name: Final = (
        declared_name
        if parsed.path is None and parsed.skill is None and isinstance(declared_name, str) and declared_name
        else None
    )
    return SkillImportSource(url=origin, skill=skill_name)


def canonical_import_source(source: GitHubSkillSource) -> SkillImportSource:
    repo_path: Final = source.project_path or f"{source.owner}/{source.repository}"
    canonical_host: Final[SkillHostKind | None] = None if source.host in ("github.com", "gitlab.com") else source.kind
    return SkillImportSource(
        url=f"https://{source.netloc}/{repo_path}",
        ref=source.ref,
        path=source.path,
        skill=source.skill,
        git_host=canonical_host,
    )


def resolve_refresh_sources(
    stored: SkillImportSource,
    ref_override: str | None = None,
    git_host_override: SkillHostKind | None = None,
) -> tuple[tuple[GitHubSkillSource, ...], SkillImportSource] | SkillImportError:
    effective_git_host: Final = git_host_override if git_host_override is not None else stored.git_host
    sources: Final = parse_skill_sources(
        stored.url,
        skill=stored.skill,
        ref=stored.ref,
        path=stored.path,
        git_host=effective_git_host,
    )
    if isinstance(sources, SkillImportError):
        return sources
    updated_stored: Final = (
        stored.model_copy(update={"git_host": effective_git_host}) if effective_git_host != stored.git_host else stored
    )
    if ref_override is None or (len(sources) == 1 and ref_override == sources[0].ref):
        return sources, updated_stored
    if not _valid_ref(ref_override):
        return SkillImportError(400, "The git ref must be a branch, tag, or commit")
    reparsed: Final = parse_skill_sources(
        stored.url,
        skill=stored.skill,
        ref=ref_override,
        path=stored.path,
        git_host=effective_git_host,
    )
    if not isinstance(reparsed, SkillImportError):
        return reparsed, updated_stored.model_copy(update={"ref": ref_override})
    updated_sources: Final = tuple(replace(source, ref=ref_override) for source in sources)
    return updated_sources, canonical_import_source(updated_sources[0])


def resolve_refresh_source(
    stored: SkillImportSource,
    ref_override: str | None = None,
    git_host_override: SkillHostKind | None = None,
) -> tuple[GitHubSkillSource, SkillImportSource] | SkillImportError:
    resolved: Final = resolve_refresh_sources(stored, ref_override, git_host_override)
    if isinstance(resolved, SkillImportError):
        return resolved
    sources, updated_stored = resolved
    return sources[0], updated_stored


def _download_headers(token: str | None, *, gitlab: bool) -> Mapping[str, str]:
    accept: Final = "application/zip" if gitlab or token is None else "application/vnd.github+json"
    auth: Final[Mapping[str, str]] = (
        {} if token is None else {"PRIVATE-TOKEN": token} if gitlab else {"Authorization": f"Bearer {token}"}
    )
    return MappingProxyType({"Accept": accept, "User-Agent": _USER_AGENT, **auth})


def _build_skill_download(source: GitHubSkillSource, token: str | None) -> _SkillDownload:
    if source.kind == "gitlab":
        return _SkillDownload(source.archive_url, _download_headers(token, gitlab=True), follow_redirect=False)
    if source.host == "github.com" and token is None:
        return _SkillDownload(source.archive_url, _download_headers(None, gitlab=False), follow_redirect=False)
    if source.host == "github.com":
        url: Final = (
            f"https://api.github.com/repos/{quote(source.owner, safe='')}/"
            f"{quote(source.repository, safe='')}/zipball/{quote(source.ref, safe='')}"
        )
        return _SkillDownload(url, _download_headers(token, gitlab=False), follow_redirect=True)
    return _SkillDownload(source.archive_url, _download_headers(token, gitlab=False), follow_redirect=True)


def _origin(url: str) -> tuple[str, str, int]:
    parsed: Final = urlsplit(url)
    host: Final = (parsed.hostname or "").lower().rstrip(".")
    port: Final = parsed.port or (443 if parsed.scheme == "https" else 80)
    return parsed.scheme, host, port


def _validate_fetch_url(url: str) -> tuple[str, str | None] | SkillImportError:
    parsed: Final = urlsplit(url)
    host: Final = (parsed.hostname or "").lower().rstrip(".")
    if host in _PUBLIC_FETCH_HOSTS and parsed.port in (None, 443):
        return url, None
    if getattr(litellm, "user_url_validation", True) is False:
        return url, None
    try:
        rewritten, host_header = validate_url(url)
    except SSRFError:
        return SkillImportError(400, _HOST_BLOCKED)
    return rewritten, host_header if rewritten != url else None


def _build_request(url: str, headers: Mapping[str, str], host_header: str | None) -> httpx.Request:
    request_headers: Final = {**headers, **({"Host": host_header} if host_header is not None else {})}
    sni_host: Final = (
        urlsplit(f"https://{host_header}").hostname
        if host_header is not None and urlsplit(url).scheme == "https"
        else None
    )
    extensions: Final = {
        "timeout": httpx.Timeout(30).as_dict(),
        **({"sni_hostname": sni_host} if sni_host else {}),
    }
    return httpx.Request(
        "GET",
        url,
        headers=request_headers,
        extensions=extensions,
    )


def _resolve_redirect(base_url: str, location: str | None) -> str | SkillImportError:
    if not location:
        return SkillImportError(422, _REDIRECT_FAILED)
    try:
        target: Final = str(httpx.URL(base_url).join(location))
        parsed: Final = urlsplit(target)
        _ = parsed.port
    except (ValueError, httpx.InvalidURL):
        return SkillImportError(422, _REDIRECT_FAILED)
    has_credentials: Final = bool(parsed.username or parsed.password)
    if parsed.scheme != "https" or has_credentials or not parsed.hostname:
        return SkillImportError(422, _REDIRECT_FAILED)
    return target


async def _read_bounded_zip(response: httpx.Response) -> bytes | SkillImportError:
    buffer: Final = io.BytesIO()
    async for chunk in response.aiter_bytes():
        if buffer.tell() + len(chunk) > MAX_IMPORT_BYTES:
            return SkillImportError(413, "Repository ZIP must be 10 MiB or smaller")
        buffer.write(chunk)
    return buffer.getvalue()


def _status_error(status_code: int, *, has_token: bool) -> SkillImportError:
    if has_token and status_code in (401, 403):
        return SkillImportError(401, _AUTH_FAILED)
    if has_token and status_code == 404:
        return SkillImportError(404, _NOT_FOUND)
    return SkillImportError(422, _DOWNLOAD_FAILED)


async def _fetch_skill_source_once(
    source: GitHubSkillSource,
    client: httpx.AsyncClient,
    access_token: SecretStr | str | None = None,
) -> tuple[bytes | SkillImportError, int | None]:
    token: Final = normalize_access_token(access_token)
    if isinstance(token, SkillImportError):
        return token, None
    download: Final = _build_skill_download(source, token)
    validated: Final = await asyncio.to_thread(_validate_fetch_url, download.url)
    if isinstance(validated, SkillImportError):
        return validated, None
    target_url, host_header = validated
    try:
        response: Final = await client.send(
            _build_request(target_url, download.headers, host_header),
            stream=True,
            follow_redirects=False,
            auth=None,
        )
        try:
            if response.status_code in _REDIRECTS and download.follow_redirect:
                location: Final[str | None] = response.headers.get("location")
                redirect_url: Final = _resolve_redirect(download.url, location)
                if isinstance(redirect_url, SkillImportError):
                    return redirect_url, None
                redirect_validated: Final = await asyncio.to_thread(_validate_fetch_url, redirect_url)
                if isinstance(redirect_validated, SkillImportError):
                    return redirect_validated, None
                redirect_target, redirect_host_header = redirect_validated
                redirect_headers: Final = (
                    download.headers
                    if _origin(redirect_url) == _origin(download.url)
                    else MappingProxyType({"Accept": "application/zip", "User-Agent": _USER_AGENT})
                )
                redirected: Final = await client.send(
                    _build_request(redirect_target, redirect_headers, redirect_host_header),
                    stream=True,
                    follow_redirects=False,
                    auth=None,
                )
                try:
                    if redirected.status_code != 200:
                        return _status_error(
                            redirected.status_code, has_token=token is not None
                        ), redirected.status_code
                    return await _read_bounded_zip(redirected), None
                finally:
                    await redirected.aclose()
            if response.status_code != 200:
                return _status_error(response.status_code, has_token=token is not None), response.status_code
            return await _read_bounded_zip(response), None
        finally:
            await response.aclose()
    except httpx.HTTPError:
        return SkillImportError(502, _UNREACHABLE), None


async def fetch_skill_source(
    source: GitHubSkillSource,
    client: httpx.AsyncClient,
    access_token: SecretStr | str | None = None,
) -> bytes | SkillImportError:
    result, _ = await _fetch_skill_source_once(source, client, access_token)
    return result


async def import_skill_archive_with_source(
    sources: tuple[GitHubSkillSource, ...],
    client: httpx.AsyncClient,
    access_token: SecretStr | str | None = None,
) -> tuple[SkillArchive, GitHubSkillSource] | SkillImportError:
    token: Final = normalize_access_token(access_token)
    if isinstance(token, SkillImportError):
        return token
    first_error: SkillImportError | None = None  # rebind-ok: tracks first 404 across candidates
    archive_error: SkillImportError | None = None  # rebind-ok: tracks first archive/selection error across candidates
    for source in sources:
        content, upstream_status = await _fetch_skill_source_once(source, client, token)
        if isinstance(content, SkillImportError):
            if content.status == 413:
                if archive_error is None:
                    archive_error = content
                continue
            if upstream_status != 404:
                return archive_error or content
            if first_error is None:
                first_error = content
            continue
        archive = await asyncio.to_thread(select_imported_skill, content, source)
        if not isinstance(archive, SkillImportError):
            return archive, source
        if archive_error is None:
            archive_error = archive
    return archive_error or first_error or SkillImportError(422, _DOWNLOAD_FAILED)


async def import_skill_archive(
    sources: tuple[GitHubSkillSource, ...],
    client: httpx.AsyncClient,
    access_token: SecretStr | str | None = None,
) -> SkillArchive | SkillImportError:
    result: Final = await import_skill_archive_with_source(sources, client, access_token)
    return result if isinstance(result, SkillImportError) else result[0]


def select_imported_skill(content: bytes, source: GitHubSkillSource) -> SkillArchive | SkillImportError:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            infos: Final = archive.infolist()
            if len(infos) > MAX_ARCHIVE_ENTRIES or sum(info.file_size for info in infos) > MAX_ARCHIVE_UNPACKED_BYTES:
                return SkillImportError(413, "Repository exceeds the skill archive limits")
            entries: Final = skill_archive_entries(archive, for_upload=True)
            if entries is None:
                return SkillImportError(422, "Repository contains unsafe archive entries")
            candidates: Final = tuple(info for info, path in entries if path.endswith("/SKILL.md"))
            if any(not safe_skill_archive_entry(info) for info in candidates):
                return SkillImportError(422, "Repository contains unsafe skill manifests")
            selected: Final = tuple(info for info in candidates if _matches_selection(info, archive, source))
            if len(selected) != 1:
                return SkillImportError(422, _SELECT_ONE_SKILL)
            root: Final = selected[0].filename.rsplit("/", 1)[0]
            skill: Final = build_agent_skill_archive(content, skill_path=root)
            return (
                skill
                if skill is not None
                else SkillImportError(422, "The selected directory is not a valid Agent Skill")
            )
    except SKILL_ARCHIVE_ERRORS:
        return SkillImportError(422, "The repository did not return a readable skill ZIP")


def _matches_selection(info: zipfile.ZipInfo, archive: zipfile.ZipFile, source: GitHubSkillSource) -> bool:
    if info.file_size > MAX_SKILL_MANIFEST_BYTES:
        return False
    relative: Final = info.filename.split("/", 1)[1].rpartition("/")[0]
    if source.path is not None and relative != source.path.strip("/"):
        return False
    if source.skill is None:
        return True
    return agent_skill_frontmatter(read_skill_archive_entry(archive, info)).get("name") == source.skill


def _extract_commit_sha(archive: zipfile.ZipFile) -> str | None:
    if archive.comment:
        comment: Final = archive.comment.decode("ascii", errors="ignore").strip()
        if _COMMIT_SHA.fullmatch(comment) is not None:
            return comment.lower()
    infos: Final = archive.infolist()
    if infos:
        top: Final = infos[0].filename.split("/", 1)[0]
        if "-" in top:
            candidate: Final = top.rsplit("-", 1)[-1]
            if _FULL_COMMIT_SHA.fullmatch(candidate) is not None:
                return candidate.lower()
    return None


def _matches_path_prefix(relative: str, prefix: str | None) -> bool:
    if prefix is None:
        return True
    cleaned: Final = prefix.strip("/")
    if not cleaned:
        return True
    return relative == cleaned or relative.startswith(f"{cleaned}/")


def _discover_skill_entry(
    content: bytes,
    info: zipfile.ZipInfo,
    prefix: str | None,
) -> DiscoveredSkill | None:
    if info.file_size > MAX_SKILL_MANIFEST_BYTES:
        return None
    relative: Final = info.filename.split("/", 1)[1].rpartition("/")[0]
    if not _matches_path_prefix(relative, prefix):
        return None
    root: Final = info.filename.rsplit("/", 1)[0]
    skill: Final = build_agent_skill_archive(content, skill_path=root)
    if skill is None or skill.declared_name is None:
        return None
    return DiscoveredSkill(archive=skill, relative_path=relative)


def extract_imported_skills(content: bytes, source: GitHubSkillSource) -> ExtractedSkillRepository | SkillImportError:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            infos: Final = archive.infolist()
            if len(infos) > MAX_ARCHIVE_ENTRIES or sum(info.file_size for info in infos) > MAX_ARCHIVE_UNPACKED_BYTES:
                return SkillImportError(413, "Repository exceeds the skill archive limits")
            entries: Final = skill_archive_entries(archive, for_upload=True)
            if entries is None:
                return SkillImportError(422, "Repository contains unsafe archive entries")
            candidates: Final = tuple(info for info, path in entries if path.endswith("/SKILL.md"))
            if any(not safe_skill_archive_entry(info) for info in candidates):
                return SkillImportError(422, "Repository contains unsafe skill manifests")
            discovered: Final = tuple(
                sorted(
                    (
                        item
                        for info in candidates
                        if (item := _discover_skill_entry(content, info, source.path)) is not None
                    ),
                    key=lambda item: (item.archive.declared_name or "", item.relative_path),
                )
            )
            return ExtractedSkillRepository(commit_sha=_extract_commit_sha(archive), skills=discovered)
    except SKILL_ARCHIVE_ERRORS:
        return SkillImportError(422, "The repository did not return a readable skill ZIP")
