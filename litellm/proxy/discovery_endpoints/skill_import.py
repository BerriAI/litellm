import io
import re
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias
from urllib.parse import quote, unquote, urlsplit

import httpx
from pydantic import SecretStr
from typing_extensions import ReadOnly, TypedDict, assert_never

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

MAX_IMPORT_BYTES: Final = 10 * 1024 * 1024
_SEGMENT: Final = re.compile(r"[A-Za-z0-9_.-]+")
_HOST: Final = re.compile(r"[A-Za-z0-9.-]+")
_ACCESS_TOKEN: Final = re.compile(r"[A-Za-z0-9._~+/=-]{8,4096}")
_PUBLIC_HOSTS: Final = frozenset({"github.com", "gitlab.com", "skills.sh"})
_PUBLIC_FETCH_HOSTS: Final = frozenset({"github.com", "codeload.github.com", "api.github.com", "gitlab.com"})
_REDIRECTS: Final = frozenset({301, 302, 303, 307, 308})
_USER_AGENT: Final = "litellm-skill-import"
_TOKEN_MESSAGE: Final = "Access token must be one line of 8 to 4096 token characters, with no spaces"
_AUTH_FAILED: Final = (
    "Authentication failed for this repository. Check the access token and that it can read the repository."
)
_NOT_FOUND: Final = "The repository was not found, or the access token cannot read it."
_PRIVATE_HINT: Final = (
    "Unable to download the repository at the requested ref. If it is private, provide a read-only access token."
)
_REDIRECT_MESSAGE: Final = "The skill source returned an unexpected redirect"
_HOST_BLOCKED: Final = (
    "This host cannot be reached from the proxy. For an internal Git server, add its hostname to "
    "user_url_allowed_hosts in general_settings."
)
_UNREACHABLE: Final = "The skill source could not be reached"
SkillHostKind: TypeAlias = Literal["github", "gitlab"]


@dataclass(frozen=True, slots=True)
class SkillImportError:
    status: int
    message: str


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
            return (
                f"https://{self.netloc}/api/v4/projects/{project}/repository/archive.zip?sha={quote(self.ref, safe='')}"
            )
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
    if ":" in host or ".." in host or host.startswith(".") or host.endswith("."):
        return False
    if _HOST.fullmatch(host) is None:
        return False
    labels: Final = host.split(".")
    if any(label == "" or label.startswith("-") or label.endswith("-") for label in labels):
        return False
    return "." in host or _SEGMENT.fullmatch(host) is not None


def _browser_source(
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
) -> GitHubSkillSource | SkillImportError:
    if len(rest) < 2 or path is not None or ref != "HEAD":
        return SkillImportError(400, "Use a repository URL with ref and path, or a tree or SKILL.md blob URL")
    if kind == "blob" and rest[-1] != "SKILL.md":
        return SkillImportError(400, "Blob URLs must identify a SKILL.md file")
    if not _valid_ref(rest[0]):
        return SkillImportError(400, "The git ref must be a branch, tag, or commit")
    directory: Final = "/".join(rest[1:-1] if kind == "blob" else rest[1:])
    return GitHubSkillSource(owner, repository, rest[0], skill, directory, host, source_kind, project_path, port)


def _parse_github_path(
    parts: tuple[str, ...],
    ref: str,
    skill: str | None,
    path: str | None,
    host: str,
    port: int | None,
) -> GitHubSkillSource | SkillImportError:
    if len(parts) < 2 or not _valid_segments(parts[:2]):
        return SkillImportError(400, "The source URL must identify an owner and repository")
    if len(parts) == 2:
        repository: Final = parts[1].removesuffix(".git")
        if not _valid_segments((repository,)) or not _valid_ref(ref):
            return SkillImportError(400, "The source URL must identify an owner and repository")
        return GitHubSkillSource(parts[0], repository, ref, skill, path, host, "github", "", port)
    if len(parts) < 5 or parts[2] not in ("tree", "blob") or not _valid_segments(parts[:2]):
        return SkillImportError(400, "Use a repository URL with ref and path, or a GitHub tree or SKILL.md blob URL")
    return _browser_source(parts[0], parts[1], parts[2], parts[3:], ref, skill, path, host, "github", "", port)


def _parse_gitlab_path(
    parts: tuple[str, ...],
    ref: str,
    skill: str | None,
    path: str | None,
    host: str,
    port: int | None,
) -> GitHubSkillSource | SkillImportError:
    separator: Final = parts.index("-") if "-" in parts else -1
    if separator >= 2 and separator + 1 < len(parts) and parts[separator + 1] in ("tree", "blob"):
        project: Final = parts[:separator]
        if not _valid_segments(project):
            return SkillImportError(400, "The source URL must identify a GitLab group and project")
        selected: Final = _browser_source(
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
        return selected
    if separator >= 0 or len(parts) < 2 or not _valid_segments(parts):
        return SkillImportError(400, "The source URL must identify a GitLab group and project")
    repository: Final = parts[-1].removesuffix(".git")
    if not _valid_segments((repository,)) or not _valid_ref(ref):
        return SkillImportError(400, "The source URL must identify a GitLab group and project")
    project_path: Final = "/".join((*parts[:-1], repository))
    return GitHubSkillSource(parts[0], repository, ref, skill, path, host, "gitlab", project_path, port)


def parse_skill_source(
    url: str,
    *,
    skill: str | None,
    ref: str,
    path: str | None,
    git_host: SkillHostKind | None = None,
    has_token: bool = False,
) -> GitHubSkillSource | SkillImportError:
    try:
        parsed: Final = urlsplit(url)
        port: Final = parsed.port
    except ValueError:
        return SkillImportError(400, "Invalid skill source URL")
    host: Final = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme != "https" or parsed.username or parsed.password:
        return SkillImportError(
            400,
            "Use an HTTPS skills.sh, github.com, or gitlab.com URL, or another Git host with an access token",
        )
    if parsed.query or parsed.fragment or not _valid_host(host):
        return SkillImportError(
            400,
            "Use an HTTPS skills.sh, github.com, or gitlab.com URL, or another Git host with an access token",
        )
    if host in _PUBLIC_HOSTS and port not in (None, 443):
        return SkillImportError(400, "Public skill hosts do not use a custom port")
    if host not in _PUBLIC_HOSTS and not has_token:
        return SkillImportError(
            400,
            "An access token is required for a repository outside github.com, gitlab.com, and skills.sh",
        )
    parts: Final = tuple(unquote(part) for part in parsed.path.strip("/").split("/"))
    if host == "skills.sh":
        if git_host == "gitlab":
            return SkillImportError(400, "git_host gitlab does not apply to skills.sh")
        if len(parts) != 3 or not _valid_segments(parts[:2]):
            return SkillImportError(400, "Use skills.sh/<owner>/<repository>/<skill> with a matching skill selection")
        if skill is not None and skill != parts[2]:
            return SkillImportError(400, "Use skills.sh/<owner>/<repository>/<skill> with a matching skill selection")
        if not _valid_ref(ref):
            return SkillImportError(400, "The git ref must be a branch, tag, or commit")
        return GitHubSkillSource(parts[0], parts[1], ref, parts[2], path)
    if _is_gitlab_browser(parts) and git_host == "github":
        return SkillImportError(400, "git_host github does not apply to a GitLab browser URL")
    if host == "gitlab.com" and git_host == "github":
        return SkillImportError(400, "git_host github does not apply to gitlab.com")
    if host == "github.com" or git_host == "github":
        if git_host == "gitlab":
            return SkillImportError(400, "git_host gitlab does not apply to a GitHub repository")
        return _parse_github_path(parts, ref, skill, path, host, port)
    return _parse_gitlab_path(parts, ref, skill, path, host, port)


def _is_gitlab_browser(parts: tuple[str, ...]) -> bool:
    separator: Final = parts.index("-") if "-" in parts else -1
    return separator >= 2 and separator + 1 < len(parts) and parts[separator + 1] in ("tree", "blob")


def _guard_skill_url(url: str) -> SkillImportError | None:
    fetched: Final = (urlsplit(url).hostname or "").lower().rstrip(".")
    if fetched in _PUBLIC_FETCH_HOSTS:
        return None
    try:
        validate_url(url)
    except SSRFError:
        return SkillImportError(400, _HOST_BLOCKED)
    return None


def _download_headers(token: str | None, *, gitlab: bool) -> Mapping[str, str]:
    accept: Final = "application/zip" if gitlab or token is None else "application/vnd.github+json"
    auth: Final[Mapping[str, str]] = (
        {} if token is None else {"PRIVATE-TOKEN": token} if gitlab else {"Authorization": f"Bearer {token}"}
    )
    return MappingProxyType({"Accept": accept, "User-Agent": _USER_AGENT, **auth})


def build_skill_download(source: GitHubSkillSource, token: str | None) -> _SkillDownload:
    match source.kind:
        case "gitlab":
            return _SkillDownload(source.archive_url, _download_headers(token, gitlab=True), False)
        case "github":
            if token is None:
                return _SkillDownload(source.archive_url, _download_headers(None, gitlab=False), False)
            root: Final = "https://api.github.com" if source.host == "github.com" else f"https://{source.netloc}/api/v3"
            url: Final = (
                f"{root}/repos/{quote(source.owner, safe='')}/{quote(source.repository, safe='')}"
                f"/zipball/{quote(source.ref, safe='')}"
            )
            return _SkillDownload(url, _download_headers(token, gitlab=False), True)
        case _:
            assert_never(source.kind)


def _status_failure(status: int, authenticated: bool) -> SkillImportError:
    if not authenticated:
        return SkillImportError(422, _PRIVATE_HINT)
    if status in (401, 403):
        return SkillImportError(401, _AUTH_FAILED)
    if status == 404:
        return SkillImportError(404, _NOT_FOUND)
    if status in _REDIRECTS:
        return SkillImportError(502, _REDIRECT_MESSAGE)
    return SkillImportError(422, "Unable to download the repository at the requested ref.")


def _redirect_target(
    location: str | None,
    source: GitHubSkillSource,
    token: str | None,
    guard: Callable[[str], SkillImportError | None],
) -> str | SkillImportError:
    # A redirect URL can carry a one-time credential, so it is never logged or copied into the error.
    if not location or (token is not None and token in location):
        return SkillImportError(502, _REDIRECT_MESSAGE)
    try:
        parsed: Final = urlsplit(location)
    except ValueError:
        return SkillImportError(502, _REDIRECT_MESSAGE)
    host: Final = (parsed.hostname or "").lower().rstrip(".")
    allowed: Final = (
        frozenset({"codeload.github.com"})
        if source.host == "github.com"
        else frozenset({source.host, f"codeload.{source.host}"})
    )
    if parsed.scheme != "https" or parsed.username or parsed.password or host not in allowed:
        return SkillImportError(502, _REDIRECT_MESSAGE)
    if guard(location) is not None:
        return SkillImportError(502, _REDIRECT_MESSAGE)
    return location


class _LocationHeader(TypedDict):
    location: ReadOnly[object]


def _location(response: httpx.Response) -> str | None:
    header: Final[_LocationHeader] = {"location": response.headers.get("location")}
    value: Final = header["location"]
    return value if isinstance(value, str) and value else None


def _request(url: str, headers: Mapping[str, str]) -> httpx.Request:
    return httpx.Request("GET", url, headers=dict(headers), extensions={"timeout": httpx.Timeout(30).as_dict()})


async def _send(client: httpx.AsyncClient, url: str, headers: Mapping[str, str]) -> httpx.Response | SkillImportError:
    try:
        return await client.send(_request(url, headers), stream=True, follow_redirects=False, auth=None)
    except httpx.HTTPError:
        return SkillImportError(502, _UNREACHABLE)


async def _read_zip(response: httpx.Response, authenticated: bool) -> bytes | SkillImportError:
    buffer: Final = io.BytesIO()
    try:
        if response.status_code != 200:
            return _status_failure(response.status_code, authenticated)
        async for chunk in response.aiter_bytes():
            if buffer.tell() + len(chunk) > MAX_IMPORT_BYTES:
                return SkillImportError(413, "Repository ZIP must be 10 MiB or smaller")
            buffer.write(chunk)
    finally:
        await response.aclose()
    return buffer.getvalue()


async def fetch_skill_source(
    source: GitHubSkillSource,
    client: httpx.AsyncClient,
    access_token: SecretStr | str | None = None,
    *,
    guard: Callable[[str], SkillImportError | None] = _guard_skill_url,
) -> bytes | SkillImportError:
    token: Final = normalize_access_token(access_token)
    if isinstance(token, SkillImportError):
        return token
    download: Final = build_skill_download(source, token)
    blocked: Final = guard(download.url)
    if blocked is not None:
        return blocked
    response: Final = await _send(client, download.url, download.headers)
    if isinstance(response, SkillImportError):
        return response
    if download.follow_redirect and response.status_code in _REDIRECTS:
        target: Final = _redirect_target(_location(response), source, token, guard)
        await response.aclose()
        if isinstance(target, SkillImportError):
            return target
        followed: Final = await _send(client, target, _download_headers(None, gitlab=False))
        if isinstance(followed, SkillImportError):
            return followed
        return await _read_zip(followed, True)
    return await _read_zip(response, token is not None)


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
                return SkillImportError(422, "Select exactly one skill using its name or repository-relative path")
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
