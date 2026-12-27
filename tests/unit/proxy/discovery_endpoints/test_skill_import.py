import hashlib
import io
import socket
import stat
import struct
import zipfile
import zlib
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Final, NoReturn

import httpx2 as httpx
import pytest
from pydantic import SecretStr

import litellm
from litellm.litellm_core_utils import url_utils
from litellm.proxy.discovery_endpoints.agent_skills_archive import (
    MAX_ARCHIVE_ENTRIES,
    MAX_ARCHIVE_UNPACKED_BYTES,
    MAX_SKILL_MANIFEST_BYTES,
)
from litellm.proxy.discovery_endpoints.skill_import import (
    MAX_BROWSER_REF_SEGMENTS,
    MAX_IMPORT_BYTES,
    GitHubSkillSource,
    SkillImportError,
    fetch_skill_source,
    import_skill_archive,
    parse_skill_source,
    parse_skill_sources,
    read_import_source,
    resolve_refresh_source,
    select_imported_skill,
)
from litellm.types.proxy.skill_hub import SkillHostKind, SkillImportSource

MANIFEST: Final = b"---\nname: pdf-summarizer\ndescription: Summarize PDFs.\n---\n\nRead the PDF.\n"
SOURCE: Final = GitHubSkillSource("author", "repo", "HEAD", "pdf-summarizer", None)
NESTED: Final = "skills/pdf-summarizer"


def repository_zip(entries: tuple[tuple[str | zipfile.ZipInfo, bytes], ...]) -> bytes:
    buffer: Final = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries:
            entry: Final = zipfile.ZipInfo(name) if isinstance(name, str) else name
            archive.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("url", "skill", "ref", "path", "expected"),
    (
        ("https://skills.sh/author/repo/pdf-summarizer", None, "HEAD", None, SOURCE),
        (
            "https://github.com/author/repo.git/",
            "pdf-summarizer",
            "release/v2",
            NESTED,
            GitHubSkillSource("author", "repo", "release/v2", "pdf-summarizer", NESTED),
        ),
        (
            f"https://github.com/author/repo/tree/release%2Fv2/{NESTED}",
            None,
            "HEAD",
            None,
            GitHubSkillSource("author", "repo", "release/v2", None, NESTED),
        ),
        (
            "https://github.com/author/repo/blob/main/SKILL.md",
            None,
            "HEAD",
            None,
            GitHubSkillSource("author", "repo", "main", None, ""),
        ),
        (
            "https://github.com/author/repo/blob/release%2Fv2/skills/pdf%2Dsummarizer/SKILL.md",
            "pdf-summarizer",
            "HEAD",
            None,
            GitHubSkillSource("author", "repo", "release/v2", "pdf-summarizer", NESTED),
        ),
        ("https://github.com/author/repo/blob/main/README.md", None, "HEAD", None, 400),
        (f"https://github.com/author/repo/blob/main/{NESTED}/skill.md", None, "HEAD", None, 400),
        (f"https://github.com/author/repo/blob/main/{NESTED}/SKILL.md/extra", None, "HEAD", None, 400),
        ("https://github.com/author/repo/blob/main", None, "HEAD", None, 400),
        (f"https://github.com/author/repo/blob/main/{NESTED}/SKILL.md", None, "other", None, 400),
        (f"https://github.com/author/repo/blob/main/{NESTED}/SKILL.md", None, "HEAD", NESTED, 400),
        ("http://github.com/author/repo", None, "HEAD", None, 400),
        (
            "https://github.com.example/author/repo",
            None,
            "HEAD",
            None,
            GitHubSkillSource("author", "repo", "HEAD", None, None, "github.com.example", "gitlab", "author/repo"),
        ),
        (
            "https://gitlab.com/team/sub/repo.git/",
            "pdf-summarizer",
            "release/v2",
            NESTED,
            GitHubSkillSource(
                "team", "repo", "release/v2", "pdf-summarizer", NESTED, "gitlab.com", "gitlab", "team/sub/repo"
            ),
        ),
        (
            f"https://gitlab.local:8443/team/sub/repo/-/tree/release%2Fv2/{NESTED}",
            None,
            "HEAD",
            None,
            GitHubSkillSource(
                "team", "repo", "release/v2", None, NESTED, "gitlab.local", "gitlab", "team/sub/repo", 8443
            ),
        ),
        (
            "https://gitlab.local/team/repo/-/blob/main/SKILL.md",
            None,
            "HEAD",
            None,
            GitHubSkillSource("team", "repo", "main", None, "", "gitlab.local", "gitlab", "team/repo"),
        ),
        ("https://gitlab.local/team/repo/-/blob/main/README.md", None, "HEAD", None, 400),
        ("https://github.com:8443/author/repo", None, "HEAD", None, 400),
        ("https://gitlab.com:8443/team/repo", None, "HEAD", None, 400),
        ("https://skills.sh:8443/author/repo/pdf-summarizer", None, "HEAD", None, 400),
        ("https://user:secret@github.com/author/repo", None, "HEAD", None, 400),
        ("https://github.com/author/repo?token=secret", None, "HEAD", None, 400),
        ("https://github.com/author/repo#fragment", None, "HEAD", None, 400),
        ("https://github.com/author%2Fother/repo", None, "HEAD", None, 400),
        ("https://[invalid/author/repo", None, "HEAD", None, 400),
        ("https://skills.sh/author/repo", None, "HEAD", None, 400),
        ("https://skills.sh/author/repo/pdf-summarizer", "other", "HEAD", None, 400),
        (f"https://github.com/author/repo/tree/main/{NESTED}", None, "other", None, 400),
        (f"https://github.com/author/repo/tree/main/{NESTED}", None, "HEAD", "other", 400),
    ),
)
def test_source_urls(
    url: str, skill: str | None, ref: str, path: str | None, expected: GitHubSkillSource | int
) -> None:
    result: Final = parse_skill_source(url, skill=skill, ref=ref, path=path)
    assert (result.status if isinstance(result, SkillImportError) else result) == expected


@dataclass(frozen=True, slots=True)
class DownloadStream(httpx.AsyncByteStream):
    overflow: bool

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"a" * MAX_IMPORT_BYTES
        if self.overflow:
            yield b"!"
            pytest.fail("The download kept reading after exceeding the byte limit")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "status"),
    (
        ("bounded", None),
        ("overflow", 413),
        ("redirect", 422),
        ("http-error", 422),
        ("timeout", 502),
    ),
)
async def test_public_download_transport(mode: str, status: int | None) -> None:
    credentials: Final = {
        "Authorization": "Bearer unit-secret",
        "Proxy-Authorization": "Basic unit-secret",
        "X-API-Key": "unit-secret",
        "Cookie": "session=unit-secret",
    }

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == "https://codeload.github.com/author/repo/zip/release%2Fv2"
        assert not frozenset(key.lower() for key in credentials).intersection(request.headers)
        if mode == "timeout":
            raise httpx.ReadTimeout("simulated timeout", request=request)
        return httpx.Response(
            307 if mode == "redirect" else 404 if mode == "http-error" else 200,
            headers={"Location": "https://untrusted.example/private", "Content-Length": "1"},
            stream=DownloadStream(mode == "overflow"),
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond),
        headers=credentials,
        auth=httpx.BasicAuth("unit-user", "unit-secret"),
        follow_redirects=True,
        trust_env=False,
    ) as client:
        result: Final = await fetch_skill_source(GitHubSkillSource("author", "repo", "release/v2", None, None), client)
    if status is None:
        assert isinstance(result, bytes)
        actual: Final = (len(result), hashlib.sha256(result).hexdigest())
        expected: Final = (MAX_IMPORT_BYTES, hashlib.sha256(b"a" * MAX_IMPORT_BYTES).hexdigest())
        assert actual == expected
    else:
        assert isinstance(result, SkillImportError) and result.status == status


@pytest.mark.parametrize(
    ("skill", "path", "root_name", "expected"),
    (
        (None, "", b"root", "root"),
        (None, "/", b"root", "root"),
        (None, "SKILL.md", b"root", 422),
        (None, NESTED, b"root", "pdf-summarizer"),
        ("pdf-summarizer", None, b"root", "pdf-summarizer"),
        ("pdf-summarizer", f"/{NESTED}/", b"pdf-summarizer", "pdf-summarizer"),
        (None, None, b"root", 422),
        ("missing", None, b"root", 422),
        ("pdf-summarizer", "", b"root", 422),
        ("pdf-summarizer", None, b"pdf-summarizer", 422),
        (None, "", None, 422),
    ),
)
def test_repository_selection(
    skill: str | None, path: str | None, root_name: bytes | None, expected: str | int
) -> None:
    root: Final = (("repo/SKILL.md", MANIFEST.replace(b"pdf-summarizer", root_name)),) if root_name is not None else ()
    result: Final = select_imported_skill(
        repository_zip(root + ((f"repo/{NESTED}/SKILL.md", MANIFEST),)),
        GitHubSkillSource("author", "repo", "HEAD", skill, path),
    )
    assert (result.status if isinstance(result, SkillImportError) else result.declared_name) == expected


@pytest.mark.parametrize(
    ("blob_path", "expected_guide"),
    (
        ("SKILL.md", b"Root PDF guide"),
        ("skills/pdf%2Dsummarizer/SKILL.md", b"Nested PDF guide"),
    ),
)
def test_blob_url_selects_its_directory_among_matching_skill_names(blob_path: str, expected_guide: bytes) -> None:
    source: Final = parse_skill_source(
        f"https://github.com/author/repo/blob/release%2Fv2/{blob_path}",
        skill="pdf-summarizer",
        ref="HEAD",
        path=None,
    )
    assert isinstance(source, GitHubSkillSource)
    assert source.archive_url == "https://codeload.github.com/author/repo/zip/release%2Fv2"
    content: Final = repository_zip(
        (
            ("repo/SKILL.md", MANIFEST),
            ("repo/references/guide.md", b"Root PDF guide"),
            (f"repo/{NESTED}/SKILL.md", MANIFEST),
            (f"repo/{NESTED}/references/guide.md", b"Nested PDF guide"),
        )
    )
    result: Final = select_imported_skill(content, source)
    assert not isinstance(result, SkillImportError)
    with zipfile.ZipFile(io.BytesIO(result.content)) as archive:
        assert archive.read("SKILL.md") == MANIFEST
        assert archive.read("references/guide.md") == expected_guide


def test_corrupt_manifest_compression_returns_an_import_error() -> None:
    content: Final = repository_zip(((f"repo/{NESTED}/SKILL.md", MANIFEST),))
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        entry: Final = archive.infolist()[0]
        filename_size, extra_size = struct.unpack_from("<HH", content, entry.header_offset + 26)
        offset: Final = entry.header_offset + 30 + filename_size + extra_size
        invalid: Final = content[:offset] + b"\xff" * entry.compress_size + content[offset + entry.compress_size :]
    result: Final = select_imported_skill(invalid, SOURCE)
    assert isinstance(result, SkillImportError) and result.status == 422


@pytest.mark.parametrize(
    ("violation", "expected"),
    (
        ("path", 422),
        ("inside-link", 422),
        ("outside-link", "pdf-summarizer"),
        ("entries", 413),
        ("unpacked-bytes", 413),
    ),
)
def test_repository_validation_scope(violation: str, expected: str | int) -> None:
    paths: Final = {"path": "repo/../escape", "inside-link": f"repo/{NESTED}/run.sh"}
    entry: Final = zipfile.ZipInfo(paths.get(violation, "repo/CLAUDE.md"))
    entry.create_system = 3
    entry.external_attr = ((stat.S_IFLNK if violation.endswith("-link") else stat.S_IFREG) | 0o644) << 16
    payload: Final = b"x" * (MAX_ARCHIVE_UNPACKED_BYTES if violation == "unpacked-bytes" else 1)
    extra: Final = (
        tuple((f"repo/unrelated/{index}", b"x") for index in range(MAX_ARCHIVE_ENTRIES))
        if violation == "entries"
        else ((entry, payload),)
    )
    result: Final = select_imported_skill(repository_zip(((f"repo/{NESTED}/SKILL.md", MANIFEST),) + extra), SOURCE)
    assert (result.status if isinstance(result, SkillImportError) else result.declared_name) == expected


@pytest.mark.parametrize(("violation", "status"), (("path", 422), ("symlink", 422), ("manifest-bytes", 422)))
def test_candidate_metadata_is_validated_before_manifest_decompression(
    violation: str, status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry: Final = zipfile.ZipInfo(
        "repo/../pdf-summarizer/SKILL.md" if violation == "path" else f"repo/{NESTED}/SKILL.md"
    )
    entry.create_system = 3
    entry.external_attr = ((stat.S_IFLNK if violation == "symlink" else stat.S_IFREG) | 0o644) << 16
    content: Final = repository_zip(
        ((entry, b"x" * (MAX_SKILL_MANIFEST_BYTES + 1) if violation == "manifest-bytes" else MANIFEST),)
    )

    def reject_decompression(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail("Invalid candidate metadata reached the decompressor before rejection")

    monkeypatch.setattr(zlib, "decompressobj", reject_decompression)
    result: Final = select_imported_skill(content, SOURCE)
    assert isinstance(result, SkillImportError) and result.status == status


@pytest.mark.parametrize(
    ("url", "git_host", "expected"),
    (
        (
            "https://ghe.internal:8443/author/repo",
            "github",
            GitHubSkillSource("author", "repo", "HEAD", None, None, "ghe.internal", "github", "", 8443),
        ),
        (
            "https://ghe.internal/author/repo/tree/main/skills/pdf-summarizer",
            "github",
            GitHubSkillSource("author", "repo", "main", None, NESTED, "ghe.internal", "github", ""),
        ),
        ("https://github.com/author/repo", "gitlab", 400),
        ("https://skills.sh/author/repo/pdf-summarizer", "gitlab", 400),
        ("https://gitlab.com/team/repo", "github", 400),
        ("https://gitlab.local/team/repo/-/tree/main/skills/pdf-summarizer", "github", 400),
    ),
)
def test_git_host_override_and_validation(url: str, git_host: SkillHostKind, expected: GitHubSkillSource | int) -> None:
    result: Final = parse_skill_source(url, skill=None, ref="HEAD", path=None, git_host=git_host)
    assert (result.status if isinstance(result, SkillImportError) else result) == expected


@pytest.mark.asyncio
async def test_local_gitlab_download_requires_allowlist_and_works_with_or_without_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source: Final = parse_skill_source("https://gitlab.local:8443/team/sub/skills", skill=None, ref="HEAD", path=None)
    assert isinstance(source, GitHubSkillSource)
    assert source.archive_url == "https://gitlab.local:8443/api/v4/projects/team%2Fsub%2Fskills/repository/archive.zip"

    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, *args, **kwargs: [
            (url_utils.socket.AF_INET, url_utils.socket.SOCK_STREAM, 6, "", ("10.0.0.5", 0))
        ],
    )
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])

    seen: list[httpx.Request] = []
    archive_bytes: Final = repository_zip((("skills-main/SKILL.md", MANIFEST),))

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=archive_bytes)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as client:
        blocked: Final = await fetch_skill_source(source, client)
        assert isinstance(blocked, SkillImportError) and blocked.status == 400
        assert "user_url_allowed_hosts" in blocked.message
        assert seen == []

        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["gitlab.local"])
        unauthenticated: Final = await fetch_skill_source(source, client)
        assert unauthenticated == archive_bytes
        assert "private-token" not in seen[-1].headers
        assert seen[-1].headers["host"] == "gitlab.local:8443"

        test_token: Final = SecretStr("unit-test-" + "gitlab-read-token")
        authenticated: Final = await fetch_skill_source(source, client, test_token)
        assert authenticated == archive_bytes
        assert seen[-1].headers["private-token"] == test_token.get_secret_value()


@pytest.mark.asyncio
async def test_github_authenticated_download_strips_auth_on_cross_origin_redirect() -> None:
    source: Final = GitHubSkillSource("author", "repo", "main", None, None)
    test_token: Final = SecretStr("unit-test-" + "github-read-token")
    seen: list[httpx.Request] = []
    archive_bytes: Final = repository_zip((("repo-main/SKILL.md", MANIFEST),))

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if str(request.url) == "https://api.github.com/repos/author/repo/zipball/main":
            return httpx.Response(302, headers={"Location": "https://codeload.github.com/author/repo/legacy.zip/main"})
        return httpx.Response(200, content=archive_bytes)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as client:
        result: Final = await fetch_skill_source(source, client, test_token)
    assert result == archive_bytes
    assert len(seen) == 2
    assert seen[0].headers["authorization"] == f"Bearer {test_token.get_secret_value()}"
    assert "authorization" not in seen[1].headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_status", "has_token", "expected_status"),
    (
        (401, True, 401),
        (403, True, 401),
        (404, True, 404),
        (404, False, 422),
    ),
)
async def test_download_error_status_never_leaks_access_token(
    upstream_status: int, has_token: bool, expected_status: int
) -> None:
    source: Final = parse_skill_source("https://gitlab.com/team/skills", skill=None, ref="main", path=None)
    assert isinstance(source, GitHubSkillSource)
    test_token: Final = SecretStr("unit-test-" + "never-leak-value") if has_token else None

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(upstream_status, text="upstream denied")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as client:
        result: Final = await fetch_skill_source(source, client, test_token)
    assert isinstance(result, SkillImportError)
    assert result.status == expected_status
    if test_token is not None:
        assert test_token.get_secret_value() not in result.message


@pytest.mark.asyncio
async def test_custom_host_https_pins_validated_ip_when_ssl_verify_env_is_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source: Final = parse_skill_source("https://git.public.example/team/skills", skill=None, ref="HEAD", path=None)
    assert isinstance(source, GitHubSkillSource)
    monkeypatch.setattr(litellm, "ssl_verify", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setenv("SSL_VERIFY", "false")
    monkeypatch.setattr(
        "litellm.litellm_core_utils.url_utils.socket.getaddrinfo",
        lambda host, port, proto=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
    )
    seen: list[httpx.Request] = []
    archive_bytes: Final = repository_zip((("skills-main/SKILL.md", MANIFEST),))

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=archive_bytes)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as client:
        result: Final = await fetch_skill_source(source, client)
    assert result == archive_bytes
    assert len(seen) == 1
    assert str(seen[0].url) == "https://93.184.216.34/api/v4/projects/team%2Fskills/repository/archive.zip"
    assert seen[0].headers["host"] == "git.public.example"
    assert seen[0].extensions["sni_hostname"] == "git.public.example"


def test_read_import_source_reads_structured_and_legacy_origin_manifests() -> None:
    structured: Final = read_import_source(
        {
            "agent_skill": {
                "name": "pdf-summarizer",
                "description": "Summarize PDFs.",
                "digest": "sha256:abc",
                "origin": "https://gitlab.local/team/skills",
                "import_source": {
                    "url": "https://gitlab.local/team/skills",
                    "ref": "v1.0.0",
                    "path": NESTED,
                    "git_host": "gitlab",
                },
            }
        }
    )
    assert structured == SkillImportSource(
        url="https://gitlab.local/team/skills",
        ref="v1.0.0",
        path=NESTED,
        git_host="gitlab",
    )

    legacy_repo: Final = read_import_source(
        {
            "agent_skill": {
                "name": "pdf-summarizer",
                "description": "Summarize PDFs.",
                "digest": "sha256:abc",
                "origin": "https://github.com/author/repo",
            }
        }
    )
    assert legacy_repo == SkillImportSource(url="https://github.com/author/repo", skill="pdf-summarizer")

    legacy_browser: Final = read_import_source(
        {
            "agent_skill": {
                "name": "pdf-summarizer",
                "description": "Summarize PDFs.",
                "digest": "sha256:abc",
                "origin": "https://gitlab.local/team/repo/-/tree/main/skills/pdf-summarizer",
            }
        }
    )
    assert legacy_browser == SkillImportSource(
        url="https://gitlab.local/team/repo/-/tree/main/skills/pdf-summarizer",
        skill=None,
    )

    assert read_import_source({"agent_skill": {"name": "pdf-summarizer", "origin": None}}) is None
    assert read_import_source({}) is None


def test_resolve_refresh_source_handles_ref_override_for_repo_and_browser_urls() -> None:
    repo_source: Final = SkillImportSource(
        url="https://gitlab.local:8443/team/sub/skills",
        ref="main",
        path=NESTED,
        git_host="gitlab",
    )
    resolved_same: Final = resolve_refresh_source(repo_source)
    assert not isinstance(resolved_same, SkillImportError)
    parsed_same, stored_same = resolved_same
    assert parsed_same.ref == "main" and stored_same == repo_source

    resolved_override: Final = resolve_refresh_source(repo_source, "v2.0.0")
    assert not isinstance(resolved_override, SkillImportError)
    parsed_override, stored_override = resolved_override
    assert parsed_override.ref == "v2.0.0"
    assert stored_override == SkillImportSource(
        url="https://gitlab.local:8443/team/sub/skills",
        ref="v2.0.0",
        path=NESTED,
        git_host="gitlab",
    )

    browser_source: Final = SkillImportSource(
        url="https://gitlab.local/team/repo/-/tree/main/skills/pdf-summarizer",
    )
    resolved_browser: Final = resolve_refresh_source(browser_source, "release-2")
    assert not isinstance(resolved_browser, SkillImportError)
    parsed_browser, stored_browser = resolved_browser
    assert parsed_browser.ref == "release-2" and parsed_browser.path == NESTED
    assert stored_browser == SkillImportSource(
        url="https://gitlab.local/team/repo",
        ref="release-2",
        path=NESTED,
        git_host="gitlab",
    )

    invalid_ref: Final = resolve_refresh_source(repo_source, "../bad ref")
    assert isinstance(invalid_ref, SkillImportError) and invalid_ref.status == 400

    legacy_ghe: Final = SkillImportSource(url="https://ghe.corp.example/org/skills", skill="pdf-summarizer")
    resolved_ghe: Final = resolve_refresh_source(legacy_ghe, git_host_override="github")
    assert not isinstance(resolved_ghe, SkillImportError)
    parsed_ghe, stored_ghe = resolved_ghe
    assert parsed_ghe.kind == "github"
    assert "/api/v3/repos/org/skills/zipball/" in parsed_ghe.archive_url
    assert stored_ghe.git_host == "github"


def test_parse_skill_sources_enumerates_browser_ref_splits_and_bounds_depth() -> None:
    tree_sources: Final = parse_skill_sources(
        f"https://gitlab.com/team/sub/repo/-/tree/release/v2/{NESTED}",
        skill=None,
        ref="HEAD",
        path=None,
    )
    assert not isinstance(tree_sources, SkillImportError)
    assert [(s.ref, s.path) for s in tree_sources] == [
        ("release", f"v2/{NESTED}"),
        ("release/v2", NESTED),
        ("release/v2/skills", "pdf-summarizer"),
        (f"release/v2/{NESTED}", ""),
    ]

    blob_sources: Final = parse_skill_sources(
        f"https://github.com/author/repo/blob/release/v2/{NESTED}/SKILL.md",
        skill="pdf-summarizer",
        ref="HEAD",
        path=None,
    )
    assert not isinstance(blob_sources, SkillImportError)
    assert [(s.ref, s.path) for s in blob_sources] == [
        ("release", f"v2/{NESTED}"),
        ("release/v2", NESTED),
        ("release/v2/skills", "pdf-summarizer"),
        (f"release/v2/{NESTED}", ""),
    ]

    deep_segments: Final = "/".join(f"s{i}" for i in range(MAX_BROWSER_REF_SEGMENTS + 4))
    deep_sources: Final = parse_skill_sources(
        f"https://github.com/author/repo/tree/{deep_segments}",
        skill=None,
        ref="HEAD",
        path=None,
    )
    assert not isinstance(deep_sources, SkillImportError)
    assert len(deep_sources) == MAX_BROWSER_REF_SEGMENTS

    invalid_tail: Final = parse_skill_sources(
        "https://github.com/author/repo/tree/main/../skills",
        skill=None,
        ref="HEAD",
        path=None,
    )
    assert not isinstance(invalid_tail, SkillImportError)
    assert [(s.ref, s.path) for s in invalid_tail] == [("main", "../skills")]


@pytest.mark.asyncio
async def test_import_skill_archive_resolves_tag_prefix_collision_to_slash_branch() -> None:
    sources: Final = parse_skill_sources(
        f"https://github.com/author/repo/tree/release/v2/{NESTED}",
        skill=None,
        ref="HEAD",
        path=None,
    )
    assert not isinstance(sources, SkillImportError)
    tag_zip: Final = repository_zip((("repo-release/other/SKILL.md", MANIFEST),))
    branch_zip: Final = repository_zip(
        (
            (f"repo-release-v2/{NESTED}/SKILL.md", MANIFEST),
            (f"repo-release-v2/{NESTED}/references/guide.md", b"From release/v2"),
        )
    )
    seen: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if str(request.url).endswith("/zip/release"):
            return httpx.Response(200, content=tag_zip)
        if str(request.url).endswith("/zip/release%2Fv2"):
            return httpx.Response(200, content=branch_zip)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as client:
        result: Final = await import_skill_archive(sources, client)
    assert not isinstance(result, SkillImportError)
    assert seen == [
        "https://codeload.github.com/author/repo/zip/release",
        "https://codeload.github.com/author/repo/zip/release%2Fv2",
    ]
    with zipfile.ZipFile(io.BytesIO(result.content)) as archive:
        assert archive.read("references/guide.md") == b"From release/v2"


@pytest.mark.asyncio
async def test_import_skill_archive_preserves_selection_error_over_later_404s() -> None:
    sources: Final = parse_skill_sources(
        "https://github.com/author/repo/tree/main/skills/missing",
        skill=None,
        ref="HEAD",
        path=None,
    )
    assert not isinstance(sources, SkillImportError)
    main_zip: Final = repository_zip(((f"repo-main/{NESTED}/SKILL.md", MANIFEST),))

    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/zip/main"):
            return httpx.Response(200, content=main_zip)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as client:
        result: Final = await import_skill_archive(sources, client)
    assert isinstance(result, SkillImportError)
    assert result.status == 422
    assert "Select exactly one skill" in result.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_status", "has_token", "expected_status"),
    (
        (401, True, 401),
        (403, True, 401),
        (500, False, 422),
    ),
)
async def test_import_skill_archive_stops_immediately_on_non_404_errors(
    upstream_status: int, has_token: bool, expected_status: int
) -> None:
    sources: Final = parse_skill_sources(
        f"https://gitlab.com/team/repo/-/tree/release/v2/{NESTED}",
        skill=None,
        ref="HEAD",
        path=None,
    )
    assert not isinstance(sources, SkillImportError)
    token: Final = SecretStr("unit-test-" + "stop-on-error-token") if has_token else None
    seen: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(upstream_status, text="error")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as client:
        result: Final = await import_skill_archive(sources, client, token)
    assert isinstance(result, SkillImportError)
    assert result.status == expected_status
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_import_skill_archive_falls_back_past_oversized_or_invalid_prefix_ref() -> None:
    sources: Final = parse_skill_sources(
        f"https://github.com/author/repo/tree/release/v2/{NESTED}",
        skill=None,
        ref="HEAD",
        path=None,
    )
    assert not isinstance(sources, SkillImportError)
    valid_zip: Final = repository_zip(((f"repo-release-v2/{NESTED}/SKILL.md", MANIFEST),))
    oversized_body: Final = b"x" * (MAX_IMPORT_BYTES + 1)

    def respond_oversized(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/zip/release"):
            return httpx.Response(200, content=oversized_body)
        if str(request.url).endswith("/zip/release%2Fv2"):
            return httpx.Response(200, content=valid_zip)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_oversized), trust_env=False) as client:
        oversized_result: Final = await import_skill_archive(sources, client)
    assert not isinstance(oversized_result, SkillImportError)
    with zipfile.ZipFile(io.BytesIO(oversized_result.content)) as archive:
        assert archive.read("SKILL.md") == MANIFEST

    def respond_corrupt(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/zip/release"):
            return httpx.Response(200, content=b"not-a-zip")
        if str(request.url).endswith("/zip/release%2Fv2"):
            return httpx.Response(200, content=valid_zip)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_corrupt), trust_env=False) as client:
        corrupt_result: Final = await import_skill_archive(sources, client)
    assert not isinstance(corrupt_result, SkillImportError)
    with zipfile.ZipFile(io.BytesIO(corrupt_result.content)) as archive:
        assert archive.read("SKILL.md") == MANIFEST

    def respond_oversized_only(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/zip/release"):
            return httpx.Response(200, content=oversized_body)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond_oversized_only), trust_env=False) as client:
        preserved: Final = await import_skill_archive(sources, client)
    assert isinstance(preserved, SkillImportError)
    assert preserved.status == 413


@pytest.mark.asyncio
@pytest.mark.parametrize("second_probe_error", ("403", "500", "connect_error"))
async def test_import_skill_archive_preserves_archive_error_over_later_non_404_probe_errors(
    second_probe_error: str,
) -> None:
    sources: Final = parse_skill_sources(
        "https://gitlab.com/team/repo/-/tree/main/skills/missing",
        skill=None,
        ref="HEAD",
        path=None,
    )
    assert not isinstance(sources, SkillImportError)
    main_zip: Final = repository_zip(((f"repo-main/{NESTED}/SKILL.md", MANIFEST),))
    token: Final = SecretStr("unit-test-" + "preserve-archive-error-token")

    def respond(request: httpx.Request) -> httpx.Response:
        if "sha=main" in str(request.url) and "sha=main%2F" not in str(request.url):
            return httpx.Response(200, content=main_zip)
        if second_probe_error == "403":
            return httpx.Response(403, text="forbidden")
        if second_probe_error == "500":
            return httpx.Response(500, text="server error")
        raise httpx.ConnectTimeout("timed out")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as client:
        result: Final = await import_skill_archive(sources, client, token)
    assert isinstance(result, SkillImportError)
    assert result.status == 422
    assert "Select exactly one skill" in result.message
