import asyncio
import io
import stat
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final
from unittest.mock import patch

import httpx
import pytest
from pydantic import ValidationError

from litellm.proxy._types import LiteLLM_MCPServerTable, NewMCPServerRequest, UpdateMCPServerRequest
from litellm.proxy.mcp_server import linked_skills
from litellm.proxy.mcp_server.linked_skills import (
    REFRESH_SECONDS,
    RETRY_SECONDS,
    LinkedSkills,
    SkillSource,
    download_archive,
    read_linked_skills,
    skill_source,
)
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.mcp_server.skills import MAX_SKILL_FILES, LoadedSkill

LINK: Final = "https://example.com/skills.zip"


def _manifest(name: str) -> str:
    return f"---\nname: {name}\ndescription: How to use {name}\n---\n\nFollow the steps\n"


def _zip(files: Mapping[str, str], links: Mapping[str, str] | None = None) -> bytes:
    buffer: Final = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path, content in files.items():
            archive.writestr(path, content)
        for path, target in (links or {}).items():
            info = zipfile.ZipInfo(path)
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, target)
    return buffer.getvalue()


def _uris(skills: tuple[LoadedSkill, ...]) -> list[str]:
    return [skill.entry.uri for skill in skills]


def _read(content: bytes, source: SkillSource = SkillSource(LINK)) -> list[str]:
    return _uris(read_linked_skills(content, source, "orders"))


class _Site:
    def __init__(self, *answers: bytes | Exception) -> None:
        self.answers: Final = list(answers)
        self.requested: Final[list[str]] = []
        self.now = 0.0

    async def download(self, url: str) -> bytes:
        self.requested.append(url)
        await asyncio.sleep(0)
        answer: Final = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def skills(self) -> LinkedSkills:
        return LinkedSkills(download=self.download, clock=lambda: self.now)


async def _settle() -> None:
    pending: Final = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    await asyncio.gather(*pending)


@pytest.mark.parametrize(
    ("link", "expected"),
    [
        (LINK, SkillSource(LINK)),
        ("https://github.com/acme/api", SkillSource("https://codeload.github.com/acme/api/zip/HEAD", ())),
        ("https://github.com/acme/api.git", SkillSource("https://codeload.github.com/acme/api/zip/HEAD", ())),
        ("https://github.com/acme/api/tree/v1", SkillSource("https://codeload.github.com/acme/api/zip/v1", ())),
        (
            "https://github.com/acme/api/tree/main/docs/my%20skills/",
            SkillSource("https://codeload.github.com/acme/api/zip/main", ("docs", "my skills")),
        ),
        (
            "https://github.com/acme/api/blob/main/skills/refund/SKILL.md",
            SkillSource("https://codeload.github.com/acme/api/zip/main", ("skills", "refund")),
        ),
        (
            "https://github.com/acme/api/archive/main.zip",
            SkillSource("https://github.com/acme/api/archive/main.zip"),
        ),
        ("https://github.com.evil.example/acme/api", SkillSource("https://github.com.evil.example/acme/api")),
    ],
)
def test_github_links_become_an_archive_and_a_folder(link: str, expected: SkillSource) -> None:
    assert skill_source(link) == expected


def test_a_zip_serves_every_skill_folder_with_its_files() -> None:
    content: Final = _zip(
        {
            "README.md": "hi",
            "skills/refund/SKILL.md": _manifest("refund"),
            "skills/refund/references/policy.md": "30 days",
            "skills/refund/examples/nested/SKILL.md": _manifest("nested"),
            "skills/refund/.git/config": "hidden",
            "ship/SKILL.md": _manifest("ship"),
            "__MACOSX/ship/SKILL.md": "junk",
        }
    )
    skills: Final = read_linked_skills(content, SkillSource(LINK), "orders")
    assert _uris(skills) == ["skill://orders/refund/SKILL.md", "skill://orders/ship/SKILL.md"]
    assert dict(skills[0].files) == {
        "skill://orders/refund/SKILL.md": _manifest("refund").encode(),
        "skill://orders/refund/references/policy.md": b"30 days",
        "skill://orders/refund/examples/nested/SKILL.md": _manifest("nested").encode(),
    }


@pytest.mark.parametrize("folder", [("skills",), ("skills", "refund")])
def test_a_repository_link_reads_only_its_folder(folder: tuple[str, ...]) -> None:
    content: Final = _zip(
        {
            "api-main/skills/refund/SKILL.md": _manifest("refund"),
            "api-main/skills-old/gone/SKILL.md": _manifest("gone"),
            "api-main/other/SKILL.md": _manifest("other"),
        }
    )
    assert _read(content, SkillSource(LINK, folder)) == ["skill://orders/refund/SKILL.md"]


@pytest.mark.parametrize(
    "bad",
    [
        _zip({"good/SKILL.md": _manifest("good"), "bad/SKILL.md": _manifest("other-name")}),
        _zip({"good/SKILL.md": _manifest("good"), "bad/SKILL.md": _manifest("bad")}, {"bad/key": "/etc/passwd"}),
        _zip(
            {
                "good/SKILL.md": _manifest("good"),
                "bad/SKILL.md": _manifest("bad"),
                **{f"bad/{number}": "" for number in range(MAX_SKILL_FILES)},
            }
        ),
        _zip({"good/SKILL.md": _manifest("good"), "more/good/SKILL.md": _manifest("good")}),
    ],
    ids=["wrong-name", "link", "too-many-files", "same-name"],
)
def test_a_bad_skill_is_skipped_and_the_rest_load(bad: bytes) -> None:
    assert _read(bad) == ["skill://orders/good/SKILL.md"]


def test_an_archive_that_unpacks_too_large_is_refused() -> None:
    content: Final = _zip({"a/SKILL.md": _manifest("a"), "a/big": "x" * 2000})
    with (
        patch.object(
            linked_skills, "MAX_LINKED_BYTES", 1000
        ),  # test-quality-ok: a real 64 MiB archive is slow to build
        pytest.raises(ValueError, match="more than 1000 bytes"),
    ):
        _read(content)


async def test_skills_are_downloaded_once_then_refreshed_in_the_background() -> None:
    site: Final = _Site(_zip({"old/SKILL.md": _manifest("old")}), _zip({"new/SKILL.md": _manifest("new")}))
    skills: Final = site.skills()
    first, second = await asyncio.gather(skills.get("id", LINK, "orders"), skills.get("id", LINK, "orders"))
    assert _uris(first) == _uris(second) == ["skill://orders/old/SKILL.md"]
    assert site.requested == [LINK]

    site.now = REFRESH_SECONDS
    assert _uris(await skills.get("id", LINK, "orders")) == ["skill://orders/old/SKILL.md"]
    await _settle()
    assert _uris(await skills.get("id", LINK, "orders")) == ["skill://orders/new/SKILL.md"]
    assert site.requested == [LINK, LINK]


async def test_a_failed_refresh_keeps_the_old_skills() -> None:
    site: Final = _Site(_zip({"old/SKILL.md": _manifest("old")}), httpx.ConnectError("down"))
    skills: Final = site.skills()
    await skills.get("id", LINK, "orders")
    site.now = REFRESH_SECONDS
    await skills.get("id", LINK, "orders")
    await _settle()
    assert _uris(await skills.get("id", LINK, "orders")) == ["skill://orders/old/SKILL.md"]


@pytest.mark.parametrize("failure", [httpx.ConnectError("down"), b"<html>not a zip</html>", _zip({"README.md": ""})])
async def test_a_link_that_does_not_work_serves_nothing_and_is_tried_again_later(failure: bytes | Exception) -> None:
    site: Final = _Site(failure, _zip({"fixed/SKILL.md": _manifest("fixed")}))
    skills: Final = site.skills()
    assert await skills.get("id", LINK, "orders") == ()
    assert await skills.get("id", LINK, "orders") == ()
    assert len(site.requested) == 1
    site.now = RETRY_SECONDS
    await skills.get("id", LINK, "orders")
    await _settle()
    assert _uris(await skills.get("id", LINK, "orders")) == ["skill://orders/fixed/SKILL.md"]


async def test_a_changed_link_does_not_serve_the_old_skills() -> None:
    site: Final = _Site(_zip({"old/SKILL.md": _manifest("old")}), _zip({"new/SKILL.md": _manifest("new")}))
    skills: Final = site.skills()
    await skills.get("id", LINK, "orders")
    changed: Final = await skills.get("id", "https://example.com/other.zip", "orders")
    assert _uris(changed) == ["skill://orders/new/SKILL.md"]


async def test_a_failure_does_not_log_the_token_in_the_link(caplog: pytest.LogCaptureFixture) -> None:
    link: Final = "https://example.com/skills.zip?token=hunter2"
    request: Final = httpx.Request("GET", link)
    missing: Final = httpx.HTTPStatusError(f"404 for {link}", request=request, response=httpx.Response(404))
    with caplog.at_level("WARNING"):
        await _Site(missing).skills().get("id", link, "orders")
    assert "HTTP 404" in caplog.text
    assert "hunter2" not in caplog.text


@pytest.mark.parametrize("link", ["http://127.0.0.1/skills.zip", "http://169.254.169.254/latest/meta-data"])
async def test_an_internal_address_is_refused(link: str) -> None:
    with pytest.raises(ValueError, match=r"blocked|private|internal|not allowed"):
        await download_archive(link)


@pytest.mark.parametrize("path", ["/etc/skills", "./skills", "file:///etc/skills", "https://"])
def test_the_api_rejects_anything_but_a_link(path: str) -> None:
    with pytest.raises(ValidationError, match="skills_url must be"):
        NewMCPServerRequest(url="https://example.com", spec_path="https://example.com/o.json", skills_url=path)
    with pytest.raises(ValidationError, match="skills_url must be"):
        UpdateMCPServerRequest(server_id="id", url="https://example.com", skills_url=path)


def test_a_blank_link_clears_the_field() -> None:
    update: Final = UpdateMCPServerRequest(server_id="id", url="https://example.com", skills_url="  ")
    assert update.model_dump(exclude_unset=True)["skills_url"] is None


async def test_a_database_server_keeps_its_link_and_serves_its_skills() -> None:
    site: Final = _Site(_zip({"refund/SKILL.md": _manifest("refund")}))
    manager: Final = MCPServerManager(linked_skills=site.skills())
    row: Final = LiteLLM_MCPServerTable(
        server_id="id",
        server_name="orders",
        alias="orders",
        transport="http",
        url="https://example.com",
        spec_path="https://example.com/openapi.json",
        skills_url=LINK,
    )
    server: Final = await manager.build_mcp_server_from_table(row)
    assert manager.build_mcp_server_table(server).skills_url == LINK
    assert _uris(await manager.skills_for_server(server)) == ["skill://orders/refund/SKILL.md"]
    assert await manager.skills_for_server(server.model_copy(update={"spec_path": None})) == ()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"skills_url": "./skills"}, "skills_url must be"),
        ({"skills_url": LINK, "skills_path": "./skills"}, "not both"),
        ({"skills_url": LINK, "spec_path": None}, "requires spec_path"),
    ],
)
async def test_a_bad_link_in_the_config_fails_startup(
    tmp_path: Path, overrides: Mapping[str, str | None], message: str
) -> None:
    (tmp_path / "openapi.json").write_text('{"openapi":"3.0.3","info":{"title":"o","version":"1"},"paths":{}}')
    config: Final = {"url": "https://example.com", "spec_path": str(tmp_path / "openapi.json"), **overrides}
    with pytest.raises(ValueError, match=f"'orders'.*{message}"):
        await MCPServerManager().load_servers_from_config({"orders": config})
