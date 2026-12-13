import io
import zipfile
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from litellm.models.plugin_upload import PluginPublication, PluginPublicationBase, PluginSnapshot
from litellm.proxy.discovery_endpoints.skill_hub_sync import (
    SKILL_HUB_SYNC_JOB_ID,
    SkillHubSync,
    initialize_skill_hub_sync,
    resolve_sync_access_token,
    skill_hub_sync_settings,
)
from litellm.proxy.discovery_endpoints.skill_import import (
    GitHubSkillSource,
    extract_imported_skills,
)
from litellm.types.proxy.skill_hub_sync import SkillHubSyncSettings

DOCX_V1: Final = b"---\nname: docx\ndescription: Read and write Word documents.\nmetadata:\n  version: 1.0.0\n---\n\nInitial docx instructions.\n"
DOCX_V2: Final = b"---\nname: docx\ndescription: Read and write Word documents with tables.\nmetadata:\n  version: 1.1.0\n---\n\nUpdated docx instructions with table helpers.\n"
INCIDENT_V1: Final = b"---\nname: incident-review\ndescription: Run a post-incident review.\nmetadata:\n  version: 1.0.0\n---\n\nReview timeline and root cause.\n"
COMMIT_SHA_1: Final = "4a8f12b000000000000000000000000000000001"
COMMIT_SHA_2: Final = "9c2e71f000000000000000000000000000000002"


def _repo_zip(
    entries: tuple[tuple[str, bytes], ...],
    *,
    comment: bytes = b"",
) -> bytes:
    buffer: Final = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.comment = comment
        for name, content in entries:
            archive.writestr(name, content, compress_type=zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


class _MemoryConfigDelegate:
    def __init__(self) -> None:
        self.rows: dict[str, object] = {}

    async def find_unique(self, *, where: Mapping[str, str]) -> object | None:
        param_name: Final = where["param_name"]
        if param_name not in self.rows:
            return None
        value: Final = self.rows[param_name]
        return type("_Record", (), {"param_value": value})()

    async def upsert(
        self,
        *,
        where: Mapping[str, str],
        data: Mapping[str, Mapping[str, object]],
    ) -> object:
        param_name: Final = where["param_name"]
        payload: Final = data["update"]["param_value"]
        self.rows[param_name] = payload
        return type("_Record", (), {"param_value": payload})()


class _FakePrismaClient:
    def __init__(self) -> None:
        self.litellm_config: Final = _MemoryConfigDelegate()
        self.db: Final = type(
            "_Db",
            (),
            {
                "litellm_config": self.litellm_config,
                "litellm_claudecodeplugintable": object(),
                "litellm_claudecodepluginupload": object(),
                "litellm_claudecodeplugindownload": object(),
                "litellm_claudecodepluginversion": object(),
            },
        )()
        self.writer_db: Final = self.db


class _MemoryUploadRepo:
    def __init__(self) -> None:
        self.skills: dict[str, PluginSnapshot] = {}
        self.versions: dict[str, list[str]] = {}

    async def get_plugin(self, name: str) -> PluginSnapshot | None:
        return self.skills.get(name)

    async def publish(
        self,
        publication: PluginPublication,
        expected: PluginPublicationBase | None = None,
    ) -> PluginSnapshot:
        existing: Final = self.skills.get(publication.name)
        now: Final = datetime(2026, 12, 13, 12, 0 if existing is None else 15, tzinfo=timezone.utc)
        version_str: Final = publication.version or (existing.version if existing is not None else "1.0.0")
        row: Final = PluginSnapshot(
            id=existing.id if existing is not None else f"id-{publication.name}",
            name=publication.name,
            version=version_str,
            description=publication.description,
            manifest=dict(publication.manifest),
            created_at=existing.created_at if existing is not None else now,
            updated_at=now,
            created_by=publication.created_by,
            enabled=True,
        )
        self.skills[publication.name] = row
        self.versions.setdefault(publication.name, []).append(version_str)
        return row


class _FakePodLockManager:
    def __init__(self, *, allow_lock: bool = True) -> None:
        self.allow_lock: Final = allow_lock
        self.redis_cache: Final = object()
        self.acquired: list[str] = []
        self.released: list[str] = []

    async def acquire_lock(self, cronjob_id: str, **kwargs: object) -> bool:
        if not self.allow_lock:
            return False
        self.acquired.append(cronjob_id)
        return True

    async def release_lock(self, cronjob_id: str) -> None:
        self.released.append(cronjob_id)


def test_settings_reject_non_https_url_when_enabled() -> None:
    with pytest.raises(ValidationError, match="HTTPS"):
        SkillHubSyncSettings(enabled=True, url="http://github.com/acme/skills")


def test_settings_allow_empty_url_when_disabled() -> None:
    assert skill_hub_sync_settings({"skill_hub_sync": {"enabled": False}}) is None


def test_resolve_sync_access_token_reads_os_environ_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_SKILL_SYNC_TOKEN", "runtime-token-value")
    settings: Final = SkillHubSyncSettings(
        enabled=True,
        url="https://github.com/acme/skills",
        access_token=SecretStr("os.environ/TEST_SKILL_SYNC_TOKEN"),
    )
    resolved: Final = resolve_sync_access_token(settings)
    assert resolved == "runtime-token-value"


def test_extract_imported_skills_discovers_multiple_skills_and_commit_sha() -> None:
    archive_bytes: Final = _repo_zip(
        (
            ("skills-main/skills/docx/SKILL.md", DOCX_V1),
            ("skills-main/skills/incident-review/SKILL.md", INCIDENT_V1),
            ("skills-main/README.md", b"# Skills repo\n"),
        ),
        comment=COMMIT_SHA_1.encode("ascii"),
    )
    extracted: Final = extract_imported_skills(
        archive_bytes,
        GitHubSkillSource("acme", "skills", "main", None, "skills"),
    )
    assert extracted.commit_sha == COMMIT_SHA_1
    assert [item.archive.declared_name for item in extracted.skills] == ["docx", "incident-review"]
    assert [item.relative_path for item in extracted.skills] == ["skills/docx", "skills/incident-review"]


@pytest.mark.asyncio
async def test_sync_now_adds_updates_and_skips_unchanged_skills(monkeypatch: pytest.MonkeyPatch) -> None:
    zip_v1: Final = _repo_zip(
        (("skills-main/docx/SKILL.md", DOCX_V1),),
        comment=COMMIT_SHA_1.encode("ascii"),
    )
    zip_v2: Final = _repo_zip(
        (
            ("skills-main/docx/SKILL.md", DOCX_V2),
            ("skills-main/incident-review/SKILL.md", INCIDENT_V1),
        ),
        comment=COMMIT_SHA_2.encode("ascii"),
    )
    payloads: Final = [zip_v1, zip_v1, zip_v2]

    async def _fake_fetch(*args: object, **kwargs: object) -> bytes:
        return payloads.pop(0)

    monkeypatch.setattr("litellm.proxy.discovery_endpoints.skill_hub_sync.fetch_skill_source", _fake_fetch)

    settings: Final = SkillHubSyncSettings(enabled=True, url="https://github.com/acme/skills", ref="main")
    repo: Final = _MemoryUploadRepo()
    prisma: Final = _FakePrismaClient()
    async with httpx.AsyncClient() as client:
        service: Final = SkillHubSync(settings=settings, uploads=repo, prisma_client=prisma, http_client=client)
        first: Final = await service.sync_now()
        assert first.failed == ()
        assert first.status == "success"
        assert first.commit_sha == COMMIT_SHA_1
        assert first.added == ("docx",)
        assert first.updated == ()
        assert first.unchanged == ()
        assert len(repo.versions["docx"]) == 1

        second: Final = await service.sync_now()
        assert second.status == "success"
        assert second.added == ()
        assert second.updated == ()
        assert second.unchanged == ("docx",)
        assert len(repo.versions["docx"]) == 1

        third: Final = await service.sync_now()
        assert third.status == "success"
        assert third.commit_sha == COMMIT_SHA_2
        assert third.added == ("incident-review",)
        assert third.updated == ("docx",)
        assert third.unchanged == ()
        assert repo.skills["docx"].version == "1.1.0"
        assert len(repo.versions["docx"]) == 2

        status: Final = await service.status()
        assert status.enabled is True
        assert status.repo == "acme/skills"
        assert status.last_commit_sha == COMMIT_SHA_2
        assert status.last_added == ("incident-review",)
        assert status.last_updated == ("docx",)


@pytest.mark.asyncio
async def test_run_scheduled_skips_when_pod_lock_is_held(monkeypatch: pytest.MonkeyPatch) -> None:
    fetch_calls: list[int] = []

    async def _fake_fetch(*args: object, **kwargs: object) -> bytes:
        fetch_calls.append(1)
        return _repo_zip((("skills-main/docx/SKILL.md", DOCX_V1),))

    monkeypatch.setattr("litellm.proxy.discovery_endpoints.skill_hub_sync.fetch_skill_source", _fake_fetch)

    settings: Final = SkillHubSyncSettings(enabled=True, url="https://github.com/acme/skills", ref="main")
    service: Final = SkillHubSync(
        settings=settings,
        uploads=_MemoryUploadRepo(),
        prisma_client=_FakePrismaClient(),
        pod_lock_manager=_FakePodLockManager(allow_lock=False),
    )

    result: Final = await service.run_scheduled()
    assert result is None
    assert fetch_calls == []


def test_initialize_skill_hub_sync_registers_interval_job() -> None:
    added_jobs: list[dict[str, object]] = []

    class _FakeScheduler:
        def add_job(self, func: object, trigger: str, **kwargs: object) -> object:
            added_jobs.append({"func": func, "trigger": trigger, **kwargs})
            return None

    settings: Final = SkillHubSyncSettings(
        enabled=True,
        url="https://github.com/acme/skills",
        interval_minutes=10,
    )
    initialize_skill_hub_sync(
        scheduler=_FakeScheduler(),
        settings=settings,
        prisma_client=_FakePrismaClient(),
        pod_lock_manager=_FakePodLockManager(),
    )

    assert len(added_jobs) == 1
    assert added_jobs[0]["id"] == SKILL_HUB_SYNC_JOB_ID
    assert added_jobs[0]["trigger"] == "interval"
    assert added_jobs[0]["minutes"] == 10
    assert added_jobs[0]["max_instances"] == 1
    assert added_jobs[0]["coalesce"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("existing_import_source",),
    [
        pytest.param(None, id="manually-uploaded"),
        pytest.param(
            {"url": "https://github.com/other-org/skills", "ref": "main", "path": "docx", "skill": "docx"},
            id="different-repository",
        ),
        pytest.param(
            {"url": "https://github.com/acme/skills", "ref": "main", "path": "other-dir/docx", "skill": "docx"},
            id="different-path",
        ),
    ],
)
async def test_sync_now_refuses_to_overwrite_skill_from_different_source(
    existing_import_source: dict[str, str] | None,
) -> None:
    repo: Final = _MemoryUploadRepo()
    existing_agent_skill: dict[str, object] = {
        "name": "docx",
        "description": "Original docx skill",
        "digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
        "origin": existing_import_source["url"] if existing_import_source is not None else "upload",
    }
    if existing_import_source is not None:
        existing_agent_skill["import_source"] = existing_import_source
    fixed_now: Final = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    repo.skills["docx"] = PluginSnapshot(
        id="existing-docx",
        name="docx",
        version="1.0.0",
        description="Original docx skill",
        manifest={"name": "docx", "agent_skill": existing_agent_skill},
        enabled=True,
        created_by="admin",
        created_at=fixed_now,
        updated_at=fixed_now,
    )
    repo.versions["docx"] = [repo.skills["docx"]]

    payload: Final = _repo_zip(((f"acme-skills-{COMMIT_SHA_1}/docx/SKILL.md", DOCX_V2),))

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload)

    settings: Final = SkillHubSyncSettings(enabled=True, url="https://github.com/acme/skills", ref="main")
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        service: Final = SkillHubSync(
            settings=settings,
            uploads=repo,
            prisma_client=_FakePrismaClient(),
            http_client=client,
        )
        result: Final = await service.sync_now()

    assert result.added == ()
    assert result.updated == ()
    assert len(result.failed) == 1
    assert result.failed[0].skill == "docx"
    assert "different source" in result.failed[0].error
    assert repo.skills["docx"].version == "1.0.0"
    assert len(repo.versions["docx"]) == 1
