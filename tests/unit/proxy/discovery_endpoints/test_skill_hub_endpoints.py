from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import stat
import threading
import zipfile
import zlib
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from prisma import models as prisma_models
from prisma.errors import ForeignKeyViolationError, UniqueViolationError

import litellm
from litellm.caching.caching import DualCache
from litellm.types.proxy.skill_hub import SkillHubRefreshResult, SkillHubRefreshSkip
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.proxy_server import UserApiKeyCache
from litellm.proxy.deps.database import get_database
from litellm.proxy.deps.repositories import get_plugin_upload_repository, get_skill_submission_repository
from litellm.proxy.discovery_endpoints.agent_skills_archive import (
    MAX_ARCHIVE_ENTRIES,
    MAX_ARCHIVE_UNPACKED_BYTES,
)
from litellm.proxy.discovery_endpoints.skill_hub_endpoints import import_http_client
from litellm.proxy.hooks.parallel_request_limiter_v3 import PROXY_MaxParallelRequestsHandler_v3
from litellm.proxy.utils import InternalUsageCache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.plugin_upload_repository import DOWNLOAD_EXPORT_BATCH_SIZE, PluginUploadRepository
from litellm.repositories.skill_submission_repository import SkillSubmissionRepository
from tests._master_key import MASTER_KEY
from tests.unit.proxy._prisma import prisma_with_empty_config
from tests.unit.proxy.skill_submission_rows import SubmissionRows

NAME: Final = "portable-notes"
MANIFEST: Final = (
    b"---\nname: portable-notes\ndescription: Summarize synthetic notes.\n---\n\nRead references/guide.md.\n"
)
FILES: Final = {
    "SKILL.md": MANIFEST,
    "references/guide.md": b"Use only the supplied notes.\n",
    "assets/example.bin": b"\x00\x01\xff",
    "scripts/check.sh": b"#!/bin/sh\nprintf 'synthetic notes\\n'\n",
}
HUB: Final = "/skill-hub/skills"
INDEX: Final = "/.well-known/agent-skills/index.json"
GRANTED_KEY: Final = "sk-hub-granted"
PLAIN_KEY: Final = "sk-hub-plain"
MEMBER_KEY: Final = "sk-hub-member"
OTHER_KEY: Final = "sk-hub-other"
VIEWER_KEY: Final = "sk-hub-viewer"


def _zip(files: Mapping[str, bytes], prefix: str = "") -> bytes:
    buffer: Final = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in files.items():
            entry: Final = zipfile.ZipInfo(f"{prefix}{path}", (2024, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | (0o755 if path.endswith(".sh") else 0o644)) << 16
            archive.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


def _headers(key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key is not None else {}


@dataclass(frozen=True, slots=True)
class HubClient:
    client: httpx.AsyncClient
    plugins: MagicMock
    archives: MagicMock
    downloads: MagicMock
    anonymous_counter: AsyncMock
    upstream: MagicMock
    clock: MagicMock
    database: MagicMock


@pytest.fixture
async def hub(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[HubClient]:
    prisma: Final = prisma_with_empty_config()
    prisma.db.execute_raw = AsyncMock(return_value=1)
    prisma.get_data = AsyncMock(return_value=None)
    prisma.db.litellm_skillstable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    plugins: Final = prisma.db.litellm_claudecodeplugintable
    archives: Final = prisma.db.litellm_claudecodepluginupload

    async def create_row(data: Mapping[str, object]) -> prisma_models.LiteLLM_ClaudeCodePluginTable:
        return prisma_models.LiteLLM_ClaudeCodePluginTable.model_validate(
            {"id": "hub-id", "enabled": True, "anonymous_download_count": 0, **data}
        )

    plugins.create = AsyncMock(side_effect=create_row)
    downloads: Final = prisma.db.litellm_claudecodeplugindownload
    downloads.create = AsyncMock()
    plugins.find_unique = AsyncMock(return_value=None)
    plugins.find_many = AsyncMock(return_value=[])

    async def update_row(
        where: Mapping[str, str], data: Mapping[str, object]
    ) -> prisma_models.LiteLLM_ClaudeCodePluginTable:
        current: Final = plugins.find_unique.return_value.model_copy(update=dict(data))
        plugins.find_unique.return_value = current
        plugins.find_many.return_value = [current]
        return current

    plugins.update = AsyncMock(side_effect=update_row)

    async def update_many_row(where: Mapping[str, object], data: Mapping[str, object]) -> int:
        current: Final = plugins.find_unique.return_value
        if current is None or any(getattr(current, key) != value for key, value in where.items()):
            return 0
        await update_row({"id": current.id}, data)
        return 1

    plugins.update_many = AsyncMock(side_effect=update_many_row)
    plugins.delete = AsyncMock()
    archives.find_first = AsyncMock(return_value=None)
    archives.find_unique = AsyncMock(return_value=None)
    archives.create = AsyncMock()
    archives.upsert = AsyncMock()
    archives.delete_many = AsyncMock()
    prisma.db.tx.return_value.__aenter__.return_value = prisma.db
    submissions: Final = SubmissionRows()
    prisma.db.litellm_skillsubmission = submissions
    prisma.db.query_raw = AsyncMock(return_value=[])
    prisma.db.litellm_claudecodepluginversion.create = AsyncMock()
    prisma.db.litellm_claudecodepluginversion.count = AsyncMock(return_value=0)
    prisma.db.litellm_claudecodepluginversion.find_first = AsyncMock(return_value=None)
    upstream: Final = MagicMock(return_value=httpx.Response(404))
    clock: Final = MagicMock(return_value=datetime.now())
    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(InternalUsageCache(DualCache()), time_provider=clock)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "proxy_hook_mapping", {"parallel_request_limiter": limiter})
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(litellm, "public_skills_index", True)
    monkeypatch.setenv("PROXY_BASE_URL", "http://test")
    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    for key, skills in ((GRANTED_KEY, [NAME]), (PLAIN_KEY, [])):
        proxy_server.user_api_key_cache.set_cache(
            AuthObject.virtual_key(proxy_server.hash_token(key)),
            UserAPIKeyAuth(
                token=proxy_server.hash_token(key),
                user_role=proxy_server.LitellmUserRoles.INTERNAL_USER,
                object_permission=LiteLLM_ObjectPermissionTable(object_permission_id=key, skills=skills),
            ),
        )
    for key, role in (
        (MEMBER_KEY, proxy_server.LitellmUserRoles.INTERNAL_USER),
        (OTHER_KEY, proxy_server.LitellmUserRoles.INTERNAL_USER),
        (VIEWER_KEY, proxy_server.LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY),
    ):
        proxy_server.user_api_key_cache.set_cache(
            AuthObject.virtual_key(proxy_server.hash_token(key)),
            UserAPIKeyAuth(token=proxy_server.hash_token(key), user_role=role, user_id=key),
        )
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(upstream), trust_env=False) as source_client,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://test") as client,
    ):
        monkeypatch.setattr(
            proxy_server.app,
            "dependency_overrides",
            {
                get_plugin_upload_repository: lambda: PluginUploadRepository(prisma),
                get_skill_submission_repository: lambda: SkillSubmissionRepository(prisma),
                import_http_client: lambda: source_client,
            },
        )
        yield HubClient(client, plugins, archives, downloads, prisma.db.execute_raw, upstream, clock, prisma.db)


async def _upload(
    hub: HubClient,
    content: bytes,
    key: str | None = MASTER_KEY,
    version: str | None = "2.0.0",
    *,
    metadata: Mapping[str, object] | None = None,
    visibility: str | None = None,
) -> httpx.Response:
    return await hub.client.post(
        f"{HUB}/upload",
        headers=_headers(key),
        data={
            **({"version": version} if version is not None else {}),
            **({"metadata": json.dumps(metadata)} if metadata is not None else {}),
            **({"visibility": visibility} if visibility is not None else {}),
        },
        files={"file": ("notes.zip", content, "application/zip")},
    )


async def _replace_archive(
    hub: HubClient,
    path: str,
    files: Mapping[str, bytes],
    data: Mapping[str, str],
    key: str = MEMBER_KEY,
) -> httpx.Response:
    return await hub.client.put(
        path + "/upload",
        headers=_headers(key),
        data=data,
        files={"file": ("replacement.zip", _zip(files), "application/zip")},
    )


async def _edit_metadata(
    hub: HubClient,
    path: str,
    metadata: Mapping[str, object],
    key: str = MEMBER_KEY,
) -> httpx.Response:
    return await hub.client.put(path, headers=_headers(key), json=metadata)


def _stored_plugin(hub: HubClient, enabled: bool = True) -> prisma_models.LiteLLM_ClaudeCodePluginTable:
    record: Final = prisma_models.LiteLLM_ClaudeCodePluginTable.model_validate(
        {
            "id": "hub-id",
            "anonymous_download_count": 0,
            **hub.plugins.create.await_args.kwargs["data"],
            "enabled": enabled,
        }
    )
    hub.plugins.find_unique.return_value = record
    hub.plugins.find_many.return_value = [record]
    return record


def _stored_upload(hub: HubClient, enabled: bool = True) -> prisma_models.LiteLLM_ClaudeCodePluginTable:
    record: Final = _stored_plugin(hub, enabled)
    hub.archives.find_first.return_value = prisma_models.LiteLLM_ClaudeCodePluginUpload(
        plugin_name=record.name,
        content=hub.archives.create.await_args.kwargs["data"]["content"],
    )
    hub.archives.find_unique.return_value = hub.archives.find_first.return_value
    return record


def _assert_portable(response: httpx.Response) -> None:
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert {name: archive.read(name) for name in archive.namelist()} == FILES
        assert stat.S_IMODE(archive.getinfo("scripts/check.sh").external_attr >> 16) == 0o755


@pytest.mark.parametrize("route", (f"{HUB}?limit=1", "/claude-code/plugins"))
@pytest.mark.parametrize("key", (MASTER_KEY, PLAIN_KEY))
async def test_catalog_counts_are_batched_for_the_page(
    hub: HubClient,
    key: str,
    route: str,
) -> None:
    assert (await _upload(hub, _zip(FILES))).status_code == 200
    record: Final = _stored_upload(hub)
    hub.plugins.find_many.return_value = [record, record.model_copy(update={"id": "other", "name": "zzz-other"})]
    hub.database.query_raw.reset_mock()
    hub.database.query_raw.return_value = [{"id": record.id, "download_count": 7}]
    response: Final = await hub.client.get(route, headers=_headers(key))
    assert response.status_code == 200, response.text
    items: Final = response.json()["plugins" if route == "/claude-code/plugins" else "skills"]
    expected: Final = {record.id: 7, "other": 0} if route == "/claude-code/plugins" else {record.id: 7}
    assert {item["id"]: item["download_count"] for item in items} == expected
    assert hub.database.query_raw.await_count == 1
    assert set(hub.database.query_raw.await_args.args[1]) == set(expected)
    assert (await hub.client.get(f"{HUB}?offset=2", headers=_headers(key))).json()["skills"] == []
    assert hub.database.query_raw.await_count == 1


@pytest.mark.parametrize("operation", ("upload", "import"))
@pytest.mark.parametrize(
    "public_base, root_path",
    (
        ("http://test", ""),
        ("https://public.example", ""),
        ("https://public.example", "/gateway"),
    ),
)
async def test_publication_round_trips_both_formats_without_inflating_on_the_request_thread(
    hub: HubClient,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    public_base: str,
    root_path: str,
) -> None:
    monkeypatch.delenv("PROXY_BASE_URL")
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "repo-revision/"))
    response: Final = (
        await _upload(hub, _zip(FILES))
        if operation == "upload"
        else await hub.client.post(
            f"{HUB}/import",
            headers=_headers(MASTER_KEY),
            json={"url": f"https://skills.sh/synthetic-author/notes-library/{NAME}"},
        )
    )
    assert response.status_code == 200, response.text
    assert response.json()["version"] == ("2.0.0" if operation == "upload" else "1.0.0")
    record: Final = _stored_upload(hub)
    manifest: Final = json.loads(record.manifest_json)
    monkeypatch.setattr(proxy_server.app, "root_path", root_path)
    monkeypatch.setenv("SERVER_ROOT_PATH", root_path)
    serving_base: Final = public_base + root_path
    hub.client.base_url = httpx.URL(serving_base)
    details: Final = await hub.client.get(f"{HUB}/{NAME}", headers=_headers(PLAIN_KEY))
    listed: Final = await hub.client.get(HUB, headers=_headers(PLAIN_KEY))
    assert listed.json()["skills"] == [details.json()]
    assert "has_agent_skill_metadata" not in listed.text + details.text
    assert details.json()["download_url"] == f"{serving_base}{HUB}/{NAME}/archive"
    assert details.json()["content_url"] == f"{serving_base}{HUB}/{NAME}/content"
    catalog: Final = await hub.client.get("/claude-code/plugins", headers=_headers(PLAIN_KEY))
    assert catalog.status_code == 200 and "has_agent_skill_metadata" not in catalog.text
    hub.downloads.create.assert_not_awaited()
    hub.anonymous_counter.assert_not_awaited()
    request_thread: Final = threading.get_ident()
    decompress: Final = zlib.decompressobj

    def off_thread_decompressor(wbits: int) -> zlib.Decompress:
        assert threading.get_ident() != request_thread
        return decompress(wbits)

    monkeypatch.setattr(zlib, "decompressobj", off_thread_decompressor)
    portable: Final = await hub.client.get(details.json()["download_url"])
    content: Final = await hub.client.get(details.json()["content_url"])
    assert content.status_code == 200 and content.content == MANIFEST
    digest: Final = "sha256:" + hashlib.sha256(portable.content).hexdigest()
    assert manifest["agent_skill"]["digest"] == digest
    entry: Final = (await hub.client.get(INDEX)).json()["skills"][0]
    assert entry["digest"] == digest
    assert entry["url"].startswith(f"{serving_base}{HUB}/{NAME}/archive?")
    assert (await hub.client.get(entry["url"])).content == portable.content
    assert (await hub.client.get(f"{HUB}/{NAME}/archive?digest=sha256:stale")).status_code == 404
    legacy_path: Final = httpx.URL(manifest["source"]["url"]).path
    legacy: Final = await hub.client.get(legacy_path, headers=_headers(GRANTED_KEY))
    assert legacy.status_code == 200
    assert hashlib.sha256(legacy.content).hexdigest() == manifest["source"]["sha256"]
    assert (await hub.client.get(legacy_path.replace(manifest["source"]["sha256"], "stale"))).status_code == 404
    assert hub.anonymous_counter.await_count == 2
    assert hub.anonymous_counter.await_args.args[1:] == (record.id,)
    hub.downloads.create.assert_awaited_once()
    monkeypatch.setattr(zlib, "decompressobj", decompress)
    _assert_portable(portable)
    with zipfile.ZipFile(io.BytesIO(legacy.content)) as archive:
        assert {path: archive.read(path) for path in archive.namelist()} == {
            ".claude-plugin/plugin.json": json.dumps({"name": NAME}).encode(),
            **{f"skills/{NAME}/{path}": content for path, content in FILES.items()},
        }


@pytest.mark.parametrize("operation", ("upload", "import"))
@pytest.mark.parametrize("boundary", ("entries", "bytes", "file"))
@pytest.mark.parametrize("fits", (True, False))
async def test_publication_reserves_wrapper_capacity_before_persisting(
    hub: HubClient,
    operation: str,
    boundary: str,
    fits: bool,
) -> None:
    file_limit: Final = 10 * 1024 * 1024
    padding_size: Final = (
        MAX_ARCHIVE_UNPACKED_BYTES - len(MANIFEST) - len(json.dumps({"name": NAME}).encode()) * int(fits)
        if boundary == "bytes"
        else file_limit + int(not fits)
    )
    files: Final = (
        {
            "SKILL.md": MANIFEST,
            **{f"references/{index}.txt": b"x" for index in range(MAX_ARCHIVE_ENTRIES - 1 - int(fits))},
        }
        if boundary == "entries"
        else {
            "SKILL.md": MANIFEST,
            **(
                {f"assets/{index}.bin": b"x" * min(file_limit, padding_size - index * file_limit) for index in range(5)}
                if boundary == "bytes"
                else {"assets/padding.bin": b"x" * padding_size}
            ),
        }
    )
    content: Final = _zip(files, prefix="repo-revision/" if operation == "import" else "")
    hub.upstream.return_value = httpx.Response(200, content=content)
    response: Final = (
        await _upload(hub, content)
        if operation == "upload"
        else await hub.client.post(
            f"{HUB}/import",
            headers=_headers(MASTER_KEY),
            json={"url": "https://github.com/synthetic-author/notes-library"},
        )
    )
    assert response.status_code == (200 if fits else 422), response.text
    if not fits:
        hub.plugins.create.assert_not_awaited()
        return
    _stored_upload(hub)
    downloaded: Final = await hub.client.get(response.json()["download_url"])
    assert downloaded.status_code == 200, downloaded.text
    with zipfile.ZipFile(io.BytesIO(downloaded.content)) as archive:
        actual: Final = {
            path: (archive.getinfo(path).file_size, hashlib.sha256(archive.read(path)).hexdigest())
            for path in archive.namelist()
        }
    expected: Final = {path: (len(content), hashlib.sha256(content).hexdigest()) for path, content in files.items()}
    assert actual == expected


@pytest.mark.parametrize(
    "enabled, public_index, auth_required, key, status",
    (
        (True, True, False, None, 200),
        (False, True, False, None, 404),
        (True, False, False, None, 401),
        (True, True, True, None, 401),
        (False, True, False, GRANTED_KEY, 200),
        (False, True, False, PLAIN_KEY, 404),
        (True, True, False, "", 401),
        (True, True, False, "sk-invalid", 401),
    ),
)
async def test_download_policy_requires_publication_or_a_valid_grant(
    hub: HubClient,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    public_index: bool,
    auth_required: bool,
    key: str | None,
    status: int,
) -> None:
    assert (await _upload(hub, _zip(FILES))).status_code == 200
    _stored_upload(hub, enabled=enabled)
    monkeypatch.setattr(litellm, "public_skills_index", public_index)
    monkeypatch.setattr(proxy_server, "general_settings", {"claude_code_marketplace_auth_required": auth_required})
    for suffix in ("archive", "content"):
        response: Final = await hub.client.get(f"{HUB}/{NAME}/{suffix}", headers=_headers(key))
        assert response.status_code == status, response.text
    assert hub.downloads.create.await_count == int(status == 200 and key is not None)
    assert hub.anonymous_counter.await_count == int(status == 200 and key is None)
    if status != 200:
        hub.archives.find_first.assert_not_awaited()
    index: Final = await hub.client.get(INDEX)
    assert index.status_code == (200 if public_index else 404)
    if public_index:
        assert [entry["name"] for entry in index.json()["skills"]] == ([NAME] if enabled and not auth_required else [])


@pytest.mark.parametrize("key", (None, GRANTED_KEY))
async def test_deleted_skill_is_not_served_when_download_cannot_be_recorded(hub: HubClient, key: str | None) -> None:
    assert (await _upload(hub, _zip(FILES))).status_code == 200
    record: Final = _stored_upload(hub)
    legacy_url: Final = json.loads(record.manifest_json)["source"]["url"]
    hub.anonymous_counter.return_value = 0
    hub.downloads.create.side_effect = ForeignKeyViolationError(data={})
    for path in (f"{HUB}/{NAME}/archive", legacy_url):
        response: Final = await hub.client.get(path, headers=_headers(key))
        assert response.status_code == 404, response.text
        assert "Skill archive not found" in response.text
    assert hub.anonymous_counter.await_count == (2 if key is None else 0)
    assert hub.downloads.create.await_count == (0 if key is None else 2)


@pytest.mark.parametrize("key,status", ((None, 401), (PLAIN_KEY, 403), (VIEWER_KEY, 403), (MASTER_KEY, 404)))
async def test_download_export_rejects_non_admins_and_unknown_skills(
    hub: HubClient,
    key: str | None,
    status: int,
) -> None:
    response: Final = await hub.client.get(f"{HUB}/{NAME}/downloads/export", headers=_headers(key))
    assert response.status_code == status, response.text
    hub.downloads.find_many.assert_not_called()


async def test_download_export_reads_all_batches_without_counting_or_mixing_skills(hub: HubClient) -> None:
    assert (await _upload(hub, _zip(FILES))).status_code == 200
    record: Final = _stored_upload(hub)
    events: Final = tuple(
        prisma_models.LiteLLM_ClaudeCodePluginDownload(
            id=index,
            plugin_id=record.id if index % 2 else "other-skill",
            downloaded_at=datetime(2026, 10, 1, tzinfo=timezone.utc),
            authenticated=True,
            digest="a" * 64,
            user_email=f"reader-{index}@example.test",
        )
        for index in range(1, DOWNLOAD_EXPORT_BATCH_SIZE * 2 + 4)
    )

    async def find_many(
        *,
        where: Mapping[str, str | Mapping[str, int]],
        order: Mapping[str, str],
        take: int,
    ) -> tuple[prisma_models.LiteLLM_ClaudeCodePluginDownload, ...]:
        before: Final = where.get("id")
        cursor: Final = before["lt"] if isinstance(before, Mapping) else len(events) + 1
        ordered: Final = sorted(events, key=lambda row: row.id, reverse=order["id"] == "desc")
        return tuple(row for row in ordered if row.plugin_id == where["plugin_id"] and row.id < cursor)[:take]

    hub.downloads.find_many = AsyncMock(side_effect=find_many)
    response: Final = await hub.client.get(f"{HUB}/{NAME}/downloads/export", headers=_headers(MASTER_KEY))
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-disposition"] == f"attachment; filename*=UTF-8''{NAME}.csv"
    rows: Final = tuple(csv.DictReader(io.StringIO(response.text)))
    assert tuple(row["download_id"] for row in rows) == tuple(
        str(row.id) for row in reversed(events) if row.plugin_id == record.id
    )
    assert tuple(row["user_email"] for row in rows) == tuple(
        row.user_email for row in reversed(events) if row.plugin_id == record.id
    )
    assert hub.downloads.find_many.await_count == 2
    hub.downloads.count.assert_not_called()


async def test_download_export_keeps_empty_history_as_a_valid_csv(hub: HubClient) -> None:
    assert (await _upload(hub, _zip(FILES))).status_code == 200
    _stored_upload(hub)
    hub.downloads.find_many = AsyncMock(return_value=[])
    response: Final = await hub.client.get(f"{HUB}/{NAME}/downloads/export", headers=_headers(MASTER_KEY))
    assert response.status_code == 200, response.text
    assert response.text == "download_id,downloaded_at,user_email,user_id,team,key,version\r\n"


@pytest.mark.parametrize(
    "key,enabled_only,names",
    (
        (PLAIN_KEY, False, ("other-notes", NAME)),
        (MASTER_KEY, True, ("other-notes", NAME)),
        (MASTER_KEY, False, ("other-notes", NAME, "private-notes")),
    ),
)
async def test_search_paginates_visible_matches(
    hub: HubClient,
    key: str,
    enabled_only: bool,
    names: tuple[str, ...],
) -> None:
    assert (await _upload(hub, _zip(FILES))).status_code == 200
    record: Final = _stored_upload(hub)
    hub.plugins.find_many.return_value = [
        record.model_copy(update={"name": "private-notes", "enabled": False}),
        record,
        record.model_copy(update={"name": "other-notes"}),
        record.model_copy(update={"name": "unmatched", "description": "Different topic"}),
    ]

    async def find_rows(where: Mapping[str, object]) -> list[prisma_models.LiteLLM_ClaudeCodePluginTable]:
        return [row for row in hub.plugins.find_many.return_value if where.get("enabled") is not True or row.enabled]

    hub.plugins.find_many.side_effect = find_rows
    for offset, name in enumerate(names):
        response: Final = await hub.client.get(
            HUB,
            headers=_headers(key),
            params={
                "query": "SYNTHETIC",
                "limit": 1,
                "offset": offset,
                "enabled_only": str(enabled_only).lower(),
            },
        )
        assert response.status_code == 200
        assert [item["name"] for item in response.json()["skills"]] == [name]
        assert response.json()["count"] == len(names)
        assert response.json()["next_offset"] == (offset + 1 if offset + 1 < len(names) else None)


async def test_metadata_publication_and_deletion_preserve_files_and_grants(hub: HubClient) -> None:
    assert (await _upload(hub, _zip(FILES))).status_code == 200
    original: Final = _stored_upload(hub)
    manifest: Final = json.loads(original.manifest_json)

    for route, metadata in (
        (
            f"/claude-code/plugins/{NAME}",
            {
                "source": manifest["source"],
                "description": "Legacy edit",
                "installation_preference": "required",
            },
        ),
        (f"{HUB}/{NAME}", {"description": "Registry description " * 80, "version": "3.0.0", "keywords": ["notes"]}),
        (f"{HUB}/{NAME}", {"description": None}),
    ):
        response: Final = await hub.client.put(route, headers=_headers(MASTER_KEY), json=metadata)
        assert response.status_code == 200, response.text
        assert json.loads(hub.plugins.find_unique.return_value.manifest_json)["agent_skill"] == manifest["agent_skill"]
        details: Final = await hub.client.get(f"{HUB}/{NAME}", headers=_headers(PLAIN_KEY))
        assert details.json()["description"] == metadata.get("description")
        assert "installation_preference" not in details.json()
        legacy: Final = await hub.client.get(f"/claude-code/plugins/{NAME}", headers=_headers(MASTER_KEY))
        assert legacy.json()["installation_preference"] == "required"
        assert legacy.json()["description"] == metadata.get("description")
        _assert_portable(await hub.client.get(details.json()["download_url"]))
    invalid: Final = await _edit_metadata(
        hub,
        f"{HUB}/{NAME}",
        {"source": {"source": "url", "url": "https://gitlab.com/example/skills"}},
        MASTER_KEY,
    )
    assert invalid.status_code == 400, invalid.text
    assert json.loads(hub.plugins.find_unique.return_value.manifest_json)["source"] == manifest["source"]
    for action, public in (("unpublish", False), ("publish", True)):
        changed: Final = await hub.client.post(f"{HUB}/{NAME}/{action}", headers=_headers(MASTER_KEY))
        assert changed.status_code == 200
        assert changed.json()["visibility"] == ("public" if public else "private")
        assert (await hub.client.get(f"{HUB}/{NAME}/archive")).status_code == (200 if public else 404)
        _assert_portable(await hub.client.get(f"{HUB}/{NAME}/archive", headers=_headers(GRANTED_KEY)))
        assert (await hub.client.get(f"{HUB}/{NAME}", headers=_headers(PLAIN_KEY))).status_code == (
            200 if public else 404
        )
        assert bool((await hub.client.get(INDEX)).json()["skills"]) == public
    assert (await hub.client.delete(f"{HUB}/{NAME}", headers=_headers(MASTER_KEY))).status_code == 204
    hub.plugins.delete.assert_awaited_once_with(where={"name": NAME})


@pytest.mark.parametrize("method, suffix", (("PUT", ""), ("POST", "/publish"), ("POST", "/unpublish"), ("DELETE", "")))
async def test_granted_readers_cannot_manage_skills(hub: HubClient, method: str, suffix: str) -> None:
    response: Final = await hub.client.request(
        method,
        f"{HUB}/{NAME}{suffix}",
        headers=_headers(GRANTED_KEY),
        json={} if method == "PUT" else None,
    )
    assert response.status_code == 403
    hub.plugins.update.assert_not_awaited()
    hub.plugins.delete.assert_not_awaited()


@pytest.mark.parametrize(
    "content, key, status",
    (
        (b"not a zip", MASTER_KEY, 422),
        (_zip(FILES), PLAIN_KEY, 403),
        (_zip(FILES), None, 401),
    ),
    ids=("invalid-zip", "forbidden", "unauthenticated"),
)
async def test_rejected_uploads_do_not_write(hub: HubClient, content: bytes, key: str | None, status: int) -> None:
    assert (await _upload(hub, content, key)).status_code == status
    hub.plugins.create.assert_not_awaited()


@pytest.mark.parametrize(
    "route,key",
    (
        ("/claude-code/plugins", MASTER_KEY),
        (HUB, MASTER_KEY),
        (HUB, MEMBER_KEY),
    ),
)
async def test_stored_content_survives_duplicate_upload_and_is_hidden_after_source_replacement(
    pending_hub: HubClient,
    route: str,
    key: str,
) -> None:
    hub: Final = pending_hub
    assert (await _upload(hub, _zip(FILES))).status_code == 200
    original: Final = _stored_upload(hub)
    hub.plugins.create.side_effect = UniqueViolationError({"message": "duplicate", "error_code": "P2002"})
    response: Final = await _upload(hub, _zip({**FILES, "references/guide.md": b"replacement"}))
    assert response.status_code == 409, response.text
    legacy: Final = await _upload(hub, _zip({"SKILL.md": b"Legacy instructions.\n"}), metadata={"name": NAME})
    reference: Final = await hub.client.post(
        f"{HUB}/import",
        headers=_headers(MASTER_KEY),
        json={"name": NAME, "source": {"source": "github", "repo": "example/skills"}},
    )
    assert legacy.status_code == reference.status_code == 409
    assert hub.plugins.create.await_count == 1
    _assert_portable(await hub.client.get(f"{HUB}/{NAME}/archive"))
    hub.plugins.update.assert_not_awaited()
    hub.archives.find_first.reset_mock()
    manifest: Final = json.loads(original.manifest_json)
    external: Final = (
        {"source": "url", "url": "https://gitlab.com/example/replacement"}
        if key == MEMBER_KEY
        else {
            **manifest["source"],
            "url": str(httpx.URL(manifest["source"]["url"]).copy_with(scheme="https", host="external.example")),
        }
    )
    replaced: Final = await hub.client.put(
        f"{route}/{NAME}",
        headers=_headers(key),
        json={
            "source": external,
            "expected_updated_at": original.updated_at.isoformat(),
            **({"agent_skill": manifest["agent_skill"]} if route != HUB else {}),
        },
    )
    assert replaced.status_code == 200, replaced.text
    if key == MEMBER_KEY:
        path: Final = f"/skill-hub/submissions/{replaced.json()['submission_id']}"
        proposal: Final = (await hub.client.get(path, headers=_headers(MEMBER_KEY))).json()["submission"]
        assert proposal["has_archive"] is False and proposal["proposal"]["agent_skill"] is None
        assert proposal["proposal"]["source"] == external
        _assert_portable(await hub.client.get(f"{HUB}/{NAME}/archive"))
        hub.archives.find_first.reset_mock()
        approved: Final = await hub.client.put(path + "/approve", headers=_headers(MASTER_KEY))
        assert approved.status_code == 200, approved.text
        hub.archives.delete_many.assert_awaited_once_with(where={"plugin_name": NAME})
    assert "agent_skill" not in json.loads(hub.plugins.find_unique.return_value.manifest_json)
    details: Final = await hub.client.get(f"{HUB}/{NAME}", headers=_headers(MASTER_KEY))
    assert details.json()["source"] == external and details.json()["download_url"] is None
    for suffix in ("archive", "content"):
        assert (await hub.client.get(f"{HUB}/{NAME}/{suffix}")).status_code == 404
    assert (await hub.client.get(httpx.URL(manifest["source"]["url"]).path)).status_code == 404
    hub.archives.find_first.assert_not_awaited()
    assert (await hub.client.get(INDEX)).json()["skills"] == []


@pytest.mark.parametrize(
    "user_id, role, admitted",
    (
        ("publisher", proxy_server.LitellmUserRoles.PROXY_ADMIN, 10),
        (None, proxy_server.LitellmUserRoles.PROXY_ADMIN, 20),
        ("publisher", proxy_server.LitellmUserRoles.INTERNAL_USER, 10),
    ),
    ids=("admin-user", "admin-key", "member-user"),
)
async def test_publication_limit_is_shared_by_user_and_route_and_resets(
    hub: HubClient,
    monkeypatch: pytest.MonkeyPatch,
    user_id: str | None,
    role: str,
    admitted: int,
) -> None:
    for key in (PLAIN_KEY, GRANTED_KEY):
        proxy_server.user_api_key_cache.set_cache(
            AuthObject.virtual_key(proxy_server.hash_token(key)),
            UserAPIKeyAuth(
                token=proxy_server.hash_token(key),
                user_id=user_id,
                user_role=role,
            ),
        )

    async def attempt(index: int) -> httpx.Response:
        key: Final = PLAIN_KEY if index % 2 else GRANTED_KEY
        if index % 3 == 0:
            return await _upload(hub, b"invalid", key)
        if index % 3 == 1:
            return await hub.client.post(
                f"{HUB}/import",
                headers=_headers(key),
                json={"url": "https://example.com/skill"},
            )
        return await hub.client.put(
            f"{HUB}/{NAME}/upload",
            headers=_headers(key),
            files={"file": ("invalid.zip", b"invalid")},
        )

    responses: Final = await asyncio.gather(*(attempt(index) for index in range(20)))
    assert sum(response.status_code in (400, 404, 422) for response in responses) == admitted
    assert sum(response.status_code == 429 for response in responses) == 20 - admitted
    assert all(response.headers["retry-after"] == "60" for response in responses if response.status_code == 429)
    hub.plugins.create.assert_not_awaited()
    hub.upstream.assert_not_called()
    assert (await _upload(hub, _zip(FILES))).status_code == 200
    _stored_upload(hub)
    for _ in range(11):
        assert (await hub.client.get(INDEX)).status_code == 200
        assert (await hub.client.get(f"{HUB}/{NAME}/archive", headers=_headers(PLAIN_KEY))).status_code == 200
    hub.clock.return_value += timedelta(seconds=60)
    assert (await _upload(hub, b"invalid", GRANTED_KEY)).status_code == 422
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "proxy_hook_mapping", {})
    assert (await _upload(hub, b"invalid")).status_code == 503


@pytest.mark.asyncio
async def test_neutral_metadata_publication_pairs_version_and_preserved_skill_snapshot(
    hub: HubClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: Final = await _upload(hub, _zip(FILES), version=None)
    assert created.status_code == 200, created.text
    assert created.json()["version"] == "1.0.0"
    original: Final = _stored_upload(hub)
    hub.plugins.find_unique.return_value = original.model_copy(
        update={
            "manifest_json": json.dumps({**json.loads(original.manifest_json), "author": "legacy author"}),
        }
    )
    assert (await hub.client.get(f"{HUB}/{NAME}", headers=_headers(MASTER_KEY))).status_code == 200
    monkeypatch.delenv("PROXY_BASE_URL")
    hub.client.base_url = httpx.URL("https://public.example")
    first: Final = hub.database.litellm_claudecodepluginversion.create.await_args.kwargs["data"]
    hub.database.litellm_claudecodepluginversion.count.return_value = 1

    async def replace_row(
        where: Mapping[str, str],
        data: Mapping[str, object],
    ) -> prisma_models.LiteLLM_ClaudeCodePluginTable:
        current: Final = original.model_copy(update=dict(data))
        hub.plugins.find_unique.return_value = current
        return current

    hub.plugins.update.side_effect = replace_row
    metadata: Final = {
        **REGISTRY_METADATA,
        "description": "Registry description",
        "domain": "notes",
        "namespace": "team",
        "keywords": ["notes"],
    }
    updated: Final = await _edit_metadata(hub, f"{HUB}/{NAME}", metadata, MASTER_KEY)
    assert updated.status_code == 200, updated.text
    assert updated.json()["version"] == "1.0.1"
    assert updated.json()["download_url"] == f"https://public.example{HUB}/{NAME}/archive"
    latest: Final = hub.database.litellm_claudecodepluginversion.create.await_args.kwargs["data"]
    manifest: Final = json.loads(latest["manifest_json"])
    assert latest["version"] == manifest["version"] == updated.json()["version"]
    assert latest["manifest_json"] == hub.plugins.find_unique.return_value.manifest_json
    assert manifest["agent_skill"] == json.loads(original.manifest_json)["agent_skill"]
    assert (manifest["domain"], manifest["namespace"], manifest["keywords"]) == ("notes", "team", ["notes"])
    assert first["version"] == "1.0.0"
    assert latest["content"].decode() == first["content"].decode()
    _assert_portable(await hub.client.get(updated.json()["download_url"]))
    preserved: Final = await _edit_metadata(hub, f"{HUB}/{NAME}", {"source": updated.json()["source"]}, MASTER_KEY)
    assert preserved.status_code == 200, preserved.text
    assert {field: preserved.json()[field] for field in metadata} == metadata
    assert preserved.json()["version"] == "1.0.2"
    cleared: Final = await _edit_metadata(hub, f"{HUB}/{NAME}", dict.fromkeys(metadata), MASTER_KEY)
    assert cleared.status_code == 200, cleared.text
    assert {field: cleared.json()[field] for field in metadata} == dict.fromkeys(metadata)
    assert not metadata.keys() & json.loads(hub.plugins.find_unique.return_value.manifest_json).keys()


@pytest.mark.parametrize("key,status", ((MASTER_KEY, 200), (GRANTED_KEY, 200), (PLAIN_KEY, 404)))
@pytest.mark.parametrize("portable", (True, False))
@pytest.mark.asyncio
async def test_neutral_history_list_detail_and_archive_download_share_current_visibility(
    hub: HubClient,
    key: str,
    status: int,
    portable: bool,
) -> None:
    files: Final = FILES if portable else {"SKILL.md": b"Legacy skill instructions.\n"}
    uploaded: Final = await _upload(hub, _zip(files), version=None, metadata={"name": NAME})
    assert uploaded.status_code == 200, uploaded.text
    original: Final = _stored_upload(hub, enabled=False)
    data: Final = hub.database.litellm_claudecodepluginversion.create.await_args.kwargs["data"]
    version: Final = prisma_models.LiteLLM_ClaudeCodePluginVersion.model_validate({"id": "retained", **data})
    hub.plugins.find_unique.return_value = original.model_copy(update={"version": "3.0.0"})
    hub.database.litellm_claudecodepluginversion.find_first.return_value = version
    hub.database.query_raw.return_value = [
        {
            "id": version.id,
            "version": version.version,
            "description": version.description,
            "manifest": json.loads(version.manifest_json),
            "published_at": version.published_at,
            "published_by": version.published_by,
            "archive_available": version.archive_available,
        }
    ]
    listed: Final = await hub.client.get(f"{HUB}/{NAME}/versions", headers=_headers(key))
    detail: Final = await hub.client.get(f"{HUB}/{NAME}/versions/retained", headers=_headers(key))
    downloaded: Final = await hub.client.get(f"{HUB}/{NAME}/versions/retained/archive", headers=_headers(key))
    assert listed.status_code == detail.status_code == downloaded.status_code == status
    assert hub.downloads.create.await_count == int(status == 200)
    if status == 200:
        event: Final = hub.downloads.create.await_args.kwargs["data"]
        assert event["version"] == version.version != "3.0.0"
        assert event["digest"] == hashlib.sha256(downloaded.content).hexdigest()
        assert listed.json() == {"versions": [detail.json()], "next_offset": None}
        assert ("agent_skill" in detail.json()["manifest"]) is portable
        assert detail.json()["download_url"] == f"http://test{HUB}/{NAME}/versions/retained/archive"
        if portable:
            assert detail.json()["manifest"]["agent_skill"] == json.loads(original.manifest_json)["agent_skill"]
            _assert_portable(downloaded)
        else:
            with zipfile.ZipFile(io.BytesIO(downloaded.content)) as archive:
                assert archive.read(f"skills/{NAME}/SKILL.md") == files["SKILL.md"]
        assert downloaded.headers["etag"] == f'"sha256:{hashlib.sha256(downloaded.content).hexdigest()}"'
        hub.database.query_raw.return_value = []
        assert (await hub.client.get(f"{HUB}/{NAME}/versions/missing", headers=_headers(key))).status_code == 404
        hub.database.litellm_claudecodepluginversion.find_first.return_value = None
        assert (
            await hub.client.get(
                f"{HUB}/{NAME}/versions/missing/archive",
                headers=_headers(key),
            )
        ).status_code == 404


@pytest.mark.asyncio
async def test_neutral_history_labels_external_sources_and_bounds_pagination(hub: HubClient) -> None:
    assert (await _upload(hub, _zip(FILES))).status_code == 200
    _stored_upload(hub)
    row: Final = {
        "id": "reference",
        "version": "3.0.0",
        "description": None,
        "manifest": {"source": {"source": "github", "repo": "example/skill"}},
        "published_at": None,
        "published_by": None,
        "archive_available": False,
    }
    hub.database.query_raw.return_value = [row, {**row, "id": "older"}]
    listed: Final = await hub.client.get(f"{HUB}/{NAME}/versions?limit=1", headers=_headers(MASTER_KEY))
    assert listed.status_code == 200, listed.text
    assert listed.json()["next_offset"] == 1
    assert len(listed.json()["versions"]) == 1
    assert listed.json()["versions"][0]["content_kind"] == "source_reference"
    assert listed.json()["versions"][0]["download_url"] is None
    downloaded: Final = await hub.client.get(f"{HUB}/{NAME}/versions/reference/archive", headers=_headers(MASTER_KEY))
    assert downloaded.status_code == 404, downloaded.text
    hub.downloads.create.assert_not_awaited()
    hub.upstream.assert_not_called()
    _assert_portable(await hub.client.get(f"{HUB}/{NAME}/archive"))
    assert (
        await hub.client.get(
            f"{HUB}/{NAME}/versions?limit=101",
            headers=_headers(MASTER_KEY),
        )
    ).status_code == 422


@pytest.fixture
async def pending_hub(hub: HubClient) -> HubClient:
    hub.database.query_raw.side_effect = hub.database.litellm_skillsubmission.query_raw
    return hub


@pytest.mark.parametrize(
    "operation,approve",
    (("upload", True), ("import", True), ("upload", False)),
    ids=("approve-upload", "approve-import", "reject-upload"),
)
async def test_member_archive_stays_private_until_admin_review(
    pending_hub: HubClient,
    operation: str,
    approve: bool,
) -> None:
    hub: Final = pending_hub
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "repository/"))
    pending: Final = (
        await _upload(hub, _zip(FILES), MEMBER_KEY, version=None)
        if operation == "upload"
        else await hub.client.post(
            f"{HUB}/import",
            headers=_headers(MEMBER_KEY),
            json={"url": f"https://skills.sh/synthetic-author/notes-library/{NAME}"},
        )
    )
    assert pending.status_code == 200, pending.text
    receipt: Final = pending.json()
    assert receipt["status"] == "pending_review" and receipt["proposal"]["version"] is None
    assert receipt["proposal"]["agent_skill"]["name"] == NAME
    hub.plugins.create.assert_not_awaited()
    hub.database.litellm_claudecodepluginversion.create.assert_not_awaited()
    path: Final = f"/skill-hub/submissions/{receipt['submission_id']}"
    assert receipt["proposal"]["source"]["url"] == f"http://test{path}/archive"
    own: Final = await hub.client.get(path, headers=_headers(MEMBER_KEY))
    assert own.json()["current_skill"] is None
    assert own.json()["submission"]["proposal"] == receipt["proposal"]
    for suffix in ("", "/archive"):
        assert (await hub.client.get(path + suffix, headers=_headers(OTHER_KEY))).status_code == 404
    _assert_portable(await hub.client.get(path + "/archive", headers=_headers(MEMBER_KEY)))
    assert (await hub.client.get(path, headers=_headers(VIEWER_KEY))).status_code == 200
    denied: Final = await hub.client.put(path + "/approve", headers=_headers(VIEWER_KEY))
    assert denied.status_code == 403, denied.text
    assert (await hub.client.get(f"{HUB}/{NAME}/archive")).status_code == 404
    if not approve:
        rejected: Final = await hub.client.put(
            path + "/reject",
            headers=_headers(MASTER_KEY),
            json={"reason": "Needs revision"},
        )
        assert rejected.status_code == 200, rejected.text
        assert rejected.json()["skill"] is None and rejected.json()["action"] == "rejected"
        assert rejected.json()["submission"]["rejection_reason"] == "Needs revision"
        assert rejected.json()["submission"]["proposal"] == receipt["proposal"]
        hub.plugins.create.assert_not_awaited()
        return
    approved: Final = await hub.client.put(path + "/approve", headers=_headers(MASTER_KEY))
    assert approved.status_code == 200, approved.text
    assert approved.json()["action"] == "approved"
    assert approved.json()["skill"]["version"] == "1.0.0"
    assert approved.json()["submission"]["proposal"] == receipt["proposal"]
    _stored_upload(hub)
    _assert_portable(await hub.client.get(approved.json()["skill"]["download_url"]))
    assert (await hub.client.put(path + "/reject", headers=_headers(MASTER_KEY))).status_code == 409
    listed: Final = await hub.client.get("/skill-hub/submissions?status=approved", headers=_headers(MEMBER_KEY))
    assert (listed.json()["count"], listed.json()["has_more"]) == (1, False)


async def test_member_can_request_private_visibility_before_approval(pending_hub: HubClient) -> None:
    hub: Final = pending_hub
    pending: Final = await _upload(
        hub,
        _zip(FILES),
        MEMBER_KEY,
        metadata={"name": NAME, "visibility": "private"},
    )
    assert pending.status_code == 200, pending.text
    assert pending.json()["proposal"]["visibility"] == "private"
    assert hub.plugins.create.await_count == 0

    path: Final = f"/skill-hub/submissions/{pending.json()['submission_id']}"
    review: Final = await hub.client.get(path, headers=_headers(MASTER_KEY))
    assert review.json()["submission"]["proposal"]["visibility"] == "private"

    edited: Final = await _edit_metadata(hub, path, {"expected_revision": 0, "description": "Edited description"})
    assert edited.status_code == 200, edited.text
    assert edited.json()["proposal"]["visibility"] == "private"

    approved: Final = await hub.client.put(
        path + "/approve", headers=_headers(MASTER_KEY), json={"expected_revision": 1}
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["skill"]["visibility"] == "private"


async def test_member_can_request_private_visibility_without_upload_metadata(pending_hub: HubClient) -> None:
    hub: Final = pending_hub
    pending: Final = await _upload(hub, _zip(FILES), MEMBER_KEY, visibility="private")
    assert pending.status_code == 200, pending.text
    assert pending.json()["proposal"]["visibility"] == "private"


@pytest.mark.parametrize(
    "requested,approved_visibility",
    (("public", "private"), ("private", "public")),
)
async def test_admin_can_override_requested_visibility_during_approval(
    pending_hub: HubClient, requested: str, approved_visibility: str
) -> None:
    hub: Final = pending_hub
    pending: Final = await _upload(
        hub,
        _zip(FILES),
        MEMBER_KEY,
        metadata={"name": NAME, "visibility": requested},
    )
    assert pending.status_code == 200, pending.text
    assert pending.json()["proposal"]["visibility"] == requested

    path: Final = f"/skill-hub/submissions/{pending.json()['submission_id']}"
    approved: Final = await hub.client.put(
        path + "/approve",
        headers=_headers(MASTER_KEY),
        json={"expected_revision": 0, "visibility": approved_visibility},
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["skill"]["visibility"] == approved_visibility
    assert approved.json()["submission"]["proposal"]["visibility"] == requested


async def test_admin_can_make_an_existing_public_skill_private_during_update_approval(pending_hub: HubClient) -> None:
    hub: Final = pending_hub
    created: Final = await _upload(hub, _zip(FILES))
    assert created.status_code == 200, created.text
    original: Final = _stored_upload(hub)
    pending: Final = await hub.client.put(
        f"{HUB}/{NAME}",
        headers=_headers(MEMBER_KEY),
        json={"description": "Reviewed description", "expected_updated_at": original.updated_at.isoformat()},
    )
    assert pending.status_code == 200, pending.text
    path: Final = f"/skill-hub/submissions/{pending.json()['submission_id']}"

    approved: Final = await hub.client.put(
        path + "/approve",
        headers=_headers(MASTER_KEY),
        json={"expected_revision": 0, "visibility": "private"},
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["skill"]["visibility"] == "private"
    assert (await hub.client.get(f"{HUB}/{NAME}", headers=_headers(PLAIN_KEY))).status_code == 404


@pytest.mark.parametrize("initial_visibility", ("public", "private"))
async def test_creator_can_make_skill_private_but_needs_review_to_make_it_public(
    pending_hub: HubClient, initial_visibility: str
) -> None:
    hub: Final = pending_hub
    pending: Final = await _upload(hub, _zip(FILES), MEMBER_KEY, visibility=initial_visibility)
    assert pending.status_code == 200, pending.text
    path: Final = f"/skill-hub/submissions/{pending.json()['submission_id']}"
    approved: Final = await hub.client.put(path + "/approve", headers=_headers(MASTER_KEY))
    assert approved.status_code == 200, approved.text
    assert approved.json()["skill"]["visibility"] == initial_visibility
    _stored_upload(hub, enabled=initial_visibility == "public")

    denied: Final = await hub.client.post(f"{HUB}/{NAME}/unpublish", headers=_headers(OTHER_KEY))
    assert denied.status_code == 404
    if initial_visibility == "public":
        changed: Final = await hub.client.post(f"{HUB}/{NAME}/unpublish", headers=_headers(MEMBER_KEY))
        assert changed.status_code == 200, changed.text
        assert changed.json()["visibility"] == "private"
    assert (await hub.client.get(f"{HUB}/{NAME}", headers=_headers(OTHER_KEY))).status_code == 404
    assert (await hub.client.get(f"{HUB}/{NAME}", headers=_headers(MEMBER_KEY))).status_code == 200
    assert (await hub.client.post(f"{HUB}/{NAME}/publish", headers=_headers(OTHER_KEY))).status_code == 404
    direct: Final = await hub.client.post(f"{HUB}/{NAME}/publish", headers=_headers(MEMBER_KEY))
    assert direct.status_code == 403
    assert "requires admin approval" in direct.json()["detail"]
    current: Final = hub.plugins.find_unique.return_value
    requested: Final = await hub.client.put(
        f"{HUB}/{NAME}",
        headers=_headers(MEMBER_KEY),
        json={"visibility": "public", "expected_updated_at": current.updated_at.isoformat()},
    )
    assert requested.status_code == 200, requested.text
    assert requested.json()["status"] == "pending_review"
    assert requested.json()["proposal"]["visibility"] == "public"
    repeated: Final = await hub.client.put(
        f"{HUB}/{NAME}",
        headers=_headers(MEMBER_KEY),
        json={"visibility": "public", "expected_updated_at": current.updated_at.isoformat()},
    )
    assert repeated.status_code == 409, repeated.text
    pending_requests: Final = await hub.client.get(
        "/skill-hub/submissions?status=pending_review", headers=_headers(MASTER_KEY)
    )
    assert len([row for row in pending_requests.json()["submissions"] if row["skill_name"] == NAME]) == 1
    withdrawn: Final = await hub.client.put(
        f"/skill-hub/submissions/{requested.json()['submission_id']}/withdraw",
        headers=_headers(MEMBER_KEY),
        json={"expected_revision": 0},
    )
    assert withdrawn.status_code == 200, withdrawn.text
    assert withdrawn.json()["status"] == "withdrawn"
    resubmitted: Final = await hub.client.put(
        f"{HUB}/{NAME}",
        headers=_headers(MEMBER_KEY),
        json={"visibility": "public", "expected_updated_at": current.updated_at.isoformat()},
    )
    assert resubmitted.status_code == 200, resubmitted.text
    assert (await hub.client.get(f"{HUB}/{NAME}", headers=_headers(OTHER_KEY))).status_code == 404
    reviewed: Final = await hub.client.put(
        f"/skill-hub/submissions/{resubmitted.json()['submission_id']}/approve", headers=_headers(MASTER_KEY)
    )
    assert reviewed.status_code == 200, reviewed.text
    assert reviewed.json()["skill"]["visibility"] == "public"


@pytest.mark.parametrize("method", ("upload", "import", "register"))
async def test_admin_can_create_a_private_skill(hub: HubClient, method: str) -> None:
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "repository/"))
    response: Final = (
        await _upload(hub, _zip(FILES), metadata={"name": NAME, "visibility": "private"})
        if method == "upload"
        else await hub.client.post(
            f"{HUB}/import",
            headers=_headers(MASTER_KEY),
            json=(
                {"url": f"https://skills.sh/synthetic-author/notes-library/{NAME}", "visibility": "private"}
                if method == "import"
                else {
                    "name": NAME,
                    "source": {"source": "url", "url": "https://example.test/skill.zip"},
                    "visibility": "private",
                }
            ),
        )
    )
    assert response.status_code == 200, response.text
    assert response.json()["visibility"] == "private"


async def test_import_uses_private_metadata_when_top_level_visibility_is_omitted(hub: HubClient) -> None:
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "repository/"))
    response: Final = await hub.client.post(
        f"{HUB}/import",
        headers=_headers(MASTER_KEY),
        json={
            "url": f"https://skills.sh/synthetic-author/notes-library/{NAME}",
            "metadata": {"name": NAME, "visibility": "private"},
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["visibility"] == "private"


@pytest.mark.parametrize("replacement", (False, True), ids=("metadata", "archive"))
@pytest.mark.parametrize("author", ("legacy author", {"name": 42}), ids=("legacy-author", "malformed-author"))
@pytest.mark.parametrize(
    "description,refreshed",
    (
        ("Summarize synthetic notes.", "Summarize revised notes."),
        ("Registry override", "Registry override"),
        (None, None),
    ),
)
async def test_member_updates_preserve_manifest_and_original_editor_base(
    pending_hub: HubClient,
    replacement: bool,
    monkeypatch: pytest.MonkeyPatch,
    author: str | Mapping[str, int],
    description: str | None,
    refreshed: str | None,
) -> None:
    hub: Final = pending_hub
    monkeypatch.setenv("PROXY_BASE_URL", "https://public.example")
    created: Final = await _upload(hub, _zip(FILES), metadata={"name": NAME, "description": description})
    assert created.status_code == 200, created.text
    original: Final = _stored_upload(hub)
    manifest: Final = {
        **json.loads(original.manifest_json),
        "domain": "Tools",
        "namespace": "research",
        "keywords": ["notes"],
        "extension": {"retained": True},
        "author": author,
    }
    hub.plugins.find_unique.return_value = original.model_copy(update={"manifest_json": json.dumps(manifest)})
    before: Final = hub.database.litellm_claudecodepluginversion.create.await_count
    updated_files: Final = {
        **FILES,
        "references/guide.md": b"Updated supporting instructions.\n",
        "SKILL.md": MANIFEST.replace(b"Summarize synthetic notes.", b"Summarize revised notes."),
    }
    expected: Final = original.updated_at.isoformat()
    response: Final = (
        await _replace_archive(hub, f"{HUB}/{NAME}", updated_files, {"expected_updated_at": expected})
        if replacement
        else await hub.client.put(
            f"{HUB}/{NAME}",
            headers=_headers(MEMBER_KEY),
            json={
                "description": "Reviewed description",
                "expected_updated_at": expected,
                "domain": "Tools",
                "namespace": "research",
                "keywords": ["notes"],
                "source": created.json()["source"],
            },
        )
    )
    assert response.status_code == 200, response.text
    path: Final = f"/skill-hub/submissions/{response.json()['submission_id']}"
    detail: Final = (await hub.client.get(path, headers=_headers(MEMBER_KEY))).json()
    assert detail["submission"]["base_updated_at"] == original.updated_at.isoformat().replace("+00:00", "Z")
    assert detail["submission"]["proposal"]["domain"] == "Tools"
    assert detail["submission"]["proposal"]["keywords"] == ["notes"]
    assert detail["current_skill"]["namespace"] == "research"
    expected_author: Final = {"name": author, "email": None} if isinstance(author, str) else None
    assert detail["submission"]["proposal"]["author"] == detail["current_skill"]["author"] == expected_author
    for version in ("1.0.0", original.version):
        invalid: Final = (
            await _replace_archive(hub, path, updated_files, {"expected_revision": "0", "version": version})
            if replacement
            else await _edit_metadata(hub, path, {"expected_revision": 0, "version": version})
        )
        assert invalid.status_code == 400, invalid.text
        assert (await hub.client.get(path, headers=_headers(MEMBER_KEY))).json() == detail
    assert hub.database.litellm_claudecodepluginversion.create.await_count == before
    hub.plugins.update.assert_not_awaited()
    approved: Final = await hub.client.put(path + "/approve", headers=_headers(MASTER_KEY))
    assert approved.status_code == 200, approved.text
    assert approved.json()["skill"]["description"] == (refreshed if replacement else "Reviewed description")
    listed: Final = await hub.client.get(HUB, headers=_headers(MASTER_KEY))
    catalog: Final = await hub.client.get("/claude-code/plugins", headers=_headers(MASTER_KEY))
    assert (listed.status_code, catalog.status_code) == (200, 200), (listed.text, catalog.text)
    assert listed.json()["skills"][0]["author"] == catalog.json()["plugins"][0]["author"] == expected_author
    legacy: Final = await hub.client.get(f"/claude-code/plugins/{NAME}", headers=_headers(MASTER_KEY))
    marketplace: Final = await hub.client.get("/claude-code/marketplace.json", headers=_headers(MASTER_KEY))
    assert (legacy.status_code, marketplace.status_code) == (200, 200), (legacy.text, marketplace.text)
    assert legacy.json()["author"] == marketplace.json()["plugins"][0]["author"] == author
    stored: Final = json.loads(hub.plugins.find_unique.return_value.manifest_json)
    assert (stored["extension"], stored["author"]) == (manifest["extension"], manifest["author"])
    assert stored["agent_skill"]["digest"] == response.json()["proposal"]["agent_skill"]["digest"]
    assert approved.json()["skill"]["version"] == "2.0.1"
    assert approved.json()["submission"]["proposal"]["version"] is None
    wrapper: Final = hub.archives.upsert.await_args.kwargs["data"]["update"]["content"].decode()
    with zipfile.ZipFile(io.BytesIO(wrapper)) as archive:
        assert archive.read(f"skills/{NAME}/references/guide.md") == (
            updated_files["references/guide.md"] if replacement else FILES["references/guide.md"]
        )
    if not replacement:
        assert stored["agent_skill"] == manifest["agent_skill"]


@pytest.mark.parametrize(
    "failure,status", (("stale", 409), ("wrong-name", 422), ("viewer", 403), ("unsafe-legacy", 422))
)
async def test_replacement_rejections_do_not_stage_or_change_files(
    pending_hub: HubClient, failure: str, status: int
) -> None:
    hub: Final = pending_hub
    files: Final = {"SKILL.md": b"Legacy instructions.\n"} if failure == "unsafe-legacy" else FILES
    created: Final = await _upload(hub, _zip(files), version=None, metadata={"name": NAME})
    assert created.status_code == 200, created.text
    _stored_upload(hub)
    replacement: Final = (
        {**files, "../outside.txt": b"Unsafe replacement"}
        if failure == "unsafe-legacy"
        else {"SKILL.md": MANIFEST.replace(NAME.encode(), b"different-name")}
    )
    response: Final = await _replace_archive(
        hub,
        f"{HUB}/{NAME}",
        replacement,
        {"expected_updated_at": "2020-01-01T00:00:00Z"} if failure == "stale" else {},
        VIEWER_KEY if failure == "viewer" else MEMBER_KEY,
    )
    assert response.status_code == status, response.text
    assert hub.database.litellm_skillsubmission.rows == ()
    hub.plugins.update.assert_not_awaited()
    hub.archives.upsert.assert_not_awaited()


@pytest.mark.parametrize("key", (MEMBER_KEY, OTHER_KEY, VIEWER_KEY))
@pytest.mark.parametrize("method", ("GET", "POST"))
async def test_skill_scan_requires_full_admin(hub: HubClient, key: str, method: str) -> None:
    response = await hub.client.request(method, "/skill-hub/submissions/absent/scan", headers=_headers(key))
    assert response.status_code == 403, response.text


@pytest.mark.parametrize("from_url,legacy", ((False, False), (True, False), (False, True)))
async def test_draft_scan_returns_findings_without_saving_a_skill(
    hub: HubClient,
    monkeypatch: pytest.MonkeyPatch,
    from_url: bool,
    legacy: bool,
) -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.discovery_endpoints import skill_scanning

    report: Final = {
        "scanner_version": "example",
        "complete": True,
        "scan_mode": "static-only",
        "risk_score": 35,
        "findings": [
            {
                "rule_id": "example",
                "severity": "MEDIUM",
                "message": "Review instructions",
                "file": "SKILL.md",
                "start_line": 4,
                "explanation": None,
                "remediation": None,
            }
        ],
        "limitations": [],
    }

    files: Final = {**FILES, "SKILL.md": b"Legacy instructions"} if legacy else FILES

    def respond(request: httpx.Request) -> httpx.Response:
        with zipfile.ZipFile(io.BytesIO(request.content)) as archive:
            assert {name: archive.read(name) for name in archive.namelist()} == files
        return httpx.Response(200, json=report)

    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(skill_scanning, "get_async_httpx_client", lambda *_args, **_kwargs: handler)
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {
            "skill_scanner": {
                "endpoint": "https://scanner.example/scan",
                "api_key_env": "DRAFT_SCANNER_TEST_KEY",
            }
        },
    )
    monkeypatch.setenv("DRAFT_SCANNER_TEST_KEY", "test")
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "repo-main/skills/notes/"))
    async with handler.client:
        response = await hub.client.post(
            f"{HUB}/scan",
            headers=_headers(MEMBER_KEY),
            data={"source": json.dumps({"url": "https://github.com/example/repo", "path": "skills/notes"})}
            if from_url
            else None,
            files=None if from_url else {"file": ("draft.zip", _zip(files))},
        )
    assert response.status_code == 200, response.text
    assert response.json() == report
    assert hub.database.litellm_skillsubmission.rows == ()
    hub.plugins.create.assert_not_awaited()
    hub.archives.upsert.assert_not_awaited()


@pytest.mark.parametrize("key,status", ((VIEWER_KEY, 403), (MEMBER_KEY, 503)))
async def test_draft_scans_require_a_writer_and_configured_scanner(hub: HubClient, key: str, status: int) -> None:
    response = await hub.client.post(f"{HUB}/scan", headers=_headers(key), files={"file": ("skill.zip", _zip(FILES))})
    assert response.status_code == status, response.text


async def test_draft_scan_timeout_returns_gateway_timeout(hub: HubClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.discovery_endpoints import skill_scanning

    def timed_out(_request: httpx.Request) -> httpx.Response:
        raise asyncio.TimeoutError

    handler = AsyncHTTPHandler(transport=httpx.MockTransport(timed_out))
    monkeypatch.setattr(skill_scanning, "get_async_httpx_client", lambda *_args, **_kwargs: handler)
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {
            "skill_scanner": {"endpoint": "https://scanner.example/scan", "api_key_env": "DRAFT_SCANNER_TEST_KEY"},
        },
    )
    monkeypatch.setenv("DRAFT_SCANNER_TEST_KEY", "test")
    async with handler.client:
        result = await hub.client.post(
            f"{HUB}/scan", headers=_headers(MEMBER_KEY), files={"file": ("skill.zip", _zip(FILES))}
        )
    assert result.status_code == 504, result.text
    assert result.json() == {"detail": "Scan timed out. Try scanning again."}


async def test_draft_scan_limit_leaves_room_to_publish(hub: HubClient) -> None:
    archive = _zip(FILES)
    for _ in range(10):
        response = await hub.client.post(
            f"{HUB}/scan", headers=_headers(MASTER_KEY), files={"file": ("skill.zip", archive)}
        )
        assert response.status_code == 503, response.text
    limited = await hub.client.post(f"{HUB}/scan", headers=_headers(MASTER_KEY), files={"file": ("skill.zip", archive)})
    assert limited.status_code == 429 and limited.headers["retry-after"] == "60", limited.text
    published = await _upload(hub, archive, MASTER_KEY)
    assert published.status_code == 200, published.text


async def test_unconfigured_scanning_preserves_manual_approval(pending_hub: HubClient) -> None:
    hub = pending_hub
    created = await _upload(hub, _zip(FILES), MEMBER_KEY, version=None)
    path = f"/skill-hub/submissions/{created.json()['submission_id']}"
    state = await hub.client.get(path + "/scan", headers=_headers(MASTER_KEY))
    assert state.status_code == 200, state.text
    assert state.json() == {"configured": False, "scan": None}
    unavailable = await hub.client.post(path + "/scan", headers=_headers(MASTER_KEY))
    assert unavailable.status_code == 503, unavailable.text
    approved = await hub.client.put(path + "/approve", headers=_headers(MASTER_KEY))
    assert approved.status_code == 200, approved.text
    assert approved.json()["submission"]["status"] == "approved"


@pytest.mark.parametrize("scanner_status", (200, 503), ids=("report", "error"))
async def test_configured_scan_persists_result_without_changing_manual_approval(
    pending_hub: HubClient,
    monkeypatch: pytest.MonkeyPatch,
    scanner_status: int,
) -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.discovery_endpoints import skill_scanning

    hub: Final = pending_hub
    report: Final = {
        "scanner_version": "test-version",
        "complete": True,
        "scan_mode": "static-only",
        "risk_score": 0,
        "findings": [],
        "limitations": [],
    }

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer scanner-only-token"
        return httpx.Response(scanner_status, json=report)

    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond))

    def scanner_client(provider: str, params: Mapping[str, object]) -> AsyncHTTPHandler:
        return handler

    monkeypatch.setattr(skill_scanning, "get_async_httpx_client", scanner_client)
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {
            "skill_scanner": {
                "endpoint": "https://scanner.example/scan",
                "api_key_env": "SCANNER_TEST_KEY",
            }
        },
    )
    monkeypatch.setenv("SCANNER_TEST_KEY", "scanner-only-token")
    created: Final = await _upload(hub, _zip(FILES), MEMBER_KEY, version=None)
    path: Final = f"/skill-hub/submissions/{created.json()['submission_id']}"
    before: Final = (await hub.client.get(path, headers=_headers(MASTER_KEY))).json()
    async with handler.client:
        started: Final = await hub.client.post(path + "/scan", headers=_headers(MASTER_KEY))
    assert started.status_code == 200, started.text
    completed: Final = (await hub.client.get(path + "/scan", headers=_headers(MASTER_KEY))).json()["scan"]
    assert completed["id"] == started.json()["scan"]["id"]
    expected: Final = ("completed", report) if scanner_status == 200 else ("failed", None)
    assert (completed["status"], completed["report"]) == expected
    assert completed["error"] is None if scanner_status == 200 else "HTTP 503" in completed["error"]
    monkeypatch.setattr(proxy_server, "general_settings", {"skill_scanner": {"endpoint": "invalid"}})
    retained: Final = await hub.client.get(path + "/scan", headers=_headers(MASTER_KEY))
    assert retained.status_code == 200 and retained.json() == {"configured": False, "scan": completed}
    unavailable: Final = await hub.client.post(path + "/scan", headers=_headers(MASTER_KEY))
    assert unavailable.status_code == 503 and "configuration is invalid" in unavailable.text
    assert (await hub.client.get(path, headers=_headers(MASTER_KEY))).json() == before
    approved: Final = await hub.client.put(path + "/approve", headers=_headers(MASTER_KEY))
    assert approved.status_code == 200 and approved.json()["submission"]["status"] == "approved"


async def test_catalog_filters_metadata_before_pagination_and_preserves_tag_facets(hub: HubClient) -> None:
    hub.plugins.find_many.return_value = [
        prisma_models.LiteLLM_ClaudeCodePluginTable(
            id=name,
            name=name,
            enabled=True,
            anonymous_download_count=0,
            created_by="author@example.test",
            created_at=datetime(2026, 1, 2),
            updated_at=datetime(2026, 2, 3),
            manifest_json=json.dumps(
                {
                    "source": {"source": "github", "repo": "example/skills"},
                    "keywords": tags,
                    "_litellm_published_by": "publisher@example.test",
                    **(
                        {"_litellm_review": {"approved_by": "reviewer@example.test", "security_scan_passed": scanned}}
                        if approved
                        else {}
                    ),
                }
            ),
        )
        for name, tags, approved, scanned in (
            ("a-other", ["support"], False, False),
            ("b-review", ["engineering"], True, False),
            ("c-review", ["engineering"], True, True),
        )
    ]
    response = await hub.client.get(
        HUB,
        headers=_headers(MASTER_KEY),
        params={
            "query": " REVIEWER ",
            "tag": "ENGINEERING",
            "limit": 1,
            "offset": 1,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert body["tags"] == ["engineering", "support"]
    assert [skill["name"] for skill in body["skills"]] == ["c-review"]
    skill = body["skills"][0]
    assert skill["created_by"] == "author@example.test"
    assert skill["published_by"] == "publisher@example.test"
    assert skill["approved_by"] == "reviewer@example.test"
    assert skill["created_at"].startswith("2026-01-02")
    assert skill["updated_at"].startswith("2026-02-03")
    assert skill["security_scan_passed"] is True
    scanned = await hub.client.get(HUB, headers=_headers(MASTER_KEY), params={"security_scan_passed": "true"})
    assert [skill["name"] for skill in scanned.json()["skills"]] == ["c-review"]
    unscanned = await hub.client.get(HUB, headers=_headers(MASTER_KEY), params={"security_scan_passed": "false"})
    assert [skill["name"] for skill in unscanned.json()["skills"]] == ["a-other", "b-review"]
    assert unscanned.json()["skills"][0]["approved_by"] is None


@pytest.mark.parametrize("has_issues", (False, True))
async def test_admin_approval_does_not_override_scan_result(pending_hub: HubClient, has_issues: bool) -> None:
    hub: Final = pending_hub
    pending: Final = await _upload(hub, _zip(FILES), MEMBER_KEY, version=None)
    receipt: Final = pending.json()
    submission: Final = hub.database.litellm_skillsubmission.rows[0]
    digest: Final = hashlib.sha256(submission.archive_content.decode()).hexdigest()
    await hub.database.litellm_skillsubmission.update(
        where={"id": submission.id},
        data={
            "scan_json": json.dumps(
                {
                    "id": "scan",
                    "requested_by": "admin",
                    "started_at": "2026-01-01T00:00:00Z",
                    "expires_at": "2026-01-01T00:03:00Z",
                    "status": "completed",
                    "archive_sha256": digest,
                    "report": {
                        "scanner_version": "test",
                        "scan_mode": "static-only",
                        "complete": True,
                        "risk_score": 0,
                        "findings": [{"rule_id": "rule", "severity": "LOW", "message": "Issue", "file": "SKILL.md"}]
                        if has_issues
                        else [],
                    },
                }
            )
        },
    )
    approved: Final = await hub.client.put(
        f"/skill-hub/submissions/{receipt['submission_id']}/approve",
        headers=_headers(MASTER_KEY),
    )
    assert approved.status_code == 200
    skill: Final = approved.json()["skill"]
    assert skill["security_scan_passed"] is not has_issues
    assert skill["created_by"] == MEMBER_KEY
    assert skill["approved_by"] == approved.json()["submission"]["reviewed_by"]
    assert skill["published_by"] == skill["approved_by"]
    _stored_upload(hub)
    listed: Final = (await hub.client.get(HUB, headers=_headers(MASTER_KEY))).json()["skills"][0]
    assert listed["security_scan_passed"] is not has_issues
    assert listed["published_by"] == skill["published_by"]


@pytest.mark.parametrize(
    "field,order,expected",
    [
        ("name", "asc", "a"),
        ("name", "desc", "c"),
        ("download_count", "desc", "a"),
        ("download_count", "asc", "b"),
        ("updated_at", "desc", "c"),
        ("updated_at", "asc", "b"),
    ],
)
async def test_catalog_sorts_all_matches_before_pagination(
    hub: HubClient,
    field: str,
    order: str,
    expected: str,
) -> None:
    hub.plugins.find_many.return_value = [
        prisma_models.LiteLLM_ClaudeCodePluginTable(
            id=name,
            name=name,
            enabled=True,
            anonymous_download_count=0,
            updated_at=datetime(2026, 1, day),
            manifest_json=json.dumps({"source": {"source": "github", "repo": "example/skills"}}),
        )
        for name, day in (("a", 2), ("b", 1), ("c", 3))
    ]
    hub.database.query_raw.return_value = [
        {"id": name, "download_count": count} for name, count in (("a", 8), ("b", 0), ("c", 3))
    ]
    response = await hub.client.get(
        HUB,
        headers=_headers(PLAIN_KEY),
        params={
            "sort_by": field,
            "sort_order": order,
            "limit": 1,
            "offset": 0,
        },
    )
    assert response.status_code == 200, response.text
    assert [skill["name"] for skill in response.json()["skills"]] == [expected]


async def _restorable_version(hub: HubClient) -> prisma_models.LiteLLM_ClaudeCodePluginVersion:
    assert (await _upload(hub, _zip(FILES), version="1.0.0")).status_code == 200
    original: Final = _stored_upload(hub, enabled=False)
    history: Final = hub.database.litellm_claudecodepluginversion
    retained: Final = prisma_models.LiteLLM_ClaudeCodePluginVersion.model_validate(
        {
            "id": "retained",
            **history.create.await_args.kwargs["data"],
        }
    )
    history.count.return_value = 1
    history.find_first.return_value = retained
    hub.database.query_raw.return_value = [
        {
            "id": retained.id,
            "version": retained.version,
            "description": retained.description,
            "manifest": json.loads(retained.manifest_json),
            "published_at": retained.published_at,
            "published_by": retained.published_by,
            "archive_available": True,
        }
    ]
    hub.plugins.find_unique.return_value = original.model_copy(
        update={
            "version": "2.0.0",
            "description": "Current description",
            "updated_at": datetime(2026, 1, 2),
        }
    )
    return retained


def _restore_body() -> dict[str, object]:
    return {"expected_skill_id": "hub-id", "expected_updated_at": "2026-01-02T00:00:00"}


@pytest.mark.asyncio
async def test_restore_republishes_retained_bytes_and_metadata_with_new_version(hub: HubClient) -> None:
    retained: Final = await _restorable_version(hub)
    response: Final = await hub.client.post(
        f"{HUB}/{NAME}/versions/retained/restore",
        headers=_headers(MASTER_KEY),
        json=_restore_body(),
    )
    assert response.status_code == 200, response.text
    assert response.json()["version"] == "2.0.1"
    assert response.json()["description"] == retained.description
    assert response.json()["id"] == "hub-id"
    assert response.json()["visibility"] == "private"
    assert response.json()["approved_by"] is None
    assert response.json()["security_scan_passed"] is False
    latest: Final = hub.database.litellm_claudecodepluginversion.create.await_args.kwargs["data"]
    assert latest["content"] == retained.content
    assert latest["version"] == "2.0.1"
    assert json.loads(latest["manifest_json"])["agent_skill"] == json.loads(retained.manifest_json)["agent_skill"]
    assert retained.version == "1.0.0"
    assert latest["published_by"] == response.json()["published_by"]


@pytest.mark.parametrize("scan_passed", (True, False))
@pytest.mark.asyncio
async def test_restore_carries_retained_scan_and_credits_restoring_admin(hub: HubClient, scan_passed: bool) -> None:
    retained: Final = await _restorable_version(hub)
    manifest: Final = {
        **json.loads(retained.manifest_json),
        "_litellm_review": {"approved_by": "previous-admin", "security_scan_passed": scan_passed},
    }
    hub.database.query_raw.return_value = [{**row, "manifest": manifest} for row in hub.database.query_raw.return_value]
    hub.database.litellm_claudecodepluginversion.find_first.return_value = retained.model_copy(
        update={
            "manifest_json": json.dumps(manifest),
        }
    )
    response: Final = await hub.client.post(
        f"{HUB}/{NAME}/versions/retained/restore",
        headers=_headers(MASTER_KEY),
        json=_restore_body(),
    )
    assert response.status_code == 200, response.text
    assert response.json()["security_scan_passed"] is scan_passed
    assert response.json()["approved_by"] == response.json()["published_by"] == "default_user_id"
    latest: Final = hub.database.litellm_claudecodepluginversion.create.await_args.kwargs["data"]
    assert json.loads(latest["manifest_json"])["_litellm_review"] == {
        "approved_by": "default_user_id",
        "security_scan_passed": scan_passed,
    }
    assert latest["published_by"] == "default_user_id"


@pytest.mark.parametrize(
    "key,status",
    (
        (GRANTED_KEY, 403),
        (PLAIN_KEY, 403),
        (MEMBER_KEY, 403),
        (VIEWER_KEY, 403),
        (None, 401),
    ),
)
@pytest.mark.asyncio
async def test_restore_rejects_nonadmins_even_with_skill_grants(hub: HubClient, key: str | None, status: int) -> None:
    await _restorable_version(hub)
    hub.plugins.update.reset_mock()
    response: Final = await hub.client.post(
        f"{HUB}/{NAME}/versions/retained/restore",
        headers=_headers(key),
        json=_restore_body(),
    )
    assert response.status_code == status, response.text
    hub.plugins.update.assert_not_awaited()


@pytest.mark.parametrize(
    "change,status",
    (
        ({"expected_skill_id": "deleted-skill"}, 409),
        ({"expected_updated_at": "2026-01-01T00:00:00"}, 409),
        ({"expected_updated_at": None}, 409),
        ({"version": "invalid"}, 400),
        ({"version": "1.0.0"}, 400),
        ({"_litellm_review": {"approved_by": "forged", "security_scan_passed": True}}, 422),
    ),
)
@pytest.mark.asyncio
async def test_restore_rejects_stale_state_and_invalid_requests(
    hub: HubClient,
    change: Mapping[str, object],
    status: int,
) -> None:
    await _restorable_version(hub)
    hub.plugins.update.reset_mock()
    response: Final = await hub.client.post(
        f"{HUB}/{NAME}/versions/retained/restore",
        headers=_headers(MASTER_KEY),
        json={**_restore_body(), **change},
    )
    assert response.status_code == status, response.text
    hub.plugins.update.assert_not_awaited()


@pytest.mark.parametrize("missing,status", (("version", 404), ("content", 409), ("source_reference", 409)))
@pytest.mark.asyncio
async def test_restore_requires_a_retained_verified_archive(hub: HubClient, missing: str, status: int) -> None:
    await _restorable_version(hub)
    if missing == "version":
        hub.database.query_raw.return_value = []
    elif missing == "source_reference":
        hub.database.query_raw.return_value = [
            {**row, "archive_available": False} for row in hub.database.query_raw.return_value
        ]
    else:
        hub.database.litellm_claudecodepluginversion.find_first.return_value = None
    hub.plugins.update.reset_mock()
    response: Final = await hub.client.post(
        f"{HUB}/{NAME}/versions/retained/restore",
        headers=_headers(MASTER_KEY),
        json=_restore_body(),
    )
    assert response.status_code == status, response.text
    hub.plugins.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_restore_checks_the_snapshot_again_under_the_publication_lock(hub: HubClient) -> None:
    await _restorable_version(hub)
    current: Final = hub.plugins.find_unique.return_value
    hub.plugins.find_unique.side_effect = [
        current,
        current.model_copy(update={"updated_at": datetime(2026, 1, 3)}),
    ]
    hub.plugins.update.reset_mock()
    response: Final = await hub.client.post(
        f"{HUB}/{NAME}/versions/retained/restore",
        headers=_headers(MASTER_KEY),
        json=_restore_body(),
    )
    assert response.status_code == 409, response.text
    hub.plugins.update.assert_not_awaited()


@pytest.mark.parametrize("key,expected", [(OTHER_KEY, 404), (MASTER_KEY, 404), (VIEWER_KEY, 403), (PLAIN_KEY, 403)])
async def test_only_original_submitter_can_edit_or_withdraw(pending_hub: HubClient, key: str, expected: int) -> None:
    hub: Final = pending_hub
    created: Final = await _upload(hub, _zip(FILES), MEMBER_KEY)
    path: Final = f"/skill-hub/submissions/{created.json()['submission_id']}"
    for suffix in ("", "/upload", "/withdraw"):
        response: Final = await hub.client.put(
            path + suffix,
            headers=_headers(key),
            **(
                {"data": {"expected_revision": "0"}, "files": {"file": ("edit.zip", _zip(FILES))}}
                if suffix == "/upload"
                else {"json": {"expected_revision": 0}}
            ),
        )
        assert response.status_code == expected, response.text
    own: Final = (await hub.client.get(path, headers=_headers(MEMBER_KEY))).json()["submission"]
    assert (own["revision"], own["status"], own["can_edit"]) == (0, "pending_review", True)
    admin: Final = (await hub.client.get(path, headers=_headers(MASTER_KEY))).json()["submission"]
    assert admin["can_edit"] is False
    hub.plugins.create.assert_not_awaited()


async def test_pending_edits_preserve_owner_and_files_until_fresh_review(pending_hub: HubClient) -> None:
    hub: Final = pending_hub
    created: Final = await _upload(hub, _zip(FILES), MEMBER_KEY)
    path: Final = f"/skill-hub/submissions/{created.json()['submission_id']}"
    before: Final = (await hub.client.get(path, headers=_headers(MEMBER_KEY))).json()["submission"]
    for field in ("installation_preference", "installationPreference", "descripton"):
        invalid: Final = await _edit_metadata(hub, path, {"expected_revision": 0, field: "required"})
        assert invalid.status_code == 422, invalid.text
        assert (await hub.client.get(path, headers=_headers(MEMBER_KEY))).json()["submission"] == before
    edited: Final = await hub.client.put(
        path,
        headers=_headers(MEMBER_KEY),
        json={
            "expected_revision": 0,
            "description": "Revised metadata",
            "version": "3.0.0",
            "keywords": ["review"],
        },
    )
    assert edited.status_code == 200, edited.text
    result: Final = edited.json()
    assert (result["revision"], result["submitted_by"], result["created_at"], result["base_updated_at"]) == (
        1,
        before["submitted_by"],
        before["created_at"],
        before["base_updated_at"],
    )
    assert result["proposal"]["description"] == "Revised metadata"
    _assert_portable(await hub.client.get(path + "/archive", headers=_headers(MEMBER_KEY)))
    retained: Final = await hub.client.put(
        path,
        headers=_headers(MEMBER_KEY),
        json={
            "expected_revision": 1,
            "version": "3.0.0",
        },
    )
    assert retained.status_code == 200, retained.text
    assert retained.json()["proposal"] == result["proposal"]
    for body in ({}, {"expected_revision": 0}):
        stale: Final = await hub.client.put(path + "/approve", headers=_headers(MASTER_KEY), json=body or None)
        assert stale.status_code == 409, stale.text
    assert (await hub.client.put(path, headers=_headers(MEMBER_KEY), json={"expected_revision": 0})).status_code == 409
    hub.plugins.create.assert_not_awaited()
    approved: Final = await hub.client.put(
        path + "/approve", headers=_headers(MASTER_KEY), json={"expected_revision": 2}
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["skill"]["description"] == "Revised metadata"
    assert approved.json()["skill"]["version"] == "3.0.0"
    for suffix in ("", "/withdraw"):
        assert (
            await hub.client.put(path + suffix, headers=_headers(MEMBER_KEY), json={"expected_revision": 1})
        ).status_code == 409


async def test_withdrawn_submission_cannot_be_edited_reviewed_or_published(pending_hub: HubClient) -> None:
    hub: Final = pending_hub
    created: Final = await _upload(hub, _zip(FILES), MEMBER_KEY)
    path: Final = f"/skill-hub/submissions/{created.json()['submission_id']}"
    withdrawn: Final = await hub.client.put(
        path + "/withdraw", headers=_headers(MEMBER_KEY), json={"expected_revision": 0}
    )
    assert withdrawn.status_code == 200, withdrawn.text
    assert (withdrawn.json()["status"], withdrawn.json()["can_edit"], withdrawn.json()["reviewed_by"]) == (
        "withdrawn",
        False,
        None,
    )
    assert withdrawn.json()["has_archive"] is False
    assert (await hub.client.get(path + "/archive", headers=_headers(MEMBER_KEY))).status_code == 404
    for suffix, key in (("", MEMBER_KEY), ("/withdraw", MEMBER_KEY), ("/approve", MASTER_KEY), ("/reject", MASTER_KEY)):
        response: Final = await hub.client.put(path + suffix, headers=_headers(key), json={"expected_revision": 0})
        assert response.status_code == 409, response.text
    listed: Final = await hub.client.get("/skill-hub/submissions?status=withdrawn", headers=_headers(MEMBER_KEY))
    assert listed.json()["count"] == 1
    hub.plugins.create.assert_not_awaited()


@pytest.mark.parametrize(
    "version,target,published",
    (
        (None, None, "1.0.0"),
        ("2.1.0", "2.1.0", "2.1.0"),
        ("", None, "1.0.0"),
    ),
)
@pytest.mark.parametrize("portable", (True, False))
async def test_pending_archive_edit_revalidates_and_clears_scan(
    pending_hub: HubClient,
    version: str | None,
    target: str | None,
    published: str,
    portable: bool,
) -> None:
    hub: Final = pending_hub
    files: Final = FILES if portable else {"SKILL.md": b"Use the supplied notes.\n"}
    created: Final = await _upload(hub, _zip(files), MEMBER_KEY, metadata={"name": "registry-alias"})
    assert created.status_code == 200, created.text
    identifier: Final = created.json()["submission_id"]
    path: Final = f"/skill-hub/submissions/{identifier}"
    await hub.database.litellm_skillsubmission.update(where={"id": identifier}, data={"scan_json": "old scan"})
    invalid: Final = await hub.client.put(
        path + "/upload",
        headers=_headers(MEMBER_KEY),
        data={"expected_revision": "0"},
        files={"file": ("invalid.zip", b"invalid")},
    )
    assert invalid.status_code == 422, invalid.text
    updated_files: Final = {
        **files,
        "references/guide.md": b"Revised pending instructions.\n",
        "SKILL.md": files["SKILL.md"].replace(b"Summarize synthetic notes.", b"Summarize revised notes."),
    }
    edited: Final = await _replace_archive(
        hub,
        path,
        updated_files,
        {"expected_revision": "0", **({"version": version} if version is not None else {})},
    )
    assert edited.status_code == 200, edited.text
    assert edited.json()["revision"] == 1
    assert edited.json()["proposal"]["version"] == target
    assert edited.json()["proposal"]["description"] == ("Summarize revised notes." if portable else None)
    stored: Final = await hub.database.litellm_skillsubmission.find_unique(where={"id": identifier})
    assert stored.scan_json is None
    archive: Final = await hub.client.get(path + "/archive", headers=_headers(MEMBER_KEY))
    with zipfile.ZipFile(io.BytesIO(archive.content)) as content:
        assert (
            content.read("references/guide.md" if portable else "skills/registry-alias/references/guide.md")
            == (updated_files["references/guide.md"])
        )
    hub.plugins.create.assert_not_awaited()
    approved: Final = await _edit_metadata(hub, path + "/approve", {"expected_revision": 1}, MASTER_KEY)
    assert approved.status_code == 200, approved.text
    assert approved.json()["skill"]["version"] == published
    wrapper: Final = hub.archives.create.await_args.kwargs["data"]["content"].decode()
    with zipfile.ZipFile(io.BytesIO(wrapper)) as content:
        assert content.read("skills/registry-alias/SKILL.md") == updated_files["SKILL.md"]


@pytest.mark.parametrize("published_version", (None, "legacy", "2.0.0"))
@pytest.mark.parametrize("replacement", (False, True), ids=("metadata", "archive"))
@pytest.mark.parametrize("send_null", (False, True), ids=("omitted", "null"))
async def test_pending_update_uses_automatic_version_unless_explicitly_supplied(
    pending_hub: HubClient,
    published_version: str | None,
    replacement: bool,
    send_null: bool,
) -> None:
    hub: Final = pending_hub
    assert (await _upload(hub, _zip(FILES))).status_code == 200
    original: Final = _stored_upload(hub)
    hub.plugins.find_unique.return_value = original.model_copy(update={"version": published_version})
    created: Final = await hub.client.put(
        f"{HUB}/{NAME}",
        headers=_headers(MEMBER_KEY),
        json={"version": "3.0.0"},
    )
    assert created.status_code == 200, created.text
    path: Final = f"/skill-hub/submissions/{created.json()['submission_id']}"
    edited: Final = (
        await _replace_archive(hub, path, FILES, {"expected_revision": "0", "version": "3.0.0"})
        if replacement
        else await _edit_metadata(hub, path, {"expected_revision": 0, "version": "3.0.0"})
    )
    assert edited.status_code == 200, edited.text
    assert edited.json()["proposal"]["version"] == "3.0.0"
    retained: Final = (await hub.client.get(path, headers=_headers(MEMBER_KEY))).json()
    cleared: Final = (
        await _replace_archive(hub, path, FILES, {"expected_revision": "1", **({"version": ""} if send_null else {})})
        if replacement
        else await _edit_metadata(hub, path, {"expected_revision": 1, **({"version": None} if send_null else {})})
    )
    if published_version == "2.0.0":
        assert cleared.status_code == 200, cleared.text
        assert cleared.json()["proposal"]["version"] is None
        approved: Final = await _edit_metadata(hub, path + "/approve", {"expected_revision": 2}, MASTER_KEY)
        assert approved.status_code == 200, approved.text
        assert approved.json()["skill"]["version"] == "2.0.1"
        return
    assert cleared.status_code == 409, cleared.text
    assert "explicit semantic version" in cleared.json()["detail"]
    assert (await hub.client.get(path, headers=_headers(MEMBER_KEY))).json() == retained
    hub.plugins.update.assert_not_awaited()


REGISTRY_METADATA: Final = {
    "description": "Registered skill description",
    "author": {"name": "Example Author", "email": "author@example.org"},
    "category": "Development",
    "domain": "Engineering",
    "namespace": "tools",
    "keywords": ["review,build", "notes"],
    "homepage": "https://docs.example.org/skills",
}


@pytest.mark.parametrize("key", (MASTER_KEY, MEMBER_KEY))
async def test_reference_registration_preserves_sources_and_metadata_without_fetching(
    pending_hub: HubClient,
    key: str,
) -> None:
    hub: Final = pending_hub
    source: Final = {"source": "url", "url": "https://gitlab.com/example/skills"}
    created: Final = await hub.client.post(
        f"{HUB}/import",
        headers=_headers(key),
        json={"name": NAME, "source": source, **REGISTRY_METADATA},
    )
    assert created.status_code == 200, created.text
    if key == MEMBER_KEY:
        path: Final = f"/skill-hub/submissions/{created.json()['submission_id']}"
        hub.plugins.create.assert_not_awaited()
        approved: Final = await _edit_metadata(hub, path + "/approve", {"expected_revision": 0}, MASTER_KEY)
        assert approved.status_code == 200, approved.text
    _stored_plugin(hub)
    details: Final = await hub.client.get(f"{HUB}/{NAME}", headers=_headers(MASTER_KEY))
    listed: Final = await hub.client.get(HUB, headers=_headers(MASTER_KEY))
    assert details.json() == listed.json()["skills"][0]
    assert details.json()["version"] == "1.0.0" and details.json()["download_url"] is None
    assert {field: details.json()[field] for field in REGISTRY_METADATA} == REGISTRY_METADATA
    assert details.json()["source"] == source
    hub.upstream.assert_not_called()
    hub.archives.create.assert_not_awaited()


@pytest.mark.parametrize("field", ("installation_preference", "installationPreference", "descripton"))
@pytest.mark.parametrize("operation", ("register", "upload", "import", "import-metadata", "update"))
@pytest.mark.parametrize("value", ("required", None))
async def test_skill_hub_rejects_unknown_metadata_fields(
    hub: HubClient,
    field: str,
    operation: str,
    value: str | None,
) -> None:
    preference: Final = {field: value}
    response: Final = (
        await _upload(hub, _zip(FILES), version=None, metadata={"name": NAME, **preference})
        if operation == "upload"
        else await hub.client.request(
            "PUT" if operation == "update" else "POST",
            f"{HUB}/{NAME}" if operation == "update" else f"{HUB}/import",
            headers=_headers(MASTER_KEY),
            json={
                "register": {"name": NAME, "source": {"source": "github", "repo": "example/skills"}, **preference},
                "import": {"url": "https://github.com/example/skills", **preference},
                "import-metadata": {
                    "url": "https://github.com/example/skills",
                    "metadata": {"name": NAME, **preference},
                },
                "update": preference,
            }[operation],
        )
    )
    assert response.status_code == 422, response.text
    hub.plugins.create.assert_not_awaited()
    hub.plugins.update.assert_not_awaited()
    hub.upstream.assert_not_called()


@pytest.mark.parametrize("operation", ("upload", "import"))
async def test_portable_creation_accepts_registry_overrides_and_rejects_conflicting_versions(
    hub: HubClient,
    operation: str,
) -> None:
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "repository/"))
    metadata: Final = {"name": "registry-alias", "version": "3.0.0", **REGISTRY_METADATA}
    body: Final = {"url": "https://github.com/example/skills", "metadata": metadata}
    conflict: Final = (
        await _upload(hub, _zip(FILES), metadata=metadata)
        if operation == "upload"
        else await hub.client.post(f"{HUB}/import", headers=_headers(MASTER_KEY), json={**body, "version": "2.0.0"})
    )
    assert conflict.status_code == 400, conflict.text
    hub.plugins.create.assert_not_awaited()
    imported: Final = (
        await _upload(hub, _zip(FILES), version=None, metadata=metadata)
        if operation == "upload"
        else await hub.client.post(f"{HUB}/import", headers=_headers(MASTER_KEY), json=body)
    )
    assert imported.status_code == 200, imported.text
    assert imported.json()["name"] == "registry-alias" and imported.json()["version"] == "3.0.0"
    assert {field: imported.json()[field] for field in REGISTRY_METADATA} == REGISTRY_METADATA
    record: Final = _stored_upload(hub)
    assert json.loads(record.manifest_json)["agent_skill"]["name"] == NAME
    _assert_portable(await hub.client.get(imported.json()["download_url"]))


@pytest.mark.asyncio
async def test_local_gitlab_import_serves_cached_copy_from_litellm_without_exposing_token(
    hub: HubClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.litellm_core_utils import url_utils

    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, *args, **kwargs: [
            (url_utils.socket.AF_INET, url_utils.socket.SOCK_STREAM, 6, "", ("10.0.0.5", 0))
        ],
    )
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["gitlab.local"])
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "skills-main/"))
    test_token: Final = "unit-test-" + "local-gitlab-token"
    imported: Final = await hub.client.post(
        f"{HUB}/import",
        headers=_headers(MASTER_KEY),
        json={"url": "https://gitlab.local/team/sub/skills", "access_token": test_token},
    )
    assert imported.status_code == 200, imported.text
    payload: Final = imported.json()
    assert payload["download_url"] == f"http://test{HUB}/{NAME}/archive"
    assert payload["source"]["url"] == f"http://test{HUB}/{NAME}/archive"
    assert "gitlab.local" not in payload["download_url"]
    assert "gitlab.local" not in payload["source"]["url"]
    assert test_token not in imported.text

    record: Final = _stored_upload(hub)
    assert test_token not in record.manifest_json
    assert hub.upstream.call_count == 1
    upstream_request: Final = hub.upstream.call_args.args[0]
    assert upstream_request.headers["private-token"] == test_token
    assert upstream_request.headers["host"] == "gitlab.local"

    hub.upstream.reset_mock()
    downloaded: Final = await hub.client.get(f"{HUB}/{NAME}/archive", headers=_headers(PLAIN_KEY))
    assert downloaded.status_code == 200
    _assert_portable(downloaded)
    hub.upstream.assert_not_called()


@pytest.mark.asyncio
async def test_refresh_cached_skill_from_stored_source_updates_archive_and_preserves_metadata(
    hub: HubClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.litellm_core_utils import url_utils

    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, *args, **kwargs: [
            (url_utils.socket.AF_INET, url_utils.socket.SOCK_STREAM, 6, "", ("10.0.0.5", 0))
        ],
    )
    monkeypatch.setattr(litellm, "user_url_validation", False)

    v1_files: Final = {
        "SKILL.md": (
            f"---\nname: {NAME}\ndescription: Initial upstream description.\n---\n\nVersion 1 body.\n"
        ).encode(),
        "scripts/run.py": b"print('v1')\n",
    }
    v2_files: Final = {
        "SKILL.md": (
            f"---\nname: {NAME}\ndescription: Updated upstream description.\n---\n\nVersion 2 body.\n"
        ).encode(),
        "scripts/run.py": b"print('v2')\n",
    }
    hub.upstream.return_value = httpx.Response(200, content=_zip(v1_files, "skills-main/"))
    imported: Final = await hub.client.post(
        f"{HUB}/import",
        headers=_headers(MASTER_KEY),
        json={
            "url": "https://gitlab.local/team/sub/skills",
            "ref": "main",
            "metadata": {"name": NAME, "domain": "Engineering", "keywords": ["gitlab"]},
        },
    )
    assert imported.status_code == 200, imported.text
    imported_payload: Final = imported.json()
    assert imported_payload["version"] == "1.0.0"
    assert imported_payload["import_source"] == {
        "url": "https://gitlab.local/team/sub/skills",
        "ref": "main",
        "path": None,
        "skill": NAME,
        "git_host": "gitlab",
    }
    hub.plugins.find_unique.return_value = _stored_upload(hub)

    unchanged: Final = await hub.client.post(f"{HUB}/{NAME}/refresh", headers=_headers(MASTER_KEY))
    assert unchanged.status_code == 200, unchanged.text
    assert unchanged.json()["version"] == "1.0.0"

    hub.upstream.return_value = httpx.Response(200, content=_zip(v2_files, "skills-main/"))
    refresh_token: Final = "unit-test-" + "refresh-gitlab-token"
    refreshed: Final = await hub.client.post(
        f"{HUB}/{NAME}/refresh",
        headers=_headers(MASTER_KEY),
        json={"access_token": refresh_token, "expected_updated_at": imported_payload["updated_at"]},
    )
    assert refreshed.status_code == 200, refreshed.text
    refreshed_payload: Final = refreshed.json()
    assert refreshed_payload["version"] == "1.0.1"
    assert refreshed_payload["description"] == "Updated upstream description."
    assert refreshed_payload["domain"] == "Engineering"
    assert refreshed_payload["keywords"] == ["gitlab"]
    assert refreshed_payload["import_source"]["url"] == "https://gitlab.local/team/sub/skills"
    assert refresh_token not in refreshed.text
    assert hub.upstream.call_args.args[0].headers["private-token"] == refresh_token
    updated_data: Final = hub.plugins.update.call_args.kwargs["data"]
    assert refresh_token not in updated_data["manifest_json"]
    upserted_content: Final = hub.archives.upsert.await_args.kwargs["data"]["update"]["content"]
    hub.plugins.find_unique.return_value = _stored_upload(hub).model_copy(
        update={
            "version": updated_data["version"],
            "description": updated_data["description"],
            "manifest_json": updated_data["manifest_json"],
        }
    )
    hub.archives.find_first.return_value = prisma_models.LiteLLM_ClaudeCodePluginUpload(
        plugin_name=NAME,
        content=upserted_content,
    )
    hub.archives.find_unique.return_value = hub.archives.find_first.return_value

    content_resp: Final = await hub.client.get(f"{HUB}/{NAME}/content", headers=_headers(PLAIN_KEY))
    assert content_resp.status_code == 200
    assert "Version 2 body." in content_resp.text


@pytest.mark.asyncio
async def test_refresh_supports_legacy_origin_only_skill_and_ref_override(hub: HubClient) -> None:
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "repository/"))
    imported: Final = await hub.client.post(
        f"{HUB}/import",
        headers=_headers(MASTER_KEY),
        json={"url": "https://github.com/example/skills"},
    )
    assert imported.status_code == 200, imported.text
    record: Final = _stored_upload(hub)
    manifest: Final = json.loads(record.manifest_json)
    manifest["agent_skill"].pop("import_source", None)
    hub.plugins.find_unique.return_value = record.model_copy(update={"manifest_json": json.dumps(manifest)})

    v2_files: Final = {
        "SKILL.md": (
            f"---\nname: {NAME}\ndescription: Summarize repository diffs.\n---\n\nRefreshed from tag.\n"
        ).encode(),
    }
    hub.upstream.return_value = httpx.Response(200, content=_zip(v2_files, "repository/"))
    refreshed: Final = await hub.client.post(
        f"{HUB}/{NAME}/refresh",
        headers=_headers(MASTER_KEY),
        json={"ref": "v2.0.0"},
    )
    assert refreshed.status_code == 200, refreshed.text
    assert refreshed.json()["version"] == "1.0.1"
    assert refreshed.json()["import_source"]["ref"] == "v2.0.0"
    assert str(hub.upstream.call_args.args[0].url).endswith("/zip/v2.0.0")


@pytest.mark.asyncio
async def test_refresh_rejects_uploaded_skill_stale_timestamp_and_non_admin_creates_submission(
    pending_hub: HubClient,
) -> None:
    hub: Final = pending_hub
    uploaded: Final = await _upload(hub, _zip(FILES))
    assert uploaded.status_code == 200, uploaded.text
    hub.plugins.find_unique.return_value = _stored_upload(hub)
    not_imported: Final = await hub.client.post(f"{HUB}/{NAME}/refresh", headers=_headers(MASTER_KEY))
    assert not_imported.status_code == 409, not_imported.text
    assert "not imported" in not_imported.json()["detail"]

    hub.plugins.find_unique.return_value = None
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "repository/"))
    imported: Final = await hub.client.post(
        f"{HUB}/import",
        headers=_headers(MASTER_KEY),
        json={"url": "https://github.com/example/skills"},
    )
    assert imported.status_code == 200, imported.text
    hub.plugins.find_unique.return_value = _stored_upload(hub)

    stale: Final = await hub.client.post(
        f"{HUB}/{NAME}/refresh",
        headers=_headers(MASTER_KEY),
        json={"expected_updated_at": "2020-01-01T00:00:00Z"},
    )
    assert stale.status_code == 409, stale.text

    v2_files: Final = {
        "SKILL.md": (f"---\nname: {NAME}\ndescription: Member refresh.\n---\n\nUpdated body.\n").encode(),
    }
    hub.upstream.return_value = httpx.Response(200, content=_zip(v2_files, "repository/"))
    submitted: Final = await hub.client.post(f"{HUB}/{NAME}/refresh", headers=_headers(MEMBER_KEY))
    assert submitted.status_code == 200, submitted.text
    assert submitted.json()["status"] == "pending_review"


@pytest.mark.asyncio
async def test_refresh_survives_second_skill_added_to_upstream_repo(
    hub: HubClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "skills-main/"))
    imported: Final = await hub.client.post(
        f"{HUB}/import",
        headers=_headers(MASTER_KEY),
        json={"url": "https://gitlab.local/team/skills", "ref": "main"},
    )
    assert imported.status_code == 200, imported.text
    assert imported.json()["import_source"]["skill"] == NAME
    hub.plugins.find_unique.return_value = _stored_upload(hub)

    multi_skill_v2: Final = {
        f"skills/{NAME}/SKILL.md": (
            f"---\nname: {NAME}\ndescription: Updated in multi-skill repo.\n---\n\nVersion 2 body.\n"
        ).encode(),
        "skills/second-skill/SKILL.md": (b"---\nname: second-skill\ndescription: Added later.\n---\n\nOther skill.\n"),
    }
    hub.upstream.return_value = httpx.Response(200, content=_zip(multi_skill_v2, "skills-main/"))
    refreshed: Final = await hub.client.post(f"{HUB}/{NAME}/refresh", headers=_headers(MASTER_KEY))
    assert refreshed.status_code == 200, refreshed.text
    assert refreshed.json()["version"] == "1.0.1"
    assert refreshed.json()["description"] == "Updated in multi-skill repo."


@pytest.mark.asyncio
async def test_refresh_legacy_github_enterprise_import_accepts_git_host_override(
    hub: HubClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "skills-main/"))
    imported: Final = await hub.client.post(
        f"{HUB}/import",
        headers=_headers(MASTER_KEY),
        json={"url": "https://ghe.corp.example/org/skills", "git_host": "github"},
    )
    assert imported.status_code == 200, imported.text
    record: Final = _stored_upload(hub)
    manifest: Final = json.loads(record.manifest_json)
    manifest["agent_skill"].pop("import_source", None)
    hub.plugins.find_unique.return_value = record.model_copy(update={"manifest_json": json.dumps(manifest)})

    v2_files: Final = {
        "SKILL.md": (f"---\nname: {NAME}\ndescription: Updated on GHE.\n---\n\nGHE v2.\n").encode(),
    }
    hub.upstream.return_value = httpx.Response(200, content=_zip(v2_files, "skills-main/"))
    ghe_token: Final = "unit-test-" + "ghe-refresh-token"
    refreshed: Final = await hub.client.post(
        f"{HUB}/{NAME}/refresh",
        headers=_headers(MASTER_KEY),
        json={"git_host": "github", "access_token": ghe_token},
    )
    assert refreshed.status_code == 200, refreshed.text
    assert refreshed.json()["version"] == "1.0.1"
    assert refreshed.json()["import_source"]["git_host"] == "github"
    upstream_req: Final = hub.upstream.call_args.args[0]
    assert "/api/v3/repos/org/skills/zipball/" in str(upstream_req.url)
    assert upstream_req.headers["authorization"] == f"Bearer {ghe_token}"


@pytest.mark.asyncio
async def test_zip_replace_preserves_import_source_for_future_refresh(
    hub: HubClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    hub.upstream.return_value = httpx.Response(200, content=_zip(FILES, "skills-main/"))
    imported: Final = await hub.client.post(
        f"{HUB}/import",
        headers=_headers(MASTER_KEY),
        json={"url": "https://gitlab.local/team/skills", "ref": "main"},
    )
    assert imported.status_code == 200, imported.text
    hub.plugins.find_unique.return_value = _stored_upload(hub)

    manual_files: Final = {
        "SKILL.md": (f"---\nname: {NAME}\ndescription: Temporary hotfix.\n---\n\nHotfix body.\n").encode(),
    }
    replaced: Final = await hub.client.put(
        f"{HUB}/{NAME}/upload",
        headers=_headers(MASTER_KEY),
        files={"file": ("skill.zip", _zip(manual_files), "application/zip")},
    )
    assert replaced.status_code == 200, replaced.text
    assert replaced.json()["import_source"]["url"] == "https://gitlab.local/team/skills"
    assert replaced.json()["import_source"]["skill"] == NAME


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "expected_first_url", "expected_second_url", "archive_prefix"),
    (
        (
            "https://gitlab.local/team/sub/skills/-/tree/release/v2/skills/pdf-summarizer",
            "https://gitlab.local/api/v4/projects/team%2Fsub%2Fskills/repository/archive.zip?sha=release",
            "https://gitlab.local/api/v4/projects/team%2Fsub%2Fskills/repository/archive.zip?sha=release%2Fv2",
            "skills-release-v2/skills/pdf-summarizer/",
        ),
        (
            "https://gitlab.local/team/sub/skills/-/blob/release/v2/skills/pdf-summarizer/SKILL.md",
            "https://gitlab.local/api/v4/projects/team%2Fsub%2Fskills/repository/archive.zip?sha=release",
            "https://gitlab.local/api/v4/projects/team%2Fsub%2Fskills/repository/archive.zip?sha=release%2Fv2",
            "skills-release-v2/skills/pdf-summarizer/",
        ),
        (
            "https://gitlab.local/team/sub/skills/-/tree/release/v2",
            "https://gitlab.local/api/v4/projects/team%2Fsub%2Fskills/repository/archive.zip?sha=release",
            "https://gitlab.local/api/v4/projects/team%2Fsub%2Fskills/repository/archive.zip?sha=release%2Fv2",
            "skills-release-v2/",
        ),
        (
            "https://github.com/author/repo/tree/release/v2/skills/pdf-summarizer",
            "https://codeload.github.com/author/repo/zip/release",
            "https://codeload.github.com/author/repo/zip/release%2Fv2",
            "repo-release-v2/skills/pdf-summarizer/",
        ),
        (
            "https://github.com/author/repo/blob/release/v2/SKILL.md",
            "https://codeload.github.com/author/repo/zip/release",
            "https://codeload.github.com/author/repo/zip/release%2Fv2",
            "repo-release-v2/",
        ),
    ),
)
async def test_import_resolves_slash_branch_refs_in_pasted_browser_urls(
    hub: HubClient,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    expected_first_url: str,
    expected_second_url: str,
    archive_prefix: str,
) -> None:
    from litellm.litellm_core_utils import url_utils

    monkeypatch.setattr(
        url_utils.socket,
        "getaddrinfo",
        lambda host, *args, **kwargs: [
            (url_utils.socket.AF_INET, url_utils.socket.SOCK_STREAM, 6, "", ("10.0.0.5", 0))
        ],
    )
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["gitlab.local"])
    seen_urls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if str(request.url) == expected_second_url:
            return httpx.Response(200, content=_zip(FILES, archive_prefix))
        return httpx.Response(404, text="not found")

    hub.upstream.side_effect = respond
    imported: Final = await hub.client.post(f"{HUB}/import", headers=_headers(MASTER_KEY), json={"url": url})
    assert imported.status_code == 200, imported.text
    assert seen_urls == [expected_first_url, expected_second_url]
    _stored_upload(hub)
    downloaded: Final = await hub.client.get(f"{HUB}/{NAME}/archive", headers=_headers(PLAIN_KEY))
    assert downloaded.status_code == 200
    _assert_portable(downloaded)


@pytest.mark.asyncio
async def test_refresh_browser_url_ref_override_persists_winning_candidate_path(hub: HubClient) -> None:
    browser_url: Final = "https://github.com/author/repo/tree/release/v2/skills/pdf-summarizer"
    hub.upstream.side_effect = lambda request: (
        httpx.Response(200, content=_zip(FILES, "repo-release-v2/skills/pdf-summarizer/"))
        if str(request.url) == "https://codeload.github.com/author/repo/zip/release%2Fv2"
        else httpx.Response(404, text="not found")
    )
    imported: Final = await hub.client.post(f"{HUB}/import", headers=_headers(MASTER_KEY), json={"url": browser_url})
    assert imported.status_code == 200, imported.text
    assert imported.json()["import_source"] == {
        "url": "https://github.com/author/repo",
        "ref": "release/v2",
        "path": "skills/pdf-summarizer",
        "skill": None,
        "git_host": None,
    }
    record: Final = _stored_upload(hub)
    manifest: Final = json.loads(record.manifest_json)
    manifest["agent_skill"].pop("import_source", None)
    manifest["agent_skill"]["origin"] = browser_url
    hub.plugins.find_unique.return_value = record.model_copy(update={"manifest_json": json.dumps(manifest)})

    v2_files: Final = {
        "SKILL.md": (
            f"---\nname: {NAME}\ndescription: Summarize repository diffs.\n---\n\nRefreshed on hotfix.\n"
        ).encode(),
    }
    hub.upstream.side_effect = None
    hub.upstream.return_value = httpx.Response(200, content=_zip(v2_files, "repo-hotfix/skills/pdf-summarizer/"))
    refreshed: Final = await hub.client.post(
        f"{HUB}/{NAME}/refresh",
        headers=_headers(MASTER_KEY),
        json={"ref": "hotfix"},
    )
    assert refreshed.status_code == 200, refreshed.text
    assert refreshed.json()["import_source"] == {
        "url": "https://github.com/author/repo",
        "ref": "hotfix",
        "path": "skills/pdf-summarizer",
        "skill": None,
        "git_host": None,
    }

    updated_data: Final = hub.plugins.update.await_args.kwargs["data"]
    updated_record: Final = record.model_copy(
        update={
            "version": updated_data["version"],
            "manifest_json": updated_data["manifest_json"],
        }
    )
    v3_files: Final = {
        "SKILL.md": (
            f"---\nname: {NAME}\ndescription: Summarize repository diffs.\n---\n\nSecond refresh on hotfix.\n"
        ).encode(),
    }
    hub.plugins.find_unique.return_value = updated_record
    hub.upstream.return_value = httpx.Response(200, content=_zip(v3_files, "repo-hotfix/skills/pdf-summarizer/"))
    second_refresh: Final = await hub.client.post(
        f"{HUB}/{NAME}/refresh",
        headers=_headers(MASTER_KEY),
        json={},
    )
    assert second_refresh.status_code == 200, second_refresh.text
    assert second_refresh.json()["version"] == "1.0.2"


REFRESH_SCHEDULE: Final = "/skill-hub/refresh-schedule"
REFRESH_NOW: Final = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def _skill_files(body: str) -> Mapping[str, bytes]:
    return {"SKILL.md": f"---\nname: {NAME}\ndescription: {body} description.\n---\n\n{body} body.\n".encode()}


@pytest.fixture
async def scheduled_hub(hub: HubClient, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[HubClient]:
    from litellm.proxy.discovery_endpoints import skill_hub_auto_refresh, skill_hub_endpoints
    from tests.unit.proxy.common_utils.test_periodic_reload_schedule import _FakeConfigTable

    hub.database.litellm_config = _FakeConfigTable()
    monkeypatch.setattr(skill_hub_auto_refresh, "utc_now", lambda: REFRESH_NOW)
    monkeypatch.setitem(
        proxy_server.app.dependency_overrides, get_database, lambda: MagicMock(prisma=proxy_server.prisma_client)
    )
    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("First"), "repository/"))
    imported: Final = await hub.client.post(
        f"{HUB}/import", headers=_headers(MASTER_KEY), json={"url": "https://github.com/example/skills"}
    )
    assert imported.status_code == 200, imported.text
    _stored_upload(hub)
    hub.upstream.reset_mock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(hub.upstream), trust_env=False) as source_client:
        monkeypatch.setattr(skill_hub_endpoints, "import_http_client", lambda: source_client)
        yield hub


async def _make_refresh_overdue(hub: HubClient) -> None:
    from litellm.proxy.common_utils.periodic_reload_schedule import record_reload_run

    await record_reload_run(proxy_server.prisma_client, "skill_hub_refresh_config", REFRESH_NOW - timedelta(hours=7))


@pytest.mark.asyncio
async def test_refresh_schedule_is_admin_only_and_bounded(scheduled_hub: HubClient) -> None:
    hub: Final = scheduled_hub
    for method, path, key in (
        ("GET", REFRESH_SCHEDULE, MEMBER_KEY),
        ("POST", REFRESH_SCHEDULE, VIEWER_KEY),
        ("DELETE", REFRESH_SCHEDULE, MEMBER_KEY),
    ):
        assert (await hub.client.request(method, path, headers=_headers(key))).status_code in {401, 403}
    for hours in (0, 169):
        assert (
            await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": hours})
        ).status_code == 422
    unscheduled: Final = await hub.client.get(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY))
    assert unscheduled.json() == {
        "scheduled": False,
        "interval_hours": None,
        "last_run": None,
        "next_run": None,
        "last_result": None,
    }

    scheduled: Final = await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})
    assert scheduled.status_code == 200, scheduled.text
    assert scheduled.json() == {
        "scheduled": True,
        "interval_hours": 6,
        "last_run": None,
        "next_run": None,
        "last_result": None,
    }
    assert (await hub.client.get(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY))).json() == scheduled.json()


@pytest.mark.asyncio
async def test_scheduled_refresh_publishes_changed_sources_once_per_interval_without_credentials(
    scheduled_hub: HubClient,
) -> None:
    from litellm.proxy.discovery_endpoints.skill_hub_auto_refresh import (
        AUTO_REFRESH_PUBLISHER,
        run_scheduled_skill_refresh,
    )

    hub: Final = scheduled_hub
    prisma: Final = proxy_server.prisma_client
    assert await run_scheduled_skill_refresh(prisma) is None
    hub.upstream.assert_not_called()

    await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(unchanged=(NAME,))
    hub.plugins.update.assert_not_awaited()
    sent: Final = hub.upstream.call_args.args[0]
    assert "authorization" not in sent.headers
    assert "private-token" not in sent.headers

    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Second"), "repository/"))
    assert await run_scheduled_skill_refresh(prisma) is None
    hub.plugins.update.assert_not_awaited()

    await _make_refresh_overdue(hub)
    previous_source: Final = json.loads(hub.plugins.find_unique.return_value.manifest_json)["source"]
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(refreshed=(NAME,))
    published: Final = hub.plugins.update.await_args.kwargs["data"]
    manifest: Final = json.loads(published["manifest_json"])
    assert published["version"] == "1.0.1"
    assert published["description"] == "Second description."
    assert manifest["_litellm_published_by"] == AUTO_REFRESH_PUBLISHER
    assert manifest["agent_skill"]["import_source"]["url"] == "https://github.com/example/skills"
    assert manifest["source"]["sha256"] != previous_source["sha256"]
    assert manifest["source"]["url"] == previous_source["url"].replace(
        previous_source["sha256"], manifest["source"]["sha256"]
    )
    status: Final = await hub.client.get(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY))
    assert datetime.fromisoformat(status.json()["last_run"]) == REFRESH_NOW
    assert datetime.fromisoformat(status.json()["next_run"]) == REFRESH_NOW + timedelta(hours=6)


@pytest.mark.asyncio
async def test_scheduled_refresh_leaves_unreadable_uploaded_and_cancelled_skills_untouched(
    scheduled_hub: HubClient,
) -> None:
    from litellm.proxy.discovery_endpoints.skill_hub_auto_refresh import (
        run_scheduled_skill_refresh,
    )

    hub: Final = scheduled_hub
    prisma: Final = proxy_server.prisma_client
    await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})
    hub.upstream.return_value = httpx.Response(401)
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(
        skipped=(
            SkillHubRefreshSkip(
                name=NAME,
                reason="Unable to download the repository at the requested ref. If it is private, provide a read-only access token.",
            ),
        )
    )

    imported_record: Final = hub.plugins.find_unique.return_value
    manifest: Final = json.loads(imported_record.manifest_json)
    manifest["agent_skill"].pop("import_source")
    manifest["agent_skill"]["origin"] = None
    uploaded_record: Final = imported_record.model_copy(update={"manifest_json": json.dumps(manifest)})
    hub.plugins.find_unique.return_value = uploaded_record
    hub.plugins.find_many.return_value = [uploaded_record]
    hub.upstream.reset_mock()
    await _make_refresh_overdue(hub)
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult()
    hub.upstream.assert_not_called()

    hub.plugins.find_unique.return_value = imported_record
    hub.plugins.find_many.return_value = [imported_record]
    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Second"), "repository/"))
    cancelled: Final = await hub.client.delete(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY))
    assert cancelled.json()["scheduled"] is False
    await _make_refresh_overdue(hub)
    assert await run_scheduled_skill_refresh(prisma) is None
    hub.upstream.assert_not_called()
    hub.plugins.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduled_refresh_does_not_publish_changes_to_a_skill_approved_from_a_submission(
    scheduled_hub: HubClient,
) -> None:
    from litellm.proxy.discovery_endpoints.skill_hub_auto_refresh import (
        run_scheduled_skill_refresh,
    )

    hub: Final = scheduled_hub
    record: Final = hub.plugins.find_unique.return_value
    manifest: Final = json.loads(record.manifest_json) | {
        "_litellm_review": {"approved_by": "reviewer@example.test", "security_scan_passed": True}
    }
    approved: Final = record.model_copy(update={"manifest_json": json.dumps(manifest)})
    hub.plugins.find_unique.return_value = approved
    hub.plugins.find_many.return_value = [approved]
    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Second"), "repository/"))
    await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})

    assert await run_scheduled_skill_refresh(proxy_server.prisma_client) == SkillHubRefreshResult(
        skipped=(
            SkillHubRefreshSkip(
                name=NAME,
                reason="it was approved from a submission, so a change to its source needs an admin review",
            ),
        )
    )
    hub.upstream.assert_not_called()
    hub.plugins.update.assert_not_awaited()


def _published_update(hub: HubClient, updated_at: datetime) -> prisma_models.LiteLLM_ClaudeCodePluginTable:
    published: Final = hub.plugins.find_unique.return_value.model_copy(
        update={**hub.plugins.update.await_args.kwargs["data"], "updated_at": updated_at}
    )
    hub.plugins.find_unique.return_value = published
    hub.plugins.find_many.return_value = [published]
    return published


@pytest.mark.asyncio
async def test_scheduled_refresh_does_not_undo_a_restore_until_the_source_changes_again(
    scheduled_hub: HubClient,
) -> None:
    from litellm.proxy.discovery_endpoints.skill_hub_auto_refresh import run_scheduled_skill_refresh

    hub: Final = scheduled_hub
    prisma: Final = proxy_server.prisma_client
    history: Final = hub.database.litellm_claudecodepluginversion
    first: Final = prisma_models.LiteLLM_ClaudeCodePluginVersion.model_validate(
        {"id": "first", **history.create.await_args.kwargs["data"]}
    )
    second_source: Final = httpx.Response(200, content=_zip(_skill_files("Second"), "repository/"))
    hub.upstream.return_value = second_source
    await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(refreshed=(NAME,))
    _published_update(hub, datetime(2026, 1, 2))

    history.find_first.return_value = first
    hub.database.query_raw.return_value = [
        {
            "id": first.id,
            "version": first.version,
            "description": first.description,
            "manifest": json.loads(first.manifest_json),
            "published_at": first.published_at,
            "published_by": first.published_by,
            "archive_available": True,
        }
    ]
    restored: Final = await hub.client.post(
        f"{HUB}/{NAME}/versions/first/restore", headers=_headers(MASTER_KEY), json=_restore_body()
    )
    assert restored.status_code == 200, restored.text
    assert _published_update(hub, datetime(2026, 1, 2)).description == "First description."
    restored_again: Final = await hub.client.post(
        f"{HUB}/{NAME}/versions/first/restore", headers=_headers(MASTER_KEY), json=_restore_body()
    )
    assert restored_again.status_code == 200, restored_again.text
    republished: Final = _published_update(hub, datetime(2026, 1, 3))
    hub.database.query_raw.return_value = [
        {**hub.database.query_raw.return_value[0], "manifest": json.loads(republished.manifest_json)}
    ]
    listed: Final = await hub.client.get(f"{HUB}/{NAME}/versions", headers=_headers(MASTER_KEY))
    assert listed.status_code == 200, listed.text
    stored_manifest: Final = json.loads(republished.manifest_json)
    assert listed.json()["versions"][0]["manifest"] == {
        key: value for key, value in stored_manifest.items() if key != "_litellm_restored_over_digest"
    }
    assert "_litellm_restored_over_digest" in stored_manifest
    edited: Final = await hub.client.put(
        f"{HUB}/{NAME}",
        headers=_headers(MASTER_KEY),
        json={"description": "Edited after the restore", "expected_updated_at": "2026-01-03T00:00:00"},
    )
    assert edited.status_code == 200, edited.text
    _published_update(hub, datetime(2026, 1, 5))
    updates_after_restore: Final = hub.plugins.update.await_count

    await _make_refresh_overdue(hub)
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(
        skipped=(
            SkillHubRefreshSkip(
                name=NAME,
                reason="an admin restored or uploaded other content and the source has not changed since, so refresh it by hand to follow the source again",
            ),
        )
    )
    assert hub.plugins.update.await_count == updates_after_restore

    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Third"), "repository/"))
    await _make_refresh_overdue(hub)
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(refreshed=(NAME,))
    _published_update(hub, datetime(2026, 1, 6))

    hub.upstream.return_value = second_source
    await _make_refresh_overdue(hub)
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(refreshed=(NAME,))


@pytest.mark.asyncio
async def test_scheduled_refresh_does_not_undo_an_uploaded_replacement_until_the_source_changes(
    scheduled_hub: HubClient,
) -> None:
    from litellm.proxy.discovery_endpoints.skill_hub_auto_refresh import run_scheduled_skill_refresh

    hub: Final = scheduled_hub
    prisma: Final = proxy_server.prisma_client
    await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})
    uploaded: Final = await hub.client.put(
        f"{HUB}/{NAME}/upload",
        headers=_headers(MASTER_KEY),
        files={"file": ("skill.zip", _zip(_skill_files("Hotfix")), "application/zip")},
    )
    assert uploaded.status_code == 200, uploaded.text
    assert _published_update(hub, datetime(2026, 1, 2)).description == "Hotfix description."
    updates_after_upload: Final = hub.plugins.update.await_count

    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(
        skipped=(
            SkillHubRefreshSkip(
                name=NAME,
                reason="an admin restored or uploaded other content and the source has not changed since, so refresh it by hand to follow the source again",
            ),
        )
    )
    assert hub.plugins.update.await_count == updates_after_upload

    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Second"), "repository/"))
    await _make_refresh_overdue(hub)
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(refreshed=(NAME,))
    assert _published_update(hub, datetime(2026, 1, 3)).description == "Second description."


@pytest.mark.asyncio
async def test_scheduled_refresh_follows_the_source_again_once_it_matched_an_uploaded_replacement(
    scheduled_hub: HubClient,
) -> None:
    from litellm.proxy.discovery_endpoints.skill_hub_auto_refresh import run_scheduled_skill_refresh

    hub: Final = scheduled_hub
    prisma: Final = proxy_server.prisma_client
    first_source: Final = hub.upstream.return_value
    await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})
    uploaded: Final = await hub.client.put(
        f"{HUB}/{NAME}/upload",
        headers=_headers(MASTER_KEY),
        files={"file": ("skill.zip", _zip(_skill_files("Hotfix")), "application/zip")},
    )
    assert uploaded.status_code == 200, uploaded.text
    held: Final = _published_update(hub, datetime(2026, 1, 2))

    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Hotfix"), "repository/"))
    hub.plugins.update_many = AsyncMock(return_value=1)
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(unchanged=(NAME,))
    released: Final = hub.plugins.update_many.await_args.kwargs
    assert released["where"] == {"id": held.id, "updated_at": held.updated_at}
    assert released["data"]["updated_at"] != held.updated_at
    hub.plugins.find_unique.return_value = held.model_copy(update=released["data"])
    hub.plugins.find_many.return_value = [hub.plugins.find_unique.return_value]

    hub.upstream.return_value = first_source
    await _make_refresh_overdue(hub)
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(refreshed=(NAME,))
    assert _published_update(hub, datetime(2026, 1, 3)).description == "First description."


@pytest.mark.asyncio
async def test_scheduled_refresh_sends_a_configured_token_only_to_its_own_git_host(
    scheduled_hub: HubClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.discovery_endpoints.skill_hub_auto_refresh import (
        run_scheduled_skill_refresh,
    )

    hub: Final = scheduled_hub
    prisma: Final = proxy_server.prisma_client
    host_token: Final = "unit-test-" + "scheduled-host-token"
    literal_token: Final = "SKILL_HUB_TEST_HOST_TOKEN"
    await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})

    monkeypatch.setenv("SKILL_HUB_TEST_HOST_TOKEN", host_token)
    monkeypatch.setattr(
        proxy_server.proxy_config,
        "skill_hub_refresh_tokens",
        {"gitlab.example.com": "os.environ/SKILL_HUB_TEST_HOST_TOKEN"},
    )
    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Second"), "repository/"))
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(refreshed=(NAME,))
    other_host_request: Final = hub.upstream.call_args.args[0]
    assert other_host_request.url.host == "codeload.github.com"
    assert "authorization" not in other_host_request.headers
    assert "private-token" not in other_host_request.headers

    _stored_upload(hub)
    await _make_refresh_overdue(hub)
    monkeypatch.setattr(
        proxy_server.proxy_config, "skill_hub_refresh_tokens", {"GitHub.com": "os.environ/SKILL_HUB_TEST_HOST_TOKEN"}
    )
    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Third"), "repository/"))
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(refreshed=(NAME,))
    own_host_request: Final = hub.upstream.call_args.args[0]
    assert own_host_request.url.host == "api.github.com"
    assert own_host_request.headers["authorization"] == f"Bearer {host_token}"

    await _make_refresh_overdue(hub)
    hub.upstream.return_value = httpx.Response(401)
    rejected: Final = await run_scheduled_skill_refresh(prisma)
    assert rejected is not None
    assert [skip.name for skip in rejected.skipped] == [NAME]
    assert host_token not in rejected.skipped[0].reason

    for unusable in ("os.environ/SKILL_HUB_TEST_UNSET_TOKEN", "", None, 12345678):
        await _make_refresh_overdue(hub)
        monkeypatch.setattr(proxy_server.proxy_config, "skill_hub_refresh_tokens", {"github.com": unusable})
        hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Third"), "repository/"))
        assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(unchanged=(NAME,))
        assert "authorization" not in hub.upstream.call_args.args[0].headers

    await _make_refresh_overdue(hub)
    monkeypatch.setattr(
        proxy_server.proxy_config, "skill_hub_refresh_tokens", {"github.com": "SKILL_HUB_TEST_HOST_TOKEN"}
    )
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(unchanged=(NAME,))
    assert hub.upstream.call_args.args[0].headers["authorization"] == f"Bearer {literal_token}"

    await _make_refresh_overdue(hub)
    monkeypatch.setenv("SKILL_HUB_TEST_HOST_TOKEN", f" {host_token}\n")
    monkeypatch.setattr(
        proxy_server.proxy_config,
        "skill_hub_refresh_tokens",
        {"gitlab.example.com": None, "github.com": "os.environ/SKILL_HUB_TEST_HOST_TOKEN"},
    )
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(unchanged=(NAME,))
    assert hub.upstream.call_args.args[0].headers["authorization"] == f"Bearer {host_token}"

    await _make_refresh_overdue(hub)
    monkeypatch.setattr(proxy_server.proxy_config, "skill_hub_refresh_tokens", ["not", "a", "mapping"])
    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Third"), "repository/"))
    assert await run_scheduled_skill_refresh(prisma) == SkillHubRefreshResult(unchanged=(NAME,))
    assert "authorization" not in hub.upstream.call_args.args[0].headers


@pytest.mark.asyncio
async def test_scheduled_refresh_reads_host_token_secrets_off_the_event_loop(
    scheduled_hub: HubClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.discovery_endpoints import skill_hub_auto_refresh

    hub: Final = scheduled_hub
    lookup_threads: Final[list[int]] = []  # mutable-ok: records the thread each secret read ran on

    def read_secret(reference: str) -> str:
        lookup_threads.append(threading.get_ident())
        return "unit-test-" + reference.removeprefix("os.environ/").lower()

    await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})
    monkeypatch.setattr(skill_hub_auto_refresh, "get_secret_str", read_secret)
    monkeypatch.setattr(
        proxy_server.proxy_config, "skill_hub_refresh_tokens", {"github.com": "os.environ/SKILL_HUB_TEST_HOST_TOKEN"}
    )
    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Second"), "repository/"))

    assert await skill_hub_auto_refresh.run_scheduled_skill_refresh(
        proxy_server.prisma_client
    ) == SkillHubRefreshResult(refreshed=(NAME,))
    assert hub.upstream.call_args.args[0].headers["authorization"] == "Bearer unit-test-skill_hub_test_host_token"
    assert lookup_threads and threading.get_ident() not in lookup_threads, (
        "a secret manager read on the event loop thread stalls every other request on the worker"
    )


@pytest.mark.asyncio
async def test_scheduled_refresh_continues_after_one_skill_cannot_be_read(scheduled_hub: HubClient) -> None:
    from litellm.proxy.discovery_endpoints.skill_hub_auto_refresh import (
        run_scheduled_skill_refresh,
    )

    hub: Final = scheduled_hub
    readable: Final = hub.plugins.find_unique.return_value
    unreadable: Final = readable.model_copy(update={"name": "unreadable-skill"})

    async def find_plugin(*, where: dict[str, str], **_: object) -> object:
        if where["name"] == unreadable.name:
            raise RuntimeError("database unavailable")
        return readable

    hub.plugins.find_many.return_value = [unreadable, readable]
    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Second"), "repository/"))
    await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})
    hub.plugins.find_unique.side_effect = find_plugin

    assert await run_scheduled_skill_refresh(proxy_server.prisma_client) == SkillHubRefreshResult(
        refreshed=(NAME,),
        skipped=(SkillHubRefreshSkip(name=unreadable.name, reason="RuntimeError: database unavailable"),),
    )
    assert hub.plugins.update.await_args.kwargs["data"]["version"] == "1.0.1"
    hub.plugins.find_unique.side_effect = None
    status: Final = await hub.client.get(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY))
    assert status.json()["last_result"] == {
        "refreshed": [NAME],
        "unchanged": [],
        "skipped": [{"name": unreadable.name, "reason": "RuntimeError: database unavailable"}],
    }


@pytest.mark.asyncio
async def test_scheduled_refresh_that_finishes_after_a_later_run_does_not_replace_the_later_result(
    scheduled_hub: HubClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.discovery_endpoints import skill_hub_auto_refresh

    hub: Final = scheduled_hub
    prisma: Final = proxy_server.prisma_client
    await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})
    later_runs: Final[list[SkillHubRefreshResult | None]] = []

    async def a_later_run_starts_and_finishes_during_the_first_download(_request: httpx.Request) -> httpx.Response:
        hub.upstream.side_effect = None
        hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Second"), "repository/"))
        monkeypatch.setattr(skill_hub_auto_refresh, "utc_now", lambda: REFRESH_NOW + timedelta(hours=6))
        later_runs.append(await skill_hub_auto_refresh.run_scheduled_skill_refresh(prisma))
        return httpx.Response(503)

    hub.upstream.side_effect = a_later_run_starts_and_finishes_during_the_first_download
    first_run: Final = await skill_hub_auto_refresh.run_scheduled_skill_refresh(prisma)

    assert later_runs == [SkillHubRefreshResult(refreshed=(NAME,))]
    assert first_run is not None and [skip.name for skip in first_run.skipped] == [NAME], first_run
    status: Final = (await hub.client.get(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY))).json()
    assert status["last_result"] == {"refreshed": [NAME], "unchanged": [], "skipped": []}, status


@pytest.mark.asyncio
async def test_scheduled_refresh_updates_a_private_skill_and_keeps_it_private(scheduled_hub: HubClient) -> None:
    from litellm.proxy.discovery_endpoints.skill_hub_auto_refresh import (
        run_scheduled_skill_refresh,
    )

    hub: Final = scheduled_hub
    private: Final = hub.plugins.find_unique.return_value.model_copy(update={"enabled": False})
    hub.plugins.find_unique.return_value = private
    hub.plugins.find_many.return_value = [private]
    hub.upstream.return_value = httpx.Response(200, content=_zip(_skill_files("Second"), "repository/"))
    await hub.client.post(REFRESH_SCHEDULE, headers=_headers(MASTER_KEY), json={"interval_hours": 6})

    assert await run_scheduled_skill_refresh(proxy_server.prisma_client) == SkillHubRefreshResult(refreshed=(NAME,))
    published: Final = hub.plugins.update.await_args.kwargs["data"]
    assert published["version"] == "1.0.1"
    assert "enabled" not in published
    assert hub.plugins.find_many.await_args.kwargs["where"] == {}
