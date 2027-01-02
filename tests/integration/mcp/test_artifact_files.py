"""Publish from a remote MCP client using only a file transfer between the two tool calls."""

import asyncio
import json
from base64 import b64encode
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from typing import Final

import httpx
import psycopg
import pytest
import yaml
from pydantic import JsonValue

from integration._support.client import JSON_OBJECT, Gateway, eventually, object_value, string_value
from integration._support.mcp import JsonRpc, McpCaller, Outcome
from integration._support.process import OwnedState, owned_proxy

_TARGET: Final = {"litellm_tool_target": "litellm_artifacts"}
_TOOL: Final = "litellm_publish_files"
_INLINE: Final = "litellm_publish_artifact"
_CAP: Final = "artifact_max_per_user"
_PAGE: Final = {**_TARGET, "title": "Report", "format": "markdown", "content": "# Report"}


def _artifact_gateway(tmp_path: Path, configured_capacity: int | None = None) -> Iterator[Gateway]:
    config: Final = tmp_path / "artifacts.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model_list": [],
                "router_settings": {"redis_host": "os.environ/REDIS_HOST", "redis_port": "os.environ/REDIS_PORT"},
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "artifacts_enabled": True,
                    "coordination_redis": {"host": "os.environ/REDIS_HOST", "port": "os.environ/REDIS_PORT"},
                    **(
                        {}
                        if configured_capacity is None
                        else {"artifact_settings": {"max_artifacts_per_user": configured_capacity}}
                    ),
                },
            }
        )
    )
    with (
        httpx.Client() as client,
        owned_proxy(
            Gateway(client, token_urlsafe(32), "https://upstream.example"),
            tmp_path,
            {},
            config=config,
            state=OwnedState.PRIVATE,
            workers=2,
        ) as gateway,
    ):
        yield gateway


@pytest.fixture(scope="module")
def artifact_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    yield from _artifact_gateway(tmp_path_factory.mktemp("artifacts"))


@pytest.fixture(scope="module")
def configured_artifact_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    yield from _artifact_gateway(tmp_path_factory.mktemp("configured-artifacts"), configured_capacity=1)


def test_only_the_reserving_key_can_publish_the_uploaded_report_once(artifact_gateway: Gateway) -> None:
    gateway: Final = artifact_gateway
    with gateway.scenario() as scenario:
        owner: Final = scenario.user()
        key: Final = scenario.key(user_id=owner)
        caller: Final = McpCaller(gateway, key, "mcp")
        other: Final = McpCaller(gateway, scenario.key(user_id=owner), "mcp")
        assert _TOOL in caller.list_tools().tools
        page: Final = b'<h1>Report</h1><img src="images/chart.png">'
        png: Final = (Path(__file__).resolve().parents[2] / "white_100x100.png").read_bytes()
        files: Final = [("report.html", page), ("images/chart.png", png)]
        manifest: Final = [
            {"name": name, "size": len(data), "sha256": sha256(data).hexdigest()} for name, data in files
        ]
        unreserved: Final = gateway.client.post(
            "/public/artifact/upload", params={"upload_id": "0" * 32}, files={"files": files[0]}
        )
        assert unreserved.status_code == 404
        reserved: Final = caller.call(_TOOL, {**_TARGET, "files": manifest})
        assert reserved.ok and reserved.text
        upload: Final = json.loads(reserved.text)
        finish: Final = {**_TARGET, "upload_id": upload["upload_id"]}
        path: Final = upload["upload_path"]
        assert not caller.call(_TOOL, finish).ok
        assert gateway.client.post(path, content=page).status_code == 415
        assert gateway.client.post(path, files={"files": files[0]}).status_code == 400
        assert gateway.client.post(path, files={"files": ("too-big.html", b"x" * 100_000)}).status_code == 400
        assert (
            gateway.client.post(
                path, files=[("files", files[0]), ("files", ("chart.png", bytes([png[0] ^ 1]) + png[1:]))]
            ).status_code
            == 400
        )
        parts: Final = [("files", part) for part in files]
        staged: Final = gateway.client.post(path, files=parts)
        assert staged.status_code == 200 and staged.json() == {"upload_id": upload["upload_id"]}
        assert gateway.client.post(path, files=parts).status_code == 404
        assert not other.call(_TOOL, finish).ok
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes: Final = tuple(pool.map(lambda _: caller.call(_TOOL, finish), range(2)))
        (published,) = (outcome for outcome in outcomes if outcome.ok)
        assert published.text and all(outcome.status == 200 for outcome in outcomes)
        artifact: Final = json.loads(published.text)
        assert artifact["visibility"] == "private" and artifact["owner_user_id"] == owner
        opened: Final = gateway.request("GET", f"/artifact/{artifact['artifact_id']}", key=key)
        assert opened.status_code == 200
        expected: Final = page.replace(b"images/chart.png", b"data:image/png;base64," + b64encode(png))
        assert opened.json()["source"] == {"format": "html", "content": expected.decode()}
        assert not caller.call(_TOOL, finish).ok


def test_rate_limited_publish_can_retry_the_same_large_utf8_upload(artifact_gateway: Gateway) -> None:
    gateway: Final = artifact_gateway
    with gateway.scenario() as scenario:
        key: Final = scenario.key(user_id=scenario.user(), mcp_rpm_limit={"artifacts": 1})
        caller: Final = McpCaller(gateway, key, "mcp")
        page: Final = "<p>café</p>".encode() + b" " * (1024 * 1024)
        report: Final = {"name": "report.html", "size": len(page), "sha256": sha256(page).hexdigest()}
        reserved: Final = caller.call(_TOOL, {**_TARGET, "files": [report]})
        assert reserved.ok and reserved.text
        upload: Final = json.loads(reserved.text)
        staged: Final = gateway.client.post(upload["upload_path"], files={"files": ("report.html", page)})
        assert staged.status_code == 200
        finish: Final = {**_TARGET, "upload_id": upload["upload_id"]}
        limited: Final = caller.call(_TOOL, finish)
        assert not limited.ok and "mcp_per_key" in limited.raw
        gateway.post("/key/update", {"key": key, "mcp_rpm_limit": {"artifacts": 20}})
        published: Final = caller.call(_TOOL, finish)
        assert published.ok and published.text
        opened: Final = gateway.request("GET", f"/artifact/{json.loads(published.text)['artifact_id']}", key=key)
        assert opened.status_code == 200 and opened.json()["source"]["content"].encode() == page
        assert not caller.call(_TOOL, finish).ok


def _change_capacity(gateway: Gateway, key: str, limit: int) -> None:
    response: Final = gateway.request("PATCH", "/update/ui_settings", {_CAP: limit}, key=key)
    assert response.status_code == 200, response.text


def _assert_at_capacity(result: Outcome, limit: int) -> None:
    assert result.status == 200 and result.error and f"You already have {limit} artifacts" in result.error, result.raw


def _artifact_id(result: Outcome) -> str:
    assert result.ok and result.text, result.raw
    artifact_id: Final = JSON_OBJECT.validate_json(result.text)["artifact_id"]
    assert isinstance(artifact_id, str)
    return artifact_id


def _capacity_library(gateway: Gateway, key: str) -> dict[str, JsonValue]:
    response: Final = gateway.request("GET", "/artifact/list", params={"scope": "library"}, key=key)
    assert response.status_code == 200, response.text
    return JSON_OBJECT.validate_json(response.content)


def _refusal_on_worker(owner: McpCaller, limit: int) -> str:
    with httpx.Client(base_url=str(owner.gateway.client.base_url), timeout=10, trust_env=False) as client:
        worker: Final = client.get("/health/integration-readiness")
        caller: Final = replace(owner, gateway=replace(owner.gateway, client=client))
        response: Final = caller.rpc("tools/call", {"name": _INLINE, "arguments": _PAGE})
        stream: Final = worker.extensions.get("network_stream")
        assert stream is not None and response.extensions.get("network_stream") is stream
    assert worker.status_code == response.status_code == 200
    assert f"You already have {limit} artifacts" in response.text, response.text
    return worker.headers["x-integration-worker-pid"]


def test_admin_can_change_the_per_user_artifact_capacity_without_restarting(artifact_gateway: Gateway) -> None:
    gateway: Final = artifact_gateway
    with gateway.scenario() as scenario:
        admin: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin"))
        key: Final = scenario.key(user_id=scenario.user(user_role="internal_user"))
        owner: Final = McpCaller(gateway, key, "mcp")
        _change_capacity(gateway, admin, 2)
        first: Final = _artifact_id(owner.call(_INLINE, _PAGE))
        second: Final = _artifact_id(owner.call(_INLINE, _PAGE))
        _change_capacity(gateway, admin, 1)
        _assert_at_capacity(owner.call(_INLINE, _PAGE), 1)
        with ThreadPoolExecutor(max_workers=8) as pool:
            workers: Final = eventually(
                lambda: frozenset(pool.map(lambda _: _refusal_on_worker(owner, 1), range(8))),
                lambda pids: len(pids) == gateway.workers,
                seconds=15,
            )
        assert len(workers) == 2
        assert _capacity_library(gateway, admin)["artifact_capacity"] == {
            "max_artifacts_per_user": 1,
            "managed_by_config": False,
        }
        library: Final = _capacity_library(gateway, key)
        assert "artifact_capacity" not in library
        artifacts: Final = library["artifacts"]
        assert isinstance(artifacts, list)
        assert {object_value(artifact)["artifact_id"] for artifact in artifacts} == {first, second}
        revision: Final = owner.call(_INLINE, {**_PAGE, "artifact_id": first, "content": "# Revised"})
        assert _artifact_id(revision) == first
        other: Final = McpCaller(gateway, scenario.key(user_id=scenario.user(user_role="internal_user")), "mcp")
        assert _artifact_id(other.call(_INLINE, _PAGE)) not in (first, second)
        _assert_at_capacity(other.call(_INLINE, _PAGE), 1)

        _change_capacity(gateway, admin, 3)
        with ThreadPoolExecutor(max_workers=4) as pool:
            outcomes: Final = tuple(pool.map(lambda _: owner.call(_INLINE, _PAGE), range(4)))
        (published,) = (outcome for outcome in outcomes if outcome.ok)
        assert _artifact_id(published) not in (first, second)
        for outcome in outcomes:
            if outcome is not published:
                _assert_at_capacity(outcome, 3)


def _stage_report(owner: McpCaller) -> tuple[JsonRpc, JsonRpc]:
    page: Final = b"<h1>Report</h1>"
    file: Final = {"name": "report.html", "size": len(page), "sha256": sha256(page).hexdigest()}
    manifest: Final = {**_TARGET, "files": [file]}
    reserved: Final = owner.call(_TOOL, manifest)
    assert reserved.ok and reserved.text, reserved.raw
    upload: Final = JSON_OBJECT.validate_json(reserved.text)
    staged: Final = owner.gateway.client.post(
        string_value(upload["upload_path"]), files={"files": ("report.html", page)}
    )
    assert staged.status_code == 200, staged.text
    finish: Final = {**_TARGET, "upload_id": string_value(upload["upload_id"])}
    return manifest, finish


def test_inline_and_staged_creates_compete_for_the_last_artifact_slot(artifact_gateway: Gateway) -> None:
    gateway: Final = artifact_gateway
    with gateway.scenario() as scenario:
        admin: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin"))
        key: Final = scenario.key(user_id=scenario.user(user_role="internal_user"))
        owner: Final = McpCaller(gateway, key, "mcp")
        _change_capacity(gateway, admin, 1)
        _, finish = _stage_report(owner)
        with ThreadPoolExecutor(max_workers=2) as pool:
            inline: Final = pool.submit(owner.call, _INLINE, _PAGE)
            staged: Final = pool.submit(owner.call, _TOOL, finish)
            outcomes: Final = (inline.result(), staged.result())
        (created,) = (outcome for outcome in outcomes if outcome.ok)
        (refused,) = (outcome for outcome in outcomes if not outcome.ok)
        _assert_at_capacity(refused, 1)
        artifacts: Final = _capacity_library(gateway, key)["artifacts"]
        assert isinstance(artifacts, list)
        assert [object_value(row)["artifact_id"] for row in artifacts] == [_artifact_id(created)]


def test_file_publish_rechecks_the_saved_capacity_after_an_upload(artifact_gateway: Gateway) -> None:
    gateway: Final = artifact_gateway
    with gateway.scenario() as scenario:
        admin: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin"))
        owner: Final = McpCaller(gateway, scenario.key(user_id=scenario.user(user_role="internal_user")), "mcp")
        _change_capacity(gateway, admin, 2)
        first: Final = _artifact_id(owner.call(_INLINE, _PAGE))
        manifest, finish = _stage_report(owner)

        _change_capacity(gateway, admin, 1)
        _assert_at_capacity(owner.call(_TOOL, manifest), 1)
        _assert_at_capacity(owner.call(_TOOL, finish), 1)
        _change_capacity(gateway, admin, 2)
        assert _artifact_id(owner.call(_TOOL, finish)) != first
        _assert_at_capacity(owner.call(_TOOL, manifest), 2)


def test_artifact_capacity_rejects_invalid_settings_and_non_admin_writes(artifact_gateway: Gateway) -> None:
    gateway: Final = artifact_gateway
    with gateway.scenario() as scenario:
        admin: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin"))
        member: Final = scenario.key(user_id=scenario.user(user_role="internal_user"))
        _change_capacity(gateway, admin, 2)
        denied: Final = gateway.request("PATCH", "/update/ui_settings", {_CAP: 5}, key=member)
        assert denied.status_code == 401, denied.text
        for value in (0, -1, 2.5, "3", True, None):
            invalid: Final = gateway.request("PATCH", "/update/ui_settings", {_CAP: value}, key=admin)
            assert invalid.status_code == 422, (value, invalid.text)
        assert _capacity_library(gateway, admin)["artifact_capacity"] == {
            "max_artifacts_per_user": 2,
            "managed_by_config": False,
        }


def test_artifact_capacity_respects_the_yaml_override(configured_artifact_gateway: Gateway) -> None:
    gateway: Final = configured_artifact_gateway
    with gateway.scenario() as scenario:
        admin: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin"))
        owner: Final = McpCaller(gateway, scenario.key(user_id=scenario.user(user_role="internal_user")), "mcp")
        _artifact_id(owner.call(_INLINE, _PAGE))
        _assert_at_capacity(owner.call(_INLINE, _PAGE), 1)
        denied: Final = gateway.request("PATCH", "/update/ui_settings", {_CAP: 5}, key=admin)
        assert denied.status_code == 409, denied.text
        assert _capacity_library(gateway, admin)["artifact_capacity"] == {
            "max_artifacts_per_user": 1,
            "managed_by_config": True,
        }


@pytest.fixture(scope="module")
def invalid_capacity_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    yield from _artifact_gateway(tmp_path_factory.mktemp("invalid-capacity"), configured_capacity=True)


def test_boolean_yaml_capacity_cannot_enable_a_one_artifact_limit(invalid_capacity_gateway: Gateway) -> None:
    gateway: Final = invalid_capacity_gateway
    with gateway.scenario() as scenario:
        admin: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin"))
        response: Final = gateway.request("GET", "/artifact/list", params={"scope": "library"}, key=admin)
        assert response.status_code == 404, response.text


@pytest.mark.asyncio
async def test_saving_moyai_url_preserves_a_concurrent_capacity_change(
    artifact_gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.moyai_endpoints import _persist_moyai_url
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import ui_settings_from_primary
    from litellm.proxy.utils import PrismaClient, ProxyLogging

    gateway: Final = artifact_gateway
    url: Final = gateway.database_url
    assert url is not None
    monkeypatch.setenv("DATABASE_URL", url)
    client: Final = PrismaClient(url, ProxyLogging(UserApiKeyCache()))
    await client.db.connect()
    try:
        with gateway.scenario() as scenario, psycopg.connect(url) as admin:
            key: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin"))
            _change_capacity(gateway, key, 2)
            with admin.transaction():
                admin.execute("SELECT pg_advisory_xact_lock(hashtext('ui_settings'))")
                admin.execute("""UPDATE "LiteLLM_UISettings" SET ui_settings='{"artifact_max_per_user":1}'
                                 WHERE id='ui_settings'""")
                save: Final = asyncio.create_task(_persist_moyai_url(client, "https://moyai.example.com"))
                await asyncio.to_thread(
                    eventually,
                    lambda: gateway.rows(
                        "SELECT pid FROM pg_stat_activity WHERE %s::int = ANY(pg_blocking_pids(pid))",
                        (str(admin.info.backend_pid),),
                    ),
                    bool,
                )
            await save
            saved: Final = await ui_settings_from_primary(client)
            assert saved["moyai_url"] == "https://moyai.example.com"
            assert saved[_CAP] == 1
    finally:
        await client.db.disconnect()
